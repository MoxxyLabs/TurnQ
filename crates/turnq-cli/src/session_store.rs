//! Persistent local conversation sessions (`~/.turnq/sessions/`).
//!
//! Each session is stored as two files:
//! - `<id>.meta.json`: tiny (~250 B) metadata header for instant session listing
//! - `<id>.jsonl`: append-only, one turn (`Vec<Value>`) per line for O(1) turn
//!   writes and fast reverse chunk loading (newest -> oldest) on long sessions.

use crate::provider::daemon;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const SCHEMA_VERSION: u32 = 1;
const MAX_SAVED_SESSIONS: usize = 100;
const MAX_TITLE_CHARS: usize = 72;
const REVERSE_READ_BLOCK: usize = 64 * 1024;
pub(crate) const UI_CHUNK_TURNS: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub version: u32,
    pub id: String,
    pub title: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub cwd: String,
    pub profile: String,
    pub model: String,
    pub turns: usize,
    pub messages: usize,
}

#[derive(Debug, Clone)]
pub struct TurnChunkPage {
    /// Turns in chronological order (oldest -> newest within this chunk).
    pub turns: Vec<Vec<Value>>,
    /// Byte offset in `<id>.jsonl` where this chunk starts; pass as `end_offset` for the next older chunk.
    pub start_offset: u64,
    /// True when earlier turns still exist before `start_offset`.
    pub has_more: bool,
}

#[derive(Debug, Clone)]
pub struct ResumedSession {
    pub summary: SessionSummary,
    /// Newest turns loaded for model context (up to context byte budget).
    pub model_turns: Vec<Vec<Value>>,
    /// Newest turns to render immediately in the TUI.
    pub ui_turns: Vec<Vec<Value>>,
    /// Byte offset in `<id>.jsonl` before `ui_turns` for lazy scroll-up paging.
    pub ui_older_offset: u64,
    /// Whether earlier turns exist on disk before `ui_turns`.
    pub ui_has_more: bool,
}

pub(crate) fn sessions_dir() -> Option<PathBuf> {
    daemon::state_dir().map(|dir| dir.join("sessions"))
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub(crate) fn generate_id() -> String {
    let ts = format_compact_utc(now_ms() / 1000);
    let mut rand = [0u8; 3];
    let _ = getrandom::fill(&mut rand);
    format!("{ts}-{}", crate::hex::encode(&rand))
}

pub(crate) fn derive_title(history: &[Vec<Value>]) -> String {
    for turn in history {
        for msg in turn {
            if msg.get("role").and_then(Value::as_str) == Some("user")
                && !crate::images::is_tool_image_message(msg)
            {
                if let Some(content) = msg.get("content").and_then(crate::images::message_text) {
                    let single_line: String =
                        content.split_whitespace().collect::<Vec<_>>().join(" ");
                    if !single_line.is_empty() {
                        return clip_chars(&single_line, MAX_TITLE_CHARS);
                    }
                }
            }
        }
    }
    "Untitled session".to_owned()
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = head.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", trimmed.trim_end())
    } else {
        head
    }
}

fn meta_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.meta.json"))
}

fn turns_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.jsonl"))
}

/// Append a single completed turn to `<id>.jsonl` in O(1) and atomically update `<id>.meta.json`.
pub(crate) fn append_turn(summary: &SessionSummary, turn: &[Value]) -> Result<(), String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    append_turn_in(&dir, summary, turn, MAX_SAVED_SESSIONS)
}

fn append_turn_in(
    dir: &Path,
    summary: &SessionSummary,
    turn: &[Value],
    max_kept: usize,
) -> Result<(), String> {
    if !valid_id(&summary.id) {
        return Err(format!("Invalid session ID {:?}.", summary.id));
    }
    fs::create_dir_all(dir)
        .map_err(|e| format!("Cannot create session directory {}: {e}.", dir.display()))?;
    let stored = crate::images::strip_images_for_storage(turn);
    let mut line =
        serde_json::to_vec(&stored).map_err(|e| format!("Cannot serialize session turn: {e}."))?;
    line.push(b'\n');

    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let path = turns_path(dir, &summary.id);
    let mut file = opts
        .open(&path)
        .map_err(|e| format!("Cannot open {}: {e}.", path.display()))?;
    file.write_all(&line)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot append to {}: {e}.", path.display()))?;

    write_meta_atomic(dir, summary)?;
    prune_excess(dir, max_kept);
    Ok(())
}

/// Atomically rewrite `<id>.jsonl` and `<id>.meta.json` (used after `/compact`).
pub(crate) fn rewrite_history(
    summary: &SessionSummary,
    history: &[Vec<Value>],
) -> Result<(), String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    rewrite_history_in(&dir, summary, history, MAX_SAVED_SESSIONS)
}

fn rewrite_history_in(
    dir: &Path,
    summary: &SessionSummary,
    history: &[Vec<Value>],
    max_kept: usize,
) -> Result<(), String> {
    if !valid_id(&summary.id) {
        return Err(format!("Invalid session ID {:?}.", summary.id));
    }
    fs::create_dir_all(dir)
        .map_err(|e| format!("Cannot create session directory {}: {e}.", dir.display()))?;
    let mut buf = Vec::new();
    for turn in history {
        let stored = crate::images::strip_images_for_storage(turn);
        let mut line = serde_json::to_vec(&stored)
            .map_err(|e| format!("Cannot serialize session turn: {e}."))?;
        line.push(b'\n');
        buf.extend_from_slice(&line);
    }
    write_file_atomic(dir, &turns_path(dir, &summary.id), &summary.id, &buf)?;
    write_meta_atomic(dir, summary)?;
    prune_excess(dir, max_kept);
    Ok(())
}

fn write_meta_atomic(dir: &Path, summary: &SessionSummary) -> Result<(), String> {
    let mut bytes = serde_json::to_vec_pretty(summary)
        .map_err(|e| format!("Cannot serialize session metadata: {e}."))?;
    bytes.push(b'\n');
    write_file_atomic(dir, &meta_path(dir, &summary.id), &summary.id, &bytes)
}

fn write_file_atomic(dir: &Path, target: &Path, tag: &str, bytes: &[u8]) -> Result<(), String> {
    let mut rand = [0u8; 4];
    let _ = getrandom::fill(&mut rand);
    let tmp = dir.join(format!(".{tag}-{:08x}.tmp", u32::from_ne_bytes(rand)));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}.", tmp.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}.", tmp.display()))?;
    drop(file);
    #[cfg(windows)]
    if target.exists() {
        let _ = fs::remove_file(target);
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot save {}: {e}.", target.display())
    })
}

fn prune_excess(dir: &Path, max_kept: usize) {
    let mut entries = list_in(dir, None);
    if entries.len() <= max_kept {
        return;
    }
    for old in entries.drain(max_kept..) {
        let _ = fs::remove_file(meta_path(dir, &old.id));
        let _ = fs::remove_file(turns_path(dir, &old.id));
        crate::scratch::delete_for_session(&old.id);
        crate::todo::delete(&old.id);
        crate::rewind::delete_for_session(&old.id);
    }
}

/// Read turns backwards from `end_offset` in `<id>.jsonl` without reading earlier parts of the file.
pub(crate) fn read_turns_before(
    id: &str,
    end_offset: u64,
    max_turns: usize,
    max_bytes: Option<usize>,
) -> Result<TurnChunkPage, String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    read_turns_before_in(
        &turns_path(&dir, id),
        end_offset,
        max_turns,
        max_bytes,
        REVERSE_READ_BLOCK,
    )
}

fn read_turns_before_in(
    path: &Path,
    end_offset: u64,
    max_turns: usize,
    max_bytes: Option<usize>,
    block_size: usize,
) -> Result<TurnChunkPage, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Cannot open session history {}: {e}.", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot stat {}: {e}.", path.display()))?
        .len();
    let end = end_offset.min(file_len);
    if end == 0 || max_turns == 0 {
        return Ok(TurnChunkPage {
            turns: Vec::new(),
            start_offset: end,
            has_more: end > 0,
        });
    }

    let step = block_size.max(1) as u64;
    let mut cursor = end;
    let mut carry: Vec<u8> = Vec::new();
    let mut rev_turns: Vec<Vec<Value>> = Vec::new();
    let mut bytes_collected: usize = 0;
    let mut start_offset = end;

    let mut emit_line = |line_bytes: &[u8], line_start: u64| -> bool {
        let trimmed = trim_ascii_whitespace(line_bytes);
        if trimmed.is_empty() {
            return false;
        }
        if let Ok(turn) = serde_json::from_slice::<Vec<Value>>(trimmed) {
            start_offset = line_start;
            bytes_collected = bytes_collected.saturating_add(trimmed.len());
            rev_turns.push(turn);
            if rev_turns.len() >= max_turns {
                return true;
            }
            if let Some(cap) = max_bytes {
                if bytes_collected >= cap && !rev_turns.is_empty() {
                    return true;
                }
            }
        }
        false
    };

    let mut done = false;
    'outer: while cursor > 0 {
        let read_start = cursor.saturating_sub(step);
        let read_len = (cursor - read_start) as usize;
        let mut block = vec![0u8; read_len];
        file.seek(SeekFrom::Start(read_start))
            .and_then(|_| file.read_exact(&mut block))
            .map_err(|e| format!("Cannot read session history {}: {e}.", path.display()))?;

        let mut seg_end = read_len;
        let mut idx = read_len;
        while idx > 0 {
            idx -= 1;
            if block[idx] == b'\n' {
                let seg = &block[idx + 1..seg_end];
                let line_start = read_start + (idx + 1) as u64;
                let reached_limit = if carry.is_empty() {
                    emit_line(seg, line_start)
                } else {
                    let mut full = Vec::with_capacity(seg.len() + carry.len());
                    full.extend_from_slice(seg);
                    full.extend_from_slice(&carry);
                    carry.clear();
                    emit_line(&full, line_start)
                };
                if reached_limit {
                    done = true;
                    break 'outer;
                }
                seg_end = idx;
            }
        }
        if seg_end > 0 {
            let mut next_carry = Vec::with_capacity(seg_end + carry.len());
            next_carry.extend_from_slice(&block[..seg_end]);
            next_carry.extend_from_slice(&carry);
            carry = next_carry;
        }
        cursor = read_start;
    }

    if !done && cursor == 0 && !carry.is_empty() {
        let _ = emit_line(&carry, 0);
    }

    rev_turns.reverse();
    let has_more = start_offset > 0 && has_non_whitespace_before(&mut file, start_offset);
    Ok(TurnChunkPage {
        turns: rev_turns,
        start_offset,
        has_more,
    })
}

fn has_non_whitespace_before(file: &mut File, offset: u64) -> bool {
    if offset == 0 {
        return false;
    }
    let scan_len = offset.min(256) as usize;
    let start = offset - scan_len as u64;
    let mut buf = vec![0u8; scan_len];
    if file
        .seek(SeekFrom::Start(start))
        .and_then(|_| file.read_exact(&mut buf))
        .is_err()
    {
        return false;
    }
    if !trim_ascii_whitespace(&buf).is_empty() {
        return true;
    }
    start > 0
}

fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if first.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if last.is_ascii_whitespace() {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

/// Load a session for resumption using newest-first chunked I/O:
/// - `ui_turns` loads only the newest `UI_CHUNK_TURNS` turns for instant display.
/// - `model_turns` loads newest turns up to `context_byte_budget` so model context is ready immediately.
pub(crate) fn load_for_resume(
    summary: SessionSummary,
    context_byte_budget: usize,
) -> Result<ResumedSession, String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    load_for_resume_in(&dir, summary, context_byte_budget)
}

fn load_for_resume_in(
    dir: &Path,
    summary: SessionSummary,
    context_byte_budget: usize,
) -> Result<ResumedSession, String> {
    let path = turns_path(dir, &summary.id);
    let file_len = fs::metadata(&path)
        .map_err(|e| format!("Cannot inspect session {}: {e}.", summary.id))?
        .len();
    let ui_page = read_turns_before_in(&path, file_len, UI_CHUNK_TURNS, None, REVERSE_READ_BLOCK)?;
    let model_turns = if !ui_page.has_more {
        ui_page.turns.clone()
    } else {
        let model_page = read_turns_before_in(
            &path,
            file_len,
            256,
            Some(context_byte_budget.max(16 * 1024)),
            REVERSE_READ_BLOCK,
        )?;
        if model_page.turns.len() < ui_page.turns.len() {
            ui_page.turns.clone()
        } else {
            model_page.turns
        }
    };
    Ok(ResumedSession {
        summary,
        model_turns,
        ui_turns: ui_page.turns,
        ui_older_offset: ui_page.start_offset,
        ui_has_more: ui_page.has_more,
    })
}

pub(crate) fn list(cwd_filter: Option<&Path>) -> Vec<SessionSummary> {
    let Some(dir) = sessions_dir() else {
        return Vec::new();
    };
    list_in(&dir, cwd_filter)
}

fn list_in(dir: &Path, cwd_filter: Option<&Path>) -> Vec<SessionSummary> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let canonical_filter = cwd_filter.map(normalize_cwd);
    let mut summaries = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let is_meta = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".meta.json"));
        if !is_meta {
            continue;
        }
        let Some(summary) = load_meta_file(&path) else {
            continue;
        };
        if !turns_path(dir, &summary.id).is_file() {
            continue;
        }
        if let Some(ref wanted) = canonical_filter {
            if normalize_cwd(Path::new(&summary.cwd)) != *wanted {
                continue;
            }
        }
        summaries.push(summary);
    }
    summaries.sort_by(|a, b| {
        b.updated_at_ms
            .cmp(&a.updated_at_ms)
            .then_with(|| b.id.cmp(&a.id))
    });
    summaries
}

pub(crate) fn resolve_by_query(query: &str) -> Result<SessionSummary, String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    resolve_by_query_in(&dir, query)
}

fn resolve_by_query_in(dir: &Path, query: &str) -> Result<SessionSummary, String> {
    let query = query.trim();
    if query.is_empty() || !valid_id(query) {
        return Err(format!("Invalid session ID {query:?}."));
    }
    let exact = meta_path(dir, query);
    if exact.is_file() {
        return load_meta_file(&exact)
            .ok_or_else(|| format!("Session {query:?} is unreadable or corrupted."));
    }
    let matches: Vec<SessionSummary> = list_in(dir, None)
        .into_iter()
        .filter(|s| s.id.starts_with(query) || s.id.ends_with(query))
        .collect();
    match matches.as_slice() {
        [] => Err(format!(
            "No saved session matching {query:?}. Run `turnq sessions` to list saved sessions."
        )),
        [one] => Ok(one.clone()),
        many => {
            let ids: Vec<&str> = many.iter().take(5).map(|s| s.id.as_str()).collect();
            Err(format!(
                "Session query {query:?} matches multiple sessions: {}. Use a more specific ID.",
                ids.join(", ")
            ))
        }
    }
}

pub(crate) fn resolve_latest(
    cwd: Option<&Path>,
    exclude_id: Option<&str>,
) -> Option<SessionSummary> {
    let dir = sessions_dir()?;
    resolve_latest_in(&dir, cwd, exclude_id)
}

fn resolve_latest_in(
    dir: &Path,
    cwd: Option<&Path>,
    exclude_id: Option<&str>,
) -> Option<SessionSummary> {
    let pick = |filter: Option<&Path>| {
        list_in(dir, filter)
            .into_iter()
            .find(|s| exclude_id.is_none_or(|ex| s.id != ex))
    };
    if let Some(cwd) = cwd {
        if let Some(found) = pick(Some(cwd)) {
            return Some(found);
        }
    }
    pick(None)
}

pub(crate) fn delete(query: &str) -> Result<String, String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    let found = resolve_by_query_in(&dir, query)?;
    let _ = fs::remove_file(turns_path(&dir, &found.id));
    crate::memory::delete(&found.id);
    crate::scratch::delete_for_session(&found.id);
    crate::todo::delete(&found.id);
    crate::rewind::delete_for_session(&found.id);
    fs::remove_file(meta_path(&dir, &found.id))
        .map_err(|e| format!("Cannot remove session {}: {e}.", found.id))?;
    Ok(found.id)
}

pub(crate) fn clear_all() -> Result<usize, String> {
    let dir = sessions_dir().ok_or("Could not resolve ~/.turnq/sessions.")?;
    let Ok(entries) = fs::read_dir(&dir) else {
        return Ok(0);
    };
    let mut removed = 0usize;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name.ends_with(".meta.json") {
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            }
        } else if name.ends_with(".jsonl")
            || name.ends_with(".memory.json")
            || name.ends_with(".todo.json")
        {
            let _ = fs::remove_file(&path);
        } else if (name.ends_with(".scratch") || name.ends_with(".rewind")) && path.is_dir() {
            let _ = fs::remove_dir_all(&path);
        }
    }
    Ok(removed)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_summary(
    id: &str,
    title: String,
    created_at_ms: u64,
    cwd: &Path,
    profile: &str,
    model: &str,
    turns: usize,
    messages: usize,
) -> SessionSummary {
    SessionSummary {
        version: SCHEMA_VERSION,
        id: id.to_owned(),
        title,
        created_at_ms,
        updated_at_ms: now_ms(),
        cwd: normalize_cwd(cwd),
        profile: profile.to_owned(),
        model: model.to_owned(),
        turns,
        messages,
    }
}

pub(crate) fn format_relative_age(updated_at_ms: u64) -> String {
    let delta = now_ms().saturating_sub(updated_at_ms) / 1000;
    if delta < 60 {
        "just now".to_owned()
    } else if delta < 3600 {
        format!("{}m ago", delta / 60)
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3600)
    } else {
        format!("{}d ago", delta / 86_400)
    }
}

pub(crate) fn normalize_cwd(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn load_meta_file(path: &Path) -> Option<SessionSummary> {
    let raw = fs::read_to_string(path).ok()?;
    let summary: SessionSummary = serde_json::from_str(&raw).ok()?;
    if summary.version != SCHEMA_VERSION || !valid_id(&summary.id) {
        return None;
    }
    Some(summary)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn format_compact_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
}

pub(crate) fn run_cli(raw_args: &[&str]) -> Result<(), crate::CliError> {
    let mut show_all = false;
    let mut json_out = false;
    let mut positionals: Vec<&str> = Vec::new();
    for &arg in raw_args {
        match arg {
            "-h" | "--help" => {
                if let Some(help) = crate::cli_help::command_help("sessions") {
                    println!("{help}");
                }
                return Ok(());
            }
            "--all" | "-a" => show_all = true,
            "--json" => json_out = true,
            flag if flag.starts_with('-') => {
                return Err(crate::CliError::usage(format!(
                    "Unexpected option {flag:?} for turnq sessions. Use turnq sessions --help."
                )));
            }
            other => positionals.push(other),
        }
    }

    match positionals.as_slice() {
        [] | ["list"] => {
            let cwd = std::env::current_dir().ok();
            let mut entries = if show_all {
                list(None)
            } else {
                let local = list(cwd.as_deref());
                if local.is_empty() {
                    list(None)
                } else {
                    local
                }
            };
            if json_out {
                let body = serde_json::to_string_pretty(&entries)
                    .map_err(|e| crate::CliError::runtime(format!("JSON error: {e}")))?;
                println!("{body}");
                return Ok(());
            }
            if entries.is_empty() {
                println!("No saved sessions yet. Start a chat with `turnq`.");
                return Ok(());
            }
            let cwd_norm = cwd.as_deref().map(normalize_cwd);
            if show_all {
                entries.sort_by(|a, b| b.updated_at_ms.cmp(&a.updated_at_ms));
            }
            for s in &entries {
                let age = format_relative_age(s.updated_at_ms);
                let turn_word = if s.turns == 1 { "turn" } else { "turns" };
                let dir_note = match cwd_norm.as_deref() {
                    Some(cur) if cur == s.cwd => String::new(),
                    _ => {
                        let name = Path::new(&s.cwd)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| s.cwd.clone());
                        format!(" · {name}")
                    }
                };
                println!(
                    "{}  {:>8}  {} {turn_word} · {}{dir_note}\n  {}",
                    s.id, age, s.turns, s.model, s.title
                );
            }
            println!("\nResume with `turnq resume ID` or `turnq --continue`.");
            Ok(())
        }
        ["rm" | "delete", query] => {
            let id = delete(query).map_err(crate::CliError::usage)?;
            if json_out {
                println!("{}", serde_json::json!({"deleted": id}));
            } else {
                println!("Deleted session {id}.");
            }
            Ok(())
        }
        ["clear"] => {
            let removed = clear_all().map_err(crate::CliError::runtime)?;
            if json_out {
                println!("{}", serde_json::json!({"cleared": removed}));
            } else if removed == 0 {
                println!("No saved sessions to clear.");
            } else {
                let word = if removed == 1 { "session" } else { "sessions" };
                println!("Cleared {removed} saved {word}.");
            }
            Ok(())
        }
        _ => Err(crate::CliError::usage(
            "Use `turnq sessions [list] [--all] [--json]`, `turnq sessions rm ID`, or `turnq sessions clear`.",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_dir(label: &str) -> PathBuf {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let dir =
            std::env::temp_dir().join(format!("turnq-sess-{label}-{:08x}", u32::from_ne_bytes(r)));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn saves_lists_resolves_prefix_and_prunes_oldest() {
        let dir = temp_dir("lifecycle");
        let cwd_a = dir.join("proj-a");
        let cwd_b = dir.join("proj-b");
        fs::create_dir_all(&cwd_a).unwrap();
        fs::create_dir_all(&cwd_b).unwrap();

        let add = |id: &str, updated_ms: u64, cwd: &Path, prompt: &str| {
            let turn = vec![
                json!({"role": "user", "content": prompt}),
                json!({"role": "assistant", "content": "Done."}),
            ];
            let summary = SessionSummary {
                version: SCHEMA_VERSION,
                id: id.to_owned(),
                title: derive_title(std::slice::from_ref(&turn)),
                created_at_ms: updated_ms,
                updated_at_ms: updated_ms,
                cwd: normalize_cwd(cwd),
                profile: "local".into(),
                model: "kern-35b".into(),
                turns: 1,
                messages: 2,
            };
            append_turn_in(&dir, &summary, &turn, 3).unwrap();
        };

        add("20261206-100000-aaaaaa", 100_000, &cwd_a, "Fix auth");
        add("20261206-110000-bbbbbb", 200_000, &cwd_b, "Add tests");
        add("20261206-120000-cccccc", 300_000, &cwd_a, "Refactor UI");

        let all = list_in(&dir, None);
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].id, "20261206-120000-cccccc");
        assert_eq!(all[0].title, "Refactor UI");

        let only_b = list_in(&dir, Some(&cwd_b));
        assert_eq!(only_b.len(), 1);
        assert_eq!(only_b[0].id, "20261206-110000-bbbbbb");

        assert_eq!(
            resolve_latest_in(&dir, Some(&cwd_b), None).unwrap().id,
            "20261206-110000-bbbbbb"
        );
        assert_eq!(
            resolve_latest_in(&dir, Some(&cwd_b), Some("20261206-110000-bbbbbb"))
                .unwrap()
                .id,
            "20261206-120000-cccccc"
        );

        assert_eq!(
            resolve_by_query_in(&dir, "bbbbbb").unwrap().title,
            "Add tests"
        );
        assert!(resolve_by_query_in(&dir, "../etc").is_err());

        // Saving a 4th session with max_kept=3 prunes both meta and jsonl of oldest (aaaaaa).
        add("20261206-130000-dddddd", 400_000, &cwd_a, "Ship it");
        let after = list_in(&dir, None);
        assert_eq!(after.len(), 3);
        assert!(!meta_path(&dir, "20261206-100000-aaaaaa").exists());
        assert!(!turns_path(&dir, "20261206-100000-aaaaaa").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reverse_chunk_reader_pages_newest_to_oldest_across_small_blocks() {
        let dir = temp_dir("chunks");
        let id = "20261206-150000-123456";
        for n in 0..30usize {
            let turn = vec![
                json!({"role": "user", "content": format!("turn-{n:02} {}", "x".repeat(40))}),
                json!({"role": "assistant", "content": format!("reply-{n:02}")}),
            ];
            let summary = SessionSummary {
                version: SCHEMA_VERSION,
                id: id.into(),
                title: "turn-00".into(),
                created_at_ms: 1000,
                updated_at_ms: 1000 + n as u64,
                cwd: normalize_cwd(&dir),
                profile: "demo".into(),
                model: "offline-demo".into(),
                turns: n + 1,
                messages: (n + 1) * 2,
            };
            append_turn_in(&dir, &summary, &turn, 10).unwrap();
        }

        let path = turns_path(&dir, id);
        let file_len = fs::metadata(&path).unwrap().len();
        // Force tiny 64-byte read blocks so every turn spans multiple blocks.
        let mut cursor = file_len;
        let mut pages: Vec<Vec<Vec<Value>>> = Vec::new();
        loop {
            let page = read_turns_before_in(&path, cursor, 7, None, 64).unwrap();
            assert!(!page.turns.is_empty());
            pages.push(page.turns);
            cursor = page.start_offset;
            if !page.has_more {
                assert_eq!(cursor, 0);
                break;
            }
        }
        // Newest chunk arrived first (turns 23..30), oldest arrived last (turns 0..2).
        assert_eq!(pages[0].len(), 7);
        assert!(pages[0][0][0]["content"]
            .as_str()
            .unwrap()
            .starts_with("turn-23 "));
        assert!(pages[0][6][0]["content"]
            .as_str()
            .unwrap()
            .starts_with("turn-29 "));

        // Reassemble oldest..newest and confirm exact order with zero duplicates or gaps.
        pages.reverse();
        let all: Vec<Vec<Value>> = pages.into_iter().flatten().collect();
        assert_eq!(all.len(), 30);
        for (idx, turn) in all.iter().enumerate() {
            assert!(
                turn[0]["content"]
                    .as_str()
                    .unwrap()
                    .starts_with(&format!("turn-{idx:02} ")),
                "mismatch at {idx}: {turn:?}"
            );
        }

        // `load_for_resume_in` loads only UI_CHUNK_TURNS (12) for the TUI and sets ui_has_more.
        let summary = resolve_by_query_in(&dir, id).unwrap();
        let resumed = load_for_resume_in(&dir, summary, 2048).unwrap();
        assert_eq!(resumed.ui_turns.len(), UI_CHUNK_TURNS);
        assert!(resumed.ui_has_more);
        assert!(resumed.ui_older_offset > 0);
        assert!(resumed.ui_turns.last().unwrap()[0]["content"]
            .as_str()
            .unwrap()
            .starts_with("turn-29 "));

        let _ = fs::remove_dir_all(&dir);
    }
}
