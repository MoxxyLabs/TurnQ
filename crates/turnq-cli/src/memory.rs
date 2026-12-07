//! Per-chat working memory (`memory_save` / `memory_recall`).
//!
//! Stores concise, lossless key-value notes outside the conversation window so
//! context compaction on small context sizes (16K–32K) does not erase key facts,
//! file paths, architecture decisions, or debugging findings.
//!
//! Lifecycle:
//! - Strictly scoped to one chat session (`~/.turnq/sessions/<id>.memory.json`).
//! - Cleared automatically on `/new` (and `/memory clear`).
//! - Restored on `/resume` alongside the session history.
//! - Key index is injected only into compaction/handoff summaries so normal turns
//!   keep their `llama.cpp` KV prefix cache 100% intact.

use crate::session_store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const TOOL_SAVE: &str = "memory_save";
pub const TOOL_RECALL: &str = "memory_recall";
pub const COMPACTION_HEADER: &str =
    "Saved chat memory (call `memory_recall` with a key to read full details):";

const SCHEMA_VERSION: u32 = 1;
const MAX_ENTRIES: usize = 32;
const MAX_AUTO_COMPACTION_SNAPSHOTS: usize = 6;
const AUTO_COMPACTION_PREFIX: &str = "compaction-";
pub const INITIAL_CONTEXT_KEY: &str = "initial-context";
const MAX_KEY_CHARS: usize = 64;
const MAX_CONTENT_BYTES: usize = 4 * 1024;
const PREVIEW_CHARS: usize = 80;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub key: String,
    pub content: String,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedMemory {
    version: u32,
    session_id: String,
    entries: Vec<MemoryEntry>,
}

#[derive(Debug, Default, Clone)]
pub struct ChatMemory {
    session_id: Option<String>,
    entries: BTreeMap<String, MemoryEntry>,
}

impl ChatMemory {
    pub fn bind_session(&mut self, session_id: String) {
        self.session_id = Some(session_id);
    }

    pub fn load_for_session(&mut self, session_id: String) -> usize {
        self.session_id = Some(session_id.clone());
        self.entries.clear();
        if let Some(loaded) = load(&session_id) {
            for entry in loaded {
                self.entries.insert(entry.key.clone(), entry);
            }
        }
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        if let Some(id) = &self.session_id {
            delete(id);
        }
    }

    /// Capture the chat's original initial request/context once and pin it under
    /// `initial-context` so it stays intact across any number of compactions.
    pub fn record_initial_context(&mut self, text: &str) -> bool {
        if self.entries.contains_key(INITIAL_CONTEXT_KEY) {
            return false;
        }
        let trimmed = text.trim();
        if trimmed.len() < 8 {
            return false;
        }
        let (stored, _) = truncate_utf8(trimmed, MAX_CONTENT_BYTES);
        self.entries.insert(
            INITIAL_CONTEXT_KEY.to_owned(),
            MemoryEntry {
                key: INITIAL_CONTEXT_KEY.to_owned(),
                content: stored,
                updated_at_ms: session_store::now_ms(),
            },
        );
        self.persist();
        true
    }

    /// Automatically persist a lossless snapshot of a compaction summary under
    /// `compaction-1`, `compaction-2`, ... Always pins `compaction-1` as the primary
    /// reference and rotates only newer intermediate snapshots (`compaction-2..N`) so
    /// total auto-snapshots stay capped at 6 and never crowd out manual `memory_save` entries.
    pub fn record_compaction_snapshot(&mut self, summary: &str) -> Option<String> {
        let trimmed = summary.trim();
        if trimmed.len() < 24 {
            return None;
        }
        let mut auto_nums: Vec<usize> = self
            .entries
            .keys()
            .filter_map(|k| {
                k.strip_prefix(AUTO_COMPACTION_PREFIX)?
                    .parse::<usize>()
                    .ok()
            })
            .collect();
        auto_nums.sort_unstable();
        while auto_nums.len() >= MAX_AUTO_COMPACTION_SNAPSHOTS {
            // Always preserve compaction-1 as the main historical anchor; evict the oldest after it.
            let drop_pos = auto_nums.iter().position(|&n| n > 1).unwrap_or(0);
            let oldest = auto_nums.remove(drop_pos);
            self.entries
                .remove(&format!("{AUTO_COMPACTION_PREFIX}{oldest}"));
        }
        if self.entries.len() >= MAX_ENTRIES {
            // Respect manual notes and compaction-1: only drop a rotatable auto-snapshot if full.
            if let Some(drop_pos) = auto_nums.iter().position(|&n| n > 1) {
                let oldest = auto_nums.remove(drop_pos);
                self.entries
                    .remove(&format!("{AUTO_COMPACTION_PREFIX}{oldest}"));
            } else {
                return None;
            }
        }
        let next_num = auto_nums.last().copied().unwrap_or(0).saturating_add(1);
        let key = format!("{AUTO_COMPACTION_PREFIX}{next_num}");
        let (stored, _) = truncate_utf8(trimmed, MAX_CONTENT_BYTES);
        self.entries.insert(
            key.clone(),
            MemoryEntry {
                key: key.clone(),
                content: stored,
                updated_at_ms: session_store::now_ms(),
            },
        );
        self.persist();
        Some(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn remove(&mut self, raw_key: &str) -> bool {
        let Some(key) = normalize_key(raw_key) else {
            return false;
        };
        let removed = self.entries.remove(&key).is_some();
        if removed {
            self.persist();
        }
        removed
    }

    fn persist(&self) {
        let Some(id) = &self.session_id else {
            return;
        };
        if self.entries.is_empty() {
            delete(id);
            return;
        }
        let entries: Vec<MemoryEntry> = self.entries.values().cloned().collect();
        if let Err(err) = save(id, &entries) {
            crate::logging::warn("memory", &format!("failed to persist chat memory: {err}"));
        }
    }

    /// Execute `memory_save(key, content)`. Empty `content` deletes the key.
    pub fn execute_save(&mut self, args: &Value) -> Value {
        let Some(raw_key) = args.get("key").and_then(Value::as_str) else {
            return json!({"error": "memory_save requires a string `key`."});
        };
        let Some(key) = normalize_key(raw_key) else {
            return json!({"error": "Invalid memory key. Use a short non-empty label like 'arch' or 'test-cmd'."});
        };
        let Some(content_raw) = args.get("content").and_then(Value::as_str) else {
            return json!({"error": "memory_save requires a string `content` (empty string deletes the key)."});
        };
        let content = content_raw.trim();
        if content.is_empty() {
            let deleted = self.entries.remove(&key).is_some();
            if deleted {
                self.persist();
            }
            return json!({
                "ok": true,
                "action": if deleted { "deleted" } else { "not_found" },
                "key": key,
                "total_entries": self.entries.len(),
            });
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= MAX_ENTRIES {
            return json!({
                "error": format!(
                    "Chat memory is full ({MAX_ENTRIES} entries). Overwrite an existing key or delete one with empty content."
                )
            });
        }
        let (stored, truncated) = truncate_utf8(content, MAX_CONTENT_BYTES);
        let updated = self.entries.contains_key(&key);
        let bytes = stored.len();
        self.entries.insert(
            key.clone(),
            MemoryEntry {
                key: key.clone(),
                content: stored,
                updated_at_ms: session_store::now_ms(),
            },
        );
        self.persist();
        let mut payload = json!({
            "ok": true,
            "action": if updated { "updated" } else { "saved" },
            "key": key,
            "bytes": bytes,
            "total_entries": self.entries.len(),
        });
        if truncated {
            payload["truncated"] = json!(true);
        }
        payload
    }

    /// Execute `memory_recall(key?, query?)`.
    pub fn execute_recall(&self, args: &Value) -> Value {
        if self.entries.is_empty() {
            return json!({
                "entries": [],
                "total_entries": 0,
                "note": "No notes saved in this chat's memory yet."
            });
        }

        if let Some(raw_key) = args
            .get("key")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(norm) = normalize_key(raw_key) {
                if let Some(entry) = self.entries.get(&norm) {
                    return json!({
                        "found": true,
                        "key": entry.key,
                        "content": entry.content,
                        "total_entries": self.entries.len(),
                    });
                }
            }
            // Key missed: return available keys so the model can immediately pick the right one.
            let available: Vec<Value> = self
                .entries
                .values()
                .map(|e| json!({"key": e.key, "preview": preview(&e.content)}))
                .collect();
            return json!({
                "found": false,
                "key": raw_key,
                "available_keys": available,
                "total_entries": self.entries.len(),
            });
        }

        if let Some(query) = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let terms: Vec<String> = query
                .split_whitespace()
                .map(|w| w.to_ascii_lowercase())
                .filter(|w| !w.is_empty())
                .collect();
            let mut scored: Vec<(usize, &MemoryEntry)> = self
                .entries
                .values()
                .filter_map(|entry| {
                    let hay_key = entry.key.to_ascii_lowercase();
                    let hay_body = entry.content.to_ascii_lowercase();
                    let score: usize = terms
                        .iter()
                        .map(|t| {
                            let mut s = 0;
                            if hay_key.contains(t) {
                                s += 3;
                            }
                            if hay_body.contains(t) {
                                s += 1;
                            }
                            s
                        })
                        .sum();
                    (score > 0).then_some((score, entry))
                })
                .collect();
            scored.sort_by(|(sa, ea), (sb, eb)| sb.cmp(sa).then_with(|| ea.key.cmp(&eb.key)));
            let matches: Vec<Value> = scored
                .into_iter()
                .take(8)
                .map(|(_, e)| json!({"key": e.key, "content": e.content}))
                .collect();
            return json!({
                "query": query,
                "matches": matches,
                "total_entries": self.entries.len(),
            });
        }

        let keys: Vec<Value> = self
            .entries
            .values()
            .map(
                |e| json!({"key": e.key, "preview": preview(&e.content), "bytes": e.content.len()}),
            )
            .collect();
        json!({
            "entries": keys,
            "total_entries": self.entries.len(),
        })
    }

    /// Compact key index appended to compaction and Goal Mode handoff summaries.
    /// Keeps normal-turn KV prefix cache untouched while preventing amnesia after compaction.
    pub fn compaction_index(&self) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        const MAX_INDEX_BYTES: usize = 1600;
        let mut out = format!("{COMPACTION_HEADER}\n");
        let ordered: Vec<&MemoryEntry> = self
            .entries
            .get(INITIAL_CONTEXT_KEY)
            .into_iter()
            .chain(
                self.entries
                    .values()
                    .filter(|e| e.key != INITIAL_CONTEXT_KEY),
            )
            .collect();
        let total = ordered.len();
        for (idx, entry) in ordered.into_iter().enumerate() {
            let line = format!("- {}: {}\n", entry.key, preview(&entry.content));
            if out.len() + line.len() > MAX_INDEX_BYTES && idx > 0 {
                let remaining = total - idx;
                out.push_str(&format!(
                    "- ... ({remaining} more keys; call `memory_recall` with no args to list all)\n"
                ));
                break;
            }
            out.push_str(&line);
        }
        Some(out.trim_end().to_owned())
    }

    /// Human-readable output for `/memory`.
    pub fn format_summary(&self) -> String {
        format_entries_summary(self.entries.values())
    }
}

pub fn count_for_session(session_id: &str) -> usize {
    load(session_id).map_or(0, |entries| entries.len())
}

pub fn format_summary_for_session(session_id: &str) -> String {
    let entries = load(session_id).unwrap_or_default();
    format_entries_summary(entries.iter())
}

fn format_entries_summary<'a>(entries: impl ExactSizeIterator<Item = &'a MemoryEntry>) -> String {
    let count = entries.len();
    if count == 0 {
        return "Chat memory is empty. The model can save notes with memory_save (cleared on /new)."
            .to_owned();
    }
    let noun = if count == 1 { "entry" } else { "entries" };
    let mut out = format!("Chat memory ({count} {noun}, cleared on /new or /memory clear):");
    for entry in entries {
        out.push_str(&format!(
            "\n  {} ({} B)\n    {}",
            entry.key,
            entry.content.len(),
            preview_long(&entry.content, 160)
        ));
    }
    out
}

pub fn save_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_SAVE,
            "description": "Proactively save/update key findings, paths, commands, or decisions to chat memory so they survive compaction (empty content deletes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["key", "content"],
                "additionalProperties": false
            }
        }
    })
}

pub fn recall_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_RECALL,
            "description": "Read a memory note by key, search by query, or omit both to list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "query": { "type": "string" }
                },
                "additionalProperties": false
            }
        }
    })
}

fn normalize_key(raw: &str) -> Option<String> {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if out.chars().count() >= MAX_KEY_CHARS {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '/' | ':') {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch.is_whitespace() || ch == '-') && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    (!out.is_empty()).then_some(out)
}

fn truncate_utf8(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_owned(), true)
}

fn preview(content: &str) -> String {
    preview_long(content, PREVIEW_CHARS)
}

fn preview_long(content: &str, max_chars: usize) -> String {
    let single: String = content.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = head.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", trimmed.trim_end())
    } else {
        head
    }
}

// ---------- Persistence (~/.turnq/sessions/<id>.memory.json) ----------

fn memory_path(session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || !session_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
    {
        return None;
    }
    session_store::sessions_dir().map(|dir| dir.join(format!("{session_id}.memory.json")))
}

fn save(session_id: &str, entries: &[MemoryEntry]) -> Result<(), String> {
    let path =
        memory_path(session_id).ok_or_else(|| "Could not resolve chat memory path.".to_owned())?;
    save_to_path(&path, session_id, entries)
}

fn save_to_path(path: &Path, session_id: &str, entries: &[MemoryEntry]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create memory directory {}: {e}", parent.display()))?;
    }
    let payload = PersistedMemory {
        version: SCHEMA_VERSION,
        session_id: session_id.to_owned(),
        entries: entries.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| format!("Cannot serialize chat memory: {e}"))?;
    let tmp = path.with_extension("memory.json.tmp");
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
    file.write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| format!("Cannot commit {}: {e}", path.display()))
}

fn load(session_id: &str) -> Option<Vec<MemoryEntry>> {
    let path = memory_path(session_id)?;
    load_from_path(&path)
}

fn load_from_path(path: &Path) -> Option<Vec<MemoryEntry>> {
    let raw = fs::read_to_string(path).ok()?;
    let parsed: PersistedMemory = serde_json::from_str(&raw).ok()?;
    Some(parsed.entries)
}

pub fn delete(session_id: &str) {
    if let Some(path) = memory_path(session_id) {
        let _ = fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_recalls_searches_deletes_and_builds_compaction_index() {
        let mut mem = ChatMemory::default();
        assert!(mem.is_empty());
        assert!(mem.compaction_index().is_none());

        let r1 = mem.execute_save(&json!({
            "key": "Auth Flow",
            "content": "JWT tokens are validated in src/auth.rs using HS256."
        }));
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["key"], "auth-flow");
        assert_eq!(r1["action"], "saved");

        let r2 = mem.execute_save(&json!({
            "key": "test-cmd",
            "content": "cargo test --workspace --locked"
        }));
        assert_eq!(r2["total_entries"], 2);

        // Exact recall (normalizing key)
        let exact = mem.execute_recall(&json!({"key": "Auth Flow"}));
        assert_eq!(exact["found"], true);
        assert!(exact["content"].as_str().unwrap().contains("src/auth.rs"));

        // Missing key still returns available keys
        let miss = mem.execute_recall(&json!({"key": "nonexistent"}));
        assert_eq!(miss["found"], false);
        assert_eq!(miss["available_keys"].as_array().unwrap().len(), 2);

        // Query recall
        let searched = mem.execute_recall(&json!({"query": "cargo locked"}));
        assert_eq!(searched["matches"].as_array().unwrap().len(), 1);
        assert_eq!(searched["matches"][0]["key"], "test-cmd");

        // List recall (no args)
        let listed = mem.execute_recall(&json!({}));
        assert_eq!(listed["entries"].as_array().unwrap().len(), 2);

        // Compaction index lists both keys concisely
        let idx = mem.compaction_index().unwrap();
        assert!(idx.contains("auth-flow"));
        assert!(idx.contains("test-cmd"));

        // Empty content deletes the entry
        let del = mem.execute_save(&json!({"key": "auth-flow", "content": ""}));
        assert_eq!(del["action"], "deleted");
        assert_eq!(mem.len(), 1);

        // Clear wipes everything
        mem.clear();
        assert!(mem.is_empty());
    }

    #[test]
    fn persists_and_reloads_atomically() {
        let dir = std::env::temp_dir().join(format!("turnq-mem-test-{}", session_store::now_ms()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("sess.memory.json");
        let entries = vec![MemoryEntry {
            key: "arch".into(),
            content: "Monorepo with Rust CLI".into(),
            updated_at_ms: 123,
        }];
        save_to_path(&path, "sess", &entries).unwrap();
        let loaded = load_from_path(&path).unwrap();
        assert_eq!(loaded, entries);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_compaction_snapshots_pin_initial_and_first_compaction() {
        let mut mem = ChatMemory::default();
        assert!(mem.record_initial_context("Build the TurnQ memory system with pinned anchors."));
        // Second call does not overwrite the pinned initial context.
        assert!(!mem.record_initial_context("Later follow-up message."));
        mem.execute_save(&json!({"key": "arch", "content": "Rust CLI monorepo"}));
        for i in 1..=8 {
            let key = mem
                .record_compaction_snapshot(&format!(
                    "Compaction summary number {i} with key file paths and test commands."
                ))
                .unwrap();
            assert_eq!(key, format!("compaction-{i}"));
        }
        // Keeps initial-context + manual note + compaction-1 (pinned) + 5 newest (compaction-4..=8).
        assert_eq!(mem.len(), 8);
        assert_eq!(
            mem.execute_recall(&json!({"key": INITIAL_CONTEXT_KEY}))["found"],
            true
        );
        assert_eq!(mem.execute_recall(&json!({"key": "arch"}))["found"], true);
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-1"}))["found"],
            true
        );
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-2"}))["found"],
            false
        );
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-4"}))["found"],
            true
        );
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-8"}))["found"],
            true
        );
        // `initial-context` always appears first in the compaction index.
        let idx = mem.compaction_index().unwrap();
        let first_bullet = idx.lines().nth(1).unwrap();
        assert!(first_bullet.starts_with("- initial-context:"));
    }
}
