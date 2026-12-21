//! Built-in workspace-scoped coding tool bundle for local models (KERN / VELM).
//!
//! Read-only tools (`read_file`, `glob_files`, `grep_files`) are available in Plan and
//! Build modes. Mutating tools (`edit_file`, `write_file`, `run_command`) are exposed
//! only in Build mode. All paths are strictly confined to the workspace root and large
//! outputs are truncated with head+tail preservation to protect long-context KV budgets.

use crate::code_nav::{self, NavCache, NavReadKind, ReadPolicy, ReadSelector, SymbolMatch};
use crate::images::{self, ImageAttachment, ToolImage};
use crate::paths::PathExt;
use crate::workspace_index::WorkspaceIndexHandle;
use grep_matcher::LineTerminator;
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::{WalkBuilder, WalkState};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(crate) const DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_READ_LIMIT: usize = 2_000;
const DEFAULT_READ_LIMIT: usize = 200;
const MAX_GLOB_MATCHES: usize = 200;
const MAX_GREP_FILE_BYTES: u64 = 1024 * 1024;
const DEFAULT_GREP_RESULTS: usize = 50;
const MAX_GREP_RESULTS: usize = 200;
const DEFAULT_CMD_TIMEOUT_SECS: u64 = 30;
const MAX_CMD_TIMEOUT_SECS: u64 = 300;
const DEFAULT_TEST_IDLE_HANG_SECS: u64 = 15;
const LEFT_RUNNING_WAIT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuiltinTool {
    ReadFile,
    GlobFiles,
    GrepFiles,
    EditFile,
    WriteFile,
    RunCommand,
}

impl BuiltinTool {
    pub(crate) const ALL: &'static [Self] = &[
        Self::ReadFile,
        Self::GlobFiles,
        Self::GrepFiles,
        Self::EditFile,
        Self::WriteFile,
        Self::RunCommand,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::ReadFile => "read_file",
            Self::GlobFiles => "glob_files",
            Self::GrepFiles => "grep_files",
            Self::EditFile => "edit_file",
            Self::WriteFile => "write_file",
            Self::RunCommand => "run_command",
        }
    }

    pub(crate) fn definition_for(self, policy: ReadPolicy) -> Value {
        match self {
            Self::ReadFile if policy.is_smart() => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Read file/image. Large code outlines first; use symbol or offset/limit.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "mode": { "type": "string", "enum": ["auto", "outline", "lines"] },
                            "symbol": { "type": "string" },
                            "offset": { "type": "integer", "minimum": 1 },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 2000 }
                        },
                        "required": ["path"]
                    }
                }
            }),
            Self::ReadFile => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Read a workspace file (1-based lines) or image. Supports offset/limit.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "offset": { "type": "integer", "minimum": 1 },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 2000 }
                        },
                        "required": ["path"]
                    }
                }
            }),
            Self::GlobFiles => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Find workspace files by glob (*, **, ?).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": { "type": "string" },
                            "path": { "type": "string" }
                        },
                        "required": ["pattern"]
                    }
                }
            }),
            Self::GrepFiles => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Search workspace files for a regex or literal.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": { "type": "string" },
                            "path": { "type": "string" },
                            "glob": { "type": "string" },
                            "case_insensitive": { "type": "boolean" },
                            "max_results": { "type": "integer", "minimum": 1, "maximum": 200 }
                        },
                        "required": ["pattern"]
                    }
                }
            }),
            Self::EditFile => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Replace exact string in file (unique unless replace_all=true).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "old_string": { "type": "string" },
                            "new_string": { "type": "string" },
                            "replace_all": { "type": "boolean" }
                        },
                        "required": ["path", "old_string", "new_string"]
                    }
                }
            }),
            Self::WriteFile => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Create or overwrite a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }
                }
            }),
            Self::RunCommand => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Run shell command in workspace. background=true uses task_manage.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" },
                            "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300 },
                            "background": { "type": "boolean" },
                            "wait_secs": { "type": "integer", "minimum": 0, "maximum": 15 }
                        },
                        "required": ["command"]
                    }
                }
            }),
        }
    }
}

pub(crate) struct SmartNavContext<'a> {
    pub policy: ReadPolicy,
    pub cache: &'a mut NavCache,
    pub workspace_index: Option<&'a WorkspaceIndexHandle>,
}

pub(crate) struct ToolOutput {
    pub payload: Value,
    pub images: Vec<ToolImage>,
    pub nav_read_kind: Option<NavReadKind>,
    pub prebounded_json: bool,
}

impl ToolOutput {
    fn json(payload: Value) -> Self {
        Self {
            payload,
            images: Vec::new(),
            nav_read_kind: None,
            prebounded_json: false,
        }
    }

    fn structural(payload: Value, nav_read_kind: NavReadKind) -> Self {
        Self {
            payload,
            images: Vec::new(),
            nav_read_kind: Some(nav_read_kind),
            prebounded_json: true,
        }
    }
}

#[cfg(test)]
pub(crate) fn execute_with_images(
    tool: BuiltinTool,
    workspace: &Path,
    arguments: &Value,
    max_output_bytes: usize,
    cancel: &AtomicBool,
) -> Result<ToolOutput, String> {
    execute_with_nav(tool, workspace, arguments, max_output_bytes, cancel, None)
}

pub(crate) fn execute_with_nav(
    tool: BuiltinTool,
    workspace: &Path,
    arguments: &Value,
    max_output_bytes: usize,
    cancel: &AtomicBool,
    nav_ctx: Option<SmartNavContext<'_>>,
) -> Result<ToolOutput, String> {
    match tool {
        BuiltinTool::ReadFile => read_file(workspace, arguments, max_output_bytes, nav_ctx),
        BuiltinTool::GlobFiles => glob_files(workspace, arguments).map(ToolOutput::json),
        BuiltinTool::GrepFiles => {
            grep_files(workspace, arguments, max_output_bytes, cancel, nav_ctx)
                .map(ToolOutput::json)
        }
        BuiltinTool::EditFile => edit_file(workspace, arguments).map(ToolOutput::json),
        BuiltinTool::WriteFile => write_file(workspace, arguments).map(ToolOutput::json),
        BuiltinTool::RunCommand => {
            run_command(workspace, arguments, max_output_bytes, cancel).map(ToolOutput::json)
        }
    }
}

#[cfg(test)]
pub(crate) fn execute(
    tool: BuiltinTool,
    workspace: &Path,
    arguments: &Value,
    max_output_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    execute_with_images(tool, workspace, arguments, max_output_bytes, cancel).map(|out| out.payload)
}

pub(crate) fn truncate_output(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let marker_reserve = 96;
    if max_bytes <= marker_reserve + 16 {
        let end = floor_char_boundary(text, max_bytes);
        return (text[..end].to_owned(), true);
    }
    let budget = max_bytes - marker_reserve;
    let head_budget = (budget * 3) / 5;
    let tail_budget = budget - head_budget;
    let head_end = floor_char_boundary(text, head_budget);
    let tail_start = ceil_char_boundary(text, text.len().saturating_sub(tail_budget));
    if head_end >= tail_start {
        return (text.to_owned(), false);
    }
    let omitted = tail_start - head_end;
    let combined = format!(
        "{}\n... [truncated {omitted} bytes; narrow output or read with offset/limit] ...\n{}",
        &text[..head_end],
        &text[tail_start..]
    );
    (combined, true)
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// `/c/Users/me` as `C:\Users\me`: Git Bash prints absolute paths in the first
/// form, and the model passes them on to the file tools.
fn git_bash_drive_path(raw: &str) -> Option<String> {
    let rest = raw.strip_prefix('/')?;
    let mut chars = rest.chars();
    let drive = chars.next().filter(char::is_ascii_alphabetic)?;
    let tail = chars.as_str();
    (tail.is_empty() || tail.starts_with('/')).then(|| {
        format!(
            "{}:{}",
            drive.to_ascii_uppercase(),
            if tail.is_empty() { "/" } else { tail }
        )
        .replace('/', "\\")
    })
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

pub(crate) fn resolve_workspace_path(
    workspace: &Path,
    raw: &str,
    must_exist: bool,
) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("Path must be nonempty.".into());
    }
    let root = workspace
        .canonical()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;
    let drive_path = if cfg!(windows) {
        git_bash_drive_path(raw)
    } else {
        None
    };
    let input = drive_path.as_deref().map_or(Path::new(raw), Path::new);
    let candidate = if input.is_absolute() {
        input.to_path_buf()
    } else {
        root.join(input)
    };

    if candidate.exists() {
        let resolved = candidate
            .canonical()
            .map_err(|error| format!("Cannot resolve path {raw:?}: {error}."))?;
        if !resolved.starts_with(&root) {
            return Err(format!("Path {raw:?} escapes the workspace root."));
        }
        return Ok(resolved);
    }
    if must_exist {
        return Err(format!("Path {raw:?} does not exist."));
    }

    // For files that do not exist yet, normalize components and verify the deepest
    // existing ancestor stays inside the canonical workspace root.
    let mut normalized = PathBuf::new();
    for component in candidate.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(format!("Path {raw:?} escapes the workspace root."));
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let mut ancestor = normalized.as_path();
    let mut suffix = Vec::new();
    while !ancestor.exists() {
        let Some(name) = ancestor.file_name() else {
            return Err(format!("Path {raw:?} has no existing ancestor."));
        };
        suffix.push(name.to_owned());
        ancestor = ancestor
            .parent()
            .ok_or_else(|| format!("Path {raw:?} escapes the workspace root."))?;
    }
    let mut resolved = ancestor
        .canonical()
        .map_err(|error| format!("Cannot resolve parent of {raw:?}: {error}."))?;
    if !resolved.starts_with(&root) {
        return Err(format!("Path {raw:?} escapes the workspace root."));
    }
    for part in suffix.into_iter().rev() {
        resolved.push(part);
    }
    if !resolved.starts_with(&root) {
        return Err(format!("Path {raw:?} escapes the workspace root."));
    }
    Ok(resolved)
}

fn suggest_similar_workspace_paths(workspace: &Path, raw: &str, max_results: usize) -> Vec<String> {
    let Some(target_name) = Path::new(raw).file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    if target_name.is_empty() {
        return Vec::new();
    }
    let target_lower = target_name.to_ascii_lowercase();
    let Ok(root) = workspace.canonical() else {
        return Vec::new();
    };
    let mut matches = Vec::new();
    let mut visited = 0usize;
    const MAX_VISITED: usize = 8_000;
    let walker = ignore::WalkBuilder::new(&root)
        .hidden(false)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(true)
        .build();
    for entry in walker.flatten() {
        if visited >= MAX_VISITED {
            break;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        visited += 1;
        let matches_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase() == target_lower);
        if matches_name {
            if let Ok(rel) = path.strip_prefix(&root) {
                matches.push(rel.to_string_lossy().replace('\\', "/"));
                if matches.len() >= max_results {
                    break;
                }
            }
        }
    }
    matches.sort();
    matches
}

fn read_file(
    workspace: &Path,
    args: &Value,
    max_output_bytes: usize,
    nav_ctx: Option<SmartNavContext<'_>>,
) -> Result<ToolOutput, String> {
    let raw_path = args["path"]
        .as_str()
        .ok_or("read_file requires a string path.")?;
    let path = match resolve_workspace_path(workspace, raw_path, true) {
        Ok(p) => p,
        Err(err) => {
            let suggestions = suggest_similar_workspace_paths(workspace, raw_path, 3);
            if suggestions.is_empty() {
                return Err(err);
            }
            return Err(format!("{err} Did you mean: {}?", suggestions.join(", ")));
        }
    };
    if !path.is_file() {
        return Err(format!("Path {raw_path:?} is not a regular file."));
    }
    if should_read_as_image(&path) {
        let image: ImageAttachment = images::load_file(&path)?;
        let bytes = image.bytes.len();
        let mime_type = image.mime_type.clone();
        return Ok(ToolOutput {
            payload: json!({
                "path": raw_path,
                "kind": "image",
                "mime_type": mime_type,
                "bytes": bytes,
                "note": "Image attached below for visual inspection.",
            }),
            images: vec![ToolImage {
                source: format!("read_file ({raw_path})"),
                data: image,
            }],
            nav_read_kind: None,
            prebounded_json: false,
        });
    }

    let smart_active = nav_ctx.as_ref().is_some_and(|ctx| ctx.policy.is_smart());
    let selector = if smart_active {
        code_nav::parse_selector(args, DEFAULT_READ_LIMIT, MAX_READ_LIMIT)?
    } else {
        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_READ_LIMIT)
            .clamp(1, MAX_READ_LIMIT);
        ReadSelector::Lines { offset, limit }
    };

    let content = fs::read_to_string(&path)
        .map_err(|error| format!("Cannot read UTF-8 file {raw_path:?}: {error}."))?;
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    if let Some(ctx) = nav_ctx.filter(|ctx| ctx.policy.is_smart()) {
        let rel_path = workspace_rel_path(workspace, &path, raw_path);
        let imported_by = ctx
            .workspace_index
            .map(|idx| idx.imported_by(&rel_path))
            .unwrap_or_default();

        match &selector {
            ReadSelector::Symbol(query) => {
                let Some(nav) = ctx
                    .cache
                    .get_or_parse(workspace, &path, &rel_path, &content)
                else {
                    return Err(format!(
                        "Symbol lookup is not supported for {raw_path:?}; use offset and limit instead."
                    ));
                };
                match nav.lookup_symbol(query) {
                    SymbolMatch::Unique(decl) => {
                        let start_line = ctx
                            .cache
                            .take_symbol_cursor(&rel_path, &nav.rev_short, &decl.key)
                            .unwrap_or(decl.first_line);
                        let (payload, next_offset) = code_nav::render_symbol_payload_from_offset(
                            raw_path,
                            &nav,
                            decl,
                            &lines,
                            start_line,
                            &imported_by,
                            max_output_bytes,
                        );
                        if let Some(next) = next_offset {
                            ctx.cache
                                .set_symbol_cursor(&rel_path, &nav.rev_short, &decl.key, next);
                        }
                        return Ok(ToolOutput::structural(payload, NavReadKind::Symbol));
                    }
                    SymbolMatch::Ambiguous(candidates) => {
                        let payload =
                            code_nav::render_ambiguous_payload(raw_path, &nav, query, &candidates);
                        return Ok(ToolOutput::structural(payload, NavReadKind::Ambiguous));
                    }
                    SymbolMatch::Missing => {
                        if let Some(payload) = code_nav::render_symbol_text_fallback_payload(
                            raw_path,
                            &nav,
                            query,
                            &lines,
                            &imported_by,
                            max_output_bytes,
                        ) {
                            return Ok(ToolOutput::structural(payload, NavReadKind::Range));
                        }
                        let payload = code_nav::render_symbol_not_found_payload(
                            raw_path,
                            &nav,
                            query,
                            &imported_by,
                            max_output_bytes,
                        );
                        return Ok(ToolOutput::structural(
                            payload,
                            NavReadKind::UnresolvedSymbol,
                        ));
                    }
                }
            }
            ReadSelector::Outline => {
                if let Some(nav) = ctx
                    .cache
                    .get_or_parse(workspace, &path, &rel_path, &content)
                {
                    if !nav.declarations.is_empty() {
                        let payload = code_nav::render_outline_payload(
                            raw_path,
                            &nav,
                            &imported_by,
                            None,
                            max_output_bytes,
                        );
                        return Ok(ToolOutput::structural(payload, NavReadKind::Outline));
                    }
                }
            }
            ReadSelector::Auto => {
                if total_lines > code_nav::AUTO_OUTLINE_MIN_LINES
                    && content.len() > code_nav::AUTO_OUTLINE_MIN_BYTES
                {
                    if let Some(nav) = ctx
                        .cache
                        .get_or_parse(workspace, &path, &rel_path, &content)
                    {
                        if nav.declarations.len() >= code_nav::AUTO_OUTLINE_MIN_DECLS
                            && !ctx.cache.has_delivered_outline(&rel_path, &nav.rev_short)
                        {
                            let outline = code_nav::render_outline_payload(
                                raw_path,
                                &nav,
                                &imported_by,
                                None,
                                max_output_bytes,
                            );
                            let outline_bytes = outline.to_string().len();
                            let first_page_end = DEFAULT_READ_LIMIT.min(total_lines);
                            let first_page_bytes: usize = lines[..first_page_end]
                                .iter()
                                .map(|l| l.len() + 6)
                                .sum::<usize>()
                                .min(max_output_bytes);
                            if first_page_bytes > 0 && outline_bytes * 2 < first_page_bytes {
                                ctx.cache
                                    .record_outline_delivered(&rel_path, &nav.rev_short);
                                return Ok(ToolOutput::structural(outline, NavReadKind::Outline));
                            }
                        }
                    }
                }
            }
            ReadSelector::Lines { .. } => {}
        }
    }

    let (offset, limit) = match selector {
        ReadSelector::Lines { offset, limit } => (offset, limit),
        _ => (1, DEFAULT_READ_LIMIT),
    };
    let start_idx = offset.saturating_sub(1).min(total_lines);
    let end_idx = start_idx.saturating_add(limit).min(total_lines);
    let mut rendered = String::new();
    for (idx, line) in lines[start_idx..end_idx].iter().enumerate() {
        rendered.push_str(&format!("{}: {line}\n", start_idx + idx + 1));
    }
    let (content, truncated) = truncate_output(&rendered, max_output_bytes);
    let mut out = ToolOutput::json(json!({
        "path": raw_path,
        "offset": offset,
        "returned_lines": end_idx.saturating_sub(start_idx),
        "total_lines": total_lines,
        "truncated": truncated || end_idx < total_lines,
        "content": content,
    }));
    out.nav_read_kind = Some(NavReadKind::Range);
    Ok(out)
}

fn workspace_rel_path(workspace: &Path, abs_path: &Path, fallback: &str) -> String {
    workspace
        .canonical()
        .ok()
        .and_then(|root| abs_path.strip_prefix(&root).ok().map(Path::to_path_buf))
        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|| fallback.replace('\\', "/"))
}

fn should_read_as_image(path: &Path) -> bool {
    if images::is_image_extension(path) {
        return true;
    }
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut header = [0u8; 12];
    let Ok(n) = file.read(&mut header) else {
        return false;
    };
    images::sniff_mime(&header[..n]).is_some()
}

/// A glob with `/` between its parts. On Windows the model may write `\`.
fn glob_pattern(raw: &str) -> Cow<'_, str> {
    if cfg!(windows) && raw.contains('\\') {
        Cow::Owned(raw.replace('\\', "/"))
    } else {
        Cow::Borrowed(raw)
    }
}

fn glob_files(workspace: &Path, args: &Value) -> Result<Value, String> {
    let pattern = args["pattern"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(glob_pattern)
        .ok_or("glob_files requires a nonempty string pattern.")?;
    let pattern = pattern.as_ref();
    let base = match args.get("path").and_then(Value::as_str) {
        Some(sub) if !sub.trim().is_empty() => resolve_workspace_path(workspace, sub, true)?,
        _ => workspace
            .canonical()
            .map_err(|error| format!("Cannot resolve workspace root: {error}."))?,
    };
    let root = workspace
        .canonical()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;
    let matches = Mutex::new(Vec::new());
    let truncated = AtomicBool::new(false);
    let count = AtomicUsize::new(0);

    walk_builder(&base).build_parallel().run(|| {
        let root = &root;
        let matches = &matches;
        let truncated = &truncated;
        let count = &count;
        Box::new(move |entry| {
            let Ok(entry) = entry else {
                return WalkState::Continue;
            };
            if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                return WalkState::Continue;
            }
            let path = entry.path();
            let Ok(rel) = path.strip_prefix(root) else {
                return WalkState::Continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let hit = if pattern.contains('/') {
                path_glob_match(pattern, &rel_str)
            } else {
                simple_glob_match(pattern, &file_name) || path_glob_match(pattern, &rel_str)
            };
            if hit {
                let prev = count.fetch_add(1, Ordering::Relaxed);
                if prev >= MAX_GLOB_MATCHES {
                    truncated.store(true, Ordering::Relaxed);
                    return WalkState::Quit;
                }
                matches
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(rel_str);
            }
            WalkState::Continue
        })
    });

    let mut matches = matches
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    matches.sort();
    let is_truncated = truncated.load(Ordering::Relaxed) || matches.len() > MAX_GLOB_MATCHES;
    matches.truncate(MAX_GLOB_MATCHES);
    Ok(json!({
        "pattern": pattern,
        "count": matches.len(),
        "truncated": is_truncated,
        "files": matches,
    }))
}

fn grep_files(
    workspace: &Path,
    args: &Value,
    max_output_bytes: usize,
    cancel: &AtomicBool,
    mut nav_ctx: Option<SmartNavContext<'_>>,
) -> Result<Value, String> {
    if let Some(obj) = args.as_object() {
        let unknown: Vec<&str> = obj
            .keys()
            .map(String::as_str)
            .filter(|k| {
                !matches!(
                    *k,
                    "pattern" | "path" | "glob" | "case_insensitive" | "max_results"
                )
            })
            .collect();
        if !unknown.is_empty() {
            return Err(format!(
                "Unknown argument(s) for grep_files: {}. Supported arguments: pattern, path, glob, case_insensitive, max_results. Use read_file with offset/limit to inspect surrounding lines.",
                unknown.join(", ")
            ));
        }
    }
    let pattern = args["pattern"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("grep_files requires a nonempty pattern.")?;
    let glob_filter = args.get("glob").and_then(Value::as_str).map(glob_pattern);
    let glob_filter = glob_filter.as_deref();
    let case_insensitive = args
        .get("case_insensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_GREP_RESULTS)
        .clamp(1, MAX_GREP_RESULTS);
    let root = workspace
        .canonical()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;
    let target = match args.get("path").and_then(Value::as_str) {
        Some(sub) if !sub.trim().is_empty() => resolve_workspace_path(workspace, sub, true)?,
        _ => root.clone(),
    };

    let matcher = match RegexMatcherBuilder::new()
        .case_insensitive(case_insensitive)
        // `$` also ends a line before CRLF. The searcher is told the same below.
        .crlf(true)
        .build(pattern)
    {
        Ok(matcher) => matcher,
        Err(_) => RegexMatcherBuilder::new()
            .fixed_strings(true)
            .case_insensitive(case_insensitive)
            .crlf(true)
            .build(pattern)
            .map_err(|error| format!("Invalid search pattern {pattern:?}: {error}."))?,
    };

    let grouped: Mutex<BTreeMap<String, Vec<(u64, String)>>> = Mutex::new(BTreeMap::new());
    let hit_count = AtomicUsize::new(0);
    let truncated = AtomicBool::new(false);
    let cancelled = AtomicBool::new(false);

    let search_one = |path: &Path| -> WalkState {
        if cancel.load(Ordering::Relaxed) {
            cancelled.store(true, Ordering::Relaxed);
            return WalkState::Quit;
        }
        if hit_count.load(Ordering::Relaxed) >= max_results {
            truncated.store(true, Ordering::Relaxed);
            return WalkState::Quit;
        }
        let Ok(rel) = path.strip_prefix(&root) else {
            return WalkState::Continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if let Some(filter) = glob_filter {
            let file_name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let matched = if filter.contains('/') {
                path_glob_match(filter, &rel_str)
            } else {
                simple_glob_match(filter, &file_name) || path_glob_match(filter, &rel_str)
            };
            if !matched {
                return WalkState::Continue;
            }
        }
        let Ok(meta) = path.metadata() else {
            return WalkState::Continue;
        };
        if meta.len() > MAX_GREP_FILE_BYTES {
            return WalkState::Continue;
        }

        let mut file_hits: Vec<(u64, String)> = Vec::new();
        let mut searcher = SearcherBuilder::new()
            .binary_detection(BinaryDetection::quit(b'\x00'))
            .line_terminator(LineTerminator::crlf())
            .line_number(true)
            .build();
        let _ = searcher.search_path(
            &matcher,
            path,
            UTF8(|line_num, line| {
                if cancel.load(Ordering::Relaxed) {
                    cancelled.store(true, Ordering::Relaxed);
                    return Ok(false);
                }
                let prev = hit_count.fetch_add(1, Ordering::Relaxed);
                if prev >= max_results {
                    hit_count.store(max_results, Ordering::Relaxed);
                    truncated.store(true, Ordering::Relaxed);
                    return Ok(false);
                }
                let clean = line.trim_end_matches(['\r', '\n']);
                file_hits.push((line_num, clean.to_owned()));
                if prev + 1 >= max_results {
                    truncated.store(true, Ordering::Relaxed);
                    return Ok(false);
                }
                Ok(true)
            }),
        );
        if !file_hits.is_empty() {
            grouped
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(rel_str)
                .or_default()
                .extend(file_hits);
        }
        if cancelled.load(Ordering::Relaxed) || truncated.load(Ordering::Relaxed) {
            WalkState::Quit
        } else {
            WalkState::Continue
        }
    };

    if target.is_file() {
        let _ = search_one(&target);
    } else {
        walk_builder(&target).build_parallel().run(|| {
            let search_one = &search_one;
            Box::new(move |entry| {
                let Ok(entry) = entry else {
                    return WalkState::Continue;
                };
                if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                    return WalkState::Continue;
                }
                search_one(entry.path())
            })
        });
    }

    if cancelled.load(Ordering::Relaxed) {
        return Err("cancelled: grep interrupted.".into());
    }

    let grouped = grouped
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut rendered_blocks = Vec::with_capacity(grouped.len());
    let mut total_matches = 0usize;
    for (rel_path, mut lines) in grouped {
        lines.sort_by_key(|(line_num, _)| *line_num);
        let file_nav = nav_ctx
            .as_mut()
            .filter(|ctx| ctx.policy.is_smart())
            .and_then(|ctx| {
                let abs = root.join(&rel_path);
                let src = fs::read_to_string(&abs).ok()?;
                ctx.cache.get_or_parse(&root, &abs, &rel_path, &src)
            });
        let mut block = String::from(&rel_path);
        for (line_num, line) in lines {
            total_matches += 1;
            let enclosing = file_nav
                .as_ref()
                .and_then(|nav| nav.enclosing_decl(line_num as usize))
                .map(|decl| {
                    format!(
                        "  [in {} L{}-L{}]",
                        decl.key, decl.first_line, decl.last_line
                    )
                })
                .unwrap_or_default();
            block.push_str(&format!("\n  {line_num}: {line}{enclosing}"));
        }
        rendered_blocks.push(block);
    }
    let joined = rendered_blocks.join("\n");
    let (rendered, bytes_truncated) = truncate_output(&joined, max_output_bytes);
    Ok(json!({
        "pattern": pattern,
        "matches": total_matches,
        "truncated": truncated.load(Ordering::Relaxed) || bytes_truncated,
        "output": rendered,
    }))
}

fn edit_file(workspace: &Path, args: &Value) -> Result<Value, String> {
    let raw_path = args["path"]
        .as_str()
        .ok_or("edit_file requires a string path.")?;
    let old_string = args["old_string"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("edit_file requires a nonempty old_string.")?;
    let new_string = args["new_string"]
        .as_str()
        .ok_or("edit_file requires a string new_string.")?;
    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let path = resolve_workspace_path(workspace, raw_path, true)?;
    let original = fs::read_to_string(&path)
        .map_err(|error| format!("Cannot read UTF-8 file {raw_path:?}: {error}."))?;
    // read_file shows lines without their endings, so the model writes LF.
    let (old_string, new_string) = if uses_crlf(&original) {
        (to_crlf(old_string), to_crlf(new_string))
    } else {
        (Cow::Borrowed(old_string), Cow::Borrowed(new_string))
    };
    let (old_string, new_string) = (old_string.as_ref(), new_string.as_ref());
    let occurrences = original.matches(old_string).count();
    if occurrences == 0 {
        return Err(diagnose_edit_miss(raw_path, &original, old_string));
    }
    if occurrences > 1 && !replace_all {
        return Err(format!(
            "old_string matched {occurrences} times in {raw_path:?}. Provide more surrounding context or set replace_all = true."
        ));
    }
    let updated = if replace_all {
        original.replace(old_string, new_string)
    } else {
        original.replacen(old_string, new_string, 1)
    };
    fs::write(&path, updated.as_bytes())
        .map_err(|error| format!("Cannot write updated file {raw_path:?}: {error}."))?;
    Ok(json!({
        "path": raw_path,
        "replacements": if replace_all { occurrences } else { 1 },
    }))
}

fn write_file(workspace: &Path, args: &Value) -> Result<Value, String> {
    let raw_path = args["path"]
        .as_str()
        .ok_or("write_file requires a string path.")?;
    let content = args["content"]
        .as_str()
        .ok_or("write_file requires string content.")?;
    let path = resolve_workspace_path(workspace, raw_path, false)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            format!("Cannot create parent directory for {raw_path:?}: {error}.")
        })?;
    }
    // A rewritten file keeps the line endings it had.
    let content = match fs::read_to_string(&path) {
        Ok(existing) if uses_crlf(&existing) => to_crlf(content),
        _ => Cow::Borrowed(content),
    };
    fs::write(&path, content.as_bytes())
        .map_err(|error| format!("Cannot write {raw_path:?}: {error}."))?;
    Ok(json!({
        "path": raw_path,
        "bytes": content.len(),
    }))
}

/// Whether every line of `text` ends in CRLF. Files with mixed endings are
/// edited byte for byte.
fn uses_crlf(text: &str) -> bool {
    let line_feeds = text.bytes().filter(|&byte| byte == b'\n').count();
    line_feeds > 0 && text.matches("\r\n").count() == line_feeds
}

fn to_crlf(text: &str) -> Cow<'_, str> {
    if !text.contains('\n') {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.replace("\r\n", "\n").replace('\n', "\r\n"))
}

/// A process that runs `command` in the shell the model's commands use.
pub(crate) fn shell_command(command: &str, login_shell: bool) -> Command {
    crate::shell::current().command(command, login_shell)
}

fn run_command(
    workspace: &Path,
    args: &Value,
    max_output_bytes: usize,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    let command_text = args["command"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("run_command requires a nonempty command string.")?;
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_CMD_TIMEOUT_SECS)
        .clamp(1, MAX_CMD_TIMEOUT_SECS);
    let root = workspace
        .canonical()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;

    let effective_command = maybe_rewrite_with_rtk(command_text);
    let mut cmd = shell_command(effective_command.as_ref(), false);
    cmd.current_dir(&root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .spawn()
        .map_err(|error| format!("Cannot launch command: {error}."))?;

    let cap = max_output_bytes.saturating_mul(4).max(65_536);
    let started = Instant::now();
    let last_output_ms = Arc::new(AtomicU64::new(0));
    let (reading, read) = mpsc::channel::<()>();
    let stdout_kept = keep_output(
        child.stdout.take(),
        cap,
        started,
        Arc::clone(&last_output_ms),
        reading.clone(),
    );
    let stderr_kept = keep_output(
        child.stderr.take(),
        cap,
        started,
        Arc::clone(&last_output_ms),
        reading,
    );

    let idle_hang_ms = test_idle_hang_millis();
    let deadline = started + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let mut idle_after_test_summary = false;
    let mut last_summary_check_ms: u64 = 0;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            kill_with_children(&mut child);
            return Err("cancelled: command interrupted.".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    timed_out = true;
                    kill_with_children(&mut child);
                    break None;
                }
                if idle_hang_ms > 0 {
                    let elapsed_ms = now.duration_since(started).as_millis() as u64;
                    let last_ms = last_output_ms.load(Ordering::Relaxed);
                    if last_ms > 0
                        && elapsed_ms.saturating_sub(last_ms) >= idle_hang_ms
                        && elapsed_ms.saturating_sub(last_summary_check_ms) >= 250
                    {
                        last_summary_check_ms = elapsed_ms;
                        let out_has_summary = has_completed_test_summary(&String::from_utf8_lossy(
                            &stdout_kept.lock().unwrap_or_else(|p| p.into_inner()),
                        ));
                        let err_has_summary = !out_has_summary
                            && has_completed_test_summary(&String::from_utf8_lossy(
                                &stderr_kept.lock().unwrap_or_else(|p| p.into_inner()),
                            ));
                        if out_has_summary || err_has_summary {
                            timed_out = true;
                            idle_after_test_summary = true;
                            kill_with_children(&mut child);
                            break None;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(error) => return Err(format!("Failed waiting for command: {error}.")),
        }
    };

    // A process the command left running can hold its output open: do not wait for it.
    let _ = read.recv_timeout(LEFT_RUNNING_WAIT);
    let taken = |kept: &Mutex<Vec<u8>>| {
        let bytes =
            std::mem::take(&mut *kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let stdout_raw = taken(&stdout_kept);
    let stderr_raw = taken(&stderr_kept);
    let half = (max_output_bytes / 2).max(256);
    let (stdout, out_trunc) = truncate_output(&stdout_raw, half);
    let (stderr, err_trunc) = truncate_output(&stderr_raw, half);
    let mut payload = json!({
        "exit_code": status.and_then(|s| s.code()),
        "timed_out": timed_out,
        "truncated": out_trunc || err_trunc,
        "stdout": stdout,
        "stderr": stderr,
    });
    if idle_after_test_summary {
        payload["idle_after_test_summary"] = json!(true);
        payload["hint"] = json!(
            "Tests printed a completion summary and then stayed idle with open handles; process was terminated early. Re-run with --exit (mocha), --watchAll=false (jest), --run (vitest), or --single-run (karma) to exit cleanly."
        );
    } else if timed_out && looks_like_test_command(command_text) {
        payload["hint"] = json!(format!(
            "Command timed out after {timeout_secs}s. If the test runner hung in watch mode or on open handles, re-run with --exit (mocha), --watchAll=false (jest), --run (vitest), or --single-run (karma), or target a single test file."
        ));
    }
    Ok(payload)
}

fn test_idle_hang_millis() -> u64 {
    if let Ok(raw) = std::env::var("TURNQ_TEST_IDLE_HANG_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            return secs.saturating_mul(1000);
        }
    }
    DEFAULT_TEST_IDLE_HANG_SECS * 1000
}

fn looks_like_test_command(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    [
        "mocha",
        "jest",
        "vitest",
        "karma",
        "run test",
        "npm test",
        "yarn test",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Detect clear end-of-run test-runner summary markers (Mocha, Jest, Vitest, Karma)
/// so a test process that finished printing results and then hung on open handles
/// can be terminated cleanly instead of burning the entire 300s timeout.
fn has_completed_test_summary(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let tail_start = text.len().saturating_sub(8192);
    let mut start = tail_start;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    let tail = &text[start..];
    for raw_line in tail.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // Jest / Vitest
        if line.starts_with("Test Suites:")
            || line.starts_with("Ran all test suites")
            || (line.starts_with("Test Files")
                && (line.contains("passed") || line.contains("failed")))
        {
            return true;
        }
        // Karma
        if line.starts_with("TOTAL:") && (line.contains("SUCCESS") || line.contains("FAILED")) {
            return true;
        }
        // Mocha: e.g. "12 passing (3s)" or "1 failing"
        let mut parts = line.split_whitespace();
        if let (Some(first), Some(second)) = (parts.next(), parts.next()) {
            if !first.is_empty()
                && first.bytes().all(|b| b.is_ascii_digit())
                && (second == "passing" || second == "failing")
            {
                return true;
            }
        }
    }
    false
}

/// Build an actionable error message when `edit_file`'s `old_string` is not found:
/// preserves the exact `old_string was not found in ...` prefix, notes CRLF mismatch,
/// and returns the closest line-numbered window in the file so the model can fix
/// whitespace/context drift on the very next call instead of looping.
fn diagnose_edit_miss(raw_path: &str, original: &str, old_string: &str) -> String {
    let base = format!("old_string was not found in {raw_path:?}.");
    let orig_lines: Vec<&str> = original.lines().collect();
    if orig_lines.is_empty() {
        return format!("{base} File is empty.");
    }
    let mut notes = Vec::new();
    let orig_crlf = original.contains("\r\n");
    let old_crlf = old_string.contains("\r\n");
    if orig_crlf != old_crlf {
        notes.push(if orig_crlf {
            "Note: file uses CRLF (\\r\\n) line endings while old_string uses LF (\\n).".to_owned()
        } else {
            "Note: file uses LF (\\n) line endings while old_string uses CRLF (\\r\\n).".to_owned()
        });
    }

    let old_lines: Vec<&str> = old_string.lines().collect();
    let old_trimmed: Vec<&str> = old_lines.iter().map(|l| l.trim()).collect();
    let max_scan = orig_lines.len().min(50_000);

    // 1. Exact trimmed multi-line sequence match (catches indentation/trailing-space drift).
    let mut best_range: Option<(usize, usize, bool)> = None; // (start_idx, len, trimmed_exact)
    if !old_trimmed.is_empty() && old_trimmed.len() <= max_scan {
        for i in 0..=(max_scan - old_trimmed.len()) {
            if orig_lines[i].trim() == old_trimmed[0]
                && (0..old_trimmed.len()).all(|j| orig_lines[i + j].trim() == old_trimmed[j])
            {
                best_range = Some((i, old_trimmed.len(), true));
                break;
            }
        }
    }

    // 2. Otherwise score windows around the longest non-empty anchor lines of old_string.
    if best_range.is_none() {
        let mut anchors: Vec<(usize, &str)> = old_trimmed
            .iter()
            .enumerate()
            .filter(|(_, l)| l.len() >= 4)
            .map(|(idx, l)| (idx, *l))
            .collect();
        anchors.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
        anchors.truncate(6);

        let old_nonempty: Vec<&str> = old_trimmed
            .iter()
            .copied()
            .filter(|l| !l.is_empty())
            .collect();
        let win_len = old_lines.len().clamp(1, 20);
        let mut best_score = 0usize;
        let mut best_start = 0usize;

        for (anchor_rel, anchor_text) in &anchors {
            for (idx, line) in orig_lines[..max_scan].iter().enumerate() {
                let lt = line.trim();
                if lt == *anchor_text || (anchor_text.len() >= 10 && lt.contains(anchor_text)) {
                    let start = idx.saturating_sub(*anchor_rel);
                    let end = (start + win_len).min(max_scan);
                    let mut score = 2; // anchor hit
                    for ol in &old_nonempty {
                        if orig_lines[start..end].iter().any(|fl| {
                            let ft = fl.trim();
                            ft == *ol || (ol.len() >= 10 && ft.contains(ol))
                        }) {
                            score += 3;
                        }
                    }
                    if score > best_score {
                        best_score = score;
                        best_start = start;
                    }
                }
            }
        }
        if best_score > 0 {
            best_range = Some((best_start, win_len, false));
        }
    }

    let Some((match_start, match_len, trimmed_exact)) = best_range else {
        let note_str = if notes.is_empty() {
            String::new()
        } else {
            format!(" {}", notes.join(" "))
        };
        return format!(
            "{base}{note_str} File has {} lines and none matched old_string. Use read_file or grep_files to inspect the current file.",
            orig_lines.len()
        );
    };

    if trimmed_exact {
        notes.push(
            "Note: lines match after trimming whitespace; check exact leading indentation or trailing spaces."
                .to_owned(),
        );
    }
    let ctx_start = match_start.saturating_sub(2);
    let ctx_end = (match_start + match_len + 2)
        .min(orig_lines.len())
        .min(ctx_start + 18);

    let mut snippet = String::new();
    for (idx, line) in orig_lines[ctx_start..ctx_end].iter().enumerate() {
        let entry = format!("  {}: {}\n", ctx_start + idx + 1, line);
        if snippet.len() + entry.len() > 2048 {
            snippet.push_str("  ... [truncated]\n");
            break;
        }
        snippet.push_str(&entry);
    }

    let note_block = if notes.is_empty() {
        String::new()
    } else {
        format!("\n{}", notes.join("\n"))
    };
    format!(
        "{base}{note_block}\nClosest lines in {raw_path:?} (L{}-L{} of {}; copy exact indentation/text into old_string or call read_file with offset={}):\n{}",
        ctx_start + 1,
        ctx_end,
        orig_lines.len(),
        ctx_start + 1,
        snippet.trim_end()
    )
}

/// Reads a pipe to its end on its own thread and keeps the first `cap` bytes, so
/// a command that prints more is not cut off by a closed pipe. The sender is
/// dropped when the pipe ends.
fn keep_output(
    pipe: Option<impl Read + Send + 'static>,
    cap: usize,
    started: Instant,
    last_output_ms: Arc<AtomicU64>,
    reading: mpsc::Sender<()>,
) -> Arc<Mutex<Vec<u8>>> {
    let kept = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&kept);
    std::thread::spawn(move || {
        let _reading = reading;
        let Some(mut pipe) = pipe else {
            return;
        };
        let mut chunk = [0_u8; 16 * 1024];
        while let Ok(read) = pipe.read(&mut chunk) {
            if read == 0 {
                break;
            }
            let elapsed = started.elapsed().as_millis().max(1) as u64;
            last_output_ms.store(elapsed, Ordering::Relaxed);
            let mut kept = sink.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let room = cap.saturating_sub(kept.len()).min(read);
            kept.extend_from_slice(&chunk[..room]);
        }
    });
    kept
}

/// Kills a command with the processes it started. The command is a shell, and
/// killing only the shell leaves the rest running with its output still open.
/// On Unix the command has to run in its own process group.
pub(crate) fn kill_with_children(child: &mut Child) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", "--", &format!("-{}", child.id())])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/T", "/F", "/PID", &child.id().to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn rtk_binary() -> Option<PathBuf> {
    if std::env::var("TURNQ_NO_RTK").ok().as_deref() == Some("1") {
        return None;
    }
    if let Some(custom) = std::env::var_os("TURNQ_RTK_BIN") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    if cfg!(test) {
        return None;
    }
    static HAS_RTK: OnceLock<bool> = OnceLock::new();
    let available = *HAS_RTK.get_or_init(|| {
        Command::new("rtk")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    });
    available.then(|| PathBuf::from("rtk"))
}

fn maybe_rewrite_with_rtk(command_text: &str) -> Cow<'_, str> {
    let rtk = rtk_binary();
    maybe_rewrite_with_rtk_bin(command_text, rtk.as_deref())
}

fn maybe_rewrite_with_rtk_bin<'a>(command_text: &'a str, rtk: Option<&Path>) -> Cow<'a, str> {
    let trimmed = command_text.trim_start();
    if trimmed.is_empty() || trimmed.starts_with("rtk ") || trimmed == "rtk" {
        return Cow::Borrowed(command_text);
    }
    let Some(rtk) = rtk else {
        return Cow::Borrowed(command_text);
    };
    let Ok(output) = Command::new(rtk)
        .args(["rewrite", command_text])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    else {
        return Cow::Borrowed(command_text);
    };
    // rtk rewrite exits with 0 or 3 when a token-saving rewrite applies,
    // and exits with 1 when the command should run unchanged.
    if !matches!(output.status.code(), Some(0 | 3)) {
        return Cow::Borrowed(command_text);
    }
    let rewritten = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if rewritten.is_empty() {
        return Cow::Borrowed(command_text);
    }
    Cow::Owned(rewritten)
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "node_modules" | "target" | ".next" | "dist" | "__pycache__" | ".venv" | "venv"
    )
}

fn walk_builder(base: &Path) -> WalkBuilder {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let mut builder = WalkBuilder::new(base);
    builder
        .hidden(false)
        .follow_links(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .require_git(false)
        .threads(threads)
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                let name = entry.file_name().to_string_lossy();
                return !should_skip_dir(&name);
            }
            true
        });
    builder
}

pub(crate) fn simple_glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let (mut star_pi, mut star_ti) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn path_glob_match(pattern: &str, path: &str) -> bool {
    let pat_parts: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
    let path_parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match_segments(&pat_parts, &path_parts)
}

fn match_segments(pat: &[&str], path: &[&str]) -> bool {
    match (pat.first(), path.first()) {
        (None, None) => true,
        (Some(&"**"), _) => {
            match_segments(&pat[1..], path) || (!path.is_empty() && match_segments(pat, &path[1..]))
        }
        (Some(p), Some(s)) => simple_glob_match(p, s) && match_segments(&pat[1..], &path[1..]),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let mut rand = [0u8; 8];
            getrandom::fill(&mut rand).unwrap();
            let dir = std::env::temp_dir()
                .join(format!("turnq-coding-tools-{}", u64::from_ne_bytes(rand)));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn confines_paths_to_workspace_and_supports_read_edit_write_glob_grep() {
        let dir = TempDir::new();
        let cancel = AtomicBool::new(false);
        // Escape attempt must be rejected.
        assert!(resolve_workspace_path(&dir.0, "../escape.txt", false).is_err());

        // write_file + read_file
        execute(
            BuiltinTool::WriteFile,
            &dir.0,
            &json!({"path": "src/app.ts", "content": "export const x = 1;\nexport const y = 2;\n"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        let read = execute(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/app.ts", "offset": 1, "limit": 10}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert!(read["content"]
            .as_str()
            .unwrap()
            .contains("1: export const x = 1;"));

        // edit_file unique replacement
        execute(
            BuiltinTool::EditFile,
            &dir.0,
            &json!({"path": "src/app.ts", "old_string": "x = 1", "new_string": "x = 42"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert!(fs::read_to_string(dir.0.join("src/app.ts"))
            .unwrap()
            .contains("x = 42"));

        // glob_files & grep_files
        let globbed = execute(
            BuiltinTool::GlobFiles,
            &dir.0,
            &json!({"pattern": "**/*.ts"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(globbed["files"], json!(["src/app.ts"]));

        let grepped = execute(
            BuiltinTool::GrepFiles,
            &dir.0,
            &json!({"pattern": "x = 42", "glob": "*.ts"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(grepped["matches"], 1);
    }

    #[test]
    fn truncates_large_output_preserving_head_and_tail() {
        let large = format!("HEAD-{}-TAIL", "a".repeat(20_000));
        let (out, truncated) = truncate_output(&large, 1024);
        assert!(truncated);
        assert!(out.starts_with("HEAD-"));
        assert!(out.ends_with("-TAIL"));
        assert!(out.contains("truncated"));
        assert!(out.len() <= 1024 + 40);
    }

    #[test]
    fn run_command_executes_and_enforces_timeout() {
        let dir = TempDir::new();
        let cancel = AtomicBool::new(false);
        let ok = execute(
            BuiltinTool::RunCommand,
            &dir.0,
            &json!({"command": "echo kern-ready"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(ok["exit_code"], 0);
        assert!(ok["stdout"].as_str().unwrap().contains("kern-ready"));
    }

    #[test]
    fn reads_git_bash_drive_paths() {
        assert_eq!(
            git_bash_drive_path("/c/Users/me/proj/src/a.ts").as_deref(),
            Some(r"C:\Users\me\proj\src\a.ts")
        );
        assert_eq!(git_bash_drive_path("/d").as_deref(), Some(r"D:\"));
        assert_eq!(git_bash_drive_path("/usr/bin/env"), None);
        assert_eq!(git_bash_drive_path("src/a.ts"), None);
        assert_eq!(git_bash_drive_path("/"), None);
    }

    #[test]
    fn run_command_starts_in_the_workspace() {
        let dir = TempDir::new();
        fs::write(dir.0.join("only-in-the-workspace.txt"), "x").unwrap();
        let listed = execute(
            BuiltinTool::RunCommand,
            &dir.0,
            &json!({"command": if cfg!(windows) { "dir" } else { "ls" }}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(
            listed["stdout"]
                .as_str()
                .unwrap()
                .contains("only-in-the-workspace.txt"),
            "got: {listed}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_command_stops_at_its_time_limit_with_everything_it_started() {
        let dir = TempDir::new();
        let started = Instant::now();
        let result = execute(
            BuiltinTool::RunCommand,
            &dir.0,
            &json!({"command": "echo started; sleep 30 & wait", "timeout_secs": 1}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(started.elapsed() < Duration::from_secs(10), "{result}");
        assert_eq!(result["timed_out"], true);
        assert_eq!(result["stdout"], "started\n");
    }

    #[cfg(unix)]
    #[test]
    fn run_command_does_not_wait_for_a_process_it_left_running() {
        let dir = TempDir::new();
        let started = Instant::now();
        let result = execute(
            BuiltinTool::RunCommand,
            &dir.0,
            &json!({"command": "sleep 20 & echo started"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(started.elapsed() < Duration::from_secs(10), "{result}");
        assert_eq!(
            (&result["exit_code"], &result["timed_out"]),
            (&json!(0), &json!(false))
        );
        assert_eq!(result["stdout"], "started\n");
    }

    #[cfg(unix)]
    #[test]
    fn run_command_lets_a_command_end_that_prints_more_than_is_kept() {
        let dir = TempDir::new();
        let result = execute(
            BuiltinTool::RunCommand,
            &dir.0,
            &json!({"command": "seq 1 200000 && echo finished >&2"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(result["exit_code"], 0, "{}", result["stderr"]);
        assert_eq!(result["stderr"], "finished\n");
        assert_eq!(result["truncated"], true);
    }

    #[test]
    fn grep_files_supports_regex_literal_fallback_gitignore_and_grouped_output() {
        let dir = TempDir::new();
        let cancel = AtomicBool::new(false);
        fs::write(dir.0.join(".gitignore"), "ignored.css\n").unwrap();
        fs::write(
            dir.0.join("app.css"),
            ".card {\n  display: flex;\n  display: grid;\n  calc(1 + 2)\n}\n",
        )
        .unwrap();
        fs::write(dir.0.join("ignored.css"), ".secret { display: flex; }\n").unwrap();

        let err = execute(
            BuiltinTool::GrepFiles,
            &dir.0,
            &json!({"pattern": "display", "glob": "*.css", "context": 3}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap_err();
        assert!(
            err.contains("Unknown argument(s) for grep_files: context"),
            "{err}"
        );
        assert!(err.contains("read_file"), "{err}");

        // Regex search works natively, skips .gitignore entries, and groups hits by file.
        let regex_hit = execute(
            BuiltinTool::GrepFiles,
            &dir.0,
            &json!({"pattern": "display:\\s*(flex|grid)", "glob": "*.css"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(regex_hit["matches"], 2);
        let out = regex_hit["output"].as_str().unwrap();
        assert_eq!(out, "app.css\n  2:   display: flex;\n  3:   display: grid;");

        // Invalid regex syntax falls back cleanly to literal matching.
        let literal_fallback = execute(
            BuiltinTool::GrepFiles,
            &dir.0,
            &json!({"pattern": "calc(1 +", "glob": "*.css"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(literal_fallback["matches"], 1);
        assert!(literal_fallback["output"]
            .as_str()
            .unwrap()
            .contains("4:   calc(1 + 2)"));

        // glob_files also respects .gitignore.
        let globbed = execute(
            BuiltinTool::GlobFiles,
            &dir.0,
            &json!({"pattern": "*.css"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(globbed["files"], json!(["app.css"]));
    }

    #[cfg(unix)]
    #[test]
    fn rtk_rewrite_handles_exit_0_exit_3_and_fallback() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new();
        let fake_rtk = dir.0.join("fake-rtk.sh");
        fs::write(
            &fake_rtk,
            r#"#!/bin/sh
case "$2" in
  "git status")
    printf 'echo rewritten-exit-0\n'
    exit 0
    ;;
  "cargo test")
    printf 'echo rewritten-exit-3\n'
    exit 3
    ;;
  *)
    exit 1
    ;;
esac
"#,
        )
        .unwrap();
        fs::set_permissions(&fake_rtk, fs::Permissions::from_mode(0o755)).unwrap();

        assert_eq!(
            maybe_rewrite_with_rtk_bin("git status", Some(&fake_rtk)).as_ref(),
            "echo rewritten-exit-0"
        );
        assert_eq!(
            maybe_rewrite_with_rtk_bin("cargo test", Some(&fake_rtk)).as_ref(),
            "echo rewritten-exit-3"
        );
        assert_eq!(
            maybe_rewrite_with_rtk_bin("echo untouched", Some(&fake_rtk)).as_ref(),
            "echo untouched"
        );
        assert_eq!(
            maybe_rewrite_with_rtk_bin("rtk git status", Some(&fake_rtk)).as_ref(),
            "rtk git status"
        );
        assert_eq!(
            maybe_rewrite_with_rtk_bin("git status", None).as_ref(),
            "git status"
        );
    }

    #[test]
    fn read_file_reads_workspace_images_for_visual_inspection_and_keeps_svg_as_text() {
        let dir = TempDir::new();
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        let shot = dir.0.join("screen.png");
        fs::write(&shot, png).unwrap();
        let magic_only = dir.0.join("captured.bin");
        fs::write(&magic_only, png).unwrap();
        let svg = dir.0.join("icon.svg");
        fs::write(&svg, "<svg></svg>\n").unwrap();
        let cancel = AtomicBool::new(false);

        let out = execute_with_images(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "screen.png"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(out.payload["kind"], "image");
        assert_eq!(out.payload["mime_type"], "image/png");
        assert_eq!(out.payload["bytes"], png.len());
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].data.mime_type, "image/png");
        assert_eq!(out.images[0].data.bytes, png);

        // Magic-byte sniffing also handles image files saved without an image extension.
        let sniffed = execute_with_images(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "captured.bin"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert_eq!(sniffed.payload["kind"], "image");
        assert_eq!(sniffed.images.len(), 1);

        // SVG stays UTF-8 text so the model can read and edit its markup directly.
        let svg_out = execute_with_images(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "icon.svg"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap();
        assert!(svg_out.images.is_empty());
        assert_eq!(svg_out.payload["content"], "1: <svg></svg>\n");

        // Workspace confinement still blocks reading images outside the workspace root.
        assert!(execute_with_images(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "../outside.png"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .is_err());
    }

    #[cfg(feature = "smart-nav-treesitter")]
    #[test]
    fn smart_read_auto_outline_symbol_and_enclosing_grep() {
        let dir = TempDir::new();
        let cancel = AtomicBool::new(false);
        let mut cache = NavCache::default();

        // Small file (<= 250 lines) must return raw lines even in SmartV1 mode.
        fs::write(dir.0.join("small.rs"), "pub fn tiny() -> i32 { 42 }\n").unwrap();
        let small = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "small.rs"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(small.nav_read_kind, Some(NavReadKind::Range));
        assert_eq!(small.payload["content"], "1: pub fn tiny() -> i32 { 42 }\n");

        // Large file (> 250 lines and > 6 KiB) auto-outlines on bare path.
        let mut large =
            String::from("pub struct Worker {\n    active: bool,\n}\n\nimpl Worker {\n");
        for i in 0..20 {
            large.push_str(&format!("    pub fn helper_{i}(&self) -> usize {{\n"));
            for j in 0..14 {
                large.push_str(&format!(
                    "        let padded_step_{j}_value = {i} + {j} + 123456;\n"
                ));
            }
            large.push_str("        padded_step_0_value\n    }\n");
        }
        large.push_str(
            "    pub fn target_method(&self) -> bool {\n        let needle = \"FIND_ME_HERE\";\n        !needle.is_empty() && self.active\n    }\n}\n",
        );
        fs::write(dir.0.join("worker.rs"), &large).unwrap();

        let outline = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "worker.rs"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(outline.nav_read_kind, Some(NavReadKind::Outline));
        assert!(outline.prebounded_json);
        assert_eq!(outline.payload["kind"], "outline");
        assert!(outline.payload["content"]
            .as_str()
            .unwrap()
            .contains("Worker::target_method"));

        // Direct symbol read returns exact method source.
        let sym = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "worker.rs", "symbol": "Worker::target_method"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(sym.nav_read_kind, Some(NavReadKind::Symbol));
        assert_eq!(sym.payload["kind"], "source");
        assert_eq!(sym.payload["symbol"], "Worker::target_method");
        assert!(sym.payload["content"]
            .as_str()
            .unwrap()
            .contains("FIND_ME_HERE"));

        // Explicit offset/limit always returns raw lines.
        let raw = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "worker.rs", "offset": 1, "limit": 3}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(raw.nav_read_kind, Some(NavReadKind::Range));
        assert_eq!(raw.payload["returned_lines"], 3);

        // Smart grep annotates the enclosing symbol on each hit.
        let grep_smart = execute_with_nav(
            BuiltinTool::GrepFiles,
            &dir.0,
            &json!({"pattern": "FIND_ME_HERE"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        let smart_out = grep_smart.payload["output"].as_str().unwrap();
        assert!(
            smart_out.contains("[in Worker::target_method L"),
            "expected enclosing symbol tag, got: {smart_out}"
        );

        // Legacy grep stays untouched.
        let grep_legacy = execute_with_nav(
            BuiltinTool::GrepFiles,
            &dir.0,
            &json!({"pattern": "FIND_ME_HERE"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::Legacy,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert!(!grep_legacy.payload["output"]
            .as_str()
            .unwrap()
            .contains("[in Worker::target_method"));
    }

    #[test]
    fn smart_nav_prevents_read_file_loops_via_text_fallback_outline_fallback_symbol_paging_and_path_hints(
    ) {
        let dir = TempDir::new();
        let nested = dir.0.join("src/terminalContrib/links");
        fs::create_dir_all(&nested).unwrap();
        let mut src = String::from("import { buildFullPath } from './core';\n\n");
        src.push_str("export function hugeMethod(x) {\n");
        for i in 1..=160 {
            src.push_str(&format!(
                "  const step_{i} = buildFullPath(x, {i}); // padding line for size\n"
            ));
        }
        src.push_str("  return step_160;\n}\n\n");
        for i in 0..25 {
            src.push_str(&format!(
                "export function helper_{i}() {{\n  // helper body line A\n  // helper body line B\n  return {i};\n}}\n"
            ));
        }
        src.push_str("\ndescribe('brokenLinks', () => {\n  it('should not warn on anchor', () => {\n    expect(true).toBe(true);\n  });\n});\n");
        fs::write(nested.join("terminalLinkParsing.js"), &src).unwrap();

        let mut cache = crate::code_nav::NavCache::default();
        let cancel = AtomicBool::new(false);

        // 1. Missing AST symbol that exists in text (e.g. imported identifier or test title) returns matching source lines.
        let text_hit = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminalContrib/links/terminalLinkParsing.js", "symbol": "buildFullPath"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(text_hit.payload["kind"], "source");
        assert!(text_hit.payload["content"]
            .as_str()
            .unwrap()
            .contains("import { buildFullPath }"));

        // Truly absent symbol still returns symbol_not_found.
        let truly_missing = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminalContrib/links/terminalLinkParsing.js", "symbol": "COMPLETELY_ABSENT_XYZ"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(truly_missing.payload["kind"], "symbol_not_found");

        // 2. First auto read returns compact outline; second auto read of same rev falls through to source lines.
        let first_auto = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminalContrib/links/terminalLinkParsing.js"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(first_auto.nav_read_kind, Some(NavReadKind::Outline));

        let second_auto = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminalContrib/links/terminalLinkParsing.js"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(second_auto.nav_read_kind, Some(NavReadKind::Range));
        assert!(second_auto.payload["content"]
            .as_str()
            .unwrap()
            .contains("export function hugeMethod"));

        // 3. Repeated reads of a truncated large symbol automatically advance to the next page.
        let page1 = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminalContrib/links/terminalLinkParsing.js", "symbol": "hugeMethod"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        assert_eq!(page1.payload["truncated"], json!(true));
        let off1 = page1.payload["offset"].as_u64().unwrap();

        let page2 = execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminalContrib/links/terminalLinkParsing.js", "symbol": "hugeMethod"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        )
        .unwrap();
        let off2 = page2.payload["offset"].as_u64().unwrap();
        assert!(
            off2 > off1,
            "expected page2 offset {off2} > page1 offset {off1}"
        );
        assert!(page2.payload["content"]
            .as_str()
            .unwrap()
            .contains("return step_160;"));

        // 4. Missing path suggests existing workspace file with the same filename.
        let missing_err = match execute_with_nav(
            BuiltinTool::ReadFile,
            &dir.0,
            &json!({"path": "src/terminal/links/terminalLinkParsing.js"}),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
            Some(SmartNavContext {
                policy: ReadPolicy::SmartV1,
                cache: &mut cache,
                workspace_index: None,
            }),
        ) {
            Err(err) => err,
            Ok(_) => panic!("expected missing path error"),
        };
        assert!(
            missing_err.contains("src/terminalContrib/links/terminalLinkParsing.js"),
            "expected basename suggestion, got: {missing_err}"
        );
    }

    #[test]
    fn edit_file_miss_returns_closest_line_numbered_snippet_and_crlf_note() {
        let dir = TempDir::new();
        fs::write(
            dir.0.join("spacing.js"),
            "export function spacing(value) {\n  const scale = 8;\n  return value * scale;\n}\n",
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let err = execute(
            BuiltinTool::EditFile,
            &dir.0,
            &json!({
                "path": "spacing.js",
                "old_string": "    const scale = 8;\n    return value * scale;",
                "new_string": "  const scale = 4;\n  return value * scale;"
            }),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap_err();
        assert!(err.starts_with("old_string was not found in \"spacing.js\"."));
        assert!(err.contains("trimming whitespace"), "got: {err}");
        assert!(err.contains("2:   const scale = 8;"), "got: {err}");
        assert!(err.contains("3:   return value * scale;"), "got: {err}");

        // A file with mixed line endings is matched byte for byte.
        fs::write(dir.0.join("mixed.js"), "const a = 1;\r\nconst b = 2;\n").unwrap();
        let crlf_err = execute(
            BuiltinTool::EditFile,
            &dir.0,
            &json!({
                "path": "mixed.js",
                "old_string": "const a = 1;\nconst b = 2;",
                "new_string": "const a = 1;\nconst b = 3;"
            }),
            DEFAULT_MAX_OUTPUT_BYTES,
            &cancel,
        )
        .unwrap_err();
        assert!(crlf_err.contains("CRLF"), "got: {crlf_err}");
    }

    #[test]
    fn crlf_files_take_lf_edits_and_keep_their_line_endings() {
        let dir = TempDir::new();
        let cancel = AtomicBool::new(false);
        let run =
            |tool, args: Value| execute(tool, &dir.0, &args, DEFAULT_MAX_OUTPUT_BYTES, &cancel);
        fs::write(
            dir.0.join("win.js"),
            "const a = 1;\r\nconst b = 2;\r\nexport { a, b };\r\n",
        )
        .unwrap();

        run(
            BuiltinTool::EditFile,
            json!({
                "path": "win.js",
                "old_string": "const a = 1;\nconst b = 2;",
                "new_string": "const a = 1;\nconst b = 3;\nconst c = 4;"
            }),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(dir.0.join("win.js")).unwrap(),
            "const a = 1;\r\nconst b = 3;\r\nconst c = 4;\r\nexport { a, b };\r\n"
        );

        // `$` ends a line before its CRLF.
        let found = run(
            BuiltinTool::GrepFiles,
            json!({"pattern": "b = 3;$", "path": "win.js"}),
        )
        .unwrap();
        assert_eq!(found["matches"], 1, "got: {found}");

        run(
            BuiltinTool::WriteFile,
            json!({"path": "win.js", "content": "export const d = 5;\n"}),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(dir.0.join("win.js")).unwrap(),
            "export const d = 5;\r\n"
        );
        run(
            BuiltinTool::WriteFile,
            json!({"path": "new.js", "content": "export const e = 6;\n"}),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(dir.0.join("new.js")).unwrap(),
            "export const e = 6;\n"
        );
    }

    #[test]
    fn test_summary_detection_and_idle_hang_termination() {
        assert!(has_completed_test_summary("  12 passing (3s)\n"));
        assert!(has_completed_test_summary(
            "  1 failing\n  1) Tabs should focus\n"
        ));
        assert!(has_completed_test_summary(
            "Test Suites: 1 passed, 1 total\nTests: 4 passed\n"
        ));
        assert!(has_completed_test_summary("TOTAL: 5 SUCCESS\n"));
        assert!(!has_completed_test_summary(
            "Compiling packages/mui-material...\nDone.\n"
        ));
        assert!(!has_completed_test_summary("passing value into function\n"));

        #[cfg(unix)]
        {
            let dir = TempDir::new();
            let cancel = AtomicBool::new(false);
            // Temporarily set a 1s idle hang threshold so the test finishes quickly.
            std::env::set_var("TURNQ_TEST_IDLE_HANG_SECS", "1");
            let started = Instant::now();
            let res = execute(
                BuiltinTool::RunCommand,
                &dir.0,
                &json!({
                    "command": "sh -c 'echo \"  12 passing (1s)\"; sleep 30'",
                    "timeout_secs": 30
                }),
                DEFAULT_MAX_OUTPUT_BYTES,
                &cancel,
            )
            .unwrap();
            std::env::remove_var("TURNQ_TEST_IDLE_HANG_SECS");
            let elapsed = started.elapsed();
            assert_eq!(res["timed_out"], json!(true));
            assert_eq!(res["idle_after_test_summary"], json!(true));
            assert!(
                res["hint"].as_str().unwrap_or("").contains("--exit"),
                "expected --exit hint, got: {res}"
            );
            assert!(
                elapsed < Duration::from_secs(10),
                "expected early idle kill (<10s), took {elapsed:?}"
            );
        }
    }
}
