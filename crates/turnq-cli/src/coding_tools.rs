//! Built-in workspace-scoped coding tool bundle for local models (KERN / VELM).
//!
//! Read-only tools (`read_file`, `glob_files`, `grep_files`) are available in Plan and
//! Build modes. Mutating tools (`edit_file`, `write_file`, `run_command`) are exposed
//! only in Build mode. All paths are strictly confined to the workspace root and large
//! outputs are truncated with head+tail preservation to protect long-context KV budgets.

use crate::images::{self, ImageAttachment, ToolImage};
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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

    pub(crate) fn definition(self) -> Value {
        match self {
            Self::ReadFile => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Read a UTF-8 text file (with 1-based line numbers) or an image file (PNG, JPEG, WebP, GIF) inside the workspace for visual inspection. Use offset and limit for large text files.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Workspace-relative file path." },
                            "offset": { "type": "integer", "minimum": 1, "description": "1-based starting line number for text files (default 1)." },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 2000, "description": "Maximum lines to return for text files (default 200)." }
                        },
                        "required": ["path"],
                        "additionalProperties": false
                    }
                }
            }),
            Self::GlobFiles => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Find workspace files matching a glob pattern (supports *, **, and ?). Respects .gitignore and skips .git, node_modules, target, and build caches.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": { "type": "string", "description": "Glob pattern such as '**/*.ts' or 'src/*.rs'." },
                            "path": { "type": "string", "description": "Optional workspace-relative subdirectory to search." }
                        },
                        "required": ["pattern"],
                        "additionalProperties": false
                    }
                }
            }),
            Self::GrepFiles => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Fast parallel search across workspace files for a regex or literal text pattern (respects .gitignore). Returns compact matches grouped by file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": { "type": "string", "description": "Non-empty regex or literal text pattern to search for." },
                            "path": { "type": "string", "description": "Optional workspace-relative file or subdirectory." },
                            "glob": { "type": "string", "description": "Optional filename/path glob filter such as '*.ts'." },
                            "case_insensitive": { "type": "boolean", "description": "Match case-insensitively." },
                            "max_results": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Maximum matching lines to return (default 50)." }
                        },
                        "required": ["pattern"],
                        "additionalProperties": false
                    }
                }
            }),
            Self::EditFile => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Replace an exact string inside a workspace file. Fails if old_string is not found or matches more than once unless replace_all is true.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Workspace-relative file path." },
                            "old_string": { "type": "string", "description": "Exact text to replace." },
                            "new_string": { "type": "string", "description": "Replacement text." },
                            "replace_all": { "type": "boolean", "description": "Replace every occurrence instead of requiring a unique match." }
                        },
                        "required": ["path", "old_string", "new_string"],
                        "additionalProperties": false
                    }
                }
            }),
            Self::WriteFile => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Create or overwrite a UTF-8 file inside the workspace, creating parent directories as needed.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string", "description": "Workspace-relative file path." },
                            "content": { "type": "string", "description": "Full file contents to write." }
                        },
                        "required": ["path", "content"],
                        "additionalProperties": false
                    }
                }
            }),
            Self::RunCommand => json!({
                "type": "function",
                "function": {
                    "name": self.name(),
                    "description": "Run a shell command in the workspace root with a timeout and bounded stdout/stderr output.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": { "type": "string", "description": "Shell command to execute." },
                            "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300, "description": "Execution timeout in seconds (default 30)." }
                        },
                        "required": ["command"],
                        "additionalProperties": false
                    }
                }
            }),
        }
    }
}

pub(crate) struct ToolOutput {
    pub payload: Value,
    pub images: Vec<ToolImage>,
}

impl ToolOutput {
    fn json(payload: Value) -> Self {
        Self {
            payload,
            images: Vec::new(),
        }
    }
}

pub(crate) fn execute_with_images(
    tool: BuiltinTool,
    workspace: &Path,
    arguments: &Value,
    max_output_bytes: usize,
    cancel: &AtomicBool,
) -> Result<ToolOutput, String> {
    match tool {
        BuiltinTool::ReadFile => read_file(workspace, arguments, max_output_bytes),
        BuiltinTool::GlobFiles => glob_files(workspace, arguments).map(ToolOutput::json),
        BuiltinTool::GrepFiles => {
            grep_files(workspace, arguments, max_output_bytes, cancel).map(ToolOutput::json)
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
        .canonicalize()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;
    let input = Path::new(raw);
    let candidate = if input.is_absolute() {
        input.to_path_buf()
    } else {
        root.join(input)
    };

    if candidate.exists() {
        let resolved = candidate
            .canonicalize()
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
        .canonicalize()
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

fn read_file(
    workspace: &Path,
    args: &Value,
    max_output_bytes: usize,
) -> Result<ToolOutput, String> {
    let raw_path = args["path"]
        .as_str()
        .ok_or("read_file requires a string path.")?;
    let path = resolve_workspace_path(workspace, raw_path, true)?;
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
        });
    }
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
    let content = fs::read_to_string(&path)
        .map_err(|error| format!("Cannot read UTF-8 file {raw_path:?}: {error}."))?;
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();
    let start_idx = offset.saturating_sub(1).min(total_lines);
    let end_idx = start_idx.saturating_add(limit).min(total_lines);
    let mut rendered = String::new();
    for (idx, line) in lines[start_idx..end_idx].iter().enumerate() {
        rendered.push_str(&format!("{}: {line}\n", start_idx + idx + 1));
    }
    let (content, truncated) = truncate_output(&rendered, max_output_bytes);
    Ok(ToolOutput::json(json!({
        "path": raw_path,
        "offset": offset,
        "returned_lines": end_idx.saturating_sub(start_idx),
        "total_lines": total_lines,
        "truncated": truncated || end_idx < total_lines,
        "content": content,
    })))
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

fn glob_files(workspace: &Path, args: &Value) -> Result<Value, String> {
    let pattern = args["pattern"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("glob_files requires a nonempty string pattern.")?;
    let base = match args.get("path").and_then(Value::as_str) {
        Some(sub) if !sub.trim().is_empty() => resolve_workspace_path(workspace, sub, true)?,
        _ => workspace
            .canonicalize()
            .map_err(|error| format!("Cannot resolve workspace root: {error}."))?,
    };
    let root = workspace
        .canonicalize()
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
    let glob_filter = args.get("glob").and_then(Value::as_str);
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
        .canonicalize()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;
    let target = match args.get("path").and_then(Value::as_str) {
        Some(sub) if !sub.trim().is_empty() => resolve_workspace_path(workspace, sub, true)?,
        _ => root.clone(),
    };

    let matcher = match RegexMatcherBuilder::new()
        .case_insensitive(case_insensitive)
        .line_terminator(Some(b'\n'))
        .build(pattern)
    {
        Ok(matcher) => matcher,
        Err(_) => RegexMatcherBuilder::new()
            .fixed_strings(true)
            .case_insensitive(case_insensitive)
            .line_terminator(Some(b'\n'))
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
        let mut block = String::from(&rel_path);
        for (line_num, line) in lines {
            total_matches += 1;
            block.push_str(&format!("\n  {line_num}: {line}"));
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
    let occurrences = original.matches(old_string).count();
    if occurrences == 0 {
        return Err(format!("old_string was not found in {raw_path:?}."));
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
    fs::write(&path, content.as_bytes())
        .map_err(|error| format!("Cannot write {raw_path:?}: {error}."))?;
    Ok(json!({
        "path": raw_path,
        "bytes": content.len(),
    }))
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
        .canonicalize()
        .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;

    let effective_command = maybe_rewrite_with_rtk(command_text);
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", effective_command.as_ref()]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", effective_command.as_ref()]);
        c
    };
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
    let (reading, read) = mpsc::channel::<()>();
    let stdout_kept = keep_output(child.stdout.take(), cap, reading.clone());
    let stderr_kept = keep_output(child.stderr.take(), cap, reading);

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            kill_with_children(&mut child);
            return Err("cancelled: command interrupted.".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    kill_with_children(&mut child);
                    break None;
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
    Ok(json!({
        "exit_code": status.and_then(|s| s.code()),
        "timed_out": timed_out,
        "truncated": out_trunc || err_trunc,
        "stdout": stdout,
        "stderr": stderr,
    }))
}

/// Reads a pipe to its end on its own thread and keeps the first `cap` bytes, so
/// a command that prints more is not cut off by a closed pipe. The sender is
/// dropped when the pipe ends.
fn keep_output(
    pipe: Option<impl Read + Send + 'static>,
    cap: usize,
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
}
