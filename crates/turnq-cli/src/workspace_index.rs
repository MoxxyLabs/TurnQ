//! Local zero-GPU workspace RAG indexer (`workspace_search` tool + `/index` command).
//!
//! Indexes source code symbols, documentation sections, config files, and recent git
//! commits in a background thread so the agent can search the workspace immediately
//! without scanning every file via `glob_files` / `grep_files`.
//!
//! - Incremental refresh: unchanged files (matching `mtime` + byte size) reuse cached
//!   chunks from `~/.turnq/workspace-index/<hash>.json`.
//! - Per-workspace opt-in preferences persisted in `~/.turnq/workspace-index/prefs.json`.
//! - Runs on CPU with zero GPU usage and zero impact on `llama.cpp` KV prefix cache.

use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const TOOL_NAME: &str = "workspace_search";

const PREFS_SCHEMA_VERSION: u32 = 1;
const INDEX_SCHEMA_VERSION: u32 = 2;
const MAX_FILE_BYTES: u64 = 512 * 1024;
const MAX_INDEXED_FILES: usize = 4_000;
const MAX_CHUNK_LINES: usize = 90;
const MAX_CHUNK_CHARS: usize = 3_600;
const DEFAULT_TOOL_LIMIT: usize = 6;
const MAX_TOOL_LIMIT: usize = 12;
const DEFAULT_TOOL_OUTPUT_CHARS: usize = 8_500;
const MAX_GIT_COMMITS: usize = 60;

const CODE_EXTS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java", "kt", "swift", "c", "cc",
    "cpp", "h", "hpp", "rb", "php", "cs", "sql", "sh", "bash", "zsh", "vue", "svelte", "css",
    "scss",
];
const DOC_EXTS: &[&str] = &["md", "mdx", "txt", "rst", "adoc"];
const CONFIG_EXTS: &[&str] = &["toml", "yaml", "yml", "json"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspacePref {
    Enabled,
    Never,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PrefStore {
    version: u32,
    workspaces: BTreeMap<String, WorkspacePref>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceChunk {
    pub path: String,
    pub kind: String,
    pub symbol: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceIndex {
    pub schema_version: u32,
    pub workspace_path: String,
    pub indexed_at_unix: u64,
    pub files_count: usize,
    pub commits_count: usize,
    #[serde(default)]
    pub file_mtimes: BTreeMap<String, (u64, u64)>,
    #[serde(default)]
    pub file_imports: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub imported_by: BTreeMap<String, Vec<String>>,
    pub chunks: Vec<WorkspaceChunk>,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub path: String,
    pub kind: String,
    pub symbol: String,
    pub start_line: usize,
    pub end_line: usize,
    pub score: f64,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct IndexStatusSnapshot {
    pub enabled: bool,
    pub indexing: bool,
    pub workspace: Option<String>,
    pub files_count: usize,
    pub commits_count: usize,
    pub chunks_count: usize,
    pub last_error: Option<String>,
}

#[derive(Default)]
struct HandleState {
    enabled: bool,
    indexing: bool,
    workspace: Option<PathBuf>,
    index: Option<Arc<WorkspaceIndex>>,
    last_error: Option<String>,
    generation: u64,
}

#[derive(Default)]
pub struct WorkspaceIndexHandle {
    state: Mutex<HandleState>,
}

impl WorkspaceIndexHandle {
    pub fn is_active(&self) -> bool {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.enabled || st.indexing || st.index.is_some()
    }

    /// Non-blocking reverse-import lookup used by smart code navigation.
    /// Returns an empty list if the index is inactive, still locked, or lacks edges.
    pub fn imported_by(&self, rel_path: &str) -> Vec<String> {
        let Ok(st) = self.state.try_lock() else {
            return Vec::new();
        };
        let Some(index) = st.index.as_ref() else {
            return Vec::new();
        };
        let normalized = rel_path.replace('\\', "/");
        let key = normalized.trim_start_matches("./");
        index.imported_by.get(key).cloned().unwrap_or_default()
    }

    pub fn snapshot(&self) -> IndexStatusSnapshot {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        IndexStatusSnapshot {
            enabled: st.enabled,
            indexing: st.indexing,
            workspace: st.workspace.as_ref().map(|p| p.display().to_string()),
            files_count: st.index.as_ref().map_or(0, |i| i.files_count),
            commits_count: st.index.as_ref().map_or(0, |i| i.commits_count),
            chunks_count: st.index.as_ref().map_or(0, |i| i.chunks.len()),
            last_error: st.last_error.clone(),
        }
    }

    pub fn status_line(&self) -> Option<String> {
        let snap = self.snapshot();
        if !snap.enabled && !snap.indexing && snap.chunks_count == 0 {
            return None;
        }
        if snap.indexing && snap.chunks_count == 0 {
            return Some("indexing in background… (/index)".to_owned());
        }
        if snap.indexing {
            return Some(format!(
                "refreshing… ({} files · {} chunks · /index)",
                snap.files_count, snap.chunks_count
            ));
        }
        if let Some(err) = snap.last_error {
            return Some(format!("error: {err}"));
        }
        Some(format!(
            "{} files · {} chunks (/index)",
            snap.files_count, snap.chunks_count
        ))
    }

    pub fn format_summary(&self) -> String {
        let snap = self.snapshot();
        if !snap.enabled && !snap.indexing && snap.chunks_count == 0 {
            return "Workspace index is off for this folder.\n\nUse /index on to index this workspace in the background, or /index refresh to rebuild."
                .to_owned();
        }
        let state_label = if snap.indexing {
            if snap.chunks_count > 0 {
                "refreshing in background"
            } else {
                "indexing in background"
            }
        } else if snap.last_error.is_some() {
            "error"
        } else {
            "ready"
        };
        let ws = snap.workspace.as_deref().unwrap_or("(unknown)");
        let mut out = format!(
            "Workspace Index ({state_label})\n  Folder   {ws}\n  Files    {}\n  Chunks   {}\n  Commits  {}",
            snap.files_count, snap.chunks_count, snap.commits_count
        );
        if let Some(err) = &snap.last_error {
            out.push_str(&format!("\n  Error    {err}"));
        }
        out.push_str(
            "\n\nThe model can search this index via `workspace_search`.\nUse /index refresh, /index off, or /index clear.",
        );
        out
    }

    /// Enable and start background indexing (loading any cached index immediately
    /// while performing an incremental refresh in a worker thread).
    pub fn start_background(self: &Arc<Self>, workspace: PathBuf) {
        let canonical = fs::canonicalize(&workspace).unwrap_or(workspace);
        let cached = load_cached_index(&canonical).ok().flatten();
        let gen = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.enabled = true;
            st.indexing = true;
            st.workspace = Some(canonical.clone());
            st.last_error = None;
            if let Some(idx) = cached.clone() {
                st.index = Some(Arc::new(idx));
            }
            st.generation
        };
        let handle = Arc::clone(self);
        std::thread::spawn(move || {
            let started = Instant::now();
            match build_or_refresh_index(&canonical, cached.as_ref()) {
                Ok(built) => {
                    let files = built.files_count;
                    let chunks = built.chunks.len();
                    let mut st = handle
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if st.generation == gen {
                        st.index = Some(Arc::new(built));
                        st.indexing = false;
                        st.last_error = None;
                    }
                    crate::logging::info(
                        "workspace_index",
                        &format!(
                            "indexed {} files ({} chunks) in {}ms for {}",
                            files,
                            chunks,
                            started.elapsed().as_millis(),
                            canonical.display()
                        ),
                    );
                }
                Err(err) => {
                    let mut st = handle
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if st.generation == gen {
                        st.indexing = false;
                        st.last_error = Some(err.clone());
                    }
                    crate::logging::warn("workspace_index", &format!("indexing failed: {err}"));
                }
            }
        });
    }

    /// Build/refresh synchronously (primarily for tests).
    #[cfg(test)]
    pub fn build_sync(&self, workspace: &Path) -> Result<IndexStatusSnapshot, String> {
        let canonical = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        let cached = load_cached_index(&canonical).ok().flatten();
        let built = build_or_refresh_index(&canonical, cached.as_ref())?;
        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.enabled = true;
            st.indexing = false;
            st.workspace = Some(canonical);
            st.index = Some(Arc::new(built));
            st.last_error = None;
        }
        Ok(self.snapshot())
    }

    /// Disable indexing for this session (does not delete disk cache unless `purge` is true).
    pub fn disable(&self, purge: bool) {
        let ws = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.enabled = false;
            st.indexing = false;
            st.index = None;
            st.last_error = None;
            st.workspace.clone()
        };
        if purge {
            if let Some(dir) = ws {
                let _ = remove_cached_index(&dir);
            }
        }
    }

    /// Execute `workspace_search(query, path_prefix?, kind?, limit?)`.
    pub fn execute_search(&self, args: &Value) -> Value {
        let Some(query) = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return json!({"error": "workspace_search requires a non-empty `query` string."});
        };
        let path_prefix = args
            .get("path_prefix")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.trim_start_matches("./").replace('\\', "/"));
        let kind_filter = args
            .get("kind")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_TOOL_LIMIT)
            .clamp(1, MAX_TOOL_LIMIT);

        // If initial background indexing just started, wait briefly so the first query gets hits.
        let deadline = Instant::now() + Duration::from_millis(1_500);
        let (index_opt, still_indexing, last_err) = loop {
            let (idx, indexing, err) = {
                let st = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                (st.index.clone(), st.indexing, st.last_error.clone())
            };
            if idx.is_some() || !indexing || Instant::now() >= deadline {
                break (idx, indexing, err);
            }
            std::thread::sleep(Duration::from_millis(40));
        };

        let Some(idx) = index_opt else {
            if still_indexing {
                return json!({
                    "hits": [],
                    "status": "indexing",
                    "note": "Workspace index is still building in the background. Retry shortly or use grep_files/glob_files."
                });
            }
            if let Some(err) = last_err {
                return json!({"error": format!("Workspace index failed: {err}")});
            }
            return json!({
                "hits": [],
                "status": "unavailable",
                "note": "Workspace index is not active."
            });
        };

        let hits = search_index(
            &idx,
            query,
            path_prefix.as_deref(),
            kind_filter.as_deref(),
            limit,
        );
        let mut rendered = Vec::new();
        let mut used_chars = 0usize;
        for hit in hits {
            let room = DEFAULT_TOOL_OUTPUT_CHARS.saturating_sub(used_chars);
            if room < 180 {
                break;
            }
            let snippet = truncate_chars(&hit.content, room.min(1_800));
            used_chars += snippet.len() + hit.path.len() + hit.symbol.len() + 48;
            rendered.push(json!({
                "path": hit.path,
                "kind": hit.kind,
                "symbol": hit.symbol,
                "start_line": hit.start_line,
                "end_line": hit.end_line,
                "score": (hit.score * 100.0).round() / 100.0,
                "content": snippet,
            }));
        }

        let mut payload = json!({
            "query": query,
            "hits": rendered,
            "indexed_files": idx.files_count,
            "total_chunks": idx.chunks.len(),
            "refreshing": still_indexing,
        });
        if rendered.is_empty() {
            payload["top_directories"] = json!(top_directories(&idx, 10));
        }
        payload
    }
}

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Search the local workspace RAG index (code symbols, docs, configs, and git commits) by keyword/concept before scanning files manually.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (symbol names, concepts, error terms, or file keywords)."
                    },
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional relative path prefix filter, e.g. 'crates/turnq-cli/src'."
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["symbol", "doc", "commit", "config", "file", "header"],
                        "description": "Optional chunk kind filter."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 12
                    }
                },
                "required": ["query"]
            }
        }
    })
}

pub fn guidance() -> String {
    "WORKSPACE INDEX: This workspace is indexed locally for fast BM25 symbol, doc, and commit retrieval. Use `workspace_search` first to locate relevant files, symbols, and architecture before scanning with `glob_files` or broad `grep_files`."
        .to_owned()
}

// ---------- Directory / preference helpers ----------

fn base_dir() -> Result<PathBuf, String> {
    if let Ok(custom) = env::var("TURNQ_WORKSPACE_INDEX_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let home = if cfg!(windows) {
        env::var_os("USERPROFILE").or_else(|| env::var_os("HOME"))
    } else {
        env::var_os("HOME")
    }
    .filter(|v| !v.is_empty())
    .map(PathBuf::from)
    .ok_or_else(|| "Cannot determine home directory.".to_owned())?;
    Ok(home.join(".turnq").join("workspace-index"))
}

fn prefs_path() -> Result<PathBuf, String> {
    Ok(base_dir()?.join("prefs.json"))
}

fn workspace_id(canonical: &Path) -> String {
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    crate::hex::encode(&digest[..8])
}

fn index_file_path(canonical: &Path) -> Result<PathBuf, String> {
    Ok(base_dir()?.join(format!("{}.json", workspace_id(canonical))))
}

pub fn get_preference(workspace: &Path) -> Option<WorkspacePref> {
    let canonical = fs::canonicalize(workspace).ok()?;
    let path = prefs_path().ok()?;
    let raw = fs::read_to_string(path).ok()?;
    let store: PrefStore = serde_json::from_str(&raw).ok()?;
    store
        .workspaces
        .get(&canonical.display().to_string())
        .copied()
}

pub fn set_preference(workspace: &Path, pref: Option<WorkspacePref>) -> Result<(), String> {
    let canonical = fs::canonicalize(workspace)
        .map_err(|e| format!("Cannot resolve workspace {}: {e}", workspace.display()))?;
    let path = prefs_path()?;
    let mut store = fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<PrefStore>(&raw).ok())
        .unwrap_or(PrefStore {
            version: PREFS_SCHEMA_VERSION,
            workspaces: BTreeMap::new(),
        });
    store.version = PREFS_SCHEMA_VERSION;
    let key = canonical.display().to_string();
    match pref {
        Some(p) => {
            store.workspaces.insert(key, p);
        }
        None => {
            store.workspaces.remove(&key);
        }
    }
    write_json_atomic(&path, &store)
}

/// Returns true if TurnQ should ask the user once on startup whether to index `workspace`.
/// Skips home root, filesystem root, `/tmp`, and tiny/empty non-project folders.
pub fn should_prompt_for_workspace(workspace: &Path) -> bool {
    let Ok(canonical) = fs::canonicalize(workspace) else {
        return false;
    };
    if !canonical.is_dir() {
        return false;
    }
    if get_preference(&canonical).is_some() {
        return false;
    }
    if canonical.parent().is_none() {
        return false;
    }
    if let Some(home) = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .and_then(|h| fs::canonicalize(h).ok())
    {
        if canonical == home {
            return false;
        }
    }
    if let Ok(tmp) = fs::canonicalize(env::temp_dir()) {
        if canonical == tmp {
            return false;
        }
    }
    // Check quickly for a repo/project marker or at least 3 indexable files.
    for marker in [
        ".git",
        "Cargo.toml",
        "package.json",
        "pyproject.toml",
        "go.mod",
        "Makefile",
        "README.md",
    ] {
        if canonical.join(marker).exists() {
            return true;
        }
    }
    let mut count = 0usize;
    let mut walker = WalkBuilder::new(&canonical);
    walker.max_depth(Some(3)).git_ignore(true);
    for entry in walker.build().flatten() {
        if entry.file_type().is_some_and(|ft| ft.is_file())
            && classify_extension(entry.path()).is_some()
        {
            count += 1;
            if count >= 3 {
                return true;
            }
        }
    }
    false
}

fn load_cached_index(canonical: &Path) -> Result<Option<WorkspaceIndex>, String> {
    let path = index_file_path(canonical)?;
    if !path.is_file() {
        return Ok(None);
    }
    let raw =
        fs::read_to_string(&path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let parsed: WorkspaceIndex = serde_json::from_str(&raw)
        .map_err(|e| format!("Corrupted workspace index {}: {e}", path.display()))?;
    if parsed.schema_version != INDEX_SCHEMA_VERSION {
        return Ok(None);
    }
    Ok(Some(parsed))
}

fn remove_cached_index(canonical: &Path) -> Result<bool, String> {
    let path = index_file_path(canonical)?;
    if !path.is_file() {
        return Ok(false);
    }
    fs::remove_file(&path).map_err(|e| format!("Cannot remove {}: {e}", path.display()))?;
    Ok(true)
}

// ---------- Incremental indexer ----------

fn build_or_refresh_index(
    canonical: &Path,
    previous: Option<&WorkspaceIndex>,
) -> Result<WorkspaceIndex, String> {
    if !canonical.is_dir() {
        return Err(format!("{} is not a directory.", canonical.display()));
    }

    // Group previous chunks by path so unchanged files are reused without re-reading disk.
    let mut prev_chunks_by_path: HashMap<&str, Vec<&WorkspaceChunk>> = HashMap::new();
    if let Some(prev) = previous {
        for chunk in &prev.chunks {
            if chunk.kind != "commit" {
                prev_chunks_by_path
                    .entry(chunk.path.as_str())
                    .or_default()
                    .push(chunk);
            }
        }
    }

    let mut chunks = Vec::new();
    let mut file_mtimes = BTreeMap::new();
    let mut file_imports: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut files_count = 0usize;

    let mut walker = WalkBuilder::new(canonical);
    walker
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .filter_entry(|entry| {
            let Some(fname) = entry.file_name().to_str() else {
                return true;
            };
            !matches!(
                fname,
                ".git"
                    | "node_modules"
                    | "target"
                    | ".next"
                    | "__pycache__"
                    | ".venv"
                    | "venv"
                    | "dist"
                    | "build"
                    | ".turnq"
                    | ".cache"
            )
        });

    for entry in walker.build().flatten() {
        if files_count >= MAX_INDEXED_FILES {
            break;
        }
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        let Some(kind) = classify_extension(path) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let len = meta.len();
        if len == 0 || len > MAX_FILE_BYTES {
            continue;
        }
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());

        let rel = path
            .strip_prefix(canonical)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");

        files_count += 1;
        file_mtimes.insert(rel.clone(), (mtime, len));

        // Reuse cached chunks when file mtime and size are unchanged.
        let unchanged = previous
            .and_then(|p| p.file_mtimes.get(&rel))
            .is_some_and(|&(prev_m, prev_l)| prev_m == mtime && prev_l == len);
        if unchanged {
            if let Some(reused) = prev_chunks_by_path.get(rel.as_str()) {
                for c in reused {
                    chunks.push((*c).clone());
                }
                if let Some(prev_imp) = previous.and_then(|p| p.file_imports.get(&rel)) {
                    if !prev_imp.is_empty() {
                        file_imports.insert(rel.clone(), prev_imp.clone());
                    }
                }
                continue;
            }
        }

        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        match kind {
            "code" => {
                chunks.extend(chunk_code(&rel, &text));
                let targets =
                    crate::code_nav::extract_relative_import_targets(canonical, path, &text);
                if !targets.is_empty() {
                    file_imports.insert(rel.clone(), targets);
                }
            }
            "doc" => chunks.extend(chunk_markdown(&rel, &text)),
            _ => {
                let lines: Vec<&str> = text.lines().collect();
                let label = path.file_name().and_then(|s| s.to_str()).unwrap_or(&rel);
                chunks.extend(chunk_fixed(&rel, "config", label, &lines));
            }
        }
    }

    let git_chunks = collect_git_commits(canonical, MAX_GIT_COMMITS);
    let commits_count = git_chunks.len();
    chunks.extend(git_chunks);

    let mut imported_by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (source, targets) in &file_imports {
        for target in targets {
            let entry = imported_by.entry(target.clone()).or_default();
            if !entry.iter().any(|existing| existing == source) {
                entry.push(source.clone());
            }
        }
    }

    let index = WorkspaceIndex {
        schema_version: INDEX_SCHEMA_VERSION,
        workspace_path: canonical.display().to_string(),
        indexed_at_unix: now_unix(),
        files_count,
        commits_count,
        file_mtimes,
        file_imports,
        imported_by,
        chunks,
    };
    let dest = index_file_path(canonical)?;
    write_json_atomic(&dest, &index)?;
    Ok(index)
}

fn classify_extension(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if CODE_EXTS.contains(&ext.as_str()) {
        Some("code")
    } else if DOC_EXTS.contains(&ext.as_str()) {
        Some("doc")
    } else if CONFIG_EXTS.contains(&ext.as_str()) {
        Some("config")
    } else {
        None
    }
}

fn chunk_code(rel_path: &str, text: &str) -> Vec<WorkspaceChunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let starts = crate::foundry::extract_code_symbol_starts(&lines, true);
    let file_name = Path::new(rel_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path);
    if starts.is_empty() {
        return chunk_fixed(rel_path, "file", file_name, &lines);
    }
    let mut out = Vec::new();
    if starts[0].0 > 3 {
        let end = starts[0].0.min(MAX_CHUNK_LINES);
        out.push(WorkspaceChunk {
            path: rel_path.to_owned(),
            kind: "header".to_owned(),
            symbol: format!("{file_name}:header"),
            start_line: 1,
            end_line: end,
            content: truncate_chars(&lines[..end].join("\n"), MAX_CHUNK_CHARS),
        });
    }
    for (i, (start, sym)) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map(|(s, _)| *s).unwrap_or(lines.len());
        let mut cur = *start;
        let mut part = 0usize;
        while cur < end {
            let nxt = end.min(cur + MAX_CHUNK_LINES);
            let label = if part == 0 {
                sym.clone()
            } else {
                format!("{sym}#part{}", part + 1)
            };
            out.push(WorkspaceChunk {
                path: rel_path.to_owned(),
                kind: "symbol".to_owned(),
                symbol: label,
                start_line: cur + 1,
                end_line: nxt,
                content: truncate_chars(&lines[cur..nxt].join("\n"), MAX_CHUNK_CHARS),
            });
            cur = nxt;
            part += 1;
        }
    }
    out
}

fn chunk_markdown(rel_path: &str, text: &str) -> Vec<WorkspaceChunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let file_name = Path::new(rel_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path);
    let mut sections: Vec<(usize, String)> = vec![(0, file_name.to_owned())];
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            let title = rest.trim();
            if !title.is_empty() {
                sections.push((idx, title.chars().take(120).collect()));
            }
        }
    }
    let mut out = Vec::new();
    for (i, (start, title)) in sections.iter().enumerate() {
        let end = sections.get(i + 1).map(|(s, _)| *s).unwrap_or(lines.len());
        if end <= *start {
            continue;
        }
        let clipped_end = end.min(*start + MAX_CHUNK_LINES);
        let body = lines[*start..clipped_end].join("\n");
        if !body.trim().is_empty() {
            out.push(WorkspaceChunk {
                path: rel_path.to_owned(),
                kind: "doc".to_owned(),
                symbol: title.clone(),
                start_line: start + 1,
                end_line: clipped_end,
                content: truncate_chars(body.trim(), MAX_CHUNK_CHARS),
            });
        }
    }
    out
}

fn chunk_fixed(rel_path: &str, kind: &str, label: &str, lines: &[&str]) -> Vec<WorkspaceChunk> {
    let mut out = Vec::new();
    let mut s = 0usize;
    while s < lines.len() {
        let e = lines.len().min(s + MAX_CHUNK_LINES);
        let body = lines[s..e].join("\n");
        if !body.trim().is_empty() {
            out.push(WorkspaceChunk {
                path: rel_path.to_owned(),
                kind: kind.to_owned(),
                symbol: label.to_owned(),
                start_line: s + 1,
                end_line: e,
                content: truncate_chars(&body, MAX_CHUNK_CHARS),
            });
        }
        s = e;
    }
    out
}

fn collect_git_commits(root: &Path, max_commits: usize) -> Vec<WorkspaceChunk> {
    if !root.join(".git").exists() {
        return Vec::new();
    }
    let out = match Command::new("git")
        .args([
            "-C",
            &root.display().to_string(),
            "log",
            &format!("-n{max_commits}"),
            "--stat",
            "--format=WS_COMMIT|%h|%s|%b",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut chunks = Vec::new();
    for block in text.split("WS_COMMIT|") {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            continue;
        }
        let first = trimmed.lines().next().unwrap_or("");
        let mut parts = first.splitn(3, '|');
        let sha = parts.next().unwrap_or("").trim();
        let subj = parts.next().unwrap_or("").trim();
        if sha.is_empty() {
            continue;
        }
        chunks.push(WorkspaceChunk {
            path: format!("git:{sha}"),
            kind: "commit".to_owned(),
            symbol: subj.chars().take(120).collect(),
            start_line: 0,
            end_line: 0,
            content: truncate_chars(trimmed, 1_500),
        });
    }
    chunks
}

// ---------- BM25 retrieval ----------

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let flush = |word: &str, acc: &mut Vec<String>| {
        if word.len() < 2 {
            return;
        }
        let lower = word.to_ascii_lowercase();
        if !crate::foundry::is_stopword(&lower) {
            acc.push(lower.clone());
        }
        if word.contains('_') {
            for part in word.split('_') {
                if part.len() >= 2 {
                    let pl = part.to_ascii_lowercase();
                    if pl != lower && !crate::foundry::is_stopword(&pl) {
                        acc.push(pl);
                    }
                }
            }
        } else if word.chars().any(|c| c.is_ascii_uppercase())
            && word.chars().any(|c| c.is_ascii_lowercase())
        {
            let mut seg = String::new();
            for ch in word.chars() {
                if ch.is_ascii_uppercase() && !seg.is_empty() {
                    if seg.len() >= 2 {
                        let sl = seg.to_ascii_lowercase();
                        if sl != lower && !crate::foundry::is_stopword(&sl) {
                            acc.push(sl);
                        }
                    }
                    seg.clear();
                }
                seg.push(ch);
            }
            if seg.len() >= 2 {
                let sl = seg.to_ascii_lowercase();
                if sl != lower && !crate::foundry::is_stopword(&sl) {
                    acc.push(sl);
                }
            }
        }
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            flush(&current, &mut out);
            current.clear();
        }
    }
    if !current.is_empty() {
        flush(&current, &mut out);
    }
    out
}

pub fn search_index(
    idx: &WorkspaceIndex,
    query: &str,
    path_prefix: Option<&str>,
    kind_filter: Option<&str>,
    top_k: usize,
) -> Vec<SearchHit> {
    let raw_q = tokenize(query);
    if raw_q.is_empty() || idx.chunks.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let mut q_terms: Vec<String> = Vec::new();
    let mut seen_q: HashSet<String> = HashSet::new();
    for t in raw_q {
        if seen_q.insert(t.clone()) {
            q_terms.push(t);
            if q_terms.len() >= 28 {
                break;
            }
        }
    }
    let q_set: HashSet<&str> = q_terms.iter().map(String::as_str).collect();

    let candidates: Vec<&WorkspaceChunk> = idx
        .chunks
        .iter()
        .filter(|chunk| {
            if let Some(prefix) = path_prefix {
                if !chunk.path.starts_with(prefix) {
                    return false;
                }
            }
            if let Some(kind) = kind_filter {
                if chunk.kind != kind {
                    return false;
                }
            }
            true
        })
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }

    let n_docs = candidates.len() as f64;
    let mut df: HashMap<&str, usize> = HashMap::new();
    let mut doc_tf: Vec<(usize, HashMap<&str, f64>)> = Vec::with_capacity(candidates.len());
    let mut total_len = 0usize;

    for chunk in &candidates {
        let mut tf: HashMap<&str, f64> = HashMap::new();
        let sym_toks = tokenize(&chunk.symbol);
        let path_toks = tokenize(&chunk.path);
        let body_toks = tokenize(&chunk.content);
        let doc_len = sym_toks.len() + path_toks.len() + body_toks.len();
        total_len += doc_len;

        let mut matched: HashSet<&str> = HashSet::new();
        for (toks, weight) in [(&sym_toks, 3.5), (&path_toks, 2.5), (&body_toks, 1.0)] {
            for t in toks {
                if let Some(&qt) = q_set.get(t.as_str()) {
                    *tf.entry(qt).or_insert(0.0) += weight;
                    matched.insert(qt);
                }
            }
        }
        for t in matched {
            *df.entry(t).or_insert(0) += 1;
        }
        doc_tf.push((doc_len.max(1), tf));
    }

    let avgdl = (total_len as f64 / n_docs).max(1.0);
    let k1 = 1.5_f64;
    let b = 0.75_f64;
    let wants_tests = crate::foundry::query_mentions_tests(query);
    let mentioned_files = crate::foundry::extract_mentioned_files(query);

    let mut scored: Vec<(f64, &WorkspaceChunk)> = Vec::new();
    for (chunk, (doc_len, tf)) in candidates.iter().zip(doc_tf.iter()) {
        if tf.is_empty() {
            continue;
        }
        let mut score = 0.0;
        for (term, &freq) in tf {
            let d = *df.get(term).unwrap_or(&1) as f64;
            let idf = ((n_docs - d + 0.5) / (d + 0.5) + 1.0).ln();
            let norm = freq * (k1 + 1.0) / (freq + k1 * (1.0 - b + b * (*doc_len as f64 / avgdl)));
            score += idf * norm;
        }
        score *= crate::foundry::code_aware_score_multiplier(
            &chunk.path,
            &chunk.kind,
            wants_tests,
            &mentioned_files,
        );
        if score > 0.0 {
            scored.push((score, *chunk));
        }
    }

    scored.sort_by(|(sa, ca), (sb, cb)| {
        sb.total_cmp(sa)
            .then_with(|| ca.path.cmp(&cb.path))
            .then_with(|| ca.start_line.cmp(&cb.start_line))
    });

    scored
        .into_iter()
        .take(top_k)
        .map(|(score, c)| SearchHit {
            path: c.path.clone(),
            kind: c.kind.clone(),
            symbol: c.symbol.clone(),
            start_line: c.start_line,
            end_line: c.end_line,
            score,
            content: c.content.clone(),
        })
        .collect()
}

fn top_directories(idx: &WorkspaceIndex, max_dirs: usize) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for path in idx.file_mtimes.keys() {
        let top = path
            .split('/')
            .next()
            .filter(|_| path.contains('/'))
            .unwrap_or(".");
        *counts.entry(top.to_owned()).or_insert(0) += 1;
    }
    let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
        .into_iter()
        .take(max_dirs)
        .map(|(d, n)| format!("{d} ({n} files)"))
        .collect()
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        return text.to_owned();
    }
    let mut end = max_chars;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create directory {}: {e}", parent.display()))?;
    }
    let bytes = serde_json::to_vec(value).map_err(|e| format!("Cannot serialize JSON: {e}"))?;
    let mut rand = [0u8; 4];
    let _ = getrandom::fill(&mut rand);
    let tmp = path.with_extension(format!("tmp-{:08x}", u32::from_ne_bytes(rand)));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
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
    #[cfg(windows)]
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot save {}: {e}", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn builds_searches_incrementally_refreshes_and_persists_prefs() {
        let _guard = ENV_LOCK.lock().unwrap();
        let store_dir = TempDir::new("turnq-ws-store");
        let repo = TempDir::new("turnq-ws-repo");
        env::set_var("TURNQ_WORKSPACE_INDEX_DIR", &store_dir.0);

        fs::create_dir_all(repo.0.join("src")).unwrap();
        fs::write(
            repo.0.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            repo.0.join("src/auth.rs"),
            "pub fn verify_jwt_token(token: &str) -> bool {\n    token.starts_with(\"Bearer \")\n}\n",
        )
        .unwrap();
        fs::write(
            repo.0.join("README.md"),
            "# Auth Service\n\nValidates HS256 JWT tokens before routing requests.\n",
        )
        .unwrap();

        assert!(should_prompt_for_workspace(&repo.0));
        set_preference(&repo.0, Some(WorkspacePref::Enabled)).unwrap();
        assert_eq!(get_preference(&repo.0), Some(WorkspacePref::Enabled));
        assert!(!should_prompt_for_workspace(&repo.0));

        let handle = WorkspaceIndexHandle::default();
        let snap = handle.build_sync(&repo.0).unwrap();
        assert_eq!(snap.files_count, 3);
        assert!(snap.chunks_count >= 3);

        let res = handle.execute_search(&json!({"query": "verify jwt token", "kind": "symbol"}));
        let hits = res["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{res}");
        assert_eq!(hits[0]["path"], "src/auth.rs");
        assert_eq!(hits[0]["symbol"], "verify_jwt_token");

        // Incremental refresh detects newly added file without losing existing ones.
        fs::write(
            repo.0.join("src/billing.rs"),
            "pub fn charge_invoice(cents: u64) -> u64 { cents }\n",
        )
        .unwrap();
        let snap2 = handle.build_sync(&repo.0).unwrap();
        assert_eq!(snap2.files_count, 4);
        let res2 = handle.execute_search(&json!({"query": "charge invoice"}));
        assert_eq!(res2["hits"][0]["path"], "src/billing.rs");

        env::remove_var("TURNQ_WORKSPACE_INDEX_DIR");
    }

    #[test]
    fn code_aware_search_demotes_tests_and_preserves_enclosing_method_symbols() {
        let _guard = ENV_LOCK.lock().unwrap();
        let store_dir = TempDir::new("turnq-ws-ca-store");
        let repo = TempDir::new("turnq-ws-ca-repo");
        env::set_var("TURNQ_WORKSPACE_INDEX_DIR", &store_dir.0);

        fs::create_dir_all(repo.0.join("src")).unwrap();
        fs::write(
            repo.0.join("src/client.py"),
            "class RunPodClient:\n    def pods(self):\n        return self.list_active()\n",
        )
        .unwrap();
        fs::write(
            repo.0.join("src/test_client.py"),
            "def test_pods():\n    assert RunPodClient().pods() == []\n",
        )
        .unwrap();

        let handle = WorkspaceIndexHandle::default();
        handle.build_sync(&repo.0).unwrap();

        let res = handle.execute_search(&json!({
            "query": "In client.py what method lists pods on RunPodClient"
        }));
        let hits = res["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{res}");
        assert_eq!(hits[0]["path"], "src/client.py");
        assert_eq!(hits[0]["symbol"], "RunPodClient.pods");

        // Two-letter stopwords are filtered consistently with foundry.rs.
        let toks = tokenize("in of on to is it RunPodClient");
        assert!(!toks.contains(&"in".to_owned()));
        assert!(!toks.contains(&"of".to_owned()));
        assert!(toks.contains(&"runpodclient".to_owned()));

        env::remove_var("TURNQ_WORKSPACE_INDEX_DIR");
    }

    #[test]
    fn workspace_search_ranking_depends_on_code_aware_multiplier() {
        let _guard = ENV_LOCK.lock().unwrap();
        let store_dir = TempDir::new("turnq-ws-mult-store");
        let repo = TempDir::new("turnq-ws-mult-repo");
        env::set_var("TURNQ_WORKSPACE_INDEX_DIR", &store_dir.0);

        fs::create_dir_all(repo.0.join("src")).unwrap();
        fs::create_dir_all(repo.0.join("tests")).unwrap();
        fs::write(
            repo.0.join("src/billing.py"),
            "def charge_ledger(order):\n    # settle ledger transaction and emit receipt event cleanly\n    return order\n",
        )
        .unwrap();
        fs::write(
            repo.0.join("tests/test_billing.py"),
            "def test_charge_ledger():\n    charge_ledger(1); charge_ledger(2); charge_ledger(3)\n",
        )
        .unwrap();

        let handle = WorkspaceIndexHandle::default();
        handle.build_sync(&repo.0).unwrap();

        // Raw BM25 favors tests/test_billing.py (higher TF, shorter); multiplier must put src/billing.py first.
        let res = handle.execute_search(&json!({"query": "charge_ledger"}));
        let hits = res["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{res}");
        assert_eq!(
            hits[0]["path"], "src/billing.py",
            "workspace_search must apply code_aware_score_multiplier: {res}"
        );

        env::remove_var("TURNQ_WORKSPACE_INDEX_DIR");
    }

    #[test]
    fn v1_cached_index_is_ignored_and_rebuilt_with_v2_symbols() {
        let _guard = ENV_LOCK.lock().unwrap();
        let store_dir = TempDir::new("turnq-ws-v1-store");
        let repo = TempDir::new("turnq-ws-v1-repo");
        env::set_var("TURNQ_WORKSPACE_INDEX_DIR", &store_dir.0);

        fs::create_dir_all(repo.0.join("src")).unwrap();
        let client_path = repo.0.join("src/client.py");
        fs::write(
            &client_path,
            "class LedgerClient:\n    def fetch_entries(self):\n        return []\n",
        )
        .unwrap();

        let canonical = fs::canonicalize(&repo.0).unwrap();
        let meta = fs::metadata(&client_path).unwrap();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());

        // Seed a v1 cache matching the exact mtime+size so a v1 loader would reuse the stale symbol.
        let mut file_mtimes = BTreeMap::new();
        file_mtimes.insert("src/client.py".to_owned(), (mtime, meta.len()));
        let stale_v1 = WorkspaceIndex {
            schema_version: 1,
            workspace_path: canonical.display().to_string(),
            indexed_at_unix: 1,
            files_count: 1,
            commits_count: 0,
            file_mtimes,
            file_imports: BTreeMap::new(),
            imported_by: BTreeMap::new(),
            chunks: vec![WorkspaceChunk {
                path: "src/client.py".to_owned(),
                kind: "symbol".to_owned(),
                symbol: "stale_v1_unscoped".to_owned(),
                start_line: 1,
                end_line: 3,
                content: "def fetch_entries(self): return []".to_owned(),
            }],
        };
        let cache_file = index_file_path(&canonical).unwrap();
        write_json_atomic(&cache_file, &stale_v1).unwrap();

        // v1 cache must be ignored by load_cached_index.
        assert!(load_cached_index(&canonical).unwrap().is_none());

        // build_sync must rebuild with v2 schema and scoped symbol `LedgerClient.fetch_entries`.
        let handle = WorkspaceIndexHandle::default();
        handle.build_sync(&repo.0).unwrap();
        let res = handle.execute_search(&json!({"query": "fetch_entries"}));
        let hits = res["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "{res}");
        assert_eq!(hits[0]["symbol"], "LedgerClient.fetch_entries");

        let reloaded = load_cached_index(&canonical).unwrap().unwrap();
        assert_eq!(reloaded.schema_version, 2);

        env::remove_var("TURNQ_WORKSPACE_INDEX_DIR");
    }
}
