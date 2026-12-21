//! Structural code navigation (`CP-2026-02`) for `read_file` and `grep_files`.
//!
//! Provides Tree-sitter AST outlines, exact symbol-addressed source reads,
//! enclosing-symbol annotations for grep hits, and honest 1-hop relative import
//! pointers, backed by a bounded session-owned SHA-256 LRU cache.

use crate::paths::PathExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) const AUTO_OUTLINE_MIN_LINES: usize = 250;
pub(crate) const AUTO_OUTLINE_MIN_BYTES: usize = 6 * 1024;
pub(crate) const AUTO_OUTLINE_MIN_DECLS: usize = 2;
pub(crate) const MAX_OUTLINE_ROWS: usize = 48;
pub(crate) const MAX_OUTLINE_SERIALIZED_BYTES: usize = 2_048;
pub(crate) const MAX_SYMBOL_LINES: usize = 120;
pub(crate) const MAX_SYMBOL_SERIALIZED_BYTES: usize = 8 * 1024;
pub(crate) const MAX_AST_INPUT_BYTES: usize = 1024 * 1024;
pub(crate) const MAX_DEP_POINTER_BYTES: usize = 256;
pub(crate) const MAX_DEP_EDGES: usize = 2;
#[cfg(feature = "smart-nav-treesitter")]
const PARSE_TIMEOUT_MICROS: u64 = 25_000;
const GRAMMAR_REVISION: u32 = 1;
const MAX_CACHE_FILES: usize = 64;
const MAX_CACHE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadPolicy {
    #[default]
    Legacy,
    SmartV1,
}

impl ReadPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "legacy" | "off" | "raw" | "lines" => Some(Self::Legacy),
            "smart" | "smart_v1" | "smart-v1" | "v1" | "auto" | "on" => Some(Self::SmartV1),
            _ => None,
        }
    }

    pub fn is_smart(self) -> bool {
        matches!(self, Self::SmartV1)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReadSelector {
    Auto,
    Outline,
    Lines { offset: usize, limit: usize },
    Symbol(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NavReadKind {
    Outline,
    Symbol,
    Range,
    Ambiguous,
    UnresolvedSymbol,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum EdgeKind {
    Imports,
    ReExports,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DepEdge {
    pub kind: EdgeKind,
    pub target: String,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Decl {
    pub key: String,
    pub short_name: String,
    pub kind: &'static str,
    pub signature: String,
    pub bytes: Range<usize>,
    pub first_line: usize,
    pub last_line: usize,
    pub depth: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct FileNav {
    pub rev_short: String,
    pub total_lines: usize,
    pub declarations: Vec<Decl>,
    pub by_key: BTreeMap<String, Vec<usize>>,
    pub imports: Vec<DepEdge>,
    estimated_bytes: usize,
}

#[derive(Clone, Debug)]
pub(crate) enum SymbolMatch<'a> {
    Unique(&'a Decl),
    Ambiguous(Vec<&'a Decl>),
    Missing,
}

impl FileNav {
    pub(crate) fn lookup_symbol(&self, query: &str) -> SymbolMatch<'_> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return SymbolMatch::Missing;
        }
        let normalized = normalize_symbol_key(trimmed);
        let mut indices = self.by_key.get(&normalized).cloned().unwrap_or_default();
        if indices.is_empty() {
            // Case-insensitive exact normalized fallback before failing.
            let lower = normalized.to_ascii_lowercase();
            for (k, idxs) in &self.by_key {
                if k.to_ascii_lowercase() == lower {
                    indices.extend_from_slice(idxs);
                }
            }
            indices.sort_unstable();
            indices.dedup();
        }
        match indices.len() {
            0 => SymbolMatch::Missing,
            1 => SymbolMatch::Unique(&self.declarations[indices[0]]),
            _ => SymbolMatch::Ambiguous(
                indices
                    .into_iter()
                    .map(|idx| &self.declarations[idx])
                    .collect(),
            ),
        }
    }

    /// Return the innermost declaration covering `line_1based`, preferring
    /// deeper / narrower spans so grep hits inside a method resolve to the
    /// method rather than its enclosing class or impl block.
    pub(crate) fn enclosing_decl(&self, line_1based: usize) -> Option<&Decl> {
        self.declarations
            .iter()
            .filter(|d| d.first_line <= line_1based && line_1based <= d.last_line)
            .min_by_key(|d| {
                (
                    std::cmp::Reverse(d.depth),
                    d.last_line.saturating_sub(d.first_line),
                    d.first_line,
                )
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct NavCacheKey {
    rel_path: PathBuf,
    content_sha256: [u8; 32],
    grammar_revision: u32,
}

struct NavCacheEntry {
    key: NavCacheKey,
    nav: Arc<FileNav>,
}

/// Session-owned bounded LRU cache for parsed declaration metadata.
#[derive(Default)]
pub(crate) struct NavCache {
    entries: VecDeque<NavCacheEntry>,
    total_bytes: usize,
    outlined_revs: VecDeque<(PathBuf, String)>,
    symbol_cursors: BTreeMap<(PathBuf, String, String), usize>,
}

impl NavCache {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.outlined_revs.clear();
        self.symbol_cursors.clear();
    }

    /// Reset per-turn navigation cursors (e.g. after context compaction masks earlier reads)
    /// while keeping parsed AST declarations cached.
    pub(crate) fn reset_navigation_cursors(&mut self) {
        self.outlined_revs.clear();
        self.symbol_cursors.clear();
    }

    pub(crate) fn invalidate_path(&mut self, rel_path: &str) {
        let normalized = normalize_rel_path(rel_path);
        let mut removed_bytes = 0usize;
        self.entries.retain(|entry| {
            let keep = entry.key.rel_path != normalized;
            if !keep {
                removed_bytes = removed_bytes.saturating_add(entry.nav.estimated_bytes);
            }
            keep
        });
        self.total_bytes = self.total_bytes.saturating_sub(removed_bytes);
        self.outlined_revs.retain(|(p, _)| *p != normalized);
        self.symbol_cursors.retain(|(p, _, _), _| *p != normalized);
    }

    pub(crate) fn has_delivered_outline(&self, rel_path: &str, rev_short: &str) -> bool {
        let normalized = normalize_rel_path(rel_path);
        self.outlined_revs
            .iter()
            .any(|(p, r)| *p == normalized && r == rev_short)
    }

    pub(crate) fn record_outline_delivered(&mut self, rel_path: &str, rev_short: &str) {
        let key = (normalize_rel_path(rel_path), rev_short.to_owned());
        if self.outlined_revs.iter().any(|k| *k == key) {
            return;
        }
        while self.outlined_revs.len() >= MAX_CACHE_FILES {
            self.outlined_revs.pop_front();
        }
        self.outlined_revs.push_back(key);
    }

    pub(crate) fn take_symbol_cursor(
        &mut self,
        rel_path: &str,
        rev_short: &str,
        symbol_key: &str,
    ) -> Option<usize> {
        let key = (
            normalize_rel_path(rel_path),
            rev_short.to_owned(),
            normalize_symbol_key(symbol_key),
        );
        self.symbol_cursors.remove(&key)
    }

    pub(crate) fn set_symbol_cursor(
        &mut self,
        rel_path: &str,
        rev_short: &str,
        symbol_key: &str,
        next_offset: usize,
    ) {
        if self.symbol_cursors.len() >= MAX_CACHE_FILES * 4 {
            self.symbol_cursors.clear();
        }
        let key = (
            normalize_rel_path(rel_path),
            rev_short.to_owned(),
            normalize_symbol_key(symbol_key),
        );
        self.symbol_cursors.insert(key, next_offset);
    }

    pub(crate) fn get_or_parse(
        &mut self,
        workspace: &Path,
        abs_path: &Path,
        rel_path: &str,
        content: &str,
    ) -> Option<Arc<FileNav>> {
        if content.len() > MAX_AST_INPUT_BYTES {
            return None;
        }
        let lang = SupportedLang::from_path(abs_path)?;
        let digest = sha256_bytes(content.as_bytes());
        let key = NavCacheKey {
            rel_path: normalize_rel_path(rel_path),
            content_sha256: digest,
            grammar_revision: GRAMMAR_REVISION,
        };
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if let Some(entry) = self.entries.remove(pos) {
                let nav = Arc::clone(&entry.nav);
                self.entries.push_back(entry);
                return Some(nav);
            }
        }
        let nav = Arc::new(parse_file_nav(lang, workspace, abs_path, content, &digest)?);
        let size = nav.estimated_bytes;
        // Replace any stale revision for the same relative path first.
        self.invalidate_path(rel_path);
        while self.entries.len() >= MAX_CACHE_FILES
            || (self.total_bytes.saturating_add(size) > MAX_CACHE_BYTES && !self.entries.is_empty())
        {
            if let Some(evicted) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.nav.estimated_bytes);
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(size);
        self.entries.push_back(NavCacheEntry {
            key,
            nav: Arc::clone(&nav),
        });
        Some(nav)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SupportedLang {
    Rust,
    TypeScript,
    Tsx,
    JavaScript,
    Python,
    Go,
}

impl SupportedLang {
    pub(crate) fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "py" | "pyi" => Some(Self::Python),
            "go" => Some(Self::Go),
            _ => None,
        }
    }
}

/// Validate and parse `read_file` arguments under `ReadPolicy::SmartV1`.
pub(crate) fn parse_selector(
    args: &Value,
    default_limit: usize,
    max_limit: usize,
) -> Result<ReadSelector, String> {
    let raw_mode = args.get("mode").and_then(Value::as_str).map(str::trim);
    let raw_symbol = args
        .get("symbol")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let has_offset = args.get("offset").and_then(Value::as_u64).is_some();
    let has_limit = args.get("limit").and_then(Value::as_u64).is_some();

    if let Some(mode) = raw_mode {
        if !matches!(mode, "auto" | "outline" | "lines") {
            return Err(format!(
                "Invalid read_file mode {mode:?}. Supported modes: \"auto\", \"outline\", \"lines\"."
            ));
        }
    }

    if let Some(symbol) = raw_symbol {
        if has_offset || has_limit {
            return Err(
                "Use `symbol` alone with `path`, or use `offset`/`limit` without `symbol`.".into(),
            );
        }
        if matches!(raw_mode, Some("outline" | "lines")) {
            return Err(
                "Do not combine `symbol` with `mode: \"outline\"` or `mode: \"lines\"`; pass `path` and `symbol` only."
                    .into(),
            );
        }
        return Ok(ReadSelector::Symbol(symbol.to_owned()));
    }

    if matches!(raw_mode, Some("outline")) {
        if has_offset || has_limit {
            return Err(
                "Do not combine `mode: \"outline\"` with `offset`/`limit`; pass `path` and `mode: \"outline\"` only."
                    .into(),
            );
        }
        return Ok(ReadSelector::Outline);
    }

    if matches!(raw_mode, Some("lines")) || has_offset || has_limit {
        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(default_limit)
            .clamp(1, max_limit);
        return Ok(ReadSelector::Lines { offset, limit });
    }

    Ok(ReadSelector::Auto)
}

/// Render a JSON-safe structural outline payload bounded to `max_bytes`.
pub(crate) fn render_outline_payload(
    raw_path: &str,
    nav: &FileNav,
    imported_by: &[String],
    hint: Option<&str>,
    max_bytes: usize,
) -> Value {
    let budget = max_bytes.min(MAX_OUTLINE_SERIALIZED_BYTES).max(512);
    let hint_text = hint.unwrap_or(
        "Read source with read_file(path, symbol=\"...\") or offset/limit before editing.",
    );

    let mut header_lines: Vec<String> = Vec::new();
    let dep_lines = format_dep_lines(&nav.imports, imported_by);
    header_lines.extend(dep_lines);

    let mut rows: Vec<String> = Vec::new();
    let mut omitted = 0usize;
    let total_decls = nav.declarations.len();

    for decl in nav.declarations.iter().take(MAX_OUTLINE_ROWS) {
        let indent = if decl.depth > 0 { "  " } else { "" };
        let row = format!(
            "{indent}L{}-L{} {} ({})",
            decl.first_line, decl.last_line, decl.key, decl.signature
        );
        let mut candidate_lines = header_lines.clone();
        candidate_lines.extend(rows.iter().cloned());
        candidate_lines.push(row.clone());
        let candidate_content = candidate_lines.join("\n");
        let candidate = build_outline_json(
            raw_path,
            nav,
            &candidate_content,
            rows.len() + 1 < total_decls,
            hint_text,
        );
        if candidate.to_string().len() > budget {
            omitted = total_decls.saturating_sub(rows.len());
            break;
        }
        rows.push(row);
    }
    if omitted == 0 && total_decls > rows.len() {
        omitted = total_decls - rows.len();
    }

    let mut final_lines = header_lines;
    final_lines.extend(rows);
    if omitted > 0 {
        final_lines.push(format!("... (+{omitted} more declarations)"));
    }
    let final_content = final_lines.join("\n");
    build_outline_json(raw_path, nav, &final_content, omitted > 0, hint_text)
}

fn build_outline_json(
    raw_path: &str,
    nav: &FileNav,
    content: &str,
    truncated: bool,
    hint: &str,
) -> Value {
    json!({
        "path": raw_path,
        "kind": "outline",
        "rev": nav.rev_short,
        "total_lines": nav.total_lines,
        "declarations": nav.declarations.len(),
        "truncated": truncated,
        "content": content,
        "hint": hint,
    })
}

/// Render a JSON-safe exact symbol source payload bounded by `MAX_SYMBOL_LINES`
/// and `MAX_SYMBOL_SERIALIZED_BYTES` (or `max_bytes` if tighter), starting at `start_line`.
/// Returns `(payload, next_offset)` where `next_offset` is `Some` when more lines remain.
pub(crate) fn render_symbol_payload_from_offset(
    raw_path: &str,
    nav: &FileNav,
    decl: &Decl,
    source_lines: &[&str],
    start_line: usize,
    imported_by: &[String],
    max_bytes: usize,
) -> (Value, Option<usize>) {
    let budget = max_bytes.min(MAX_SYMBOL_SERIALIZED_BYTES).max(1024);
    let effective_start_line =
        start_line.clamp(decl.first_line, decl.last_line.max(decl.first_line));
    let start_idx = effective_start_line
        .saturating_sub(1)
        .min(source_lines.len());
    let decl_end_idx = decl.last_line.min(source_lines.len());
    let capped_end_idx = start_idx.saturating_add(MAX_SYMBOL_LINES).min(decl_end_idx);

    let dep_lines = format_dep_lines(&nav.imports, imported_by);
    let mut rendered = String::new();
    let mut delivered_lines = 0usize;
    let mut hit_byte_limit = false;

    for (rel_idx, line) in source_lines[start_idx..capped_end_idx].iter().enumerate() {
        let line_no = start_idx + rel_idx + 1;
        let formatted = format!("{line_no}: {line}\n");
        let mut probe = rendered.clone();
        probe.push_str(&formatted);
        let probe_json = build_symbol_json(
            raw_path,
            nav,
            decl,
            effective_start_line,
            delivered_lines + 1,
            true,
            &probe,
            &dep_lines,
        );
        if probe_json.to_string().len() > budget && delivered_lines > 0 {
            hit_byte_limit = true;
            break;
        }
        rendered.push_str(&formatted);
        delivered_lines += 1;
    }

    let delivered_end_line = effective_start_line
        .saturating_add(delivered_lines)
        .saturating_sub(1);
    let truncated = hit_byte_limit || delivered_end_line < decl.last_line;
    let next_offset = if truncated {
        let next = effective_start_line.saturating_add(delivered_lines.max(1));
        (next <= decl.last_line).then_some(next)
    } else {
        None
    };
    let payload = build_symbol_json(
        raw_path,
        nav,
        decl,
        effective_start_line,
        delivered_lines,
        truncated,
        &rendered,
        &dep_lines,
    );
    (payload, next_offset)
}

#[cfg(test)]
pub(crate) fn render_symbol_payload(
    raw_path: &str,
    nav: &FileNav,
    decl: &Decl,
    source_lines: &[&str],
    imported_by: &[String],
    max_bytes: usize,
) -> Value {
    render_symbol_payload_from_offset(
        raw_path,
        nav,
        decl,
        source_lines,
        decl.first_line,
        imported_by,
        max_bytes,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn build_symbol_json(
    raw_path: &str,
    nav: &FileNav,
    decl: &Decl,
    offset_line: usize,
    delivered_lines: usize,
    truncated: bool,
    content: &str,
    dep_lines: &[String],
) -> Value {
    let mut obj = json!({
        "path": raw_path,
        "kind": "source",
        "symbol": decl.key,
        "rev": nav.rev_short,
        "offset": offset_line,
        "returned_lines": delivered_lines,
        "total_lines": nav.total_lines,
        "end_line": decl.last_line,
        "truncated": truncated,
        "content": content,
    });
    if !dep_lines.is_empty() {
        obj["deps"] = json!(dep_lines);
    }
    if truncated {
        let next_offset = offset_line.saturating_add(delivered_lines.max(1));
        let remaining = decl.last_line.saturating_sub(next_offset).saturating_add(1);
        obj["next"] = json!({
            "path": raw_path,
            "offset": next_offset,
            "limit": remaining.min(MAX_SYMBOL_LINES),
        });
    }
    obj
}

pub(crate) fn render_ambiguous_payload(
    raw_path: &str,
    nav: &FileNav,
    query: &str,
    candidates: &[&Decl],
) -> Value {
    let content = candidates
        .iter()
        .take(16)
        .map(|d| {
            format!(
                "L{}-L{} {} ({})",
                d.first_line, d.last_line, d.key, d.signature
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    json!({
        "path": raw_path,
        "kind": "ambiguous",
        "symbol": query,
        "rev": nav.rev_short,
        "total_lines": nav.total_lines,
        "content": content,
        "hint": "Use a qualified symbol name from the list above, or pass offset and limit.",
    })
}

/// Fallback when `symbol` is not a top-level AST declaration (e.g. an imported
/// identifier, object-literal method, or test block description) but appears verbatim
/// in the file text. Returns merged ±20-line context windows bounded by `max_bytes`.
pub(crate) fn render_symbol_text_fallback_payload(
    raw_path: &str,
    nav: &FileNav,
    query: &str,
    source_lines: &[&str],
    imported_by: &[String],
    max_bytes: usize,
) -> Option<Value> {
    let trimmed = query.trim();
    if trimmed.is_empty() || source_lines.is_empty() {
        return None;
    }
    let mut needles = vec![trimmed];
    if let Some(tail) = trimmed
        .rsplit("::")
        .next()
        .and_then(|s| s.rsplit('.').next())
    {
        if tail != trimmed && tail.len() >= 3 {
            needles.push(tail);
        }
    }

    let mut hits: Vec<usize> = Vec::new();
    for needle in &needles {
        for (idx, line) in source_lines.iter().enumerate() {
            if line.contains(needle) {
                hits.push(idx);
            }
        }
        if !hits.is_empty() {
            break;
        }
        let lower = needle.to_ascii_lowercase();
        for (idx, line) in source_lines.iter().enumerate() {
            if line.to_ascii_lowercase().contains(&lower) {
                hits.push(idx);
            }
        }
        if !hits.is_empty() {
            break;
        }
    }
    if hits.is_empty() {
        return None;
    }

    const CONTEXT_RADIUS: usize = 20;
    const MAX_WINDOWS: usize = 3;
    let mut windows: Vec<(usize, usize)> = Vec::new();
    for hit in hits {
        let start = hit.saturating_sub(CONTEXT_RADIUS);
        let end = hit
            .saturating_add(CONTEXT_RADIUS + 1)
            .min(source_lines.len());
        if let Some(last) = windows.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        if windows.len() >= MAX_WINDOWS {
            break;
        }
        windows.push((start, end));
    }

    let budget = max_bytes.min(MAX_SYMBOL_SERIALIZED_BYTES).max(1024);
    let dep_lines = format_dep_lines(&nav.imports, imported_by);
    let first_offset = windows[0].0 + 1;
    let mut rendered = String::new();
    let mut delivered = 0usize;
    let mut truncated = false;

    'outer: for (win_idx, (start, end)) in windows.iter().enumerate() {
        if win_idx > 0 {
            rendered.push_str("---\n");
        }
        for idx in *start..*end {
            if delivered >= MAX_SYMBOL_LINES {
                truncated = true;
                break 'outer;
            }
            let line_no = idx + 1;
            let formatted = format!("{line_no}: {}\n", source_lines[idx]);
            if rendered.len().saturating_add(formatted.len()) + 512 > budget && delivered > 0 {
                truncated = true;
                break 'outer;
            }
            rendered.push_str(&formatted);
            delivered += 1;
        }
    }

    let mut obj = json!({
        "path": raw_path,
        "kind": "source",
        "symbol": trimmed,
        "rev": nav.rev_short,
        "offset": first_offset,
        "returned_lines": delivered,
        "total_lines": nav.total_lines,
        "truncated": truncated,
        "content": rendered,
        "note": format!("Symbol {trimmed:?} is not a top-level AST declaration; showing matching source lines in {raw_path}."),
    });
    if !dep_lines.is_empty() {
        obj["deps"] = json!(dep_lines);
    }
    Some(obj)
}

/// Render an explicit `symbol_not_found` diagnostic plus the compact file outline
/// so the model never misreads a miss as an ordinary outline and never retries the
/// same missing symbol name.
pub(crate) fn render_symbol_not_found_payload(
    raw_path: &str,
    nav: &FileNav,
    query: &str,
    imported_by: &[String],
    max_bytes: usize,
) -> Value {
    let hint = format!(
        "Symbol {query:?} was NOT found in the AST outline of {raw_path}. Do NOT retry {query:?}; pick one of the listed symbols below, or call read_file with offset/limit or grep_files."
    );
    let mut payload = render_outline_payload(raw_path, nav, imported_by, Some(&hint), max_bytes);
    payload["kind"] = json!("symbol_not_found");
    payload["symbol"] = json!(query);
    payload
}

fn format_dep_lines(imports: &[DepEdge], imported_by: &[String]) -> Vec<String> {
    let mut lines = Vec::new();
    let mut used_bytes = 0usize;

    if !imports.is_empty() {
        let mut shown = Vec::new();
        for edge in imports.iter().take(MAX_DEP_EDGES) {
            let label = match (&edge.detail, edge.kind) {
                (Some(d), EdgeKind::ReExports) => format!("re-export {d} -> {}", edge.target),
                (Some(d), EdgeKind::Imports) => format!("{d} -> {}", edge.target),
                (None, EdgeKind::ReExports) => format!("re-export {}", edge.target),
                (None, EdgeKind::Imports) => edge.target.clone(),
            };
            shown.push(label);
        }
        let extra = imports.len().saturating_sub(shown.len());
        let mut line = format!("imports: {}", shown.join(", "));
        if extra > 0 {
            line.push_str(&format!(" (+{extra})"));
        }
        if line.len() <= MAX_DEP_POINTER_BYTES {
            used_bytes += line.len();
            lines.push(line);
        }
    }

    if !imported_by.is_empty() && used_bytes + 32 < MAX_DEP_POINTER_BYTES {
        let shown: Vec<&str> = imported_by
            .iter()
            .take(MAX_DEP_EDGES)
            .map(String::as_str)
            .collect();
        let extra = imported_by.len().saturating_sub(shown.len());
        let mut line = format!("imported_by: {}", shown.join(", "));
        if extra > 0 {
            line.push_str(&format!(" (+{extra})"));
        }
        if used_bytes + line.len() <= MAX_DEP_POINTER_BYTES {
            lines.push(line);
        }
    }

    lines
}

/// Extract normalized workspace-relative import targets for reverse-import
/// indexing (`workspace_index.rs`) without running full declaration extraction.
pub(crate) fn extract_relative_import_targets(
    workspace: &Path,
    abs_path: &Path,
    content: &str,
) -> Vec<String> {
    let Some(lang) = SupportedLang::from_path(abs_path) else {
        return Vec::new();
    };
    if content.len() > MAX_AST_INPUT_BYTES {
        return Vec::new();
    }
    let digest = sha256_bytes(content.as_bytes());
    let Some(nav) = parse_file_nav(lang, workspace, abs_path, content, &digest) else {
        return Vec::new();
    };
    nav.imports.into_iter().map(|e| e.target).collect()
}

pub(crate) fn normalize_symbol_key(raw: &str) -> String {
    let cleaned = raw.trim().trim_end_matches("()").replace('.', "::");
    cleaned
}

fn normalize_rel_path(raw: &str) -> PathBuf {
    PathBuf::from(raw.replace('\\', "/").trim_start_matches("./"))
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let out = hasher.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

#[cfg(feature = "smart-nav-treesitter")]
fn hex_short(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(8);
    for b in &digest[..4] {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(feature = "smart-nav-treesitter")]
fn compute_line_starts(src: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (idx, byte) in src.bytes().enumerate() {
        if byte == b'\n' && idx + 1 < src.len() {
            starts.push(idx + 1);
        }
    }
    starts
}

#[cfg(feature = "smart-nav-treesitter")]
fn byte_to_line_1based(line_starts: &[usize], byte_offset: usize) -> usize {
    match line_starts.binary_search(&byte_offset) {
        Ok(idx) => idx + 1,
        Err(idx) => idx.max(1),
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn clean_signature(src: &str, range: Range<usize>, max_chars: usize) -> String {
    let slice = src.get(range.start..range.end).unwrap_or("");
    let mut out = String::new();
    let mut last_ws = false;
    for line in slice.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("#[") || trimmed.starts_with('@') {
            continue;
        }
        for ch in trimmed.chars() {
            if matches!(ch, '{' | ';') {
                return out.trim().to_owned();
            }
            if ch.is_whitespace() {
                if !last_ws && !out.is_empty() {
                    out.push(' ');
                    last_ws = true;
                }
            } else {
                out.push(ch);
                last_ws = false;
            }
            if out.chars().count() >= max_chars {
                out.push('…');
                return out.trim().to_owned();
            }
        }
        // Python/TS/Rust signatures usually end on the first non-decorator line or at `:`/`{`.
        if out.ends_with(':') || out.contains("=>") {
            break;
        }
        if !out.is_empty() && !last_ws {
            out.push(' ');
            last_ws = true;
        }
    }
    out.trim().trim_end_matches(':').trim().to_owned()
}

#[cfg(feature = "smart-nav-treesitter")]
fn build_file_nav(
    src: &str,
    digest: &[u8; 32],
    declarations: Vec<Decl>,
    imports: Vec<DepEdge>,
) -> FileNav {
    let total_lines = src.lines().count();
    let mut by_key: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut estimated_bytes = 128usize;

    for (idx, decl) in declarations.iter().enumerate() {
        estimated_bytes += decl.key.len() + decl.short_name.len() + decl.signature.len() + 64;
        let full_key = normalize_symbol_key(&decl.key);
        by_key.entry(full_key.clone()).or_default().push(idx);
        let short_key = normalize_symbol_key(&decl.short_name);
        if short_key != full_key && !short_key.is_empty() {
            by_key.entry(short_key).or_default().push(idx);
        }
    }
    for edge in &imports {
        estimated_bytes += edge.target.len() + edge.detail.as_ref().map_or(0, String::len) + 32;
    }

    FileNav {
        rev_short: hex_short(digest),
        total_lines,
        declarations,
        by_key,
        imports,
        estimated_bytes,
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn parse_file_nav(
    lang: SupportedLang,
    workspace: &Path,
    abs_path: &Path,
    src: &str,
    digest: &[u8; 32],
) -> Option<FileNav> {
    let mut parser = tree_sitter::Parser::new();
    let ts_lang: tree_sitter::Language = match lang {
        SupportedLang::Rust => tree_sitter_rust::LANGUAGE.into(),
        SupportedLang::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        SupportedLang::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
        SupportedLang::JavaScript => tree_sitter_javascript::LANGUAGE.into(),
        SupportedLang::Python => tree_sitter_python::LANGUAGE.into(),
        SupportedLang::Go => tree_sitter_go::LANGUAGE.into(),
    };
    parser.set_language(&ts_lang).ok()?;
    parser.set_timeout_micros(PARSE_TIMEOUT_MICROS);
    let tree = match parser.parse(src, None) {
        Some(tree) => tree,
        None => {
            parser.reset();
            return None;
        }
    };

    let line_starts = compute_line_starts(src);
    let mut decls = Vec::new();
    let mut imports = Vec::new();
    let root = tree.root_node();

    match lang {
        SupportedLang::Rust => extract_rust(
            root,
            src,
            &line_starts,
            workspace,
            abs_path,
            &mut decls,
            &mut imports,
        ),
        SupportedLang::TypeScript | SupportedLang::Tsx | SupportedLang::JavaScript => {
            extract_js_ts(
                root,
                src,
                &line_starts,
                workspace,
                abs_path,
                &mut decls,
                &mut imports,
            )
        }
        SupportedLang::Python => extract_python(
            root,
            src,
            &line_starts,
            workspace,
            abs_path,
            &mut decls,
            &mut imports,
        ),
        SupportedLang::Go => extract_go(root, src, &line_starts, &mut decls),
    }

    Some(build_file_nav(src, digest, decls, imports))
}

#[cfg(not(feature = "smart-nav-treesitter"))]
fn parse_file_nav(
    _lang: SupportedLang,
    _workspace: &Path,
    _abs_path: &Path,
    _src: &str,
    _digest: &[u8; 32],
) -> Option<FileNav> {
    None
}

#[cfg(feature = "smart-nav-treesitter")]
fn node_text<'a>(node: tree_sitter::Node<'_>, src: &'a str) -> &'a str {
    src.get(node.start_byte()..node.end_byte()).unwrap_or("")
}

#[cfg(feature = "smart-nav-treesitter")]
fn node_is_reliable(node: tree_sitter::Node<'_>) -> bool {
    !node.has_error() && !node.is_missing()
}

#[cfg(feature = "smart-nav-treesitter")]
fn push_decl(
    decls: &mut Vec<Decl>,
    src: &str,
    line_starts: &[usize],
    key: String,
    short_name: String,
    kind: &'static str,
    bytes: Range<usize>,
    depth: u8,
) {
    if bytes.start >= bytes.end || key.trim().is_empty() {
        return;
    }
    let first_line = byte_to_line_1based(line_starts, bytes.start);
    let last_byte = bytes.end.saturating_sub(1).max(bytes.start);
    let last_line = byte_to_line_1based(line_starts, last_byte);
    let signature = clean_signature(src, bytes.clone(), 96);
    decls.push(Decl {
        key,
        short_name,
        kind,
        signature,
        bytes,
        first_line,
        last_line,
        depth,
    });
}

#[cfg(feature = "smart-nav-treesitter")]
fn rust_leading_attr_start(node: tree_sitter::Node<'_>) -> usize {
    let mut start = node.start_byte();
    let mut cur = node.prev_sibling();
    while let Some(prev) = cur {
        match prev.kind() {
            "attribute_item" => {
                start = prev.start_byte();
                cur = prev.prev_sibling();
            }
            "line_comment" | "block_comment" => {
                cur = prev.prev_sibling();
            }
            _ => break,
        }
    }
    start
}

#[cfg(feature = "smart-nav-treesitter")]
fn rust_type_name(node: tree_sitter::Node<'_>, src: &str) -> String {
    let raw = node_text(node, src).trim();
    let no_generics = raw.split('<').next().unwrap_or(raw).trim();
    no_generics
        .rsplit("::")
        .next()
        .unwrap_or(no_generics)
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim()
        .to_owned()
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_rust(
    root: tree_sitter::Node<'_>,
    src: &str,
    line_starts: &[usize],
    workspace: &Path,
    abs_path: &Path,
    decls: &mut Vec<Decl>,
    imports: &mut Vec<DepEdge>,
) {
    let mut cursor = root.walk();
    for child in root.children(&mut cursor) {
        if !node_is_reliable(child) {
            continue;
        }
        match child.kind() {
            "use_declaration" => {
                if let Some(edge) = extract_rust_use(child, src, workspace, abs_path) {
                    if !imports.iter().any(|e| e.target == edge.target) {
                        imports.push(edge);
                    }
                }
            }
            "function_item" => {
                if let Some(name) = child.child_by_field_name("name") {
                    let n = node_text(name, src).trim().to_owned();
                    let start = rust_leading_attr_start(child);
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        n.clone(),
                        n,
                        "fn",
                        start..child.end_byte(),
                        0,
                    );
                }
            }
            "struct_item" | "enum_item" | "type_item" | "const_item" | "static_item"
            | "mod_item" => {
                if let Some(name) = child.child_by_field_name("name") {
                    let n = node_text(name, src).trim().to_owned();
                    let kind = match child.kind() {
                        "struct_item" => "struct",
                        "enum_item" => "enum",
                        "type_item" => "type",
                        "const_item" => "const",
                        "static_item" => "static",
                        _ => "mod",
                    };
                    let start = rust_leading_attr_start(child);
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        n.clone(),
                        n,
                        kind,
                        start..child.end_byte(),
                        0,
                    );
                }
            }
            "trait_item" => {
                if let Some(name) = child.child_by_field_name("name") {
                    let trait_name = node_text(name, src).trim().to_owned();
                    let start = rust_leading_attr_start(child);
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        trait_name.clone(),
                        trait_name.clone(),
                        "trait",
                        start..child.end_byte(),
                        0,
                    );
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_rust_members(body, &trait_name, src, line_starts, decls);
                    }
                }
            }
            "impl_item" => {
                let owner = child
                    .child_by_field_name("type")
                    .map(|n| rust_type_name(n, src))
                    .filter(|s| !s.is_empty());
                if let Some(owner_name) = owner {
                    let trait_part = child
                        .child_by_field_name("trait")
                        .map(|n| rust_type_name(n, src))
                        .filter(|s| !s.is_empty());
                    let impl_key = match &trait_part {
                        Some(tr) => format!("impl {tr} for {owner_name}"),
                        None => format!("impl {owner_name}"),
                    };
                    let start = rust_leading_attr_start(child);
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        impl_key,
                        owner_name.clone(),
                        "impl",
                        start..child.end_byte(),
                        0,
                    );
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_rust_members(body, &owner_name, src, line_starts, decls);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_rust_members(
    body: tree_sitter::Node<'_>,
    owner: &str,
    src: &str,
    line_starts: &[usize],
    decls: &mut Vec<Decl>,
) {
    let mut cursor = body.walk();
    for item in body.children(&mut cursor) {
        if !node_is_reliable(item) {
            continue;
        }
        match item.kind() {
            "function_item" | "function_signature_item" => {
                if let Some(name) = item.child_by_field_name("name") {
                    let m = node_text(name, src).trim().to_owned();
                    let start = rust_leading_attr_start(item);
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        format!("{owner}::{m}"),
                        m,
                        "method",
                        start..item.end_byte(),
                        1,
                    );
                }
            }
            "const_item" | "type_item" => {
                if let Some(name) = item.child_by_field_name("name") {
                    let m = node_text(name, src).trim().to_owned();
                    let kind = if item.kind() == "const_item" {
                        "const"
                    } else {
                        "type"
                    };
                    let start = rust_leading_attr_start(item);
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        format!("{owner}::{m}"),
                        m,
                        kind,
                        start..item.end_byte(),
                        1,
                    );
                }
            }
            _ => {}
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_rust_use(
    node: tree_sitter::Node<'_>,
    src: &str,
    workspace: &Path,
    abs_path: &Path,
) -> Option<DepEdge> {
    let raw = node_text(node, src).trim();
    let is_reexport = raw.starts_with("pub ");
    let after_use = raw.split_once("use ")?.1.trim_end_matches(';').trim();
    let (base_dir, seg) = if let Some(rest) = after_use.strip_prefix("crate::") {
        // Find nearest `src/` ancestor of abs_path inside workspace.
        let src_dir = find_rust_src_dir(workspace, abs_path)?;
        let first = rest.split("::").next()?.trim();
        (src_dir, first)
    } else if let Some(rest) = after_use.strip_prefix("super::") {
        let parent = abs_path.parent()?.parent()?;
        let first = rest.split("::").next()?.trim();
        (parent.to_path_buf(), first)
    } else if let Some(rest) = after_use.strip_prefix("self::") {
        let dir = abs_path.parent()?;
        let first = rest.split("::").next()?.trim();
        (dir.to_path_buf(), first)
    } else {
        return None;
    };
    if seg.is_empty() || seg.contains('{') || seg == "*" {
        return None;
    }
    let candidates = [
        base_dir.join(format!("{seg}.rs")),
        base_dir.join(seg).join("mod.rs"),
    ];
    for cand in candidates {
        if let Some(rel) = resolve_workspace_file(workspace, &cand) {
            return Some(DepEdge {
                kind: if is_reexport {
                    EdgeKind::ReExports
                } else {
                    EdgeKind::Imports
                },
                target: rel,
                detail: Some(seg.to_owned()),
            });
        }
    }
    None
}

#[cfg(feature = "smart-nav-treesitter")]
fn find_rust_src_dir(workspace: &Path, abs_path: &Path) -> Option<PathBuf> {
    let mut cur = abs_path.parent();
    while let Some(dir) = cur {
        if dir.file_name().and_then(|n| n.to_str()) == Some("src") {
            return Some(dir.to_path_buf());
        }
        if dir == workspace {
            break;
        }
        cur = dir.parent();
    }
    None
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_js_ts(
    root: tree_sitter::Node<'_>,
    src: &str,
    line_starts: &[usize],
    workspace: &Path,
    abs_path: &Path,
    decls: &mut Vec<Decl>,
    imports: &mut Vec<DepEdge>,
) {
    let mut cursor = root.walk();
    for child in root.children(&mut cursor) {
        if !node_is_reliable(child) {
            continue;
        }
        match child.kind() {
            "import_statement" => {
                if let Some(edge) =
                    extract_js_ts_import(child, src, workspace, abs_path, EdgeKind::Imports)
                {
                    if !imports.iter().any(|e| e.target == edge.target) {
                        imports.push(edge);
                    }
                }
            }
            "export_statement" => {
                if child.child_by_field_name("source").is_some() {
                    if let Some(edge) =
                        extract_js_ts_import(child, src, workspace, abs_path, EdgeKind::ReExports)
                    {
                        if !imports.iter().any(|e| e.target == edge.target) {
                            imports.push(edge);
                        }
                    }
                } else if let Some(inner) = child.child_by_field_name("declaration") {
                    extract_js_ts_decl(inner, child.start_byte(), src, line_starts, decls);
                }
            }
            _ => extract_js_ts_decl(child, child.start_byte(), src, line_starts, decls),
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_js_ts_decl(
    node: tree_sitter::Node<'_>,
    outer_start: usize,
    src: &str,
    line_starts: &[usize],
    decls: &mut Vec<Decl>,
) {
    if !node_is_reliable(node) {
        return;
    }
    match node.kind() {
        "function_declaration" | "generator_function_declaration" | "function_signature" => {
            if let Some(name) = node.child_by_field_name("name") {
                let n = node_text(name, src).trim().to_owned();
                push_decl(
                    decls,
                    src,
                    line_starts,
                    n.clone(),
                    n,
                    "fn",
                    outer_start..node.end_byte(),
                    0,
                );
            }
        }
        "class_declaration" | "abstract_class_declaration" => {
            if let Some(name) = node.child_by_field_name("name") {
                let class_name = node_text(name, src).trim().to_owned();
                push_decl(
                    decls,
                    src,
                    line_starts,
                    class_name.clone(),
                    class_name.clone(),
                    "class",
                    outer_start..node.end_byte(),
                    0,
                );
                if let Some(body) = node.child_by_field_name("body") {
                    extract_js_ts_class_members(body, &class_name, src, line_starts, decls);
                }
            }
        }
        "interface_declaration" | "type_alias_declaration" | "enum_declaration" => {
            if let Some(name) = node.child_by_field_name("name") {
                let n = node_text(name, src).trim().to_owned();
                let kind = match node.kind() {
                    "interface_declaration" => "interface",
                    "type_alias_declaration" => "type",
                    _ => "enum",
                };
                push_decl(
                    decls,
                    src,
                    line_starts,
                    n.clone(),
                    n,
                    kind,
                    outer_start..node.end_byte(),
                    0,
                );
            }
        }
        "lexical_declaration" | "variable_declaration" => {
            let mut cur = node.walk();
            for child in node.children(&mut cur) {
                if child.kind() != "variable_declarator" || !node_is_reliable(child) {
                    continue;
                }
                let Some(name_node) = child.child_by_field_name("name") else {
                    continue;
                };
                if name_node.kind() != "identifier" {
                    continue;
                }
                let n = node_text(name_node, src).trim().to_owned();
                if n.is_empty() {
                    continue;
                }
                let kind = match child.child_by_field_name("value").map(|v| v.kind()) {
                    Some("class") => "class",
                    Some("arrow_function" | "function_expression" | "function") => "fn",
                    _ => "const",
                };
                push_decl(
                    decls,
                    src,
                    line_starts,
                    n.clone(),
                    n,
                    kind,
                    outer_start..node.end_byte(),
                    0,
                );
            }
        }
        _ => {}
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_js_ts_class_members(
    body: tree_sitter::Node<'_>,
    class_name: &str,
    src: &str,
    line_starts: &[usize],
    decls: &mut Vec<Decl>,
) {
    let mut cur = body.walk();
    for member in body.children(&mut cur) {
        if !node_is_reliable(member) {
            continue;
        }
        match member.kind() {
            "method_definition" | "abstract_method_signature" => {
                if let Some(name) = member.child_by_field_name("name") {
                    let m = node_text(name, src).trim().to_owned();
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        format!("{class_name}.{m}"),
                        m,
                        "method",
                        member.start_byte()..member.end_byte(),
                        1,
                    );
                }
            }
            "public_field_definition" | "field_definition" => {
                let is_fn = member
                    .child_by_field_name("value")
                    .is_some_and(|v| matches!(v.kind(), "arrow_function" | "function_expression"));
                if is_fn {
                    if let Some(name) = member.child_by_field_name("name") {
                        let m = node_text(name, src).trim().to_owned();
                        push_decl(
                            decls,
                            src,
                            line_starts,
                            format!("{class_name}.{m}"),
                            m,
                            "method",
                            member.start_byte()..member.end_byte(),
                            1,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_js_ts_import(
    node: tree_sitter::Node<'_>,
    src: &str,
    workspace: &Path,
    abs_path: &Path,
    kind: EdgeKind,
) -> Option<DepEdge> {
    let source = node.child_by_field_name("source")?;
    let spec = node_text(source, src)
        .trim()
        .trim_matches(|c| c == '\'' || c == '"');
    if !spec.starts_with("./") && !spec.starts_with("../") {
        return None;
    }
    let dir = abs_path.parent()?;
    let rel = resolve_js_ts_relative(workspace, dir, spec)?;
    Some(DepEdge {
        kind,
        target: rel,
        detail: None,
    })
}

#[cfg(feature = "smart-nav-treesitter")]
fn resolve_js_ts_relative(workspace: &Path, dir: &Path, spec: &str) -> Option<String> {
    let raw = dir.join(spec);
    if raw.is_file() {
        return resolve_workspace_file(workspace, &raw);
    }
    // TypeScript ESM imports often write `.js` for `.ts`/`.tsx` files.
    let stem_path = if let Some(stripped) = spec.strip_suffix(".js") {
        dir.join(stripped)
    } else if let Some(stripped) = spec.strip_suffix(".jsx") {
        dir.join(stripped)
    } else if let Some(stripped) = spec.strip_suffix(".mjs") {
        dir.join(stripped)
    } else {
        raw.clone()
    };
    const EXTS: &[&str] = &["ts", "tsx", "js", "jsx", "mts", "mjs", "cjs"];
    for ext in EXTS {
        let mut p = stem_path.as_os_str().to_os_string();
        p.push(".");
        p.push(ext);
        let cand = PathBuf::from(p);
        if let Some(rel) = resolve_workspace_file(workspace, &cand) {
            return Some(rel);
        }
    }
    for ext in EXTS {
        let cand = raw.join(format!("index.{ext}"));
        if let Some(rel) = resolve_workspace_file(workspace, &cand) {
            return Some(rel);
        }
    }
    None
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_python(
    root: tree_sitter::Node<'_>,
    src: &str,
    line_starts: &[usize],
    workspace: &Path,
    abs_path: &Path,
    decls: &mut Vec<Decl>,
    imports: &mut Vec<DepEdge>,
) {
    let mut cur = root.walk();
    for child in root.children(&mut cur) {
        if !node_is_reliable(child) {
            continue;
        }
        match child.kind() {
            "import_from_statement" => {
                if let Some(edge) = extract_python_relative_import(child, src, workspace, abs_path)
                {
                    if !imports.iter().any(|e| e.target == edge.target) {
                        imports.push(edge);
                    }
                }
            }
            "decorated_definition" => {
                if let Some(def) = child.child_by_field_name("definition") {
                    extract_python_def(def, child.start_byte(), None, src, line_starts, decls);
                }
            }
            "function_definition" | "class_definition" => {
                extract_python_def(child, child.start_byte(), None, src, line_starts, decls);
            }
            "expression_statement" => {
                if let Some(assign) = child.named_child(0) {
                    if assign.kind() == "assignment" && node_is_reliable(assign) {
                        if let Some(left) = assign.child_by_field_name("left") {
                            if left.kind() == "identifier" {
                                let name = node_text(left, src).trim().to_owned();
                                if !name.is_empty() && !name.starts_with('_') {
                                    push_decl(
                                        decls,
                                        src,
                                        line_starts,
                                        name.clone(),
                                        name,
                                        "const",
                                        child.start_byte()..child.end_byte(),
                                        0,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_python_def(
    node: tree_sitter::Node<'_>,
    outer_start: usize,
    owner: Option<&str>,
    src: &str,
    line_starts: &[usize],
    decls: &mut Vec<Decl>,
) {
    if !node_is_reliable(node) {
        return;
    }
    let Some(name_node) = node.child_by_field_name("name") else {
        return;
    };
    let name = node_text(name_node, src).trim().to_owned();
    let (key, kind, depth) = match (node.kind(), owner) {
        ("function_definition", Some(cls)) => (format!("{cls}.{name}"), "method", 1u8),
        ("function_definition", None) => (name.clone(), "fn", 0u8),
        ("class_definition", None) => (name.clone(), "class", 0u8),
        _ => return,
    };
    push_decl(
        decls,
        src,
        line_starts,
        key,
        name.clone(),
        kind,
        outer_start..node.end_byte(),
        depth,
    );
    if node.kind() == "class_definition" && owner.is_none() {
        if let Some(body) = node.child_by_field_name("body") {
            let mut cur = body.walk();
            for member in body.children(&mut cur) {
                if !node_is_reliable(member) {
                    continue;
                }
                match member.kind() {
                    "decorated_definition" => {
                        if let Some(def) = member.child_by_field_name("definition") {
                            extract_python_def(
                                def,
                                member.start_byte(),
                                Some(&name),
                                src,
                                line_starts,
                                decls,
                            );
                        }
                    }
                    "function_definition" => {
                        extract_python_def(
                            member,
                            member.start_byte(),
                            Some(&name),
                            src,
                            line_starts,
                            decls,
                        );
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_python_relative_import(
    node: tree_sitter::Node<'_>,
    src: &str,
    workspace: &Path,
    abs_path: &Path,
) -> Option<DepEdge> {
    let mod_node = node.child_by_field_name("module_name")?;
    if mod_node.kind() != "relative_import" {
        return None;
    }
    let raw = node_text(mod_node, src).trim();
    let dots = raw.bytes().take_while(|&b| b == b'.').count();
    if dots == 0 {
        return None;
    }
    let rest = raw[dots..].trim();
    let mut base = abs_path.parent()?.to_path_buf();
    for _ in 1..dots {
        base = base.parent()?.to_path_buf();
    }
    if rest.is_empty() {
        return None;
    }
    let mut target_base = base;
    for part in rest.split('.') {
        if !part.is_empty() {
            target_base.push(part);
        }
    }
    let py_file = target_base.with_extension("py");
    let init_file = target_base.join("__init__.py");
    for cand in [py_file, init_file] {
        if let Some(rel) = resolve_workspace_file(workspace, &cand) {
            return Some(DepEdge {
                kind: EdgeKind::Imports,
                target: rel,
                detail: Some(rest.to_owned()),
            });
        }
    }
    None
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_go(
    root: tree_sitter::Node<'_>,
    src: &str,
    line_starts: &[usize],
    decls: &mut Vec<Decl>,
) {
    let mut cur = root.walk();
    for child in root.children(&mut cur) {
        if !node_is_reliable(child) {
            continue;
        }
        match child.kind() {
            "function_declaration" => {
                if let Some(name) = child.child_by_field_name("name") {
                    let n = node_text(name, src).trim().to_owned();
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        n.clone(),
                        n,
                        "fn",
                        child.start_byte()..child.end_byte(),
                        0,
                    );
                }
            }
            "method_declaration" => {
                let name = child
                    .child_by_field_name("name")
                    .map(|n| node_text(n, src).trim().to_owned());
                let recv = child
                    .child_by_field_name("receiver")
                    .and_then(|r| extract_go_receiver_type(r, src));
                if let Some(m) = name {
                    let key = match recv {
                        Some(r) => format!("{r}.{m}"),
                        None => m.clone(),
                    };
                    push_decl(
                        decls,
                        src,
                        line_starts,
                        key,
                        m,
                        "method",
                        child.start_byte()..child.end_byte(),
                        1,
                    );
                }
            }
            "type_declaration" => {
                let mut tcur = child.walk();
                for spec in child.children(&mut tcur) {
                    if spec.kind() == "type_spec" && node_is_reliable(spec) {
                        if let Some(name) = spec.child_by_field_name("name") {
                            let n = node_text(name, src).trim().to_owned();
                            push_decl(
                                decls,
                                src,
                                line_starts,
                                n.clone(),
                                n,
                                "type",
                                child.start_byte()..child.end_byte(),
                                0,
                            );
                        }
                    }
                }
            }
            "const_declaration" | "var_declaration" => {
                let kind = if child.kind() == "const_declaration" {
                    "const"
                } else {
                    "var"
                };
                let mut vcur = child.walk();
                for spec in child.children(&mut vcur) {
                    if matches!(spec.kind(), "const_spec" | "var_spec") && node_is_reliable(spec) {
                        if let Some(name) = spec.child_by_field_name("name") {
                            let n = node_text(name, src).trim().to_owned();
                            if !n.is_empty() && n != "_" {
                                push_decl(
                                    decls,
                                    src,
                                    line_starts,
                                    n.clone(),
                                    n,
                                    kind,
                                    spec.start_byte()..spec.end_byte(),
                                    0,
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(feature = "smart-nav-treesitter")]
fn extract_go_receiver_type(recv: tree_sitter::Node<'_>, src: &str) -> Option<String> {
    let raw = node_text(recv, src)
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim();
    let ty = raw.split_whitespace().last()?;
    let clean = ty
        .trim_start_matches('*')
        .split('[')
        .next()
        .unwrap_or(ty)
        .trim();
    (!clean.is_empty()).then(|| clean.to_owned())
}

#[cfg(feature = "smart-nav-treesitter")]
fn resolve_workspace_file(workspace: &Path, candidate: &Path) -> Option<String> {
    if !candidate.is_file() {
        return None;
    }
    let root = workspace.canonical().ok()?;
    let resolved = candidate.canonical().ok()?;
    let rel = resolved.strip_prefix(&root).ok()?;
    Some(rel.to_string_lossy().replace('\\', "/"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_workspace(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("turnq-code-nav-{label}-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_selector_validates_conflicts() {
        assert_eq!(
            parse_selector(&json!({"path": "a.rs"}), 200, 2000).unwrap(),
            ReadSelector::Auto
        );
        assert_eq!(
            parse_selector(
                &json!({"path": "a.rs", "symbol": "Client::send"}),
                200,
                2000
            )
            .unwrap(),
            ReadSelector::Symbol("Client::send".into())
        );
        assert_eq!(
            parse_selector(
                &json!({"path": "a.rs", "offset": 10, "limit": 20}),
                200,
                2000
            )
            .unwrap(),
            ReadSelector::Lines {
                offset: 10,
                limit: 20
            }
        );
        assert!(parse_selector(
            &json!({"path": "a.rs", "symbol": "foo", "offset": 1}),
            200,
            2000
        )
        .is_err());
        assert!(parse_selector(
            &json!({"path": "a.rs", "mode": "outline", "limit": 50}),
            200,
            2000
        )
        .is_err());
    }

    #[cfg(feature = "smart-nav-treesitter")]
    #[test]
    fn rust_extraction_includes_attributes_and_detects_ambiguity() {
        let ws = temp_workspace("rust");
        let src_dir = ws.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("helper.rs"), "pub fn help() {}\n").unwrap();
        let file = src_dir.join("client.rs");
        let code = r#"use crate::helper::help;

#[derive(Debug)]
pub struct Client {
    ready: bool,
}

pub struct Mock;

impl Mock {
    pub fn send(&self) -> bool {
        false
    }
}

impl Client {
    #[inline]
    pub fn send(&self) -> bool {
        help();
        self.ready
    }
}
"#;
        fs::write(&file, code).unwrap();

        let mut cache = NavCache::default();
        let nav = cache
            .get_or_parse(&ws, &file, "src/client.rs", code)
            .expect("rust nav");

        assert_eq!(nav.imports.len(), 1);
        assert_eq!(nav.imports[0].target, "src/helper.rs");

        // Ambiguous unqualified `send` must NEVER silently pick first match.
        match nav.lookup_symbol("send") {
            SymbolMatch::Ambiguous(cands) => assert_eq!(cands.len(), 2),
            other => panic!("expected Ambiguous, got {other:?}"),
        }

        // Qualified lookup works with both `::` and `.` separators.
        let decl = match nav.lookup_symbol("Client::send") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected Unique, got {other:?}"),
        };
        assert_eq!(decl.first_line, 17); // includes `#[inline]`
        assert_eq!(decl.last_line, 21);

        let dot_decl = match nav.lookup_symbol("Client.send") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected Unique for dot lookup, got {other:?}"),
        };
        assert_eq!(dot_decl.key, "Client::send");

        // Enclosing decl inside Client::send resolves to the method, not the impl block.
        let enc = nav.enclosing_decl(19).expect("enclosing");
        assert_eq!(enc.key, "Client::send");

        let _ = fs::remove_dir_all(&ws);
    }

    #[cfg(feature = "smart-nav-treesitter")]
    #[test]
    fn typescript_extraction_resolves_relative_imports_and_methods() {
        let ws = temp_workspace("ts");
        let src_dir = ws.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("ledger.ts"), "export interface Ledger {}\n").unwrap();
        let file = src_dir.join("compact.ts");
        let code = r#"import { Ledger } from './ledger';

export interface CompactionState {
  count: number;
}

export class Compactor {
  async compact(msgs: string[]): Promise<number> {
    return msgs.length;
  }
}

export const estimateTokens = (s: string): number => {
  return Math.ceil(s.length / 4);
};
"#;
        fs::write(&file, code).unwrap();

        let mut cache = NavCache::default();
        let nav = cache
            .get_or_parse(&ws, &file, "src/compact.ts", code)
            .expect("ts nav");
        assert_eq!(nav.imports.len(), 1);
        assert_eq!(nav.imports[0].target, "src/ledger.ts");

        let method = match nav.lookup_symbol("Compactor.compact") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected Unique, got {other:?}"),
        };
        assert_eq!(method.first_line, 8);
        assert_eq!(method.last_line, 10);

        let arrow = match nav.lookup_symbol("estimateTokens") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected Unique arrow fn, got {other:?}"),
        };
        assert_eq!(arrow.first_line, 13);

        // Top-level `export const` object literals (e.g. CURRENCY_DECIMALS from Step 6 nav_01)
        // must be indexed and directly readable by symbol.
        let const_file = src_dir.join("currency.ts");
        let const_code = r#"export const CURRENCY_DECIMALS: Record<string, number> = {
  USD: 2,
  JPY: 0,
  KWD: 3,
} as const;

export function roundAmount(code: string, n: number): number {
  const d = CURRENCY_DECIMALS[code] ?? 2;
  return Number(n.toFixed(d));
}
"#;
        fs::write(&const_file, const_code).unwrap();
        let cnav = cache
            .get_or_parse(&ws, &const_file, "src/currency.ts", const_code)
            .expect("ts const nav");
        let cdecl = match cnav.lookup_symbol("CURRENCY_DECIMALS") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected Unique for CURRENCY_DECIMALS, got {other:?}"),
        };
        assert_eq!(cdecl.kind, "const");
        assert_eq!(cdecl.first_line, 1);
        assert_eq!(cdecl.last_line, 5);

        let missing =
            render_symbol_not_found_payload("src/currency.ts", &cnav, "NON_EXISTENT", &[], 2048);
        assert_eq!(missing["kind"], "symbol_not_found");
        assert_eq!(missing["symbol"], "NON_EXISTENT");
        assert!(missing["hint"].as_str().unwrap().contains("Do NOT retry"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[cfg(feature = "smart-nav-treesitter")]
    #[test]
    fn python_decorators_and_go_receivers_are_extracted() {
        let ws = temp_workspace("pygo");
        let py_file = ws.join("worker.py");
        let py_code = r#"class Runner:
    @staticmethod
    def run(x: int) -> int:
        return x + 1
"#;
        fs::write(&py_file, py_code).unwrap();

        let go_file = ws.join("server.go");
        let go_code = r#"package main

type Server struct{}

func (s *Server) Handle() error {
    return nil
}
"#;
        fs::write(&go_file, go_code).unwrap();

        let mut cache = NavCache::default();
        let py_nav = cache
            .get_or_parse(&ws, &py_file, "worker.py", py_code)
            .expect("py nav");
        let py_run = match py_nav.lookup_symbol("Runner.run") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected py Unique, got {other:?}"),
        };
        assert_eq!(py_run.first_line, 2); // includes `@staticmethod`
        assert_eq!(py_run.last_line, 4);

        let go_nav = cache
            .get_or_parse(&ws, &go_file, "server.go", go_code)
            .expect("go nav");
        let go_handle = match go_nav.lookup_symbol("Server.Handle") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected go Unique, got {other:?}"),
        };
        assert_eq!(go_handle.first_line, 5);
        assert_eq!(go_handle.last_line, 7);

        let _ = fs::remove_dir_all(&ws);
    }

    #[cfg(feature = "smart-nav-treesitter")]
    #[test]
    fn oversized_symbol_payload_is_valid_json_with_next_continuation() {
        let ws = temp_workspace("oversized");
        let file = ws.join("big.rs");
        let mut code = String::from("pub fn huge() {\n");
        for i in 0..200 {
            code.push_str(&format!("    let v_{i} = {i};\n"));
        }
        code.push_str("}\n");
        fs::write(&file, &code).unwrap();

        let mut cache = NavCache::default();
        let nav = cache
            .get_or_parse(&ws, &file, "big.rs", &code)
            .expect("big nav");
        let decl = match nav.lookup_symbol("huge") {
            SymbolMatch::Unique(d) => d,
            other => panic!("expected Unique, got {other:?}"),
        };
        let lines: Vec<&str> = code.lines().collect();
        let payload = render_symbol_payload("big.rs", &nav, decl, &lines, &[], 4096);
        assert_eq!(payload["kind"], "source");
        assert_eq!(payload["truncated"], true);
        assert!(payload.to_string().len() <= 4096);
        assert!(payload["next"]["offset"].as_u64().unwrap() > 1);

        let _ = fs::remove_dir_all(&ws);
    }
}
