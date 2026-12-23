//! Zero-GPU curated Foundry Doc Packs: Ed25519-signed registry & local BM25 library
//! API cards installed into `~/.turnq/foundry/packs/` (fetched via `turnq pull <model>`,
//! `turnq pack sync`, or `turnq pack pull <slug>`), auto-matched with semver awareness
//! across npm, PyPI, Cargo, and Go workspaces for offline use.
//!
//! Empirical motivation (`P1.M22 E2/A1`): on API-disjoint modern JS/TS holdout
//! tasks (`vitest3`, `zod4`, `effect3`, `react19`), local BM25 doc retrieval
//! delivered `+17.50 pp` accuracy over base (`p = 0.00418`) and `+15.00 pp`
//! over docs-privileged LoRA at `0.35 ms` latency and `$0` GPU cost.

use crate::coding_tools::simple_glob_match;
use crate::config::AdapterSelection;
use crate::foundry::{self, Chunk, FoundryIndex, SearchHit};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Minimum BM25 score required for Turn-0 doc-pack auto-prefetch so generic
/// prompts that do not reference a library API receive zero prompt overhead.
/// Large packs (>= 12 cards) have higher BM25 IDF and use a stricter gate
/// verified at 100% Recall@2 and 0% neutral false positives (P1.M23 Step 5).
const PREFETCH_MIN_SCORE_SMALL: f64 = 1.5;
const PREFETCH_MIN_SCORE_LARGE: f64 = 6.0;
const LARGE_PACK_CARD_THRESHOLD: usize = 12;
const ERROR_HINT_MIN_SCORE_SMALL: f64 = 3.0;
const ERROR_HINT_MIN_SCORE_LARGE: f64 = 6.5;
const ERROR_HINT_MAX_CHARS: usize = 1_400;
const DEFAULT_PACK_PREFETCH_CHARS: usize = 3_200;
const DEFAULT_PACK_PREFETCH_TOP_K: usize = 2;
const PROJECT_DEPTH: usize = 2;
const PROJECT_DIRS: usize = 200;
const SKIPPED_DIRS: [&str; 9] = [
    "node_modules",
    "target",
    "dist",
    "build",
    "vendor",
    "out",
    ".venv",
    "venv",
    "__pycache__",
];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DocPacksMode {
    #[default]
    Auto,
    Off,
    Explicit(Vec<String>),
}

impl DocPacksMode {
    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(
                "Doc packs value cannot be empty. Use `auto`, `off`, or comma-separated pack names."
                    .into(),
            );
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "auto" | "on" | "true" => Ok(Self::Auto),
            "off" | "none" | "false" => Ok(Self::Off),
            _ => {
                let mut names = Vec::new();
                for part in trimmed.split(',') {
                    let slug = foundry::normalize_index_name(part)?;
                    if !names.contains(&slug) {
                        names.push(slug);
                    }
                }
                if names.is_empty() {
                    return Err(
                        "Doc packs list must contain at least one pack name, `auto`, or `off`."
                            .into(),
                    );
                }
                Ok(Self::Explicit(names))
            }
        }
    }
}

impl<'de> Deserialize<'de> for DocPacksMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Bool(bool),
            Str(String),
            List(Vec<String>),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Bool(true) => Ok(Self::Auto),
            Raw::Bool(false) => Ok(Self::Off),
            Raw::Str(s) => Self::parse_cli(&s).map_err(serde::de::Error::custom),
            Raw::List(items) => {
                if items.is_empty() {
                    return Ok(Self::Off);
                }
                let mut names = Vec::new();
                for item in items {
                    let slug =
                        foundry::normalize_index_name(&item).map_err(serde::de::Error::custom)?;
                    if !names.contains(&slug) {
                        names.push(slug);
                    }
                }
                Ok(Self::Explicit(names))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RecommendedLora {
    pub slug: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default)]
    pub when_thinking_off_only: bool,
}

impl RecommendedLora {
    pub fn spec(&self) -> String {
        match self.version.as_deref().filter(|v| !v.trim().is_empty()) {
            Some(ver) => format!("{}@{ver}", self.slug),
            None => self.slug.clone(),
        }
    }
}

impl<'de> Deserialize<'de> for RecommendedLora {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Spec(String),
            Obj {
                slug: String,
                #[serde(default)]
                version: Option<String>,
                #[serde(default)]
                scale: Option<f64>,
                #[serde(default)]
                when_thinking_off_only: bool,
            },
        }
        match Raw::deserialize(deserializer)? {
            Raw::Spec(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(serde::de::Error::custom(
                        "recommended_lora string cannot be empty",
                    ));
                }
                let (slug, version) = match trimmed.rsplit_once('@') {
                    Some((s, v)) if !s.is_empty() && !v.is_empty() => {
                        (s.to_owned(), Some(v.to_owned()))
                    }
                    _ => (trimmed.to_owned(), None),
                };
                Ok(Self {
                    slug,
                    version,
                    scale: None,
                    when_thinking_off_only: false,
                })
            }
            Raw::Obj {
                slug,
                version,
                scale,
                when_thinking_off_only,
            } => Ok(Self {
                slug,
                version,
                scale,
                when_thinking_off_only,
            }),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocPack {
    pub name: String,
    pub title: String,
    pub version: String,
    #[serde(default)]
    pub ecosystem: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semver_range: Option<String>,
    #[serde(default)]
    pub packages: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_lora: Option<RecommendedLora>,
    #[serde(default)]
    pub recommended_checks: Vec<String>,
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocPackSummary {
    pub name: String,
    pub title: String,
    pub version: String,
    pub source: String,
    #[serde(default)]
    pub ecosystem: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semver_range: Option<String>,
    pub packages: Vec<String>,
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_lora: Option<RecommendedLora>,
    #[serde(default)]
    pub recommended_checks: Vec<String>,
    pub cards_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorkspaceDep {
    pub ecosystem: String,
    pub name: String,
    pub version_spec: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ActivePackMatch {
    pub name: String,
    pub ecosystem: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PackRecommendations {
    pub loras: Vec<(String, RecommendedLora)>,
    pub checks: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct DocHint {
    pub pack: String,
    pub symbol: String,
    pub score: f64,
    pub matched_terms: usize,
    pub hint: String,
}

impl DocPack {
    fn to_foundry_index(&self) -> FoundryIndex {
        FoundryIndex {
            schema_version: 1,
            name: self.name.clone(),
            source_path: format!("doc-pack://{}@{}", self.name, self.version),
            indexed_at_unix: 0,
            files_count: self.chunks.len(),
            commits_count: 0,
            chunks: self.chunks.clone(),
        }
    }
}

#[cfg(test)]
fn card(pack: &str, symbol: &str, content: &str) -> Chunk {
    Chunk {
        path: format!("packs/{pack}.md"),
        kind: "doc".to_owned(),
        symbol: symbol.to_owned(),
        start_line: 0,
        end_line: 0,
        content: content.trim().to_owned(),
    }
}

pub fn packs_dir() -> Option<PathBuf> {
    foundry::foundry_dir().ok().map(|dir| dir.join("packs"))
}

fn load_custom_packs() -> Vec<DocPack> {
    let Some(dir) = packs_dir() else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".sig.json"))
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(mut pack) = serde_json::from_str::<DocPack>(&raw) {
            if let Ok(slug) = foundry::normalize_index_name(&pack.name) {
                pack.name = slug;
                out.push(pack);
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Returns all locally installed doc packs from `~/.turnq/foundry/packs/*.json`
/// (pulled from the Ed25519-signed registry via `turnq pull <model>`, `turnq pack pull`,
/// or `turnq pack sync`, or placed locally for offline use).
/// No packs are embedded inside the TurnQ binary.
pub fn all_packs() -> Vec<DocPack> {
    let mut by_name: BTreeMap<String, DocPack> = BTreeMap::new();
    for pack in load_custom_packs() {
        by_name.insert(pack.name.clone(), pack);
    }
    by_name.into_values().collect()
}

pub fn list_pack_summaries() -> Vec<DocPackSummary> {
    let dir = packs_dir();
    all_packs()
        .into_iter()
        .map(|p| {
            let signed = dir
                .as_ref()
                .is_some_and(|d| d.join(format!("{}.sig.json", p.name)).is_file());
            DocPackSummary {
                source: if signed {
                    "registry".to_owned()
                } else {
                    "local".to_owned()
                },
                cards_count: p.chunks.len(),
                name: p.name,
                title: p.title,
                version: p.version,
                ecosystem: p.ecosystem,
                semver_range: p.semver_range,
                packages: p.packages,
                files: p.files,
                recommended_lora: p.recommended_lora,
                recommended_checks: p.recommended_checks,
            }
        })
        .collect()
}

pub fn load_pack_as_index(name: &str) -> Option<FoundryIndex> {
    let slug = foundry::normalize_index_name(name).ok()?;
    all_packs()
        .into_iter()
        .find(|p| p.name == slug)
        .map(|p| p.to_foundry_index())
}

/// Detects active doc packs for `workspace` according to `mode`, returning
/// match details (ecosystem and matching package/version or file trigger).
pub(crate) fn resolve_active_pack_matches(
    workspace: &Path,
    mode: &DocPacksMode,
) -> Vec<ActivePackMatch> {
    let packs = all_packs();
    match mode {
        DocPacksMode::Off => Vec::new(),
        DocPacksMode::Explicit(requested) => {
            let by_name: BTreeMap<&str, &DocPack> =
                packs.iter().map(|p| (p.name.as_str(), p)).collect();
            let mut out = Vec::new();
            for name in requested {
                if let Ok(slug) = foundry::normalize_index_name(name) {
                    if let Some(pack) = by_name.get(slug.as_str()) {
                        out.push(ActivePackMatch {
                            name: pack.name.clone(),
                            ecosystem: pack.ecosystem.clone(),
                            reason: "explicit".to_owned(),
                        });
                    }
                }
            }
            out
        }
        DocPacksMode::Auto => {
            let detected_deps = collect_workspace_deps(workspace);
            let mut active = Vec::new();
            for pack in &packs {
                if let Some(reason) = match_pack_to_workspace(pack, workspace, &detected_deps) {
                    active.push(ActivePackMatch {
                        name: pack.name.clone(),
                        ecosystem: pack.ecosystem.clone(),
                        reason,
                    });
                }
            }
            active
        }
    }
}

/// Detects active doc packs for `workspace` according to `mode`.
pub(crate) fn resolve_active_packs(workspace: &Path, mode: &DocPacksMode) -> Vec<String> {
    resolve_active_pack_matches(workspace, mode)
        .into_iter()
        .map(|m| m.name)
        .collect()
}

pub(crate) fn match_pack_to_workspace(
    pack: &DocPack,
    workspace: &Path,
    deps: &[WorkspaceDep],
) -> Option<String> {
    let pack_eco = pack.ecosystem.trim().to_ascii_lowercase();
    let matching_deps: Vec<&WorkspaceDep> = deps
        .iter()
        .filter(|dep| {
            let eco_ok = pack_eco.is_empty() || dep.ecosystem == pack_eco;
            eco_ok
                && pack
                    .packages
                    .iter()
                    .any(|pkg| package_names_match(&dep.ecosystem, &dep.name, pkg))
        })
        .collect();

    if !matching_deps.is_empty() {
        if let Some(range) = pack
            .semver_range
            .as_deref()
            .filter(|r| !r.trim().is_empty())
        {
            let primary_pkg = pack.packages.first().map(String::as_str);
            let primary_deps: Vec<&WorkspaceDep> = primary_pkg
                .map(|p| {
                    matching_deps
                        .iter()
                        .copied()
                        .filter(|d| package_names_match(&d.ecosystem, &d.name, p))
                        .collect()
                })
                .unwrap_or_default();

            if !primary_deps.is_empty() {
                if let Some(dep) = primary_deps
                    .iter()
                    .find(|d| semver_spec_matches_range(&d.version_spec, range))
                {
                    return Some(format!(
                        "{}:{}@{} ({range})",
                        dep.ecosystem, dep.name, dep.version_spec
                    ));
                }
                // Primary package is explicitly declared at an incompatible version;
                // do NOT fall back to config-file globs (prevents cross-major contamination).
                return None;
            }

            if let Some(dep) = matching_deps
                .iter()
                .find(|d| semver_spec_matches_range(&d.version_spec, range))
            {
                return Some(format!(
                    "{}:{}@{} ({range})",
                    dep.ecosystem, dep.name, dep.version_spec
                ));
            }
            return None;
        }
        let dep = matching_deps[0];
        return Some(format!(
            "{}:{}@{}",
            dep.ecosystem, dep.name, dep.version_spec
        ));
    }

    for pat in &pack.files {
        if workspace_matches_pattern(workspace, pat) {
            return Some(format!("file:{pat}"));
        }
    }
    None
}

/// Collects paired LoRA and completion-check recommendations from active doc packs.
pub(crate) fn pack_recommendations(active_packs: &[String]) -> PackRecommendations {
    let packs = all_packs();
    let by_name: BTreeMap<&str, &DocPack> = packs.iter().map(|p| (p.name.as_str(), p)).collect();
    let mut rec = PackRecommendations::default();
    let mut seen_loras = BTreeSet::new();
    let mut seen_checks = BTreeSet::new();
    for name in active_packs {
        let Some(pack) = by_name.get(name.as_str()) else {
            continue;
        };
        if let Some(lora) = &pack.recommended_lora {
            if seen_loras.insert(lora.slug.clone()) {
                rec.loras.push((pack.name.clone(), lora.clone()));
            }
        }
        for chk in &pack.recommended_checks {
            let trimmed = chk.trim().to_ascii_lowercase();
            if !trimmed.is_empty() && seen_checks.insert(trimmed.clone()) {
                rec.checks.push(trimmed);
            }
        }
    }
    rec
}

/// Matches an active doc pack's `recommended_lora` to an already-loaded profile
/// adapter alias, returning `(pack_name, AdapterSelection)`.
pub(crate) fn resolve_pack_recommended_lora(
    active_packs: &[String],
    enabled_adapters: &[String],
    thinking_is_off: bool,
) -> Option<(String, AdapterSelection)> {
    if active_packs.is_empty() || enabled_adapters.is_empty() {
        return None;
    }
    let rec = pack_recommendations(active_packs);
    for (pack_name, lora) in rec.loras {
        if lora.when_thinking_off_only && !thinking_is_off {
            continue;
        }
        if let Some(alias) = match_enabled_adapter_alias(&lora.slug, &pack_name, enabled_adapters) {
            let scale = lora
                .scale
                .filter(|s| s.is_finite() && (0.0..=2.0).contains(s))
                .unwrap_or(1.0);
            return Some((pack_name, AdapterSelection { alias, scale }));
        }
    }
    None
}

fn match_enabled_adapter_alias(
    slug: &str,
    pack_name: &str,
    enabled_adapters: &[String],
) -> Option<String> {
    let slug_l = slug.to_ascii_lowercase();
    let slug_no_mod = slug_l.strip_prefix("mod-").unwrap_or(&slug_l);
    let pack_l = pack_name.to_ascii_lowercase();

    // The alias `turnq pull` registers the release under, such as `nextjs16-qwen4`.
    let installed = crate::install::adapter_alias_for_slug(slug);
    for alias in enabled_adapters {
        let al = alias.to_ascii_lowercase();
        if al == slug_l || al == slug_no_mod || al == pack_l || al == installed {
            return Some(alias.clone());
        }
    }
    for alias in enabled_adapters {
        let al = alias.to_ascii_lowercase();
        if al.len() >= 4 && (slug_l.contains(&al) || al.contains(slug_no_mod)) {
            return Some(alias.clone());
        }
    }
    None
}

pub fn search_packs(pack_names: &[String], query: &str, top_k: usize) -> Vec<SearchHit> {
    if query.trim().is_empty() || top_k == 0 {
        return Vec::new();
    }
    let packs = all_packs();
    let scope: Vec<&DocPack> = if pack_names.is_empty() {
        packs.iter().collect()
    } else {
        let wanted: BTreeSet<String> = pack_names
            .iter()
            .filter_map(|n| foundry::normalize_index_name(n).ok())
            .collect();
        packs.iter().filter(|p| wanted.contains(&p.name)).collect()
    };

    let mut all_hits = Vec::new();
    for pack in scope {
        let idx = pack.to_foundry_index();
        all_hits.extend(foundry::search_index(&idx, query, top_k));
    }
    all_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.index.cmp(&b.index))
            .then_with(|| a.symbol.cmp(&b.symbol))
    });
    all_hits.truncate(top_k);
    all_hits
}

pub(crate) fn clears_prefetch_gate(hit: &SearchHit, pack_cards_count: usize) -> bool {
    let min_score = if pack_cards_count >= LARGE_PACK_CARD_THRESHOLD {
        PREFETCH_MIN_SCORE_LARGE
    } else {
        PREFETCH_MIN_SCORE_SMALL
    };
    hit.score >= min_score && hit.matched_terms >= 2
}

/// Turn-0 compact doc-pack prefetch: retrieves up to `top_k = 2` high-confidence
/// API cards from active doc packs and returns `None` when nothing clears the
/// relevance threshold.
pub(crate) fn prefetch_doc_pack(query: &str, active_packs: &[String]) -> Option<String> {
    if active_packs.is_empty() || query.trim().len() < 4 {
        return None;
    }
    let card_counts: BTreeMap<String, usize> = all_packs()
        .into_iter()
        .map(|p| (p.name, p.chunks.len()))
        .collect();
    let hits: Vec<SearchHit> = search_packs(active_packs, query, DEFAULT_PACK_PREFETCH_TOP_K)
        .into_iter()
        .filter(|h| {
            let n_cards = card_counts.get(&h.index).copied().unwrap_or(0);
            clears_prefetch_gate(h, n_cards)
        })
        .collect();
    if hits.is_empty() {
        return None;
    }
    let pack = foundry::format_context_pack(&hits, DEFAULT_PACK_PREFETCH_CHARS);
    if pack.is_empty() {
        None
    } else {
        Some(pack)
    }
}

/// Error-driven mid-turn retrieval: when a `run_command` tool call exits non-zero,
/// extracts high-signal diagnostic lines from `stderr` (falling back to `stdout`)
/// and runs a fast BM25 lookup over `active_packs`, returning at most 1
/// high-confidence card deduplicated against `already_hinted`.
pub(crate) fn error_driven_doc_hint(
    stderr: &str,
    stdout: &str,
    active_packs: &[String],
    already_hinted: &mut BTreeSet<(String, String)>,
) -> Option<DocHint> {
    if active_packs.is_empty() {
        return None;
    }
    let raw_query = extract_error_query(stderr, stdout);
    let query = filter_error_query_tokens(&raw_query);
    if query.len() < 4 {
        return None;
    }
    let card_counts: BTreeMap<String, usize> = all_packs()
        .into_iter()
        .map(|p| (p.name, p.chunks.len()))
        .collect();
    let hits = search_packs(active_packs, &query, 4);
    for hit in hits {
        let n_cards = card_counts.get(&hit.index).copied().unwrap_or(0);
        let min_score = if n_cards >= LARGE_PACK_CARD_THRESHOLD {
            ERROR_HINT_MIN_SCORE_LARGE
        } else {
            ERROR_HINT_MIN_SCORE_SMALL
        };
        if hit.score < min_score || hit.matched_terms < 2 {
            continue;
        }
        let key = (hit.index.clone(), hit.symbol.clone());
        if !already_hinted.insert(key) {
            continue;
        }
        let header = format!("Foundry Doc Hint [{}] {}:\n", hit.index, hit.symbol);
        let budget = ERROR_HINT_MAX_CHARS.saturating_sub(header.len());
        let body = truncate_str_chars(hit.content.trim(), budget);
        return Some(DocHint {
            pack: hit.index,
            symbol: hit.symbol,
            score: hit.score,
            matched_terms: hit.matched_terms,
            hint: format!("{header}{body}"),
        });
    }
    None
}

fn extract_error_query(stderr: &str, stdout: &str) -> String {
    let source = if !stderr.trim().is_empty() {
        stderr
    } else {
        stdout
    };
    let mut picked: Vec<&str> = Vec::new();
    let mut chars = 0usize;
    for raw_line in source.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if is_error_signal_line(line) {
            picked.push(line);
            chars += line.len() + 1;
            if picked.len() >= 8 || chars >= 1_000 {
                break;
            }
        }
    }
    if picked.is_empty() {
        let tail: Vec<&str> = source
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .rev()
            .take(6)
            .collect();
        for line in tail.into_iter().rev() {
            picked.push(line);
            chars += line.len() + 1;
            if chars >= 800 {
                break;
            }
        }
    }
    picked.join("\n")
}

fn is_error_signal_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    [
        "error",
        "ts2",
        "ts7",
        "typeerror",
        "referenceerror",
        "syntaxerror",
        "importerror",
        "attributeerror",
        "modulenotfounderror",
        "cannot find",
        "is not a function",
        "is not exported",
        "does not exist",
        "has no exported member",
        "no exported member",
        "not assignable",
        "deprecated",
        "removed",
        "module not found",
        "unresolved import",
        "no method named",
        "err_",
        "fail ",
        "failed",
        "panic",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Removes generic compiler/runtime boilerplate words from an extracted stderr
/// snippet so only library/symbol/API terms drive BM25 lookup.
fn filter_error_query_tokens(raw: &str) -> String {
    const GENERIC_ERROR_NOISE: &[&str] = &[
        "error",
        "errors",
        "warning",
        "syntaxerror",
        "typeerror",
        "referenceerror",
        "rangeerror",
        "importerror",
        "attributeerror",
        "modulenotfounderror",
        "syntax",
        "unexpected",
        "token",
        "line",
        "column",
        "file",
        "failed",
        "failure",
        "fail",
        "cannot",
        "could",
        "property",
        "exist",
        "type",
        "types",
        "assignable",
        "parameter",
        "argument",
        "arguments",
        "expected",
        "received",
        "undefined",
        "null",
        "true",
        "false",
        "string",
        "number",
        "boolean",
        "object",
        "function",
        "return",
        "const",
        "let",
        "var",
        "import",
        "export",
        "default",
        "async",
        "await",
        "from",
        "src",
        "index",
        "dist",
        "node",
        "modules",
    ];
    let mut kept: Vec<&str> = Vec::new();
    for word in raw.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if word.len() < 2 {
            continue;
        }
        let lower = word.to_ascii_lowercase();
        if GENERIC_ERROR_NOISE.contains(&lower.as_str()) {
            continue;
        }
        if lower.starts_with("ts")
            && lower.len() >= 5
            && lower[2..].chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        kept.push(word);
    }
    kept.join(" ")
}

fn truncate_str_chars(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        return text.to_owned();
    }
    let mut end = max_chars;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

// ---------------------------------------------------------------------------
// Multi-Ecosystem Dependency Detection (npm, PyPI, Cargo, Go) + Semver Ranges
// ---------------------------------------------------------------------------

pub(crate) fn collect_workspace_deps(workspace: &Path) -> Vec<WorkspaceDep> {
    let mut deps = Vec::new();
    let mut npm_peers = Vec::new();
    for dir in project_dirs(workspace) {
        collect_npm_deps(&dir, &mut deps, &mut npm_peers);
        collect_pypi_deps(&dir, &mut deps);
        collect_cargo_deps(&dir, &mut deps);
        collect_go_deps(&dir, &mut deps);
    }
    // A peer range states what a published package tolerates, not what the repo runs.
    // When any manifest declares the package directly, that version wins; a peer-only
    // package keeps its peer range as the only signal.
    for peer in npm_peers {
        if !deps
            .iter()
            .any(|d| d.ecosystem == "npm" && d.name == peer.name)
        {
            deps.push(peer);
        }
    }
    deps
}

fn collect_npm_deps(dir: &Path, out: &mut Vec<WorkspaceDep>, peers: &mut Vec<WorkspaceDep>) {
    let Ok(file) = fs::File::open(dir.join("package.json")) else {
        return;
    };
    let mut text = String::new();
    if file.take(1 << 20).read_to_string(&mut text).is_err() {
        return;
    }
    let Ok(manifest) = serde_json::from_str::<Value>(&text) else {
        return;
    };
    for field in [
        "dependencies",
        "devDependencies",
        "peerDependencies",
        "optionalDependencies",
    ] {
        if let Some(obj) = manifest.get(field).and_then(Value::as_object) {
            for (key, val) in obj {
                let raw_spec = val.as_str().unwrap_or("").trim();
                let (name, spec) = if let Some(rest) = raw_spec.strip_prefix("npm:") {
                    if let Some((aliased, ver)) = rest.rsplit_once('@') {
                        if !aliased.is_empty() {
                            (aliased.to_owned(), ver.to_owned())
                        } else {
                            (key.clone(), raw_spec.to_owned())
                        }
                    } else {
                        (key.clone(), raw_spec.to_owned())
                    }
                } else {
                    (key.clone(), raw_spec.to_owned())
                };
                let dep = WorkspaceDep {
                    ecosystem: "npm".to_owned(),
                    name,
                    version_spec: spec,
                };
                if field == "peerDependencies" {
                    peers.push(dep);
                } else {
                    out.push(dep);
                }
            }
        }
    }
}

fn collect_pypi_deps(dir: &Path, out: &mut Vec<WorkspaceDep>) {
    if let Ok(file) = fs::File::open(dir.join("pyproject.toml")) {
        let mut text = String::new();
        if file.take(1 << 20).read_to_string(&mut text).is_ok() {
            if let Ok(doc) = text.parse::<toml::Value>() {
                if let Some(arr) = doc
                    .get("project")
                    .and_then(|p| p.get("dependencies"))
                    .and_then(toml::Value::as_array)
                {
                    for item in arr.iter().filter_map(toml::Value::as_str) {
                        if let Some(dep) = parse_pep508_dep(item) {
                            out.push(dep);
                        }
                    }
                }
                if let Some(tbl) = doc
                    .get("project")
                    .and_then(|p| p.get("optional-dependencies"))
                    .and_then(toml::Value::as_table)
                {
                    for val in tbl.values() {
                        if let Some(arr) = val.as_array() {
                            for item in arr.iter().filter_map(toml::Value::as_str) {
                                if let Some(dep) = parse_pep508_dep(item) {
                                    out.push(dep);
                                }
                            }
                        }
                    }
                }
                if let Some(tbl) = doc.get("dependency-groups").and_then(toml::Value::as_table) {
                    for val in tbl.values() {
                        if let Some(arr) = val.as_array() {
                            for item in arr.iter().filter_map(toml::Value::as_str) {
                                if let Some(dep) = parse_pep508_dep(item) {
                                    out.push(dep);
                                }
                            }
                        }
                    }
                }
                if let Some(poetry) = doc.get("tool").and_then(|t| t.get("poetry")) {
                    if let Some(tbl) = poetry.get("dependencies").and_then(toml::Value::as_table) {
                        collect_poetry_table(tbl, out);
                    }
                    if let Some(groups) = poetry.get("group").and_then(toml::Value::as_table) {
                        for grp in groups.values() {
                            if let Some(tbl) =
                                grp.get("dependencies").and_then(toml::Value::as_table)
                            {
                                collect_poetry_table(tbl, out);
                            }
                        }
                    }
                }
            }
        }
    }

    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.filter_map(Result::ok).take(128) {
            let fname = entry.file_name();
            let fname = fname.to_string_lossy();
            let is_req = fname == "requirements.txt"
                || ((fname.starts_with("requirements-") || fname.starts_with("requirements_"))
                    && fname.ends_with(".txt"));
            if !is_req || !entry.file_type().is_ok_and(|k| k.is_file()) {
                continue;
            }
            let Ok(file) = fs::File::open(entry.path()) else {
                continue;
            };
            let mut text = String::new();
            if file.take(1 << 20).read_to_string(&mut text).is_err() {
                continue;
            }
            for line in text.lines() {
                let cleaned = line.split('#').next().unwrap_or("").trim();
                if cleaned.is_empty() || cleaned.starts_with('-') {
                    continue;
                }
                if let Some(dep) = parse_pep508_dep(cleaned) {
                    out.push(dep);
                }
            }
        }
    }
}

fn collect_poetry_table(tbl: &toml::map::Map<String, toml::Value>, out: &mut Vec<WorkspaceDep>) {
    for (name, val) in tbl {
        if name.eq_ignore_ascii_case("python") {
            continue;
        }
        let spec = match val {
            toml::Value::String(s) => s.trim().to_owned(),
            toml::Value::Table(t) => t
                .get("version")
                .and_then(toml::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned(),
            _ => String::new(),
        };
        out.push(WorkspaceDep {
            ecosystem: "pypi".to_owned(),
            name: normalize_pypi_name(name),
            version_spec: spec,
        });
    }
}

fn parse_pep508_dep(raw: &str) -> Option<WorkspaceDep> {
    let without_marker = raw.split(';').next().unwrap_or("").trim();
    if without_marker.is_empty() || without_marker.contains(" @ ") {
        let name = without_marker.split([' ', '[', '@']).next()?.trim();
        if name.is_empty() {
            return None;
        }
        return Some(WorkspaceDep {
            ecosystem: "pypi".to_owned(),
            name: normalize_pypi_name(name),
            version_spec: String::new(),
        });
    }
    let name_end = without_marker
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_' && c != '.')
        .unwrap_or(without_marker.len());
    let name = without_marker[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let mut rest = without_marker[name_end..].trim();
    if rest.starts_with('[') {
        if let Some(close) = rest.find(']') {
            rest = rest[close + 1..].trim();
        }
    }
    let spec = rest.trim_matches(['(', ')']).trim().to_owned();
    Some(WorkspaceDep {
        ecosystem: "pypi".to_owned(),
        name: normalize_pypi_name(name),
        version_spec: spec,
    })
}

fn collect_cargo_deps(dir: &Path, out: &mut Vec<WorkspaceDep>) {
    let Ok(file) = fs::File::open(dir.join("Cargo.toml")) else {
        return;
    };
    let mut text = String::new();
    if file.take(1 << 20).read_to_string(&mut text).is_err() {
        return;
    }
    let Ok(doc) = text.parse::<toml::Value>() else {
        return;
    };
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(tbl) = doc.get(section).and_then(toml::Value::as_table) {
            collect_cargo_table(tbl, out);
        }
    }
    if let Some(tbl) = doc
        .get("workspace")
        .and_then(|w| w.get("dependencies"))
        .and_then(toml::Value::as_table)
    {
        collect_cargo_table(tbl, out);
    }
}

fn collect_cargo_table(tbl: &toml::map::Map<String, toml::Value>, out: &mut Vec<WorkspaceDep>) {
    for (key, val) in tbl {
        let (name, spec) = match val {
            toml::Value::String(s) => (key.clone(), normalize_cargo_spec(s)),
            toml::Value::Table(t) => {
                let pkg = t
                    .get("package")
                    .and_then(toml::Value::as_str)
                    .unwrap_or(key.as_str())
                    .to_owned();
                let raw_ver = t.get("version").and_then(toml::Value::as_str).unwrap_or("");
                (pkg, normalize_cargo_spec(raw_ver))
            }
            _ => continue,
        };
        out.push(WorkspaceDep {
            ecosystem: "cargo".to_owned(),
            name,
            version_spec: spec,
        });
    }
}

fn normalize_cargo_spec(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Cargo bare versions default to caret semantics (`"1.2"` == `"^1.2"`).
    if trimmed.chars().next().is_some_and(|c| c.is_ascii_digit())
        && !trimmed.contains(',')
        && !trimmed.contains('*')
        && !trimmed.contains('x')
        && !trimmed.contains('X')
    {
        format!("^{trimmed}")
    } else {
        trimmed.to_owned()
    }
}

fn collect_go_deps(dir: &Path, out: &mut Vec<WorkspaceDep>) {
    let Ok(file) = fs::File::open(dir.join("go.mod")) else {
        return;
    };
    let mut text = String::new();
    if file.take(1 << 20).read_to_string(&mut text).is_err() {
        return;
    }
    let mut in_require = false;
    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("require") {
            let rest = rest.trim();
            if rest.starts_with('(') {
                in_require = true;
                continue;
            }
            if let Some((module, ver)) = parse_go_require_pair(rest) {
                out.push(WorkspaceDep {
                    ecosystem: "go".to_owned(),
                    name: module,
                    version_spec: ver,
                });
            }
            continue;
        }
        if in_require {
            if line.starts_with(')') {
                in_require = false;
                continue;
            }
            if let Some((module, ver)) = parse_go_require_pair(line) {
                out.push(WorkspaceDep {
                    ecosystem: "go".to_owned(),
                    name: module,
                    version_spec: ver,
                });
            }
        }
    }
}

fn parse_go_require_pair(line: &str) -> Option<(String, String)> {
    let mut parts = line.split_whitespace();
    let module = parts.next()?.trim_matches('"');
    let version = parts.next()?.trim_matches('"');
    if module.is_empty() || version.is_empty() {
        return None;
    }
    Some((module.to_owned(), version.to_owned()))
}

fn normalize_pypi_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_dash = false;
    for ch in name.trim().chars() {
        if ch == '-' || ch == '_' || ch == '.' {
            if !prev_dash && !out.is_empty() {
                out.push('-');
                prev_dash = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        }
    }
    out.trim_end_matches('-').to_owned()
}

fn package_names_match(ecosystem: &str, dep_name: &str, pack_pkg: &str) -> bool {
    match ecosystem {
        "pypi" => normalize_pypi_name(dep_name) == normalize_pypi_name(pack_pkg),
        "cargo" => dep_name.replace('_', "-") == pack_pkg.replace('_', "-"),
        _ => dep_name.eq_ignore_ascii_case(pack_pkg),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
}

impl SemVer {
    const MIN: Self = Self {
        major: 0,
        minor: 0,
        patch: 0,
    };
    const MAX: Self = Self {
        major: u64::MAX,
        minor: u64::MAX,
        patch: u64::MAX,
    };

    fn parse_parts(raw: &str) -> Option<(u64, Option<u64>, Option<u64>)> {
        let cleaned = raw
            .trim()
            .trim_start_matches(['v', 'V'])
            .split(['-', '+'])
            .next()
            .unwrap_or("")
            .trim();
        if cleaned.is_empty() {
            return None;
        }
        let mut parts = cleaned.split('.');
        let major = parts.next()?.parse::<u64>().ok()?;
        let minor = match parts.next() {
            None => None,
            Some("*" | "x" | "X") => return Some((major, None, None)),
            Some(s) => Some(s.parse::<u64>().ok()?),
        };
        let patch = match parts.next() {
            None => None,
            Some("*" | "x" | "X") => return Some((major, minor, None)),
            Some(s) => Some(s.parse::<u64>().ok()?),
        };
        Some((major, minor, patch))
    }

    fn next_patch(self) -> Self {
        if self.patch < u64::MAX {
            Self {
                major: self.major,
                minor: self.minor,
                patch: self.patch + 1,
            }
        } else {
            Self::MAX
        }
    }

    fn prev_patch(self) -> Option<Self> {
        if self.patch > 0 {
            Some(Self {
                major: self.major,
                minor: self.minor,
                patch: self.patch - 1,
            })
        } else if self.minor > 0 {
            Some(Self {
                major: self.major,
                minor: self.minor - 1,
                patch: u64::MAX,
            })
        } else if self.major > 0 {
            Some(Self {
                major: self.major - 1,
                minor: u64::MAX,
                patch: u64::MAX,
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct VersionInterval {
    min: SemVer,
    max: SemVer, // inclusive
}

impl VersionInterval {
    const ALL: Self = Self {
        min: SemVer::MIN,
        max: SemVer::MAX,
    };

    fn is_empty(self) -> bool {
        self.min > self.max
    }

    fn intersect(self, other: Self) -> Self {
        Self {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }
}

/// Returns `true` if a workspace version specifier (npm, PyPI, Cargo, or Go)
/// can satisfy `pack_range` (non-empty semver interval intersection).
/// Unpinned or non-semver specs (`*`, `latest`, `workspace:*`, empty) match
/// permissively so monorepo workspace protocols remain active.
pub fn semver_spec_matches_range(workspace_spec: &str, pack_range: &str) -> bool {
    let Some(range_intervals) = parse_version_expr(pack_range) else {
        return true;
    };
    let spec_trimmed = workspace_spec.trim();
    if is_unconstrained_spec(spec_trimmed) {
        return true;
    }
    let Some(spec_intervals) = parse_version_expr(spec_trimmed) else {
        return true;
    };
    for a in &spec_intervals {
        for b in &range_intervals {
            if !a.intersect(*b).is_empty() {
                return true;
            }
        }
    }
    false
}

fn is_unconstrained_spec(spec: &str) -> bool {
    let lower = spec.trim().to_ascii_lowercase();
    lower.is_empty()
        || matches!(
            lower.as_str(),
            "*" | "x" | "latest" | "next" | "canary" | "beta" | "alpha"
        )
        || lower.starts_with("workspace:")
        || lower.starts_with("catalog:")
        || lower.starts_with("file:")
        || lower.starts_with("link:")
        || lower.starts_with("git+")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("github:")
}

fn parse_version_expr(expr: &str) -> Option<Vec<VersionInterval>> {
    let mut intervals = Vec::new();
    for branch in expr.split("||") {
        let branch = branch.trim();
        if branch.is_empty() {
            continue;
        }
        if let Some(iv) = parse_conjunction(branch) {
            if !iv.is_empty() {
                intervals.push(iv);
            }
        }
    }
    if intervals.is_empty() {
        None
    } else {
        Some(intervals)
    }
}

fn parse_conjunction(branch: &str) -> Option<VersionInterval> {
    // Handle npm hyphen range `A - B`
    if let Some((left, right)) = branch.split_once(" - ") {
        let (l_maj, l_min, l_pat) = SemVer::parse_parts(left)?;
        let (r_maj, r_min, r_pat) = SemVer::parse_parts(right)?;
        let min = SemVer {
            major: l_maj,
            minor: l_min.unwrap_or(0),
            patch: l_pat.unwrap_or(0),
        };
        let max = match (r_min, r_pat) {
            (Some(mi), Some(pa)) => SemVer {
                major: r_maj,
                minor: mi,
                patch: pa,
            },
            (Some(mi), None) => SemVer {
                major: r_maj,
                minor: mi,
                patch: u64::MAX,
            },
            (None, _) => SemVer {
                major: r_maj,
                minor: u64::MAX,
                patch: u64::MAX,
            },
        };
        return Some(VersionInterval { min, max });
    }

    let tokens = split_comparator_tokens(branch);
    if tokens.is_empty() {
        return None;
    }
    let mut acc = VersionInterval::ALL;
    let mut parsed_any = false;
    for tok in tokens {
        if let Some(iv) = parse_comparator(&tok) {
            acc = acc.intersect(iv);
            parsed_any = true;
        }
    }
    parsed_any.then_some(acc)
}

fn split_comparator_tokens(branch: &str) -> Vec<String> {
    let mut raw_parts: Vec<&str> = Vec::new();
    for comma_part in branch.split(',') {
        for ws_part in comma_part.split_whitespace() {
            if !ws_part.is_empty() {
                raw_parts.push(ws_part);
            }
        }
    }
    // Re-join standalone operator tokens like `>=` followed by `1.0.0`.
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < raw_parts.len() {
        let cur = raw_parts[i];
        if matches!(
            cur,
            ">=" | "<=" | ">" | "<" | "==" | "=" | "!=" | "^" | "~" | "~="
        ) && i + 1 < raw_parts.len()
        {
            out.push(format!("{cur}{}", raw_parts[i + 1]));
            i += 2;
        } else {
            out.push(cur.to_owned());
            i += 1;
        }
    }
    out
}

fn parse_comparator(raw: &str) -> Option<VersionInterval> {
    let tok = raw.trim();
    if tok.is_empty() || matches!(tok, "*" | "x" | "X") {
        return Some(VersionInterval::ALL);
    }
    if let Some(rest) = tok.strip_prefix(">=") {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        return Some(VersionInterval {
            min: SemVer {
                major: maj,
                minor: min.unwrap_or(0),
                patch: pat.unwrap_or(0),
            },
            max: SemVer::MAX,
        });
    }
    if let Some(rest) = tok.strip_prefix("<=") {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        let max = match (min, pat) {
            (Some(mi), Some(pa)) => SemVer {
                major: maj,
                minor: mi,
                patch: pa,
            },
            (Some(mi), None) => SemVer {
                major: maj,
                minor: mi,
                patch: u64::MAX,
            },
            (None, _) => SemVer {
                major: maj,
                minor: u64::MAX,
                patch: u64::MAX,
            },
        };
        return Some(VersionInterval {
            min: SemVer::MIN,
            max,
        });
    }
    if let Some(rest) = tok.strip_prefix('>') {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        let min = match (min, pat) {
            (Some(mi), Some(pa)) => SemVer {
                major: maj,
                minor: mi,
                patch: pa,
            }
            .next_patch(),
            (Some(mi), None) => SemVer {
                major: maj,
                minor: mi.saturating_add(1),
                patch: 0,
            },
            (None, _) => SemVer {
                major: maj.saturating_add(1),
                minor: 0,
                patch: 0,
            },
        };
        return Some(VersionInterval {
            min,
            max: SemVer::MAX,
        });
    }
    if let Some(rest) = tok.strip_prefix('<') {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        let upper = SemVer {
            major: maj,
            minor: min.unwrap_or(0),
            patch: pat.unwrap_or(0),
        };
        let max = upper.prev_patch()?;
        return Some(VersionInterval {
            min: SemVer::MIN,
            max,
        });
    }
    if let Some(rest) = tok.strip_prefix("^") {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        let min_v = SemVer {
            major: maj,
            minor: min.unwrap_or(0),
            patch: pat.unwrap_or(0),
        };
        let upper = if maj > 0 {
            SemVer {
                major: maj.saturating_add(1),
                minor: 0,
                patch: 0,
            }
        } else if let Some(mi) = min {
            if mi > 0 {
                SemVer {
                    major: 0,
                    minor: mi.saturating_add(1),
                    patch: 0,
                }
            } else if let Some(pa) = pat {
                SemVer {
                    major: 0,
                    minor: 0,
                    patch: pa.saturating_add(1),
                }
            } else {
                SemVer {
                    major: 0,
                    minor: 1,
                    patch: 0,
                }
            }
        } else {
            SemVer {
                major: 1,
                minor: 0,
                patch: 0,
            }
        };
        return Some(VersionInterval {
            min: min_v,
            max: upper.prev_patch().unwrap_or(min_v),
        });
    }
    if let Some(rest) = tok.strip_prefix("~=") {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        let min_v = SemVer {
            major: maj,
            minor: min.unwrap_or(0),
            patch: pat.unwrap_or(0),
        };
        let upper = match (min, pat) {
            (Some(mi), Some(_)) => SemVer {
                major: maj,
                minor: mi.saturating_add(1),
                patch: 0,
            },
            _ => SemVer {
                major: maj.saturating_add(1),
                minor: 0,
                patch: 0,
            },
        };
        return Some(VersionInterval {
            min: min_v,
            max: upper.prev_patch().unwrap_or(min_v),
        });
    }
    if let Some(rest) = tok.strip_prefix('~') {
        let (maj, min, pat) = SemVer::parse_parts(rest)?;
        let min_v = SemVer {
            major: maj,
            minor: min.unwrap_or(0),
            patch: pat.unwrap_or(0),
        };
        let upper = match min {
            Some(mi) => SemVer {
                major: maj,
                minor: mi.saturating_add(1),
                patch: 0,
            },
            None => SemVer {
                major: maj.saturating_add(1),
                minor: 0,
                patch: 0,
            },
        };
        return Some(VersionInterval {
            min: min_v,
            max: upper.prev_patch().unwrap_or(min_v),
        });
    }
    if tok.starts_with("!=") {
        // Exclusion of a single point doesn't prevent an interval from overlapping.
        return Some(VersionInterval::ALL);
    }
    let eq_rest = tok
        .strip_prefix("==")
        .or_else(|| tok.strip_prefix('='))
        .unwrap_or(tok);
    let (maj, min, pat) = SemVer::parse_parts(eq_rest)?;
    match (min, pat) {
        (Some(mi), Some(pa)) => {
            let v = SemVer {
                major: maj,
                minor: mi,
                patch: pa,
            };
            Some(VersionInterval { min: v, max: v })
        }
        (Some(mi), None) => Some(VersionInterval {
            min: SemVer {
                major: maj,
                minor: mi,
                patch: 0,
            },
            max: SemVer {
                major: maj,
                minor: mi,
                patch: u64::MAX,
            },
        }),
        (None, _) => Some(VersionInterval {
            min: SemVer {
                major: maj,
                minor: 0,
                patch: 0,
            },
            max: SemVer {
                major: maj,
                minor: u64::MAX,
                patch: u64::MAX,
            },
        }),
    }
}

fn dir_has_manifest(dir: &Path) -> bool {
    if dir.join("package.json").is_file()
        || dir.join("pyproject.toml").is_file()
        || dir.join("requirements.txt").is_file()
        || dir.join("Cargo.toml").is_file()
        || dir.join("go.mod").is_file()
    {
        return true;
    }
    fs::read_dir(dir).ok().is_some_and(|entries| {
        entries.filter_map(Result::ok).take(128).any(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            (name.starts_with("requirements-") || name.starts_with("requirements_"))
                && name.ends_with(".txt")
                && entry.file_type().is_ok_and(|k| k.is_file())
        })
    })
}

fn project_dirs(workspace: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut level = vec![workspace.to_path_buf()];
    let mut visited = 0;
    for depth in 0..=PROJECT_DEPTH {
        let mut next = Vec::new();
        for dir in level {
            visited += 1;
            if visited > PROJECT_DIRS {
                return found;
            }
            if dir_has_manifest(&dir) {
                found.push(dir.clone());
            }
            if depth == PROJECT_DEPTH {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok).take(512) {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') || SKIPPED_DIRS.contains(&name.as_ref()) {
                    continue;
                }
                if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                    next.push(entry.path());
                }
            }
        }
        level = next;
    }
    found
}

fn workspace_matches_pattern(workspace: &Path, pattern: &str) -> bool {
    let normalized = pattern.replace('\\', "/");
    if !normalized.contains('*') && !normalized.contains('?') {
        return workspace.join(&normalized).exists();
    }
    let (dir, name_pattern) = match normalized.rsplit_once('/') {
        Some((parent, file)) => (workspace.join(parent), file),
        None => (workspace.to_path_buf(), normalized.as_str()),
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .take(512)
        .any(|entry| simple_glob_match(name_pattern, &entry.file_name().to_string_lossy()))
}

#[cfg(test)]
pub(crate) fn test_env_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;

    struct TempPacksEnv {
        _guard: MutexGuard<'static, ()>,
        root: PathBuf,
        prev_foundry: Option<std::ffi::OsString>,
    }

    impl TempPacksEnv {
        fn new(tag: &str) -> Self {
            let guard = test_env_lock();
            let mut rand = [0u8; 8];
            getrandom::fill(&mut rand).unwrap();
            let root = std::env::temp_dir()
                .join(format!("turnq-docpacks-{tag}-{}", u64::from_ne_bytes(rand)));
            fs::create_dir_all(root.join("foundry/packs")).unwrap();
            let prev_foundry = std::env::var_os("TURNQ_FOUNDRY_DIR");
            std::env::set_var("TURNQ_FOUNDRY_DIR", root.join("foundry"));
            Self {
                _guard: guard,
                root,
                prev_foundry,
            }
        }

        fn install_pack(&self, pack: &DocPack, signed: bool) {
            let pdir = self.root.join("foundry/packs");
            fs::write(
                pdir.join(format!("{}.json", pack.name)),
                serde_json::to_string_pretty(pack).unwrap(),
            )
            .unwrap();
            if signed {
                fs::write(pdir.join(format!("{}.sig.json", pack.name)), "{}\n").unwrap();
            }
        }

        fn seed_standard_fixtures(&self) {
            for (pack, signed) in [
                (fixture_vitest3(), true),
                (fixture_zod4(), true),
                (fixture_effect3(), true),
                (fixture_react19(), true),
                (fixture_nextjs16(), true),
                (fixture_tailwind4(), true),
                (fixture_shadcn(), false),
                (fixture_fastapi(), true),
            ] {
                self.install_pack(&pack, signed);
            }
        }
    }

    impl Drop for TempPacksEnv {
        fn drop(&mut self) {
            match &self.prev_foundry {
                Some(v) => std::env::set_var("TURNQ_FOUNDRY_DIR", v),
                None => std::env::remove_var("TURNQ_FOUNDRY_DIR"),
            }
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn fixture_vitest3() -> DocPack {
        DocPack {
            name: "vitest3".into(),
            title: "Vitest 3.x".into(),
            version: "3.x".into(),
            ecosystem: "npm".into(),
            semver_range: Some(">=3.0.0 <4.0.0".into()),
            packages: vec!["vitest".into()],
            files: vec!["vitest.config.*".into()],
            recommended_lora: None,
            recommended_checks: vec!["test".into()],
            chunks: vec![card(
                "vitest3",
                "vi.hoisted and vi.mock factory hoisting",
                "Vitest 3 hoists vi.mock() above imports; create shared mocks via vi.hoisted(() => ...).",
            )],
        }
    }

    fn fixture_zod4() -> DocPack {
        DocPack {
            name: "zod4".into(),
            title: "Zod 4.x".into(),
            version: "4.x".into(),
            ecosystem: "npm".into(),
            semver_range: Some(">=4.0.0 <5.0.0".into()),
            packages: vec!["zod".into()],
            files: vec![],
            recommended_lora: None,
            recommended_checks: vec!["typecheck".into()],
            chunks: vec![
                card(
                    "zod4",
                    "z.treeifyError and z.flattenError replacing deprecated ZodError.format()",
                    "In Zod 4, ZodError.format() is replaced by z.treeifyError(err) and z.flattenError(err).",
                ),
                card(
                    "zod4",
                    "Top-level string formats z.email() z.uuid() z.url()",
                    "Zod 4 promotes string format validators to top-level schemas: z.email(), z.uuid(), z.url().",
                ),
                card(
                    "zod4",
                    "z.strictObject() and z.looseObject() replacing .strict()/.passthrough()",
                    "Prefer z.strictObject() and z.looseObject() in Zod 4.",
                ),
                card(
                    "zod4",
                    "z.record(keySchema, valueSchema) two-argument signature",
                    "In Zod 4, z.record() requires both key and value schemas.",
                ),
                card(
                    "zod4",
                    "z.file() and z.stringbool() schemas",
                    "Zod 4 adds z.file() and z.stringbool() built-in schemas.",
                ),
            ],
        }
    }

    fn fixture_effect3() -> DocPack {
        DocPack {
            name: "effect3".into(),
            title: "Effect 3.x".into(),
            version: "3.x".into(),
            ecosystem: "npm".into(),
            semver_range: Some(">=3.0.0 <4.0.0".into()),
            packages: vec!["effect".into()],
            files: vec![],
            recommended_lora: None,
            recommended_checks: vec![],
            chunks: vec![card(
                "effect3",
                "Effect.gen yield* generator without adapter",
                "In Effect 3, write Effect.gen(function* () { const v = yield* task; }) without the legacy _ adapter.",
            )],
        }
    }

    fn fixture_react19() -> DocPack {
        DocPack {
            name: "react19".into(),
            title: "React 19.x".into(),
            version: "19.x".into(),
            ecosystem: "npm".into(),
            semver_range: Some(">=19.0.0 <20.0.0".into()),
            packages: vec!["react".into()],
            files: vec![],
            recommended_lora: None,
            recommended_checks: vec![],
            chunks: vec![card(
                "react19",
                "useActionState and useFormStatus form child",
                "React 19 replaces useFormState with useActionState; useFormStatus must run inside a child of <form>.",
            )],
        }
    }

    fn fixture_nextjs16() -> DocPack {
        DocPack {
            name: "nextjs16".into(),
            title: "Next.js 16.x".into(),
            version: "16.x".into(),
            ecosystem: "npm".into(),
            semver_range: Some(">=16.0.0 <17.0.0".into()),
            packages: vec!["next".into()],
            files: vec!["next.config.*".into()],
            recommended_lora: Some(RecommendedLora {
                slug: "mod-nextjs16-jsts-qwen4".into(),
                version: Some("0.2.0".into()),
                scale: Some(1.0),
                when_thinking_off_only: false,
            }),
            recommended_checks: vec!["typecheck".into(), "lint".into()],
            chunks: vec![card(
                "nextjs16",
                "proxy.ts replaces middleware.ts NextRequest",
                "In Next.js 16, proxy.ts replaces middleware.ts with exported proxy(req: NextRequest).",
            )],
        }
    }

    fn fixture_tailwind4() -> DocPack {
        DocPack {
            name: "tailwind4".into(),
            title: "Tailwind CSS 4.x".into(),
            version: "4.x".into(),
            ecosystem: "npm".into(),
            semver_range: Some(">=4.0.0 <5.0.0".into()),
            packages: vec!["tailwindcss".into()],
            files: vec![],
            recommended_lora: None,
            recommended_checks: vec![],
            chunks: vec![card(
                "tailwind4",
                "CSS-first @theme @custom-variant dark bg-linear-to-r",
                "Tailwind v4 configures tokens via @theme and gradients via bg-linear-to-r.",
            )],
        }
    }

    fn fixture_shadcn() -> DocPack {
        DocPack {
            name: "shadcn".into(),
            title: "shadcn/ui".into(),
            version: "2.x".into(),
            ecosystem: "npm".into(),
            semver_range: None,
            packages: vec![],
            files: vec!["components.json".into()],
            recommended_lora: None,
            recommended_checks: vec![],
            chunks: vec![card(
                "shadcn",
                "cn() cva VariantProps data-slot asChild",
                "Use cn() with cva() and data-slot attributes in shadcn/ui v2 components.",
            )],
        }
    }

    fn fixture_fastapi() -> DocPack {
        DocPack {
            name: "fastapi".into(),
            title: "FastAPI".into(),
            version: "0.115".into(),
            ecosystem: "pypi".into(),
            semver_range: Some(">=0.100.0".into()),
            packages: vec!["fastapi".into()],
            files: vec![],
            recommended_lora: None,
            recommended_checks: vec![],
            chunks: vec![card(
                "fastapi",
                "FastAPI lifespan asynccontextmanager replace on_event startup shutdown",
                "Use @asynccontextmanager async def lifespan(app) instead of deprecated on_event startup/shutdown.",
            )],
        }
    }

    #[test]
    fn no_packs_are_embedded_in_binary_and_installed_cache_labels_registry_vs_local() {
        let env = TempPacksEnv::new("empty");
        assert!(
            all_packs().is_empty(),
            "binary must not embed built-in packs; all packs come from registry/local cache"
        );
        env.install_pack(&fixture_vitest3(), true);
        env.install_pack(&fixture_shadcn(), false);
        let summaries = list_pack_summaries();
        assert_eq!(summaries.len(), 2);
        let v = summaries.iter().find(|s| s.name == "vitest3").unwrap();
        let sh = summaries.iter().find(|s| s.name == "shadcn").unwrap();
        assert_eq!(v.source, "registry");
        assert_eq!(sh.source, "local");
    }

    #[test]
    fn auto_detects_installed_packs_from_package_json_and_marker_files() {
        let env = TempPacksEnv::new("detect");
        env.seed_standard_fixtures();
        let repo = env.root.join("repo");
        fs::create_dir_all(repo.join("apps/web")).unwrap();
        fs::write(
            repo.join("package.json"),
            r#"{"devDependencies":{"vitest":"^3.1.0","tailwindcss":"^4.0.0"}}"#,
        )
        .unwrap();
        fs::write(
            repo.join("apps/web/package.json"),
            r#"{"dependencies":{"zod":"^4.0.0","react":"^19.0.0"}}"#,
        )
        .unwrap();
        fs::write(repo.join("components.json"), r#"{"style":"new-york"}"#).unwrap();

        let active = resolve_active_packs(&repo, &DocPacksMode::Auto);
        for expected in ["vitest3", "tailwind4", "zod4", "react19", "shadcn"] {
            assert!(
                active.iter().any(|p| p == expected),
                "expected {expected} in {active:?}"
            );
        }
        assert!(!active.iter().any(|p| p == "effect3"));
        assert!(!active.iter().any(|p| p == "fastapi"));

        assert!(resolve_active_packs(&repo, &DocPacksMode::Off).is_empty());
        assert_eq!(
            resolve_active_packs(&repo, &DocPacksMode::Explicit(vec!["effect3".into()])),
            vec!["effect3".to_owned()]
        );
    }

    #[test]
    fn bm25_retrieval_hits_installed_packs_and_rejects_unrelated_prompts() {
        let env = TempPacksEnv::new("bm25");
        env.seed_standard_fixtures();
        let cases = [
            (
                "vitest3",
                "vi.hoisted vi.mock factory hoisting",
                "vi.hoisted",
            ),
            (
                "zod4",
                "z.treeifyError z.flattenError replacing format",
                "treeifyError",
            ),
            (
                "effect3",
                "Effect.gen yield generator no adapter",
                "Effect.gen",
            ),
            (
                "react19",
                "useActionState useFormStatus form child",
                "useActionState",
            ),
            (
                "nextjs16",
                "proxy.ts replaces middleware.ts NextRequest",
                "proxy.ts",
            ),
            (
                "fastapi",
                "FastAPI lifespan asynccontextmanager replace on_event",
                "lifespan",
            ),
        ];
        for (pack, query, expected_substr) in cases {
            let hits = search_packs(&[pack.to_owned()], query, 2);
            assert!(!hits.is_empty(), "expected hits for {pack}");
            assert_eq!(hits[0].index, pack);
            assert!(hits[0].symbol.contains(expected_substr));
            assert!(prefetch_doc_pack(query, &[pack.to_owned()]).is_some());
        }
        let all = vec![
            "vitest3".to_owned(),
            "zod4".to_owned(),
            "fastapi".to_owned(),
        ];
        assert!(prefetch_doc_pack("fix typo in changelog", &all).is_none());
    }

    #[test]
    fn semver_matching_prevents_cross_major_contamination_and_handles_prereleases() {
        assert!(!semver_spec_matches_range("^3.23.0", ">=4.0.0 <5.0.0"));
        assert!(!semver_spec_matches_range("~3.22.4", ">=4.0.0 <5.0.0"));
        assert!(!semver_spec_matches_range("14.2.15", ">=16.0.0 <17.0.0"));
        assert!(!semver_spec_matches_range("^18.3.1", ">=19.0.0 <20.0.0"));
        assert!(!semver_spec_matches_range("==1.10.14", ">=2.0.0 <3.0.0"));
        assert!(!semver_spec_matches_range("^0.150.0", ">=0.165.0"));
        assert!(!semver_spec_matches_range("v0.1.9", ">=1.0.0 <2.0.0"));

        assert!(semver_spec_matches_range("^4.0.0", ">=4.0.0 <5.0.0"));
        assert!(semver_spec_matches_range("4.1.2", ">=4.0.0 <5.0.0"));
        assert!(semver_spec_matches_range(
            "16.5.0-canary.70",
            ">=16.0.0 <17.0.0"
        ));
        assert!(semver_spec_matches_range(">=2.7,<3.0", ">=2.0.0 <3.0.0"));
        assert!(semver_spec_matches_range("~=2.10.1", ">=2.0.0 <3.0.0"));
        assert!(semver_spec_matches_range("v1.24.0", ">=1.20.0 <2.0.0"));
        assert!(semver_spec_matches_range("workspace:*", ">=4.0.0 <5.0.0"));
        assert!(semver_spec_matches_range(
            "^3.0.0 || ^4.0.0",
            ">=4.0.0 <5.0.0"
        ));
        assert!(semver_spec_matches_range(
            "16.0.0 - 16.4.0",
            ">=16.0.0 <17.0.0"
        ));
    }

    #[test]
    fn multi_ecosystem_scanner_reads_npm_pypi_cargo_go_and_blocks_wrong_major_with_config_file() {
        let env = TempPacksEnv::new("multi-eco");
        env.seed_standard_fixtures();
        let repo = env.root.join("repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(
            repo.join("package.json"),
            r#"{"dependencies":{"next":"^14.2.0","zod":"^3.23.0","vitest":"^3.2.0"}}"#,
        )
        .unwrap();
        fs::write(repo.join("next.config.ts"), "export default {};").unwrap();
        fs::write(
            repo.join("pyproject.toml"),
            r#"[project]
name = "demo"
dependencies = ["pydantic>=2.8,<3", "FastAPI[standard]~=0.115.0"]
[tool.poetry.dependencies]
python = "^3.12"
SQLAlchemy = "^2.0.35"
"#,
        )
        .unwrap();
        fs::write(
            repo.join("requirements-dev.txt"),
            "# comment\npytest>=8.3.0\n-r base.txt\n",
        )
        .unwrap();
        fs::write(
            repo.join("Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n[dependencies]\naxum = \"0.8.1\"\n",
        )
        .unwrap();
        fs::write(
            repo.join("go.mod"),
            "module example.com/demo\n\ngo 1.24\n\nrequire (\n\tgithub.com/gin-gonic/gin v1.10.0 // indirect\n)\n",
        )
        .unwrap();

        let deps = collect_workspace_deps(&repo);
        assert!(deps
            .iter()
            .any(|d| d.ecosystem == "pypi" && d.name == "pydantic"));
        assert!(deps
            .iter()
            .any(|d| d.ecosystem == "pypi" && d.name == "fastapi"));
        assert!(deps
            .iter()
            .any(|d| d.ecosystem == "pypi" && d.name == "sqlalchemy"));
        assert!(deps
            .iter()
            .any(|d| d.ecosystem == "pypi" && d.name == "pytest"));
        assert!(deps
            .iter()
            .any(|d| d.ecosystem == "cargo" && d.name == "axum"));
        assert!(deps
            .iter()
            .any(|d| d.ecosystem == "go" && d.name == "github.com/gin-gonic/gin"));

        let active = resolve_active_packs(&repo, &DocPacksMode::Auto);
        assert!(active.contains(&"vitest3".to_owned()), "active={active:?}");
        assert!(active.contains(&"fastapi".to_owned()), "active={active:?}");
        assert!(
            !active.contains(&"nextjs16".to_owned()),
            "active={active:?}"
        );
        assert!(!active.contains(&"zod4".to_owned()), "active={active:?}");
    }

    #[test]
    fn error_driven_doc_hint_triggers_on_api_failure_and_deduplicates_per_turn() {
        let env = TempPacksEnv::new("err-hint");
        env.seed_standard_fixtures();
        let active = vec!["zod4".to_owned(), "nextjs16".to_owned()];
        let mut seen = BTreeSet::new();
        let stderr =
            "src/form.ts(14,22): error TS2339: Property 'format' does not exist on type 'ZodError'.";

        let first = error_driven_doc_hint(stderr, "", &active, &mut seen)
            .expect("expected high-confidence zod4 doc hint");
        assert_eq!(first.pack, "zod4");
        assert!(first.symbol.contains("treeifyError"), "{}", first.symbol);
        assert!(first.hint.contains("Foundry Doc Hint [zod4]"));

        let second = error_driven_doc_hint(stderr, "", &active, &mut seen);
        assert!(second.is_none() || second.as_ref().unwrap().symbol != first.symbol);

        let mut fresh = BTreeSet::new();
        assert!(error_driven_doc_hint(
            "SyntaxError: Unexpected token '}' at line 4",
            "",
            &active,
            &mut fresh
        )
        .is_none());
    }

    #[test]
    fn unified_manifest_recommended_lora_supports_shorthand_and_pairing_resolution() {
        let env = TempPacksEnv::new("rec-lora");
        env.seed_standard_fixtures();
        let parsed: DocPack = serde_json::from_str(
            r#"{
              "name": "demo-pack",
              "title": "Demo",
              "version": "1.0.0",
              "ecosystem": "npm",
              "semver_range": ">=1.0.0 <2.0.0",
              "packages": ["demo"],
              "recommended_lora": "mod-demo-qwen4@0.1.0",
              "recommended_checks": ["typecheck", "test"],
              "chunks": [{"path":"p","kind":"doc","symbol":"s","start_line":0,"end_line":0,"content":"c"}]
            }"#,
        )
        .unwrap();
        let lora = parsed.recommended_lora.unwrap();
        assert_eq!(lora.slug, "mod-demo-qwen4");
        assert_eq!(lora.version.as_deref(), Some("0.1.0"));
        assert_eq!(lora.spec(), "mod-demo-qwen4@0.1.0");
        assert_eq!(parsed.recommended_checks, vec!["typecheck", "test"]);

        let enabled = vec!["nextjs16".to_owned(), "python".to_owned()];
        let resolved = resolve_pack_recommended_lora(&["nextjs16".to_owned()], &enabled, false)
            .expect("should match loaded nextjs16 adapter");
        assert_eq!(resolved.0, "nextjs16");
        assert_eq!(resolved.1.alias, "nextjs16");

        // The alias `turnq install kern@35B` gives that release.
        let enabled = vec!["polyglot-py-qwen4".to_owned(), "nextjs16-qwen4".to_owned()];
        let resolved = resolve_pack_recommended_lora(&["nextjs16".to_owned()], &enabled, false)
            .expect("should match the installed Qwen4 adapter");
        assert_eq!(resolved.1.alias, "nextjs16-qwen4");
    }

    #[test]
    fn a_cartridge_follows_the_library_versions_in_the_project_manifest() {
        let env = TempPacksEnv::new("cartridge");
        env.seed_standard_fixtures();
        let routing: crate::routing::Routing = toml::from_str(
            r#"
            default = "off"
            [[rules]]
            packs = ["react19", "vitest3"]
            adapter = "domain-a-9b"
            [[rules]]
            packs = ["tailwind4"]
            adapter = "domain-b-9b"
            "#,
        )
        .unwrap();
        let aliases = vec!["domain-a-9b".to_owned(), "domain-b-9b".to_owned()];
        let mounted = |name: &str, manifest: &str| {
            let repo = env.root.join(name);
            fs::create_dir_all(&repo).unwrap();
            fs::write(repo.join("package.json"), manifest).unwrap();
            let turn = routing.start(&aliases, "fix the failing test", Some(&repo), false, None);
            turn.adapter().map(|adapter| adapter.alias.clone())
        };

        assert_eq!(
            mounted("react19", r#"{"dependencies":{"react":"^19.0.0"}}"#).as_deref(),
            Some("domain-a-9b")
        );
        // React 18 is a different library to know: the cartridge stays off.
        assert_eq!(
            mounted("react18", r#"{"dependencies":{"react":"^18.2.0"}}"#),
            None
        );
        assert_eq!(
            mounted(
                "tailwind",
                r#"{"devDependencies":{"tailwindcss":"^4.0.0"}}"#
            )
            .as_deref(),
            Some("domain-b-9b")
        );
        // Both fit: the cartridge that covers two of the project's libraries wins.
        assert_eq!(
            mounted(
                "both",
                r#"{"dependencies":{"react":"^19.0.0"},"devDependencies":{"vitest":"^3.1.0","tailwindcss":"^4.0.0"}}"#
            )
            .as_deref(),
            Some("domain-a-9b")
        );
        assert_eq!(
            mounted("other", r#"{"dependencies":{"express":"^5.0.0"}}"#),
            None
        );
        assert_eq!(
            routing.fits_workspace("domain-b-9b", Some(&env.root.join("react19"))),
            Some(false)
        );
    }

    #[test]
    fn peer_dependency_range_yields_to_a_direct_declaration_in_the_workspace() {
        let env = TempPacksEnv::new("peers");
        env.seed_standard_fixtures();
        let repo = env.root.join("repo");
        fs::create_dir_all(repo.join("packages/zod-plugin")).unwrap();
        fs::create_dir_all(repo.join("packages/test-utils")).unwrap();
        fs::write(
            repo.join("package.json"),
            r#"{"devDependencies":{"zod":"^3.23.0"}}"#,
        )
        .unwrap();
        fs::write(
            repo.join("packages/zod-plugin/package.json"),
            r#"{"peerDependencies":{"zod":">=3"}}"#,
        )
        .unwrap();
        fs::write(
            repo.join("packages/test-utils/package.json"),
            r#"{"peerDependencies":{"vitest":">=3"}}"#,
        )
        .unwrap();

        let deps = collect_workspace_deps(&repo);
        let zod: Vec<_> = deps.iter().filter(|d| d.name == "zod").collect();
        assert_eq!(zod.len(), 1, "deps={deps:?}");
        assert_eq!(zod[0].version_spec, "^3.23.0");
        assert!(deps
            .iter()
            .any(|d| d.name == "vitest" && d.version_spec == ">=3"));

        let active = resolve_active_packs(&repo, &DocPacksMode::Auto);
        assert!(
            !active.contains(&"zod4".to_owned()),
            "peer zod >=3 must not override the direct zod ^3.23.0: {active:?}"
        );
        assert!(
            active.contains(&"vitest3".to_owned()),
            "a peer-only vitest >=3 still activates vitest3: {active:?}"
        );
    }
}
