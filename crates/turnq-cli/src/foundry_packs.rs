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

/// Returns all available doc packs: the 36 built-in public starter packs plus
/// locally installed packs from `~/.turnq/foundry/packs/*.json` (signed registry
/// packs or custom offline packs). Installed packs override built-in packs of
/// the same name.
pub fn all_packs() -> Vec<DocPack> {
    let mut by_name: BTreeMap<String, DocPack> = BTreeMap::new();
    for pack in builtin_packs() {
        by_name.insert(pack.name.clone(), pack);
    }
    for pack in load_custom_packs() {
        by_name.insert(pack.name.clone(), pack);
    }
    by_name.into_values().collect()
}

pub fn list_pack_summaries() -> Vec<DocPackSummary> {
    let dir = packs_dir();
    let custom = load_custom_packs();
    let mut by_name: BTreeMap<String, DocPack> = BTreeMap::new();
    for pack in builtin_packs() {
        by_name.insert(pack.name.clone(), pack);
    }
    let mut installed_names: BTreeSet<String> = BTreeSet::new();
    for pack in custom {
        installed_names.insert(pack.name.clone());
        by_name.insert(pack.name.clone(), pack);
    }
    by_name
        .into_values()
        .map(|p| {
            let source = if installed_names.contains(&p.name) {
                let signed = dir
                    .as_ref()
                    .is_some_and(|d| d.join(format!("{}.sig.json", p.name)).is_file());
                if signed {
                    "registry"
                } else {
                    "local"
                }
            } else {
                "built-in"
            };
            DocPackSummary {
                source: source.to_owned(),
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
        "blood trap:",
        "blood failure:",
        "rejected",
        "unsupported construct",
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
        collect_blood_deps(&dir, &mut deps);
        collect_blender_deps(&dir, &mut deps);
    }
    collect_blender_py_import(workspace, &mut deps);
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

fn collect_blood_deps(dir: &Path, out: &mut Vec<WorkspaceDep>) {
    let manifest = if dir.join("workspace.blood").is_file() {
        dir.join("workspace.blood")
    } else if dir.join("package.blood").is_file() {
        dir.join("package.blood")
    } else {
        return;
    };
    if out
        .iter()
        .any(|d| d.ecosystem == "native" && d.name == "blood")
    {
        return;
    }
    let version_spec = fs::File::open(&manifest)
        .ok()
        .and_then(|file| {
            let mut text = String::new();
            file.take(1 << 16).read_to_string(&mut text).ok()?;
            text.lines().find_map(|line| {
                let trimmed = line.split("//").next().unwrap_or("").trim();
                let pos = trimmed.find("toolchain:")?;
                let rest = trimmed[pos + "toolchain:".len()..].trim();
                let quoted = rest.strip_prefix('"')?;
                let end = quoted.find('"')?;
                Some(quoted[..end].trim().to_owned())
            })
        })
        .unwrap_or_default();
    out.push(WorkspaceDep {
        ecosystem: "native".to_owned(),
        name: "blood".to_owned(),
        version_spec,
    });
}

fn collect_blender_deps(dir: &Path, out: &mut Vec<WorkspaceDep>) {
    let manifest = dir.join("blender_manifest.toml");
    if !manifest.is_file() {
        return;
    }
    if out.iter().any(|d| d.ecosystem == "pypi" && d.name == "bpy") {
        return;
    }
    let version_spec = fs::File::open(&manifest)
        .ok()
        .and_then(|file| {
            let mut text = String::new();
            file.take(1 << 16).read_to_string(&mut text).ok()?;
            let doc = text.parse::<toml::Value>().ok()?;
            doc.get("blender_version_min")
                .and_then(toml::Value::as_str)
                .map(|v| format!(">={}", v.trim()))
        })
        .unwrap_or_default();
    out.push(WorkspaceDep {
        ecosystem: "pypi".to_owned(),
        name: "bpy".to_owned(),
        version_spec,
    });
}

fn collect_blender_py_import(workspace: &Path, out: &mut Vec<WorkspaceDep>) {
    if out.iter().any(|d| {
        d.ecosystem == "pypi"
            && matches!(
                d.name.as_str(),
                "bpy" | "fake-bpy-module" | "blender-mcp" | "blender"
            )
    }) {
        return;
    }
    let candidate_dirs = [workspace.to_path_buf(), workspace.join("scripts")];
    for dir in candidate_dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok).take(32) {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("py")
                || !entry.file_type().is_ok_and(|k| k.is_file())
            {
                continue;
            }
            let Ok(file) = fs::File::open(&path) else {
                continue;
            };
            let mut text = String::new();
            if file.take(4096).read_to_string(&mut text).is_err() {
                continue;
            }
            let imports_bpy = text.lines().any(|raw| {
                let line = raw.split('#').next().unwrap_or("").trim();
                line == "import bpy"
                    || line.starts_with("import bpy,")
                    || line.starts_with("import bpy ")
                    || line.starts_with("from bpy ")
                    || line.starts_with("from bpy.")
            });
            if imports_bpy {
                out.push(WorkspaceDep {
                    ecosystem: "pypi".to_owned(),
                    name: "bpy".to_owned(),
                    version_spec: String::new(),
                });
                return;
            }
        }
    }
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
        || dir.join("package.blood").is_file()
        || dir.join("workspace.blood").is_file()
        || dir.join("blender_manifest.toml").is_file()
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

pub(crate) fn workspace_matches_pattern(workspace: &Path, pattern: &str) -> bool {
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

const EMBEDDED_WAVE1B_WAVE2_PACKS: &[(&str, &str)] = &[
    // Wave 1B JS/TS (10 packs)
    ("better-auth", include_str!("../packs/better-auth.json")),
    ("hono", include_str!("../packs/hono.json")),
    ("motion", include_str!("../packs/motion.json")),
    ("playwright", include_str!("../packs/playwright.json")),
    ("prisma6", include_str!("../packs/prisma6.json")),
    ("supabase-js", include_str!("../packs/supabase-js.json")),
    (
        "tanstack-query5",
        include_str!("../packs/tanstack-query5.json"),
    ),
    (
        "tanstack-router",
        include_str!("../packs/tanstack-router.json"),
    ),
    ("trpc11", include_str!("../packs/trpc11.json")),
    ("vercel-ai-sdk", include_str!("../packs/vercel-ai-sdk.json")),
    // Wave 2 Python (8 packs)
    ("fastapi", include_str!("../packs/fastapi.json")),
    ("httpx", include_str!("../packs/httpx.json")),
    ("polars", include_str!("../packs/polars.json")),
    ("pydantic2", include_str!("../packs/pydantic2.json")),
    ("pytest", include_str!("../packs/pytest.json")),
    ("ruff", include_str!("../packs/ruff.json")),
    ("sqlalchemy2", include_str!("../packs/sqlalchemy2.json")),
    ("uv", include_str!("../packs/uv.json")),
    // Wave 3 JS/TS (6 packs)
    ("eslint9", include_str!("../packs/eslint9.json")),
    ("fastify5", include_str!("../packs/fastify5.json")),
    ("node22", include_str!("../packs/node22.json")),
    ("react-router7", include_str!("../packs/react-router7.json")),
    ("typescript58", include_str!("../packs/typescript58.json")),
    ("zustand5", include_str!("../packs/zustand5.json")),
    // Native systems languages (1 pack)
    ("blood", include_str!("../packs/blood.json")),
    // 3D & creative toolchains (1 pack)
    ("blender", include_str!("../packs/blender.json")),
];

fn builtin_packs() -> Vec<DocPack> {
    static CACHED: std::sync::OnceLock<Vec<DocPack>> = std::sync::OnceLock::new();
    CACHED
        .get_or_init(|| {
            let mut packs = vec![
                pack_vitest3(),
                pack_zod4(),
                pack_effect3(),
                pack_react19(),
                pack_nextjs16(),
                pack_threejs(),
                pack_shadcn(),
                pack_tailwind4(),
                pack_drizzle(),
                pack_vite6(),
            ];
            for (name, raw) in EMBEDDED_WAVE1B_WAVE2_PACKS {
                match serde_json::from_str::<DocPack>(raw) {
                    Ok(pack) => packs.push(pack),
                    Err(err) => {
                        debug_assert!(false, "Invalid embedded Foundry pack {name}: {err}");
                    }
                }
            }
            packs
        })
        .clone()
}

fn pack_vitest3() -> DocPack {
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
        chunks: vec![
            card(
                "vitest3",
                "vi.hoisted and vi.mock factory hoisting",
                "Vitest 3 hoists `vi.mock()` above static `import` statements. Any variable referenced inside a `vi.mock()` factory MUST be created via `vi.hoisted(() => ...)`:\n\
                 ```ts\n\
                 const mocks = vi.hoisted(() => ({ send: vi.fn() }));\n\
                 vi.mock('./mailer', () => ({ send: mocks.send }));\n\
                 ```\n\
                 For spying on real module exports without replacing implementations, Vitest 3 supports `vi.mock('./mod', { spy: true })` (wraps exports with `vi.fn` while keeping original behavior). Use `vi.importActual<typeof import('./mod')>('./mod')` for partial mocks.",
            ),
            card(
                "vitest3",
                "expect.poll and vi.waitFor async assertions",
                "Vitest 3 provides `expect.poll(() => fn(), { interval, timeout })` to retry an assertion until it passes (returns a Promise you MUST `await`):\n\
                 ```ts\n\
                 await expect.poll(() => store.count, { timeout: 2000, interval: 50 }).toBe(3);\n\
                 ```\n\
                 Unlike `vi.waitFor`, `expect.poll` integrates directly with Vitest matchers and fails cleanly if the getter throws. For multi-statement polling or custom checks, use `await vi.waitFor(() => { expect(a).toBe(1); }, { timeout: 1000 })`. Do NOT pass an async function returning a rejected matcher without awaiting.",
            ),
            card(
                "vitest3",
                "vi.useFakeTimers and async timer advancement",
                "When testing promises/microtasks scheduled inside `setTimeout` or `setInterval`, use the async variants in Vitest 3:\n\
                 - `await vi.advanceTimersByTimeAsync(ms)` (flushes microtasks between timer ticks)\n\
                 - `await vi.runAllTimersAsync()` or `await vi.advanceTimersToNextTimerAsync()`\n\
                 Always call `vi.useRealTimers()` in `afterEach` (or `onTestFinished(() => vi.useRealTimers())`). Calling synchronous `vi.advanceTimersByTime` with promise chains causes unhandled microtask timing flakes.",
            ),
            card(
                "vitest3",
                "test.extend typed fixtures and onTestFinished",
                "Define reusable scoped fixtures with `test.extend<MyFixtures>({ ... })`:\n\
                 ```ts\n\
                 const myTest = test.extend<{ db: Db }>({\n\
                   db: async ({}, use) => {\n\
                     const db = await createDb();\n\
                     await use(db);\n\
                     await db.close();\n\
                   },\n\
                 });\n\
                 ```\n\
                 Note: fixture functions MUST destructure their first argument (`{}` or `{ otherFixture }`) so Vitest detects dependencies statically. For per-test teardown inside a test body, use `onTestFinished(() => cleanup())` (runs in LIFO order even if the test fails).",
            ),
            card(
                "vitest3",
                "vi.spyOn, mockReset vs restoreAllMocks vs clearAllMocks",
                "Know the Vitest 3 mock cleanup semantics:\n\
                 - `vi.clearAllMocks()`: clears call history (`mock.calls`) only; keeps mock implementation.\n\
                 - `vi.resetAllMocks()`: clears history AND resets implementations to empty no-op (`undefined`).\n\
                 - `vi.restoreAllMocks()`: restores `vi.spyOn` spies to original implementations (and resets `vi.fn()` mocks created in Vitest 3 only if `restoreMocks: true` or via `mockRestore()`).\n\
                 For env/globals, pair `vi.stubEnv('API_KEY', 'x')` / `vi.stubGlobal('fetch', mockFetch)` with `vi.unstubAllEnvs()` / `vi.unstubAllGlobals()`.",
            ),
            card(
                "vitest3",
                "vitest.config workspace projects and test.for",
                "In Vitest 3+, prefer `test.for(cases)` over `test.each(cases)` when you need the test context (`({ expect }) => ...`) as the second argument: `test.for([[1, 2, 3]])('adds %i + %i', ([a, b, sum], { expect }) => expect(a + b).toBe(sum))`.\n\
                 For multi-project configs, `test.workspace` (Vitest 3.0) / `test.projects` (Vitest 3.2+) defines inline project entries inside `defineConfig({ test: { workspace: [...] } })` instead of deprecated `environmentMatchGlobs`.",
            ),
        ],
    }
}

fn pack_zod4() -> DocPack {
    DocPack {
        name: "zod4".into(),
        title: "Zod 4.x".into(),
        version: "4.x".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=4.0.0 <5.0.0".into()),
        packages: vec!["zod".into()],
        files: vec![],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "zod4",
                "Top-level string format schemas (z.email, z.uuid, z.url, z.iso)",
                "Zod 4 promotes string formats to top-level schema constructors (deprecating `z.string().email()`, `.uuid()`, `.url()`, `.datetime()`, `.ip()`):\n\
                 - `z.email()`, `z.uuid()`, `z.uuidv4()`, `z.url()`, `z.hostname()`, `z.base64()`\n\
                 - `z.ipv4()`, `z.ipv6()`, `z.cidrv4()`, `z.cidrv6()`\n\
                 - `z.iso.datetime()`, `z.iso.date()`, `z.iso.time()`, `z.iso.duration()`\n\
                 - `z.stringbool()` parses `'true'/'false'/'1'/'0'/'yes'/'no'` into boolean.\n\
                 Example: `const User = z.object({ id: z.uuid(), email: z.email(), createdAt: z.iso.datetime() });`.",
            ),
            card(
                "zod4",
                "Unified error customization param (replaces invalid_type_error / errorMap)",
                "Zod 4 removes `invalid_type_error`, `required_error`, `message`, and `errorMap` options in favor of a single `error` parameter:\n\
                 ```ts\n\
                 z.string({ error: 'Must be text' });\n\
                 z.string({ error: (iss) => iss.input === undefined ? 'Required' : 'Invalid string' });\n\
                 z.number().min(5, { error: 'At least 5' });\n\
                 ```\n\
                 Return `undefined` from an `error` function to fall back to the default message.",
            ),
            card(
                "zod4",
                "z.strictObject, z.looseObject, z.record 2-arg, and .extend (no .merge)",
                "Zod 4 object and record breaking changes:\n\
                 - Use `z.strictObject({ ... })` instead of `z.object(...).strict()`, and `z.looseObject({ ... })` instead of `.passthrough()`.\n\
                 - `z.record(keySchema, valueSchema)` NOW REQUIRES 2 arguments (`z.record(z.string(), z.number())`). Single-argument `z.record(z.number())` is removed!\n\
                 - `.merge()` is removed; use `Base.extend(Extra.shape)` or `z.object({ ...Base.shape, ...Extra.shape })`.\n\
                 - `.default(val)` short-circuits on `undefined` and expects the *output* type; use `.prefault(val)` if the default should pass through input parsing/transforms.",
            ),
            card(
                "zod4",
                "z.treeifyError, z.prettifyError, z.flattenError (replaces .format / .flatten)",
                "In Zod 4, `error.format()` and `error.flatten()` on `ZodError` are deprecated. Use top-level helpers:\n\
                 - `z.treeifyError(err)` -> structured nested error tree (`{ errors: string[], properties: { ... } }`)\n\
                 - `z.flattenError(err)` -> `{ formErrors: string[], fieldErrors: Record<string, string[]> }`\n\
                 - `z.prettifyError(err)` -> human-readable multi-line string with paths.",
            ),
            card(
                "zod4",
                "z.toJSONSchema, .meta(), z.codec, and z.function v4 syntax",
                "Zod 4 native features & breaking APIs:\n\
                 - `z.toJSONSchema(schema)` exports JSON Schema natively (no `zod-to-json-schema` needed); attach metadata via `.meta({ id, title, description })`.\n\
                 - `z.codec(inSchema, outSchema, { decode, encode })` defines bidirectional transforms (`z.decode` / `z.encode`).\n\
                 - `z.function({ input: [z.string()], output: z.number() }).implement((s) => s.length)` replaces v3 `z.function().args(...).returns(...)`.\n\
                 - `z.file().min(1).max(5_000_000).mime(['image/png'])` validates `File` instances.",
            ),
        ],
    }
}

fn pack_effect3() -> DocPack {
    DocPack {
        name: "effect3".into(),
        title: "Effect 3.x".into(),
        version: "3.x".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=3.0.0 <4.0.0".into()),
        packages: vec![
            "effect".into(),
            "@effect/schema".into(),
            "@effect/platform".into(),
        ],
        files: vec![],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "effect3",
                "Effect.gen uses yield* directly (no _ adapter)",
                "In Effect 3.x, `Effect.gen` yields effects directly with `yield*` — do NOT use the deprecated `function* (_)` adapter:\n\
                 ```ts\n\
                 import { Effect } from 'effect';\n\
                 const program = Effect.gen(function* () {\n\
                   const user = yield* fetchUser(id);\n\
                   const posts = yield* fetchPosts(user.id);\n\
                   return { user, posts };\n\
                 });\n\
                 ```\n\
                 Short-circuit failures with `return yield* Effect.fail(new MyError(...))` so TypeScript narrows the return type.",
            ),
            card(
                "effect3",
                "Data.TaggedError and Effect.catchTag / catchTags",
                "Model typed domain errors with `Data.TaggedError('TagName')<{ ... }> {}` (yieldable directly without `Effect.fail`):\n\
                 ```ts\n\
                 import { Data, Effect } from 'effect';\n\
                 class NotFoundError extends Data.TaggedError('NotFoundError')<{ readonly id: string }> {}\n\
                 const recovered = program.pipe(\n\
                   Effect.catchTag('NotFoundError', (e) => Effect.succeed(fallback(e.id)))\n\
                 );\n\
                 ```\n\
                 Use `Effect.catchTags({ NotFoundError: ..., TimeoutError: ... })` to handle multiple tagged errors cleanly.",
            ),
            card(
                "effect3",
                "Context.Tag and Layer dependency injection",
                "Define services with `Context.Tag` and wire them with `Layer`:\n\
                 ```ts\n\
                 import { Context, Effect, Layer } from 'effect';\n\
                 class Mailer extends Context.Tag('Mailer')<Mailer, { readonly send: (to: string) => Effect.Effect<void> }>() {}\n\
                 const MailerLive = Layer.succeed(Mailer, { send: (to) => Effect.log(`sent to ${to}`) });\n\
                 const runnable = program.pipe(Effect.provide(MailerLive));\n\
                 ```\n\
                 Use `Layer.effect(Tag, effect)` when construction is effectful, `Layer.scoped(Tag, scopedEffect)` for resources needing cleanup, and `Layer.mergeAll(L1, L2)` to combine independent layers.",
            ),
            card(
                "effect3",
                "Schema from effect (unified package)",
                "In Effect 3.10+, `Schema` is exported directly from `'effect'` (no separate `@effect/schema` import needed):\n\
                 ```ts\n\
                 import { Schema } from 'effect';\n\
                 const User = Schema.Struct({ id: Schema.String, age: Schema.Number.pipe(Schema.int(), Schema.positive()) });\n\
                 type User = typeof User.Type;\n\
                 const decode = Schema.decodeUnknown(User); // returns Effect<User, ParseError>\n\
                 const decodeSync = Schema.decodeUnknownSync(User);\n\
                 ```\n\
                 Use `Schema.TaggedStruct('Kind', { ... })` for discriminated unions and `Schema.transform(From, To, { decode, encode })` for conversions.",
            ),
            card(
                "effect3",
                "Resource safety (Effect.acquireRelease + Scope) and Concurrency",
                "Manage lifecycles with `Effect.acquireRelease(acquire, release)` and close the scope with `Effect.scoped(effect)`:\n\
                 ```ts\n\
                 const withConn = Effect.scoped(\n\
                   Effect.gen(function* () {\n\
                     const conn = yield* Effect.acquireRelease(openConn(), (c) => Effect.promise(() => c.close()));\n\
                     return yield* query(conn);\n\
                   })\n\
                 );\n\
                 ```\n\
                 Run effects concurrently with `Effect.all(effects, { concurrency: 'unbounded' })` or `{ concurrency: 4 }`. Retry with `Effect.retry(Schedule.exponential('100 millis').pipe(Schedule.compose(Schedule.recurs(3))))`.",
            ),
        ],
    }
}

fn pack_react19() -> DocPack {
    DocPack {
        name: "react19".into(),
        title: "React 19.x".into(),
        version: "19.x".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=19.0.0 <20.0.0".into()),
        packages: vec!["react".into(), "react-dom".into()],
        files: vec![],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "react19",
                "useActionState and useFormStatus (replaces useFormState)",
                "React 19 replaces `ReactDOM.useFormState` with `useActionState` from `'react'`, returning `[state, formAction, isPending]`:\n\
                 ```tsx\n\
                 import { useActionState } from 'react';\n\
                 import { useFormStatus } from 'react-dom';\n\
                 const [state, formAction, isPending] = useActionState(async (prev, formData) => {\n\
                   return await submitItem(formData);\n\
                 }, initialState);\n\
                 ```\n\
                 Important: `useFormStatus()` MUST be called inside a child component rendered INSIDE `<form action={formAction}>`, NOT in the component that renders `<form>` itself.",
            ),
            card(
                "react19",
                "ref as a regular prop and ref cleanup functions (forwardRef deprecated)",
                "In React 19, function components accept `ref` directly as a prop — `forwardRef` is no longer needed:\n\
                 ```tsx\n\
                 function TextInput({ ref, ...props }: React.ComponentProps<'input'>) {\n\
                   return <input ref={ref} {...props} />;\n\
                 }\n\
                 ```\n\
                 Ref callbacks may return a cleanup function (called on unmount or ref change, like `useEffect`): `ref={(node) => { obs.observe(node); return () => obs.disconnect(); }}`. Do not return non-function values from ref callbacks (avoid implicit arrow returns like `ref={el => (myRef.current = el)}`).",
            ),
            card(
                "react19",
                "use(promiseOrContext) and Context provider shorthand",
                "React 19 adds `use(resource)` which can be called conditionally (inside `if`/loops) unlike Hooks:\n\
                 - `const theme = use(ThemeContext);` reads context conditionally.\n\
                 - `const data = use(dataPromise);` suspends until resolved (must be wrapped in `<Suspense>` + ErrorBoundary; pass a cached/prop promise, do NOT create a new promise during render).\n\
                 - Render `<ThemeContext value=\"dark\">` directly instead of `<ThemeContext.Provider value=\"dark\">`.",
            ),
            card(
                "react19",
                "useOptimistic and async startTransition",
                "Use `useOptimistic(currentState, (state, optimisticValue) => nextState)` inside an async Transition or `<form action={...}>`:\n\
                 ```tsx\n\
                 const [optimisticItems, addOptimistic] = useOptimistic(items, (cur, item) => [...cur, item]);\n\
                 async function handleAdd(formData: FormData) {\n\
                   const title = String(formData.get('title'));\n\
                   addOptimistic({ id: 'temp', title });\n\
                   await saveItem(title);\n\
                 }\n\
                 ```\n\
                 In React 19, `startTransition(async () => { await ... })` natively tracks pending state across awaits (`const [isPending, startTransition] = useTransition()`).",
            ),
            card(
                "react19",
                "useDeferredValue initialValue and native Document Metadata",
                "React 19 updates:\n\
                 - `useDeferredValue(value, initialValue)` accepts an optional second argument for the initial render before deferring updates.\n\
                 - `<title>`, `<meta>`, and `<link>` rendered inside any component are automatically hoisted to `<head>` (no `react-helmet` required for standard metadata).\n\
                 - `useRef<T>(initialValue)` in `@types/react` 19 always requires an explicit initial argument (e.g. `useRef<HTMLDivElement | null>(null)`).",
            ),
        ],
    }
}

fn pack_nextjs16() -> DocPack {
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
        chunks: vec![
            card(
                "nextjs16",
                "Async Request APIs (await params, searchParams, cookies, headers)",
                "In Next.js 15/16, dynamic request APIs are strictly asynchronous (synchronous access throws):\n\
                 ```tsx\n\
                 export default async function Page({\n\
                   params,\n\
                   searchParams,\n\
                 }: { params: Promise<{ slug: string }>; searchParams: Promise<{ q?: string }> }) {\n\
                   const { slug } = await params;\n\
                   const { q } = await searchParams;\n\
                   const cookieStore = await cookies();\n\
                   const headerList = await headers();\n\
                 }\n\
                 ```\n\
                 Same applies to `generateMetadata`, `Route Handlers` (`context.params` is a `Promise`), and `await draftMode()`.",
            ),
            card(
                "nextjs16",
                "use cache directive, cacheLife, cacheTag, revalidateTag and updateTag",
                "Next.js 16 enables explicit component/function caching via `cacheComponents: true` in `next.config.ts` (replacing `experimental.ppr`) and the `'use cache'` directive:\n\
                 ```ts\n\
                 import { cacheLife, cacheTag, revalidateTag, updateTag } from 'next/cache';\n\
                 async function getCatalog() {\n\
                   'use cache';\n\
                   cacheLife('hours');\n\
                   cacheTag('catalog');\n\
                   return db.catalog.findMany();\n\
                 }\n\
                 ```\n\
                 Breaking change in Next.js 16: `revalidateTag(tag, 'max')` now takes a second `cacheLife` profile argument for stale-while-revalidate; inside Server Actions when you need read-your-own-writes immediate expiration, call `updateTag('catalog')`.",
            ),
            card(
                "nextjs16",
                "proxy.ts replaces middleware.ts",
                "Next.js 16 renames `middleware.ts` to `proxy.ts` (Node.js runtime by default) with exported function `proxy`:\n\
                 ```ts\n\
                 import { NextRequest, NextResponse } from 'next/server';\n\
                 export function proxy(request: NextRequest) {\n\
                   return NextResponse.next();\n\
                 }\n\
                 export const config = { matcher: ['/dashboard/:path*'] };\n\
                 ```\n\
                 Do not use deprecated `experimental.middlewarePrefetch` or `middleware.ts` for new Next.js 16 code.",
            ),
            card(
                "nextjs16",
                "after(), connection(), forbidden(), unauthorized(), and Route Handlers",
                "Next.js 15/16 server utilities from `'next/server'` and `'next/navigation'`:\n\
                 - `after(() => logAnalytics(...))` from `'next/server'` runs work after the response finishes streaming.\n\
                 - `await connection()` from `'next/server'` opts a component/handler into dynamic rendering (replaces `unstable_noStore`).\n\
                 - `GET` Route Handlers are uncached by default; opt into static caching with `export const dynamic = 'force-static'`.\n\
                 - `next/form` (`import Form from 'next/form'`) provides client-side navigation and prefetching for GET forms.",
            ),
        ],
    }
}

fn pack_threejs() -> DocPack {
    DocPack {
        name: "threejs".into(),
        title: "Three.js (WebGPU / TSL / r170+)".into(),
        version: "0.170+".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=0.165.0".into()),
        packages: vec![
            "three".into(),
            "@react-three/fiber".into(),
            "@react-three/drei".into(),
        ],
        files: vec![],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "threejs",
                "WebGPURenderer and TSL (Three Shading Language)",
                "Modern Three.js WebGPU setup imports from `'three/webgpu'` and `'three/tsl'`:\n\
                 ```ts\n\
                 import * as THREE from 'three/webgpu';\n\
                 import { Fn, uniform, positionLocal, color, mix, time } from 'three/tsl';\n\
                 const renderer = new THREE.WebGPURenderer({ antialias: true });\n\
                 await renderer.init(); // REQUIRED before first render()\n\
                 const mat = new THREE.MeshStandardNodeMaterial();\n\
                 const pulse = uniform(0.5);\n\
                 mat.colorNode = mix(color(0x1144ff), color(0xff4411), time.sin().mul(pulse).add(0.5));\n\
                 renderer.setAnimationLoop(() => renderer.render(scene, camera));\n\
                 ```\n\
                 `WebGPURenderer` automatically falls back to WebGL 2 when WebGPU is unavailable; always `await renderer.init()` before calling `renderer.render(...)`.",
            ),
            card(
                "threejs",
                "ColorManagement, SRGBColorSpace, and addons imports",
                "Modern Three.js breaking changes (r152+ through r175+):\n\
                 - `renderer.outputEncoding` and `THREE.sRGBEncoding` are REMOVED. Use `renderer.outputColorSpace = THREE.SRGBColorSpace` and `texture.colorSpace = THREE.SRGBColorSpace` (for color/albedo maps; keep normal/roughness/metalness maps linear `THREE.NoColorSpace`).\n\
                 - `THREE.ColorManagement.enabled = true` is the default.\n\
                 - Import controls/loaders from `'three/addons/...'` (e.g. `import { OrbitControls } from 'three/addons/controls/OrbitControls.js'`, `GLTFLoader` from `'three/addons/loaders/GLTFLoader.js'`) instead of `'three/examples/jsm/...'`.",
            ),
            card(
                "threejs",
                "InstancedMesh updates and GPU resource disposal",
                "For rendering many meshes efficiently, use `THREE.InstancedMesh(geometry, material, count)`:\n\
                 - Update transforms via `mesh.setMatrixAt(i, dummy.matrix)` and set `mesh.instanceMatrix.needsUpdate = true`.\n\
                 - Update per-instance colors via `mesh.setColorAt(i, col)` and set `if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true`.\n\
                 - Prevent WebGL/WebGPU memory leaks on teardown/unmount by explicitly calling `.dispose()` on every created `BufferGeometry`, `Material`, `Texture`, `RenderTarget`, and `renderer.dispose()`.",
            ),
            card(
                "threejs",
                "PBR environment lighting with PMREMGenerator and ACESFilmicToneMapping",
                "Realistic PBR materials (`MeshStandardMaterial` / `MeshPhysicalMaterial`) require an environment map (`scene.environment`) to avoid black metallic surfaces:\n\
                 ```ts\n\
                 import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';\n\
                 const pmrem = new THREE.PMREMGenerator(renderer);\n\
                 scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;\n\
                 renderer.toneMapping = THREE.ACESFilmicToneMapping;\n\
                 renderer.toneMappingExposure = 1.0;\n\
                 pmrem.dispose();\n\
                 ```",
            ),
        ],
    }
}

fn pack_shadcn() -> DocPack {
    DocPack {
        name: "shadcn".into(),
        title: "shadcn/ui (Tailwind v4 + React 19)".into(),
        version: "2.x".into(),
        ecosystem: "npm".into(),
        semver_range: None,
        packages: vec![
            "class-variance-authority".into(),
            "tailwind-merge".into(),
            "radix-ui".into(),
            "@radix-ui/react-slot".into(),
            "@radix-ui/react-dialog".into(),
        ],
        files: vec!["components.json".into()],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "shadcn",
                "cn() utility, cva variants, data-slot, and React 19 ref-as-prop",
                "Modern shadcn/ui components target React 19 and Tailwind v4:\n\
                 - Compose class names with `cn(...inputs)` (`twMerge(clsx(inputs))`). Import `cn` using the workspace's configured `tsconfig.json` path aliases or relative imports (never assume `@/lib/utils` unless configured).\n\
                 - Use `data-slot=\"button\"` attributes and regular function components with `React.ComponentProps<'button'>` (no `React.forwardRef`).\n\
                 - Support polymorphic composition via `asChild` + `Slot` (`import { Slot } from '@radix-ui/react-slot'` or `import { Slot as SlotPrimitive } from 'radix-ui'`).\n\
                 - Extract variant prop types with `VariantProps<typeof buttonVariants>` from `class-variance-authority`.",
            ),
            card(
                "shadcn",
                "Tailwind v4 CSS variables (@theme inline, oklch) and Sonner toast",
                "In shadcn/ui with Tailwind v4:\n\
                 - Theme tokens live in CSS `:root` / `.dark` as `oklch(...)` values mapped inside `@theme inline { --color-background: var(--background); --color-foreground: var(--foreground); ... }` (no `hsl(var(--...))` wrapper in `tailwind.config.js`).\n\
                 - `Toast` / `useToast` is deprecated in shadcn/ui; use `Sonner` (`import { toast } from 'sonner'` + `<Toaster />` imported via the workspace's configured `tsconfig.json` alias or relative path, never assuming `@/...`).\n\
                 - For validated forms, pair `react-hook-form` with `@hookform/resolvers/zod` (`zodResolver(schema)`) and shadcn `<Form>` / `<FormField>` / `<FormControl>`.",
            ),
        ],
    }
}

fn pack_tailwind4() -> DocPack {
    DocPack {
        name: "tailwind4".into(),
        title: "Tailwind CSS 4.x".into(),
        version: "4.x".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=4.0.0 <5.0.0".into()),
        packages: vec![
            "tailwindcss".into(),
            "@tailwindcss/vite".into(),
            "@tailwindcss/postcss".into(),
        ],
        files: vec![],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "tailwind4",
                "CSS-first @import tailwindcss, @theme, and @custom-variant dark",
                "Tailwind CSS v4 replaces `tailwind.config.js` and `@tailwind base/components/utilities` with CSS directives:\n\
                 ```css\n\
                 @import \"tailwindcss\";\n\
                 @custom-variant dark (&:where(.dark, .dark *));\n\
                 @theme {\n\
                   --color-brand: oklch(0.62 0.21 255);\n\
                   --font-display: \"Satoshi\", sans-serif;\n\
                 }\n\
                 ```\n\
                 Define custom utility classes with `@utility tab-4 { tab-size: 4; }` (works with responsive/hover variants) instead of `@layer utilities`. Use `@tailwindcss/vite` for Vite or `@tailwindcss/postcss` for PostCSS.",
            ),
            card(
                "tailwind4",
                "Tailwind v4 renamed utilities, CSS variable syntax, and important suffix",
                "Breaking utility changes in Tailwind CSS v4:\n\
                 - Important modifier moved to the END: `flex!` and `bg-red-500!` (NOT `!flex`).\n\
                 - CSS variable shorthand uses parentheses: `bg-(--brand)` and `fill-(--icon)` (NOT `bg-[--brand]`).\n\
                 - Renamed scale utilities: `shadow-sm` -> `shadow-xs`, `shadow` -> `shadow-sm`, `rounded-sm` -> `rounded-xs`, `rounded` -> `rounded-sm`, `blur-sm` -> `blur-xs`, `outline-none` -> `outline-hidden`, `ring` -> `ring-3` (default `ring` is now 1px!).\n\
                 - Gradients: `bg-linear-to-r` replaces `bg-gradient-to-r`. Container queries (`@container`, `@md:grid-cols-2`) are built-in.",
            ),
        ],
    }
}

fn pack_drizzle() -> DocPack {
    DocPack {
        name: "drizzle".into(),
        title: "Drizzle ORM 0.36+".into(),
        version: "0.36+".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=0.30.0".into()),
        packages: vec!["drizzle-orm".into()],
        files: vec!["drizzle.config.*".into()],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "drizzle",
                "Table extraConfig returns an array (v0.36+) and inferred types",
                "In Drizzle ORM 0.36+, the third argument (`extraConfig`) of `pgTable`/`sqliteTable`/`mysqlTable` returns an ARRAY (object return is deprecated):\n\
                 ```ts\n\
                 export const users = pgTable('users', {\n\
                   id: serial('id').primaryKey(),\n\
                   email: text('email').notNull(),\n\
                 }, (t) => [\n\
                   uniqueIndex('users_email_idx').on(t.email),\n\
                 ]);\n\
                 type User = typeof users.$inferSelect;\n\
                 type NewUser = typeof users.$inferInsert;\n\
                 ```",
            ),
            card(
                "drizzle",
                "Transactions, onConflictDoUpdate, returning(), and drizzle.config.ts",
                "Drizzle ORM query & config patterns:\n\
                 - Use `await db.transaction(async (tx) => { ... })` and run ALL queries on `tx` (never `db`) inside the callback; throw to roll back (or call `tx.rollback()`).\n\
                 - Upsert with `db.insert(users).values(row).onConflictDoUpdate({ target: users.email, set: { name: row.name } }).returning()`.\n\
                 - Always parameterize raw fragments with the `sql` tagged template (`sql\\`${users.age} > ${minAge}\\``); never interpolate user strings via `sql.raw`.\n\
                 - `drizzle.config.ts` uses `defineConfig({ dialect: 'postgresql' | 'sqlite' | 'mysql', schema: './src/db/schema.ts', out: './drizzle', dbCredentials: { url: process.env.DATABASE_URL! } })`.",
            ),
        ],
    }
}

fn pack_vite6() -> DocPack {
    DocPack {
        name: "vite6".into(),
        title: "Vite 6.x".into(),
        version: "6.x".into(),
        ecosystem: "npm".into(),
        semver_range: Some(">=6.0.0 <7.0.0".into()),
        packages: vec!["vite".into()],
        files: vec!["vite.config.*".into()],
        recommended_lora: None,
        recommended_checks: vec![],
        chunks: vec![
            card(
                "vite6",
                "Vite 6 resolve.conditions, server.allowedHosts, and import.meta.glob",
                "Key Vite 6 breaking changes and modern APIs:\n\
                 - `resolve.conditions` no longer auto-appends default conditions when overridden; spread `defaultClientConditions` / `defaultServerConditions` from `'vite'` if customizing.\n\
                 - `import.meta.glob('./*.md', { query: '?raw', import: 'default' })` replaces deprecated `{ as: 'raw' }`.\n\
                 - `server.allowedHosts` restricts Host header access in Vite 6.0.9+ (set `allowedHosts: true` or explicit hostnames for reverse-proxied dev servers).\n\
                 - Sass defaults to the modern compiler API (`sass-embedded`); avoid legacy `api: 'legacy'`.",
            ),
            card(
                "vite6",
                "Vite 6 Environment API",
                "Vite 6 introduces the Environment API (`environments: { client, ssr, ... }`) so plugins and dev servers can target multiple runtimes:\n\
                 - Plugins can inspect `this.environment` in `resolveId`/`load`/`transform` and filter execution via `applyToEnvironment(environment)`.\n\
                 - Use `createRunnableDevEnvironment` or `server.environments.ssr` instead of legacy `server.ssrLoadModule` when building custom SSR/edge integrations.",
            ),
        ],
    }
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
    fn starter_packs_are_embedded_and_installed_cache_overrides_with_registry_or_local() {
        let env = TempPacksEnv::new("builtin-and-override");
        let base_packs = all_packs();
        assert!(
            base_packs.len() >= 36,
            "expected >= 36 built-in public starter packs, got {}",
            base_packs.len()
        );
        env.install_pack(&fixture_vitest3(), true);
        env.install_pack(&fixture_shadcn(), false);
        // An orphaned .sig.json without a matching installed pack JSON must not
        // relabel a built-in starter pack as a signed registry pack.
        fs::write(
            env.root.join("foundry/packs/zod4.sig.json"),
            r#"{"kid":"orphan","signature":"invalid"}"#,
        )
        .unwrap();
        let summaries = list_pack_summaries();
        let v = summaries.iter().find(|s| s.name == "vitest3").unwrap();
        let sh = summaries.iter().find(|s| s.name == "shadcn").unwrap();
        let zod = summaries.iter().find(|s| s.name == "zod4").unwrap();
        assert_eq!(v.source, "registry");
        assert_eq!(sh.source, "local");
        assert_eq!(zod.source, "built-in");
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

    #[test]
    fn blood_pack_auto_detects_retrieves_at_100pct_recall_and_hints_compiler_errors() {
        let env = TempPacksEnv::new("blood-pack");
        // 1. Auto-detects across package.blood, workspace.blood, root *.blood, and src/*.blood.
        for (case, rel_path, content) in [
            (
                "pkg-manifest",
                "package.blood",
                "Package { name: \"demo\", toolchain: \"0.0.28\" }\n",
            ),
            (
                "ws-manifest",
                "workspace.blood",
                "Workspace { members: [\"app\"] }\n",
            ),
            ("single-script", "main.blood", "pub fn main() -> u8 { 0 }\n"),
            (
                "src-blood",
                "src/lib.blood",
                "namespace demo\npub fn hi() -> str { \"ok\" }\n",
            ),
        ] {
            let repo = env.root.join(case);
            let file = repo.join(rel_path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, content).unwrap();
            let active = resolve_active_packs(&repo, &DocPacksMode::Auto);
            assert!(
                active.contains(&"blood".to_owned()),
                "expected blood pack to activate for {case}, got {active:?}"
            );
        }

        // Manifest scanner also emits native:blood dependency with optional toolchain version.
        let deps = collect_workspace_deps(&env.root.join("pkg-manifest"));
        assert!(
            deps.iter().any(|d| d.ecosystem == "native"
                && d.name == "blood"
                && d.version_spec == "0.0.28"),
            "expected native:blood@0.0.28 dep, got {deps:?}"
        );

        // Does NOT activate on unrelated TS/Python workspaces.
        let ts_repo = env.root.join("plain-ts");
        fs::create_dir_all(&ts_repo).unwrap();
        fs::write(ts_repo.join("package.json"), r#"{"name":"plain"}"#).unwrap();
        assert!(!resolve_active_packs(&ts_repo, &DocPacksMode::Auto).contains(&"blood".to_owned()));

        // 2. 100% Recall@2 across Blood syntax, ownership, effects, concurrency, testing, packages, batteries & FFI.
        let scope = vec!["blood".to_owned()];
        let queries = [
            ("blood let mut old_syntax loop continue recur", "old_syntax"),
            (
                "blood ownership move view linear ?Discard moved_read_param",
                "ownership",
            ),
            (
                "blood service layer needs provide Host service_wiring",
                "service",
            ),
            (
                "blood fails try catch defer errdefer unhandled_failure",
                "fails",
            ),
            (
                "blood brace closure trailing closure fn(T) -> R second_class_closure",
                "closure",
            ),
            (
                "blood @derive Copy Eq Clone trait blanket_impl derive_attr",
                "@derive",
            ),
            (
                "blood std.bytes.Bytes Reader Arena region_escape_return",
                "Bytes",
            ),
            (
                "blood Vec Map SecureMap get_view append_move shift_remove",
                "SecureMap",
            ),
            (
                "blood std.tasks PoolTasks scope fork race Channel Mutex",
                "std.tasks",
            ),
            (
                "blood test MemFs TempDir std.Tape verify.property",
                "verify.property",
            ),
            (
                "blood package.blood workspace.blood blood pkg Grant caps undeclared_dep",
                "package.blood",
            ),
            (
                "blood @derive(http.Api) sql.Row sql.sqlite.Memory ui.app.run",
                "http.Api",
            ),
            (
                "blood extern service @export @repr(C) wasm32-wasip1",
                "extern service",
            ),
        ];
        for (query, expected_substr) in queries {
            let hits = search_packs(&scope, query, 2);
            assert!(
                hits.iter().any(|h| h.symbol.contains(expected_substr)),
                "query {query:?} missed {expected_substr:?}; top2={:?}",
                hits.iter()
                    .map(|h| (&h.symbol, h.score))
                    .collect::<Vec<_>>()
            );
            assert!(
                prefetch_doc_pack(query, &scope).is_some(),
                "expected prefetch hit for {query:?}"
            );
        }

        // 3. Zero false positives on neutral prompts.
        for neutral in [
            "fix typo in changelog",
            "update readme title",
            "bump version number",
        ] {
            assert!(
                prefetch_doc_pack(neutral, &scope).is_none(),
                "unexpected prefetch on neutral prompt {neutral:?}"
            );
        }

        // 4. Error-driven mid-turn doc hints trigger on Blood compiler errors.
        for (stderr, expected_substr) in [
            (
                "error[old_syntax]: `let mut` is rejected in Blood; use `let` and `mut` only on params",
                "old_syntax",
            ),
            (
                "[access] rejected moved_read_param at src/main.blood:14:9: cannot move out of borrowed parameter",
                "moved_read_param",
            ),
            (
                "error[unhandled_failure]: function fails { std.sys.IoError } not handled by try/catch",
                "unhandled_failure",
            ),
            (
                "error[region_escape_return]: slice returned out of provide { std.mem.Arena } block",
                "region_escape_return",
            ),
        ] {
            let mut seen = BTreeSet::new();
            let hint = error_driven_doc_hint(stderr, "", &scope, &mut seen)
                .unwrap_or_else(|| panic!("expected Blood doc hint for stderr: {stderr}"));
            assert_eq!(hint.pack, "blood");
            assert!(
                hint.symbol.contains(expected_substr),
                "stderr {stderr:?} matched wrong card: {}",
                hint.symbol
            );
        }
    }

    #[test]
    fn blender_pack_auto_detects_retrieves_at_100pct_recall_and_hints_bpy_errors() {
        let env = TempPacksEnv::new("blender-pack");
        // 1. Auto-detects across blender_manifest.toml, *.blend, scenes/*.blend,
        // pyproject.toml (bpy / blender-mcp), requirements.txt (fake-bpy-module),
        // and standalone Python scripts importing bpy.
        for (case, rel_path, content) in [
            (
                "ext-manifest",
                "blender_manifest.toml",
                "schema_version = \"1.0.0\"\nid = \"studio\"\nblender_version_min = \"4.2.0\"\n",
            ),
            (
                "nested-ext-manifest",
                "addon/blender_manifest.toml",
                "schema_version = \"1.0.0\"\nid = \"nested\"\nblender_version_min = \"5.0.0\"\n",
            ),
            ("root-blend", "hero.blend", "BLENDER"),
            ("scenes-blend", "scenes/stage.blend", "BLENDER"),
            (
                "pyproject-bpy",
                "pyproject.toml",
                "[project]\nname = \"scene-gen\"\ndependencies = [\"blender-mcp>=1.0\"]\n",
            ),
            (
                "req-fake-bpy",
                "requirements-dev.txt",
                "fake-bpy-module>=20250101\n",
            ),
            (
                "script-import-bpy",
                "build_scene.py",
                "import math\nimport bpy\nprint(bpy.app.version)\n",
            ),
            (
                "scripts-subdir-bpy",
                "scripts/export_glb.py",
                "from bpy import data, ops\n",
            ),
        ] {
            let repo = env.root.join(case);
            let file = repo.join(rel_path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, content).unwrap();
            let active = resolve_active_packs(&repo, &DocPacksMode::Auto);
            assert!(
                active.contains(&"blender".to_owned()),
                "expected blender pack to activate for {case}, got {active:?}"
            );
        }

        // Manifest scanner emits pypi:bpy with blender_version_min.
        let deps = collect_workspace_deps(&env.root.join("ext-manifest"));
        assert!(
            deps.iter()
                .any(|d| d.ecosystem == "pypi" && d.name == "bpy" && d.version_spec == ">=4.2.0"),
            "expected pypi:bpy@>=4.2.0 dep, got {deps:?}"
        );

        // Does NOT activate on unrelated Python or TypeScript workspaces.
        let py_repo = env.root.join("plain-py");
        fs::create_dir_all(&py_repo).unwrap();
        fs::write(
            py_repo.join("pyproject.toml"),
            "[project]\nname = \"api\"\ndependencies = [\"fastapi>=0.115.0\"]\n",
        )
        .unwrap();
        fs::write(py_repo.join("app.py"), "from fastapi import FastAPI\n").unwrap();
        assert!(
            !resolve_active_packs(&py_repo, &DocPacksMode::Auto).contains(&"blender".to_owned())
        );

        let ts_repo = env.root.join("plain-ts");
        fs::create_dir_all(&ts_repo).unwrap();
        fs::write(ts_repo.join("package.json"), r#"{"name":"plain"}"#).unwrap();
        assert!(
            !resolve_active_packs(&ts_repo, &DocPacksMode::Auto).contains(&"blender".to_owned())
        );

        // 2. 100% Recall@2 across all 15 Blender 4.2-5.2 bpy cards.
        let scope = vec!["blender".to_owned()];
        let queries = [
            (
                "blender headless background factory-startup python-exit-code orphans_purge save_as_mainfile",
                "orphans_purge",
            ),
            (
                "blender bpy.context.temp_override operator poll RuntimeError mode_set active_object",
                "temp_override",
            ),
            (
                "blender bpy.data.objects.new collections matrix_world view_layer.update evaluated_depsgraph_get to_mesh",
                "evaluated_depsgraph_get",
            ),
            (
                "blender bmesh create_cube bevel recalc_face_normals ensure_lookup_table non-manifold mesh.validate",
                "bmesh",
            ),
            (
                "blender mesh use_auto_smooth calc_normals_split shade_smooth_by_angle Smooth by Angle normals_split_custom_set",
                "use_auto_smooth",
            ),
            (
                "blender Principled BSDF Specular IOR Level Subsurface Weight Transmission Weight Coat Weight Emission Color Thin Wall",
                "Principled BSDF",
            ),
            (
                "blender ShaderNodeMix ShaderNodeMixRGB data_type RGBA ShaderNodeTexNoise ShaderNodeTexImage Non-Color ShaderNodeBump",
                "ShaderNodeMix",
            ),
            (
                "blender GeometryNodeTree interface.new_socket modifier properties.inputs id properties not supported GeometryNodeDistributePointsOnFaces",
                "GeometryNodeTree",
            ),
            (
                "blender modifiers SUBSURF BEVEL SOLIDIFY BOOLEAN modifier_apply cutter hide_render",
                "modifiers",
            ),
            (
                "blender camera lens dof to_track_quat AREA light ShaderNodeTexSky SINGLE_SCATTERING aerosol_density NISHITA",
                "ShaderNodeTexSky",
            ),
            (
                "blender render CYCLES BLENDER_EEVEE METAL OPENIMAGEDENOISE compositing_node_group CompositorNodeComposite NodeGroupOutput write_still",
                "compositing_node_group",
            ),
            (
                "blender animation keyframe_insert Action slots action_slot channelbag action_get_channelbag_for_slot fcurves",
                "channelbag",
            ),
            (
                "blender Armature BoneCollections armature.collections armature.layers edit_bones IK constraint vertex_groups",
                "BoneCollections",
            ),
            (
                "blender export_scene.gltf wm.obj_export wm.usd_export wm.fbx_import wm.stl_export GLB transform_apply",
                "export_scene.gltf",
            ),
            (
                "blender blender_manifest.toml schema_version blender_version_min permissions extension build validate blender-mcp",
                "blender_manifest.toml",
            ),
        ];
        for (query, expected_substr) in queries {
            let hits = search_packs(&scope, query, 2);
            assert!(
                hits.iter().any(|h| h.symbol.contains(expected_substr)),
                "query {query:?} missed {expected_substr:?}; top2={:?}",
                hits.iter()
                    .map(|h| (&h.symbol, h.score))
                    .collect::<Vec<_>>()
            );
            assert!(
                prefetch_doc_pack(query, &scope).is_some(),
                "expected prefetch hit for {query:?}"
            );
        }

        // 3. Zero false positives on neutral prompts.
        for neutral in [
            "fix typo in changelog",
            "update readme title",
            "bump version number",
        ] {
            assert!(
                prefetch_doc_pack(neutral, &scope).is_none(),
                "unexpected prefetch on neutral prompt {neutral:?}"
            );
        }

        // 4. Error-driven mid-turn doc hints trigger on verbatim Blender 3.x -> 4.x/5.x tracebacks.
        for (stderr, expected_substr) in [
            (
                "AttributeError: 'Mesh' object has no attribute 'use_auto_smooth'",
                "use_auto_smooth",
            ),
            (
                "KeyError: 'bpy_prop_collection[key]: key \"Specular\" not found'",
                "Principled BSDF",
            ),
            (
                "TypeError: bpy_struct[key] = val: id properties not supported for this type",
                "GeometryNodeTree",
            ),
            (
                "AttributeError: 'GeometryNodeTree' object has no attribute 'inputs'",
                "GeometryNodeTree",
            ),
            (
                "AttributeError: 'Action' object has no attribute 'fcurves'",
                "channelbag",
            ),
            (
                "AttributeError: 'Armature' object has no attribute 'layers'",
                "BoneCollections",
            ),
            (
                "AttributeError: 'SceneEEVEE' object has no attribute 'use_bloom'",
                "compositing_node_group",
            ),
            (
                "RuntimeError: Operator bpy.ops.object.join.poll() failed, context is incorrect",
                "temp_override",
            ),
        ] {
            let mut seen = BTreeSet::new();
            let hint = error_driven_doc_hint(stderr, "", &scope, &mut seen)
                .unwrap_or_else(|| panic!("expected Blender doc hint for stderr: {stderr}"));
            assert_eq!(hint.pack, "blender");
            assert!(
                hint.symbol.contains(expected_substr),
                "stderr {stderr:?} matched wrong card: {}",
                hint.symbol
            );
        }
    }
}
