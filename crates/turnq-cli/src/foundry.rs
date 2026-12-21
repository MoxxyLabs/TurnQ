//! TurnQ Foundry: account-gated local knowledge & codebase RAG indexer (`Foundry Index`),
//! hardware capability probe, and agent tool (`foundry_search`).
//!
//! Foundry is never installed by default. An account must hold Foundry access (`turnq login`
//! with a Foundry-enabled entitlement) before `turnq foundry install` activates it locally.
//! `Foundry Index` (BM25 symbol, document, and git-commit RAG) runs on any host with 0 GPU
//! and without loading `KERN-35B`. Local LoRA training is gated behind a hardware probe
//! (48 GB+ CUDA VRAM or 128 GB+ unified RAM) with an explicit disclaimer.

use crate::hardware::GIB;
use crate::portal::{self, WhoamiResult};
use crate::provider::daemon::host_ram_bytes;
use crate::CliError;
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) const TOOL_NAME: &str = "foundry_search";
const FOUNDRY_SCHEMA_VERSION: u32 = 1;
const MAX_FILE_BYTES: u64 = 512 * 1024;
const MAX_CHUNK_LINES: usize = 90;
const MAX_CHUNK_CHARS: usize = 4_000;
const DEFAULT_CONTEXT_PACK_CHARS: usize = 6_500;
const DEFAULT_TOOL_OUTPUT_CHARS: usize = 9_000;
const LORA_MIN_CUDA_VRAM_GIB: u64 = 48;
const LORA_MIN_UNIFIED_RAM_GIB: u64 = 128;

const CODE_EXTS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java", "kt", "swift", "c", "cc",
    "cpp", "h", "hpp", "rb", "php", "cs", "sql", "sh", "bash", "zsh",
];
const DOC_EXTS: &[&str] = &["md", "mdx", "txt", "rst", "adoc", "csv"];
const CONFIG_EXTS: &[&str] = &["toml", "yaml", "yml", "json"];

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "with", "this", "from", "are", "not", "but", "have", "has",
    "when", "where", "which", "into", "only", "also", "then", "than", "make", "add", "use",
    "should", "must", "will", "can", "all", "any", "each", "more", "most", "some", "such", "your",
    "our", "its", "their", "them", "they", "what", "how", "why", "does", "did", "was", "were",
    "been", "being", "about", "after", "before", "between", "under", "over", "through", "in", "of",
    "on", "to", "an", "as", "at", "by", "is", "it", "or", "be", "do", "if", "no", "so", "up", "we",
    "my", "us",
];

pub(crate) fn is_stopword(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| STOPWORDS.iter().copied().collect())
        .contains(word)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FoundryManifest {
    pub schema_version: u32,
    pub turnq_version: String,
    pub installed_at_unix: u64,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub org_slug: Option<String>,
    pub modes_available: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    pub host_ram_gib: Option<u64>,
    pub cuda_vram_gib: Option<u64>,
    pub rag_supported: bool,
    pub lora_local_supported: bool,
    pub lora_reason: String,
    pub disclaimer: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chunk {
    pub path: String,
    pub kind: String,
    pub symbol: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FoundryIndex {
    pub schema_version: u32,
    pub name: String,
    pub source_path: String,
    pub indexed_at_unix: u64,
    pub files_count: usize,
    pub commits_count: usize,
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexSummary {
    pub name: String,
    pub source_path: String,
    pub indexed_at_unix: u64,
    pub files_count: usize,
    pub commits_count: usize,
    pub chunks_count: usize,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchHit {
    pub index: String,
    pub path: String,
    pub kind: String,
    pub symbol: String,
    pub start_line: usize,
    pub end_line: usize,
    pub score: f64,
    #[serde(default)]
    pub matched_terms: usize,
    pub content: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct FoundryStatus {
    pub has_access: bool,
    pub access_detail: String,
    pub installed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest: Option<FoundryManifest>,
    pub foundry_dir: String,
    pub hardware: HardwareCapabilities,
    pub indexes: Vec<IndexSummary>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn foundry_dir() -> Result<PathBuf, String> {
    if let Ok(custom) = env::var("TURNQ_FOUNDRY_DIR") {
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
    .ok_or_else(|| "Cannot determine home directory; set HOME or TURNQ_FOUNDRY_DIR.".to_owned())?;
    Ok(home.join(".turnq").join("foundry"))
}

fn manifest_path() -> Result<PathBuf, String> {
    Ok(foundry_dir()?.join("manifest.json"))
}

fn indexes_dir() -> Result<PathBuf, String> {
    Ok(foundry_dir()?.join("indexes"))
}

pub(crate) fn is_installed() -> bool {
    manifest_path().map(|p| p.is_file()).unwrap_or(false)
}

pub fn load_manifest() -> Option<FoundryManifest> {
    let path = manifest_path().ok()?;
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn detect_cuda_vram_gib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let max_mib = text
        .lines()
        .filter_map(|line| line.trim().parse::<u64>().ok())
        .max()?;
    Some(max_mib / 1024)
}

pub fn hardware_probe() -> HardwareCapabilities {
    let host_ram_gib = host_ram_bytes().map(|b| b / GIB);
    let cuda_vram_gib = detect_cuda_vram_gib();
    hardware_capabilities_from(host_ram_gib, cuda_vram_gib)
}

pub fn hardware_capabilities_from(
    host_ram_gib: Option<u64>,
    cuda_vram_gib: Option<u64>,
) -> HardwareCapabilities {
    let cuda_ok = cuda_vram_gib.is_some_and(|v| v >= LORA_MIN_CUDA_VRAM_GIB);
    let unified_ok =
        cfg!(target_os = "macos") && host_ram_gib.is_some_and(|r| r >= LORA_MIN_UNIFIED_RAM_GIB);
    let lora_local_supported = cuda_ok || unified_ok;

    let lora_reason = if cuda_ok {
        format!(
            "Local CUDA GPU detected ({} GiB VRAM >= {} GiB required for KERN-35B LoRA).",
            cuda_vram_gib.unwrap_or(0),
            LORA_MIN_CUDA_VRAM_GIB
        )
    } else if unified_ok {
        format!(
            "High-memory Apple Silicon detected ({} GiB RAM >= {} GiB).",
            host_ram_gib.unwrap_or(0),
            LORA_MIN_UNIFIED_RAM_GIB
        )
    } else {
        let host_desc = match (host_ram_gib, cuda_vram_gib) {
            (Some(r), Some(v)) => format!("{r} GiB RAM, {v} GiB CUDA VRAM"),
            (Some(r), None) => format!("{r} GiB RAM, no 48+ GiB CUDA GPU"),
            (None, Some(v)) => format!("{v} GiB CUDA VRAM"),
            (None, None) => "host memory unknown, no 48+ GiB CUDA GPU".to_owned(),
        };
        format!(
            "Local LoRA training disabled on this machine ({host_desc}). Training KERN-35B LoRA needs >= {LORA_MIN_CUDA_VRAM_GIB} GiB CUDA VRAM (or >= {LORA_MIN_UNIFIED_RAM_GIB} GiB unified memory / remote GPU worker). Foundry Index (RAG) runs locally with 0 GPU."
        )
    };

    let disclaimer = "Disclaimer: Foundry Index (RAG) runs locally with 0 GPU and is recommended for repositories, documentation, PDFs, and fast-changing codebases. Experimental LoRA training is for verified behavior/SDK pipelines on 48+ GiB GPUs with mandatory non-regression evaluation; never use raw document LoRA as a substitute for RAG.".to_owned();

    HardwareCapabilities {
        host_ram_gib,
        cuda_vram_gib,
        rag_supported: true,
        lora_local_supported,
        lora_reason,
        disclaimer,
    }
}

pub fn install() -> Result<(FoundryManifest, HardwareCapabilities, WhoamiResult), String> {
    let account = portal::require_foundry_access()?;
    let hw = hardware_probe();
    let dir = foundry_dir()?;
    fs::create_dir_all(dir.join("indexes"))
        .map_err(|e| format!("Failed creating Foundry directory {}: {e}", dir.display()))?;

    let mut modes = vec!["rag".to_owned()];
    if hw.lora_local_supported {
        modes.push("lora_experimental".to_owned());
    }
    let manifest = FoundryManifest {
        schema_version: FOUNDRY_SCHEMA_VERSION,
        turnq_version: env!("CARGO_PKG_VERSION").to_owned(),
        installed_at_unix: now_unix(),
        email: account.email.clone(),
        org_slug: account.org_slug.clone(),
        modes_available: modes,
    };
    let path = manifest_path()?;
    write_json_atomic(&path, &manifest)?;
    Ok((manifest, hw, account))
}

pub fn uninstall(purge: bool) -> Result<bool, String> {
    let path = manifest_path()?;
    let existed = path.is_file();
    if existed {
        fs::remove_file(&path).map_err(|e| format!("Failed removing {}: {e}", path.display()))?;
    }
    if purge {
        let dir = indexes_dir()?;
        if dir.exists() {
            fs::remove_dir_all(&dir)
                .map_err(|e| format!("Failed purging {}: {e}", dir.display()))?;
        }
    }
    Ok(existed)
}

fn require_installed_and_entitled() -> Result<WhoamiResult, String> {
    let account = portal::require_foundry_access()?;
    if !is_installed() {
        return Err(
            "TurnQ Foundry is not installed yet. Run `turnq foundry install` first.".to_owned(),
        );
    }
    Ok(account)
}

/// Checks silently whether Foundry can be activated inside an interactive session or `turnq run`.
pub(crate) fn session_entitlement_check() -> Result<(), String> {
    require_installed_and_entitled().map(|_| ())
}

pub fn status() -> FoundryStatus {
    let (has_access, access_detail) = match portal::require_foundry_access() {
        Ok(who) => {
            let label = who
                .email
                .as_deref()
                .or(who.org_slug.as_deref())
                .unwrap_or("authenticated account");
            (true, format!("enabled for {label}"))
        }
        Err(reason) => (false, reason),
    };
    let manifest = load_manifest();
    let installed = manifest.is_some();
    let dir = foundry_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "~/.turnq/foundry".to_owned());
    let hardware = hardware_probe();
    let indexes = list_indexes().unwrap_or_default();
    FoundryStatus {
        has_access,
        access_detail,
        installed,
        manifest,
        foundry_dir: dir,
        hardware,
        indexes,
    }
}

// ---------------------------------------------------------------------------
// Indexing & BM25 Retrieval (zero external DB / 0 GPU)
// ---------------------------------------------------------------------------

pub fn normalize_index_name(raw: &str) -> Result<String, String> {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let slug = slug.trim_matches('-').to_owned();
    if slug.is_empty() || slug.len() > 64 {
        return Err(format!(
            "Invalid Foundry index name {raw:?}. Use 1-64 letters, digits, dots, underscores or hyphens."
        ));
    }
    Ok(slug)
}

fn index_path(name: &str) -> Result<PathBuf, String> {
    let slug = normalize_index_name(name)?;
    Ok(indexes_dir()?.join(format!("{slug}.json")))
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_vec(value).map_err(|e| format!("JSON encode error: {e}"))?;
    fs::write(&tmp, data).map_err(|e| format!("Failed writing {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("Failed replacing {}: {e}", path.display()))
}

fn classify_extension(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if CODE_EXTS.contains(&ext.as_str()) {
        Some("code")
    } else if DOC_EXTS.contains(&ext.as_str()) {
        Some("doc")
    } else if CONFIG_EXTS.contains(&ext.as_str()) {
        Some("config")
    } else if ext == "pdf" {
        Some("pdf")
    } else {
        None
    }
}

fn extract_pdf_text(path: &Path) -> Option<String> {
    // Use `pdftotext` when available (standard on Linux/macOS poppler); skip binary PDFs silently otherwise.
    let out = Command::new("pdftotext")
        .arg("-q")
        .arg(path)
        .arg("-")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

const TEST_CODE_EXTS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java", "kt", "swift", "c", "cc",
    "cpp", "h", "hpp", "rb", "php", "cs", "sql", "sh", "bash", "zsh", "vue", "svelte",
];

const ALL_KNOWN_EXTS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java", "kt", "swift", "c", "cc",
    "cpp", "h", "hpp", "rb", "php", "cs", "sql", "sh", "bash", "zsh", "vue", "svelte", "css",
    "scss", "md", "mdx", "txt", "rst", "adoc", "csv", "toml", "yaml", "yml", "json", "pdf",
];

const PROSE_JS_PROPER_NOUNS: &[&str] = &[
    "Node.js",
    "Next.js",
    "Vue.js",
    "Nuxt.js",
    "React.js",
    "Express.js",
    "Three.js",
    "Chart.js",
    "Nest.js",
    "Alpine.js",
    "Preact.js",
    "Solid.js",
    "Ember.js",
    "Backbone.js",
    "Meteor.js",
    "Svelte.js",
    "Electron.js",
    "Bun.js",
    "Deno.js",
];

const TEST_PATH_PENALTY: f64 = 0.45;
const MENTIONED_FILE_BOOST: f64 = 1.85;
const MENTIONED_HEADER_BOOST: f64 = 1.20;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MentionedFile {
    pub pattern: String,
    pub has_dir: bool,
    pub is_abs: bool,
}

pub(crate) fn is_test_path(path: &str) -> bool {
    let segs: Vec<&str> = path.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
    let Some(&filename) = segs.last() else {
        return false;
    };
    let Some((stem, ext_raw)) = filename.rsplit_once('.') else {
        return false;
    };
    let ext = ext_raw.to_ascii_lowercase();
    if !TEST_CODE_EXTS.contains(&ext.as_str()) {
        return false;
    }

    let is_spec_dir_lang = matches!(
        ext.as_str(),
        "rb" | "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx"
    );
    for &dir in &segs[..segs.len() - 1] {
        let low = dir.to_ascii_lowercase();
        if matches!(low.as_str(), "tests" | "__tests__" | "__mocks__" | "e2e")
            || low.ends_with(".tests")
        {
            return true;
        }
        if is_spec_dir_lang && matches!(low.as_str(), "spec" | "specs") {
            return true;
        }
    }

    let low = filename.to_ascii_lowercase();
    if low.contains(".test.") || low.contains(".spec.") {
        return true;
    }

    let stem_low = stem.to_ascii_lowercase();
    let is_helper_stem = matches!(
        stem_low.as_str(),
        "test_util"
            | "test_utils"
            | "test-util"
            | "test-utils"
            | "test_helper"
            | "test_helpers"
            | "test-helper"
            | "test-helpers"
            | "testutil"
            | "testutils"
            | "testhelper"
            | "testhelpers"
    );
    if is_helper_stem {
        return false;
    }

    match ext.as_str() {
        "py" => {
            low == "tests.py"
                || low == "conftest.py"
                || stem_low.starts_with("test_")
                || stem_low.ends_with("_tests")
        }
        "go" => stem_low.ends_with("_test"),
        "rb" => {
            stem_low.ends_with("_spec")
                || stem_low.ends_with("_test")
                || stem_low.starts_with("test_")
        }
        "java" | "kt" | "cs" | "php" => {
            (stem.len() > 4 && (stem.ends_with("Test") || stem.ends_with("Spec")))
                || (stem.len() > 5 && stem.ends_with("Tests"))
        }
        "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx" | "vue" | "svelte" => false,
        _ => stem_low.starts_with("test_"),
    }
}

pub(crate) fn query_mentions_tests(query: &str) -> bool {
    let mut cur = String::new();
    let check = |raw: &str| {
        let low = raw.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "test"
                | "tests"
                | "testing"
                | "unittest"
                | "pytest"
                | "vitest"
                | "jest"
                | "spec"
                | "specs"
                | "rspec"
                | "cypress"
                | "playwright"
                | "e2e"
                | "mocha"
                | "phpunit"
        ) || low.starts_with("test_")
            || low.ends_with("_test")
            || low.ends_with("_spec")
        {
            return true;
        }
        let b = raw.as_bytes();
        if raw.len() > 4 && raw.starts_with("Test") && b[4].is_ascii_uppercase() {
            return true;
        }
        if raw.len() > 4 && raw.ends_with("Test") && b[raw.len() - 5].is_ascii_lowercase() {
            return true;
        }
        if raw.len() > 5 && raw.ends_with("Tests") && b[raw.len() - 6].is_ascii_lowercase() {
            return true;
        }
        false
    };
    for ch in query.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if check(&cur) {
                return true;
            }
            cur.clear();
        }
    }
    !cur.is_empty() && check(&cur)
}

fn strip_numeric_line_suffix(mut s: &str) -> &str {
    loop {
        let Some((head, tail)) = s.rsplit_once(':') else {
            break;
        };
        if !head.is_empty()
            && !tail.is_empty()
            && tail.chars().any(|c| c.is_ascii_digit())
            && tail.chars().all(|c| c.is_ascii_digit() || c == '-')
        {
            s = head;
        } else {
            break;
        }
    }
    s
}

fn looks_like_method_call(raw: &str) -> bool {
    let s =
        raw.trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | '?' | '!' | '"' | '\'' | '`'));
    if !s.ends_with(')') {
        return false;
    }
    match (s.find('.'), s.find('(')) {
        (Some(dot), Some(open)) => open > dot,
        _ => false,
    }
}

pub(crate) fn extract_mentioned_files(query: &str) -> Vec<MentionedFile> {
    let mut seen: HashSet<MentionedFile> = HashSet::new();
    let mut out: Vec<MentionedFile> = Vec::new();
    for raw in query.split_whitespace() {
        if looks_like_method_call(raw) {
            continue;
        }
        let mut trimmed = raw;
        loop {
            let before = trimmed;
            trimmed = trimmed.trim_start_matches(|c: char| {
                matches!(
                    c,
                    '"' | '\'' | '`' | '(' | '{' | '<' | ',' | ';' | '?' | '!'
                )
            });
            trimmed = trimmed.trim_end_matches(|c: char| {
                matches!(
                    c,
                    '"' | '\'' | '`' | ')' | '}' | '>' | ',' | ';' | '?' | '!' | '.' | ':'
                )
            });
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                trimmed = &trimmed[1..trimmed.len() - 1];
            }
            if trimmed == before {
                break;
            }
        }
        let without_line = strip_numeric_line_suffix(trimmed);
        if without_line.is_empty() {
            continue;
        }
        let has_dir = without_line.contains('/') || without_line.contains('\\');
        if !has_dir && PROSE_JS_PROPER_NOUNS.contains(&without_line) {
            continue;
        }
        let is_abs = without_line.starts_with('/')
            || without_line.starts_with('\\')
            || (without_line.len() >= 3
                && without_line.as_bytes()[0].is_ascii_alphabetic()
                && without_line.as_bytes()[1] == b':'
                && matches!(without_line.as_bytes()[2], b'/' | b'\\'));
        let normalized = without_line.replace('\\', "/");
        let normalized = normalized.trim_start_matches("./");
        let base = normalized.rsplit('/').next().unwrap_or(normalized);
        if let Some((stem, ext)) = base.rsplit_once('.') {
            let ext_low = ext.to_ascii_lowercase();
            if !stem.is_empty()
                && stem.chars().any(|c| c.is_alphanumeric())
                && !stem
                    .chars()
                    .any(|c| c.is_control() || c.is_whitespace() || matches!(c, '(' | ')'))
                && ALL_KNOWN_EXTS.contains(&ext_low.as_str())
            {
                let item = MentionedFile {
                    pattern: normalized.to_ascii_lowercase(),
                    has_dir,
                    is_abs,
                };
                if seen.insert(item.clone()) {
                    out.push(item);
                }
            }
        }
    }
    out
}

fn mentioned_file_matches(path: &str, mention: &MentionedFile) -> bool {
    let norm_owned = path.replace('\\', "/").to_ascii_lowercase();
    let norm = norm_owned.trim_start_matches("./");
    if !mention.has_dir {
        let base = norm.rsplit('/').next().unwrap_or(norm);
        return base == mention.pattern;
    }
    if norm == mention.pattern {
        return true;
    }
    if norm.len() > mention.pattern.len()
        && norm.ends_with(&mention.pattern)
        && norm.as_bytes()[norm.len() - mention.pattern.len() - 1] == b'/'
    {
        return true;
    }
    if mention.is_abs
        && norm.contains('/')
        && mention.pattern.len() > norm.len()
        && mention.pattern.ends_with(norm)
        && mention.pattern.as_bytes()[mention.pattern.len() - norm.len() - 1] == b'/'
    {
        return true;
    }
    false
}

pub(crate) fn code_aware_score_multiplier(
    path: &str,
    kind: &str,
    wants_tests: bool,
    mentioned_files: &[MentionedFile],
) -> f64 {
    let is_mentioned = mentioned_files
        .iter()
        .any(|m| mentioned_file_matches(path, m));
    if is_mentioned {
        let mut mult = MENTIONED_FILE_BOOST;
        if kind == "header" {
            mult *= MENTIONED_HEADER_BOOST;
        }
        return mult;
    }
    if !wants_tests && is_test_path(path) {
        return TEST_PATH_PENALTY;
    }
    1.0
}

fn parse_impl_target(after_impl: &str) -> Option<String> {
    let mut rest = after_impl.trim_start();
    if rest.starts_with('<') {
        let bytes = rest.as_bytes();
        let mut depth = 0usize;
        let mut i = 0usize;
        let mut end_idx = None;
        while i < bytes.len() {
            if bytes[i] == b'-' && bytes.get(i + 1) == Some(&b'>') {
                i += 2;
                continue;
            }
            match bytes[i] {
                b'<' => depth += 1,
                b'>' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end_idx = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        rest = rest[end_idx?..].trim_start();
    }
    let header = rest.split('{').next().unwrap_or(rest);
    let header = header.split(" where ").next().unwrap_or(header).trim();
    let target_part = match header.rsplit_once(" for ") {
        Some((_, rhs)) => rhs.trim(),
        None => header,
    };
    let mut target = target_part.trim();
    loop {
        let before = target;
        target = target
            .trim_start_matches(['&', '(', ' '])
            .trim_start_matches("mut ")
            .trim_start_matches("dyn ")
            .trim_start();
        if let Some(after_quote) = target.strip_prefix('\'') {
            let skip: usize = after_quote
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .map(char::len_utf8)
                .sum();
            target = after_quote[skip..].trim_start();
        }
        if target == before {
            break;
        }
    }
    let raw_ident: String = target
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
        .collect();
    let ident = raw_ident.trim_end_matches(':');
    if ident.is_empty() {
        None
    } else {
        Some(ident.to_owned())
    }
}

fn detect_symbol_line_detailed(
    line: &str,
    include_const: bool,
) -> Option<(usize, &'static str, String)> {
    let trimmed = line.trim_start();
    let indent = line.len() - trimmed.len();
    // Only split on top-level or lightly indented definitions to avoid excessive fragmentation.
    if indent > 4 {
        return None;
    }
    let rest = if let Some(r) = trimmed
        .strip_prefix("pub(crate) ")
        .or_else(|| trimmed.strip_prefix("pub(super) "))
        .or_else(|| trimmed.strip_prefix("pub "))
        .or_else(|| trimmed.strip_prefix("export default "))
        .or_else(|| trimmed.strip_prefix("export "))
    {
        r.trim_start()
    } else {
        trimmed
    };
    let rest = rest.strip_prefix("async ").unwrap_or(rest).trim_start();

    if let Some(after) = rest.strip_prefix("impl") {
        if after.starts_with(' ') || after.starts_with('<') {
            if let Some(ident) = parse_impl_target(after) {
                return Some((indent, "impl ", ident));
            }
        }
    }

    let keywords: &[&str] = if include_const {
        &[
            "fn ",
            "struct ",
            "enum ",
            "trait ",
            "mod ",
            "module ",
            "def ",
            "class ",
            "function ",
            "interface ",
            "type ",
            "func ",
            "const ",
        ]
    } else {
        &[
            "fn ",
            "struct ",
            "enum ",
            "trait ",
            "mod ",
            "module ",
            "def ",
            "class ",
            "function ",
            "interface ",
            "type ",
            "func ",
        ]
    };

    for &kw in keywords {
        if let Some(after) = rest.strip_prefix(kw) {
            let raw_ident: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
                .collect();
            let ident = raw_ident.trim_end_matches(':');
            if !ident.is_empty() {
                return Some((indent, kw, ident.to_owned()));
            }
        }
    }
    None
}

fn is_single_line_closed_block(trimmed: &str) -> bool {
    if let Some(open) = trimmed.find('{') {
        if let Some(close) = trimmed.rfind('}') {
            return close > open;
        }
    }
    false
}

fn is_comment_or_attr_line(trimmed: &str) -> bool {
    trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with('#')
        || trimmed.starts_with('@')
}

pub(crate) fn extract_code_symbol_starts(
    lines: &[&str],
    include_const: bool,
) -> Vec<(usize, String)> {
    let mut starts: Vec<(usize, String)> = Vec::new();
    let mut enclosing: Option<(String, &'static str, usize, Option<usize>)> = None;
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        let indent = line.len() - trimmed.len();
        if let Some((_, _, owner_indent, _)) = enclosing {
            if indent <= owner_indent && !is_comment_or_attr_line(trimmed) {
                enclosing = None;
            }
        }
        if let Some((sym_indent, kw, ident)) = detect_symbol_line_detailed(line, include_const) {
            if matches!(kw, "class " | "interface " | "impl " | "trait " | "module ")
                && sym_indent == 0
            {
                if is_single_line_closed_block(trimmed) {
                    enclosing = None;
                } else {
                    let sep = match kw {
                        "class " | "interface " => ".",
                        _ => "::",
                    };
                    enclosing = Some((ident.clone(), sep, sym_indent, None));
                }
                starts.push((idx, ident));
            } else if sym_indent == 0 {
                enclosing = None;
                starts.push((idx, ident));
            } else if matches!(kw, "fn " | "def " | "function " | "func ") {
                if let Some((owner, sep, owner_indent, member_indent)) = &mut enclosing {
                    if sym_indent > *owner_indent {
                        let expected = *member_indent.get_or_insert(sym_indent);
                        if sym_indent == expected {
                            starts.push((idx, format!("{owner}{sep}{ident}")));
                        } else {
                            starts.push((idx, ident));
                        }
                    } else {
                        starts.push((idx, ident));
                    }
                } else {
                    starts.push((idx, ident));
                }
            } else {
                starts.push((idx, ident));
            }
        }
    }
    starts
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

fn chunk_code(rel_path: &str, text: &str) -> Vec<Chunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let starts = extract_code_symbol_starts(&lines, false);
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
        out.push(Chunk {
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
            out.push(Chunk {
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

fn chunk_markdown(rel_path: &str, text: &str) -> Vec<Chunk> {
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
            out.push(Chunk {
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

fn chunk_fixed(rel_path: &str, kind: &str, label: &str, lines: &[&str]) -> Vec<Chunk> {
    let mut out = Vec::new();
    let mut s = 0usize;
    while s < lines.len() {
        let e = lines.len().min(s + MAX_CHUNK_LINES);
        let body = lines[s..e].join("\n");
        if !body.trim().is_empty() {
            out.push(Chunk {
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

fn collect_git_commits(root: &Path, max_commits: usize) -> Vec<Chunk> {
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
            "--format=FOUNDRY_COMMIT|%h|%s|%b",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut chunks = Vec::new();
    for block in text.split("FOUNDRY_COMMIT|") {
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
        chunks.push(Chunk {
            path: format!("git:{sha}"),
            kind: "commit".to_owned(),
            symbol: subj.chars().take(120).collect(),
            start_line: 0,
            end_line: 0,
            content: truncate_chars(trimmed, 1800),
        });
    }
    chunks
}

pub fn build_index(
    source_dir: &Path,
    name: Option<&str>,
    include_git: bool,
) -> Result<IndexSummary, String> {
    let canonical = crate::paths::canonical(source_dir)
        .map_err(|e| format!("Cannot open {}: {e}", source_dir.display()))?;
    if !canonical.is_dir() {
        return Err(format!("{} is not a directory.", canonical.display()));
    }
    let default_name = canonical
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace");
    let slug = normalize_index_name(name.unwrap_or(default_name))?;

    let mut chunks = Vec::new();
    let mut files_count = 0usize;

    let mut walker = WalkBuilder::new(&canonical);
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
                    | "dist"
                    | "build"
                    | ".turnq"
            )
        });

    for entry in walker.build().flatten() {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        let Some(kind) = classify_extension(path) else {
            continue;
        };
        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.len() == 0 || (kind != "pdf" && meta.len() > MAX_FILE_BYTES) {
            continue;
        }
        let rel = path
            .strip_prefix(&canonical)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");

        let text = if kind == "pdf" {
            match extract_pdf_text(path) {
                Some(t) => t,
                None => continue,
            }
        } else {
            match fs::read_to_string(path) {
                Ok(t) => t,
                Err(_) => continue,
            }
        };

        files_count += 1;
        match kind {
            "code" => chunks.extend(chunk_code(&rel, &text)),
            "doc" | "pdf" => chunks.extend(chunk_markdown(&rel, &text)),
            _ => {
                let lines: Vec<&str> = text.lines().collect();
                let label = path.file_name().and_then(|s| s.to_str()).unwrap_or(&rel);
                chunks.extend(chunk_fixed(&rel, "config", label, &lines));
            }
        }
    }

    let git_chunks = if include_git {
        collect_git_commits(&canonical, 80)
    } else {
        Vec::new()
    };
    let commits_count = git_chunks.len();
    chunks.extend(git_chunks);

    let index = FoundryIndex {
        schema_version: FOUNDRY_SCHEMA_VERSION,
        name: slug.clone(),
        source_path: canonical.display().to_string(),
        indexed_at_unix: now_unix(),
        files_count,
        commits_count,
        chunks,
    };
    let dest = index_path(&slug)?;
    write_json_atomic(&dest, &index)?;
    let size_bytes = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
    Ok(IndexSummary {
        name: index.name,
        source_path: index.source_path,
        indexed_at_unix: index.indexed_at_unix,
        files_count: index.files_count,
        commits_count: index.commits_count,
        chunks_count: index.chunks.len(),
        size_bytes,
    })
}

pub fn load_index(name: &str) -> Result<FoundryIndex, String> {
    let path = index_path(name)?;
    let raw = fs::read_to_string(&path).map_err(|_| {
        format!(
            "Foundry index {name:?} not found. Run `turnq foundry index` or `turnq foundry list`."
        )
    })?;
    serde_json::from_str(&raw).map_err(|e| {
        format!("Foundry index {name:?} is corrupted ({e}). Re-run `turnq foundry index`.")
    })
}

pub fn list_indexes() -> Result<Vec<IndexSummary>, String> {
    let dir = indexes_dir()?;
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let entries =
        fs::read_dir(&dir).map_err(|e| format!("Failed reading {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(idx) = serde_json::from_str::<FoundryIndex>(&raw) {
                out.push(IndexSummary {
                    name: idx.name,
                    source_path: idx.source_path,
                    indexed_at_unix: idx.indexed_at_unix,
                    files_count: idx.files_count,
                    commits_count: idx.commits_count,
                    chunks_count: idx.chunks.len(),
                    size_bytes,
                });
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub fn remove_index(name: &str) -> Result<bool, String> {
    let path = index_path(name)?;
    if !path.is_file() {
        return Ok(false);
    }
    fs::remove_file(&path).map_err(|e| format!("Failed removing {}: {e}", path.display()))?;
    Ok(true)
}

/// Tokenizes identifiers and prose into lowercase terms, splitting snake_case and camelCase
/// so both exact identifiers (`MemoryBackend`) and parts (`memory`, `backend`) match cleanly.
fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let flush = |word: &str, acc: &mut Vec<String>| {
        if word.len() < 2 {
            return;
        }
        let lower = word.to_ascii_lowercase();
        if !is_stopword(&lower) {
            acc.push(lower.clone());
        }
        // Split snake_case and camelCase sub-tokens
        if word.contains('_') {
            for part in word.split('_') {
                if part.len() >= 2 {
                    let pl = part.to_ascii_lowercase();
                    if pl != lower && !is_stopword(&pl) {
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
                        if sl != lower && !is_stopword(&sl) {
                            acc.push(sl);
                        }
                    }
                    seg.clear();
                }
                seg.push(ch);
            }
            if seg.len() >= 2 {
                let sl = seg.to_ascii_lowercase();
                if sl != lower && !is_stopword(&sl) {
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

pub fn search_index(idx: &FoundryIndex, query: &str, top_k: usize) -> Vec<SearchHit> {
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

    // Precompute term frequencies for query terms only (fast linear scan, zero persistent inverted index bloat)
    let n_docs = idx.chunks.len() as f64;
    let mut df: HashMap<&str, usize> = HashMap::new();
    let mut doc_tf: Vec<(usize, HashMap<&str, f64>)> = Vec::with_capacity(idx.chunks.len());
    let mut total_len = 0usize;

    for chunk in &idx.chunks {
        let mut tf: HashMap<&str, f64> = HashMap::new();
        let sym_toks = tokenize(&chunk.symbol);
        let path_toks = tokenize(&chunk.path);
        let body_toks = tokenize(&chunk.content);
        let doc_len = sym_toks.len() + path_toks.len() + body_toks.len();
        total_len += doc_len;

        let mut matched_here: HashSet<&str> = HashSet::new();
        for (toks, weight) in [(&sym_toks, 3.5), (&path_toks, 2.5), (&body_toks, 1.0)] {
            for t in toks {
                if let Some(&qt) = q_set.get(t.as_str()) {
                    *tf.entry(qt).or_insert(0.0) += weight;
                    matched_here.insert(qt);
                }
            }
        }
        for t in matched_here {
            *df.entry(t).or_insert(0) += 1;
        }
        doc_tf.push((doc_len.max(1), tf));
    }

    let avg_dl = (total_len as f64 / n_docs).max(1.0);
    let k1 = 1.5_f64;
    let b = 0.75_f64;
    let is_doc_pack = idx.source_path.starts_with("doc-pack://");
    let wants_tests = if is_doc_pack {
        false
    } else {
        query_mentions_tests(query)
    };
    let mentioned_files = if is_doc_pack {
        Vec::new()
    } else {
        extract_mentioned_files(query)
    };

    let mut scored: Vec<(usize, f64, usize)> = Vec::new();
    for (i, (dl, tf)) in doc_tf.iter().enumerate() {
        if tf.is_empty() {
            continue;
        }
        let dl_f = *dl as f64;
        let mut score = 0.0_f64;
        for (term, freq) in tf {
            let doc_freq = *df.get(term).unwrap_or(&1) as f64;
            let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
            let denom = freq + k1 * (1.0 - b + b * (dl_f / avg_dl));
            score += idf * (freq * (k1 + 1.0) / denom);
        }
        if !is_doc_pack {
            let ch = &idx.chunks[i];
            score *= code_aware_score_multiplier(&ch.path, &ch.kind, wants_tests, &mentioned_files);
        }
        if score > 0.0 {
            scored.push((i, score, tf.len()));
        }
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut hits = Vec::new();
    let mut seen_loc: BTreeSet<(&str, usize, &str)> = BTreeSet::new();
    for (i, score, matched_terms) in scored {
        let ch = &idx.chunks[i];
        let dedup_sym = if ch.start_line == 0 {
            ch.symbol.as_str()
        } else {
            ""
        };
        if !seen_loc.insert((ch.path.as_str(), ch.start_line, dedup_sym)) {
            continue;
        }
        hits.push(SearchHit {
            index: idx.name.clone(),
            path: ch.path.clone(),
            kind: ch.kind.clone(),
            symbol: ch.symbol.clone(),
            start_line: ch.start_line,
            end_line: ch.end_line,
            score: (score * 1000.0).round() / 1000.0,
            matched_terms,
            content: ch.content.clone(),
        });
        if hits.len() >= top_k {
            break;
        }
    }
    hits
}

pub fn search_many(
    index_names: &[String],
    query: &str,
    top_k: usize,
) -> Result<Vec<SearchHit>, String> {
    let names: Vec<String> = if index_names.is_empty() {
        list_indexes()?.into_iter().map(|s| s.name).collect()
    } else {
        index_names.to_vec()
    };
    let mut all = Vec::new();
    for name in &names {
        if let Ok(idx) = load_index(name) {
            all.extend(search_index(&idx, query, top_k));
        } else if let Some(pack_idx) = crate::foundry_packs::load_pack_as_index(name) {
            all.extend(search_index(&pack_idx, query, top_k));
        }
    }
    all.sort_by(|a, b| b.score.total_cmp(&a.score));
    all.truncate(top_k);
    Ok(all)
}

pub fn format_context_pack(hits: &[SearchHit], max_chars: usize) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let mut out = String::from("[Foundry Context Pack — retrieved from local TurnQ Foundry index]");
    for h in hits {
        let loc = if h.start_line > 0 {
            format!("{}:{}-{}", h.path, h.start_line, h.end_line)
        } else {
            h.path.clone()
        };
        let block = format!(
            "\n--- [{}] {} ({} {}) ---\n{}\n",
            h.index,
            loc,
            h.kind,
            h.symbol,
            h.content.trim()
        );
        if out.len() + block.len() > max_chars {
            let rem = max_chars.saturating_sub(out.len()).saturating_sub(24);
            if rem > 200 {
                out.push_str(&truncate_chars(&block, rem));
                out.push_str("\n... [truncated]\n");
            }
            break;
        }
        out.push_str(&block);
    }
    out
}

// ---------------------------------------------------------------------------
// Session / Agent Integration Helpers
// ---------------------------------------------------------------------------

/// Resolves which local Foundry indexes should be active for a workspace.
/// Explicit profile/session names win; otherwise auto-matches any index whose source_path
/// equals or contains the current workspace directory.
pub(crate) fn resolve_active_indexes(workspace: &Path, configured: &[String]) -> Vec<String> {
    if !configured.is_empty() {
        return configured
            .iter()
            .filter(|n| index_path(n).map(|p| p.is_file()).unwrap_or(false))
            .cloned()
            .collect();
    }
    let Ok(cwd) = crate::paths::canonical(workspace) else {
        return Vec::new();
    };
    let Ok(all) = list_indexes() else {
        return Vec::new();
    };
    all.into_iter()
        .filter(|item| {
            let src = Path::new(&item.source_path);
            cwd == src || cwd.starts_with(src)
        })
        .map(|item| item.name)
        .collect()
}

pub(crate) fn prefetch_context_pack(
    query: &str,
    active_indexes: &[String],
    active_doc_packs: &[String],
) -> Option<String> {
    if query.trim().is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    if !active_indexes.is_empty() {
        if let Ok(hits) = search_many(active_indexes, query, 5) {
            let pack = format_context_pack(&hits, DEFAULT_CONTEXT_PACK_CHARS);
            if !pack.is_empty() {
                parts.push(pack);
            }
        }
    }
    if !active_doc_packs.is_empty() {
        if let Some(doc_pack) = crate::foundry_packs::prefetch_doc_pack(query, active_doc_packs) {
            parts.push(doc_pack);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

pub(crate) fn tool_definition(active_indexes: &[String]) -> Value {
    let scope = if active_indexes.is_empty() {
        "any local Foundry index".to_owned()
    } else {
        format!("active Foundry indexes: {}", active_indexes.join(", "))
    };
    json!({
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": format!(
                "Search local TurnQ Foundry RAG indexes ({scope}) for code symbols, documentation sections, configuration schemas, or recent commits. Fast BM25 retrieval with 0 GPU overhead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, symbol names, CLI flags, or concept to look up."
                    },
                    "index": {
                        "type": "string",
                        "description": "Optional specific Foundry index name to restrict the search."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "Maximum number of chunks to return (default 5)."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }
    })
}

pub(crate) fn execute_tool(args: &Value, active_indexes: &[String]) -> Result<Value, String> {
    let query = args["query"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "foundry_search requires a non-empty `query` string.".to_owned())?;
    let top_k = args["top_k"]
        .as_u64()
        .map(|n| n.clamp(1, 10) as usize)
        .unwrap_or(5);
    let target_indexes: Vec<String> = if let Some(one) = args["index"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        vec![one.to_owned()]
    } else {
        active_indexes.to_vec()
    };
    let hits = search_many(&target_indexes, query, top_k)?;
    let formatted = format_context_pack(&hits, DEFAULT_TOOL_OUTPUT_CHARS);
    Ok(json!({
        "query": query,
        "indexes_searched": target_indexes,
        "count": hits.len(),
        "context": if formatted.is_empty() { "(no matching chunks found)".to_owned() } else { formatted },
        "hits": hits.iter().map(|h| json!({
            "index": h.index,
            "path": h.path,
            "kind": h.kind,
            "symbol": h.symbol,
            "start_line": h.start_line,
            "end_line": h.end_line,
            "score": h.score,
            "matched_terms": h.matched_terms,
        })).collect::<Vec<_>>(),
    }))
}

pub(crate) fn guidance(active_indexes: &[String]) -> String {
    let names = if active_indexes.is_empty() {
        "local Foundry indexes".to_owned()
    } else {
        active_indexes.join(", ")
    };
    format!(
        "## TurnQ Foundry Index (RAG)\n\
         Local Foundry RAG is active for this session ({names}).\n\
         - Each user turn may include a `[Foundry Context Pack]` retrieved from the indexed repository or documents; ground your answers in exact symbols, flags, and file paths from those chunks.\n\
         - Call `{TOOL_NAME}` whenever you need more architecture context, private APIs, docs, or commit history before reading or editing files."
    )
}

// ---------------------------------------------------------------------------
// CLI (`turnq foundry ...`)
// ---------------------------------------------------------------------------

pub(crate) fn help_text() -> &'static str {
    "TurnQ Foundry — local BM25 RAG indexer, curated Doc Packs, and hardware-aware knowledge compiler

Usage:
  turnq foundry status [--json]
  turnq foundry packs [--json]
  turnq foundry packs search <QUERY> [--pack NAME] [--top-k N] [--json]
  turnq foundry install [--json]
  turnq foundry uninstall [--purge]
  turnq foundry index [PATH] [--name NAME] [--no-git] [--json]
  turnq foundry search <QUERY> [--index NAME] [--top-k N] [--json]
  turnq foundry list [--json]
  turnq foundry remove <NAME>

Notes:
  - Built-in JS/TS Doc Packs (`turnq foundry packs`) run locally with 0 GPU and auto-activate from package.json.
  - Custom repository indexing (`index`, `list`, `search`, `remove`) requires Foundry access (`turnq login`).
  - Use `/foundry on|off|index|use|status` inside `turnq` chat to attach indexes to a live session.
"
}

pub(crate) fn render_status(st: &FoundryStatus) -> String {
    let mut out = String::new();
    out.push_str("TurnQ Foundry\n");
    out.push_str(&format!(
        "  Access:     {} ({})\n",
        if st.has_access { "granted" } else { "locked" },
        st.access_detail
    ));
    out.push_str(&format!(
        "  Installed:  {}\n",
        if st.installed {
            "yes"
        } else {
            "no (run `turnq foundry install`)"
        }
    ));
    out.push_str(&format!("  Directory:  {}\n", st.foundry_dir));
    out.push_str(&format!(
        "  Host RAM:   {}\n",
        st.hardware
            .host_ram_gib
            .map(|g| format!("{g} GiB"))
            .unwrap_or_else(|| "unknown".to_owned())
    ));
    out.push_str(&format!(
        "  CUDA GPU:   {}\n",
        st.hardware
            .cuda_vram_gib
            .map(|g| format!("{g} GiB VRAM"))
            .unwrap_or_else(|| "none detected".to_owned())
    ));
    out.push_str("  Modes:\n");
    out.push_str("    - Foundry Index (RAG): available locally (0 GPU)\n");
    out.push_str(&format!(
        "    - Foundry Adapter (LoRA): {} — {}\n",
        if st.hardware.lora_local_supported {
            "available (experimental)"
        } else {
            "unavailable locally"
        },
        st.hardware.lora_reason
    ));
    out.push_str(&format!("\n  {}\n", st.hardware.disclaimer));
    if st.indexes.is_empty() {
        out.push_str(
            "\nIndexes: none yet (run `turnq foundry index` inside a repo or docs folder).\n",
        );
    } else {
        out.push_str(&format!("\nIndexes ({}):\n", st.indexes.len()));
        for idx in &st.indexes {
            out.push_str(&format!(
                "  - {:<20} {} files · {} chunks · {} commits · {:.1} KiB · {}\n",
                idx.name,
                idx.files_count,
                idx.chunks_count,
                idx.commits_count,
                idx.size_bytes as f64 / 1024.0,
                idx.source_path
            ));
        }
    }
    out
}

pub(crate) fn run_cli(raw: &[&str]) -> Result<(), CliError> {
    if raw.is_empty() || matches!(raw[0], "-h" | "--help" | "help") {
        print!("{}", help_text());
        return Ok(());
    }
    let sub = raw[0];
    let rest: Vec<String> = raw[1..].iter().map(|s| (*s).to_owned()).collect();
    if rest.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", help_text());
        return Ok(());
    }
    let as_json = rest.iter().any(|a| a == "--json");

    match sub {
        "status" => {
            let st = status();
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&st)
                        .map_err(|e| CliError::runtime(e.to_string()))?
                );
            } else {
                print!("{}", render_status(&st));
            }
            Ok(())
        }
        "packs" => run_packs_cli(&rest, as_json),
        "install" => {
            let (manifest, hw, account) = install().map_err(CliError::runtime)?;
            if as_json {
                let out = json!({
                    "status": "installed",
                    "manifest": manifest,
                    "hardware": hw,
                    "email": account.email,
                    "org_slug": account.org_slug,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out)
                        .map_err(|e| CliError::runtime(e.to_string()))?
                );
            } else {
                println!(
                    "Installed TurnQ Foundry for {}.",
                    account
                        .email
                        .as_deref()
                        .or(account.org_slug.as_deref())
                        .unwrap_or("your account")
                );
                println!("  Modes enabled: {}", manifest.modes_available.join(", "));
                println!("  LoRA check:    {}", hw.lora_reason);
                println!("\n{}\n", hw.disclaimer);
                println!(
                    "Next step: run `turnq foundry index` inside a repository or docs folder."
                );
            }
            Ok(())
        }
        "uninstall" => {
            let purge = rest.iter().any(|a| a == "--purge");
            let removed = uninstall(purge).map_err(CliError::runtime)?;
            if as_json {
                println!(
                    "{}",
                    json!({"uninstalled": removed, "purged_indexes": purge})
                );
            } else if removed {
                println!(
                    "Uninstalled TurnQ Foundry{}.",
                    if purge {
                        " and purged local indexes"
                    } else {
                        ""
                    }
                );
            } else {
                println!("TurnQ Foundry was not installed.");
            }
            Ok(())
        }
        "index" => {
            require_installed_and_entitled().map_err(CliError::runtime)?;
            let mut path_arg: Option<String> = None;
            let mut name_arg: Option<String> = None;
            let mut include_git = true;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--json" => {}
                    "--no-git" => include_git = false,
                    "--name" => {
                        i += 1;
                        name_arg = Some(
                            rest.get(i)
                                .ok_or_else(|| CliError::usage("--name requires a value."))?
                                .clone(),
                        );
                    }
                    flag if flag.starts_with('-') => {
                        return Err(CliError::usage(format!(
                            "Unknown option {flag:?} for `turnq foundry index`."
                        )));
                    }
                    pos => {
                        if path_arg.is_some() {
                            return Err(CliError::usage("Pass at most one directory path."));
                        }
                        path_arg = Some(pos.to_owned());
                    }
                }
                i += 1;
            }
            let target = match path_arg {
                Some(p) => PathBuf::from(p),
                None => env::current_dir().map_err(|e| CliError::runtime(e.to_string()))?,
            };
            let summary = build_index(&target, name_arg.as_deref(), include_git)
                .map_err(CliError::runtime)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary)
                        .map_err(|e| CliError::runtime(e.to_string()))?
                );
            } else {
                println!(
                    "Indexed `{}`: {} files, {} chunks, {} commits ({:.1} KiB).",
                    summary.name,
                    summary.files_count,
                    summary.chunks_count,
                    summary.commits_count,
                    summary.size_bytes as f64 / 1024.0
                );
            }
            Ok(())
        }
        "list" => {
            require_installed_and_entitled().map_err(CliError::runtime)?;
            let items = list_indexes().map_err(CliError::runtime)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&items)
                        .map_err(|e| CliError::runtime(e.to_string()))?
                );
            } else if items.is_empty() {
                println!("No Foundry indexes yet. Run `turnq foundry index` inside a repo or docs folder.");
            } else {
                for idx in &items {
                    println!(
                        "{:<20} {:>4} files  {:>5} chunks  {:>3} commits  {:>7.1} KiB  {}",
                        idx.name,
                        idx.files_count,
                        idx.chunks_count,
                        idx.commits_count,
                        idx.size_bytes as f64 / 1024.0,
                        idx.source_path
                    );
                }
            }
            Ok(())
        }
        "search" => {
            require_installed_and_entitled().map_err(CliError::runtime)?;
            let mut index_name: Option<String> = None;
            let mut top_k = 5usize;
            let mut query_parts: Vec<String> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--json" => {}
                    "--index" => {
                        i += 1;
                        index_name = Some(
                            rest.get(i)
                                .ok_or_else(|| CliError::usage("--index requires a value."))?
                                .clone(),
                        );
                    }
                    "--top-k" => {
                        i += 1;
                        let val = rest
                            .get(i)
                            .ok_or_else(|| CliError::usage("--top-k requires a number."))?;
                        top_k = val
                            .parse::<usize>()
                            .map_err(|_| CliError::usage("--top-k must be a positive integer."))?
                            .clamp(1, 20);
                    }
                    flag if flag.starts_with('-') => {
                        return Err(CliError::usage(format!(
                            "Unknown option {flag:?} for `turnq foundry search`."
                        )));
                    }
                    part => query_parts.push(part.to_owned()),
                }
                i += 1;
            }
            let query = query_parts.join(" ");
            if query.trim().is_empty() {
                return Err(CliError::usage(
                    "Use `turnq foundry search <QUERY> [--index NAME] [--top-k N]`.",
                ));
            }
            let scope: Vec<String> = index_name.into_iter().collect();
            let hits = search_many(&scope, &query, top_k).map_err(CliError::runtime)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hits)
                        .map_err(|e| CliError::runtime(e.to_string()))?
                );
            } else if hits.is_empty() {
                println!("No matches found for {query:?}.");
            } else {
                println!("{}", format_context_pack(&hits, DEFAULT_TOOL_OUTPUT_CHARS));
            }
            Ok(())
        }
        "remove" | "rm" => {
            require_installed_and_entitled().map_err(CliError::runtime)?;
            let name = rest
                .iter()
                .find(|a| !a.starts_with('-'))
                .ok_or_else(|| CliError::usage("Use `turnq foundry remove <NAME>`."))?;
            let removed = remove_index(name).map_err(CliError::runtime)?;
            if as_json {
                println!("{}", json!({"name": name, "removed": removed}));
            } else if removed {
                println!("Removed Foundry index `{name}`.");
            } else {
                println!("Foundry index `{name}` was not found.");
            }
            Ok(())
        }
        other => Err(CliError::usage(format!(
            "Unknown foundry subcommand {other:?}. Use `turnq foundry --help`."
        ))),
    }
}

fn run_packs_cli(rest: &[String], as_json: bool) -> Result<(), CliError> {
    if rest.first().map(String::as_str) == Some("search") {
        let mut pack_name: Option<String> = None;
        let mut top_k = 5usize;
        let mut query_parts: Vec<String> = Vec::new();
        let mut i = 1;
        while i < rest.len() {
            match rest[i].as_str() {
                "--json" => {}
                "--pack" | "--index" => {
                    i += 1;
                    pack_name = Some(
                        rest.get(i)
                            .ok_or_else(|| CliError::usage("--pack requires a value."))?
                            .clone(),
                    );
                }
                "--top-k" => {
                    i += 1;
                    let val = rest
                        .get(i)
                        .ok_or_else(|| CliError::usage("--top-k requires a number."))?;
                    top_k = val
                        .parse::<usize>()
                        .map_err(|_| CliError::usage("--top-k must be a positive integer."))?
                        .clamp(1, 20);
                }
                flag if flag.starts_with('-') => {
                    return Err(CliError::usage(format!(
                        "Unknown option {flag:?} for `turnq foundry packs search`."
                    )));
                }
                part => query_parts.push(part.to_owned()),
            }
            i += 1;
        }
        let query = query_parts.join(" ");
        if query.trim().is_empty() {
            return Err(CliError::usage(
                "Use `turnq foundry packs search <QUERY> [--pack NAME] [--top-k N] [--json]`.",
            ));
        }
        let scope: Vec<String> = pack_name.into_iter().collect();
        let hits = crate::foundry_packs::search_packs(&scope, &query, top_k);
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&hits)
                    .map_err(|e| CliError::runtime(e.to_string()))?
            );
        } else if hits.is_empty() {
            println!("No Doc Pack matches found for {query:?}.");
        } else {
            println!("{}", format_context_pack(&hits, DEFAULT_TOOL_OUTPUT_CHARS));
        }
        return Ok(());
    }

    for arg in rest {
        if arg != "--json" && arg != "list" {
            return Err(CliError::usage(format!(
                "Unknown option or subcommand {arg:?} for `turnq foundry packs`."
            )));
        }
    }
    let packs = crate::foundry_packs::list_pack_summaries();
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&packs).map_err(|e| CliError::runtime(e.to_string()))?
        );
    } else {
        println!("Foundry Doc Packs ({} available, 0 GPU):", packs.len());
        if packs.is_empty() {
            println!(
                "  No local packs installed. Doc packs are distributed as Ed25519-signed registry releases\n  (pulled with `turnq pull <model>`, or on demand via `turnq pack sync` / `turnq pack pull <slug>`)."
            );
        }
        for p in &packs {
            let triggers = if !p.packages.is_empty() {
                p.packages.join(", ")
            } else {
                p.files.join(", ")
            };
            let eco = if p.ecosystem.is_empty() {
                "any"
            } else {
                p.ecosystem.as_str()
            };
            let range = p
                .semver_range
                .as_deref()
                .map(|r| format!(" ({r})"))
                .unwrap_or_default();
            let lora = p
                .recommended_lora
                .as_ref()
                .map(|l| format!("  lora: {}", l.spec()))
                .unwrap_or_default();
            println!(
                "  - {:<14} {:<30} {:>2} cards  [{}/{}]  packages: {}{}{}",
                p.name, p.title, p.cards_count, p.source, eco, triggers, range, lora
            );
        }
    }
    Ok(())
}

/// Summary line for `/foundry status` and `/status` in the interactive TUI.
pub(crate) fn session_status_line(enabled: bool, active_indexes: &[String]) -> String {
    if !enabled {
        return "off (/foundry on to enable)".to_owned();
    }
    if active_indexes.is_empty() {
        return "on (no index matched — run /foundry index)".to_owned();
    }
    format!("on ({})", active_indexes.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_probe_disables_local_lora_on_32gb_laptop_and_enables_on_48gb_cuda() {
        let laptop = hardware_capabilities_from(Some(32), None);
        assert!(laptop.rag_supported);
        assert!(!laptop.lora_local_supported);
        assert!(laptop.lora_reason.contains("48 GiB CUDA VRAM"));

        let gpu_box = hardware_capabilities_from(Some(64), Some(96));
        assert!(gpu_box.rag_supported);
        assert!(gpu_box.lora_local_supported);
    }

    #[test]
    fn tokenize_splits_snake_and_camel_identifiers() {
        let toks = tokenize("MemoryBackend qwen4_cache_ram_mib");
        assert!(toks.contains(&"memorybackend".to_owned()));
        assert!(toks.contains(&"memory".to_owned()));
        assert!(toks.contains(&"backend".to_owned()));
        assert!(toks.contains(&"qwen4_cache_ram_mib".to_owned()));
        assert!(toks.contains(&"cache".to_owned()));
    }

    #[test]
    fn build_and_search_local_index_retrieves_exact_symbol_and_doc() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = env::temp_dir().join(format!("turnq-foundry-test-{}", u64::from_ne_bytes(rand)));
        let repo = root.join("sample_repo");
        fs::create_dir_all(&repo).unwrap();
        fs::write(
            repo.join("store.py"),
            "class MemoryBackend:\n    def select(self, table, eq_filter):\n        return [table, eq_filter]\n",
        )
        .unwrap();
        fs::write(
            repo.join("README.md"),
            "# Hardware Setup\n\nUse --reasoning-budget 1024 and --ple engram.gguf on 32 GB Macs.\n",
        )
        .unwrap();

        let prev = env::var_os("TURNQ_FOUNDRY_DIR");
        env::set_var("TURNQ_FOUNDRY_DIR", root.join("foundry_state"));
        let summary = build_index(&repo, Some("sample"), false).unwrap();
        assert_eq!(summary.files_count, 2);
        assert!(summary.chunks_count >= 2);

        let idx = load_index("sample").unwrap();
        let hits = search_index(&idx, "MemoryBackend select", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].path, "store.py");
        assert_eq!(hits[0].symbol, "MemoryBackend.select");

        let doc_hits = search_index(&idx, "reasoning budget ple engram", 3);
        assert!(!doc_hits.is_empty());
        assert_eq!(doc_hits[0].path, "README.md");

        match prev {
            Some(v) => env::set_var("TURNQ_FOUNDRY_DIR", v),
            None => env::remove_var("TURNQ_FOUNDRY_DIR"),
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn chunk_code_propagates_enclosing_class_and_impl_symbols() {
        let py = "class RunPodClient:\n    def __init__(self, key):\n        self.key = key\n\n    def pods(self):\n        return []\n\ndef top_helper():\n    return 1\n";
        let py_chunks = chunk_code("lab_infra.py", py);
        let syms: Vec<&str> = py_chunks.iter().map(|c| c.symbol.as_str()).collect();
        assert!(syms.contains(&"RunPodClient"), "{syms:?}");
        assert!(syms.contains(&"RunPodClient.pods"), "{syms:?}");
        assert!(syms.contains(&"top_helper"), "{syms:?}");
        assert!(!syms.contains(&"RunPodClient.top_helper"), "{syms:?}");

        let rs = "impl<T> Display for RingBuf<T> {\n    pub fn flush(&self) -> usize {\n        0\n    }\n}\n\npub fn free_fn() {}\n";
        let rs_chunks = chunk_code("src/ring.rs", rs);
        let rs_syms: Vec<&str> = rs_chunks.iter().map(|c| c.symbol.as_str()).collect();
        assert!(rs_syms.contains(&"RingBuf"), "{rs_syms:?}");
        assert!(rs_syms.contains(&"RingBuf::flush"), "{rs_syms:?}");
        assert!(rs_syms.contains(&"free_fn"), "{rs_syms:?}");
    }

    #[test]
    fn code_aware_bm25_demotes_tests_and_boosts_mentioned_files_without_affecting_doc_packs() {
        let idx = FoundryIndex {
            schema_version: FOUNDRY_SCHEMA_VERSION,
            name: "repo".to_owned(),
            source_path: "/tmp/repo".to_owned(),
            indexed_at_unix: 0,
            files_count: 3,
            commits_count: 0,
            chunks: vec![
                Chunk {
                    path: "test_lab_infra.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "test_runpod_pods".to_owned(),
                    start_line: 1,
                    end_line: 10,
                    content: "def test_runpod_pods():\n    assert RunPodClient.pods() == []\n"
                        .to_owned(),
                },
                Chunk {
                    path: "lab_infra.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "RunPodClient.pods".to_owned(),
                    start_line: 40,
                    end_line: 55,
                    content: "    def pods(self):\n        return self._get('/pods')\n".to_owned(),
                },
                Chunk {
                    path: "lab_hf.py".to_owned(),
                    kind: "header".to_owned(),
                    symbol: "lab_hf.py:header".to_owned(),
                    start_line: 1,
                    end_line: 20,
                    content: "DEFAULT_ORG = 'MoxxyLabsAI'\nDEFAULT_REPOS = ['kern-loop-runs']\n"
                        .to_owned(),
                },
            ],
        };

        // Non-test query demotes test_lab_infra.py and boosts mentioned lab_infra.py.
        let hits = search_index(&idx, "In lab_infra.py what lists pods", 3);
        assert_eq!(hits[0].path, "lab_infra.py");
        assert_eq!(hits[0].symbol, "RunPodClient.pods");

        // Explicit test query does not demote test files.
        assert!(query_mentions_tests(
            "how do pytest unit tests cover lab_infra"
        ));
        assert!(!query_mentions_tests("In lab_infra.py what lists pods"));

        // Mentioned filename + header boost surfaces module constants in header chunk.
        let hf_hits = search_index(&idx, "In lab_hf.py what are default org and repos", 3);
        assert_eq!(hf_hits[0].path, "lab_hf.py");
        assert_eq!(hf_hits[0].kind, "header");

        // Doc packs (source_path = doc-pack://...) bypass code-aware multipliers completely.
        let doc_chunk = Chunk {
            path: "packs/test_vitest.py".to_owned(),
            kind: "doc".to_owned(),
            symbol: "vi.mock".to_owned(),
            start_line: 0,
            end_line: 0,
            content: "Use vi.mock for module mocking.".to_owned(),
        };
        let doc_pack_idx = FoundryIndex {
            schema_version: 1,
            name: "vitest".to_owned(),
            source_path: "doc-pack://vitest@3".to_owned(),
            indexed_at_unix: 0,
            files_count: 1,
            commits_count: 0,
            chunks: vec![doc_chunk.clone()],
        };
        let repo_idx = FoundryIndex {
            source_path: "/tmp/repo".to_owned(),
            chunks: vec![doc_chunk],
            ..doc_pack_idx.clone()
        };
        let pack_hits = search_index(&doc_pack_idx, "vi.mock", 1);
        let repo_hits = search_index(&repo_idx, "vi.mock", 1);
        assert_eq!(pack_hits.len(), 1);
        assert_eq!(repo_hits.len(), 1);
        // Repo index applies 0.45x test-path demotion on code test files; doc pack keeps unscaled BM25 score.
        assert!((repo_hits[0].score / pack_hits[0].score - TEST_PATH_PENALTY).abs() < 0.01);
    }

    #[test]
    fn is_test_path_excludes_docs_specs_and_prod_test_names_and_catches_real_tests() {
        // Non-code docs, specs, configs, and production modules must NOT be penalized.
        for non_test in [
            "spec/retries.md",
            "specs/001/spec.md",
            "docs/specs/api.md",
            "api.spec.yaml",
            "openapi.spec.json",
            "tsconfig.spec.json",
            "docs/test-plan.md",
            "src/ab_test.py",
            "packages/test/src/runner.ts",
            "src/cargo/ops/cargo_test.rs",
            "cmd/test/main.go",
            "load-test.ts",
            "src/test_utils.py",
            "src/test-helpers.ts",
            "crates/searcher/src/testutil.rs",
        ] {
            assert!(
                !is_test_path(non_test),
                "should not classify as test path: {non_test}"
            );
        }

        // Real test files across languages MUST be classified as tests.
        for real_test in [
            "test_lab_infra.py",
            "polls/tests.py",
            "conftest.py",
            "FooTest.java",
            "FooTests.cs",
            "e2e/login.ts",
            "__mocks__/fs.js",
            "App.Tests/Auth.cs",
            "spec/models/user_spec.rb",
            "foo_test.go",
            "src/auth.test.ts",
            "tests/integration.rs",
        ] {
            assert!(
                is_test_path(real_test),
                "should classify as test path: {real_test}"
            );
        }
    }

    #[test]
    fn mentioned_files_handle_punctuation_paths_special_names_and_never_penalize() {
        // Trailing period, backticks + period, Windows path, Next.js/Svelte/non-ASCII names.
        let m1 = extract_mentioned_files("Explain the backoff delay in retry.ts.");
        assert!(m1.iter().any(|m| m.pattern == "retry.ts" && !m.has_dir));

        let m2 = extract_mentioned_files("See `retry.ts`. Also C:\\repo\\src\\client.py:42");
        assert!(m2.iter().any(|m| m.pattern == "retry.ts"));
        assert!(m2
            .iter()
            .any(|m| m.pattern == "c:/repo/src/client.py" && m.has_dir && m.is_abs));
        assert!(mentioned_file_matches("src/client.py", &m2[1]));
        assert!(!mentioned_file_matches("other/client.py", &m2[1]));

        let m3 = extract_mentioned_files("Check [slug].tsx posts.$id.tsx +page.svelte café.ts");
        let pats: Vec<&str> = m3.iter().map(|m| m.pattern.as_str()).collect();
        assert!(pats.contains(&"[slug].tsx"), "{pats:?}");
        assert!(pats.contains(&"posts.$id.tsx"), "{pats:?}");
        assert!(pats.contains(&"+page.svelte"), "{pats:?}");
        assert!(pats.contains(&"café.ts"), "{pats:?}");

        // Method calls and prose framework proper nouns are ignored.
        let m_noise = extract_mentioned_files("Use Node.js and Next.js and call res.json() here.");
        assert!(m_noise.is_empty(), "{m_noise:?}");

        // Mentioned test files are boosted (1.85x), NEVER penalized (0.45x).
        for (q, p) in [
            ("what fixtures does conftest.py define", "conftest.py"),
            ("LoginTest.java throws NPE", "src/LoginTest.java"),
            ("foo_spec.rb fails", "spec/foo_spec.rb"),
        ] {
            let mf = extract_mentioned_files(q);
            let mult = code_aware_score_multiplier(p, "symbol", false, &mf);
            assert!(
                (mult - MENTIONED_FILE_BOOST).abs() < 1e-6,
                "expected {MENTIONED_FILE_BOOST} for {p} in {q:?}, got {mult}"
            );
        }

        // Expanded test-query signals.
        for q in [
            "TestLogin fails",
            "rspec fails",
            "the e2e suite times out",
            "cypress run hangs",
            "playwright flaky",
        ] {
            assert!(query_mentions_tests(q), "expected test query: {q:?}");
        }
    }

    #[test]
    fn path_suffix_matching_does_not_boost_unrelated_files_with_same_basename() {
        let mf = extract_mentioned_files(
            "in app/dashboard/page.tsx where is the revenue chart rendered",
        );
        assert!(
            (code_aware_score_multiplier("app/dashboard/page.tsx", "symbol", false, &mf)
                - MENTIONED_FILE_BOOST)
                .abs()
                < 1e-6
        );
        assert!(
            (code_aware_score_multiplier("app/billing/page.tsx", "symbol", false, &mf) - 1.0).abs()
                < 1e-6
        );
        assert!(
            (code_aware_score_multiplier("app/page.tsx", "symbol", false, &mf) - 1.0).abs() < 1e-6
        );

        let idx = FoundryIndex {
            schema_version: FOUNDRY_SCHEMA_VERSION,
            name: "webapp".to_owned(),
            source_path: "/tmp/webapp".to_owned(),
            indexed_at_unix: 0,
            files_count: 3,
            commits_count: 0,
            chunks: vec![
                Chunk {
                    path: "app/dashboard/page.tsx".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "DashboardPage".to_owned(),
                    start_line: 1,
                    end_line: 20,
                    content: "export default function DashboardPage() { return <RevenueChart />; }"
                        .to_owned(),
                },
                Chunk {
                    path: "app/billing/page.tsx".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "BillingPage".to_owned(),
                    start_line: 1,
                    end_line: 20,
                    content: "export default function BillingPage() { return <BillingTable />; }"
                        .to_owned(),
                },
                Chunk {
                    path: "components/RevenueChart.tsx".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "RevenueChart".to_owned(),
                    start_line: 1,
                    end_line: 20,
                    content: "export function RevenueChart() { return <div>revenue chart rendered</div>; }"
                        .to_owned(),
                },
            ],
        };
        let hits = search_index(
            &idx,
            "in app/dashboard/page.tsx where is the revenue chart rendered",
            3,
        );
        assert_eq!(hits[0].path, "app/dashboard/page.tsx");
        assert_eq!(hits[1].path, "components/RevenueChart.tsx");
        assert_eq!(hits[2].path, "app/billing/page.tsx");
    }

    #[test]
    fn ranking_depends_on_each_code_aware_multiplier() {
        // 1. TEST_PATH_PENALTY: test chunk has higher raw BM25 than production chunk.
        let test_idx = FoundryIndex {
            schema_version: FOUNDRY_SCHEMA_VERSION,
            name: "m1".to_owned(),
            source_path: "/tmp/m1".to_owned(),
            indexed_at_unix: 0,
            files_count: 2,
            commits_count: 0,
            chunks: vec![
                Chunk {
                    path: "tests/test_billing.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "test_settle".to_owned(),
                    start_line: 1,
                    end_line: 8,
                    content: "def test_settle():\n    # ledger rounding and ledger rounding again\n    settle(1)\n"
                        .to_owned(),
                },
                Chunk {
                    path: "src/billing.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "settle".to_owned(),
                    start_line: 1,
                    end_line: 20,
                    content: "def settle(order):\n    # apply ledger rounding before the gateway call\n    return order\n"
                        .to_owned(),
                },
            ],
        };
        let h1 = search_index(&test_idx, "ledger rounding", 2);
        assert_eq!(
            h1[0].path, "src/billing.py",
            "TEST_PATH_PENALTY must push production above higher-TF test chunk: {h1:?}"
        );

        // 2. MENTIONED_FILE_BOOST: unrelated file has higher raw BM25 than mentioned file.
        let mention_idx = FoundryIndex {
            schema_version: FOUNDRY_SCHEMA_VERSION,
            name: "m2".to_owned(),
            source_path: "/tmp/m2".to_owned(),
            indexed_at_unix: 0,
            files_count: 2,
            commits_count: 0,
            chunks: vec![
                Chunk {
                    path: "src/other.ts".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "backoff_delay".to_owned(),
                    start_line: 1,
                    end_line: 8,
                    content: "export function backoff_delay() { /* backoff delay backoff delay */ }"
                        .to_owned(),
                },
                Chunk {
                    path: "src/retry.ts".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "compute".to_owned(),
                    start_line: 1,
                    end_line: 25,
                    content: "export function compute(attempt: number) {\n  // exponential backoff schedule with jitter and ceiling cap\n  return attempt * 100;\n}\n"
                        .to_owned(),
                },
            ],
        };
        let h2 = search_index(&mention_idx, "Explain the backoff delay in retry.ts.", 2);
        assert_eq!(
            h2[0].path, "src/retry.ts",
            "MENTIONED_FILE_BOOST must push retry.ts above higher-TF other.ts: {h2:?}"
        );

        // 3. MENTIONED_HEADER_BOOST: symbol chunk in same mentioned file has slightly higher raw BM25 than header.
        let header_idx = FoundryIndex {
            schema_version: FOUNDRY_SCHEMA_VERSION,
            name: "m3".to_owned(),
            source_path: "/tmp/m3".to_owned(),
            indexed_at_unix: 0,
            files_count: 5,
            commits_count: 0,
            chunks: vec![
                Chunk {
                    path: "src/settings.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "read_value".to_owned(),
                    start_line: 20,
                    end_line: 25,
                    content: "def read_value(): return QUOTA_CAP".to_owned(),
                },
                Chunk {
                    path: "src/settings.py".to_owned(),
                    kind: "header".to_owned(),
                    symbol: "settings.py:header".to_owned(),
                    start_line: 1,
                    end_line: 15,
                    content: "# module settings configuration values for network calls\nQUOTA_CAP = 500\nEXTRA_FLAG = True\nMAX_POOL = 8\n"
                        .to_owned(),
                },
                Chunk {
                    path: "src/settings.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "helper_a".to_owned(),
                    start_line: 30,
                    end_line: 35,
                    content: "def helper_a(): return 1".to_owned(),
                },
                Chunk {
                    path: "src/settings.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "helper_b".to_owned(),
                    start_line: 40,
                    end_line: 45,
                    content: "def helper_b(): return 2".to_owned(),
                },
                Chunk {
                    path: "src/noise1.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "noise1".to_owned(),
                    start_line: 1,
                    end_line: 5,
                    content: "def noise1(): return 1".to_owned(),
                },
                Chunk {
                    path: "src/noise2.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "noise2".to_owned(),
                    start_line: 1,
                    end_line: 5,
                    content: "def noise2(): return 2".to_owned(),
                },
                Chunk {
                    path: "src/noise3.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "noise3".to_owned(),
                    start_line: 1,
                    end_line: 5,
                    content: "def noise3(): return 3".to_owned(),
                },
                Chunk {
                    path: "src/noise4.py".to_owned(),
                    kind: "symbol".to_owned(),
                    symbol: "noise4".to_owned(),
                    start_line: 1,
                    end_line: 5,
                    content: "def noise4(): return 4".to_owned(),
                },
            ],
        };
        let h3 = search_index(&header_idx, "In settings.py what is QUOTA_CAP", 3);
        assert_eq!(
            h3[0].kind, "header",
            "MENTIONED_HEADER_BOOST must push header above shorter symbol chunk: {h3:?}"
        );
    }

    #[test]
    fn owner_tracking_clears_on_dedent_one_line_blocks_and_handles_complex_impls() {
        // Python dedent clears class owner.
        let py = "class Foo:\n    def bar(self):\n        pass\n\nif TYPE_CHECKING:\n    def free_helper():\n        pass\n";
        let py_syms: Vec<String> = chunk_code("a.py", py)
            .into_iter()
            .map(|c| c.symbol)
            .collect();
        assert!(py_syms.contains(&"Foo.bar".to_owned()), "{py_syms:?}");
        assert!(py_syms.contains(&"free_helper".to_owned()), "{py_syms:?}");
        assert!(
            !py_syms.contains(&"Foo.free_helper".to_owned()),
            "{py_syms:?}"
        );

        // One-line TS class does not capture following indented function.
        let ts =
            "export class NotFoundError extends Error {}\nif (ready) {\n  function setup() {}\n}\n";
        let ts_syms: Vec<String> = chunk_code("b.ts", ts)
            .into_iter()
            .map(|c| c.symbol)
            .collect();
        assert!(ts_syms.contains(&"setup".to_owned()), "{ts_syms:?}");
        assert!(
            !ts_syms.contains(&"NotFoundError.setup".to_owned()),
            "{ts_syms:?}"
        );

        // Complex Rust impl with Fn() -> u32 and lifetime &'a Y.
        let rs = "impl<F: Fn() -> u32> Runner<F> {\n  fn run(&self) {}\n    fn nested() {}\n}\nimpl Trait for &'a Target {\n  fn go(&self) {}\n}\n";
        let rs_syms: Vec<String> = chunk_code("c.rs", rs)
            .into_iter()
            .map(|c| c.symbol)
            .collect();
        assert!(rs_syms.contains(&"Runner::run".to_owned()), "{rs_syms:?}");
        assert!(rs_syms.contains(&"nested".to_owned()), "{rs_syms:?}");
        assert!(
            !rs_syms.contains(&"Runner::nested".to_owned()),
            "{rs_syms:?}"
        );
        assert!(rs_syms.contains(&"Target::go".to_owned()), "{rs_syms:?}");

        // Ruby module owner.
        let rb = "module Billing\n  def charge\n  end\nend\n";
        let rb_syms: Vec<String> = chunk_code("d.rb", rb)
            .into_iter()
            .map(|c| c.symbol)
            .collect();
        assert!(
            rb_syms.contains(&"Billing::charge".to_owned()),
            "{rb_syms:?}"
        );
    }
}
