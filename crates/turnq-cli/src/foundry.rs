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

const ALL_KNOWN_EXTS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java", "kt", "swift", "c", "cc",
    "cpp", "h", "hpp", "rb", "php", "cs", "sql", "sh", "bash", "zsh", "vue", "svelte", "css",
    "scss", "md", "mdx", "txt", "rst", "adoc", "csv", "toml", "yaml", "yml", "json", "pdf",
];

const TEST_PATH_PENALTY: f64 = 0.45;
const MENTIONED_FILE_BOOST: f64 = 1.85;
const MENTIONED_HEADER_BOOST: f64 = 1.20;

pub(crate) fn is_test_path(path: &str) -> bool {
    let mut segments = path.split(['/', '\\']).filter(|s| !s.is_empty()).peekable();
    while let Some(seg) = segments.next() {
        let low = seg.to_ascii_lowercase();
        if segments.peek().is_some() {
            if matches!(
                low.as_str(),
                "test" | "tests" | "__tests__" | "spec" | "specs"
            ) {
                return true;
            }
        } else {
            if low.starts_with("test_")
                || low.starts_with("test-")
                || low.contains(".test.")
                || low.contains(".spec.")
            {
                return true;
            }
            if let Some((stem, _)) = low.rsplit_once('.') {
                if stem.ends_with("_test") || stem.ends_with("-test") {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn query_mentions_tests(query: &str) -> bool {
    let mut cur = String::new();
    let check = |w: &str| {
        matches!(
            w,
            "test"
                | "tests"
                | "testing"
                | "unittest"
                | "pytest"
                | "vitest"
                | "jest"
                | "spec"
                | "specs"
        ) || w.starts_with("test_")
            || w.ends_with("_test")
    };
    for ch in query.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if check(&cur) {
                return true;
            }
            cur.clear();
        }
    }
    !cur.is_empty() && check(&cur)
}

pub(crate) fn extract_mentioned_filenames(query: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    for raw in query.split_whitespace() {
        let trimmed = raw.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\''
                    | '`'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | ','
                    | ';'
                    | ':'
                    | '?'
                    | '!'
                    | '<'
                    | '>'
            )
        });
        let without_line = trimmed.split(':').next().unwrap_or(trimmed);
        let base = without_line
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(without_line);
        if let Some((stem, ext)) = base.rsplit_once('.') {
            let ext_low = ext.to_ascii_lowercase();
            if !stem.is_empty()
                && ALL_KNOWN_EXTS.contains(&ext_low.as_str())
                && stem
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            {
                out.insert(base.to_ascii_lowercase());
            }
        }
    }
    out
}

pub(crate) fn code_aware_score_multiplier(
    path: &str,
    kind: &str,
    wants_tests: bool,
    mentioned_files: &HashSet<String>,
) -> f64 {
    let mut mult = 1.0_f64;
    if !wants_tests && is_test_path(path) {
        mult *= TEST_PATH_PENALTY;
    }
    if !mentioned_files.is_empty() {
        if let Some(fname) = Path::new(path).file_name().and_then(|s| s.to_str()) {
            if mentioned_files.contains(&fname.to_ascii_lowercase()) {
                mult *= MENTIONED_FILE_BOOST;
                if kind == "header" {
                    mult *= MENTIONED_HEADER_BOOST;
                }
            }
        }
    }
    mult
}

fn parse_impl_target(after_impl: &str) -> Option<String> {
    let mut rest = after_impl.trim_start();
    if rest.starts_with('<') {
        let mut depth = 0usize;
        let mut end_idx = None;
        for (i, ch) in rest.char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end_idx = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        rest = rest[end_idx?..].trim_start();
    }
    let header = rest.split('{').next().unwrap_or(rest);
    let header = header.split(" where ").next().unwrap_or(header).trim();
    let target_part = match header.rsplit_once(" for ") {
        Some((_, rhs)) => rhs.trim(),
        None => header,
    };
    let target_part = target_part
        .trim_start_matches(['&', '('])
        .trim_start_matches("mut ")
        .trim_start_matches("dyn ")
        .trim_start();
    let raw_ident: String = target_part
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

pub(crate) fn extract_code_symbol_starts(
    lines: &[&str],
    include_const: bool,
) -> Vec<(usize, String)> {
    let mut starts: Vec<(usize, String)> = Vec::new();
    let mut enclosing: Option<(String, &'static str)> = None;
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        let indent = line.len() - trimmed.len();
        if indent == 0 && trimmed.starts_with('}') {
            enclosing = None;
            continue;
        }
        if let Some((sym_indent, kw, ident)) = detect_symbol_line_detailed(line, include_const) {
            if sym_indent == 0 {
                enclosing = match kw {
                    "class " | "interface " => Some((ident.clone(), ".")),
                    "impl " | "trait " => Some((ident.clone(), "::")),
                    _ => None,
                };
                starts.push((idx, ident));
            } else if matches!(kw, "fn " | "def " | "function " | "func ") {
                if let Some((owner, sep)) = &enclosing {
                    starts.push((idx, format!("{owner}{sep}{ident}")));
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
    let canonical = fs::canonicalize(source_dir)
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
        if !STOPWORDS.contains(&lower.as_str()) {
            acc.push(lower.clone());
        }
        // Split snake_case and camelCase sub-tokens
        if word.contains('_') {
            for part in word.split('_') {
                if part.len() >= 2 {
                    let pl = part.to_ascii_lowercase();
                    if pl != lower && !STOPWORDS.contains(&pl.as_str()) {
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
                        if sl != lower && !STOPWORDS.contains(&sl.as_str()) {
                            acc.push(sl);
                        }
                    }
                    seg.clear();
                }
                seg.push(ch);
            }
            if seg.len() >= 2 {
                let sl = seg.to_ascii_lowercase();
                if sl != lower && !STOPWORDS.contains(&sl.as_str()) {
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
        HashSet::new()
    } else {
        extract_mentioned_filenames(query)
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
    let Ok(cwd) = fs::canonicalize(workspace) else {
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
            path: "packs/test_vitest.md".to_owned(),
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
        // Repo index applies 0.45x test-path demotion; doc pack keeps unscaled BM25 score.
        assert!((repo_hits[0].score / pack_hits[0].score - TEST_PATH_PENALTY).abs() < 0.01);
    }
}
