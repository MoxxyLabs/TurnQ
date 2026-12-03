//! Thin Rust orchestrator for the lazy-fetched `kern-foundry` LoRA training plugin
//! and first-class `SGLang` / `SGLang-MLX` backend registration (`turnq foundry`).
//!
//! Keeps the `turnq` binary small and dependency-free while enforcing strict
//! file-schema validation, SHA-256 adapter integrity checks, and mandatory
//! `turnq eval` non-regression promotion gates in Rust.

use crate::eval;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use toml_edit::{value, Array, ArrayOfTables, DocumentMut, Item, Table};

const DEFAULT_MAX_TRACE_CHARS: usize = 48_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FoundryRecipe {
    pub base_model: String,
    #[serde(default = "default_backend")]
    pub backend: String,
    #[serde(default = "default_rank")]
    pub rank: u32,
    #[serde(default = "default_alpha")]
    pub alpha: u32,
    #[serde(default = "default_layers")]
    pub num_layers: u32,
    #[serde(default = "default_iters")]
    pub iters: u32,
    #[serde(default = "default_lr")]
    pub learning_rate: f64,
    #[serde(default = "default_max_seq")]
    pub max_seq_length: u32,
    #[serde(default = "default_max_trace_chars")]
    pub max_trace_chars: usize,
    #[serde(default = "default_grad_checkpoint")]
    pub grad_checkpoint: bool,
    #[serde(default = "default_license")]
    pub license_provenance: String,
}

fn default_backend() -> String {
    if cfg!(target_os = "macos") {
        "mlx-lm".into()
    } else {
        "cuda-trl".into()
    }
}
fn default_rank() -> u32 {
    32
}
fn default_alpha() -> u32 {
    64
}
fn default_layers() -> u32 {
    16
}
fn default_iters() -> u32 {
    40
}
fn default_lr() -> f64 {
    1e-4
}
fn default_max_seq() -> u32 {
    2048
}
fn default_max_trace_chars() -> usize {
    DEFAULT_MAX_TRACE_CHARS
}
fn default_grad_checkpoint() -> bool {
    true
}
fn default_license() -> String {
    "apache-2.0".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterManifest {
    pub schema_version: u32,
    pub created_at: String,
    pub backend: String,
    pub base_model: String,
    pub rank: u32,
    pub adapter_file: String,
    pub adapter_path: String,
    pub adapter_sha256: String,
    pub adapter_bytes: u64,
    pub trace_count: usize,
    pub train_traces: usize,
    pub valid_traces: usize,
    #[serde(default)]
    pub license_provenance: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct FoundryStatus {
    pub installed_plugin_dir: Option<String>,
    pub uv_available: bool,
    pub python3_available: bool,
    pub llama_server_available: bool,
    pub sglang_available: bool,
    pub runs: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TraceAudit {
    pub valid_traces: usize,
    pub skipped_invalid: usize,
    pub skipped_long: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct PromoteResult {
    pub promoted: bool,
    pub adapter_name: String,
    pub adapter_path: String,
    pub adapter_sha256: String,
    pub profile_name: String,
    pub config_path: String,
    pub eval_passed: usize,
    pub eval_total: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paired_vs_baseline: Option<eval::PairedComparison>,
}

pub fn default_plugin_home() -> PathBuf {
    if let Ok(custom) = env::var("TURNQ_FOUNDRY_HOME") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home)
            .join(".turnq")
            .join("plugins")
            .join("foundry");
    }
    PathBuf::from(".turnq").join("plugins").join("foundry")
}

pub fn init_recipe(
    dir: &Path,
    base_model: Option<&str>,
    backend: Option<&str>,
    rank: Option<u32>,
) -> Result<PathBuf, String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("Cannot create foundry directory {}: {e}.", dir.display()))?;
    let recipe = FoundryRecipe {
        base_model: base_model.unwrap_or("Qwen/Qwen3.8-27B").to_owned(),
        backend: backend
            .map(str::to_owned)
            .unwrap_or_else(default_backend),
        rank: rank.unwrap_or(32),
        alpha: rank.unwrap_or(32) * 2,
        num_layers: 16,
        iters: 40,
        learning_rate: 1e-4,
        max_seq_length: 2048,
        max_trace_chars: DEFAULT_MAX_TRACE_CHARS,
        grad_checkpoint: true,
        license_provenance: "apache-2.0".into(),
    };
    let path = dir.join("foundry.yaml");
    let body = serde_yaml_ng::to_string(&recipe)
        .map_err(|e| format!("Cannot serialize foundry.yaml: {e}."))?;
    fs::write(&path, body)
        .map_err(|e| format!("Cannot write {}: {e}.", path.display()))?;
    Ok(path)
}

pub fn install_plugin(
    from_dir: Option<&Path>,
    from_archive: Option<&Path>,
    target_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let dest = target_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_plugin_home);
    if let Some(src) = from_dir {
        if !src.join("pyproject.toml").is_file() {
            return Err(format!(
                "{} does not look like a kern-foundry plugin (missing pyproject.toml).",
                src.display()
            ));
        }
        if dest.exists() {
            fs::remove_dir_all(&dest)
                .map_err(|e| format!("Cannot replace {}: {e}.", dest.display()))?;
        }
        copy_dir_recursive(src, &dest)?;
        return Ok(dest);
    }
    if let Some(archive) = from_archive {
        if !archive.is_file() {
            return Err(format!("Plugin archive not found: {}.", archive.display()));
        }
        fs::create_dir_all(&dest)
            .map_err(|e| format!("Cannot create {}: {e}.", dest.display()))?;
        let status = Command::new("tar")
            .arg("-xf")
            .arg(archive)
            .arg("-C")
            .arg(&dest)
            .status()
            .map_err(|e| format!("Cannot invoke tar to extract {}: {e}.", archive.display()))?;
        if !status.success() {
            return Err(format!(
                "tar failed extracting {} (exit {:?}).",
                archive.display(),
                status.code()
            ));
        }
        return Ok(dest);
    }
    Err(
        "Specify --from-dir PATH (local/repo plugin) or --from-archive PATH (offline air-gap bundle)."
            .into(),
    )
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst)
        .map_err(|e| format!("Cannot create {}: {e}.", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("Cannot read {}: {e}.", src.display()))? {
        let entry = entry.map_err(|e| format!("Read error in {}: {e}.", src.display()))?;
        let name = entry.file_name();
        if name == "__pycache__" || name == ".venv" || name == ".git" {
            continue;
        }
        let s_path = entry.path();
        let d_path = dst.join(&name);
        if s_path.is_dir() {
            copy_dir_recursive(&s_path, &d_path)?;
        } else if s_path.is_file() {
            fs::copy(&s_path, &d_path).map_err(|e| {
                format!(
                    "Cannot copy {} -> {}: {e}.",
                    s_path.display(),
                    d_path.display()
                )
            })?;
        }
    }
    Ok(())
}

pub fn resolve_plugin_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.join("pyproject.toml").is_file() {
            return Some(p.to_path_buf());
        }
    }
    let home_dir = default_plugin_home();
    if home_dir.join("pyproject.toml").is_file() {
        return Some(home_dir);
    }
    if let Ok(cwd) = env::current_dir() {
        let local = cwd.join("plugins").join("kern-foundry");
        if local.join("pyproject.toml").is_file() {
            return Some(local);
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors().take(5) {
            let cand = anc.join("plugins").join("kern-foundry");
            if cand.join("pyproject.toml").is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn binary_exists(name: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {name} >/dev/null 2>&1")])
        .status()
        .is_ok_and(|s| s.success())
}

pub fn status(runs_dir: Option<&Path>, explicit_plugin: Option<&Path>) -> FoundryStatus {
    let base = runs_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(".turnq").join("foundry"));
    let mut runs = Vec::new();
    if let Ok(entries) = fs::read_dir(&base) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("adapter_manifest.json").is_file() {
                runs.push(p.display().to_string());
            }
        }
    }
    runs.sort();
    FoundryStatus {
        installed_plugin_dir: resolve_plugin_dir(explicit_plugin).map(|p| p.display().to_string()),
        uv_available: binary_exists("uv"),
        python3_available: binary_exists("python3"),
        llama_server_available: binary_exists("llama-server"),
        sglang_available: binary_exists("sglang"),
        runs,
    }
}

/// Pre-validate `traces.jsonl` in Rust before spawning any external Python plugin.
pub fn audit_traces_file(traces_path: &Path, max_trace_chars: usize) -> Result<TraceAudit, String> {
    let raw = fs::read_to_string(traces_path)
        .map_err(|e| format!("Cannot read traces file {}: {e}.", traces_path.display()))?;
    let mut valid = 0usize;
    let mut skipped_invalid = 0usize;
    let mut skipped_long = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            skipped_invalid += 1;
            continue;
        };
        let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) else {
            skipped_invalid += 1;
            continue;
        };
        let mut chars = 0usize;
        let mut has_assistant = false;
        let mut count = 0usize;
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            if matches!(role, "system" | "user" | "assistant") && !content.trim().is_empty() {
                chars += content.len();
                count += 1;
                if role == "assistant" {
                    has_assistant = true;
                }
            }
        }
        if !has_assistant || count < 2 {
            skipped_invalid += 1;
        } else if chars > max_trace_chars {
            skipped_long += 1;
        } else {
            valid += 1;
        }
    }
    if valid == 0 {
        return Err(format!(
            "No valid traces in {} (skipped_invalid={skipped_invalid}, skipped_long={skipped_long}).",
            traces_path.display()
        ));
    }
    Ok(TraceAudit {
        valid_traces: valid,
        skipped_invalid,
        skipped_long,
    })
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|e| format!("Cannot open {} for SHA-256 check: {e}.", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Failed hashing {}: {e}.", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn verify_manifest(run_dir: &Path) -> Result<(AdapterManifest, PathBuf), String> {
    let manifest_path = run_dir.join("adapter_manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("Cannot read {}: {e}.", manifest_path.display()))?;
    let manifest: AdapterManifest = serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid adapter_manifest.json: {e}."))?;
    let adapter_path = run_dir.join(&manifest.adapter_file);
    if !adapter_path.is_file() {
        return Err(format!(
            "Adapter artifact {} referenced by manifest does not exist.",
            adapter_path.display()
        ));
    }
    let actual_sha = sha256_file(&adapter_path)?;
    if actual_sha != manifest.adapter_sha256 {
        return Err(format!(
            "SHA-256 mismatch for {}: manifest={} actual={}.",
            adapter_path.display(),
            manifest.adapter_sha256,
            actual_sha
        ));
    }
    Ok((manifest, adapter_path))
}

#[derive(Clone, Debug)]
pub struct TrainOptions {
    pub recipe_path: PathBuf,
    pub traces_path: PathBuf,
    pub out_dir: PathBuf,
    pub backend_override: Option<String>,
    pub plugin_dir: Option<PathBuf>,
    pub dry_run: bool,
}

pub fn run_train(options: &TrainOptions) -> Result<serde_json::Value, String> {
    let recipe_raw = fs::read_to_string(&options.recipe_path)
        .map_err(|e| format!("Cannot read recipe {}: {e}.", options.recipe_path.display()))?;
    let recipe: FoundryRecipe = serde_yaml_ng::from_str(&recipe_raw)
        .map_err(|e| format!("Invalid foundry.yaml: {e}."))?;
    let backend = options
        .backend_override
        .clone()
        .unwrap_or_else(|| recipe.backend.clone());
    let audit = audit_traces_file(&options.traces_path, recipe.max_trace_chars)?;

    let plugin_dir = resolve_plugin_dir(options.plugin_dir.as_deref()).ok_or_else(|| {
        "kern-foundry plugin is not installed. Run `turnq foundry install --from-dir plugins/kern-foundry` (or pass --plugin-dir PATH).".to_owned()
    })?;

    let mut cmd = if backend == "mock" {
        // Fast zero-network execution for mock/CI runs using system python3 or uv.
        if binary_exists("uv") {
            let mut c = Command::new("uv");
            c.args(["run", "--with", "pyyaml", "python3", "-m", "kern_foundry.cli"]);
            c.env("PYTHONPATH", &plugin_dir);
            c
        } else {
            let mut c = Command::new("python3");
            c.args(["-m", "kern_foundry.cli"]);
            c.env("PYTHONPATH", &plugin_dir);
            c
        }
    } else if binary_exists("uv") {
        let mut c = Command::new("uv");
        c.arg("run").arg("--directory").arg(&plugin_dir);
        if backend == "mlx-lm" {
            c.args(["--extra", "mlx"]);
        } else if backend == "cuda-trl" {
            c.args(["--extra", "cuda"]);
        }
        c.args(["python", "-m", "kern_foundry.cli"]);
        c
    } else {
        let mut c = Command::new("python3");
        c.args(["-m", "kern_foundry.cli"]);
        c.env("PYTHONPATH", &plugin_dir);
        c
    };

    cmd.arg("train")
        .arg("--recipe")
        .arg(&options.recipe_path)
        .arg("--traces")
        .arg(&options.traces_path)
        .arg("--out")
        .arg(&options.out_dir)
        .arg("--backend")
        .arg(&backend);
    if options.dry_run {
        cmd.arg("--dry-run");
    }

    let output = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("Failed launching kern-foundry plugin: {e}."))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "kern-foundry train failed (exit {:?}): {}",
            output.status.code(),
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut parsed: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| {
        serde_json::json!({
            "ok": true,
            "raw_stdout": stdout.trim(),
        })
    });
    if !options.dry_run {
        let (manifest, _) = verify_manifest(&options.out_dir)?;
        parsed["rust_sha256_verified"] = serde_json::json!(true);
        parsed["rust_trace_audit"] = serde_json::to_value(&audit).unwrap_or_default();
        parsed["verified_sha256"] = serde_json::json!(manifest.adapter_sha256);
    } else {
        parsed["rust_trace_audit"] = serde_json::to_value(&audit).unwrap_or_default();
    }
    Ok(parsed)
}

#[derive(Clone, Debug)]
pub struct PromoteOptions {
    pub run_dir: PathBuf,
    pub eval_report_path: PathBuf,
    pub baseline_report_path: Option<PathBuf>,
    pub min_net: Option<i64>,
    pub no_regressions: bool,
    pub config_path: PathBuf,
    pub profile_name: String,
    pub adapter_name: String,
    pub workspace_files: Vec<String>,
}

/// Mandatory promotion gate: verifies SHA-256 manifest + eval report before registering adapter in `turnq.toml`.
pub fn promote_adapter(options: &PromoteOptions) -> Result<PromoteResult, String> {
    let (manifest, adapter_path) = verify_manifest(&options.run_dir)?;
    let mut report = eval::load_report(&options.eval_report_path)?;
    if let Some(base_path) = &options.baseline_report_path {
        let base = eval::load_report(base_path)?;
        report.paired_vs_baseline = Some(eval::compare_reports(&base, &report));
    }
    if report.passed == 0 {
        return Err(format!(
            "Promotion blocked: eval report shows 0/{} passing tasks.",
            report.total
        ));
    }
    eval::check_gates(&report, options.min_net, options.no_regressions)?;

    register_adapter_in_toml(
        &options.config_path,
        &options.profile_name,
        &options.adapter_name,
        &adapter_path,
        &manifest.adapter_sha256,
        &options.workspace_files,
    )?;

    Ok(PromoteResult {
        promoted: true,
        adapter_name: options.adapter_name.clone(),
        adapter_path: adapter_path.display().to_string(),
        adapter_sha256: manifest.adapter_sha256,
        profile_name: options.profile_name.clone(),
        config_path: options.config_path.display().to_string(),
        eval_passed: report.passed,
        eval_total: report.total,
        paired_vs_baseline: report.paired_vs_baseline,
    })
}

fn load_or_init_doc(config_path: &Path) -> Result<DocumentMut, String> {
    if config_path.is_file() {
        let raw = fs::read_to_string(config_path)
            .map_err(|e| format!("Cannot read {}: {e}.", config_path.display()))?;
        raw.parse::<DocumentMut>()
            .map_err(|e| format!("Invalid TOML in {}: {e}.", config_path.display()))
    } else {
        let mut doc = DocumentMut::new();
        doc["schema"] = value(1);
        Ok(doc)
    }
}

fn register_adapter_in_toml(
    config_path: &Path,
    profile_name: &str,
    adapter_name: &str,
    adapter_path: &Path,
    sha256: &str,
    workspace_files: &[String],
) -> Result<(), String> {
    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create {}: {e}.", parent.display()))?;
        }
    }
    let mut doc = load_or_init_doc(config_path)?;
    if !doc.contains_key("adapters") {
        doc["adapters"] = Item::Table(Table::new());
    }
    let mut adapter_tbl = Table::new();
    adapter_tbl["path"] = value(adapter_path.display().to_string());
    adapter_tbl["sha256"] = value(sha256);
    doc["adapters"][adapter_name] = Item::Table(adapter_tbl);

    if let Some(profile_tbl) = doc
        .get_mut("profiles")
        .and_then(|p| p.get_mut(profile_name))
        .and_then(|p| p.as_table_mut())
    {
        if !workspace_files.is_empty() {
            let mut rule = Table::new();
            rule["adapter"] = value(adapter_name);
            let mut arr = Array::new();
            for f in workspace_files {
                arr.push(f.as_str());
            }
            rule["workspace_files"] = value(arr);
            if !profile_tbl.contains_key("routing_rules") {
                profile_tbl["routing_rules"] = Item::ArrayOfTables(ArrayOfTables::new());
            }
            if let Some(rules) = profile_tbl["routing_rules"].as_array_of_tables_mut() {
                rules.push(rule);
            }
        }
    }
    fs::write(config_path, doc.to_string())
        .map_err(|e| format!("Cannot write {}: {e}.", config_path.display()))
}

/// Register a first-class `SGLang`, `SGLang-MLX`, or `MLX` local server profile in `turnq.toml`.
pub fn register_inference_backend(
    config_path: &Path,
    backend_kind: &str,
    profile_name: Option<&str>,
    endpoint_override: Option<&str>,
    model_override: Option<&str>,
    set_default: bool,
) -> Result<serde_json::Value, String> {
    let kind = backend_kind.trim().to_ascii_lowercase();
    let (default_profile, default_endpoint, default_model, launch_hint) = match kind.as_str() {
        "sglang" => (
            "kern-sglang",
            "http://127.0.0.1:30000/v1",
            "Qwen/Qwen3.8-27B",
            "python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --port 30000 --host 127.0.0.1",
        ),
        "sglang-mlx" => (
            "kern-sglang-mlx",
            "http://127.0.0.1:30000/v1",
            "Qwen/Qwen3.8-27B",
            "SGLANG_USE_MLX=1 python3 -m sglang.launch_server --model-path <mlx-27b-dir> --port 30000 --host 127.0.0.1",
        ),
        "mlx" | "mlx-lm" => (
            "kern-mlx",
            "http://127.0.0.1:8080/v1",
            "mlx-community/Qwen3.8-27B-4bit",
            "uv run --with mlx-lm mlx_lm.server --model <mlx-27b-dir> --port 8080 --host 127.0.0.1",
        ),
        _ => {
            return Err(format!(
                "Unsupported backend {backend_kind:?}. Use sglang, sglang-mlx, or mlx."
            ))
        }
    };
    let pname = profile_name.unwrap_or(default_profile);
    let endpoint = endpoint_override.unwrap_or(default_endpoint);
    let model = model_override.unwrap_or(default_model);

    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create {}: {e}.", parent.display()))?;
        }
    }
    let mut doc = load_or_init_doc(config_path)?;
    if !doc.contains_key("profiles") {
        doc["profiles"] = Item::Table(Table::new());
    }
    let mut prof = Table::new();
    prof["provider"] = value("local-openai-compatible");
    prof["endpoint"] = value(endpoint);
    prof["model"] = value(model);
    prof["context_tokens"] = value(131_072);
    prof["coding_tools"] = value(true);
    prof["tools"] = value(true);
    doc["profiles"][pname] = Item::Table(prof);
    if set_default || !doc.contains_key("default_profile") {
        doc["default_profile"] = value(pname);
    }
    fs::write(config_path, doc.to_string())
        .map_err(|e| format!("Cannot write {}: {e}.", config_path.display()))?;

    Ok(serde_json::json!({
        "ok": true,
        "backend": kind,
        "profile": pname,
        "provider": "local-openai-compatible",
        "endpoint": endpoint,
        "model": model,
        "config_path": config_path.display().to_string(),
        "launch_hint": launch_hint,
    }))
}
