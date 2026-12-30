//! Configuration and CLI argument parsing for TurnQ's embedded RustingStrata daemon.

use anyhow::{Context, Result, bail};
use std::ffi::OsString;
use std::path::PathBuf;

/// How Qwen4's n-gram / Engram table (`per_layer_token_embd`) rows are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PleRowsMode {
    /// OS page cache keeps what fits (default).
    #[default]
    Auto,
    /// Preload into page cache in the background when host RAM has headroom.
    Ram,
    /// Stream directly from storage (`O_DIRECT` on Linux) so RAM stays free.
    Disk,
}

impl PleRowsMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ram" => Ok(Self::Ram),
            "disk" => Ok(Self::Disk),
            other => bail!("unsupported --ple-rows mode {other:?} (expected auto, ram, or disk)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ram => "ram",
            Self::Disk => "disk",
        }
    }
}

/// Runtime configuration for `turnq __engine-serve`.
#[derive(Clone, Debug, PartialEq)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model: PathBuf,
    pub alias: String,
    pub api_key: Option<String>,
    pub context_tokens: usize,
    pub ple: Option<PathBuf>,
    pub ple_rows: PleRowsMode,
    pub kv_cache_type: String,
    pub mtp_drafts: usize,
    pub backend: Option<String>,
    pub loras: Vec<(String, f32)>,
    pub vram_margin_mib: usize,
    pub cache_ram_mib: usize,
    pub preserve_thinking: bool,
    pub reasoning_budget: usize,
    pub watchdog: bool,
    pub nvrtc_path: Option<PathBuf>,
    pub chunk: Option<usize>,
    pub cache_prompt: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 0,
            model: PathBuf::new(),
            alias: String::new(),
            api_key: None,
            context_tokens: 32_768,
            ple: None,
            ple_rows: PleRowsMode::Auto,
            kv_cache_type: "q8".into(),
            mtp_drafts: 0,
            backend: None,
            loras: Vec::new(),
            vram_margin_mib: 512,
            cache_ram_mib: 1024,
            preserve_thinking: true,
            reasoning_budget: 0,
            watchdog: true,
            nvrtc_path: None,
            chunk: None,
            cache_prompt: true,
        }
    }
}

/// Maps llama.cpp or Strata KV cache names (`q8_0`, `q4_0`, `bf16`, `f16`, ...)
/// onto the values RustingStrata accepts (`f16`, `q8`, `q5`, `q4`, `q2`).
pub fn normalize_kv_type(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f16" | "bf16" | "fp16" => "f16",
        "q8" | "q8_0" => "q8",
        "q5" | "q5_0" | "q5_1" => "q5",
        "q4" | "q4_0" | "q4_1" | "iq4_nl" => "q4",
        "q2" | "q2_k" => "q2",
        "turbo4" => "turbo4",
        "turbo3" => "turbo3",
        "turbo2" => "turbo2",
        _ => "q8",
    }
}

fn parse_lora_spec(raw: &str) -> Result<(String, f32)> {
    // Support Windows drive letters like `C:\adapters\a.gguf:0.8`.
    if let Some((path, scale_str)) = raw.rsplit_once(':')
        && !path.is_empty()
        && path.len() > 1
        && let Ok(scale) = scale_str.parse::<f32>()
    {
        if !scale.is_finite() {
            bail!("invalid LoRA scale in {raw:?}");
        }
        return Ok((path.to_owned(), scale));
    }
    Ok((raw.to_owned(), 1.0))
}

/// Parses internal CLI flags passed to `turnq __engine-serve`.
pub fn parse_cli_args(args: &[OsString]) -> Result<ServeConfig> {
    let mut cfg = ServeConfig::default();
    if let Ok(key) =
        std::env::var("TURNQ_ENGINE_API_KEY").or_else(|_| std::env::var("LLAMA_API_KEY"))
        && !key.is_empty()
    {
        cfg.api_key = Some(key);
    }

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].to_string_lossy();
        let next = |idx: &mut usize, flag: &str| -> Result<OsString> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("{flag} requires a value"))
        };
        match arg.as_ref() {
            "--host" => cfg.host = next(&mut i, "--host")?.to_string_lossy().into_owned(),
            "--port" => {
                let raw = next(&mut i, "--port")?;
                cfg.port = raw
                    .to_string_lossy()
                    .parse::<u16>()
                    .with_context(|| format!("invalid --port {raw:?}"))?;
            }
            "--model" | "-m" => cfg.model = PathBuf::from(next(&mut i, "--model")?),
            "--alias" => cfg.alias = next(&mut i, "--alias")?.to_string_lossy().into_owned(),
            "--api-key" => {
                cfg.api_key = Some(next(&mut i, "--api-key")?.to_string_lossy().into_owned())
            }
            "--ctx-size" | "--ctx" | "-c" => {
                let raw = next(&mut i, "--ctx-size")?;
                cfg.context_tokens = raw
                    .to_string_lossy()
                    .parse::<usize>()
                    .with_context(|| format!("invalid --ctx-size {raw:?}"))?;
            }
            "--ple" => cfg.ple = Some(PathBuf::from(next(&mut i, "--ple")?)),
            "--ple-rows" => {
                let raw = next(&mut i, "--ple-rows")?;
                cfg.ple_rows = PleRowsMode::parse(&raw.to_string_lossy())?;
            }
            "--kv" | "--cache-type-k" => {
                let raw = next(&mut i, &arg)?;
                cfg.kv_cache_type = normalize_kv_type(&raw.to_string_lossy()).to_owned();
            }
            "--cache-type-v" => {
                // Keep symmetric KV type when passed alongside --cache-type-k.
                let _ = next(&mut i, "--cache-type-v")?;
            }
            "--mtp" | "--spec-draft-n-max" => {
                let raw = next(&mut i, &arg)?;
                cfg.mtp_drafts = raw
                    .to_string_lossy()
                    .parse::<usize>()
                    .with_context(|| format!("invalid {arg} {raw:?}"))?;
            }
            "--backend" => {
                let raw = next(&mut i, "--backend")?
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if matches!(raw.as_str(), "cuda" | "vulkan" | "hip" | "cpu") {
                    cfg.backend = Some(raw);
                } else {
                    bail!("unsupported --backend {raw:?} (expected cuda, vulkan, hip, or cpu)");
                }
            }
            "--lora" => {
                let raw = next(&mut i, "--lora")?;
                cfg.loras.push(parse_lora_spec(&raw.to_string_lossy())?);
            }
            "--vram-margin" => {
                let raw = next(&mut i, "--vram-margin")?;
                cfg.vram_margin_mib = raw
                    .to_string_lossy()
                    .parse::<usize>()
                    .with_context(|| format!("invalid --vram-margin {raw:?}"))?;
            }
            "--cache-ram" => {
                let raw = next(&mut i, "--cache-ram")?;
                cfg.cache_ram_mib = raw
                    .to_string_lossy()
                    .parse::<usize>()
                    .with_context(|| format!("invalid --cache-ram {raw:?}"))?;
            }
            "--reasoning-budget" | "--thinking-budget" => {
                let raw = next(&mut i, &arg)?;
                let parsed = raw
                    .to_string_lossy()
                    .parse::<isize>()
                    .with_context(|| format!("invalid {arg} {raw:?}"))?;
                cfg.reasoning_budget = parsed.max(0) as usize;
            }
            "--preserve-thinking" => {
                let raw = next(&mut i, "--preserve-thinking")?;
                cfg.preserve_thinking = matches!(
                    raw.to_string_lossy().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                );
            }
            "--nvrtc" => cfg.nvrtc_path = Some(PathBuf::from(next(&mut i, "--nvrtc")?)),
            "--chunk" => {
                let raw = next(&mut i, "--chunk")?;
                cfg.chunk = Some(
                    raw.to_string_lossy()
                        .parse::<usize>()
                        .with_context(|| format!("invalid --chunk {raw:?}"))?,
                );
            }
            "--no-cache-prompt" => cfg.cache_prompt = false,
            "--no-watchdog" => cfg.watchdog = false,
            "--watchdog" => cfg.watchdog = true,
            // Ignore benign llama.cpp compatibility flags that may sit in user extra_args.
            "--offline" | "--no-webui" | "--no-warmup" | "--warmup" => {}
            "--parallel" | "-np" | "--flash-attn" | "-fa" | "--reasoning" | "--load-mode"
            | "--lazy-mode" | "-ot" | "--override-tensor" | "--spec-type" | "--n-gpu-layers"
            | "-ngl" | "--gpu-layers" => {
                let _ = next(&mut i, &arg)?;
            }
            other => bail!("unknown turnq-engine flag {other:?}"),
        }
        i += 1;
    }

    if cfg.model.as_os_str().is_empty() {
        bail!("--model PATH is required");
    }
    if cfg.port == 0 {
        bail!("--port PORT is required");
    }
    if !is_loopback_host(&cfg.host) {
        bail!(
            "embedded engine only binds loopback addresses (127.0.0.1, ::1, localhost), got {:?}",
            cfg.host
        );
    }
    if cfg.context_tokens < 128 {
        bail!("--ctx-size must be at least 128");
    }
    if cfg.alias.is_empty() {
        cfg.alias = cfg
            .model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_owned();
    }
    Ok(cfg)
}

pub fn is_loopback_host(host: &str) -> bool {
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "127.0.0.1" | "::1" | "[::1]" | "localhost"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_core_flags_and_normalizes_kv_cache_types() {
        let args: Vec<OsString> = [
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
            "--model",
            "/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
            "--alias",
            "kern-35b",
            "--ctx-size",
            "65536",
            "--ple",
            "/models/engram.gguf",
            "--ple-rows",
            "disk",
            "--kv",
            "q8_0",
            "--mtp",
            "1",
            "--vram-margin",
            "512",
            "--cache-ram",
            "2048",
            "--reasoning-budget",
            "1024",
            "--nvrtc",
            "C:\\TurnQ\\nvrtc64_120_0.dll",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();

        let cfg = parse_cli_args(&args).unwrap();
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 18080);
        assert_eq!(cfg.alias, "kern-35b");
        assert_eq!(cfg.context_tokens, 65_536);
        assert_eq!(cfg.ple, Some(PathBuf::from("/models/engram.gguf")));
        assert_eq!(cfg.ple_rows, PleRowsMode::Disk);
        assert_eq!(cfg.kv_cache_type, "q8");
        assert_eq!(cfg.mtp_drafts, 1);
        assert_eq!(cfg.vram_margin_mib, 512);
        assert_eq!(cfg.cache_ram_mib, 2048);
        assert_eq!(cfg.reasoning_budget, 1024);
        assert_eq!(
            cfg.nvrtc_path,
            Some(PathBuf::from("C:\\TurnQ\\nvrtc64_120_0.dll"))
        );
    }

    #[test]
    fn normalizes_llama_kv_names_to_strata() {
        assert_eq!(normalize_kv_type("q8_0"), "q8");
        assert_eq!(normalize_kv_type("q4_0"), "q4");
        assert_eq!(normalize_kv_type("iq4_nl"), "q4");
        assert_eq!(normalize_kv_type("q5_0"), "q5");
        assert_eq!(normalize_kv_type("bf16"), "f16");
        assert_eq!(normalize_kv_type("f16"), "f16");
    }

    #[test]
    fn parses_windows_lora_paths_with_and_without_scale() {
        assert_eq!(
            parse_lora_spec(r"C:\adapters\mod.gguf").unwrap(),
            (r"C:\adapters\mod.gguf".into(), 1.0)
        );
        assert_eq!(
            parse_lora_spec(r"C:\adapters\mod.gguf:0.75").unwrap(),
            (r"C:\adapters\mod.gguf".into(), 0.75)
        );
    }

    #[test]
    fn rejects_non_loopback_bind_host() {
        let args: Vec<OsString> = [
            "--host",
            "0.0.0.0",
            "--port",
            "18080",
            "--model",
            "/models/m.gguf",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        assert!(parse_cli_args(&args).is_err());
    }
}
