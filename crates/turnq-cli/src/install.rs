//! One-command local GGUF model & VELM LoRA adapter installer (`turnq install`).
//!
//! Built-in KERN specs (`kern@27B`, `kern@14B`, `kern@27B:nextjs16`,
//! `kern@27B:polyglot-py`, `kern@14B:nextjs16`) pull private Ed25519-signed
//! artifacts from the MoxxyLabs Registry (`https://app.moxxylabs.com` -> R2,
//! authenticated via `turnq login`), or register an existing local GGUF via
//! `--from-file`. Custom public/private Hugging Face GGUFs remain supported via
//! explicit `hf:<org>/<repo>:<filename.gguf>`.

use crate::config::Config;
use crate::paths::PathExt;
use crate::portal;
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use toml_edit::{value, Array, ArrayOfTables, Item, Table};

/// Official Apache-2.0 DFlash 2 block-diffusion speculative drafter for Qwen3.8-27B (~1.06 GB).
pub const DFLASH2_27B_REPO: &str = "incoai/Qwen3.8-27B-DFlash2-GGUF";
pub const DFLASH2_27B_FILE: &str = "Qwen3.8-27B-DFlash2-Q4_K_M.gguf";
pub const DFLASH2_27B_SHA256: &str =
    "d169ad335929adc0d77e10e2523f968f3e75f547637ad739b0a137ccde111b5f";

#[derive(Clone, Debug, serde::Serialize)]
pub struct DFlashEnableResult {
    pub profile: String,
    pub spec_type: String,
    pub draft_path: String,
    pub sha256: String,
    pub spec_draft_n_max: u32,
    pub config_path: String,
}

#[derive(Clone, Debug)]
pub struct InstallOptions {
    pub spec: String,
    pub config_path: PathBuf,
    pub profile_override: Option<String>,
    pub quant: Option<String>,
    pub dir: Option<PathBuf>,
    pub from_file: Option<PathBuf>,
    pub engine: Option<String>,
    pub set_default: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedSpec {
    Model {
        id: String,
        profile_name: String,
        repo: String,
        filename: String,
        registry_slugs: Vec<String>,
        context_tokens: u32,
        max_output_tokens: u32,
        ram_note: String,
    },
    Adapter {
        alias: String,
        base_model: String,
        base_profile: String,
        repo: String,
        filename: String,
        registry_slugs: Vec<String>,
        workspace_files: Vec<String>,
        /// npm packages whose presence in a workspace package.json turns the adapter on.
        workspace_packages: Vec<String>,
        /// Doc packs that turn the adapter on in the workspaces they match, for
        /// an adapter with no file or package trigger of its own.
        workspace_packs: Vec<String>,
    },
}

#[derive(Clone, Debug)]
pub struct InstallResult {
    pub profile_name: String,
    pub model_or_adapter: String,
    pub artifact_path: PathBuf,
    pub sha256: String,
    pub config_path: PathBuf,
    pub is_adapter: bool,
    pub core_release: Option<String>,
    pub engram_path: Option<PathBuf>,
    pub installed_adapters: Vec<String>,
}

pub fn render_catalog() -> String {
    "\
TurnQ KERN Local Model Catalog (MoxxyLabs Registry)

Small KERN-9B (Apache-2.0 Qwen3.5-9B · recommended for 16 GB laptops without a 6 GB+ GPU):
  kern@9B              Q4_K_M with MTP (5.5 GB · 32K context · no Engram)

Flagship KERN-35B (Apache-2.0 Qwen4-35B-A3B · 3B active MoE · Unsloth Dynamic v3.5 + built-in MTP):
  kern@35B             Runs on 6 GB+ VRAM PCs via TurnQ's built-in engine (CUDA/Vulkan hybrid MoE)
                       and on 24 GB+ Macs via Metal. Picks the best core for your hardware:
                       Optional --quant override:
                         --quant UD-IQ2_XS  (12.1 GB + 10.7 GB Engram · 6-12 GB GPU or 24 GB Mac)
                         --quant UD-Q3_K_XL (18.0 GB + 10.7 GB Engram · 16-24 GB GPU or 32-36 GB Mac)
                         --quant UD-Q4_K_XL (23.4 GB + 10.7 GB Engram · 24-32 GB+ GPU or 48 GB+ Mac)

Custom Hugging Face GGUF (BYO open weights):
  hf:<org>/<repo>:<file.gguf>

Examples:
  turnq setup
  turnq install kern@9B
  turnq install kern@35B
  turnq install kern@35B --quant UD-Q4_K_XL
"
    .to_owned()
}

pub fn resolve_spec(spec: &str, quant_override: Option<&str>) -> Result<ResolvedSpec, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(
            "Specify a model spec such as kern@9B or kern@35B. Run turnq install --list.".into(),
        );
    }

    if let Some(rest) = trimmed.strip_prefix("hf:") {
        let Some((repo, filename)) = rest.split_once(':') else {
            return Err("Hugging Face specs must use hf:<org>/<repo>:<file.gguf>.".into());
        };
        if !repo.contains('/') || !filename.ends_with(".gguf") || filename.contains("..") {
            return Err(
                "Hugging Face specs must reference a valid <org>/<repo>:<file.gguf>.".into(),
            );
        }
        let stem = Path::new(filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-gguf")
            .to_ascii_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect::<String>();
        return Ok(ResolvedSpec::Model {
            id: stem.clone(),
            profile_name: stem,
            repo: repo.to_owned(),
            filename: filename.to_owned(),
            registry_slugs: Vec::new(),
            context_tokens: 32_768,
            max_output_tokens: 4_096,
            ram_note: "Custom Hugging Face GGUF".into(),
        });
    }

    let normalized = trimmed.to_ascii_lowercase();
    match normalized.as_str() {
        "kern@35b" | "kern-35b" | "kern@qwen4" | "kern-qwen4" | "kern@35b-iq2xs"
        | "kern@35b-iq2m" | "kern@35b-q2xl" | "kern@35b-iq3s" | "kern@35b-q3xl"
        | "kern@35b-iq4xs" | "kern@35b-q4ks" | "kern@35b-q4km" | "kern@35b-q4xl"
        | "kern@35b-q5km" => {
            let inferred = if normalized.ends_with("-iq2xs") {
                Some("UD-IQ2_XS")
            } else if normalized.ends_with("-iq2m") {
                Some("UD-IQ2_M")
            } else if normalized.ends_with("-q2xl") {
                Some("UD-Q2_K_XL")
            } else if normalized.ends_with("-iq3s") {
                Some("UD-IQ3_S")
            } else if normalized.ends_with("-q3xl") {
                Some("UD-Q3_K_XL")
            } else if normalized.ends_with("-iq4xs") {
                Some("UD-IQ4_XS")
            } else if normalized.ends_with("-q4ks") {
                Some("UD-Q4_K_S")
            } else if normalized.ends_with("-q4km") {
                Some("UD-Q4_K_M")
            } else if normalized.ends_with("-q4xl") {
                Some("UD-Q4_K_XL")
            } else if normalized.ends_with("-q5km") {
                Some("UD-Q5_K_M")
            } else {
                None
            };
            let quant = normalize_qwen4_quant(quant_override.or(inferred).unwrap_or("UD-Q3_K_XL"))?;
            let (filename, slug_key, ram_note, ctx, fallbacks): (
                &str,
                &str,
                &str,
                u32,
                &[&str],
            ) = match quant.as_str() {
                "UD-IQ2_XS" => (
                    "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
                    "iq2xs",
                    "12.1 GB core + 10.7 GB CPU Engram · 24 GB RAM or 16 GB GPU",
                    131_072,
                    &["kern-qwen4-iq2xs-core", "kern-qwen4-q2xl-core"],
                ),
                "UD-IQ2_M" => (
                    "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf",
                    "iq2m",
                    "14.1 GB core + 10.7 GB CPU Engram · 24 GB Macs",
                    32_768,
                    &["kern-qwen4-iq2m-core", "kern-qwen4-iq2xs-core", "kern-qwen4-q2xl-core"],
                ),
                "UD-Q2_K_XL" => (
                    "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
                    "q2xl",
                    "15.1 GB core + 10.7 GB CPU Engram · 24 GB Macs",
                    32_768,
                    &["kern-qwen4-q2xl-core", "kern-qwen4-iq2xs-core", "kern-qwen4-iq2m-core"],
                ),
                "UD-IQ3_S" => (
                    "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                    "iq3s",
                    "17.1 GB core + 10.7 GB CPU Engram · 32 GB RAM or 24 GB GPU",
                    131_072,
                    &["kern-qwen4-iq3s-core", "kern-qwen4-q3xl-core", "kern-qwen4-iq2xs-core"],
                ),
                "UD-Q3_K_XL" => (
                    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                    "q3xl",
                    "18.0 GB core + 10.7 GB CPU Engram · 32-36 GB RAM or 24 GB GPU",
                    131_072,
                    &["kern-qwen4-q3xl-core", "kern-qwen4-iq4xs-core"],
                ),
                "UD-IQ4_XS" => (
                    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                    "iq4xs",
                    "19.1 GB core + 10.7 GB CPU Engram · 32 GB Macs (legacy v1)",
                    131_072,
                    &["kern-qwen4-iq4xs-core", "kern-qwen4-q3xl-core"],
                ),
                "UD-Q4_K_S" => (
                    "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                    "q4ks",
                    "21.1 GB core + 10.7 GB CPU Engram · 36 GB Macs",
                    131_072,
                    &["kern-qwen4-q4ks-core", "kern-qwen4-q3xl-core", "kern-qwen4-iq4xs-core"],
                ),
                "UD-Q4_K_M" => (
                    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                    "q4km",
                    "22.0 GB core + 10.7 GB CPU Engram · 36 GB+ Macs",
                    131_072,
                    &["kern-qwen4-q4km-core", "kern-qwen4-q3xl-core", "kern-qwen4-iq4xs-core"],
                ),
                "UD-Q4_K_XL" => (
                    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                    "q4xl",
                    "23.4 GB core + 10.7 GB CPU Engram · 48 GB+ RAM or 32 GB+ GPU",
                    131_072,
                    &["kern-qwen4-q4xl-core", "kern-qwen4-q3xl-core", "kern-qwen4-q4km-core", "kern-qwen4-iq4xs-core"],
                ),
                "UD-Q5_K_M" => (
                    "Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                    "q5km",
                    "25.2 GB core + 14.3 GB CPU Engram · 48-64 GB+ Macs",
                    131_072,
                    &["kern-qwen4-q5km-core", "kern-qwen4-q4xl-core", "kern-qwen4-q4km-core", "kern-qwen4-iq4xs-core"],
                ),
                _ => {
                    return Err(format!(
                        "Unsupported quant {quant:?} for kern@35B. Choose UD-IQ2_XS, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_S, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_S, UD-Q4_K_M, UD-Q4_K_XL, or UD-Q5_K_M."
                    ));
                }
            };
            let mut registry_slugs: Vec<String> = fallbacks.iter().map(|s| (*s).to_owned()).collect();
            let canonical_slug = format!("kern-qwen4-{slug_key}-core");
            if !registry_slugs.iter().any(|s| s == &canonical_slug) {
                registry_slugs.insert(0, canonical_slug);
            }
            Ok(ResolvedSpec::Model {
                id: "kern-qwen4".into(),
                profile_name: "kern-qwen4".into(),
                repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
                filename: filename.into(),
                registry_slugs,
                context_tokens: ctx,
                max_output_tokens: 16_384,
                ram_note: ram_note.into(),
            })
        }
        "kern@35b:nextjs16" | "kern-35b:nextjs16" | "kern@qwen4:nextjs16"
        | "kern-qwen4:nextjs16" => Ok(ResolvedSpec::Adapter {
            alias: "nextjs16-qwen4".into(),
            base_model: "kern-qwen4".into(),
            base_profile: "kern-qwen4".into(),
            repo: "MoxxyLabsAI/KERN-Qwen4-VELM-Modules".into(),
            filename: "Qwen4-35B-A3B-mod-nextjs16-jsts-v2-r64-F16.gguf".into(),
            registry_slugs: vec!["mod-nextjs16-jsts-qwen4".into()],
            workspace_files: Vec::new(),
            workspace_packages: vec!["next".into()],
            workspace_packs: Vec::new(),
        }),
        "kern@27b" | "kern-27b" | "kern@27b-q4" | "kern@27b-q3" | "kern@27b-q6" => {
            let inferred = if normalized.ends_with("-q3") {
                Some("Q3_K_M")
            } else if normalized.ends_with("-q6") {
                Some("Q6_K")
            } else {
                None
            };
            let quant = normalize_quant(quant_override.or(inferred).unwrap_or("Q4_K_M"))?;
            let (filename, ram_note) = match quant.as_str() {
                "Q4_K_M" => ("KERN-27B-Q4_K_M.gguf", "16.7 GB weights · ~20 GB RAM at 64K"),
                "Q3_K_M" => ("KERN-27B-Q3_K_M.gguf", "13.1 GB weights · ~15.8 GB RAM at 64K"),
                "Q6_K" => ("KERN-27B-Q6_K.gguf", "22.1 GB weights · 48 GB+ RAM at 64K"),
                _ => {
                    return Err(format!(
                        "Unsupported quant {quant:?} for kern@27B. Choose Q4_K_M, Q3_K_M, or Q6_K."
                    ));
                }
            };
            let registry_slugs = if quant == "Q3_K_M" {
                vec![
                    "kern-27b-q3".into(),
                    "kern-27b-q3_k_m".into(),
                    "kern-27b-v0.1".into(),
                    "kern-27b".into(),
                ]
            } else {
                vec![
                    format!("kern-27b-{}", quant.to_ascii_lowercase()),
                    "kern-27b-v0.1".into(),
                    "kern-27b".into(),
                ]
            };
            Ok(ResolvedSpec::Model {
                id: "kern-27b".into(),
                profile_name: "kern-27b".into(),
                repo: "MoxxyLabsAI/KERN-27B-GGUF".into(),
                filename: filename.into(),
                registry_slugs,
                context_tokens: 65_536,
                max_output_tokens: 8_192,
                ram_note: ram_note.into(),
            })
        }
        "kern@9b" | "kern-9b" => {
            let quant = normalize_quant(quant_override.unwrap_or("Q4_K_M"))?;
            if quant != "Q4_K_M" {
                return Err(format!(
                    "Unsupported quant {quant:?} for kern@9B. It ships as Q4_K_M."
                ));
            }
            Ok(ResolvedSpec::Model {
                id: "kern-9b".into(),
                profile_name: "kern-9b".into(),
                repo: "unsloth/Qwen3.5-9B-MTP-GGUF".into(),
                filename: "Qwen3.5-9B-Q4_K_M.gguf".into(),
                registry_slugs: vec![
                    "kern-9b-q4km-mtp-core".into(),
                    "kern-9b-q4km-mtp".into(),
                    "kern-9b-core".into(),
                    "kern-9b".into(),
                ],
                context_tokens: 65_536,
                max_output_tokens: 8_192,
                ram_note: "5.5 GB weights · 16 GB machines at 32K".into(),
            })
        }
        "kern@14b" | "kern-14b" | "kern@14b-q4" | "kern@14b-q6" => {
            let inferred = if normalized.ends_with("-q6") {
                Some("Q6_K")
            } else {
                None
            };
            let quant = normalize_quant(quant_override.or(inferred).unwrap_or("Q4_K_M"))?;
            let (filename, ram_note) = match quant.as_str() {
                "Q4_K_M" => ("KERN-14B-Q4_K_M.gguf", "8.4 GB weights · 16-24 GB laptops"),
                "Q6_K" => ("KERN-14B-Q6_K.gguf", "11.5 GB weights · 24 GB+ laptops"),
                _ => {
                    return Err(format!(
                        "Unsupported quant {quant:?} for kern@14B. Choose Q4_K_M or Q6_K."
                    ));
                }
            };
            Ok(ResolvedSpec::Model {
                id: "kern-14b".into(),
                profile_name: "kern-14b".into(),
                repo: "MoxxyLabsAI/KERN-14B-GGUF".into(),
                filename: filename.into(),
                registry_slugs: vec![
                    format!("kern-14b-{}", quant.to_ascii_lowercase()),
                    "kern-14b-compact".into(),
                    "kern-14b".into(),
                ],
                context_tokens: 32_768,
                max_output_tokens: 4_096,
                ram_note: ram_note.into(),
            })
        }
        "kern@27b:nextjs16" | "kern-27b:nextjs16" => Ok(ResolvedSpec::Adapter {
            alias: "nextjs16".into(),
            base_model: "kern-27b".into(),
            base_profile: "kern-27b".into(),
            repo: "MoxxyLabsAI/KERN-27B-VELM-Modules".into(),
            filename: "KERN-27B-mod-nextjs16-F16.gguf".into(),
            registry_slugs: vec![
                "mod-nextjs16-27b".into(),
                "mod-nextjs16-v2".into(),
                "mod-nextjs16".into(),
            ],
            workspace_files: Vec::new(),
            workspace_packages: vec!["next".into()],
            workspace_packs: Vec::new(),
        }),
        "kern@27b:polyglot-py" | "kern-27b:polyglot-py" | "kern@27b:python" => {
            Ok(ResolvedSpec::Adapter {
                alias: "polyglot-py".into(),
                base_model: "kern-27b".into(),
                base_profile: "kern-27b".into(),
                repo: "MoxxyLabsAI/KERN-27B-VELM-Modules".into(),
                filename: "KERN-27B-mod-swe-poly-jsts-py-F16.gguf".into(),
                registry_slugs: vec![
                    "mod-swe-python-v2".into(),
                    "mod-polyglot-py-v2".into(),
                    "mod-polyglot-py".into(),
                ],
                workspace_files: vec!["pyproject.toml".into(), "setup.py".into()],
                workspace_packages: Vec::new(),
                workspace_packs: Vec::new(),
            })
        }
        "kern@14b:nextjs16" | "kern-14b:nextjs16" => Ok(ResolvedSpec::Adapter {
            alias: "nextjs16-14b".into(),
            base_model: "kern-14b".into(),
            base_profile: "kern-14b".into(),
            repo: "MoxxyLabsAI/KERN-14B-VELM-Modules".into(),
            filename: "KERN-14B-mod-nextjs16-F16.gguf".into(),
            registry_slugs: vec!["mod-nextjs16-14b".into(), "mod-nextjs16".into()],
            workspace_files: Vec::new(),
            workspace_packages: vec!["next".into()],
            workspace_packs: Vec::new(),
        }),
        _ => Err(format!(
            "Unknown model spec {spec:?}. Run `turnq install --list` to see supported KERN models and adapters, or pass `hf:<org>/<repo>:<file.gguf>`."
        )),
    }
}

fn normalize_quant(raw: &str) -> Result<String, String> {
    let up = raw.trim().to_ascii_uppercase();
    if up.is_empty() {
        return Err("Quantization name cannot be empty.".into());
    }
    Ok(up)
}

fn normalize_qwen4_quant(raw: &str) -> Result<String, String> {
    let up = normalize_quant(raw)?;
    Ok(match up.as_str() {
        "IQ2XS" | "IQ2_XS" | "UD-IQ2_XS" => "UD-IQ2_XS".into(),
        "IQ2M" | "IQ2_M" | "UD-IQ2_M" => "UD-IQ2_M".into(),
        "Q2XL" | "Q2_K_XL" | "UD-Q2_K_XL" => "UD-Q2_K_XL".into(),
        "IQ3S" | "IQ3_S" | "UD-IQ3_S" => "UD-IQ3_S".into(),
        "Q3XL" | "Q3_K_XL" | "UD-Q3_K_XL" => "UD-Q3_K_XL".into(),
        "IQ4XS" | "IQ4_XS" | "UD-IQ4_XS" => "UD-IQ4_XS".into(),
        "Q4KS" | "Q4_K_S" | "UD-Q4_K_S" => "UD-Q4_K_S".into(),
        "Q4KM" | "Q4_K_M" | "UD-Q4_K_M" => "UD-Q4_K_M".into(),
        "Q4XL" | "Q4_K_XL" | "UD-Q4_K_XL" => "UD-Q4_K_XL".into(),
        "Q5KM" | "Q5_K_M" | "UD-Q5_K_M" => "UD-Q5_K_M".into(),
        _ => up,
    })
}

fn is_qwen4_bundle_spec(spec_lower: &str) -> bool {
    matches!(
        spec_lower,
        "kern@35b"
            | "kern-35b"
            | "kern@qwen4"
            | "kern-qwen4"
            | "kern@35b-iq2xs"
            | "kern@35b-iq2m"
            | "kern@35b-q2xl"
            | "kern@35b-iq3s"
            | "kern@35b-q3xl"
            | "kern@35b-iq4xs"
            | "kern@35b-q4ks"
            | "kern@35b-q4km"
            | "kern@35b-q4xl"
            | "kern@35b-q5km"
    )
}

fn qwen4_engram_args(shard_path: &str) -> Vec<String> {
    [
        "--ple",
        shard_path,
        "-ot",
        "per_layer_token_embd=CPU",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn has_explicit_qwen4_quant(spec_lower: &str, quant_override: Option<&str>) -> bool {
    quant_override.is_some()
        || !matches!(
            spec_lower,
            "kern@35b" | "kern-35b" | "kern@qwen4" | "kern-qwen4"
        )
}

fn select_qwen4_bundle_core_for_hardware<'a>(
    releases: &'a [portal::CatalogRelease],
    explicit_slugs: Option<&[String]>,
    ram_bytes: Option<u64>,
    vram_bytes: Option<u64>,
    spec: &str,
) -> Result<&'a portal::CatalogRelease, String> {
    if let Some(slugs) = explicit_slugs {
        let release = select_registry_release(slugs, releases).ok_or_else(|| {
            format!(
                "No approved release matching {spec:?} was found in your MoxxyLabs Registry catalog. Run `turnq adapter list` to inspect available releases, or pass `--from-file /path/to/model.gguf`."
            )
        })?;
        if let Some(primary) = slugs.first() {
            if !release.slug.eq_ignore_ascii_case(primary) {
                eprintln!(
                    "Requested {primary} is not published yet; using {}@{} instead ...",
                    release.slug, release.version
                );
            }
        }
        return Ok(release);
    }
    if let Some(core) = portal::qwen4_core_for_hardware(releases, ram_bytes, vram_bytes) {
        return Ok(core);
    }
    let effective_ram = match (ram_bytes, vram_bytes) {
        (Some(ram), Some(vram)) => Some(crate::hardware::model_memory_bytes(ram, Some(vram))),
        _ => ram_bytes,
    };
    if let Some(note) = portal::qwen4_memory_note(releases, effective_ram) {
        return Err(note);
    }
    Err(format!(
        "No approved Qwen4-35B-A3B release was found in your MoxxyLabs Registry catalog for {spec:?}. Run `turnq adapter list` to inspect available releases, or pass `--from-file /path/to/model.gguf`."
    ))
}

#[cfg(test)]
fn select_qwen4_bundle_core<'a>(
    releases: &'a [portal::CatalogRelease],
    explicit_slugs: Option<&[String]>,
    ram_bytes: Option<u64>,
    spec: &str,
) -> Result<&'a portal::CatalogRelease, String> {
    select_qwen4_bundle_core_for_hardware(releases, explicit_slugs, ram_bytes, None, spec)
}

fn install_qwen4_bundle(
    options: &InstallOptions,
    spec_lower: &str,
    cancel: &AtomicBool,
) -> Result<InstallResult, String> {
    let explicit_slugs = if has_explicit_qwen4_quant(spec_lower, options.quant.as_deref()) {
        match resolve_spec(&options.spec, options.quant.as_deref())? {
            ResolvedSpec::Model { registry_slugs, .. } => Some(registry_slugs),
            ResolvedSpec::Adapter { .. } => None,
        }
    } else {
        None
    };

    match portal::whoami() {
        Ok(w) if w.authenticated && !w.expired => {}
        _ => {
            return Err(format!(
                "KERN weights are private and distributed through the MoxxyLabs Registry ({}).\nRun `turnq login` first to authenticate with your workspace, then re-run `turnq install {}` (or pass `--from-file /path/to/model.gguf`).",
                portal::DEFAULT_PORTAL_URL,
                options.spec
            ));
        }
    }

    let catalog = portal::adapter_list(None)?;
    let core_release = select_qwen4_bundle_core_for_hardware(
        &catalog.releases,
        explicit_slugs.as_deref(),
        crate::provider::daemon::host_ram_bytes().filter(|_| !cfg!(test)),
        crate::gpu::primary_vram_bytes().filter(|_| !cfg!(test)),
        &options.spec,
    )?;

    if let Some(vram) = crate::gpu::primary_vram_bytes() {
        let vram_gib = vram as f64 / crate::hardware::GIB as f64;
        let core_gib = core_release.size_mb / 1024.0;
        if core_gib > 0.0 && core_gib + 1.5 > vram_gib {
            if crate::embedded_engine::supported_on_this_platform() {
                eprintln!(
                    "Note: {} ({:.1} GB) exceeds your {:.0} GB VRAM; TurnQ's built-in engine keeps hot experts on GPU and runs overflow experts in parallel on CPU.",
                    core_release.slug,
                    core_gib,
                    vram_gib.round()
                );
            } else {
                eprintln!(
                    "Note: {} ({:.1} GB) exceeds your {:.0} GB GPU, so part of it will offload to system RAM. For full GPU speed, pick a smaller quant or `turnq install kern@9B`.",
                    core_release.slug,
                    core_gib,
                    vram_gib.round()
                );
            }
        }
    }

    eprintln!(
        "Installing Qwen4 bundle: core {}@{} ({:.1} MB) ...",
        core_release.slug, core_release.version, core_release.size_mb
    );
    let pulled_core = portal::adapter_pull(
        &portal::PullOptions {
            spec: format!("{}@{}", core_release.slug, core_release.version),
            portal_override: None,
            dir: options.dir.clone(),
            pull_base: false,
            json: false,
        },
        cancel,
    )?;

    let engram_path = pulled_core
        .shard_pull
        .as_deref()
        .map(|shard| PathBuf::from(&shard.artifact_path));
    let engine_args: Vec<String> = pulled_core
        .shard_pull
        .as_deref()
        .map(|shard| qwen4_engram_args(&shard.artifact_path))
        .unwrap_or_default();

    let core_path = PathBuf::from(&pulled_core.artifact_path);
    let core_fname = core_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    let base_spec =
        infer_profile_spec_for_base(&pulled_core.slug, &pulled_core.base_model, core_fname);
    let engine_bin = options
        .engine
        .as_deref()
        .unwrap_or_else(|| crate::embedded_engine::default_engine_name());

    let mut result = register_in_config(
        &options.config_path,
        &base_spec,
        &core_path,
        &pulled_core.sha256,
        options.profile_override.as_deref(),
        engine_bin,
        options.set_default,
        &engine_args,
    )?;
    result.core_release = Some(format!("{}@{}", pulled_core.slug, pulled_core.version));
    result.engram_path = engram_path;

    let adapters = portal::qwen4_adapters(&catalog.releases);
    for rel in adapters {
        if cancel.load(Ordering::Relaxed) {
            return Err("Installation cancelled.".into());
        }
        eprintln!(
            "Installing bundled VELM adapter {}@{} ({:.1} MB) ...",
            rel.slug, rel.version, rel.size_mb
        );
        let pulled_adapter = portal::adapter_pull(
            &portal::PullOptions {
                spec: format!("{}@{}", rel.slug, rel.version),
                portal_override: None,
                dir: options.dir.clone(),
                pull_base: false,
                json: false,
            },
            cancel,
        )?;
        let Some(attached) = attach_pulled_adapter(
            &options.config_path,
            &pulled_adapter,
            Some(&result.profile_name),
            engine_bin,
        )?
        else {
            eprintln!(
                "Skipped {}@{}: it is not a LoRA file, and this TurnQ version cannot mount it.",
                pulled_adapter.slug, pulled_adapter.version
            );
            continue;
        };
        result.installed_adapters.push(attached.model_or_adapter);
    }
    if catalog
        .releases
        .iter()
        .any(|rel| portal::is_cartridge_slug(&rel.slug))
    {
        eprintln!(
            "Patch cartridges are added on demand: `turnq adapter list` shows them and `turnq pull SLUG` adds one."
        );
    }

    Config::load(Some(options.config_path.clone()))
        .map_err(|e| format!("Installed bundle but configuration validation failed: {e}"))?;

    Ok(result)
}

pub fn run(options: &InstallOptions, cancel: &AtomicBool) -> Result<InstallResult, String> {
    if let Some(engine) = options.engine.as_deref() {
        if crate::embedded_engine::is_builtin_engine(Path::new(engine))
            && !crate::embedded_engine::supported_on_this_platform()
        {
            return Err("TurnQ's built-in RustingStrata engine is only supported on Windows and Linux x86_64. On macOS Apple Silicon and Linux ARM64, omit `--engine` to use llama-server.".into());
        }
    }
    let spec_lower = options.spec.trim().to_ascii_lowercase();
    if options.from_file.is_none() && is_qwen4_bundle_spec(&spec_lower) {
        return install_qwen4_bundle(options, &spec_lower, cancel);
    }

    let auto_quant = if !cfg!(test)
        && options.quant.is_none()
        && options.from_file.is_none()
        && matches!(spec_lower.as_str(), "kern@27b" | "kern-27b")
        && crate::provider::daemon::prefers_compact_q3()
    {
        Some("Q3_K_M")
    } else {
        options.quant.as_deref()
    };
    let resolved = resolve_spec(&options.spec, auto_quant)?;
    let target_dir = match &options.dir {
        Some(dir) => dir.clone(),
        None => default_models_dir()?,
    };
    fs::create_dir_all(&target_dir).map_err(|e| {
        format!(
            "Cannot create model directory {}: {e}.",
            target_dir.display()
        )
    })?;

    let (repo, filename, registry_slugs) = match &resolved {
        ResolvedSpec::Model {
            repo,
            filename,
            registry_slugs,
            ..
        } => (repo.as_str(), filename.as_str(), registry_slugs.as_slice()),
        ResolvedSpec::Adapter {
            repo,
            filename,
            registry_slugs,
            ..
        } => (repo.as_str(), filename.as_str(), registry_slugs.as_slice()),
    };

    let (artifact_path, sha256, engine_args, companions) = if let Some(local_src) =
        &options.from_file
    {
        let canonical = local_src
            .canonical()
            .map_err(|e| format!("Cannot access local GGUF {}: {e}.", local_src.display()))?;
        let digest = verify_gguf_and_hash(&canonical, cancel)?;
        (canonical, digest, Vec::new(), Vec::new())
    } else if !registry_slugs.is_empty() {
        let dest = target_dir.join(filename);
        let is_split_core = registry_slugs
            .iter()
            .any(|s| portal::shard_slug(s).is_some());
        if dest.is_file() && !is_split_core {
            eprintln!("Using existing GGUF at {} ...", dest.display());
            let digest = verify_gguf_and_hash(&dest, cancel)?;
            (dest, digest, Vec::new(), Vec::new())
        } else {
            pull_from_moxxy_registry(registry_slugs, &options.spec, options.dir.clone(), cancel)?
        }
    } else {
        let dest = target_dir.join(filename);
        let digest = if dest.is_file() {
            eprintln!("Using existing GGUF at {} ...", dest.display());
            verify_gguf_and_hash(&dest, cancel)?
        } else {
            download_hf_gguf(repo, filename, &dest, &options.spec, cancel)?
        };
        (dest, digest, Vec::new(), Vec::new())
    };

    let engine = options
        .engine
        .as_deref()
        .unwrap_or_else(|| crate::embedded_engine::default_engine_name());
    let mut result = register_in_config(
        &options.config_path,
        &resolved,
        &artifact_path,
        &sha256,
        options.profile_override.as_deref(),
        engine,
        options.set_default,
        &engine_args,
    )?;
    // The LoRA adapters a model release recommends (never patch cartridges that copy the core).
    for adapter in &companions {
        if portal::is_base_model_slug(&adapter.slug) || portal::is_cartridge_slug(&adapter.slug) {
            continue;
        }
        if let Some(attached) = attach_or_explain(
            &options.config_path,
            adapter,
            Some(&result.profile_name),
            engine,
        ) {
            result.installed_adapters.push(attached.model_or_adapter);
        }
    }

    // Validate the resulting config through TurnQ's real Config parser.
    Config::load(Some(options.config_path.clone()))
        .map_err(|e| format!("Installed artifact but configuration validation failed: {e}"))?;

    Ok(result)
}

pub fn is_engine_on_path(engine: &str) -> bool {
    let p = Path::new(engine);
    if p.components().count() > 1 {
        return p.is_file();
    }
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| {
        let candidate = dir.join(engine);
        #[cfg(windows)]
        {
            candidate.is_file() || dir.join(format!("{engine}.exe")).is_file()
        }
        #[cfg(not(windows))]
        {
            candidate.is_file()
        }
    })
}

fn infer_profile_spec_for_base(slug: &str, base_model: &str, filename: &str) -> ResolvedSpec {
    let hint = format!("{slug} {base_model}").to_ascii_lowercase();
    if hint.contains("qwen4") {
        ResolvedSpec::Model {
            id: "kern-qwen4".into(),
            profile_name: "kern-qwen4".into(),
            repo: String::new(),
            filename: filename.to_owned(),
            registry_slugs: Vec::new(),
            // Hardware sizing clamps this per machine up to 128K.
            context_tokens: 131_072,
            max_output_tokens: 16_384,
            ram_note: "KERN Qwen4-35B-A3B".into(),
        }
    } else if hint.contains("14b") {
        ResolvedSpec::Model {
            id: "kern-14b".into(),
            profile_name: "kern-14b".into(),
            repo: String::new(),
            filename: filename.to_owned(),
            registry_slugs: Vec::new(),
            context_tokens: 32_768,
            max_output_tokens: 4_096,
            ram_note: "KERN-14B Compact".into(),
        }
    } else if crate::hardware::ModelFamily::from_hint(&hint, None)
        == crate::hardware::ModelFamily::Kern9B
    {
        ResolvedSpec::Model {
            id: "kern-9b".into(),
            profile_name: "kern-9b".into(),
            repo: String::new(),
            filename: filename.to_owned(),
            registry_slugs: Vec::new(),
            context_tokens: 65_536,
            max_output_tokens: 8_192,
            ram_note: "KERN-9B".into(),
        }
    } else {
        ResolvedSpec::Model {
            id: "kern-27b".into(),
            profile_name: "kern-27b".into(),
            repo: String::new(),
            filename: filename.to_owned(),
            registry_slugs: Vec::new(),
            context_tokens: 65_536,
            max_output_tokens: 8_192,
            ram_note: "KERN-27B Flagship".into(),
        }
    }
}

fn infer_adapter_spec(slug: &str, base_model: &str, filename: &str) -> ResolvedSpec {
    let lower = slug.to_ascii_lowercase();
    let is_14b = lower.contains("14b") || base_model.to_ascii_lowercase().contains("14b");
    let is_qwen4 = lower.contains("qwen4") || base_model.to_ascii_lowercase().contains("qwen4");
    let is_9b = crate::hardware::ModelFamily::from_hint(&format!("{lower} {base_model}"), None)
        == crate::hardware::ModelFamily::Kern9B;
    let base_id = if is_qwen4 {
        "kern-qwen4"
    } else if is_14b {
        "kern-14b"
    } else if is_9b {
        "kern-9b"
    } else {
        "kern-27b"
    };
    let (mut alias, workspace_files, workspace_packages) = if lower.contains("nextjs") {
        (
            if is_14b { "nextjs16-14b" } else { "nextjs16" }.to_owned(),
            Vec::new(),
            vec!["next".to_owned()],
        )
    } else if lower.contains("python") || lower.contains("polyglot-py") {
        (
            "polyglot-py".to_owned(),
            vec!["pyproject.toml".to_owned(), "setup.py".to_owned()],
            Vec::new(),
        )
    } else {
        (
            lower
                .trim_start_matches("mod-")
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '-'
                    }
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
    };
    // Aliases are shared by every profile, so a Qwen4 adapter keeps its own.
    if is_qwen4 && !alias.ends_with("qwen4") {
        alias.push_str("-qwen4");
    }
    if is_9b && !alias.contains("9b") {
        alias.push_str("-9b");
    }
    ResolvedSpec::Adapter {
        alias,
        base_model: base_id.to_owned(),
        base_profile: base_id.to_owned(),
        repo: String::new(),
        filename: filename.to_owned(),
        registry_slugs: Vec::new(),
        workspace_files,
        workspace_packages,
        workspace_packs: Vec::new(),
    }
}

/// The alias a pulled adapter release is registered under.
pub(crate) fn adapter_alias_for_slug(slug: &str) -> String {
    match infer_adapter_spec(slug, "", "") {
        ResolvedSpec::Adapter { alias, .. } => alias,
        ResolvedSpec::Model { id, .. } => id,
    }
}

/// The spec of a pulled adapter release. The doc packs its release recommends
/// are the workspaces it is mounted in.
fn pulled_adapter_spec(pulled: &portal::PullResult, filename: &str) -> ResolvedSpec {
    let mut spec = infer_adapter_spec(&pulled.slug, &pulled.base_model, filename);
    if let ResolvedSpec::Adapter {
        workspace_packs, ..
    } = &mut spec
    {
        for pack in &pulled.recommended_pack_pulls {
            if !workspace_packs.contains(&pack.pack_name) {
                workspace_packs.push(pack.pack_name.clone());
            }
        }
    }
    spec
}

/// Registers a pulled LoRA on `profile`, or on its base profile. `None` when the
/// artifact is not a GGUF LoRA, which the engine cannot mount.
fn attach_pulled_adapter(
    config_path: &Path,
    pulled: &portal::PullResult,
    profile: Option<&str>,
    engine: &str,
) -> Result<Option<InstallResult>, String> {
    let adapter_path = Path::new(&pulled.artifact_path);
    if !adapter_path.is_file() {
        return Ok(None);
    }
    if adapter_path.extension().and_then(|e| e.to_str()) != Some("gguf") {
        return match crate::cartridge::Patch::open(adapter_path)? {
            Some(patch) => mount_patch_cartridge(config_path, pulled, &patch).map(Some),
            None => Ok(None),
        };
    }
    let fname = adapter_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("adapter.gguf");
    let spec = pulled_adapter_spec(pulled, fname);
    register_in_config(
        config_path,
        &spec,
        adapter_path,
        &pulled.sha256,
        profile,
        engine,
        false,
        &[],
    )
    .map(Some)
}

/// Builds the model file a patch cartridge runs as, next to the cartridge, and
/// registers it under `[cartridges]` with the doc packs its release recommends.
fn mount_patch_cartridge(
    config_path: &Path,
    pulled: &portal::PullResult,
    patch: &crate::cartridge::Patch,
) -> Result<InstallResult, String> {
    let ResolvedSpec::Adapter {
        alias,
        base_model,
        base_profile,
        workspace_packs,
        ..
    } = pulled_adapter_spec(pulled, "")
    else {
        unreachable!("an adapter release resolves to an adapter spec");
    };
    let config = crate::config::Config::load(Some(config_path.to_path_buf()))?;
    let Some((base_file, base_sha)) = config.model_file(&base_model) else {
        return Err(format!(
            "Base model {base_model:?} is not installed yet. Install it first."
        ));
    };
    if !base_sha.is_some_and(|sha| sha.eq_ignore_ascii_case(patch.base_sha256())) {
        return Err(format!(
            "it was made for another file of {base_model} than the one installed (SHA-256 {}). Install that quantization of the model, then pull the cartridge again.",
            patch.base_sha256()
        ));
    }
    let base_sha = base_sha.unwrap_or_default().to_owned();
    let cartridge_path = Path::new(&pulled.artifact_path);
    let out = cartridge_path
        .parent()
        .zip(base_file.file_name())
        .map(|(dir, name)| dir.join(name))
        .ok_or("The cartridge or its base model has no usable path.")?;
    let done = config.cartridge_file(&alias, &base_sha, &pulled.sha256);
    let sha256 = match done {
        Some((file, sha256)) if file == out && out.is_file() => sha256.to_owned(),
        _ => {
            eprintln!(
                "Building the model file for {}@{} ...",
                pulled.slug, pulled.version
            );
            patch.apply(base_file, &out)?;
            verify_gguf_and_hash(&out, &AtomicBool::new(false))?
        }
    };
    let out_str = out.to_string_lossy().into_owned();
    crate::config_store::update(config_path, Some(&base_profile), |doc| {
        let cartridges = crate::config_store::ensure_table(doc, "cartridges");
        let mut table = Table::new();
        table["file"] = value(out_str.clone());
        table["base"] = value(base_model.clone());
        table["sha256"] = value(sha256.clone());
        table["base_sha256"] = value(base_sha.clone());
        table["patch_sha256"] = value(pulled.sha256.clone());
        let mut packs = Array::new();
        for name in &workspace_packs {
            packs.push(name.as_str());
        }
        table["packs"] = value(packs);
        cartridges.insert(&alias, Item::Table(table));
        Ok(())
    })?;
    if workspace_packs.is_empty() {
        eprintln!(
            "{}@{} names no doc packs, so TurnQ will not mount it in any project.",
            pulled.slug, pulled.version
        );
    }
    Ok(InstallResult {
        profile_name: base_profile,
        model_or_adapter: alias,
        artifact_path: out,
        sha256,
        config_path: config_path.to_path_buf(),
        is_adapter: true,
        core_release: None,
        engram_path: None,
        installed_adapters: Vec::new(),
    })
}

/// Like `attach_pulled_adapter`, and says on stderr why an adapter was left out.
fn attach_or_explain(
    config_path: &Path,
    pulled: &portal::PullResult,
    profile: Option<&str>,
    engine: &str,
) -> Option<InstallResult> {
    match attach_pulled_adapter(config_path, pulled, profile, engine) {
        Ok(Some(attached)) => Some(attached),
        Ok(None) => {
            eprintln!(
                "Skipped {}@{}: it is not a LoRA file, and this TurnQ version cannot mount it.",
                pulled.slug, pulled.version
            );
            None
        }
        Err(err) => {
            eprintln!(
                "{}@{} was downloaded but not added to your config: {err}",
                pulled.slug, pulled.version
            );
            None
        }
    }
}

/// Auto-register GGUF base models and VELM adapters downloaded via `turnq pull`
/// into `config.toml` so the user can immediately launch `turnq`.
pub fn register_pulled_result(
    config_path: &Path,
    pulled: &portal::PullResult,
) -> Result<Option<String>, String> {
    let mut configured_profile: Option<String> = None;

    // 1. Register base model first (either the pulled artifact itself or its auto-pulled base)
    let base_target: Option<&portal::PullResult> = if portal::is_base_model_slug(&pulled.slug) {
        Some(pulled)
    } else {
        pulled.base_model_pull.as_deref()
    };

    if let Some(base) = base_target {
        let base_path = Path::new(&base.artifact_path);
        // A split base runs only with its second shard, which the engine takes
        // by path and keeps out of GPU memory.
        let shard = base.shard_pull.as_deref().map(|shard| &shard.artifact_path);
        let whole = !portal::is_shard_slug(&base.slug)
            && (portal::shard_slug(&base.slug).is_none() || shard.is_some());
        let engine_args: Vec<String> = shard
            .map(|shard| qwen4_engram_args(shard))
            .unwrap_or_default();
        if base_path.extension().and_then(|e| e.to_str()) == Some("gguf")
            && base_path.is_file()
            && whole
        {
            let fname = base_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("adapter.gguf");
            let spec = infer_profile_spec_for_base(&base.slug, &base.base_model, fname);
            let default_engine = crate::embedded_engine::default_engine_name();
            let reg = register_in_config(
                config_path,
                &spec,
                base_path,
                &base.sha256,
                None,
                default_engine,
                true,
                &engine_args,
            )?;
            configured_profile = Some(reg.profile_name);
        }
    }

    // 2. If the primary pull is a GGUF LoRA adapter, register it onto its base profile
    if !portal::is_base_model_slug(&pulled.slug) {
        if let Some(reg) = attach_or_explain(
            config_path,
            pulled,
            None,
            crate::embedded_engine::default_engine_name(),
        ) {
            configured_profile = Some(reg.profile_name);
        }
    }

    // 3. Also register any recommended GGUF adapters pulled alongside a base model
    let companion_adapters = pulled.recommended_adapter_pulls.iter().chain(
        pulled
            .base_model_pull
            .as_deref()
            .into_iter()
            .flat_map(|b| b.recommended_adapter_pulls.iter()),
    );
    for adapter in companion_adapters {
        if portal::is_base_model_slug(&adapter.slug) {
            continue;
        }
        attach_or_explain(
            config_path,
            adapter,
            None,
            crate::embedded_engine::default_engine_name(),
        );
    }

    if configured_profile.is_some() {
        Config::load(Some(config_path.to_path_buf()))
            .map_err(|e| format!("Auto-configured profile failed validation: {e}"))?;
    }

    Ok(configured_profile)
}

/// Download (if missing), verify SHA-256, and attach the Apache-2.0 DFlash 2
/// speculative drafter (`Qwen3.8-27B-DFlash2-Q4_K_M.gguf`, 1.06 GB) to a
/// managed `llama.cpp` profile in `config.toml`.
pub fn enable_dflash2_on_profile(
    config_path: &Path,
    profile_name: &str,
    dir: Option<&Path>,
    cancel: &AtomicBool,
) -> Result<DFlashEnableResult, String> {
    let models_dir = match dir {
        Some(d) => d.to_path_buf(),
        None => default_models_dir()?,
    };
    fs::create_dir_all(&models_dir).map_err(|e| {
        format!(
            "Cannot create model directory {}: {e}.",
            models_dir.display()
        )
    })?;
    let draft_path = models_dir.join(DFLASH2_27B_FILE);
    let sha256 = if draft_path.is_file() {
        let actual = verify_gguf_and_hash(&draft_path, cancel)?;
        if actual.eq_ignore_ascii_case(DFLASH2_27B_SHA256) {
            actual
        } else {
            eprintln!("Existing DFlash 2 file checksum mismatch; re-downloading ...");
            let fresh = download_hf_gguf(
                DFLASH2_27B_REPO,
                DFLASH2_27B_FILE,
                &draft_path,
                "kern@27B:dflash2",
                cancel,
            )?;
            if !fresh.eq_ignore_ascii_case(DFLASH2_27B_SHA256) {
                let _ = fs::remove_file(&draft_path);
                return Err(format!(
                    "DFlash 2 SHA-256 mismatch: expected {DFLASH2_27B_SHA256}, got {fresh}."
                ));
            }
            fresh
        }
    } else {
        eprintln!(
            "Downloading DFlash 2 speculative drafter ({DFLASH2_27B_FILE}, 1.06 GB, Apache-2.0) ..."
        );
        let fresh = download_hf_gguf(
            DFLASH2_27B_REPO,
            DFLASH2_27B_FILE,
            &draft_path,
            "kern@27B:dflash2",
            cancel,
        )?;
        if !fresh.eq_ignore_ascii_case(DFLASH2_27B_SHA256) {
            let _ = fs::remove_file(&draft_path);
            return Err(format!(
                "DFlash 2 SHA-256 mismatch: expected {DFLASH2_27B_SHA256}, got {fresh}."
            ));
        }
        fresh
    };

    attach_dflash2_in_config(config_path, profile_name, &draft_path, &sha256)
}

fn attach_dflash2_in_config(
    config_path: &Path,
    profile_name: &str,
    draft_path: &Path,
    sha256: &str,
) -> Result<DFlashEnableResult, String> {
    if !config_path.is_file() {
        return Err(format!(
            "Cannot read configuration {}. Run `turnq pull` or `turnq setup` first.",
            config_path.display()
        ));
    }
    let draft_str = draft_path.to_string_lossy().into_owned();
    crate::config_store::update(config_path, Some(profile_name), |doc| {
        let profiles = doc
            .get_mut("profiles")
            .and_then(Item::as_table_mut)
            .ok_or("No [profiles] table found in config.toml.")?;
        let prof_tbl = profiles
            .get_mut(profile_name)
            .and_then(Item::as_table_mut)
            .ok_or_else(|| format!("Profile {profile_name:?} not found in config.toml."))?;
        if prof_tbl.get("provider").and_then(Item::as_str) != Some("llama.cpp") {
            return Err(format!(
                "Profile {profile_name:?} is not a managed llama.cpp profile."
            ));
        }
        let model_hint = prof_tbl
            .get("model")
            .and_then(Item::as_str)
            .unwrap_or_default();
        if crate::hardware::ModelFamily::from_hint(model_hint, None)
            == crate::hardware::ModelFamily::KernQwen4
        {
            return Err(
                "DFlash 2 is currently disabled for Qwen4-35B-A3B profiles: the bundled drafter targets KERN-27B, and no Apache-2.0 Qwen4 DFlash 2 drafter with upstream llama.cpp support is shipped yet."
                    .into(),
            );
        }
        prof_tbl["spec_type"] = value("draft-dflash");
        prof_tbl["spec_draft_model"] = value(draft_str.clone());
        prof_tbl["spec_draft_sha256"] = value(sha256.to_owned());
        prof_tbl["spec_draft_n_max"] = value(7_i64);
        Ok(())
    })
    .map_err(|e| format!("Updated DFlash 2 profile failed validation: {e}"))?;

    Ok(DFlashEnableResult {
        profile: profile_name.to_owned(),
        spec_type: "draft-dflash".into(),
        draft_path: draft_str,
        sha256: sha256.to_owned(),
        spec_draft_n_max: 7,
        config_path: config_path.display().to_string(),
    })
}

fn select_registry_release<'a>(
    preferred_slugs: &[String],
    releases: &'a [portal::CatalogRelease],
) -> Option<&'a portal::CatalogRelease> {
    for want in preferred_slugs {
        let want_l = want.to_ascii_lowercase();
        if let Some(exact) = releases
            .iter()
            .find(|r| r.slug.to_ascii_lowercase() == want_l)
        {
            return Some(exact);
        }
    }
    for want in preferred_slugs {
        let want_l = want.to_ascii_lowercase();
        if let Some(pref) = releases
            .iter()
            .find(|r| r.slug.to_ascii_lowercase().starts_with(&want_l))
        {
            return Some(pref);
        }
    }
    None
}

fn pull_from_moxxy_registry(
    preferred_slugs: &[String],
    spec: &str,
    dir: Option<PathBuf>,
    cancel: &AtomicBool,
) -> Result<(PathBuf, String, Vec<String>, Vec<portal::PullResult>), String> {
    match portal::whoami() {
        Ok(w) if w.authenticated && !w.expired => {}
        _ => {
            return Err(format!(
                "KERN weights are private and distributed through the MoxxyLabs Registry ({}).\nRun `turnq login` first to authenticate with your workspace, then re-run `turnq install {spec}` (or pass `--from-file /path/to/model.gguf`).",
                portal::DEFAULT_PORTAL_URL
            ));
        }
    }

    let catalog = portal::adapter_list(None)?;
    let release = select_registry_release(preferred_slugs, &catalog.releases).ok_or_else(|| {
        format!(
            "No approved release matching {spec:?} was found in your MoxxyLabs Registry catalog. Run `turnq adapter list` to inspect available releases, or pass `--from-file /path/to/model.gguf`."
        )
    })?;

    eprintln!(
        "Pulling private release {}@{} ({:.1} MB) from MoxxyLabs Registry ...",
        release.slug, release.version, release.size_mb
    );
    let pulled = portal::adapter_pull(
        &portal::PullOptions {
            spec: format!("{}@{}", release.slug, release.version),
            portal_override: None,
            dir,
            pull_base: false,
            json: false,
        },
        cancel,
    )?;

    let engine_args: Vec<String> = pulled
        .shard_pull
        .as_deref()
        .map(|shard| qwen4_engram_args(&shard.artifact_path))
        .unwrap_or_default();
    Ok((
        PathBuf::from(pulled.artifact_path),
        pulled.sha256,
        engine_args,
        pulled.recommended_adapter_pulls,
    ))
}

pub(crate) fn default_models_dir() -> Result<PathBuf, String> {
    if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .or_else(|| env::var_os("APPDATA"))
            .map(PathBuf::from)
            .map(|p| p.join("TurnQ").join("models"))
            .ok_or_else(|| "Cannot determine model directory; pass --dir PATH.".into())
    } else {
        env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
            .map(|p| p.join("turnq").join("models"))
            .ok_or_else(|| "Cannot determine model directory; pass --dir PATH.".into())
    }
}

fn verify_gguf_and_hash(path: &Path, cancel: &AtomicBool) -> Result<String, String> {
    let file =
        File::open(path).map_err(|e| format!("Cannot open GGUF file {}: {e}.", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = [0u8; 4];
    if reader.read_exact(&mut header).is_err() || &header != b"GGUF" {
        return Err(format!(
            "File {} is not a valid GGUF artifact (missing GGUF magic header).",
            path.display()
        ));
    }
    let mut hasher = Sha256::new();
    hasher.update(header);
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Installation cancelled.".into());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {} for SHA-256: {e}.", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let sha = crate::hex::encode(&hasher.finalize());
    crate::provider::record_verified_artifact(path, &sha);
    Ok(sha)
}

fn download_hf_gguf(
    repo: &str,
    filename: &str,
    dest: &Path,
    spec: &str,
    cancel: &AtomicBool,
) -> Result<String, String> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/{filename}");
    let hf_token = env::var("HF_TOKEN")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            env::var("HUGGING_FACE_HUB_TOKEN")
                .ok()
                .filter(|v| !v.trim().is_empty())
        });

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Cannot start download runtime: {e}."))?;

    let part_path = dest.with_extension("gguf.part");
    let label = format!("{repo}/{filename}");
    let url_clone = url.clone();
    let (sha, _bytes, _part_lock) = rt
        .block_on(crate::download::stream_resumable(
            move |_refresh| {
                let u = url_clone.clone();
                async move { Ok(u) }
            },
            &part_path,
            hf_token.as_deref(),
            &label,
            true,
            cancel,
        ))
        .map_err(|err| {
            let auth_or_missing =
                err.contains("HTTP 404") || err.contains("HTTP 401") || err.contains("HTTP 403");
            if auth_or_missing && repo.starts_with("MoxxyLabsAI/KERN-") {
                format!(
                    "Artifact {repo}/{filename} is not publicly available ({err}). Install from a local file with:\n  turnq install {spec} --from-file /path/to/{filename}\nOr set HF_TOKEN for private organization access."
                )
            } else if auth_or_missing {
                format!(
                    "Could not download {url} ({err}). Check the repository/filename or set HF_TOKEN for private repos."
                )
            } else {
                err
            }
        })?;

    let mut magic = [0u8; 4];
    let valid_gguf = File::open(&part_path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic == b"GGUF";
    if !valid_gguf {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "Downloaded stream from {url} is not a valid GGUF file."
        ));
    }

    crate::paths::replace_file(&part_path, dest)
        .map_err(|e| format!("Cannot move downloaded GGUF to {}: {e}.", dest.display()))?;
    crate::provider::record_verified_artifact(dest, &sha);
    Ok(sha)
}

#[allow(clippy::too_many_arguments)]
fn register_in_config(
    config_path: &Path,
    resolved: &ResolvedSpec,
    artifact_path: &Path,
    sha256: &str,
    profile_override: Option<&str>,
    engine: &str,
    set_default: bool,
    engine_args: &[String],
) -> Result<InstallResult, String> {
    let artifact_str = artifact_path.to_string_lossy().into_owned();
    let validate_profile = match resolved {
        ResolvedSpec::Model { profile_name, .. } => {
            profile_override.unwrap_or(profile_name.as_str()).to_owned()
        }
        ResolvedSpec::Adapter { base_profile, .. } => {
            profile_override.unwrap_or(base_profile.as_str()).to_owned()
        }
    };
    let (result, _) = crate::config_store::update(config_path, Some(&validate_profile), |doc| {
        let result = match resolved {
            ResolvedSpec::Model {
                id,
                profile_name,
                context_tokens,
                max_output_tokens,
                ..
            } => {
                let profile_key = profile_override.unwrap_or(profile_name.as_str()).to_owned();
                if set_default || doc.get("default_profile").is_none() {
                    doc["default_profile"] = value(profile_key.clone());
                }

                let models = crate::config_store::ensure_table(doc, "models");
                let mut model_tbl = Table::new();
                model_tbl["file"] = value(artifact_str.clone());
                model_tbl["sha256"] = value(sha256.to_owned());
                models.insert(id, Item::Table(model_tbl));

                // Keep previously installed VELM LoRA adapters compatible when the user
                // switches between approved quants (e.g. Q4_K_M <-> Q3_K_M) of the same base model.
                if let Some(adapters_tbl) = doc.get_mut("adapters").and_then(Item::as_table_mut) {
                    for (_, item) in adapters_tbl.iter_mut() {
                        if let Some(adapter_tbl) = item.as_table_mut() {
                            if adapter_tbl.get("base").and_then(Item::as_str) == Some(id.as_str()) {
                                adapter_tbl["base_sha256"] = value(sha256.to_owned());
                            }
                        }
                    }
                }

                let profiles = crate::config_store::ensure_table(doc, "profiles");
                let existing_adapters = profiles
                    .get(&profile_key)
                    .and_then(Item::as_table_like)
                    .and_then(|t| t.get("adapters"))
                    .cloned();
                let existing_routing = profiles
                    .get(&profile_key)
                    .and_then(Item::as_table_like)
                    .and_then(|t| t.get("lora_routing"))
                    .cloned();
                let existing_temperature = profiles
                    .get(&profile_key)
                    .and_then(Item::as_table_like)
                    .and_then(|t| t.get("temperature"))
                    .cloned();

                let model_bytes = artifact_path.metadata().ok().map(|m| m.len());
                let family = crate::hardware::ModelFamily::from_hint(id, model_bytes);
                let is_qwen4 = family == crate::hardware::ModelFamily::KernQwen4;
                let is_9b = family == crate::hardware::ModelFamily::Kern9B;
                let safe_ctx = if cfg!(test) {
                    (*context_tokens).min(family.native_max_context())
                } else {
                    crate::hardware::recommended_context_tokens(
                        crate::provider::daemon::context_memory_for_family(family),
                        model_bytes,
                        family,
                    )
                    .min(*context_tokens)
                };
                let default_spec =
                    crate::hardware::default_spec_for_artifact(artifact_path, family);
                let mut combined_extra_args = engine_args.to_vec();
                if is_qwen4 || is_9b {
                    let has_arg = |args: &[String], flag: &str| {
                        args.iter()
                            .any(|a| a == flag || a.starts_with(&format!("{flag}=")))
                    };
                    if !has_arg(&combined_extra_args, "--reasoning-budget") {
                        combined_extra_args.push("--reasoning-budget".into());
                        combined_extra_args.push("1024".into());
                    }
                    if !has_arg(&combined_extra_args, "--cache-ram") {
                        let cache_mib = crate::hardware::qwen4_cache_ram_mib(
                            crate::provider::daemon::host_ram_bytes(),
                        );
                        combined_extra_args.push("--cache-ram".into());
                        combined_extra_args.push(cache_mib.to_string());
                    }
                    // The sampling the KERN-9B benchmarks ran with.
                    if is_9b && !has_arg(&combined_extra_args, "--top-k") {
                        combined_extra_args.push("--top-k".into());
                        combined_extra_args.push("20".into());
                    }
                }
                let use_builtin_strata =
                    crate::embedded_engine::is_builtin_engine(Path::new(engine))
                        && crate::embedded_engine::supported_on_this_platform();
                let mut prof = Table::new();
                if use_builtin_strata {
                    prof["provider"] = value("strata");
                } else {
                    prof["provider"] = value("llama.cpp");
                    prof["engine"] = value(engine.to_owned());
                }
                prof["model"] = value(id.clone());
                prof["context_tokens"] = if is_qwen4 {
                    value("auto")
                } else {
                    value(safe_ctx as i64)
                };
                prof["max_output_tokens"] = value((*max_output_tokens).min(safe_ctx / 2) as i64);
                prof["tools"] = value(true);
                prof["coding_tools"] = value(true);
                prof["max_tool_output_bytes"] = value(16_384_i64);
                prof["cache_prompt"] = value(true);
                let tight_vram = !cfg!(test)
                    && use_builtin_strata
                    && crate::gpu::primary_vram_bytes()
                        .is_some_and(|v| (v as f64 / crate::hardware::GIB as f64) <= 6.5);
                prof["kv_cache_type"] = value(if tight_vram { "q4_0" } else { "q8_0" });
                if let Some(temp) = existing_temperature {
                    prof.insert("temperature", temp);
                } else if is_qwen4 {
                    prof["temperature"] = value(crate::config::KERN_QWEN4_DEFAULT_TEMPERATURE);
                } else if is_9b {
                    prof["temperature"] = value(crate::config::KERN_9B_DEFAULT_TEMPERATURE);
                }
                prof["reasoning"] = value(if is_qwen4 || is_9b { "on" } else { "off" });
                if let Some((spec, n_max)) = default_spec {
                    prof["spec_type"] = value(spec);
                    if let Some(n_max) = n_max {
                        prof["spec_draft_n_max"] = value(n_max as i64);
                    }
                }
                if !combined_extra_args.is_empty() {
                    prof["extra_args"] = value(combined_extra_args.iter().collect::<Array>());
                }
                if let Some(adapters) = existing_adapters {
                    prof.insert("adapters", adapters);
                }
                if let Some(routing) = existing_routing {
                    prof.insert("lora_routing", routing);
                }
                profiles.insert(&profile_key, Item::Table(prof));

                InstallResult {
                    profile_name: profile_key,
                    model_or_adapter: id.clone(),
                    artifact_path: artifact_path.to_path_buf(),
                    sha256: sha256.to_owned(),
                    config_path: config_path.to_path_buf(),
                    is_adapter: false,
                    core_release: None,
                    engram_path: None,
                    installed_adapters: Vec::new(),
                }
            }
            ResolvedSpec::Adapter {
                alias,
                base_model,
                base_profile,
                workspace_files,
                workspace_packages,
                workspace_packs,
                ..
            } => {
                let profile_key = profile_override.unwrap_or(base_profile.as_str()).to_owned();
                let has_base = doc
                    .get("models")
                    .and_then(Item::as_table_like)
                    .is_some_and(|m| m.contains_key(base_model));
                if !has_base {
                    return Err(format!(
                        "Base model {base_model:?} is not installed yet. Install it first (e.g. `turnq install kern@27B`)."
                    ));
                }
                let base_sha = doc
                    .get("models")
                    .and_then(Item::as_table_like)
                    .and_then(|m| m.get(base_model))
                    .and_then(Item::as_table_like)
                    .and_then(|m| m.get("sha256"))
                    .and_then(Item::as_str)
                    .map(str::to_owned);

                let adapters = crate::config_store::ensure_table(doc, "adapters");
                let mut adapter_tbl = Table::new();
                adapter_tbl["file"] = value(artifact_str.clone());
                adapter_tbl["base"] = value(base_model.clone());
                adapter_tbl["sha256"] = value(sha256.to_owned());
                if let Some(bsha) = base_sha {
                    adapter_tbl["base_sha256"] = value(bsha);
                }
                adapters.insert(alias, Item::Table(adapter_tbl));

                let profiles = crate::config_store::ensure_table(doc, "profiles");
                let Some(profile_item) = profiles.get_mut(&profile_key) else {
                    return Err(format!(
                        "Profile {profile_key:?} does not exist yet. Install its base model first."
                    ));
                };
                let prof_tbl = profile_item
                    .as_table_mut()
                    .ok_or_else(|| format!("Profile {profile_key:?} is not a TOML table."))?;

                let mut list = prof_tbl
                    .get("adapters")
                    .and_then(Item::as_array)
                    .cloned()
                    .unwrap_or_default();
                if !list.iter().any(|v| v.as_str() == Some(alias.as_str())) {
                    list.push(alias.as_str());
                }
                prof_tbl["adapters"] = value(list);

                let by_packs_only = workspace_files.is_empty() && workspace_packages.is_empty();
                if !by_packs_only || !workspace_packs.is_empty() {
                    if !prof_tbl.contains_key("lora_routing") {
                        let mut routing = Table::new();
                        routing["default"] = value("off");
                        // A knowledge cartridge is picked from the project's
                        // manifest alone, never by the model.
                        routing["model_select"] = value(!by_packs_only);
                        prof_tbl.insert("lora_routing", Item::Table(routing));
                    }
                    if let Some(routing_tbl) = prof_tbl
                        .get_mut("lora_routing")
                        .and_then(Item::as_table_mut)
                    {
                        let rules = routing_tbl
                            .entry("rules")
                            .or_insert_with(|| Item::ArrayOfTables(ArrayOfTables::new()));
                        if let Some(aot) = rules.as_array_of_tables_mut() {
                            let already = aot.iter().any(|t| {
                                t.get("adapter").and_then(Item::as_str) == Some(alias.as_str())
                            });
                            if !already {
                                let mut rule = Table::new();
                                if !workspace_files.is_empty() {
                                    let mut files_arr = Array::new();
                                    for pat in workspace_files {
                                        files_arr.push(pat.as_str());
                                    }
                                    rule["files"] = value(files_arr);
                                }
                                if !workspace_packages.is_empty() {
                                    let mut packages = Array::new();
                                    for name in workspace_packages {
                                        packages.push(name.as_str());
                                    }
                                    rule["packages"] = value(packages);
                                }
                                if by_packs_only {
                                    let mut packs = Array::new();
                                    for name in workspace_packs {
                                        packs.push(name.as_str());
                                    }
                                    rule["packs"] = value(packs);
                                }
                                rule["adapter"] = value(alias.as_str());
                                rule["scale"] = value(1.0);
                                aot.push(rule);
                            }
                        }
                    }
                }

                InstallResult {
                    profile_name: profile_key,
                    model_or_adapter: alias.clone(),
                    artifact_path: artifact_path.to_path_buf(),
                    sha256: sha256.to_owned(),
                    config_path: config_path.to_path_buf(),
                    is_adapter: true,
                    core_release: None,
                    engram_path: None,
                    installed_adapters: Vec::new(),
                }
            }
        };
        Ok(result)
    })?;

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_kern_catalog_and_hf_specs() {
        let m35 = resolve_spec("kern@35B", None).unwrap();
        match m35 {
            ResolvedSpec::Model {
                id,
                filename,
                registry_slugs,
                context_tokens,
                ..
            } => {
                assert_eq!(id, "kern-qwen4");
                assert_eq!(filename, "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf");
                assert_eq!(
                    registry_slugs,
                    vec!["kern-qwen4-q3xl-core", "kern-qwen4-iq4xs-core"]
                );
                assert_eq!(context_tokens, 131_072);
            }
            _ => panic!("expected model"),
        }
        let m35_iq2 = resolve_spec("kern@35B", Some("iq2xs")).unwrap();
        match m35_iq2 {
            ResolvedSpec::Model {
                filename,
                registry_slugs,
                context_tokens,
                ..
            } => {
                assert_eq!(filename, "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf");
                assert_eq!(
                    registry_slugs,
                    vec!["kern-qwen4-iq2xs-core", "kern-qwen4-q2xl-core"]
                );
                assert_eq!(context_tokens, 131_072);
            }
            _ => panic!("expected model"),
        }
        let m35_q4 = resolve_spec("kern@35B", Some("q4km")).unwrap();
        match m35_q4 {
            ResolvedSpec::Model {
                filename,
                registry_slugs,
                context_tokens,
                ..
            } => {
                assert_eq!(filename, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
                assert_eq!(registry_slugs[0], "kern-qwen4-q4km-core");
                assert_eq!(context_tokens, 131_072);
            }
            _ => panic!("expected model"),
        }
        let m35_next = resolve_spec("kern@35B:nextjs16", None).unwrap();
        match m35_next {
            ResolvedSpec::Adapter {
                alias,
                base_model,
                registry_slugs,
                ..
            } => {
                assert_eq!(alias, "nextjs16-qwen4");
                assert_eq!(base_model, "kern-qwen4");
                assert_eq!(registry_slugs, vec!["mod-nextjs16-jsts-qwen4"]);
            }
            _ => panic!("expected adapter"),
        }

        let m27 = resolve_spec("kern@27B", None).unwrap();
        match m27 {
            ResolvedSpec::Model {
                id,
                filename,
                context_tokens,
                ..
            } => {
                assert_eq!(id, "kern-27b");
                assert_eq!(filename, "KERN-27B-Q4_K_M.gguf");
                assert_eq!(context_tokens, 65_536);
            }
            _ => panic!("expected model"),
        }

        let m27_q3 = resolve_spec("kern@27b", Some("q3_k_m")).unwrap();
        match m27_q3 {
            ResolvedSpec::Model { filename, .. } => {
                assert_eq!(filename, "KERN-27B-Q3_K_M.gguf");
            }
            _ => panic!("expected model"),
        }

        let m14 = resolve_spec("kern@14B", None).unwrap();
        match m14 {
            ResolvedSpec::Model { id, filename, .. } => {
                assert_eq!(id, "kern-14b");
                assert_eq!(filename, "KERN-14B-Q4_K_M.gguf");
            }
            _ => panic!("expected model"),
        }

        let adapter = resolve_spec("kern@27B:nextjs16", None).unwrap();
        match adapter {
            ResolvedSpec::Adapter {
                alias,
                base_model,
                workspace_files,
                workspace_packages,
                ..
            } => {
                assert_eq!(alias, "nextjs16");
                assert_eq!(base_model, "kern-27b");
                assert!(workspace_files.is_empty());
                assert_eq!(workspace_packages, vec!["next"]);
            }
            _ => panic!("expected adapter"),
        }

        let hf = resolve_spec("hf:MoxxyLabsAI/KERN-27B-GGUF:KERN-27B-Q4_K_M.gguf", None).unwrap();
        match hf {
            ResolvedSpec::Model { registry_slugs, .. } => assert!(registry_slugs.is_empty()),
            _ => panic!("expected model"),
        }
        assert!(resolve_spec("unknown@99B", None).is_err());

        let catalog = vec![
            portal::CatalogRelease {
                id: "1".into(),
                slug: "kern-27b-v0.1".into(),
                name: "KERN-27B".into(),
                version: "0.1.0".into(),
                base_model: "Qwen3.8-27B".into(),
                sha256: "a".into(),
                size_mb: 16560.0,
                scope: "global".into(),
                ..Default::default()
            },
            portal::CatalogRelease {
                id: "2".into(),
                slug: "mod-nextjs16-27b".into(),
                name: "Next.js 16".into(),
                version: "2.1.0".into(),
                base_model: "Qwen3.8-27B".into(),
                sha256: "b".into(),
                size_mb: 608.0,
                scope: "global".into(),
                ..Default::default()
            },
        ];
        let matched = select_registry_release(
            &[
                "kern-27b-q4_k_m".into(),
                "kern-27b-v0.1".into(),
                "kern-27b".into(),
            ],
            &catalog,
        );
        assert_eq!(matched.map(|r| r.slug.as_str()), Some("kern-27b-v0.1"));
    }

    #[test]
    fn installs_kern_9b_with_mtp_and_mounts_its_cartridges_by_doc_pack() {
        match resolve_spec("kern@9B", None).unwrap() {
            ResolvedSpec::Model {
                id,
                filename,
                registry_slugs,
                ..
            } => {
                assert_eq!(id, "kern-9b");
                assert_eq!(filename, "Qwen3.5-9B-Q4_K_M.gguf");
                assert_eq!(registry_slugs[0], "kern-9b-q4km-mtp-core");
            }
            ResolvedSpec::Adapter { .. } => panic!("expected model"),
        }
        assert!(resolve_spec("kern@9B", Some("Q6_K")).is_err());

        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-install-9b-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        fs::create_dir_all(&root).unwrap();
        let cfg_path = root.join("config.toml");
        // A GGUF header whose metadata declares one MTP layer.
        let key = b"qwen35.nextn_predict_layers";
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        header.extend(1u64.to_le_bytes());
        header.extend((key.len() as u64).to_le_bytes());
        header.extend(key);
        header.extend(4u32.to_le_bytes());
        header.extend(1u32.to_le_bytes());
        let base_gguf = root.join("Qwen3.5-9B-Q4_K_M.gguf");
        fs::write(&base_gguf, header).unwrap();

        let cancel = AtomicBool::new(false);
        let res = run(
            &InstallOptions {
                spec: "kern@9B".into(),
                config_path: cfg_path.clone(),
                profile_override: None,
                quant: None,
                dir: Some(root.join("models")),
                from_file: Some(base_gguf),
                engine: Some("llama-server".into()),
                set_default: true,
            },
            &cancel,
        )
        .unwrap();
        assert_eq!(res.profile_name, "kern-9b");
        let loaded = Config::load(Some(cfg_path.clone())).unwrap();
        let prof = &loaded.profiles["kern-9b"];
        assert_eq!(prof.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(prof.spec_draft_n_max, Some(6));
        assert_eq!(prof.temperature, Some(0.4));
        assert_eq!(prof.reasoning.as_deref(), Some("on"));
        for pair in [["--reasoning-budget", "1024"], ["--top-k", "20"]] {
            assert!(prof.extra_args.windows(2).any(|w| w == pair), "{pair:?}");
        }
        assert!(prof.extra_args.iter().any(|arg| arg == "--cache-ram"));

        let pack = |name: &str| portal::PackPullResult {
            slug: format!("pack-{name}"),
            pack_name: name.into(),
            version: "1.x".into(),
            ecosystem: "npm".into(),
            cards_count: 1,
            pack_path: String::new(),
            sig_path: String::new(),
            sha256: String::new(),
            bytes: 0,
            verified_ed25519: true,
            kid: String::new(),
            key_fingerprint_sha256: String::new(),
            provenance_id: String::new(),
            downloaded_at: String::new(),
            cached: false,
            recommended_lora: None,
            lora_pull: None,
            lora_note: None,
        };
        let release =
            |slug: &str, file: &Path, packs: Vec<portal::PackPullResult>| portal::PullResult {
                slug: slug.into(),
                version: "0.1.0".into(),
                base_model: "Qwen/Qwen3.5-9B (Q4_K_M)".into(),
                artifact_path: file.display().to_string(),
                manifest_path: root.join("manifest.json").display().to_string(),
                sha256: verify_gguf_and_hash(file, &cancel).unwrap_or_default(),
                bytes: 24,
                provenance_id: "prov-9b".into(),
                downloaded_at: "2026-12-23T02:00:00Z".into(),
                base_model_pull: None,
                base_model_note: None,
                shard_pull: None,
                recommended_pack_pulls: packs,
                recommended_adapter_pulls: Vec::new(),
                companion_notes: Vec::new(),
            };
        let lora = root.join("adapter.gguf");
        fs::write(&lora, b"GGUF fake cartridge bytes").unwrap();
        let cartridge = release(
            "mod-kern9b-domain-a",
            &lora,
            vec![pack("react19"), pack("vitest3")],
        );
        assert_eq!(
            register_pulled_result(&cfg_path, &cartridge)
                .unwrap()
                .as_deref(),
            Some("kern-9b")
        );
        let loaded = Config::load(Some(cfg_path.clone())).unwrap();
        let prof = &loaded.profiles["kern-9b"];
        assert_eq!(prof.adapters, vec!["kern9b-domain-a"]);
        loaded.backend(prof).unwrap();
        let text = fs::read_to_string(&cfg_path).unwrap();
        assert!(
            text.contains("packs = [\"react19\", \"vitest3\"]"),
            "{text}"
        );
        assert!(text.contains("model_select = false"), "{text}");

        // A file that is neither a LoRA nor a patch cartridge is left out.
        let patch = root.join("adapter.tar");
        fs::write(&patch, b"not a gguf").unwrap();
        let before = fs::read_to_string(&cfg_path).unwrap();
        let unmountable = release("mod-kern9b-esft-a", &patch, vec![pack("react19")]);
        assert_eq!(
            register_pulled_result(&cfg_path, &unmountable).unwrap(),
            None
        );
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), before);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_patch_cartridge_is_installed_as_a_patched_copy_of_its_base_file() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-install-patch-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        fs::create_dir_all(root.join("release")).unwrap();
        let cfg_path = root.join("config.toml");
        let mut base_bytes = b"GGUF".to_vec();
        base_bytes.extend(3u32.to_le_bytes());
        base_bytes.extend([0u8; 16]);
        base_bytes.extend((0..2048u32).map(|n| (n % 251) as u8));
        let source = root.join("Qwen3.5-9B-Q4_K_M.gguf");
        fs::write(&source, &base_bytes).unwrap();
        let cancel = AtomicBool::new(false);
        let base = run(
            &InstallOptions {
                spec: "kern@9B".into(),
                config_path: cfg_path.clone(),
                profile_override: None,
                quant: None,
                dir: Some(root.join("models")),
                from_file: Some(source),
                engine: Some("llama-server".into()),
                set_default: true,
            },
            &cancel,
        )
        .unwrap();

        let release = |file: &str, base_sha: &str, packs: &[&str]| {
            let archive = root.join("release").join(file);
            fs::write(
                &archive,
                crate::cartridge::tests::patch_archive(base_sha, &[(100, b"EXPERT")]),
            )
            .unwrap();
            portal::PullResult {
                slug: "mod-kern9b-esft-a".into(),
                version: "0.1.0".into(),
                base_model: "Qwen/Qwen3.5-9B (Q4_K_M)".into(),
                artifact_path: archive.display().to_string(),
                manifest_path: root.join("manifest.json").display().to_string(),
                sha256: "c0ffee".into(),
                bytes: 0,
                provenance_id: String::new(),
                downloaded_at: String::new(),
                base_model_pull: None,
                base_model_note: None,
                shard_pull: None,
                recommended_pack_pulls: packs
                    .iter()
                    .map(|name| portal::PackPullResult {
                        slug: format!("pack-{name}"),
                        pack_name: (*name).into(),
                        version: "1.x".into(),
                        ecosystem: "npm".into(),
                        cards_count: 1,
                        pack_path: String::new(),
                        sig_path: String::new(),
                        sha256: String::new(),
                        bytes: 0,
                        verified_ed25519: true,
                        kid: String::new(),
                        key_fingerprint_sha256: String::new(),
                        provenance_id: String::new(),
                        downloaded_at: String::new(),
                        cached: false,
                        recommended_lora: None,
                        lora_pull: None,
                        lora_note: None,
                    })
                    .collect(),
                recommended_adapter_pulls: Vec::new(),
                companion_notes: Vec::new(),
            }
        };

        // A cartridge made for another file of the model is not installed.
        let before = fs::read_to_string(&cfg_path).unwrap();
        let foreign = release("foreign.tar", "0000", &["react19"]);
        assert_eq!(register_pulled_result(&cfg_path, &foreign).unwrap(), None);
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), before);

        let cartridge = release("cartridge.tar", &base.sha256.to_uppercase(), &["react19"]);
        assert_eq!(
            register_pulled_result(&cfg_path, &cartridge)
                .unwrap()
                .as_deref(),
            Some("kern-9b")
        );
        let patched = root.join("release/Qwen3.5-9B-Q4_K_M.gguf");
        let mut expected = base_bytes.clone();
        expected[100..106].copy_from_slice(b"EXPERT");
        assert_eq!(fs::read(&patched).unwrap(), expected);
        assert_eq!(fs::read(&base.artifact_path).unwrap(), base_bytes);
        let loaded = Config::load(Some(cfg_path.clone())).unwrap();
        assert!(loaded.profiles["kern-9b"].adapters.is_empty());
        let (file, sha256) = loaded
            .cartridge_file("kern9b-esft-a", &base.sha256, "c0ffee")
            .expect("the cartridge is registered");
        assert_eq!(file, patched);
        assert_eq!(sha256, verify_gguf_and_hash(&patched, &cancel).unwrap());
        let text = fs::read_to_string(&cfg_path).unwrap();
        assert!(text.contains("packs = [\"react19\"]"), "{text}");

        // A second pull of the same release keeps the file it built.
        fs::write(&patched, b"GGUF kept").unwrap();
        register_pulled_result(&cfg_path, &cartridge).unwrap();
        assert_eq!(fs::read(&patched).unwrap(), b"GGUF kept");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn installs_local_gguf_and_adapter_into_valid_config() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-install-test-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        fs::create_dir_all(&root).unwrap();
        let base_gguf = root.join("KERN-27B-Q4_K_M.gguf");
        let lora_gguf = root.join("KERN-27B-mod-nextjs16-F16.gguf");
        let cfg_path = root.join("config.toml");
        fs::write(&base_gguf, b"GGUF fake base model bytes").unwrap();
        fs::write(&lora_gguf, b"GGUF fake adapter bytes").unwrap();

        let cancel = AtomicBool::new(false);
        let res = run(
            &InstallOptions {
                spec: "kern@27B".into(),
                config_path: cfg_path.clone(),
                profile_override: None,
                quant: None,
                dir: Some(root.join("models")),
                from_file: Some(base_gguf.clone()),
                engine: Some("llama-server".into()),
                set_default: true,
            },
            &cancel,
        )
        .unwrap();
        assert_eq!(res.profile_name, "kern-27b");
        assert!(!res.sha256.is_empty());

        let adapter_res = run(
            &InstallOptions {
                spec: "kern@27B:nextjs16".into(),
                config_path: cfg_path.clone(),
                profile_override: None,
                quant: None,
                dir: Some(root.join("models")),
                from_file: Some(lora_gguf.clone()),
                engine: None,
                set_default: false,
            },
            &cancel,
        )
        .unwrap();
        assert!(adapter_res.is_adapter);
        assert_eq!(adapter_res.model_or_adapter, "nextjs16");

        let loaded = Config::load(Some(cfg_path.clone())).unwrap();
        assert_eq!(loaded.default_profile.as_deref(), Some("kern-27b"));
        let prof = &loaded.profiles["kern-27b"];
        assert!(prof.coding_tools);
        assert_eq!(prof.kv_cache_type.as_deref(), Some("q8_0"));
        assert_eq!(prof.reasoning.as_deref(), Some("off"));
        assert_eq!(prof.spec_type.as_deref(), Some("ngram-simple"));
        assert_eq!(prof.adapters, vec!["nextjs16"]);
        assert!(prof.lora_routing.is_some());
        // Full backend + routing validation must succeed cleanly.
        loaded.backend(prof).unwrap();
        assert!(fs::read_to_string(root.join("config.toml"))
            .unwrap()
            .contains("packages = [\"next\"]"));

        // Also verify turnq pull auto-registration wires base + adapter into config.toml
        let cfg_pull = root.join("config_pull.toml");
        let pulled = portal::PullResult {
            slug: "mod-nextjs16-27b".into(),
            version: "2.1.0".into(),
            base_model: "Qwen3.8-27B".into(),
            artifact_path: lora_gguf.display().to_string(),
            manifest_path: root.join("manifest.json").display().to_string(),
            sha256: adapter_res.sha256.clone(),
            bytes: 24,
            provenance_id: "prov-1".into(),
            downloaded_at: "2026-12-03T18:00:00Z".into(),
            base_model_pull: Some(Box::new(portal::PullResult {
                slug: "kern-27b-v0.1".into(),
                version: "0.2.0".into(),
                base_model: "Qwen3.8-27B".into(),
                artifact_path: base_gguf.display().to_string(),
                manifest_path: root.join("base_manifest.json").display().to_string(),
                sha256: res.sha256.clone(),
                bytes: 25,
                provenance_id: "prov-0".into(),
                downloaded_at: "2026-12-03T18:00:00Z".into(),
                base_model_pull: None,
                base_model_note: None,
                shard_pull: None,
                recommended_pack_pulls: Vec::new(),
                recommended_adapter_pulls: Vec::new(),
                companion_notes: Vec::new(),
            })),
            base_model_note: None,
            shard_pull: None,
            recommended_pack_pulls: Vec::new(),
            recommended_adapter_pulls: Vec::new(),
            companion_notes: Vec::new(),
        };
        let prof_name = register_pulled_result(&cfg_pull, &pulled).unwrap();
        assert_eq!(prof_name.as_deref(), Some("kern-27b"));
        let loaded_pull = Config::load(Some(cfg_pull.clone())).unwrap();
        assert_eq!(loaded_pull.default_profile.as_deref(), Some("kern-27b"));
        let p2 = &loaded_pull.profiles["kern-27b"];
        assert_eq!(p2.adapters, vec!["nextjs16"]);
        let expected_provider = if crate::embedded_engine::supported_on_this_platform() {
            crate::config::ProviderKind::Strata
        } else {
            crate::config::ProviderKind::Llama
        };
        assert_eq!(p2.provider, expected_provider);
        loaded_pull.backend(p2).unwrap();

        // Verify DFlash 2 drafter wiring writes valid config.toml on a managed llama.cpp profile.
        let draft_gguf = root.join("Qwen3.8-27B-DFlash2-Q4_K_M.gguf");
        fs::write(&draft_gguf, b"GGUF fake dflash2 drafter").unwrap();
        let df_res =
            attach_dflash2_in_config(&cfg_path, "kern-27b", &draft_gguf, DFLASH2_27B_SHA256)
                .unwrap();
        assert_eq!(df_res.spec_type, "draft-dflash");
        assert_eq!(df_res.spec_draft_n_max, 7);
        let loaded_df = Config::load(Some(cfg_path.clone())).unwrap();
        let p3 = &loaded_df.profiles["kern-27b"];
        assert_eq!(p3.spec_type.as_deref(), Some("draft-dflash"));
        assert_eq!(p3.spec_draft_n_max, Some(7));
        assert_eq!(p3.spec_draft_sha256.as_deref(), Some(DFLASH2_27B_SHA256));
        loaded_df.backend(p3).unwrap();

        // Switching base quant (e.g. Q4 -> Q3) must refresh existing adapters' base_sha256
        // so previously installed VELM LoRAs stay valid without manual config edits.
        let q3_gguf = root.join("KERN-27B-Q3_K_M.gguf");
        fs::write(&q3_gguf, b"GGUF fake compact Q3 base model bytes").unwrap();
        let q3_sha = verify_gguf_and_hash(&q3_gguf, &cancel).unwrap();
        let q3_pull = portal::PullResult {
            slug: "kern-27b-q3".into(),
            version: "0.2.0".into(),
            base_model: "Qwen3.8-27B".into(),
            artifact_path: q3_gguf.display().to_string(),
            manifest_path: root.join("q3_manifest.json").display().to_string(),
            sha256: q3_sha.clone(),
            bytes: 37,
            provenance_id: "prov-q3".into(),
            downloaded_at: "2026-12-04T01:00:00Z".into(),
            base_model_pull: None,
            base_model_note: None,
            shard_pull: None,
            recommended_pack_pulls: Vec::new(),
            recommended_adapter_pulls: Vec::new(),
            companion_notes: Vec::new(),
        };
        register_pulled_result(&cfg_pull, &q3_pull).unwrap();
        let raw_q3 = fs::read_to_string(&cfg_pull).unwrap();
        assert!(raw_q3.contains(&format!("base_sha256 = \"{q3_sha}\"")));
        assert!(raw_q3.contains("KERN-27B-Q3_K_M.gguf"));
        let loaded_q3 = Config::load(Some(cfg_pull.clone())).unwrap();
        let p_q3 = &loaded_q3.profiles["kern-27b"];
        assert_eq!(p_q3.adapters, vec!["nextjs16"]);
        loaded_q3.backend(p_q3).unwrap();

        // A Qwen4 adapter brings a base in two shards. It gets its own model,
        // profile and adapter alias beside the 27B ones.
        let artifact = |name: &str, slug: &str, base_model: &str| {
            let path = root.join(name);
            fs::write(&path, format!("GGUF fake {name}")).unwrap();
            portal::PullResult {
                slug: slug.into(),
                version: "0.1.0".into(),
                base_model: base_model.into(),
                artifact_path: path.display().to_string(),
                manifest_path: root.join(format!("{name}.json")).display().to_string(),
                sha256: verify_gguf_and_hash(&path, &cancel).unwrap(),
                bytes: 1,
                provenance_id: String::new(),
                downloaded_at: String::new(),
                base_model_pull: None,
                base_model_note: None,
                shard_pull: None,
                recommended_pack_pulls: Vec::new(),
                recommended_adapter_pulls: Vec::new(),
                companion_notes: Vec::new(),
            }
        };
        let qwen4 = "Qwen/Qwen4-35B-A3B (Apache-2.0)";
        let engram = artifact("engram.gguf", "kern-qwen4-iq4xs-engram", qwen4);
        let mut core = artifact("core.gguf", "kern-qwen4-iq4xs-core", qwen4);
        let mut lora = artifact(
            "qwen4-lora.gguf",
            "mod-nextjs16-jsts-qwen4",
            "Qwen/Qwen4-35B-A3B (UD-IQ4_XS)",
        );

        // Neither a lone shard nor a core without its shard is a model to run.
        assert_eq!(register_pulled_result(&cfg_pull, &engram).unwrap(), None);
        assert_eq!(register_pulled_result(&cfg_pull, &core).unwrap(), None);

        core.shard_pull = Some(Box::new(engram.clone()));
        lora.base_model_pull = Some(Box::new(core));
        let profile = register_pulled_result(&cfg_pull, &lora).unwrap();
        assert_eq!(profile.as_deref(), Some("kern-qwen4"));
        let loaded = Config::load(Some(cfg_pull.clone())).unwrap();
        let prof = &loaded.profiles["kern-qwen4"];
        assert_eq!(prof.model, "kern-qwen4");
        assert!(prof.context_is_auto());
        assert_eq!(prof.temperature, Some(0.2));
        assert_eq!(prof.reasoning.as_deref(), Some("on"));
        assert_eq!(prof.adapters, vec!["nextjs16-qwen4"]);
        assert_eq!(
            prof.extra_args,
            [
                "--ple",
                engram.artifact_path.as_str(),
                "-ot",
                "per_layer_token_embd=CPU",
                "--load-mode",
                "mmap",
                "--lazy-mode",
                "on",
                "--reasoning-budget",
                "1024",
                "--cache-ram",
                "2048",
            ]
        );
        // Bundled 27B DFlash 2 drafter must be rejected on Qwen4 profiles.
        assert!(
            attach_dflash2_in_config(&cfg_pull, "kern-qwen4", &draft_gguf, DFLASH2_27B_SHA256)
                .is_err()
        );
        loaded.backend(prof).unwrap();
        assert!(loaded
            .referenced_artifact_paths()
            .contains(&PathBuf::from(&engram.artifact_path)));
        // The 27B profile and its adapter are as they were.
        let kept = &loaded.profiles["kern-27b"];
        assert_eq!(kept.adapters, vec!["nextjs16"]);
        assert!(kept.extra_args.is_empty());
        loaded.backend(kept).unwrap();

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn qwen4_bundle_picks_largest_published_core_for_ram_and_lists_all_qwen4_adapters() {
        let release = |slug: &str, base_model: &str, size_mb: f64| portal::CatalogRelease {
            id: slug.to_owned(),
            slug: slug.to_owned(),
            name: slug.to_owned(),
            version: "0.1.0".into(),
            base_model: base_model.to_owned(),
            sha256: "0".repeat(64),
            size_mb,
            scope: "global".into(),
            ..Default::default()
        };
        let gib = crate::hardware::GIB;
        let full_catalog = vec![
            release("kern-qwen4-iq2m-core", "Qwen4-35B-A3B", 14_398.0),
            release("kern-qwen4-iq4xs-core", "Qwen4-35B-A3B", 19_566.0),
            release("kern-qwen4-q4km-core", "Qwen4-35B-A3B", 22_568.0),
            release("kern-qwen4-q5km-core", "Qwen4-35B-A3B", 25_764.0),
            release("kern-qwen4-iq4xs-engram", "Qwen4-35B-A3B", 10_987.0),
            release("mod-nextjs16-jsts-qwen4", "Qwen4-35B-A3B", 87.0),
            release("mod-python-qwen4", "Qwen4-35B-A3B", 92.0),
            release("mod-fastify5-esft-qwen4", "Qwen4-35B-A3B", 1_040.0),
            release("mod-legacy-27b", "Qwen3.8-27B", 210.0),
        ];

        assert_eq!(
            select_qwen4_bundle_core(&full_catalog, None, Some(24 * gib), "kern@35B")
                .unwrap()
                .slug,
            "kern-qwen4-iq2m-core"
        );
        assert_eq!(
            select_qwen4_bundle_core(&full_catalog, None, Some(32 * gib), "kern@35B")
                .unwrap()
                .slug,
            "kern-qwen4-iq4xs-core"
        );
        assert_eq!(
            select_qwen4_bundle_core(&full_catalog, None, Some(36 * gib), "kern@35B")
                .unwrap()
                .slug,
            "kern-qwen4-q4km-core"
        );
        assert_eq!(
            select_qwen4_bundle_core(&full_catalog, None, Some(48 * gib), "kern@35B")
                .unwrap()
                .slug,
            "kern-qwen4-q5km-core"
        );
        assert!(
            select_qwen4_bundle_core(&full_catalog, None, Some(16 * gib), "kern@35B")
                .unwrap_err()
                .contains("does not fit")
        );

        // When only iq4xs is published in R2, a 48 GB machine picks iq4xs instead of 404ing.
        let partial_catalog = vec![
            release("kern-qwen4-iq4xs-core", "Qwen4-35B-A3B", 19_566.0),
            release("kern-qwen4-iq4xs-engram", "Qwen4-35B-A3B", 10_987.0),
            release("mod-nextjs16-jsts-qwen4", "Qwen4-35B-A3B", 87.0),
        ];
        assert_eq!(
            select_qwen4_bundle_core(&partial_catalog, None, Some(48 * gib), "kern@35B")
                .unwrap()
                .slug,
            "kern-qwen4-iq4xs-core"
        );

        // Adapter discovery gathers every published Qwen4 LoRA and excludes bases, shards, patch cartridges and 27B modules.
        let adapters: Vec<&str> = portal::qwen4_adapters(&full_catalog)
            .into_iter()
            .map(|r| r.slug.as_str())
            .collect();
        assert_eq!(
            adapters,
            vec!["mod-nextjs16-jsts-qwen4", "mod-python-qwen4"]
        );

        // Mixed legacy + UD3.5 catalog still selects each tier's recommended UD3.5 core
        // instead of being shadowed by slightly larger legacy v1 cores.
        let mixed_catalog = vec![
            release("kern-qwen4-iq2xs-core", "Qwen4-35B-A3B", 12_400.0),
            release("kern-qwen4-q2xl-core", "Qwen4-35B-A3B", 15_413.0),
            release("kern-qwen4-q3xl-core", "Qwen4-35B-A3B", 18_464.0),
            release("kern-qwen4-iq4xs-core", "Qwen4-35B-A3B", 19_566.0),
            release("kern-qwen4-q4xl-core", "Qwen4-35B-A3B", 23_931.0),
            release("kern-qwen4-q5km-core", "Qwen4-35B-A3B", 25_764.0),
            release("kern-qwen4-iq4xs-engram", "Qwen4-35B-A3B", 10_987.0),
        ];
        // Unified RAM tiers
        assert_eq!(
            select_qwen4_bundle_core_for_hardware(
                &mixed_catalog,
                None,
                Some(24 * gib),
                None,
                "kern@35B"
            )
            .unwrap()
            .slug,
            "kern-qwen4-iq2xs-core"
        );
        assert_eq!(
            select_qwen4_bundle_core_for_hardware(
                &mixed_catalog,
                None,
                Some(32 * gib),
                None,
                "kern@35B"
            )
            .unwrap()
            .slug,
            "kern-qwen4-q3xl-core"
        );
        assert_eq!(
            select_qwen4_bundle_core_for_hardware(
                &mixed_catalog,
                None,
                Some(48 * gib),
                None,
                "kern@35B"
            )
            .unwrap()
            .slug,
            "kern-qwen4-q4xl-core"
        );
        // Discrete GPU tiers under llama.cpp VRAM-resident sizing (16/24/32 GB):
        assert_eq!(
            portal::qwen4_core_for_hardware_with_engine(
                &mixed_catalog,
                Some(32 * gib),
                Some(16 * gib),
                false
            )
            .unwrap()
            .slug,
            "kern-qwen4-iq2xs-core"
        );
        assert_eq!(
            portal::qwen4_core_for_hardware_with_engine(
                &mixed_catalog,
                Some(32 * gib),
                Some(24 * gib),
                false
            )
            .unwrap()
            .slug,
            "kern-qwen4-q3xl-core"
        );
        assert_eq!(
            portal::qwen4_core_for_hardware_with_engine(
                &mixed_catalog,
                Some(32 * gib),
                Some(32 * gib),
                false
            )
            .unwrap()
            .slug,
            "kern-qwen4-q4xl-core"
        );
        // Discrete GPU tiers under built-in Strata hybrid MoE (6/16/24/32 GB):
        assert_eq!(
            portal::qwen4_core_for_hardware_with_engine(
                &mixed_catalog,
                Some(16 * gib),
                Some(6 * gib),
                true
            )
            .unwrap()
            .slug,
            "kern-qwen4-iq2xs-core"
        );
        assert_eq!(
            portal::qwen4_core_for_hardware_with_engine(
                &mixed_catalog,
                Some(32 * gib),
                Some(16 * gib),
                true
            )
            .unwrap()
            .slug,
            "kern-qwen4-q3xl-core"
        );
        assert_eq!(
            portal::qwen4_core_for_hardware_with_engine(
                &mixed_catalog,
                Some(32 * gib),
                Some(24 * gib),
                true
            )
            .unwrap()
            .slug,
            "kern-qwen4-q4xl-core"
        );
        // Platform default helper stays consistent with `supported_on_this_platform()`.
        let expected_16g = if crate::embedded_engine::supported_on_this_platform() {
            "kern-qwen4-q3xl-core"
        } else {
            "kern-qwen4-iq2xs-core"
        };
        assert_eq!(
            select_qwen4_bundle_core_for_hardware(
                &mixed_catalog,
                None,
                Some(32 * gib),
                Some(16 * gib),
                "kern@35B"
            )
            .unwrap()
            .slug,
            expected_16g
        );
        assert_eq!(
            select_qwen4_bundle_core_for_hardware(
                &mixed_catalog,
                None,
                Some(32 * gib),
                Some(32 * gib),
                "kern@35B"
            )
            .unwrap()
            .slug,
            "kern-qwen4-q4xl-core"
        );
        // Low host RAM (6 GB) cannot hold the CPU Engram + OS even with a 16 GB GPU.
        assert!(crate::hardware::on_card_memory_bytes(6 * gib, 16 * gib).is_none());
        assert!(select_qwen4_bundle_core_for_hardware(
            &mixed_catalog,
            None,
            Some(6 * gib),
            Some(16 * gib),
            "kern@35B"
        )
        .is_err());
    }

    #[test]
    fn qwen4_with_mtp_tensors_enables_draft_mtp_depth_2_automatically() {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let root =
            std::env::temp_dir().join(format!("turnq-qwen4-mtp-{:08x}", u32::from_ne_bytes(r)));
        fs::create_dir_all(&root).unwrap();
        let cfg_path = root.join("config.toml");

        // Build a minimal GGUF v3 header containing a Qwen4 `.nextn.` MTP tensor.
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(1u64.to_le_bytes()); // 1 tensor
        header.extend(0u64.to_le_bytes()); // 0 metadata
        let tname = b"blk.40.nextn.eh_proj.weight";
        header.extend((tname.len() as u64).to_le_bytes());
        header.extend(tname);
        header.extend(1u32.to_le_bytes());
        header.extend(4096u64.to_le_bytes());
        header.extend(0u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        let gguf = root.join("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf");
        fs::write(&gguf, header).unwrap();

        let cancel = AtomicBool::new(false);
        run(
            &InstallOptions {
                spec: "kern@35B".into(),
                config_path: cfg_path.clone(),
                profile_override: None,
                quant: Some("UD-Q3_K_XL".into()),
                dir: Some(root.join("models")),
                from_file: Some(gguf),
                engine: Some("llama-server".into()),
                set_default: true,
            },
            &cancel,
        )
        .unwrap();
        let loaded = Config::load(Some(cfg_path.clone())).unwrap();
        let prof = &loaded.profiles["kern-qwen4"];
        assert_eq!(prof.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(prof.spec_draft_n_max, Some(2));
        assert_eq!(
            prof.effective_preserve_thinking_for("kern-qwen4", None),
            Some(true)
        );
        let _ = fs::remove_dir_all(&root);
    }
}
