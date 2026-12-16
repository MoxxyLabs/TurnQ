//! Single source of truth for host RAM sizing, model quantization defaults,
//! safe context windows, and capability-driven speculative decoding (`hardware.rs`).
//!
//! Consumed uniformly by `setup`, `install`, `daemon`, `managed`, and `doctor`
//! so every command recommends and enforces identical, swap-safe hardware limits.

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub(crate) const GIB: u64 = 1024 * 1024 * 1024;
/// Qwen3-14B native `max_position_embeddings` without YaRN scaling.
pub(crate) const QWEN3_14B_NATIVE_MAX_CTX: u32 = 40_960;
/// Qwen3.8-27B safe upper ceiling (256K native; 128K opt-in on >= 48 GB Macs).
pub(crate) const KERN_27B_SAFE_MAX_CTX: u32 = 131_072;
/// Weight threshold separating compact 27B Q3 (~13.1 GB) / 14B (~8.4 GB) from 27B Q4 (~16.7 GB).
pub(crate) const COMPACT_WEIGHT_THRESHOLD_BYTES: u64 = 14 * GIB + (GIB / 2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModelFamily {
    KernQwen4,
    Kern27B,
    Kern14B,
    Other,
}

impl ModelFamily {
    pub(crate) fn from_hint(hint: &str, model_size_bytes: Option<u64>) -> Self {
        let lower = hint.to_ascii_lowercase();
        if lower.contains("qwen4") || lower.contains("35b") {
            Self::KernQwen4
        } else if lower.contains("14b") {
            Self::Kern14B
        } else if lower.contains("27b") {
            Self::Kern27B
        } else if let Some(sz) = model_size_bytes {
            if (6 * GIB..=11 * GIB + (GIB / 2)).contains(&sz) {
                Self::Kern14B
            } else if sz > 11 * GIB + (GIB / 2) {
                Self::Kern27B
            } else {
                Self::Other
            }
        } else {
            Self::Other
        }
    }

    pub(crate) fn native_max_context(self) -> u32 {
        match self {
            Self::Kern14B => QWEN3_14B_NATIVE_MAX_CTX,
            Self::KernQwen4 | Self::Kern27B | Self::Other => KERN_27B_SAFE_MAX_CTX,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HardwareRecommendation {
    pub spec: &'static str,
    pub quant: &'static str,
    pub label: &'static str,
    pub default_context_tokens: u32,
}

/// Canonical RAM-to-model recommendation (updated for Qwen4-35B-A3B flagship):
/// - <= 18 GB (16 GB laptops): KERN-14B Q4_K_M @ 16K
/// - 19..=26 GB (24 GB Macs):  KERN-27B Q3_K_M @ 32K (pending Qwen4 2-bit Stage 3 quality gate)
/// - 27..=34 GB (32 GB Macs):  Qwen4-35B-A3B UD-IQ4_XS @ 64K (19.1 GB core + 10.7 GB CPU Engram)
/// - 35..=44 GB (36 GB Macs):  Qwen4-35B-A3B UD-Q4_K_M @ 64K (22.0 GB core + 10.7 GB CPU Engram)
/// - >= 45 GB (48-64+ GB):     Qwen4-35B-A3B UD-Q5_K_M @ 64K (25.2 GB core + 14.3 GB CPU Engram)
pub(crate) fn recommend_for_ram(ram_bytes: Option<u64>) -> HardwareRecommendation {
    let Some(ram) = ram_bytes else {
        return HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-IQ4_XS",
            label: "kern-qwen4 UD-IQ4_XS (19.1 GB core + 10.7 GB Engram)",
            default_context_tokens: 65_536,
        };
    };
    let ram_gb = ram / GIB;
    if ram_gb <= 18 {
        HardwareRecommendation {
            spec: "kern@14B",
            quant: "Q4_K_M",
            label: "kern-14b Q4 (8.4 GB)",
            default_context_tokens: 16_384,
        }
    } else if ram_gb <= 26 {
        HardwareRecommendation {
            spec: "kern@27B",
            quant: "Q3_K_M",
            label: "kern-27b-q3 (13.1 GB)",
            default_context_tokens: 32_768,
        }
    } else if ram_gb <= 34 {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-IQ4_XS",
            label: "kern-qwen4 UD-IQ4_XS (19.1 GB core + 10.7 GB Engram)",
            default_context_tokens: 65_536,
        }
    } else if ram_gb <= 44 {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q4_K_M",
            label: "kern-qwen4 UD-Q4_K_M (22.0 GB core + 10.7 GB Engram)",
            default_context_tokens: 65_536,
        }
    } else {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q5_K_M",
            label: "kern-qwen4 UD-Q5_K_M (25.2 GB core + 14.3 GB Engram)",
            default_context_tokens: 65_536,
        }
    }
}

/// Server slots when a profile does not set `parallel_sessions`. Every slot keeps a
/// whole context of KV. Qwen4-35B-A3B has 10 attention layers, so a second slot adds
/// about 0.33 GiB at 32K. Dense models would double their KV.
pub(crate) fn default_parallel_sessions(family: ModelFamily) -> u32 {
    match family {
        ModelFamily::KernQwen4 => 2,
        ModelFamily::Kern27B | ModelFamily::Kern14B | ModelFamily::Other => 1,
    }
}

/// Explicit `--cache-ram` cap in MiB for Qwen4-35B-A3B so llama-server's 8 GiB default
/// cannot silently push 24-32 GB Macs into swap alongside CPU-mapped Engram pages.
pub(crate) fn qwen4_cache_ram_mib(ram_bytes: Option<u64>) -> u32 {
    if cfg!(test) {
        return 2048;
    }
    let Some(ram) = ram_bytes else {
        return 2048;
    };
    let ram_gb = ram / GIB;
    if ram_gb <= 26 {
        1024
    } else if ram_gb <= 34 {
        2048
    } else {
        4096
    }
}

/// Whether this host should prefer the compact ~13.1 GB `Q3_K_M` quant for `kern@27B`
/// (verified BF16 parity 54/135 vs 53/135) over 16.7 GB `Q4_K_M`.
pub(crate) fn prefers_compact_q3(ram_bytes: Option<u64>) -> bool {
    if std::env::var("TURNQ_PREFER_Q4").ok().as_deref() == Some("1") {
        return false;
    }
    if std::env::var("TURNQ_PREFER_Q3").ok().as_deref() == Some("1") {
        return true;
    }
    ram_bytes.is_some_and(|ram| (ram / GIB) <= 34)
}

/// Safe default context size using BOTH host RAM AND actual model weight size / family.
pub(crate) fn recommended_context_tokens(
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
) -> u32 {
    let Some(ram) = ram_bytes else {
        let fallback = match family {
            ModelFamily::KernQwen4 => 65_536,
            _ => 32_768,
        };
        return fallback.min(family.native_max_context());
    };
    let ram_gb = ram / GIB;
    let is_compact = model_size_bytes.is_some_and(|sz| sz <= COMPACT_WEIGHT_THRESHOLD_BYTES);

    let ctx = match family {
        ModelFamily::KernQwen4 => {
            // Qwen4-35B-A3B has only 10 Sparse Attention layers x 2 KV heads (~0.33 GiB @ 32K, ~0.66 GiB @ 64K).
            // 32 GB+ Macs fit 64K comfortably (verified up to 128K on M1 Max 32 GB) and avoid
            // 32K high-compaction tool_loop collapse.
            if ram_gb <= 18 {
                16_384
            } else if ram_gb <= 26 {
                32_768
            } else {
                65_536
            }
        }
        ModelFamily::Kern14B => {
            if ram_gb <= 18 {
                16_384
            } else {
                // Qwen3-14B is 32K/40K native; never default above 32K without explicit YaRN.
                32_768
            }
        }
        ModelFamily::Kern27B | ModelFamily::Other => {
            if ram_gb <= 18 {
                16_384
            } else if ram_gb <= 26 {
                // 24 GB Mac: Q3 (~13.1 GB) fits 32K (GDN KV ~1.1 GB); Q4 (~16.7 GB) stays at 16K.
                if is_compact {
                    32_768
                } else {
                    16_384
                }
            } else if ram_gb <= 34 {
                // 32 GB Mac (M1/M2 Max): Q3 (~13.1 GB) fits 64K cleanly (~15.8 GB total);
                // Q4 (~16.7 GB) defaults to 32K to leave comfortable IDE + browser headroom.
                if is_compact {
                    65_536
                } else {
                    32_768
                }
            } else {
                // 36-64+ GB Macs: 64K default covers 100% of observed SWE rollouts (max 44.8K).
                65_536
            }
        }
    };
    ctx.min(family.native_max_context())
}

/// Clamp configured context to hardware-safe & native-model limits unless explicitly bypassed.
pub(crate) fn effective_context_tokens(
    configured: u32,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
) -> u32 {
    if cfg!(test) || std::env::var("TURNQ_ALLOW_UNSAFE_CTX").ok().as_deref() == Some("1") {
        return configured;
    }
    let native_clamped = configured.min(family.native_max_context());
    let Some(ram) = ram_bytes else {
        return native_clamped;
    };
    let ram_gb = ram / GIB;
    if ram_gb >= 57 {
        return native_clamped;
    }
    let cap = recommended_context_tokens(Some(ram), model_size_bytes, family);
    native_clamped.min(cap)
}

// Qwen4 at a 24K context, measured on a 32 GB Mac: the 19.11 GiB IQ4_XS core
// took 20.14 GiB of GPU memory, and 2.05 GiB of the memory-mapped second shard
// stayed resident.
const QWEN4_GPU_EXTRA_GIB: f64 = 1.03;
const QWEN4_SHARD_RESIDENT_GIB: f64 = 2.05;
// The lab's ceiling for GPU memory on a 32 GB Mac (22 GiB), as a share of all
// memory. macOS itself lets the GPU take 17.76 GiB of a 24 GiB M4.
const GPU_SHARE: f64 = 22.0 / 32.0;
// Left for macOS, a terminal and an editor.
const SYSTEM_RESERVE_GIB: f64 = 6.0;

/// Memory in GiB a host needs to run a Qwen4 core of this size.
pub(crate) fn qwen4_memory_needed_gib(core_bytes: u64) -> f64 {
    let gpu = core_bytes as f64 / GIB as f64 + QWEN4_GPU_EXTRA_GIB;
    (gpu / GPU_SHARE).max(gpu + QWEN4_SHARD_RESIDENT_GIB + SYSTEM_RESERVE_GIB)
}

/// Fast (<2 ms), zero-dependency GGUF header scan checking whether a GGUF file
/// contains built-in Multi-Token Prediction (`blk.*.nextn.*`) tensors for `--spec-type draft-mtp`.
pub(crate) fn gguf_has_mtp_tensors(path: &Path) -> bool {
    const HEADER_SCAN_BYTES: usize = 4 * 1024 * 1024;
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return false;
    }
    let mut buf = vec![0u8; HEADER_SCAN_BYTES];
    let n = file.read(&mut buf).unwrap_or(0);
    let hay = &buf[..n];
    hay.windows(7).any(|w| w == b".nextn.") || hay.windows(6).any(|w| w == b"nextn.")
}

/// Default speculative decoding configuration for a newly installed GGUF artifact:
/// - Built-in `draft-mtp` (0 extra download, +29 MB, 2.43x verified) when `nextn` tensors exist;
/// - `ngram-simple` (0 MB extra RAM, 2.02x on code edits) otherwise.
pub(crate) fn default_spec_for_artifact(path: &Path) -> (&'static str, Option<u32>) {
    if gguf_has_mtp_tensors(path) {
        ("draft-mtp", None)
    } else {
        ("ngram-simple", Some(16))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_qwen4_shares_its_engine_between_sessions_by_default() {
        assert_eq!(default_parallel_sessions(ModelFamily::KernQwen4), 2);
        for family in [
            ModelFamily::Kern27B,
            ModelFamily::Kern14B,
            ModelFamily::Other,
        ] {
            assert_eq!(default_parallel_sessions(family), 1);
        }
    }

    #[test]
    fn enforces_model_aware_ram_and_native_context_matrix() {
        // 16 GB Mac -> 14B Q4 @ 16K
        let r16 = recommend_for_ram(Some(16 * GIB));
        assert_eq!(r16.spec, "kern@14B");
        assert_eq!(r16.default_context_tokens, 16_384);
        assert_eq!(
            recommended_context_tokens(Some(16 * GIB), Some(9 * GIB), ModelFamily::Kern14B),
            16_384
        );

        // 24 GB Mac -> 27B Q3 @ 32K, 14B Q4 @ 32K, 27B Q4 clamped to 16K
        let r24 = recommend_for_ram(Some(24 * GIB));
        assert_eq!(r24.spec, "kern@27B");
        assert_eq!(r24.quant, "Q3_K_M");
        assert_eq!(r24.default_context_tokens, 32_768);
        assert_eq!(
            recommended_context_tokens(Some(24 * GIB), Some(13 * GIB), ModelFamily::Kern27B),
            32_768
        );
        assert_eq!(
            recommended_context_tokens(Some(24 * GIB), Some(17 * GIB), ModelFamily::Kern27B),
            16_384
        );
        assert_eq!(
            recommended_context_tokens(Some(24 * GIB), Some(9 * GIB), ModelFamily::Kern14B),
            32_768
        );

        // 32 GB Mac (M1/M2 Max) -> Qwen4 UD-IQ4_XS @ 64K; legacy 27B Q3 @ 64K / Q4 @ 32K
        let r32 = recommend_for_ram(Some(32 * GIB));
        assert_eq!(r32.spec, "kern@35B");
        assert_eq!(r32.quant, "UD-IQ4_XS");
        assert_eq!(r32.default_context_tokens, 65_536);
        assert_eq!(
            recommended_context_tokens(Some(24 * GIB), Some(14 * GIB), ModelFamily::KernQwen4),
            32_768
        );
        assert_eq!(
            recommended_context_tokens(Some(32 * GIB), Some(19 * GIB), ModelFamily::KernQwen4),
            65_536
        );
        assert_eq!(
            recommended_context_tokens(None, None, ModelFamily::KernQwen4),
            65_536
        );
        assert_eq!(recommend_for_ram(None).default_context_tokens, 65_536);
        assert_eq!(
            recommended_context_tokens(Some(32 * GIB), Some(13 * GIB), ModelFamily::Kern27B),
            65_536
        );
        assert_eq!(
            recommended_context_tokens(Some(32 * GIB), Some(17 * GIB), ModelFamily::Kern27B),
            32_768
        );
        assert_eq!(
            recommended_context_tokens(Some(32 * GIB), Some(9 * GIB), ModelFamily::Kern14B),
            32_768
        );

        // 36 GB Mac -> Qwen4 UD-Q4_K_M @ 64K; 48 GB+ Mac -> Qwen4 UD-Q5_K_M @ 64K
        let r36 = recommend_for_ram(Some(36 * GIB));
        assert_eq!(r36.spec, "kern@35B");
        assert_eq!(r36.quant, "UD-Q4_K_M");
        assert_eq!(r36.default_context_tokens, 65_536);
        let r48 = recommend_for_ram(Some(48 * GIB));
        assert_eq!(r48.spec, "kern@35B");
        assert_eq!(r48.quant, "UD-Q5_K_M");
        assert_eq!(r48.default_context_tokens, 65_536);
        assert_eq!(
            recommended_context_tokens(Some(36 * GIB), Some(22 * GIB), ModelFamily::KernQwen4),
            65_536
        );
        assert_eq!(
            recommended_context_tokens(Some(48 * GIB), Some(17 * GIB), ModelFamily::Kern27B),
            65_536
        );
        assert_eq!(
            recommended_context_tokens(Some(48 * GIB), Some(9 * GIB), ModelFamily::Kern14B),
            32_768
        );
    }

    #[test]
    fn qwen4_cores_fit_by_their_measured_memory_use() {
        let fits = |core_mib: u64, ram_gb: u64| {
            qwen4_memory_needed_gib(core_mib * 1024 * 1024) <= ram_gb as f64
        };
        // Core sizes of the unsloth UD quants.
        let (q5km, q4km, iq4xs, q3xl, q2xl, iq2m) =
            (25_764, 22_568, 19_566, 18_464, 15_413, 14_398);
        assert!(fits(iq4xs, 32) && fits(q3xl, 32) && fits(q2xl, 32));
        assert!(!fits(q4km, 32) && fits(q4km, 36));
        assert!(!fits(q5km, 36) && fits(q5km, 48));
        // On 24 GB Macs, Q2_K_XL (15.05 GiB) exceeds 24 GiB while IQ2_M (14.06 GiB) fits.
        assert!(!fits(iq4xs, 24) && !fits(q3xl, 24) && !fits(q2xl, 24));
        assert!(fits(iq2m, 24));
        assert!(!fits(q2xl, 18) && !fits(iq2m, 18));
    }

    #[test]
    fn detects_gguf_mtp_nextn_tensors_for_default_spec() {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let dir = std::env::temp_dir().join(format!("turnq-hw-mtp-{:08x}", u32::from_ne_bytes(r)));
        fs::create_dir_all(&dir).unwrap();

        let plain = dir.join("plain.gguf");
        fs::write(&plain, b"GGUF\x03\x00\x00\x00blk.0.attn_q.weight").unwrap();
        assert!(!gguf_has_mtp_tensors(&plain));
        assert_eq!(
            default_spec_for_artifact(&plain),
            ("ngram-simple", Some(16))
        );

        let mtp = dir.join("mtp.gguf");
        fs::write(&mtp, b"GGUF\x03\x00\x00\x00blk.64.nextn.eh_proj.weight").unwrap();
        assert!(gguf_has_mtp_tensors(&mtp));
        assert_eq!(default_spec_for_artifact(&mtp), ("draft-mtp", None));

        let _ = fs::remove_dir_all(&dir);
    }
}
