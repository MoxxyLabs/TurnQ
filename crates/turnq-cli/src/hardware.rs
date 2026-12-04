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
    Kern27B,
    Kern14B,
    Other,
}

impl ModelFamily {
    pub(crate) fn from_hint(hint: &str, model_size_bytes: Option<u64>) -> Self {
        let lower = hint.to_ascii_lowercase();
        if lower.contains("14b") {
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
            Self::Kern27B | Self::Other => KERN_27B_SAFE_MAX_CTX,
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

/// Canonical RAM-to-model recommendation (Council Round 20):
/// - <= 18 GB (16 GB laptops): KERN-14B Q4_K_M @ 16K
/// - 19..=26 GB (24 GB Macs):  KERN-27B Q3_K_M @ 32K (14B Q4 @ 32K compact alternative)
/// - 27..=34 GB (32 GB Macs):  KERN-27B Q3_K_M @ 64K (~15.8 GB total RAM w/ GDN KV)
/// - >= 35 GB (36-64+ GB):     KERN-27B Q4_K_M @ 64K (128K explicit opt-in)
pub(crate) fn recommend_for_ram(ram_bytes: Option<u64>) -> HardwareRecommendation {
    let Some(ram) = ram_bytes else {
        return HardwareRecommendation {
            spec: "kern@27B",
            quant: "Q4_K_M",
            label: "kern-27b Q4 (16.7 GB)",
            default_context_tokens: 32_768,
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
            spec: "kern@27B",
            quant: "Q3_K_M",
            label: "kern-27b-q3 (13.1 GB)",
            default_context_tokens: 65_536,
        }
    } else {
        HardwareRecommendation {
            spec: "kern@27B",
            quant: "Q4_K_M",
            label: "kern-27b Q4 (16.7 GB)",
            default_context_tokens: 65_536,
        }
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
        return 32_768_u32.min(family.native_max_context());
    };
    let ram_gb = ram / GIB;
    let is_compact = model_size_bytes.is_some_and(|sz| sz <= COMPACT_WEIGHT_THRESHOLD_BYTES);

    let ctx = match family {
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

        // 32 GB Mac (M1/M2 Max) -> 27B Q3 @ 64K (~15.8 GB total!), 27B Q4 @ 32K, 14B @ 32K
        let r32 = recommend_for_ram(Some(32 * GIB));
        assert_eq!(r32.quant, "Q3_K_M");
        assert_eq!(r32.default_context_tokens, 65_536);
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

        // 36 GB & 48 GB+ Mac -> 27B Q4 @ 64K default, 14B still capped at 32K
        let r36 = recommend_for_ram(Some(36 * GIB));
        assert_eq!(r36.quant, "Q4_K_M");
        assert_eq!(r36.default_context_tokens, 65_536);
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
