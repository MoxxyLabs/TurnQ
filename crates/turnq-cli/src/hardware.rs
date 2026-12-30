//! Single source of truth for host RAM sizing, model quantization defaults,
//! safe context windows, and capability-driven speculative decoding (`hardware.rs`).
//!
//! Consumed uniformly by `setup`, `install`, `daemon`, `managed`, and `doctor`
//! so every command recommends and enforces identical, swap-safe hardware limits.

use std::fs::File;
use std::io::{BufReader, Read};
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
    Kern9B,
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
        } else if lower.contains("kern-9b")
            || lower.contains("kern@9b")
            || lower.contains("qwen3.5-9b")
        {
            Self::Kern9B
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
            Self::KernQwen4 | Self::Kern27B | Self::Kern9B | Self::Other => KERN_27B_SAFE_MAX_CTX,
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

/// Default model recommendation sized for the host's hardware:
/// - Unified memory (`primary_vram_bytes == None`, e.g. Apple Silicon): uses `recommend_for_ram`.
/// - Discrete GPU (`Some(vram)`):
///   - With TurnQ's built-in RustingStrata engine (Windows/Linux x64), hybrid
///     adaptive VRAM expert caching + parallel CPU MoE unlocks `kern@35B` down
///     to **6 GB VRAM + 16 GB system RAM** (`UD-IQ2_XS`), `UD-Q3_K_XL` on
///     16 GB VRAM + 24 GB+ RAM, and `UD-Q4_K_XL` on 24 GB+ VRAM.
///   - Without Strata (llama.cpp VRAM-resident fallback), recommends the best
///     model that fits inside the largest single card's VRAM without PCIe spill.
pub(crate) fn recommend_for_hardware(
    ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
) -> HardwareRecommendation {
    recommend_for_hardware_with_engine(
        ram_bytes,
        primary_vram_bytes,
        crate::embedded_engine::supported_on_this_platform(),
    )
}

pub(crate) fn recommend_for_hardware_with_engine(
    ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
    strata_hybrid: bool,
) -> HardwareRecommendation {
    let Some(vram) = primary_vram_bytes else {
        return recommend_for_ram(ram_bytes);
    };
    let vram_gib = vram as f64 / GIB as f64;
    // Qwen4 keeps its Engram shard out of VRAM via page cache or direct SSD reads.
    let ram_gib = ram_bytes.map(|ram| ram as f64 / GIB as f64);
    let ram_fits_engram_11g = ram_gib.is_none_or(|g| g >= 14.0);

    if strata_hybrid {
        if vram_gib < 5.5 || !ram_fits_engram_11g {
            return HardwareRecommendation {
                spec: "kern@9B",
                quant: "Q4_K_M",
                label: "kern-9b Q4_K_M (5.5 GB)",
                default_context_tokens: 32_768,
            };
        }
        if vram_gib < 14.5 {
            // 6 GB - 12 GB discrete GPUs: hot experts resident in VRAM, overflow experts in parallel on CPU.
            let default_context_tokens = if vram_gib < 10.0 { 32_768 } else { 65_536 };
            return HardwareRecommendation {
                spec: "kern@35B",
                quant: "UD-IQ2_XS",
                label: "kern-qwen4 UD-IQ2_XS (12.1 GB core + 10.7 GB Engram · 6-12 GB GPU hybrid)",
                default_context_tokens,
            };
        }
        if vram_gib < 22.0 {
            if ram_gib.is_some_and(|g| g < 22.0) {
                return HardwareRecommendation {
                    spec: "kern@35B",
                    quant: "UD-IQ2_XS",
                    label: "kern-qwen4 UD-IQ2_XS (12.1 GB core + 10.7 GB Engram)",
                    default_context_tokens: 65_536,
                };
            }
            return HardwareRecommendation {
                spec: "kern@35B",
                quant: "UD-Q3_K_XL",
                label: "kern-qwen4 UD-Q3_K_XL (18.0 GB core + 10.7 GB Engram · 16 GB GPU hybrid)",
                default_context_tokens: 65_536,
            };
        }
        if vram_gib < 28.0 && ram_gib.is_some_and(|g| g < 30.0) {
            return HardwareRecommendation {
                spec: "kern@35B",
                quant: "UD-Q3_K_XL",
                label: "kern-qwen4 UD-Q3_K_XL (18.0 GB core + 10.7 GB Engram)",
                default_context_tokens: 131_072,
            };
        }
        return HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q4_K_XL",
            label: "kern-qwen4 UD-Q4_K_XL (23.4 GB core + 10.7 GB Engram)",
            default_context_tokens: 131_072,
        };
    }

    if vram_gib < 14.5 || !ram_fits_engram_11g {
        HardwareRecommendation {
            spec: "kern@9B",
            quant: "Q4_K_M",
            label: "kern-9b Q4_K_M (5.5 GB)",
            default_context_tokens: 32_768,
        }
    } else if vram_gib < 20.5 {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-IQ2_XS",
            label: "kern-qwen4 UD-IQ2_XS (12.1 GB core + 10.7 GB Engram)",
            default_context_tokens: 65_536,
        }
    } else if vram_gib < 28.0 {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q3_K_XL",
            label: "kern-qwen4 UD-Q3_K_XL (18.0 GB core + 10.7 GB Engram)",
            default_context_tokens: 131_072,
        }
    } else {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q4_K_XL",
            label: "kern-qwen4 UD-Q4_K_XL (23.4 GB core + 10.7 GB Engram)",
            default_context_tokens: 131_072,
        }
    }
}

/// Registry core slug recommended for this hardware when `kern@35B` fits, or
/// `None` when the machine should use `kern@9B`.
pub(crate) fn recommended_qwen4_slug_with_engine(
    ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
    strata_hybrid: bool,
) -> Option<&'static str> {
    let rec = recommend_for_hardware_with_engine(ram_bytes, primary_vram_bytes, strata_hybrid);
    if !rec.spec.eq_ignore_ascii_case("kern@35B") {
        return None;
    }
    match rec.quant {
        "UD-IQ2_XS" => Some("kern-qwen4-iq2xs-core"),
        "UD-Q3_K_XL" => Some("kern-qwen4-q3xl-core"),
        "UD-Q4_K_XL" => Some("kern-qwen4-q4xl-core"),
        _ => None,
    }
}

/// Memory budget used to size context for a model family so VRAM-resident models
/// (like `kern@9B` on an 8-16 GB GPU with 64 GB system RAM) size their KV cache
/// against VRAM instead of spilling KV cache out of the GPU.
pub(crate) fn context_memory_for_family(
    ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
    family: ModelFamily,
) -> Option<u64> {
    if family == ModelFamily::Kern9B {
        if let Some(vram) = primary_vram_bytes {
            return Some(vram);
        }
    }
    match (ram_bytes, primary_vram_bytes) {
        (Some(ram), vram) => Some(model_memory_bytes(ram, vram)),
        (None, vram) => vram,
    }
}

pub(crate) fn context_memory_for_kern(
    ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
    spec: &str,
) -> Option<u64> {
    context_memory_for_family(
        ram_bytes,
        primary_vram_bytes,
        ModelFamily::from_hint(spec, None),
    )
}

/// Canonical RAM-to-model recommendation (Unsloth Dynamic v3.5 Qwen4-35B-A3B lineup):
/// - <= 18 GB (16 GB laptops): KERN-9B Q4_K_M with its MTP head @ 32K (5.5 GB)
/// - 19..=26 GB (24 GB Macs):  Qwen4-35B-A3B UD-IQ2_XS @ 128K (12.1 GB core + 10.7 GB CPU Engram)
/// - 27..=38 GB (32-36 GB):    Qwen4-35B-A3B UD-Q3_K_XL @ 128K (18.0 GB core + 10.7 GB CPU Engram)
/// - >= 39 GB (48-64+ GB):     Qwen4-35B-A3B UD-Q4_K_XL @ 128K (23.4 GB core + 10.7 GB CPU Engram)
pub(crate) fn recommend_for_ram(ram_bytes: Option<u64>) -> HardwareRecommendation {
    let Some(ram) = ram_bytes else {
        return HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q3_K_XL",
            label: "kern-qwen4 UD-Q3_K_XL (18.0 GB core + 10.7 GB Engram)",
            default_context_tokens: 65_536,
        };
    };
    let ram_gb = ram / GIB;
    if ram_gb <= 18 {
        HardwareRecommendation {
            spec: "kern@9B",
            quant: "Q4_K_M",
            label: "kern-9b Q4_K_M (5.5 GB)",
            default_context_tokens: 32_768,
        }
    } else if ram_gb <= 26 {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-IQ2_XS",
            label: "kern-qwen4 UD-IQ2_XS (12.1 GB core + 10.7 GB Engram)",
            default_context_tokens: 131_072,
        }
    } else if ram_gb <= 38 {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q3_K_XL",
            label: "kern-qwen4 UD-Q3_K_XL (18.0 GB core + 10.7 GB Engram)",
            default_context_tokens: 131_072,
        }
    } else {
        HardwareRecommendation {
            spec: "kern@35B",
            quant: "UD-Q4_K_XL",
            label: "kern-qwen4 UD-Q4_K_XL (23.4 GB core + 10.7 GB Engram)",
            default_context_tokens: 131_072,
        }
    }
}

/// Server slots when a profile does not set `parallel_sessions`. Every slot keeps a
/// whole context of KV. Qwen4-35B-A3B has 10 attention layers, so a second slot adds
/// about 0.33 GiB at 32K. Dense models would double their KV. When a second slot
/// does not fit at this context, the context wins and the engine keeps one slot.
#[cfg(test)]
pub(crate) fn default_parallel_sessions(
    family: ModelFamily,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    context_tokens: u32,
    kv_cache_type: Option<&str>,
) -> u32 {
    default_parallel_sessions_with_spec(
        family,
        ram_bytes,
        model_size_bytes,
        context_tokens,
        kv_cache_type,
        None,
    )
}

pub(crate) fn default_parallel_sessions_with_spec(
    family: ModelFamily,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    context_tokens: u32,
    kv_cache_type: Option<&str>,
    spec_type: Option<&str>,
) -> u32 {
    match (family, ram_bytes, model_size_bytes) {
        (ModelFamily::KernQwen4, Some(ram), Some(core))
            if !qwen4_fits_with_spec(ram, core, context_tokens, 2, kv_cache_type, spec_type) =>
        {
            1
        }
        (ModelFamily::KernQwen4, ..) => 2,
        (
            ModelFamily::Kern27B | ModelFamily::Kern14B | ModelFamily::Kern9B | ModelFamily::Other,
            ..,
        ) => 1,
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
            if let Some(core) = model_size_bytes {
                return qwen4_context_cap(ram, core, family.native_max_context(), 1, Some("q8_0"));
            }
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
        ModelFamily::Kern9B => {
            // Measured at 32K with MTP on a Mac mini M4 32 GB: 8.0 GiB peak, which
            // leaves a 16 GB machine about 8 GiB. 8 attention layers with 4 KV heads
            // add about 0.5 GiB per further 32K in q8_0.
            if ram_gb <= 18 {
                32_768
            } else {
                65_536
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

/// Context the profile setting `context_tokens = "auto"` resolves to: the largest
/// that fits this host, the model and its KV cache.
#[cfg(test)]
pub(crate) fn auto_context_tokens(
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
    kv_cache_type: Option<&str>,
    parallel_sessions: Option<u32>,
) -> u32 {
    auto_context_tokens_with_spec(
        ram_bytes,
        model_size_bytes,
        family,
        kv_cache_type,
        parallel_sessions,
        None,
    )
}

pub(crate) fn auto_context_tokens_with_spec(
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
    kv_cache_type: Option<&str>,
    parallel_sessions: Option<u32>,
    spec_type: Option<&str>,
) -> u32 {
    match (family, ram_bytes, model_size_bytes) {
        (ModelFamily::KernQwen4, Some(ram), Some(core)) => qwen4_context_cap_with_spec(
            ram,
            core,
            family.native_max_context(),
            parallel_sessions.unwrap_or(1),
            kv_cache_type,
            spec_type,
        ),
        _ => recommended_context_tokens(ram_bytes, model_size_bytes, family),
    }
}

pub(crate) fn auto_context_tokens_for_strata(
    ram_bytes: Option<u64>,
    vram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
    kv_cache_type: Option<&str>,
    parallel_sessions: Option<u32>,
    spec_type: Option<&str>,
) -> u32 {
    let effective_mem = match (ram_bytes, vram_bytes) {
        (Some(ram), vram) if family != ModelFamily::Kern9B => {
            Some(model_memory_bytes_for_strata(ram, vram))
        }
        _ => context_memory_for_family(ram_bytes, vram_bytes, family),
    };
    let mut ctx = auto_context_tokens_with_spec(
        effective_mem,
        model_size_bytes,
        family,
        kv_cache_type,
        parallel_sessions,
        spec_type,
    );
    // Keep hot MoE experts resident in VRAM on 6-16 GB cards instead of letting
    // KV cache crowd out the adaptive expert cache.
    if family == ModelFamily::KernQwen4 {
        if let Some(vram) = vram_bytes {
            let vram_gib = vram as f64 / GIB as f64;
            if vram_gib < 10.0 {
                ctx = ctx.min(32_768);
            } else if vram_gib < 22.0 {
                ctx = ctx.min(65_536);
            }
        }
    }
    ctx
}

/// Clamp configured context to hardware-safe & native-model limits unless explicitly bypassed.
pub(crate) fn effective_context_tokens(
    configured: u32,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
    kv_cache_type: Option<&str>,
    parallel_sessions: Option<u32>,
) -> u32 {
    effective_context_tokens_with_spec(
        configured,
        ram_bytes,
        model_size_bytes,
        family,
        kv_cache_type,
        parallel_sessions,
        None,
    )
}

pub(crate) fn effective_context_tokens_with_spec(
    configured: u32,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    family: ModelFamily,
    kv_cache_type: Option<&str>,
    parallel_sessions: Option<u32>,
    spec_type: Option<&str>,
) -> u32 {
    if cfg!(test) || std::env::var("TURNQ_ALLOW_UNSAFE_CTX").ok().as_deref() == Some("1") {
        return configured;
    }
    let native_clamped = configured.min(family.native_max_context());
    let Some(ram) = ram_bytes else {
        return native_clamped;
    };
    if let (ModelFamily::KernQwen4, Some(core)) = (family, model_size_bytes) {
        return qwen4_context_cap_with_spec(
            ram,
            core,
            native_clamped,
            parallel_sessions.unwrap_or(1),
            kv_cache_type,
            spec_type,
        );
    }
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
// Left for macOS, a terminal and an editor. The 24 GB tier core (UD-Q2_K_XL)
// has to fit a 24 GB machine at 32K under this.
const SYSTEM_RESERVE_GIB: f64 = 5.5;

// The 24K measurement used one slot with a q8_0 KV cache.
const QWEN4_MEASURED_CONTEXT: u32 = 24_576;
// K and V of 10 attention layers with 2 KV heads of 256 dims: 1.32 GiB per slot at 128K in q8_0.
const QWEN4_KV_VALUES_PER_TOKEN: f64 = 10.0 * 2.0 * 256.0 * 2.0;
/// Context sizes the hardware cap steps down through, largest first.
const CONTEXT_STEPS: [u32; 4] = [131_072, 65_536, 32_768, 16_384];

/// Memory in GiB a host needs to run a Qwen4 core of this size.
pub(crate) fn qwen4_memory_needed_gib(core_bytes: u64) -> f64 {
    let gpu = core_bytes as f64 / GIB as f64 + QWEN4_GPU_EXTRA_GIB;
    memory_needed_gib(gpu)
}

fn memory_needed_gib(gpu_gib: f64) -> f64 {
    (gpu_gib / GPU_SHARE).max(gpu_gib + QWEN4_SHARD_RESIDENT_GIB + SYSTEM_RESERVE_GIB)
}

// What the engine leaves free on a graphics card (1 GiB), plus the desktop's share.
const VRAM_MARGIN_GIB: f64 = 1.5;
// RustingStrata reserves 512 MiB (`--vram-margin 512`) and streams Engram rows out of VRAM.
const STRATA_VRAM_MARGIN_GIB: f64 = 0.5;
// A model that the card cannot hold entirely runs partly on the processor. It is
// then sized as on a 32 GB machine, which gets the verified UD-IQ4_XS.
const SHARED_MEMORY_CAP_GIB: f64 = 32.0;

/// The memory to size models by on a host whose graphics card has its own
/// memory: the size of a unified-memory machine that fits the same models, so
/// every sizing rule written for unified memory applies unchanged.
///
/// A model fits the card entirely when its GPU part is at most the card. The
/// engine keeps what the card cannot hold in system memory, so a model also
/// fits when its GPU part is at most the card plus the system memory left after
/// the reserve, up to `SHARED_MEMORY_CAP_GIB`. `memory_needed_gib` is inverted
/// for both amounts.
pub(crate) fn model_memory_bytes(ram_bytes: u64, vram_bytes: Option<u64>) -> u64 {
    model_memory_bytes_with_margin(
        ram_bytes,
        vram_bytes,
        VRAM_MARGIN_GIB,
        Some(SHARED_MEMORY_CAP_GIB),
    )
}

/// Strata hybrid memory budget using `--vram-margin 512` (0.5 GiB) without the
/// legacy 32 GiB llama.cpp shared-memory ceiling so 6 GB VRAM + 16 GB RAM fits
/// `UD-IQ2_XS` at 32K and 24 GB VRAM + 32 GB RAM fits `UD-Q4_K_XL` at 128K.
pub(crate) fn model_memory_bytes_for_strata(ram_bytes: u64, vram_bytes: Option<u64>) -> u64 {
    model_memory_bytes_with_margin(ram_bytes, vram_bytes, STRATA_VRAM_MARGIN_GIB, None)
}

fn model_memory_bytes_with_margin(
    ram_bytes: u64,
    vram_bytes: Option<u64>,
    vram_margin_gib: f64,
    shared_cap_gib: Option<f64>,
) -> u64 {
    let Some(vram) = vram_bytes else {
        return ram_bytes;
    };
    let gib = |bytes: u64| bytes as f64 / GIB as f64;
    let spare_ram = gib(ram_bytes) - QWEN4_SHARD_RESIDENT_GIB - SYSTEM_RESERVE_GIB;
    if spare_ram < 0.0 {
        return ram_bytes;
    }
    let card = (gib(vram) - vram_margin_gib).max(0.0);
    let on_card = memory_needed_gib(card);
    let raw_shared = memory_needed_gib(card + spare_ram);
    let shared = shared_cap_gib.map_or(raw_shared, |cap| raw_shared.min(cap));
    (on_card.max(shared) * GIB as f64) as u64
}

/// Unified-memory equivalent of models that fit entirely inside `vram_bytes`
/// without spilling weights over PCIe, provided host RAM still holds the CPU
/// Engram shard and OS reserve.
pub(crate) fn on_card_memory_bytes(ram_bytes: u64, vram_bytes: u64) -> Option<u64> {
    let gib = |bytes: u64| bytes as f64 / GIB as f64;
    let spare_ram = gib(ram_bytes) - QWEN4_SHARD_RESIDENT_GIB - SYSTEM_RESERVE_GIB;
    if spare_ram < 0.0 {
        return None;
    }
    let card = (gib(vram_bytes) - VRAM_MARGIN_GIB).max(0.0);
    Some((memory_needed_gib(card) * GIB as f64) as u64)
}

fn kv_bytes_per_value(kv_cache_type: Option<&str>) -> f64 {
    match kv_cache_type.map(str::to_ascii_lowercase).as_deref() {
        Some("q8_0" | "q8") => 34.0 / 32.0,
        Some("q5_1") => 24.0 / 32.0,
        Some("q5_0" | "q5") => 22.0 / 32.0,
        Some("q4_1") => 20.0 / 32.0,
        Some("q4_0" | "q4" | "iq4_nl" | "turbo4") => 18.0 / 32.0,
        Some("turbo3") => 14.0 / 32.0,
        Some("q2" | "turbo2") => 10.0 / 32.0,
        Some("f32") => 4.0,
        _ => 2.0,
    }
}

fn qwen4_kv_gib(context_tokens: u32, kv_cache_type: Option<&str>) -> f64 {
    f64::from(context_tokens) * QWEN4_KV_VALUES_PER_TOKEN * kv_bytes_per_value(kv_cache_type)
        / GIB as f64
}

// Extra GPU scratch budget when Qwen4's built-in `draft-mtp` head is active
// (`blk.40.nextn.*` weights are already included inside `core_bytes`).
const QWEN4_MTP_SCRATCH_GIB: f64 = 0.60;

fn qwen4_fits_with_spec(
    ram_bytes: u64,
    core_bytes: u64,
    context_tokens: u32,
    slots: u32,
    kv_cache_type: Option<&str>,
    spec_type: Option<&str>,
) -> bool {
    let mtp_extra = if spec_type == Some("draft-mtp") {
        QWEN4_MTP_SCRATCH_GIB
    } else {
        0.0
    };
    let gpu = core_bytes as f64 / GIB as f64 + QWEN4_GPU_EXTRA_GIB + mtp_extra
        - qwen4_kv_gib(QWEN4_MEASURED_CONTEXT, Some("q8_0"))
        + f64::from(slots.max(1)) * qwen4_kv_gib(context_tokens, kv_cache_type);
    memory_needed_gib(gpu) <= ram_bytes as f64 / GIB as f64
}

/// Largest context up to `limit` that fits a Qwen4 core serving `slots` sessions.
fn qwen4_context_cap(
    ram_bytes: u64,
    core_bytes: u64,
    limit: u32,
    slots: u32,
    kv_cache_type: Option<&str>,
) -> u32 {
    qwen4_context_cap_with_spec(ram_bytes, core_bytes, limit, slots, kv_cache_type, None)
}

fn qwen4_context_cap_with_spec(
    ram_bytes: u64,
    core_bytes: u64,
    limit: u32,
    slots: u32,
    kv_cache_type: Option<&str>,
    spec_type: Option<&str>,
) -> u32 {
    std::iter::once(limit)
        .chain(CONTEXT_STEPS.into_iter().filter(|&step| step < limit))
        .find(|&tokens| {
            qwen4_fits_with_spec(
                ram_bytes,
                core_bytes,
                tokens,
                slots,
                kv_cache_type,
                spec_type,
            )
        })
        .unwrap_or_else(|| limit.min(CONTEXT_STEPS[CONTEXT_STEPS.len() - 1]))
}

/// Whether a GGUF file carries a built-in Multi-Token Prediction head for
/// `--spec-type draft-mtp`: a `*.nextn_predict_layers` count above zero, or
/// `blk.*.nextn.*` tensors. The tensor names follow the tokenizer metadata
/// (10 MiB into a Qwen3.5 file), so the header is parsed, not sampled.
pub(crate) fn gguf_has_mtp_tensors(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    gguf_mtp_scan(&mut BufReader::with_capacity(1 << 16, file)).unwrap_or(false)
}

const GGUF_MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const GGUF_MAX_ENTRIES: u64 = 1 << 24;
const GGUF_MAX_ARRAY_DEPTH: u32 = 4;

fn gguf_mtp_scan(reader: &mut impl Read) -> Option<bool> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || gguf_u32(reader)? < 2 {
        return None;
    }
    let tensors = gguf_u64(reader)?;
    let metadata = gguf_u64(reader)?;
    if tensors > GGUF_MAX_ENTRIES || metadata > GGUF_MAX_ENTRIES {
        return None;
    }
    for _ in 0..metadata {
        let key = gguf_string(reader)?;
        let kind = gguf_u32(reader)?;
        if key.ends_with(b".nextn_predict_layers") && matches!(kind, 4 | 5) {
            if gguf_u32(reader)? > 0 {
                return Some(true);
            }
            continue;
        }
        gguf_skip_value(reader, kind, 0)?;
    }
    for _ in 0..tensors {
        let name = gguf_string(reader)?;
        if name.windows(7).any(|w| w == b".nextn.") {
            return Some(true);
        }
        let dims = gguf_u32(reader)?;
        // Dimensions, the tensor type and its offset.
        gguf_skip(reader, u64::from(dims) * 8 + 4 + 8)?;
    }
    Some(false)
}

fn gguf_u32(reader: &mut impl Read) -> Option<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).ok()?;
    Some(u32::from_le_bytes(buf))
}

fn gguf_u64(reader: &mut impl Read) -> Option<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

fn gguf_string(reader: &mut impl Read) -> Option<Vec<u8>> {
    let len = gguf_u64(reader)?;
    if len > GGUF_MAX_STRING_BYTES {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    reader.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn gguf_skip(reader: &mut impl Read, bytes: u64) -> Option<()> {
    (std::io::copy(&mut reader.take(bytes), &mut std::io::sink()).ok()? == bytes).then_some(())
}

fn gguf_skip_value(reader: &mut impl Read, kind: u32, depth: u32) -> Option<()> {
    match kind {
        0 | 1 | 7 => gguf_skip(reader, 1),
        2 | 3 => gguf_skip(reader, 2),
        4..=6 => gguf_skip(reader, 4),
        10..=12 => gguf_skip(reader, 8),
        8 => {
            let len = gguf_u64(reader)?;
            gguf_skip(reader, len)
        }
        9 if depth < GGUF_MAX_ARRAY_DEPTH => {
            let element = gguf_u32(reader)?;
            let count = gguf_u64(reader)?;
            match element {
                0 | 1 | 7 => gguf_skip(reader, count),
                2 | 3 => gguf_skip(reader, count.checked_mul(2)?),
                4..=6 => gguf_skip(reader, count.checked_mul(4)?),
                10..=12 => gguf_skip(reader, count.checked_mul(8)?),
                _ => {
                    for _ in 0..count {
                        gguf_skip_value(reader, element, depth + 1)?;
                    }
                    Some(())
                }
            }
        }
        _ => None,
    }
}

// Draft length for the KERN-9B MTP head. Paired runs on a Mac mini M4 32 GB
// (2026-12-22) decoded 36.3 tok/s at 6 and 33.7 at 3, against 18.1 without.
const KERN_9B_MTP_DRAFT_N_MAX: u32 = 6;
// Draft length for Qwen4-35B-A3B UD3.5's Dec 7 built-in MTP head (1.57x decode
// speedup at 78.0% acceptance on RTX 6000 Ada, 2026-12-28).
const KERN_QWEN4_MTP_DRAFT_N_MAX: u32 = 2;

/// Default speculative decoding configuration for a newly installed GGUF artifact:
/// - Built-in `draft-mtp` when `nextn` tensors exist (depth 6 for KERN-9B, depth 2 for Qwen4);
/// - `None` for Qwen4 without MTP (ngram-simple decoded 6% slower in paired M4 runs);
/// - `ngram-simple` (0 MB extra RAM) for other families without MTP.
pub(crate) fn default_spec_for_artifact(
    path: &Path,
    family: ModelFamily,
) -> Option<(&'static str, Option<u32>)> {
    if gguf_has_mtp_tensors(path) {
        let n_max = match family {
            ModelFamily::Kern9B => Some(KERN_9B_MTP_DRAFT_N_MAX),
            ModelFamily::KernQwen4 => Some(KERN_QWEN4_MTP_DRAFT_N_MAX),
            _ => None,
        };
        Some(("draft-mtp", n_max))
    } else if family == ModelFamily::KernQwen4 {
        None
    } else {
        Some(("ngram-simple", Some(16)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_qwen4_shares_its_engine_between_sessions_by_default() {
        assert_eq!(
            default_parallel_sessions(ModelFamily::KernQwen4, None, None, 131_072, None),
            2
        );
        for family in [
            ModelFamily::Kern27B,
            ModelFamily::Kern14B,
            ModelFamily::Kern9B,
            ModelFamily::Other,
        ] {
            assert_eq!(
                default_parallel_sessions(family, Some(64 * GIB), Some(9 * GIB), 32_768, None),
                1
            );
        }
    }

    #[test]
    fn auto_context_picks_the_largest_that_fits_and_drops_the_second_slot_first() {
        let mib = |n: u64| n * 1024 * 1024;
        let q8 = Some("q8_0");
        let (q5km, q4km, iq4xs, q3xl, q2xl, iq2m) = (
            mib(25_764),
            mib(22_568),
            mib(19_566),
            mib(18_464),
            mib(15_413),
            mib(14_398),
        );
        let auto = |ram_gb: u64, core: u64, kv: Option<&str>| {
            auto_context_tokens(
                Some(ram_gb * GIB),
                Some(core),
                ModelFamily::KernQwen4,
                kv,
                None,
            )
        };
        let slots = |ram_gb: u64, core: u64, ctx: u32| {
            default_parallel_sessions(
                ModelFamily::KernQwen4,
                Some(ram_gb * GIB),
                Some(core),
                ctx,
                q8,
            )
        };

        // 32 GB with the verified IQ4_XS core: 128K for one session, not two.
        assert_eq!(auto(32, iq4xs, q8), 131_072);
        assert_eq!(slots(32, iq4xs, 131_072), 1);
        assert_eq!(slots(32, iq4xs, 65_536), 2);
        // A smaller core keeps both slots at 128K.
        assert_eq!(slots(32, q3xl, 131_072), 2);
        assert_eq!(auto(36, q4km, q8), 131_072);
        assert_eq!(slots(36, q4km, 131_072), 1);
        assert_eq!(auto(48, q5km, q8), 131_072);
        assert_eq!(slots(48, q5km, 131_072), 2);
        // 24 GB with its tier core: 32K for one session.
        assert_eq!(auto(24, q2xl, q8), 32_768);
        assert_eq!(slots(24, q2xl, 32_768), 1);
        assert_eq!(auto(24, iq2m, q8), 131_072);
        // An f16 cache takes twice the memory of q8_0.
        assert_eq!(auto(32, iq4xs, None), 65_536);
        // An explicit slot count is honored.
        assert_eq!(
            auto_context_tokens(
                Some(32 * GIB),
                Some(iq4xs),
                ModelFamily::KernQwen4,
                q8,
                Some(2)
            ),
            65_536
        );
        // Never above the native ceiling, and a model that does not fit gets the smallest step.
        assert_eq!(auto(128, iq4xs, q8), KERN_27B_SAFE_MAX_CTX);
        assert_eq!(auto(24, iq4xs, q8), 16_384);
    }

    #[test]
    fn enforces_model_aware_ram_and_native_context_matrix() {
        // 16 GB machine -> KERN-9B Q4_K_M @ 32K, and 64K where memory allows
        let r16 = recommend_for_ram(Some(16 * GIB));
        assert_eq!(r16.spec, "kern@9B");
        assert_eq!(r16.quant, "Q4_K_M");
        assert_eq!(r16.default_context_tokens, 32_768);
        for hint in ["kern@9B", "kern-9b", "Qwen3.5-9B-Q4_K_M.gguf"] {
            assert_eq!(
                ModelFamily::from_hint(hint, Some(6 * GIB)),
                ModelFamily::Kern9B
            );
        }
        assert_eq!(
            recommended_context_tokens(Some(16 * GIB), Some(6 * GIB), ModelFamily::Kern9B),
            32_768
        );
        assert_eq!(
            recommended_context_tokens(Some(24 * GIB), Some(6 * GIB), ModelFamily::Kern9B),
            65_536
        );
        assert_eq!(
            recommended_context_tokens(Some(16 * GIB), Some(9 * GIB), ModelFamily::Kern14B),
            16_384
        );

        // 24 GB Mac -> Qwen4 UD-IQ2_XS @ 128K; legacy 27B Q3 @ 32K, 14B Q4 @ 32K, 27B Q4 clamped to 16K
        let r24 = recommend_for_ram(Some(24 * GIB));
        assert_eq!(r24.spec, "kern@35B");
        assert_eq!(r24.quant, "UD-IQ2_XS");
        assert_eq!(r24.default_context_tokens, 131_072);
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

        // 32 GB Mac (M1/M2 Max) -> Qwen4 UD-Q3_K_XL @ 128K; legacy 27B Q3 @ 64K / Q4 @ 32K
        let r32 = recommend_for_ram(Some(32 * GIB));
        assert_eq!(r32.spec, "kern@35B");
        assert_eq!(r32.quant, "UD-Q3_K_XL");
        assert_eq!(r32.default_context_tokens, 131_072);
        assert_eq!(
            recommended_context_tokens(Some(32 * GIB), Some(19 * GIB), ModelFamily::KernQwen4),
            131_072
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

        // 36 GB Mac -> Qwen4 UD-Q3_K_XL @ 128K; 48 GB+ Mac -> Qwen4 UD-Q4_K_XL @ 128K
        let r36 = recommend_for_ram(Some(36 * GIB));
        assert_eq!(r36.spec, "kern@35B");
        assert_eq!(r36.quant, "UD-Q3_K_XL");
        assert_eq!(r36.default_context_tokens, 131_072);
        let r48 = recommend_for_ram(Some(48 * GIB));
        assert_eq!(r48.spec, "kern@35B");
        assert_eq!(r48.quant, "UD-Q4_K_XL");
        assert_eq!(r48.default_context_tokens, 131_072);
        assert_eq!(
            recommended_context_tokens(Some(36 * GIB), Some(22 * GIB), ModelFamily::KernQwen4),
            131_072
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
        // 24 GB machines take the 24 GB tier core, Q2_K_XL (15.05 GiB), and nothing larger.
        assert!(!fits(iq4xs, 24) && !fits(q3xl, 24));
        assert!(fits(q2xl, 24) && fits(iq2m, 24));
        assert!(!fits(q2xl, 18) && !fits(iq2m, 18));
    }

    #[test]
    fn a_graphics_card_adds_its_memory_to_what_models_are_sized_by() {
        let mib = |n: u64| n * 1024 * 1024;
        let (q5km, q4km, iq4xs) = (mib(25_764), mib(22_568), mib(19_566));
        let fits = |core: u64, ram_gb: u64, vram_gb: Option<u64>| {
            let memory = model_memory_bytes(ram_gb * GIB, vram_gb.map(|gb| gb * GIB));
            qwen4_memory_needed_gib(core) <= memory as f64 / GIB as f64
        };
        // Without a card the system memory is all there is.
        assert_eq!(model_memory_bytes(32 * GIB, None), 32 * GIB);
        assert!(!fits(iq4xs, 16, None));
        // A 24 GB card holds IQ4_XS entirely, so 16 GB of system memory is enough.
        assert!(fits(iq4xs, 16, Some(24)));
        // Larger models would run partly on the processor, however much system
        // memory there is. A card that holds them entirely gets them.
        assert!(!fits(q4km, 64, Some(24)) && !fits(q5km, 64, Some(24)));
        assert!(fits(q5km, 32, Some(32)));
        // A smaller card shares IQ4_XS with system memory when there is enough of it.
        assert!(fits(iq4xs, 32, Some(12)) && fits(iq4xs, 32, Some(8)));
        assert!(fits(iq4xs, 16, Some(16)));
        assert!(!fits(iq4xs, 16, Some(12)) && !fits(q4km, 64, Some(12)));
        // The Engram table and the system still need their share of system memory.
        assert!(!fits(iq4xs, 6, Some(48)));
        let context = |ram_gb: u64, vram_gb: u64| {
            auto_context_tokens(
                Some(model_memory_bytes(ram_gb * GIB, Some(vram_gb * GIB))),
                Some(iq4xs),
                ModelFamily::KernQwen4,
                Some("q8_0"),
                None,
            )
        };
        assert_eq!(context(16, 24), 131_072);
        assert_eq!(context(32, 12), 131_072);
    }

    #[test]
    fn discrete_gpu_recommendations_cover_strata_6gb_and_llama_vram_resident() {
        let rtx_4070_ti_super = 16_376 * 1024 * 1024;
        let rtx_4090 = 24_564 * 1024 * 1024;

        // --- Built-in RustingStrata hybrid MoE (Windows/Linux x64) ---
        // 6 GB GTX 1660 / RTX 2060 + 16 GB RAM -> KERN-35B UD-IQ2_XS @ 32K!
        let rec_6g = recommend_for_hardware_with_engine(Some(16 * GIB), Some(6 * GIB), true);
        assert_eq!(rec_6g.spec, "kern@35B");
        assert_eq!(rec_6g.quant, "UD-IQ2_XS");
        assert_eq!(rec_6g.default_context_tokens, 32_768);

        // 8 GB GPU + 16 GB RAM -> KERN-35B UD-IQ2_XS @ 32K; 12 GB GPU -> 64K.
        let rec_8g = recommend_for_hardware_with_engine(Some(16 * GIB), Some(8 * GIB), true);
        assert_eq!(rec_8g.spec, "kern@35B");
        assert_eq!(rec_8g.quant, "UD-IQ2_XS");
        assert_eq!(rec_8g.default_context_tokens, 32_768);

        let rec_12g = recommend_for_hardware_with_engine(Some(32 * GIB), Some(12 * GIB), true);
        assert_eq!(rec_12g.spec, "kern@35B");
        assert_eq!(rec_12g.quant, "UD-IQ2_XS");
        assert_eq!(rec_12g.default_context_tokens, 65_536);

        // 16 GB RTX 4070 Ti Super + 32 GB RAM -> KERN-35B UD-Q3_K_XL @ 64K (hybrid MoE)!
        let rec_16g =
            recommend_for_hardware_with_engine(Some(32 * GIB), Some(rtx_4070_ti_super), true);
        assert_eq!(rec_16g.spec, "kern@35B");
        assert_eq!(rec_16g.quant, "UD-Q3_K_XL");
        assert_eq!(rec_16g.default_context_tokens, 65_536);

        // 24 GB RTX 4090 + 32 GB RAM -> UD-Q4_K_XL @ 128K.
        let rec_24g = recommend_for_hardware_with_engine(Some(32 * GIB), Some(rtx_4090), true);
        assert_eq!(rec_24g.spec, "kern@35B");
        assert_eq!(rec_24g.quant, "UD-Q4_K_XL");

        // 4 GB GPU or 8 GB host RAM -> falls back safely to KERN-9B.
        assert_eq!(
            recommend_for_hardware_with_engine(Some(16 * GIB), Some(4 * GIB), true).spec,
            "kern@9B"
        );
        assert_eq!(
            recommend_for_hardware_with_engine(Some(8 * GIB), Some(rtx_4070_ti_super), true).spec,
            "kern@9B"
        );

        // --- llama.cpp VRAM-resident fallback (non-Strata hosts) ---
        let rec =
            recommend_for_hardware_with_engine(Some(32 * GIB), Some(rtx_4070_ti_super), false);
        assert_eq!(rec.spec, "kern@35B");
        assert_eq!(rec.quant, "UD-IQ2_XS");
        assert_eq!(rec.default_context_tokens, 65_536);

        assert_eq!(
            recommend_for_hardware_with_engine(Some(32 * GIB), Some(12 * GIB), false).spec,
            "kern@9B"
        );
        assert_eq!(
            recommend_for_hardware_with_engine(Some(8 * GIB), Some(rtx_4070_ti_super), false).spec,
            "kern@9B"
        );

        let rec_4090 = recommend_for_hardware_with_engine(Some(32 * GIB), Some(rtx_4090), false);
        assert_eq!(rec_4090.spec, "kern@35B");
        assert_eq!(rec_4090.quant, "UD-Q3_K_XL");

        assert_eq!(
            recommend_for_hardware_with_engine(Some(8 * GIB), Some(rtx_4090), false).spec,
            "kern@9B"
        );
        assert_eq!(
            recommend_for_hardware_with_engine(Some(32 * GIB), Some(32 * GIB), false).quant,
            "UD-Q4_K_XL"
        );
        assert_eq!(
            recommend_for_hardware_with_engine(Some(64 * GIB), Some(48 * GIB), false).quant,
            "UD-Q4_K_XL"
        );
        assert_eq!(
            recommend_for_hardware_with_engine(Some(16 * GIB), Some(48 * GIB), false).quant,
            "UD-Q4_K_XL"
        );

        // 8 GB GPU + 64 GB RAM sizes KERN-9B context from 8 GB VRAM (32K, not 64K).
        assert_eq!(
            recommended_context_tokens(
                context_memory_for_kern(Some(64 * GIB), Some(8 * GIB), "kern@9B"),
                Some(6 * GIB),
                ModelFamily::Kern9B,
            ),
            32_768
        );

        // Unified memory (Apple Silicon, no discrete VRAM) keeps the unified RAM matrix.
        assert_eq!(
            recommend_for_hardware(Some(24 * GIB), None).quant,
            "UD-IQ2_XS"
        );
        assert_eq!(
            recommend_for_hardware(Some(32 * GIB), None).quant,
            "UD-Q3_K_XL"
        );
        assert_eq!(
            recommend_for_hardware(Some(48 * GIB), None).quant,
            "UD-Q4_K_XL"
        );
        assert_eq!(recommend_for_hardware(Some(16 * GIB), None).spec, "kern@9B");
    }

    fn gguf_string(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    /// A GGUF v3 header: a token list of `tokens` entries, then `counts` as
    /// u32 metadata, then one tensor entry per name.
    fn gguf_header(tokens: usize, counts: &[(&str, u32)], tensors: &[&str]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((1 + counts.len() as u64).to_le_bytes());
        gguf_string(&mut out, "tokenizer.ggml.tokens");
        out.extend(9u32.to_le_bytes());
        out.extend(8u32.to_le_bytes());
        out.extend((tokens as u64).to_le_bytes());
        for index in 0..tokens {
            gguf_string(&mut out, &format!("token-{index:06}-padding-padding"));
        }
        for (key, count) in counts {
            gguf_string(&mut out, key);
            out.extend(4u32.to_le_bytes());
            out.extend(count.to_le_bytes());
        }
        for name in tensors {
            gguf_string(&mut out, name);
            out.extend(1u32.to_le_bytes());
            out.extend(4096u64.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(0u64.to_le_bytes());
        }
        out
    }

    #[test]
    fn detects_gguf_mtp_nextn_tensors_for_default_spec() {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let dir = std::env::temp_dir().join(format!("turnq-hw-mtp-{:08x}", u32::from_ne_bytes(r)));
        fs::create_dir_all(&dir).unwrap();

        let plain = dir.join("plain.gguf");
        fs::write(
            &plain,
            gguf_header(8, &[("qwen35.block_count", 32)], &["blk.0.attn_q.weight"]),
        )
        .unwrap();
        assert!(!gguf_has_mtp_tensors(&plain));
        assert_eq!(
            default_spec_for_artifact(&plain, ModelFamily::Kern9B),
            Some(("ngram-simple", Some(16)))
        );
        assert_eq!(
            default_spec_for_artifact(&plain, ModelFamily::KernQwen4),
            None
        );

        // The tensor names of a real Qwen3.5 file start 10 MiB in, after its 248K tokens.
        let mtp = dir.join("mtp.gguf");
        let header = gguf_header(
            160_000,
            &[],
            &["blk.0.attn_q.weight", "blk.32.nextn.eh_proj.weight"],
        );
        assert!(header.len() > 5 * 1024 * 1024);
        fs::write(&mtp, header).unwrap();
        assert!(gguf_has_mtp_tensors(&mtp));
        assert_eq!(
            default_spec_for_artifact(&mtp, ModelFamily::Kern27B),
            Some(("draft-mtp", None))
        );
        assert_eq!(
            default_spec_for_artifact(&mtp, ModelFamily::Kern9B),
            Some(("draft-mtp", Some(6)))
        );
        assert_eq!(
            default_spec_for_artifact(&mtp, ModelFamily::KernQwen4),
            Some(("draft-mtp", Some(2)))
        );

        let counted = dir.join("counted.gguf");
        fs::write(
            &counted,
            gguf_header(8, &[("qwen35.nextn_predict_layers", 1)], &[]),
        )
        .unwrap();
        assert!(gguf_has_mtp_tensors(&counted));
        let no_head = dir.join("no-head.gguf");
        fs::write(
            &no_head,
            gguf_header(8, &[("qwen35.nextn_predict_layers", 0)], &[]),
        )
        .unwrap();
        assert!(!gguf_has_mtp_tensors(&no_head));

        let cut = dir.join("cut.gguf");
        fs::write(&cut, b"GGUF\x03\x00\x00\x00blk.64.nextn.eh_proj.weight").unwrap();
        assert!(!gguf_has_mtp_tensors(&cut));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kern9b_context_sizing_uses_primary_vram_for_install_and_auto() {
        let model_bytes = Some(5_597 * 1024 * 1024);
        let fam = ModelFamily::from_hint("kern-9b", model_bytes);
        assert_eq!(fam, ModelFamily::Kern9B);

        // 8 GB discrete GPU + 64 GB RAM: install & auto must stay at 32K, not 64K.
        let mem_8g = context_memory_for_family(Some(64 * GIB), Some(8 * GIB), fam);
        assert_eq!(mem_8g, Some(8 * GIB));
        assert_eq!(recommended_context_tokens(mem_8g, model_bytes, fam), 32_768);
        assert_eq!(
            auto_context_tokens(mem_8g, model_bytes, fam, Some("q8_0"), Some(1)),
            32_768
        );

        // 16 GB discrete GPU + 64 GB RAM: also stays at 32K.
        let mem_16g = context_memory_for_family(Some(64 * GIB), Some(16 * GIB), fam);
        assert_eq!(
            recommended_context_tokens(mem_16g, model_bytes, fam),
            32_768
        );

        // 24 GB discrete GPU + 64 GB RAM: fits 64K comfortably in VRAM.
        let mem_24g = context_memory_for_family(Some(64 * GIB), Some(24 * GIB), fam);
        assert_eq!(
            recommended_context_tokens(mem_24g, model_bytes, fam),
            65_536
        );
    }

    #[test]
    fn strata_6gb_vram_16gb_ram_auto_context_gives_32k_and_preserves_vram_headroom() {
        let iq2xs = 12_400 * 1024 * 1024;
        let q3xl = 18_464 * 1024 * 1024;
        let q4xl = 23_931 * 1024 * 1024;
        // 6 GB VRAM + 16 GB RAM with Q4 KV cache gets 32K (never clamped down to 16K).
        assert_eq!(
            auto_context_tokens_for_strata(
                Some(16 * GIB),
                Some(6 * GIB),
                Some(iq2xs),
                ModelFamily::KernQwen4,
                Some("q4"),
                Some(1),
                None,
            ),
            32_768
        );
        // 16 GB VRAM + 32 GB RAM with Q3_K_XL gets 64K to keep hot experts in VRAM.
        assert_eq!(
            auto_context_tokens_for_strata(
                Some(32 * GIB),
                Some(16 * GIB),
                Some(q3xl),
                ModelFamily::KernQwen4,
                Some("q8"),
                Some(1),
                None,
            ),
            65_536
        );
        // 24 GB VRAM + 32 GB RAM with Q4_K_XL gets 128K.
        assert_eq!(
            auto_context_tokens_for_strata(
                Some(32 * GIB),
                Some(24 * GIB),
                Some(q4xl),
                ModelFamily::KernQwen4,
                Some("q8"),
                Some(1),
                None,
            ),
            131_072
        );
        // Strata short KV cache names map to compact byte rates rather than falling back to f16.
        assert!(kv_bytes_per_value(Some("q4")) < kv_bytes_per_value(Some("q8")));
        assert!(kv_bytes_per_value(Some("q8")) < kv_bytes_per_value(None));
        assert!(kv_bytes_per_value(Some("q2")) < kv_bytes_per_value(Some("q4")));
    }
}
