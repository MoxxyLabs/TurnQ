//! Graphics cards that have memory of their own, as opposed to integrated
//! graphics that borrow system memory. Used to pick an engine build and to size
//! models on Windows. Other systems report none and keep their existing sizing.

use std::sync::OnceLock;

use crate::hardware::GIB;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Gpu {
    pub name: String,
    pub vram_bytes: u64,
    pub nvidia: bool,
}

/// Integrated graphics report up to a few hundred MB of dedicated memory.
const MIN_DEDICATED_BYTES: u64 = 2 * GIB;

pub(crate) fn dedicated() -> &'static [Gpu] {
    static CACHED: OnceLock<Vec<Gpu>> = OnceLock::new();
    CACHED.get_or_init(detect)
}

/// Memory of all detected cards together. `None` without a dedicated card.
pub(crate) fn dedicated_vram_bytes() -> Option<u64> {
    let total: u64 = dedicated().iter().map(|gpu| gpu.vram_bytes).sum();
    (total > 0).then_some(total)
}

fn detect() -> Vec<Gpu> {
    #[cfg(windows)]
    {
        let nvidia = run("nvidia-smi", NVIDIA_SMI_ARGS)
            .map(|text| parse_nvidia_smi(&text))
            .unwrap_or_default();
        if !nvidia.is_empty() {
            return nvidia;
        }
        run("reg", &["query", DISPLAY_CLASS_KEY, "/s"])
            .map(|text| parse_registry_adapters(&text))
            .unwrap_or_default()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[cfg(windows)]
const NVIDIA_SMI_ARGS: &[&str] = &[
    "--query-gpu=name,memory.total",
    "--format=csv,noheader,nounits",
];

/// Display adapters, one numbered subkey each.
#[cfg(windows)]
const DISPLAY_CLASS_KEY: &str =
    r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

#[cfg(windows)]
fn run(program: &str, args: &[&str]) -> Option<String> {
    use std::process::{Command, Stdio};
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`:
/// one `name, MiB` line per card.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn parse_nvidia_smi(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let (name, mib) = line.rsplit_once(',')?;
            let vram_bytes = mib.trim().parse::<u64>().ok()?.checked_mul(1024 * 1024)?;
            let name = name.trim();
            (!name.is_empty() && vram_bytes >= MIN_DEDICATED_BYTES).then(|| Gpu {
                name: name.to_owned(),
                vram_bytes,
                nvidia: true,
            })
        })
        .collect()
}

/// `reg query <display class> /s`: a key line, then indented
/// `name    TYPE    value` lines. Drivers store the card's own memory in
/// `HardwareInformation.qwMemorySize`.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn parse_registry_adapters(text: &str) -> Vec<Gpu> {
    let mut gpus: Vec<Gpu> = Vec::new();
    let mut name: Option<String> = None;
    let mut vram: Option<u64> = None;
    let mut flush = |name: &mut Option<String>, vram: &mut Option<u64>| {
        if let (Some(name), Some(vram_bytes)) = (name.take(), vram.take()) {
            // One card can appear under several keys after a driver update.
            if vram_bytes >= MIN_DEDICATED_BYTES && !gpus.iter().any(|gpu| gpu.name == name) {
                let nvidia = name.to_ascii_lowercase().contains("nvidia");
                gpus.push(Gpu {
                    name,
                    vram_bytes,
                    nvidia,
                });
            }
        }
    };
    for line in text.lines() {
        if line.starts_with("HKEY_") {
            flush(&mut name, &mut vram);
            continue;
        }
        let mut fields = line.trim().splitn(3, "    ");
        let (Some(key), Some(kind), Some(value)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        match key {
            "DriverDesc" => name = Some(value.trim().to_owned()),
            "HardwareInformation.qwMemorySize" => vram = registry_number(kind, value.trim()),
            _ => {}
        }
    }
    flush(&mut name, &mut vram);
    gpus
}

fn registry_number(kind: &str, value: &str) -> Option<u64> {
    match kind {
        "REG_QWORD" | "REG_DWORD" => {
            u64::from_str_radix(value.strip_prefix("0x").unwrap_or(value), 16).ok()
        }
        // Little-endian bytes, printed as hex pairs.
        "REG_BINARY" if value.len() == 16 => {
            let mut bytes = [0u8; 8];
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = u8::from_str_radix(value.get(index * 2..index * 2 + 2)?, 16).ok()?;
            }
            Some(u64::from_le_bytes(bytes))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_cards_from_nvidia_smi() {
        let gpus = parse_nvidia_smi(
            "NVIDIA GeForce RTX 4090, 24564\r\nNVIDIA GeForce RTX 3060, 12288\r\n",
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].vram_bytes, 24_564 * 1024 * 1024);
        assert!(gpus[0].nvidia);
        assert!(
            parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate\n").is_empty()
        );
        assert!(parse_nvidia_smi("").is_empty());
    }

    #[test]
    fn reads_dedicated_cards_from_the_display_class_registry_key() {
        let class = r"HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
        let text = format!(
            "\r\n{class}\\0000\r\n    DriverDesc    REG_SZ    AMD Radeon RX 7900 XTX\r\n    ProviderName    REG_SZ    Advanced Micro Devices, Inc.\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x5ff000000\r\n\r\n{class}\\0000\\VolatileSettings\r\n\r\n{class}\\0001\r\n    DriverDesc    REG_SZ    Intel(R) UHD Graphics 770\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x8000000\r\n\r\n{class}\\0002\r\n    DriverDesc    REG_SZ    Microsoft Hyper-V Video\r\n\r\n{class}\\0003\r\n    HardwareInformation.qwMemorySize    REG_BINARY    0000000004000000\r\n    DriverDesc    REG_SZ    Intel(R) Arc(TM) A770 Graphics\r\n\r\n{class}\\0004\r\n    DriverDesc    REG_SZ    AMD Radeon RX 7900 XTX\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x5ff000000\r\n"
        );
        let gpus = parse_registry_adapters(&text);
        assert_eq!(
            gpus,
            vec![
                Gpu {
                    name: "AMD Radeon RX 7900 XTX".into(),
                    vram_bytes: 0x5_ff00_0000,
                    nvidia: false,
                },
                Gpu {
                    name: "Intel(R) Arc(TM) A770 Graphics".into(),
                    vram_bytes: 16 * GIB,
                    nvidia: false,
                },
            ]
        );
    }
}
