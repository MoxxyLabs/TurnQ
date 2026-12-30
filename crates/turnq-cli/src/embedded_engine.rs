//! TurnQ's built-in RustingStrata inference engine integration (Windows & Linux x86_64)
//! and verified NVIDIA CUDA 12.9 NVRTC runtime auto-installer with automatic Vulkan fallback.
//!
//! Uses RustingStrata by Vasyl Trefilov (RustingStrata License 1.0).

use std::env;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

pub(crate) const BUILTIN_ENGINE_NAME: &str = "builtin";
pub(crate) const ATTRIBUTION: &str = "Uses RustingStrata by Vasyl Trefilov.";
pub(crate) const THIRD_PARTY_LICENSES: &str = include_str!("../../../THIRD_PARTY_LICENSES.md");

/// Official NVIDIA CUDA 12.9.86 NVRTC wheel for Windows x64 (~76 MB, supports drivers 525+
/// and GTX 10 / GTX 16 / RTX 20, 30, 40, 50 cards without installing the full CUDA Toolkit).
const NVRTC_WIN_URL: &str = "https://files.pythonhosted.org/packages/52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl";
const NVRTC_WIN_SHA256: &str = "72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349";
const NVRTC_WIN_PRIMARY: &str = "nvrtc64_120_0.dll";
const NVRTC_WIN_BUILTINS: &str = "nvrtc-builtins64_129.dll";
pub(crate) const NVRTC_WIN_DOWNLOAD_MB: u64 = 76;

/// Official NVIDIA CUDA 12.9.86 NVRTC wheel for Linux x86_64 (~90 MB).
const NVRTC_LINUX_URL: &str = "https://files.pythonhosted.org/packages/b8/85/e4af82cc9202023862090bfca4ea827d533329e925c758f0cde964cb54b7/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl";
const NVRTC_LINUX_SHA256: &str = "210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4";
const NVRTC_LINUX_PRIMARY: &str = "libnvrtc.so.12";
const NVRTC_LINUX_BUILTINS: &str = "libnvrtc-builtins.so.12.9";
pub(crate) const NVRTC_LINUX_DOWNLOAD_MB: u64 = 90;

/// True on platforms where `turnq-engine` (RustingStrata CUDA/Vulkan/HIP/CPU) is compiled directly
/// into the `turnq` binary: Windows x86_64 and Linux x86_64.
/// macOS (Apple Silicon Metal) and Linux ARM64 continue using `llama-server`.
pub(crate) const fn supported_on_this_platform() -> bool {
    cfg!(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))
}

/// Default engine identifier shown in `setup` / `install` when the user does not pass `--engine`.
pub(crate) const fn default_engine_name() -> &'static str {
    if supported_on_this_platform() {
        BUILTIN_ENGINE_NAME
    } else {
        "llama-server"
    }
}

/// Whether a configured `engine` string refers to TurnQ's compiled-in engine.
pub(crate) fn is_builtin_engine(engine: &Path) -> bool {
    engine.to_str().is_some_and(|name| {
        matches!(
            name.trim().to_ascii_lowercase().as_str(),
            "builtin" | "strata" | "turnq" | "turnq-engine" | "turnq-strata"
        )
    })
}

/// Runs the internal `turnq __engine-serve ...` daemon loop on supported platforms.
pub(crate) fn run_serve_subcommand(args: &[OsString]) -> Result<(), String> {
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))]
    {
        turnq_engine::run_from_cli_args(args).map_err(|err| format!("{err:#}"))
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    )))]
    {
        let _ = args;
        Err("TurnQ's built-in RustingStrata engine targets Windows and Linux x86_64 (CUDA/Vulkan). On macOS Apple Silicon, TurnQ uses Metal llama-server.".into())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NvrtcStatus {
    pub path: PathBuf,
    pub managed_by_turnq: bool,
    pub downloaded: bool,
}

/// Cache directory where TurnQ stores extracted NVIDIA NVRTC runtime libraries.
pub(crate) fn nvrtc_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(|base| {
                PathBuf::from(base)
                    .join("TurnQ")
                    .join("engine")
                    .join("nvrtc")
            })
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Some(
                PathBuf::from(xdg)
                    .join("turnq")
                    .join("engine")
                    .join("nvrtc"),
            );
        }
        env::var_os("HOME").filter(|v| !v.is_empty()).map(|home| {
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("turnq")
                .join("engine")
                .join("nvrtc")
        })
    }
}

/// Locates an already-installed NVRTC library (explicit `STRATA_NVRTC`, TurnQ's managed cache,
/// or a system CUDA Toolkit installation) without touching the network.
pub(crate) fn find_nvrtc() -> Option<NvrtcStatus> {
    if let Some(explicit) = env::var_os("STRATA_NVRTC").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(NvrtcStatus {
                path: p,
                managed_by_turnq: false,
                downloaded: false,
            });
        }
    }

    if let Some(dir) = nvrtc_dir() {
        let (primary, builtins) = if cfg!(windows) {
            (NVRTC_WIN_PRIMARY, NVRTC_WIN_BUILTINS)
        } else {
            (NVRTC_LINUX_PRIMARY, NVRTC_LINUX_BUILTINS)
        };
        let managed = dir.join(primary);
        let managed_builtins = dir.join(builtins);
        if managed.is_file() && managed_builtins.is_file() {
            return Some(NvrtcStatus {
                path: managed,
                managed_by_turnq: true,
                downloaded: false,
            });
        }
    }

    find_system_nvrtc().map(|path| NvrtcStatus {
        path,
        managed_by_turnq: false,
        downloaded: false,
    })
}

fn find_system_nvrtc() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        const DLLS: &[&str] = &["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"];
        if let Some(cuda_path) = env::var_os("CUDA_PATH").filter(|v| !v.is_empty()) {
            let root = PathBuf::from(cuda_path);
            for sub in ["bin", "bin/x64"] {
                for dll in DLLS {
                    let candidate = root.join(sub).join(dll);
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
        if let Some(path_var) = env::var_os("PATH") {
            for dir in env::split_paths(&path_var) {
                for dll in DLLS {
                    let candidate = dir.join(dll);
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        const SOS: &[&str] = &[
            "libnvrtc.so.13",
            "libnvrtc.so.12",
            "libnvrtc.so",
            "libnvrtc.alt.so.13",
            "libnvrtc.alt.so.12",
        ];
        let mut dirs = Vec::new();
        for key in ["CUDA_PATH", "CUDA_HOME"] {
            if let Some(root) = env::var_os(key).filter(|v| !v.is_empty()) {
                let r = PathBuf::from(root);
                dirs.push(r.join("lib64"));
                dirs.push(r.join("lib"));
                dirs.push(r.join("targets/x86_64-linux/lib"));
            }
        }
        dirs.push(PathBuf::from("/usr/local/cuda/lib64"));
        dirs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
        dirs.push(PathBuf::from("/usr/lib64"));
        dirs.push(PathBuf::from("/opt/cuda/lib64"));
        for dir in dirs {
            for so in SOS {
                let candidate = dir.join(so);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Ensures NVIDIA NVRTC is available when an NVIDIA GPU is present on Windows or Linux x86_64.
/// Downloads NVIDIA's official CUDA 12.9.86 PyPI wheel with pinned SHA-256 verification and
/// extracts only the two NVRTC runtime libraries. Returns `Ok(None)` when no NVIDIA GPU is
/// present (AMD/Intel/CPU use built-in Vulkan/CPU with zero downloads).
pub(crate) fn ensure_nvrtc_if_nvidia(
    force: bool,
    quiet: bool,
    cancel: &AtomicBool,
) -> Result<Option<NvrtcStatus>, String> {
    if !supported_on_this_platform() {
        return Ok(None);
    }
    if !force && !crate::gpu::dedicated().iter().any(|gpu| gpu.nvidia) {
        return Ok(None);
    }
    if !force {
        if let Some(existing) = find_nvrtc() {
            return Ok(Some(existing));
        }
    }
    install_nvrtc_wheel(force, quiet, cancel).map(Some)
}

/// Exclusive advisory lockfile guarding concurrent NVRTC downloads/extractions into the shared
/// per-user cache directory. Stale locks older than 10 minutes are automatically cleaned up.
struct NvrtcInstallLock {
    path: PathBuf,
}

impl NvrtcInstallLock {
    const STALE_AFTER: Duration = Duration::from_secs(10 * 60);
    const WAIT_TIMEOUT: Duration = Duration::from_secs(120);

    fn acquire(dir: &Path, cancel: &AtomicBool) -> Result<Self, String> {
        let path = dir.join(".nvrtc.lock");
        let deadline = Instant::now() + Self::WAIT_TIMEOUT;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("NVRTC download cancelled.".into());
            }
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    let _ = writeln!(file, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|ts| SystemTime::now().duration_since(ts).ok())
                        .is_some_and(|age| age >= Self::STALE_AFTER);
                    if stale {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if Instant::now() >= deadline {
                        return Err(format!(
                            "Timed out waiting for another TurnQ process to finish installing CUDA NVRTC ({}).",
                            path.display()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
                Err(err) => {
                    return Err(format!(
                        "Cannot create NVRTC install lock {}: {err}.",
                        path.display()
                    ));
                }
            }
        }
    }
}

impl Drop for NvrtcInstallLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Explicitly downloads and extracts NVIDIA CUDA 12.9.86 NVRTC into TurnQ's managed engine cache.
pub(crate) fn install_nvrtc_wheel(
    force: bool,
    quiet: bool,
    cancel: &AtomicBool,
) -> Result<NvrtcStatus, String> {
    if !supported_on_this_platform() {
        return Err("CUDA NVRTC installation is only used on Windows and Linux x86_64.".into());
    }
    let dir = nvrtc_dir().ok_or("Cannot determine TurnQ's local data directory for NVRTC.")?;
    let (url, sha256, primary, builtins, size_mb) = nvrtc_wheel_spec();
    let target_primary = dir.join(primary);
    let target_builtins = dir.join(builtins);
    fs::create_dir_all(&dir).map_err(|err| format!("Cannot create {}: {err}.", dir.display()))?;

    let _lock = NvrtcInstallLock::acquire(&dir, cancel)?;
    if !force && target_primary.is_file() && target_builtins.is_file() {
        return Ok(NvrtcStatus {
            path: target_primary,
            managed_by_turnq: true,
            downloaded: false,
        });
    }

    let stage = dir.join(format!(".stage-nvrtc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage)
        .map_err(|err| format!("Cannot create {}: {err}.", stage.display()))?;

    let wheel_path = stage.join("nvidia_cuda_nvrtc_cu12.whl");
    if !quiet {
        eprintln!(
            "Downloading NVIDIA CUDA 12.9 NVRTC runtime ({size_mb} MB) for GPU acceleration ..."
        );
    }
    let res = (|| -> Result<NvrtcStatus, String> {
        crate::download::fetch_verified(url, &wheel_path, sha256, !quiet, cancel)?;
        crate::download::unpack_zip(&wheel_path, &stage)?;
        let src_primary = find_file_recursive(&stage, primary).ok_or_else(|| {
            format!("Downloaded NVRTC wheel did not contain expected library {primary}.")
        })?;
        let src_builtins = find_file_recursive(&stage, builtins).ok_or_else(|| {
            format!("Downloaded NVRTC wheel did not contain expected library {builtins}.")
        })?;

        // Write builtins first so the primary library appears only when both files are in place.
        copy_atomic(&src_builtins, &target_builtins)?;
        copy_atomic(&src_primary, &target_primary)?;
        Ok(NvrtcStatus {
            path: target_primary.clone(),
            managed_by_turnq: true,
            downloaded: true,
        })
    })();
    let _ = fs::remove_dir_all(&stage);
    res
}

fn nvrtc_wheel_spec() -> (&'static str, &'static str, &'static str, &'static str, u64) {
    if cfg!(windows) {
        (
            NVRTC_WIN_URL,
            NVRTC_WIN_SHA256,
            NVRTC_WIN_PRIMARY,
            NVRTC_WIN_BUILTINS,
            NVRTC_WIN_DOWNLOAD_MB,
        )
    } else {
        (
            NVRTC_LINUX_URL,
            NVRTC_LINUX_SHA256,
            NVRTC_LINUX_PRIMARY,
            NVRTC_LINUX_BUILTINS,
            NVRTC_LINUX_DOWNLOAD_MB,
        )
    }
}

fn find_file_recursive(root: &Path, filename: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(filename))
        {
            return Some(path);
        }
        if path.is_dir() {
            if let Some(found) = find_file_recursive(&path, filename) {
                return Some(found);
            }
        }
    }
    None
}

fn copy_atomic(src: &Path, dst: &Path) -> Result<(), String> {
    let mut tmp_name = dst
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("nvrtc"));
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp = dst.with_file_name(tmp_name);
    if let Err(err) = fs::copy(src, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "Cannot copy {} to {}: {err}.",
            src.display(),
            tmp.display()
        ));
    }
    if let Err(err) = crate::paths::replace_file(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Cannot install {}: {err}.", dst.display()));
    }
    Ok(())
}

/// Human-readable one-line readiness summary for `setup` and `doctor`.
pub(crate) fn status_summary() -> String {
    if !supported_on_this_platform() {
        return "Metal / llama-server (macOS & ARM64)".into();
    }
    let has_nvidia = crate::gpu::dedicated().iter().any(|g| g.nvidia);
    if has_nvidia {
        if let Some(nvrtc) = find_nvrtc() {
            format!(
                "Built-in TurnQ Engine (CUDA via {}, Vulkan fallback) · {ATTRIBUTION}",
                nvrtc.path.display()
            )
        } else {
            let mb = if cfg!(windows) {
                NVRTC_WIN_DOWNLOAD_MB
            } else {
                NVRTC_LINUX_DOWNLOAD_MB
            };
            format!(
                "Built-in TurnQ Engine (auto-downloads {mb} MB CUDA NVRTC on first start, Vulkan fallback) · {ATTRIBUTION}"
            )
        }
    } else if !crate::gpu::dedicated().is_empty() {
        format!("Built-in TurnQ Engine (Vulkan GPU, zero extra download) · {ATTRIBUTION}")
    } else {
        format!("Built-in TurnQ Engine (CPU / Vulkan, zero extra download) · {ATTRIBUTION}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_builtin_engine_aliases() {
        assert!(is_builtin_engine(Path::new("builtin")));
        assert!(is_builtin_engine(Path::new("strata")));
        assert!(is_builtin_engine(Path::new("turnq")));
        assert!(is_builtin_engine(Path::new("TURNQ-ENGINE")));
        assert!(!is_builtin_engine(Path::new("llama-server")));
        assert!(!is_builtin_engine(Path::new("/usr/local/bin/llama-server")));
    }

    #[test]
    fn nvrtc_wheel_digests_are_valid_sha256_hex() {
        for digest in [NVRTC_WIN_SHA256, NVRTC_LINUX_SHA256] {
            assert_eq!(digest.len(), 64);
            assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        assert!(NVRTC_WIN_URL.starts_with("https://files.pythonhosted.org/"));
        assert!(NVRTC_LINUX_URL.starts_with("https://files.pythonhosted.org/"));
    }

    #[test]
    fn find_file_recursive_locates_nested_wheel_dlls() {
        let dir = env::temp_dir().join(format!("turnq-nvrtc-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let nested = dir.join("nvidia").join("cuda_nvrtc").join("bin");
        fs::create_dir_all(&nested).unwrap();
        let dll = nested.join(NVRTC_WIN_PRIMARY);
        fs::write(&dll, b"stub").unwrap();
        assert_eq!(find_file_recursive(&dir, NVRTC_WIN_PRIMARY), Some(dll));
        assert_eq!(find_file_recursive(&dir, "missing.dll"), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundles_third_party_license_text_for_rusting_strata() {
        assert!(THIRD_PARTY_LICENSES.contains("RustingStrata License 1.0"));
        assert!(THIRD_PARTY_LICENSES.contains("Vasyl Trefilov"));
    }

    #[test]
    fn nvrtc_install_lock_acquires_and_releases_cleanly() {
        let dir = env::temp_dir().join(format!("turnq-nvrtc-lock-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cancel = AtomicBool::new(false);
        {
            let _guard = NvrtcInstallLock::acquire(&dir, &cancel).unwrap();
            assert!(dir.join(".nvrtc.lock").is_file());
            let cancelled = AtomicBool::new(true);
            assert!(NvrtcInstallLock::acquire(&dir, &cancelled).is_err());
        }
        assert!(!dir.join(".nvrtc.lock").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
