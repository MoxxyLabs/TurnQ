//! Installs a pinned llama.cpp build automatically on Windows (x64),
//! macOS (Apple Silicon arm64), and Linux (x64/arm64) (`turnq engine install`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::gpu::Gpu;

/// The llama.cpp release the builds come from. `b13368` is the build tag of
/// v1.2.0, matching the Homebrew formula on macOS and Linux.
pub(crate) const LLAMA_VERSION: &str = "1.2.0";
const LLAMA_TAG: &str = "b13368";
#[cfg(windows)]
const SERVER: &str = "llama-server.exe";
#[cfg(not(windows))]
const SERVER: &str = "llama-server";
const RECORD: &str = "engine.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Backend {
    Metal,
    Cuda,
    Vulkan,
    Cpu,
}

#[derive(Clone, Copy)]
struct Asset {
    name: &'static str,
    sha256: &'static str,
    bytes: u64,
}

impl Backend {
    pub(crate) const CHOICES: &'static str = "metal, cuda, vulkan or cpu";

    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_lowercase().as_str() {
            "metal" | "apple" => Some(Self::Metal),
            "cuda" | "nvidia" => Some(Self::Cuda),
            "vulkan" => Some(Self::Vulkan),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Metal => "Apple Silicon (Metal)",
            Self::Cuda => "NVIDIA graphics cards (CUDA)",
            Self::Vulkan => "AMD and Intel graphics cards (Vulkan)",
            Self::Cpu => "the processor only",
        }
    }

    fn assets(self) -> &'static [Asset] {
        assets_for_platform(current_platform(), self)
    }

    pub(crate) fn download_mb(self) -> u64 {
        self.assets().iter().map(|asset| asset.bytes).sum::<u64>() / 1_000_000
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Platform {
    WindowsX64,
    MacosArm64,
    LinuxX64,
    LinuxArm64,
    Unsupported,
}

fn current_platform() -> Platform {
    if cfg!(all(windows, target_arch = "x86_64")) {
        Platform::WindowsX64
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Platform::MacosArm64
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Platform::LinuxX64
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        Platform::LinuxArm64
    } else {
        Platform::Unsupported
    }
}

fn assets_for_platform(platform: Platform, backend: Backend) -> &'static [Asset] {
    match (platform, backend) {
        (Platform::WindowsX64, Backend::Cuda) => &[
            Asset {
                name: "llama-b13368-bin-win-cuda-12.4-x64.zip",
                sha256: "3295675782a69300436556f588fc56c3bd09200c6c9a259aca1114c0bcd56654",
                bytes: 389_543_210,
            },
            Asset {
                name: "cudart-llama-bin-win-cuda-12.4-x64.zip",
                sha256: "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
                bytes: 391_443_627,
            },
        ],
        (Platform::WindowsX64, Backend::Vulkan) => &[Asset {
            name: "llama-b13368-bin-win-vulkan-x64.zip",
            sha256: "77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07",
            bytes: 30_696_248,
        }],
        (Platform::WindowsX64, Backend::Cpu) => &[Asset {
            name: "llama-b13368-bin-win-cpu-x64.zip",
            sha256: "6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f",
            bytes: 27_446_602,
        }],
        (Platform::MacosArm64, Backend::Metal) => &[Asset {
            name: "llama-b13368-bin-macos-arm64.tar.gz",
            sha256: "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c",
            bytes: 17_629_551,
        }],
        (Platform::LinuxX64, Backend::Cuda) => &[
            Asset {
                name: "llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
                sha256: "ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82",
                bytes: 242_645_820,
            },
            Asset {
                name: "cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
                sha256: "c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22",
                bytes: 594_379_620,
            },
        ],
        (Platform::LinuxX64, Backend::Vulkan) => &[Asset {
            name: "llama-b13368-bin-ubuntu-vulkan-x64.tar.gz",
            sha256: "cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5",
            bytes: 29_003_767,
        }],
        (Platform::LinuxX64, Backend::Cpu) => &[Asset {
            name: "llama-b13368-bin-ubuntu-x64.tar.gz",
            sha256: "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83",
            bytes: 24_501_903,
        }],
        (Platform::LinuxArm64, Backend::Vulkan) => &[Asset {
            name: "llama-b13368-bin-ubuntu-vulkan-arm64.tar.gz",
            sha256: "fc115b1915440b027e787cbeb323afca71c79f461ac3e264f0df744b0c4f31be",
            bytes: 24_392_530,
        }],
        (Platform::LinuxArm64, Backend::Cpu) => &[Asset {
            name: "llama-b13368-bin-ubuntu-arm64.tar.gz",
            sha256: "d8d87879ea308f4f3e6bfcd2ed2b913e39da20d1da890958607be6aa51494580",
            bytes: 19_904_357,
        }],
        _ => &[],
    }
}

/// The build that uses this machine's graphics card (never silently falls back
/// to CPU when an NVIDIA GPU is present on CUDA-capable platforms).
pub(crate) fn backend_for(gpus: &[Gpu]) -> Backend {
    backend_for_platform(current_platform(), gpus)
}

fn backend_for_platform(platform: Platform, gpus: &[Gpu]) -> Backend {
    match platform {
        Platform::MacosArm64 => Backend::Metal,
        Platform::LinuxArm64 => {
            if gpus.is_empty() {
                Backend::Cpu
            } else {
                Backend::Vulkan
            }
        }
        Platform::WindowsX64 | Platform::LinuxX64 | Platform::Unsupported => {
            if gpus.iter().any(|gpu| gpu.nvidia) {
                Backend::Cuda
            } else if gpus.is_empty() {
                Backend::Cpu
            } else {
                Backend::Vulkan
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Record {
    pub llama_cpp: String,
    pub backend: Backend,
    pub server: PathBuf,
}

impl Record {
    /// Whether this is the build the running TurnQ would install.
    pub(crate) fn is_current(&self) -> bool {
        self.llama_cpp == LLAMA_TAG
    }
}

/// Whether TurnQ can install the engine on this system.
pub(crate) fn supported() -> bool {
    current_platform() != Platform::Unsupported
}

fn root() -> Option<PathBuf> {
    if !supported() {
        return None;
    }
    #[cfg(windows)]
    {
        env::var_os("LOCALAPPDATA")
            .filter(|value| !value.is_empty())
            .map(|base| PathBuf::from(base).join("TurnQ").join("engine"))
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("turnq").join("engine"));
        }
        env::var_os("HOME").filter(|v| !v.is_empty()).map(|home| {
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("turnq")
                .join("engine")
        })
    }
}

/// The installed build, when its server is still on disk.
pub(crate) fn installed() -> Option<Record> {
    installed_at(&root()?)
}

fn installed_at(root: &Path) -> Option<Record> {
    let text = fs::read_to_string(root.join(RECORD)).ok()?;
    let record: Record = serde_json::from_str(&text).ok()?;
    record.server.is_file().then_some(record)
}

fn is_default_engine(engine: &Path) -> bool {
    engine
        .to_str()
        .is_some_and(|name| name.eq_ignore_ascii_case("llama-server"))
}

/// The executable a profile's `engine` stands for. The default `llama-server`
/// means the build TurnQ installed, when there is one, and PATH otherwise.
pub(crate) fn resolve(engine: &Path) -> PathBuf {
    resolve_with(engine, installed().map(|record| record.server))
}

fn resolve_with(engine: &Path, installed: Option<PathBuf>) -> PathBuf {
    match installed {
        Some(server) if is_default_engine(engine) => server,
        _ => engine.to_owned(),
    }
}

/// Whether TurnQ can start this engine.
pub(crate) fn available(engine: &str) -> bool {
    (is_default_engine(Path::new(engine)) && installed().is_some())
        || crate::install::is_engine_on_path(engine)
}

/// How to get an engine on this system, for messages about a missing one.
pub(crate) fn install_hint() -> &'static str {
    if supported() {
        "turnq engine install"
    } else {
        "brew install llama.cpp"
    }
}

pub(crate) struct Installed {
    pub record: Record,
    /// False when the build was already in place.
    pub downloaded: bool,
}

/// Downloads the pinned build for `backend`, or for this machine's OS/GPU,
/// verifies its SHA-256 digest and makes it the default engine.
pub(crate) fn install(
    backend: Option<Backend>,
    force: bool,
    cancel: &AtomicBool,
) -> Result<Installed, String> {
    let Some(root) = root() else {
        return Err(
            "TurnQ does not ship a prebuilt llama.cpp binary for this architecture. Install llama.cpp (e.g. `brew install llama.cpp` or from https://github.com/ggml-org/llama.cpp/releases) and set `engine` in the profile.".into(),
        );
    };
    let backend = backend.unwrap_or_else(|| backend_for(crate::gpu::dedicated()));
    if backend.assets().is_empty() {
        return Err(format!(
            "No prebuilt llama.cpp {:?} build is available for this platform. Run `turnq engine install` without a backend to use the default build.",
            backend.name()
        ));
    }
    let target = root.join(format!("llama-{LLAMA_TAG}-{}", backend.name()));
    let record = Record {
        llama_cpp: LLAMA_TAG.to_owned(),
        backend,
        server: target.join(SERVER),
    };
    if !force && record.server.is_file() {
        write_record(&root, &record)?;
        return Ok(Installed {
            record,
            downloaded: false,
        });
    }

    fs::create_dir_all(&root)
        .map_err(|error| format!("Cannot create {}: {error}.", root.display()))?;
    let downloads = root.join("downloads");
    let stage = root.join(format!(".stage-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    let result = stage_build(backend, &downloads, &stage, cancel).and_then(|files| {
        // A running engine keeps its files locked.
        if target.exists() {
            let _ = crate::provider::daemon::stop();
            fs::remove_dir_all(&target).map_err(|error| {
                format!(
                    "Cannot replace {}: {error}. Close the TurnQ windows that use the engine and run the command again.",
                    target.display()
                )
            })?;
        }
        fs::rename(&files, &target)
            .map_err(|error| format!("Cannot move the engine to {}: {error}.", target.display()))
    });
    let _ = fs::remove_dir_all(&stage);
    result?;

    write_record(&root, &record)?;
    remove_other_builds(&root, &target);
    cleanup_idle_downloads(&downloads);
    Ok(Installed {
        record,
        downloaded: true,
    })
}

/// Removes leftover engine archives (e.g., an abandoned CUDA download after
/// switching to CPU) once an install succeeds and no `.lock` is active.
fn cleanup_idle_downloads(downloads: &Path) {
    let Ok(entries) = fs::read_dir(downloads) else {
        return;
    };
    let paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    let has_active_lock = paths.iter().any(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".lock"))
    });
    if !has_active_lock {
        let _ = fs::remove_dir_all(downloads);
    }
}

/// Downloads archives into persistent `downloads` (so interrupted large CUDA
/// downloads actually resume on re-run), unpacks into `stage/files`, and runs
/// the server once to verify it starts.
fn stage_build(
    backend: Backend,
    downloads: &Path,
    stage: &Path,
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    let files = stage.join("files");
    fs::create_dir_all(&files)
        .map_err(|error| format!("Cannot create {}: {error}.", files.display()))?;
    fs::create_dir_all(downloads)
        .map_err(|error| format!("Cannot create {}: {error}.", downloads.display()))?;
    eprintln!(
        "Downloading llama.cpp {LLAMA_VERSION} for {} ({} MB) ...",
        backend.label(),
        backend.download_mb()
    );
    let mut downloaded_archives = Vec::new();
    for asset in backend.assets() {
        let archive = downloads.join(asset.name);
        let url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{}",
            asset.name
        );
        crate::download::fetch_verified(&url, &archive, asset.sha256, true, cancel)?;
        if asset.name.ends_with(".zip") {
            crate::download::unpack_zip(&archive, &files)?;
        } else {
            crate::download::unpack_tar_gz(&archive, &files)?;
        }
        downloaded_archives.push(archive);
    }
    let server = files.join(SERVER);
    let runs = std::process::Command::new(&server)
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !runs {
        return Err(format!(
            "The downloaded {SERVER} does not start on this machine. Try `turnq engine install cpu`."
        ));
    }
    // Keep downloaded archives until the entire multi-asset build is unpacked
    // and verified, so an interrupted second download never re-downloads the first.
    for archive in downloaded_archives {
        let _ = fs::remove_file(&archive);
    }
    Ok(files)
}

fn write_record(root: &Path, record: &Record) -> Result<(), String> {
    let path = root.join(RECORD);
    let mut text = serde_json::to_string_pretty(record)
        .map_err(|error| format!("Cannot save {}: {error}.", path.display()))?;
    text.push('\n');
    fs::write(&path, text).map_err(|error| format!("Cannot save {}: {error}.", path.display()))
}

fn remove_other_builds(root: &Path, keep: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let is_build = entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("llama-"));
        if is_build && path != keep && path.is_dir() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(name: &str, nvidia: bool) -> Gpu {
        Gpu {
            name: name.into(),
            vram_bytes: 12 * crate::hardware::GIB,
            nvidia,
        }
    }

    #[test]
    fn the_graphics_card_and_platform_pick_the_build() {
        assert_eq!(
            backend_for_platform(Platform::WindowsX64, &[]),
            Backend::Cpu
        );
        assert_eq!(
            backend_for_platform(
                Platform::WindowsX64,
                &[gpu("AMD Radeon RX 7900 XTX", false)]
            ),
            Backend::Vulkan
        );
        assert_eq!(
            backend_for_platform(
                Platform::WindowsX64,
                &[
                    gpu("AMD Radeon RX 7900 XTX", false),
                    gpu("NVIDIA GeForce RTX 4070", true)
                ]
            ),
            Backend::Cuda
        );
        assert_eq!(
            backend_for_platform(
                Platform::LinuxX64,
                &[gpu("NVIDIA GeForce RTX 4070 Ti SUPER", true)]
            ),
            Backend::Cuda
        );
        assert_eq!(
            backend_for_platform(Platform::MacosArm64, &[]),
            Backend::Metal
        );
        assert_eq!(Backend::parse("CUDA"), Some(Backend::Cuda));
        assert_eq!(Backend::parse("metal"), Some(Backend::Metal));
    }

    #[test]
    fn pinned_builds_name_one_release_and_carry_full_digests() {
        for (platform, backends) in [
            (
                Platform::WindowsX64,
                &[Backend::Cuda, Backend::Vulkan, Backend::Cpu][..],
            ),
            (Platform::MacosArm64, &[Backend::Metal][..]),
            (
                Platform::LinuxX64,
                &[Backend::Cuda, Backend::Vulkan, Backend::Cpu][..],
            ),
            (Platform::LinuxArm64, &[Backend::Vulkan, Backend::Cpu][..]),
        ] {
            for &backend in backends {
                let assets = assets_for_platform(platform, backend);
                assert!(!assets.is_empty(), "{platform:?} {backend:?}");
                for asset in assets {
                    assert!(
                        asset.name.ends_with(".zip") || asset.name.ends_with(".tar.gz"),
                        "{}",
                        asset.name
                    );
                    assert!(
                        asset.name.contains(LLAMA_TAG)
                            || asset.name.starts_with("cudart-llama-bin-win-"),
                        "{}",
                        asset.name
                    );
                    assert_eq!(asset.sha256.len(), 64, "{}", asset.name);
                    assert!(asset.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
                }
            }
        }
        let win_cuda_mb: u64 = assets_for_platform(Platform::WindowsX64, Backend::Cuda)
            .iter()
            .map(|a| a.bytes)
            .sum::<u64>()
            / 1_000_000;
        assert_eq!(win_cuda_mb, 780);
    }

    #[test]
    fn the_default_engine_name_means_the_installed_build() {
        let installed = Some(PathBuf::from("builds").join(SERVER));
        assert_eq!(
            resolve_with(Path::new("llama-server"), installed.clone()),
            PathBuf::from("builds").join(SERVER)
        );
        let custom = Path::new("tools").join("llama-server");
        assert_eq!(resolve_with(&custom, installed), custom);
        assert_eq!(
            resolve_with(Path::new("llama-server"), None),
            PathBuf::from("llama-server")
        );
    }

    #[test]
    fn a_record_counts_only_while_its_server_exists() {
        let root = env::temp_dir().join(format!("turnq-engine-record-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("build")).unwrap();
        let record = Record {
            llama_cpp: LLAMA_TAG.into(),
            backend: Backend::Vulkan,
            server: root.join("build").join(SERVER),
        };
        write_record(&root, &record).unwrap();
        assert_eq!(installed_at(&root), None);
        fs::write(&record.server, b"").unwrap();
        assert_eq!(installed_at(&root), Some(record.clone()));
        assert!(record.is_current());

        fs::create_dir_all(root.join("llama-old-cpu")).unwrap();
        remove_other_builds(&root, &root.join("build"));
        assert!(!root.join("llama-old-cpu").exists());
        assert!(record.server.is_file());
        fs::remove_dir_all(&root).unwrap();
    }
}
