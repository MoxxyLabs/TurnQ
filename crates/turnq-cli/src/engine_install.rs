//! Installs a pinned llama.cpp build on Windows, where no package manager ships
//! one next to TurnQ (`turnq engine install`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::gpu::Gpu;

/// The llama.cpp release the builds come from. `b13368` is the build tag of
/// v1.2.0, the version Homebrew installs on macOS and Linux.
pub(crate) const LLAMA_VERSION: &str = "1.2.0";
const LLAMA_TAG: &str = "b13368";
const SERVER: &str = "llama-server.exe";
const RECORD: &str = "engine.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Backend {
    Cuda,
    Vulkan,
    Cpu,
}

struct Asset {
    name: &'static str,
    sha256: &'static str,
    bytes: u64,
}

impl Backend {
    pub(crate) const CHOICES: &'static str = "cuda, vulkan or cpu";

    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Some(Self::Cuda),
            "vulkan" => Some(Self::Vulkan),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Cuda => "NVIDIA graphics cards (CUDA 12)",
            Self::Vulkan => "AMD and Intel graphics cards (Vulkan)",
            Self::Cpu => "the processor only",
        }
    }

    // The CUDA 12.4 build runs on every card and driver that CUDA 12 supports. Its
    // runtime libraries ship separately and unpack next to the server.
    fn assets(self) -> &'static [Asset] {
        match self {
            Self::Cuda => &[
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
            Self::Vulkan => &[Asset {
                name: "llama-b13368-bin-win-vulkan-x64.zip",
                sha256: "77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07",
                bytes: 30_696_248,
            }],
            Self::Cpu => &[Asset {
                name: "llama-b13368-bin-win-cpu-x64.zip",
                sha256: "6ddc1b22f4d41c191097cb1474e6ccc64d76f006c2b178cb04c61e64cddc103f",
                bytes: 27_446_602,
            }],
        }
    }

    pub(crate) fn download_mb(self) -> u64 {
        self.assets().iter().map(|asset| asset.bytes).sum::<u64>() / 1_000_000
    }
}

/// The build that uses this machine's graphics card. Integrated graphics share
/// system memory and gain little over the processor, so they get the CPU build.
pub(crate) fn backend_for(gpus: &[Gpu]) -> Backend {
    if gpus.iter().any(|gpu| gpu.nvidia) {
        Backend::Cuda
    } else if gpus.is_empty() {
        Backend::Cpu
    } else {
        Backend::Vulkan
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
    cfg!(all(windows, target_arch = "x86_64"))
}

fn root() -> Option<PathBuf> {
    if !supported() {
        return None;
    }
    env::var_os("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .map(|base| PathBuf::from(base).join("TurnQ").join("engine"))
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

/// Downloads the pinned build for `backend`, or for this machine's graphics
/// card, verifies it and makes it the default engine.
pub(crate) fn install(
    backend: Option<Backend>,
    force: bool,
    cancel: &AtomicBool,
) -> Result<Installed, String> {
    let Some(root) = root() else {
        return Err(
            "TurnQ installs llama.cpp itself on 64-bit Windows only. On macOS and Linux run `brew install llama.cpp`, or download a build from https://github.com/ggml-org/llama.cpp/releases and set `engine` in the profile.".into(),
        );
    };
    let backend = backend.unwrap_or_else(|| backend_for(crate::gpu::dedicated()));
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
    let stage = root.join(format!(".stage-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    let result = stage_build(backend, &stage, cancel).and_then(|files| {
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
    Ok(Installed {
        record,
        downloaded: true,
    })
}

/// Downloads and unpacks the build into `stage/files` and runs the server once.
fn stage_build(backend: Backend, stage: &Path, cancel: &AtomicBool) -> Result<PathBuf, String> {
    let files = stage.join("files");
    fs::create_dir_all(&files)
        .map_err(|error| format!("Cannot create {}: {error}.", files.display()))?;
    eprintln!(
        "Downloading llama.cpp {LLAMA_VERSION} for {} ({} MB) ...",
        backend.label(),
        backend.download_mb()
    );
    for asset in backend.assets() {
        let archive = stage.join(asset.name);
        let url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{}",
            asset.name
        );
        crate::download::fetch_verified(&url, &archive, asset.sha256, true, cancel)?;
        unpack(&archive, &files)?;
        let _ = fs::remove_file(&archive);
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
    Ok(files)
}

/// Windows ships bsdtar, which reads zip archives. A `tar` earlier on PATH may
/// be GNU tar, which does not.
fn unpack(archive: &Path, into: &Path) -> Result<(), String> {
    let tar = env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join("System32").join("tar.exe"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("tar"));
    let unpacked = std::process::Command::new(tar)
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(into)
        .stdin(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if unpacked {
        Ok(())
    } else {
        Err(format!(
            "Could not unpack {}. TurnQ needs tar.exe, which Windows 10 and later include.",
            archive.display()
        ))
    }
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
    fn the_graphics_card_picks_the_build() {
        assert_eq!(backend_for(&[]), Backend::Cpu);
        assert_eq!(
            backend_for(&[gpu("AMD Radeon RX 7900 XTX", false)]),
            Backend::Vulkan
        );
        assert_eq!(
            backend_for(&[
                gpu("AMD Radeon RX 7900 XTX", false),
                gpu("NVIDIA GeForce RTX 4070", true)
            ]),
            Backend::Cuda
        );
        assert_eq!(Backend::parse("CUDA"), Some(Backend::Cuda));
        assert_eq!(Backend::parse("metal"), None);
    }

    #[test]
    fn pinned_builds_name_one_release_and_carry_full_digests() {
        for backend in [Backend::Cuda, Backend::Vulkan, Backend::Cpu] {
            for asset in backend.assets() {
                assert!(asset.name.ends_with("-x64.zip"), "{}", asset.name);
                assert!(
                    asset
                        .name
                        .starts_with(&format!("llama-{LLAMA_TAG}-bin-win-"))
                        || asset.name.starts_with("cudart-llama-bin-win-"),
                    "{}",
                    asset.name
                );
                assert_eq!(asset.sha256.len(), 64, "{}", asset.name);
                assert!(asset.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
            }
        }
        assert_eq!(Backend::Cuda.download_mb(), 780);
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
