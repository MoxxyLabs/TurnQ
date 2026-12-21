//! Downloads a release file and checks it against a known SHA-256.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const PROGRESS_STEP_BYTES: u64 = 64 * 1024 * 1024;

/// Streams `url` into `dest`. A file whose digest differs from `sha256` is
/// removed. `progress` prints the amount downloaded to stderr as it grows.
pub(crate) fn fetch_verified(
    url: &str,
    dest: &Path,
    sha256: &str,
    progress: bool,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let result = fetch(url, dest, sha256, progress, cancel);
    if result.is_err() {
        let _ = fs::remove_file(dest);
    }
    result
}

/// Unpacks a zip archive on Windows, which ships bsdtar. A `tar` earlier on
/// PATH may be GNU tar, which does not read zip.
pub(crate) fn unpack_zip(archive: &Path, into: &Path) -> Result<(), String> {
    let tar = std::env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join("System32").join("tar.exe"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("tar"));
    let unpacked = Command::new(tar)
        .arg("-xf")
        .arg(archive)
        .arg("-C")
        .arg(into)
        .stdin(Stdio::null())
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

fn fetch(
    url: &str,
    dest: &Path,
    sha256: &str,
    progress: bool,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let name = url.rsplit('/').next().unwrap_or(url);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("Cannot start the download: {error}."))?;
    runtime.block_on(async {
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| format!("Cannot start the download: {error}."))?;
        let mut response = client
            .get(url)
            .send()
            .await
            .map_err(|error| format!("Could not download {name}: {error}."))?;
        if !response.status().is_success() {
            return Err(format!(
                "Could not download {name} (HTTP {}).",
                response.status().as_u16()
            ));
        }
        let total = response.content_length();
        let mut file = File::create(dest)
            .map_err(|error| format!("Cannot create {}: {error}.", dest.display()))?;
        let mut hasher = Sha256::new();
        let mut downloaded = 0u64;
        let mut reported = 0u64;
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| format!("The download of {name} was interrupted: {error}."))?
        {
            if cancel.load(Ordering::Relaxed) {
                return Err("Download cancelled.".into());
            }
            file.write_all(&chunk)
                .map_err(|error| format!("Cannot write {}: {error}.", dest.display()))?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;
            if progress && downloaded - reported >= PROGRESS_STEP_BYTES {
                reported = downloaded;
                let mib = |bytes: u64| bytes as f64 / 1_048_576.0;
                match total {
                    Some(total) => eprintln!(
                        "  {:.0} MB of {:.0} MB ({:.0}%)",
                        mib(downloaded),
                        mib(total),
                        downloaded as f64 / total.max(1) as f64 * 100.0
                    ),
                    None => eprintln!("  {:.0} MB", mib(downloaded)),
                }
            }
        }
        file.flush()
            .map_err(|error| format!("Cannot write {}: {error}.", dest.display()))?;
        let actual = crate::hex::encode(&hasher.finalize());
        if !actual.eq_ignore_ascii_case(sha256) {
            return Err(format!(
                "{name} does not match its published SHA-256 (expected {sha256}, got {actual})."
            ));
        }
        Ok(())
    })
}
