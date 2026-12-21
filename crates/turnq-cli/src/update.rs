//! Self-update command (`turnq update [--check] [--json]`) and non-blocking
//! background update check on startup.
//!
//! Respects `TURNQ_NO_UPDATE_CHECK=1` (and `CI`) for strict air-gapped or
//! automated environments. Startup checks read a local cache file (<1 ms) and
//! only refresh from GitHub Releases in a detached background thread when the
//! cache is older than 6 hours.

use crate::paths::PathExt;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering as CmpOrdering;
use std::env;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const GITHUB_REPO: &str = "MoxxyLabs/TurnQ";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const CHECK_TTL_SECS: u64 = 6 * 60 * 60; // 6 hours
const BACKGROUND_TIMEOUT: Duration = Duration::from_secs(4);
const API_TIMEOUT: Duration = Duration::from_secs(20);
const DOWNLOAD_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone, Debug)]
pub struct UpdateOptions {
    pub check_only: bool,
    pub json: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct UpdateResult {
    pub current_version: String,
    pub latest_version: String,
    pub latest_tag: String,
    pub release_url: String,
    pub update_available: bool,
    pub updated: bool,
    pub method: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UpdateCache {
    checked_at_unix: u64,
    latest_tag: String,
    latest_version: String,
    release_url: String,
}

#[derive(Clone, Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    html_url: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedVersion {
    major: u64,
    minor: u64,
    patch: u64,
    prerelease: Vec<PrePart>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PrePart {
    Num(u64),
    Text(String),
}

impl Ord for PrePart {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        match (self, other) {
            (PrePart::Num(a), PrePart::Num(b)) => a.cmp(b),
            (PrePart::Num(_), PrePart::Text(_)) => CmpOrdering::Less,
            (PrePart::Text(_), PrePart::Num(_)) => CmpOrdering::Greater,
            (PrePart::Text(a), PrePart::Text(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PrePart {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParsedVersion {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(
                || match (self.prerelease.is_empty(), other.prerelease.is_empty()) {
                    (true, true) => CmpOrdering::Equal,
                    // Stable release is newer than any prerelease of the same core version
                    (true, false) => CmpOrdering::Greater,
                    (false, true) => CmpOrdering::Less,
                    (false, false) => self.prerelease.cmp(&other.prerelease),
                },
            )
    }
}

impl PartialOrd for ParsedVersion {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

fn parse_version(raw: &str) -> Option<ParsedVersion> {
    let trimmed = raw.trim().trim_start_matches('v');
    let without_build = trimmed.split('+').next()?;
    let (core, pre) = match without_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (without_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let prerelease = match pre {
        Some(p) if !p.is_empty() => p
            .split('.')
            .map(|seg| match seg.parse::<u64>() {
                Ok(n) => PrePart::Num(n),
                Err(_) => PrePart::Text(seg.to_ascii_lowercase()),
            })
            .collect(),
        _ => Vec::new(),
    };
    Some(ParsedVersion {
        major,
        minor,
        patch,
        prerelease,
    })
}

pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_version(current), parse_version(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn update_check_disabled() -> bool {
    let opt_out = env::var("TURNQ_NO_UPDATE_CHECK")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let in_ci = env::var("CI")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true"));
    opt_out || in_ci
}

fn cache_path() -> Option<PathBuf> {
    let home = if cfg!(windows) {
        env::var_os("USERPROFILE").or_else(|| env::var_os("HOME"))
    } else {
        env::var_os("HOME")
    }?;
    Some(PathBuf::from(home).join(".turnq").join("update_check.json"))
}

fn read_cache(path: &Path) -> Option<UpdateCache> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_cache(path: &Path, cache: &UpdateCache) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut bytes) = serde_json::to_vec_pretty(cache) {
        bytes.push(b'\n');
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, &bytes).is_ok() {
            let _ = crate::paths::replace_file(&tmp, path);
        }
    }
}

fn fetch_latest_release(timeout: Duration) -> Result<(String, String, String), String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Cannot start update check runtime: {e}."))?;

    rt.block_on(async {
        let client = reqwest::Client::builder()
            .connect_timeout(timeout.min(DOWNLOAD_CONNECT_TIMEOUT))
            .timeout(timeout)
            .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| format!("Cannot build HTTP client: {e}."))?;

        let url = format!("https://api.github.com/repos/{GITHUB_REPO}/releases?per_page=15");
        let resp = client
            .get(&url)
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
            .map_err(|e| format!("Failed checking GitHub releases: {e}."))?;

        if !resp.status().is_success() {
            return Err(format!(
                "GitHub Releases API returned HTTP {}.",
                resp.status().as_u16()
            ));
        }

        let releases: Vec<GithubRelease> = resp
            .json()
            .await
            .map_err(|e| format!("Invalid GitHub Releases JSON: {e}."))?;

        let best = releases
            .into_iter()
            .filter(|r| !r.draft)
            .filter_map(|r| {
                let parsed = parse_version(&r.tag_name)?;
                Some((parsed, r))
            })
            .max_by(|(a, _), (b, _)| a.cmp(b))
            .map(|(_, r)| r)
            .ok_or_else(|| format!("No published TurnQ releases found in {GITHUB_REPO}."))?;

        let tag = best.tag_name.trim().to_owned();
        let ver = tag.trim_start_matches('v').to_owned();
        let html_url = if best.html_url.trim().is_empty() {
            format!("https://github.com/{GITHUB_REPO}/releases/tag/{tag}")
        } else {
            best.html_url.trim().to_owned()
        };
        Ok((tag, ver, html_url))
    })
}

/// Non-blocking startup hook for interactive REPL sessions.
///
/// Immediately returns a one-line notice if a newer TurnQ version is already in
/// `~/.turnq/update_check.json`, and spawns a quiet background refresh when the
/// cache is missing or older than 6 hours. Adds ~0 ms to startup latency.
pub fn startup_update_notice() -> Option<String> {
    if update_check_disabled() || !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return None;
    }
    let path = cache_path()?;
    let cached = read_cache(&path);
    let now = now_unix();
    let stale = cached
        .as_ref()
        .is_none_or(|c| now.saturating_sub(c.checked_at_unix) >= CHECK_TTL_SECS);

    if stale {
        let bg_path = path.clone();
        let _ = thread::Builder::new()
            .name("turnq-update-check".into())
            .spawn(move || {
                if let Ok((tag, ver, url)) = fetch_latest_release(BACKGROUND_TIMEOUT) {
                    write_cache(
                        &bg_path,
                        &UpdateCache {
                            checked_at_unix: now_unix(),
                            latest_tag: tag,
                            latest_version: ver,
                            release_url: url,
                        },
                    );
                }
            });
    }

    let c = cached?;
    if is_newer_version(CURRENT_VERSION, &c.latest_version) {
        Some(format_update_notice(CURRENT_VERSION, &c.latest_tag))
    } else {
        None
    }
}

fn format_update_notice(current: &str, latest_tag: &str) -> String {
    format!(
        "Update available: TurnQ {latest_tag} (current v{current}). Run `turnq update` to upgrade."
    )
}

/// Interactive `/update` check inside REPL (never mutates the running binary).
pub fn check_for_repl() -> String {
    match fetch_latest_release(API_TIMEOUT) {
        Ok((tag, ver, url)) => {
            if let Some(path) = cache_path() {
                write_cache(
                    &path,
                    &UpdateCache {
                        checked_at_unix: now_unix(),
                        latest_tag: tag.clone(),
                        latest_version: ver.clone(),
                        release_url: url.clone(),
                    },
                );
            }
            if is_newer_version(CURRENT_VERSION, &ver) {
                format!(
                    "Update available: TurnQ {tag} (current v{CURRENT_VERSION}).\nExit chat (/exit) and run `turnq update` to upgrade.\nRelease: {url}"
                )
            } else {
                format!("TurnQ v{CURRENT_VERSION} is up to date (latest: {tag}).")
            }
        }
        Err(err) => format!("Could not check for updates: {err}"),
    }
}

fn is_homebrew_install_path(exe_path: &Path) -> bool {
    let s = exe_path.to_string_lossy();
    s.contains("/Cellar/turnq/")
        || s.contains("/opt/homebrew/")
        || s.contains("/home/linuxbrew/.linuxbrew/")
}

fn current_target_triple() -> Option<&'static str> {
    match (env::consts::OS, env::consts::ARCH) {
        ("macos", "aarch64") => Some("aarch64-apple-darwin"),
        ("macos", "x86_64") => Some("x86_64-apple-darwin"),
        ("linux", "aarch64") => Some("aarch64-unknown-linux-gnu"),
        ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
        ("windows", "x86_64") => Some("x86_64-pc-windows-msvc"),
        _ => None,
    }
}

fn parse_sha256sums(raw: &str, asset_name: &str) -> Option<String> {
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next()?;
        if name == asset_name && hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn upgrade_via_homebrew(json: bool) -> Result<(), String> {
    let mut upd = Command::new("brew");
    upd.args(["update", "--quiet"]);
    if json {
        upd.stdout(Stdio::null()).stderr(Stdio::null());
    }
    let _ = upd.status();

    let mut cmd = Command::new("brew");
    cmd.args(["upgrade", "moxxylabs/tap/turnq"]);
    cmd.env("HOMEBREW_NO_AUTO_UPDATE", "1");
    if json {
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
    }
    let status = cmd
        .status()
        .map_err(|e| format!("Failed launching `brew upgrade`: {e}."))?;
    if !status.success() {
        return Err(
            "Homebrew upgrade did not complete cleanly. Run `brew update && brew upgrade moxxylabs/tap/turnq` manually."
                .into(),
        );
    }
    Ok(())
}

fn upgrade_standalone(
    tag: &str,
    exe_path: &Path,
    triple: &str,
    json: bool,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let (archive_kind, binary_name) = if cfg!(windows) {
        ("zip", "turnq.exe")
    } else {
        ("tar.gz", "turnq")
    };
    let asset_name = format!("turnq-{tag}-{triple}.{archive_kind}");
    let sums_url = format!("https://github.com/{GITHUB_REPO}/releases/download/{tag}/SHA256SUMS");
    let asset_url =
        format!("https://github.com/{GITHUB_REPO}/releases/download/{tag}/{asset_name}");

    let parent_dir = exe_path
        .parent()
        .ok_or("Cannot determine parent directory of current turnq binary.")?;
    let mut rand = [0u8; 6];
    getrandom::fill(&mut rand).map_err(|e| format!("RNG error: {e}."))?;
    let stage_dir = parent_dir.join(format!(
        ".turnq-update-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        rand[0], rand[1], rand[2], rand[3], rand[4], rand[5]
    ));
    fs::create_dir_all(&stage_dir).map_err(|e| {
        format!(
            "Cannot write to {} (check permissions or run with appropriate access): {e}.",
            parent_dir.display()
        )
    })?;

    let result = (|| -> Result<(), String> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("Cannot start download runtime: {e}."))?;

        let archive_path = stage_dir.join(&asset_name);

        rt.block_on(async {
            let client = reqwest::Client::builder()
                .connect_timeout(DOWNLOAD_CONNECT_TIMEOUT)
                .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
                .build()
                .map_err(|e| format!("Cannot build HTTP client: {e}."))?;

            let sums_resp = client
                .get(&sums_url)
                .send()
                .await
                .map_err(|e| format!("Failed downloading SHA256SUMS: {e}."))?;
            if sums_resp.status() != StatusCode::OK {
                return Err(format!(
                    "Could not fetch SHA256SUMS for {tag} (HTTP {}).",
                    sums_resp.status().as_u16()
                ));
            }
            let sums_text = sums_resp
                .text()
                .await
                .map_err(|e| format!("Failed reading SHA256SUMS: {e}."))?;
            let expected_sha = parse_sha256sums(&sums_text, &asset_name).ok_or_else(|| {
                format!("SHA256SUMS for {tag} does not list {asset_name}.")
            })?;

            if !json {
                eprintln!("Downloading {asset_name} ...");
            }
            let mut dl = client
                .get(&asset_url)
                .send()
                .await
                .map_err(|e| format!("Failed downloading {asset_name}: {e}."))?;
            if !dl.status().is_success() {
                return Err(format!(
                    "Download failed for {asset_name} (HTTP {}).",
                    dl.status().as_u16()
                ));
            }

            let mut file = File::create(&archive_path)
                .map_err(|e| format!("Cannot create {}: {e}.", archive_path.display()))?;
            let mut hasher = Sha256::new();
            while let Some(chunk) = dl
                .chunk()
                .await
                .map_err(|e| format!("Download interrupted: {e}."))?
            {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Update cancelled.".into());
                }
                file.write_all(&chunk)
                    .map_err(|e| format!("Failed writing archive: {e}."))?;
                hasher.update(&chunk);
            }
            file.flush()
                .map_err(|e| format!("Failed flushing archive: {e}."))?;

            let actual_sha = crate::hex::encode(&hasher.finalize());
            if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
                return Err(format!(
                    "SHA-256 verification failed for {asset_name}: expected {expected_sha}, got {actual_sha}."
                ));
            }
            Ok(())
        })?;

        if cfg!(windows) {
            crate::download::unpack_zip(&archive_path, &stage_dir)?;
        } else {
            let extract_status = Command::new("tar")
                .args(["-xzf"])
                .arg(&archive_path)
                .arg("-C")
                .arg(&stage_dir)
                .status()
                .map_err(|e| format!("Failed running `tar` to extract update: {e}."))?;
            if !extract_status.success() {
                return Err("Failed extracting TurnQ update archive.".into());
            }
        }

        let new_bin = stage_dir.join(binary_name);
        if !new_bin.is_file() {
            return Err(format!(
                "Update archive did not contain a `{binary_name}` executable."
            ));
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&new_bin, fs::Permissions::from_mode(0o755));
        }

        let ver_out = Command::new(&new_bin)
            .arg("--version")
            .output()
            .map_err(|e| format!("Downloaded TurnQ binary failed smoke test: {e}."))?;
        if !ver_out.status.success() {
            return Err("Downloaded TurnQ binary failed `--version` verification.".into());
        }

        replace_executable(&new_bin, exe_path).map_err(|e| {
            format!(
                "Cannot replace {} with updated binary: {e}.",
                exe_path.display()
            )
        })?;
        Ok(())
    })();

    let _ = fs::remove_dir_all(&stage_dir);
    result
}

/// Puts `new` in place of the executable at `current`. Windows does not let a
/// running program be overwritten, only renamed, so the old one moves aside
/// and is removed by the next update.
fn replace_executable(new: &Path, current: &Path) -> io::Result<()> {
    if !cfg!(windows) {
        return fs::rename(new, current);
    }
    let aside = current.with_extension("old.exe");
    let _ = fs::remove_file(&aside);
    fs::rename(current, &aside)?;
    fs::rename(new, current).inspect_err(|_| {
        let _ = fs::rename(&aside, current);
    })
}

pub fn run(opts: &UpdateOptions, cancel: &AtomicBool) -> Result<UpdateResult, String> {
    let (latest_tag, latest_version, release_url) = fetch_latest_release(API_TIMEOUT)?;
    if let Some(path) = cache_path() {
        write_cache(
            &path,
            &UpdateCache {
                checked_at_unix: now_unix(),
                latest_tag: latest_tag.clone(),
                latest_version: latest_version.clone(),
                release_url: release_url.clone(),
            },
        );
    }

    let update_available = is_newer_version(CURRENT_VERSION, &latest_version);
    if !update_available {
        return Ok(UpdateResult {
            current_version: CURRENT_VERSION.to_owned(),
            latest_version,
            latest_tag: latest_tag.clone(),
            release_url,
            update_available: false,
            updated: false,
            method: "none".into(),
            message: format!("TurnQ v{CURRENT_VERSION} is already up to date ({latest_tag})."),
        });
    }

    if opts.check_only {
        return Ok(UpdateResult {
            current_version: CURRENT_VERSION.to_owned(),
            latest_version,
            latest_tag: latest_tag.clone(),
            release_url,
            update_available: true,
            updated: false,
            method: "check".into(),
            message: format!(
                "Update available: TurnQ {latest_tag} (current v{CURRENT_VERSION}). Run `turnq update` to install."
            ),
        });
    }

    let exe_path = env::current_exe()
        .and_then(|p| p.canonical().or(Ok(p)))
        .map_err(|e| format!("Cannot locate current turnq binary: {e}."))?;

    if is_homebrew_install_path(&exe_path) {
        if !opts.json {
            eprintln!(
                "Detected Homebrew installation. Updating TurnQ to {latest_tag} via brew ..."
            );
        }
        upgrade_via_homebrew(opts.json)?;
        return Ok(UpdateResult {
            current_version: CURRENT_VERSION.to_owned(),
            latest_version,
            latest_tag: latest_tag.clone(),
            release_url,
            update_available: true,
            updated: true,
            method: "homebrew".into(),
            message: format!("Updated TurnQ to {latest_tag} via Homebrew."),
        });
    }

    let triple = current_target_triple().ok_or_else(|| {
        format!(
            "No prebuilt release binary for {}/{}. Download manually from {release_url}.",
            env::consts::OS,
            env::consts::ARCH
        )
    })?;

    upgrade_standalone(&latest_tag, &exe_path, triple, opts.json, cancel)?;
    Ok(UpdateResult {
        current_version: CURRENT_VERSION.to_owned(),
        latest_version,
        latest_tag: latest_tag.clone(),
        release_url,
        update_available: true,
        updated: true,
        method: "github-release".into(),
        message: format!(
            "Updated TurnQ v{CURRENT_VERSION} -> {latest_tag} ({}) with verified SHA-256.",
            exe_path.display()
        ),
    })
}

pub fn render_update_result(res: &UpdateResult) -> String {
    let mut out = format!("{}\n", res.message);
    if res.update_available && !res.updated {
        out.push_str(&format!("  release: {}\n", res.release_url));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_semver_and_numeric_prereleases_correctly() {
        assert!(is_newer_version("0.1.0-alpha.9", "0.1.0-alpha.10"));
        assert!(is_newer_version("0.1.0-alpha.9", "v0.1.0-alpha.10"));
        assert!(is_newer_version("0.1.0-alpha.99", "0.1.0"));
        assert!(is_newer_version("0.1.0", "0.2.0-alpha.1"));
        assert!(!is_newer_version("0.1.0-alpha.10", "0.1.0-alpha.9"));
        assert!(!is_newer_version("0.1.0", "0.1.0-alpha.99"));
        assert!(!is_newer_version("0.1.0-alpha.9", "0.1.0-alpha.9"));
    }

    #[test]
    fn parses_sha256sums_and_detects_homebrew_paths() {
        let sha = "a".repeat(64);
        let sums = format!(
            "{sha}  turnq-v0.1.0-alpha.10-aarch64-apple-darwin.tar.gz\n{}",
            "not-a-hash  other.tar.gz"
        );
        assert_eq!(
            parse_sha256sums(&sums, "turnq-v0.1.0-alpha.10-aarch64-apple-darwin.tar.gz").as_deref(),
            Some(sha.as_str())
        );
        assert!(parse_sha256sums(&sums, "missing.tar.gz").is_none());

        assert!(is_homebrew_install_path(Path::new(
            "/opt/homebrew/Cellar/turnq/0.1.0-alpha.9/bin/turnq"
        )));
        assert!(!is_homebrew_install_path(Path::new(
            "/Users/dev/.local/bin/turnq"
        )));
    }

    #[test]
    fn caches_and_formats_update_notice() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir = env::temp_dir().join(format!(
            "turnq-update-cache-test-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        let path = dir.join("update_check.json");
        let entry = UpdateCache {
            checked_at_unix: 1_900_000_000,
            latest_tag: "v0.2.0".into(),
            latest_version: "0.2.0".into(),
            release_url: "https://github.com/MoxxyLabs/TurnQ/releases/tag/v0.2.0".into(),
        };
        write_cache(&path, &entry);
        let loaded = read_cache(&path).unwrap();
        assert_eq!(loaded.latest_tag, "v0.2.0");
        assert!(format_update_notice("0.1.0-alpha.9", "v0.2.0").contains("turnq update"));
        let _ = fs::remove_dir_all(&dir);
    }
}
