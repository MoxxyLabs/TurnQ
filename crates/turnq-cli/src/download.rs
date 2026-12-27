//! Resumable HTTP downloads with SHA-256 verification, ETag/If-Range safety,
//! and archive unpacking.
//!
//! Partial downloads (`.part`) are kept across transient network errors and user
//! cancellations so multi-gigabyte model weights resume with HTTP `Range` on
//! retry or re-run, and are removed only on SHA-256 mismatch.

use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use reqwest::header::{CONTENT_RANGE, ETAG, IF_RANGE, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HEADER_TIMEOUT: Duration = Duration::from_secs(30);
const CHUNK_TIMEOUT: Duration = Duration::from_secs(60);
const CANCEL_POLL: Duration = Duration::from_millis(150);
const MAX_RETRIES: usize = 4;
const MAX_TOTAL_RETRIES: usize = 64;

/// Exclusive cross-platform lock on `<part>.lock` held across resumable
/// download, verification, and final rename so two TurnQ processes cannot write
/// to the same `.part` file concurrently.
pub(crate) struct PartLock {
    path: PathBuf,
}

impl PartLock {
    pub(crate) fn acquire(part_path: &Path, label: &str) -> Result<Self, String> {
        if let Some(parent) = part_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Cannot create {}: {e}.", parent.display()))?;
            }
        }
        let lock_path = lock_path_for(part_path);
        for attempt in 0..2 {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return Ok(Self { path: lock_path });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    let existing_pid = fs::read_to_string(&lock_path)
                        .ok()
                        .and_then(|s| s.trim().parse::<u32>().ok());
                    let stale = match existing_pid {
                        Some(pid) => {
                            pid != std::process::id() && !crate::provider::daemon::is_pid_alive(pid)
                        }
                        None => lock_path
                            .metadata()
                            .and_then(|m| m.modified())
                            .ok()
                            .and_then(|t| t.elapsed().ok())
                            .is_some_and(|age| age > Duration::from_secs(10)),
                    };
                    if stale && attempt == 0 {
                        let _ = fs::remove_file(&lock_path);
                        continue;
                    }
                    let who = existing_pid
                        .map(|pid| format!(" (PID {pid})"))
                        .unwrap_or_default();
                    return Err(format!(
                        "Another TurnQ process{who} is already downloading {label} (lock: {}). Wait for it to finish, or remove that lock file if no download is running.",
                        lock_path.display()
                    ));
                }
                Err(e) => {
                    return Err(format!(
                        "Cannot lock {} for download: {e}.",
                        part_path.display()
                    ));
                }
            }
        }
        Err(format!(
            "Another TurnQ process is already downloading {label}. Wait for it to finish and try again."
        ))
    }
}

impl Drop for PartLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Streams `url` into `dest` via `<dest>.part` (resuming if a partial file
/// already exists) and checks the final SHA-256 digest. If `dest` already
/// exists with the expected SHA-256, returns immediately without downloading.
/// A file whose digest differs from `sha256` is removed; an interrupted
/// download keeps `.part` for the next attempt.
pub(crate) fn fetch_verified(
    url: &str,
    dest: &Path,
    sha256: &str,
    progress: bool,
    cancel: &AtomicBool,
) -> Result<(), String> {
    if dest.is_file() {
        if let Ok((existing_sha, _)) = hash_file_sha256(dest, cancel) {
            if existing_sha.eq_ignore_ascii_case(sha256) {
                return Ok(());
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled.".into());
        }
    }
    let name = url.rsplit('/').next().unwrap_or(url).to_owned();
    let part = part_path_for(dest);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("Cannot start the download: {error}."))?;
    let url_owned = url.to_owned();
    let (actual, _bytes, _part_lock) = runtime.block_on(stream_resumable(
        move |_refresh| {
            let u = url_owned.clone();
            async move { Ok(u) }
        },
        &part,
        None,
        &name,
        progress,
        cancel,
    ))?;
    if !actual.eq_ignore_ascii_case(sha256) {
        let _ = fs::remove_file(&part);
        let _ = fs::remove_file(etag_path_for(&part));
        return Err(format!(
            "{name} does not match its published SHA-256 (expected {sha256}, got {actual}). Partial download deleted."
        ));
    }
    crate::paths::replace_file(&part, dest)
        .map_err(|error| format!("Cannot save {}: {error}.", dest.display()))
}

fn part_path_for(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn lock_path_for(part: &Path) -> PathBuf {
    let mut os = part.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

fn etag_path_for(part: &Path) -> PathBuf {
    let mut os = part.as_os_str().to_os_string();
    os.push(".etag");
    PathBuf::from(os)
}

fn read_etag(part: &Path) -> Option<String> {
    fs::read_to_string(etag_path_for(part))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn write_etag(part: &Path, etag: &str) {
    let trimmed = etag.trim();
    if !trimmed.is_empty() {
        let _ = fs::write(etag_path_for(part), format!("{trimmed}\n"));
    }
}

fn extract_etag(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("x-linked-etag")
        .or_else(|| headers.get(ETAG))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Awaits `fut` with a timeout while polling `cancel` every 150 ms so Ctrl+C
/// interrupts stalled connections promptly without waiting for socket timeouts.
async fn await_or_cancel<T, F>(
    fut: F,
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<T, WaitAbort>
where
    F: Future<Output = T>,
{
    tokio::pin!(fut);
    let sleep = tokio::time::sleep(timeout);
    tokio::pin!(sleep);
    let mut ticker = tokio::time::interval(CANCEL_POLL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // First tick fires immediately; consume it so we check cancel right away.
    ticker.tick().await;
    if cancel.load(Ordering::Relaxed) {
        return Err(WaitAbort::Cancelled);
    }
    loop {
        tokio::select! {
            res = &mut fut => return Ok(res),
            _ = &mut sleep => return Err(WaitAbort::TimedOut),
            _ = ticker.tick() => {
                if cancel.load(Ordering::Relaxed) {
                    return Err(WaitAbort::Cancelled);
                }
            }
        }
    }
}

enum WaitAbort {
    Cancelled,
    TimedOut,
}

/// Resumable download into `part_path` with automatic retry on transient network
/// drops, `If-Range` / ETag change detection, and optional URL refresh
/// (`resolve_url(true)`) if a presigned URL expires mid-transfer. Never logs
/// full request URLs in errors. Returns `(sha256_hex, total_bytes)`.
pub(crate) async fn stream_resumable<F, Fut>(
    mut resolve_url: F,
    part_path: &Path,
    bearer_token: Option<&str>,
    label: &str,
    show_progress: bool,
    cancel: &AtomicBool,
) -> Result<(String, u64, PartLock), String>
where
    F: FnMut(bool) -> Fut,
    Fut: Future<Output = Result<String, String>>,
{
    let part_lock = PartLock::acquire(part_path, label)?;
    let client = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| format!("Cannot start the download: {}.", error.without_url()))?;

    let mut current_url = match await_or_cancel(resolve_url(false), HEADER_TIMEOUT, cancel).await {
        Ok(res) => res?,
        Err(WaitAbort::Cancelled) => return Err(cancelled_message(part_path)),
        Err(WaitAbort::TimedOut) => {
            return Err(format!("Timed out resolving download URL for {label}."));
        }
    };
    let mut retries_used: usize = 0;
    let mut total_retries: usize = 0;
    let mut refreshed_url = false;
    let mut used_resume = false;
    let mut reset_once = false;

    let inline_result: Option<(String, u64)> = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled_message(part_path));
        }

        let existing = part_path.metadata().map(|m| m.len()).unwrap_or(0);
        let saved_etag = (existing > 0).then(|| read_etag(part_path)).flatten();
        let mut req = client.get(&current_url);
        if let Some(token) = bearer_token {
            req = req.bearer_auth(token);
        }
        if existing > 0 {
            req = req.header(RANGE, format!("bytes={existing}-"));
            if let Some(etag) = &saved_etag {
                req = req.header(IF_RANGE, etag.as_str());
            }
        }

        let resp = match await_or_cancel(req.send(), HEADER_TIMEOUT, cancel).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(error)) => {
                let msg = error.without_url().to_string();
                if retries_used < MAX_RETRIES && total_retries < MAX_TOTAL_RETRIES {
                    retry_backoff(retries_used, show_progress, label, &msg, part_path, cancel)
                        .await?;
                    retries_used += 1;
                    total_retries += 1;
                    continue;
                }
                return Err(format!(
                    "Failed downloading {label}: {msg}. Partial download kept; re-run to resume."
                ));
            }
            Err(WaitAbort::Cancelled) => return Err(cancelled_message(part_path)),
            Err(WaitAbort::TimedOut) => {
                if retries_used < MAX_RETRIES && total_retries < MAX_TOTAL_RETRIES {
                    retry_backoff(
                        retries_used,
                        show_progress,
                        label,
                        "timed out waiting for server headers",
                        part_path,
                        cancel,
                    )
                    .await?;
                    retries_used += 1;
                    total_retries += 1;
                    continue;
                }
                return Err(format!(
                    "Download of {label} timed out waiting for server headers. Partial download kept; re-run to resume."
                ));
            }
        };

        let status = resp.status();

        // Presigned URLs (e.g. R2) can expire across long downloads or retries.
        // Refreshing the URL does not consume a retry attempt, and resets once
        // the new URL delivers bytes.
        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) && !refreshed_url {
            refreshed_url = true;
            match await_or_cancel(resolve_url(true), HEADER_TIMEOUT, cancel).await {
                Ok(Ok(fresh)) if !fresh.is_empty() && fresh != current_url => {
                    current_url = fresh;
                    continue;
                }
                Err(WaitAbort::Cancelled) => return Err(cancelled_message(part_path)),
                _ => {}
            }
        }

        // 416: either the file is already complete on disk, or `.part` is stale/larger.
        if status == StatusCode::RANGE_NOT_SATISFIABLE && existing > 0 {
            let remote_total = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_unsatisfiable_total);
            if remote_total == Some(existing) {
                break None;
            }
            if !reset_once {
                reset_once = true;
                let _ = fs::remove_file(part_path);
                let _ = fs::remove_file(etag_path_for(part_path));
                continue;
            }
            return Err(format!(
                "Download failed for {label} (HTTP 416 Range Not Satisfiable)."
            ));
        }

        if status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS {
            if retries_used < MAX_RETRIES && total_retries < MAX_TOTAL_RETRIES {
                retry_backoff(
                    retries_used,
                    show_progress,
                    label,
                    &format!("HTTP {}", status.as_u16()),
                    part_path,
                    cancel,
                )
                .await?;
                retries_used += 1;
                total_retries += 1;
                continue;
            }
            return Err(format!(
                "Download failed for {label} (HTTP {}). Partial download kept; re-run to resume.",
                status.as_u16()
            ));
        }

        if !status.is_success() {
            return Err(format!(
                "Download failed for {label} (HTTP {}).",
                status.as_u16()
            ));
        }

        let resp_etag = extract_etag(resp.headers());

        // Validate 206 Partial Content: both Content-Range start and ETag (if known)
        // must match our `.part`. Never write a wrong-offset 206 to byte 0: discard
        // the response, clear `.part`, and re-request cleanly from byte 0.
        let (mut file, mut written, expected_total, inline_hash) =
            if status == StatusCode::PARTIAL_CONTENT && existing > 0 {
                let range_hdr = resp
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                let etag_ok = match (&saved_etag, &resp_etag) {
                    (Some(saved), Some(remote)) => saved == remote,
                    _ => true,
                };
                if content_range_starts_at(range_hdr, existing) && etag_ok {
                    used_resume = true;
                    if let Some(etag) = &resp_etag {
                        write_etag(part_path, etag);
                    }
                    let total = parse_content_range_total(range_hdr)
                        .or_else(|| resp.content_length().map(|rem| existing + rem));
                    if show_progress {
                        if let Some(total) = total {
                            eprintln!(
                                "Resuming {label} from {:.1} MB / {:.1} MB ...",
                                existing as f64 / 1_048_576.0,
                                total as f64 / 1_048_576.0,
                            );
                        } else {
                            eprintln!(
                                "Resuming {label} from {:.1} MB ...",
                                existing as f64 / 1_048_576.0,
                            );
                        }
                    }
                    let f = OpenOptions::new()
                        .append(true)
                        .open(part_path)
                        .map_err(|e| format!("Cannot open {}: {e}.", part_path.display()))?;
                    (f, existing, total, false)
                } else {
                    drop(resp);
                    let _ = fs::remove_file(part_path);
                    let _ = fs::remove_file(etag_path_for(part_path));
                    if !reset_once {
                        reset_once = true;
                        continue;
                    }
                    return Err(format!(
                        "Server returned an invalid partial range for {label}."
                    ));
                }
            } else {
                let total = resp.content_length();
                let _ = fs::remove_file(etag_path_for(part_path));
                if let Some(etag) = &resp_etag {
                    write_etag(part_path, etag);
                }
                if show_progress {
                    if let Some(total) = total {
                        eprintln!(
                            "Downloading {label} ({:.1} MB) ...",
                            total as f64 / 1_048_576.0,
                        );
                    } else {
                        eprintln!("Downloading {label} ...");
                    }
                }
                let f = File::create(part_path)
                    .map_err(|e| format!("Cannot create {}: {e}.", part_path.display()))?;
                (f, 0u64, total, true)
            };

        let mut hasher = inline_hash.then(Sha256::new);
        let started = Instant::now();
        let session_start_bytes = written;
        let mut last_progress = Instant::now();
        let mut showed_progress = false;
        let mut resp = resp;
        let mut stream_err: Option<String> = None;

        loop {
            let next = match await_or_cancel(resp.chunk(), CHUNK_TIMEOUT, cancel).await {
                Ok(Ok(chunk)) => chunk,
                Ok(Err(error)) => {
                    stream_err = Some(error.without_url().to_string());
                    break;
                }
                Err(WaitAbort::Cancelled) => {
                    let _ = file.flush();
                    if showed_progress && show_progress {
                        eprintln!();
                    }
                    return Err(cancelled_message(part_path));
                }
                Err(WaitAbort::TimedOut) => {
                    stream_err = Some("connection timed out while reading".into());
                    break;
                }
            };
            let Some(chunk) = next else {
                break;
            };
            file.write_all(&chunk)
                .map_err(|e| format!("Failed writing {}: {e}.", part_path.display()))?;
            if let Some(h) = hasher.as_mut() {
                h.update(&chunk);
            }
            written += chunk.len() as u64;

            if show_progress && last_progress.elapsed() >= Duration::from_millis(250) {
                last_progress = Instant::now();
                let secs = started.elapsed().as_secs_f64().max(0.01);
                let mb_s = ((written - session_start_bytes) as f64 / 1_048_576.0) / secs;
                if let Some(total) = expected_total.filter(|&t| t > 0) {
                    let pct = ((written as f64 / total as f64) * 100.0).min(100.0);
                    eprint!(
                        "\r  {:.1} MB / {:.1} MB ({pct:3.0}%) · {:.1} MB/s   ",
                        written as f64 / 1_048_576.0,
                        total as f64 / 1_048_576.0,
                        mb_s
                    );
                } else {
                    eprint!(
                        "\r  {:.1} MB downloaded · {:.1} MB/s   ",
                        written as f64 / 1_048_576.0,
                        mb_s
                    );
                }
                let _ = io::stderr().flush();
                showed_progress = true;
            }
        }

        if showed_progress && show_progress {
            eprintln!();
        }
        file.flush()
            .map_err(|e| format!("Failed flushing {}: {e}.", part_path.display()))?;
        let _ = file.sync_all();
        drop(file);

        // Forward progress resets retry and URL-refresh budgets so multi-GB
        // transfers can recover from multiple drops or presigned URL expirations.
        if written > session_start_bytes {
            retries_used = 0;
            refreshed_url = false;
        }

        // Treat truncated stream (fewer bytes than Content-Length) as retryable.
        if stream_err.is_none() {
            if let Some(total) = expected_total {
                if written < total {
                    stream_err = Some(format!("incomplete transfer ({written} of {total} bytes)"));
                }
            }
        }

        if let Some(err) = stream_err {
            if retries_used < MAX_RETRIES && total_retries < MAX_TOTAL_RETRIES {
                retry_backoff(retries_used, show_progress, label, &err, part_path, cancel).await?;
                retries_used += 1;
                total_retries += 1;
                continue;
            }
            return Err(format!(
                "Download of {label} interrupted: {err}. Partial download kept; re-run to resume."
            ));
        }

        let inline = hasher
            .filter(|_| !used_resume)
            .map(|h| (crate::hex::encode(&h.finalize()), written));
        break inline;
    };

    let (sha, total) = match inline_result {
        Some(res) => res,
        None => hash_file_sha256(part_path, cancel)?,
    };
    let _ = fs::remove_file(etag_path_for(part_path));
    Ok((sha, total, part_lock))
}

fn cancelled_message(part_path: &Path) -> String {
    if part_path.metadata().is_ok_and(|m| m.len() > 0) {
        "Download cancelled. Partial download kept; re-run to resume.".into()
    } else {
        "Download cancelled.".into()
    }
}

async fn retry_backoff(
    attempt: usize,
    show_progress: bool,
    label: &str,
    reason: &str,
    part_path: &Path,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let wait = Duration::from_secs(1u64 << attempt.min(3));
    if show_progress {
        eprintln!(
            "Download of {label} interrupted ({reason}); retrying in {}s ...",
            wait.as_secs()
        );
    }
    match await_or_cancel(
        tokio::time::sleep(wait),
        wait + Duration::from_secs(1),
        cancel,
    )
    .await
    {
        Ok(()) | Err(WaitAbort::TimedOut) => Ok(()),
        Err(WaitAbort::Cancelled) => Err(cancelled_message(part_path)),
    }
}

fn content_range_starts_at(header: &str, expected_start: u64) -> bool {
    let Some(rest) = header.trim().strip_prefix("bytes ") else {
        return false;
    };
    let Some((start, _)) = rest.split_once('-') else {
        return false;
    };
    start.trim().parse::<u64>().ok() == Some(expected_start)
}

fn parse_content_range_total(header: &str) -> Option<u64> {
    let (_, total) = header.trim().rsplit_once('/')?;
    total.trim().parse::<u64>().ok()
}

fn parse_unsatisfiable_total(header: &str) -> Option<u64> {
    let rest = header.trim().strip_prefix("bytes */")?;
    rest.trim().parse::<u64>().ok()
}

pub(crate) fn hash_file_sha256(path: &Path, cancel: &AtomicBool) -> Result<(String, u64), String> {
    let file = File::open(path)
        .map_err(|e| format!("Cannot read {} for verification: {e}.", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled. Partial download kept; re-run to resume.".into());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {}: {e}.", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((crate::hex::encode(&hasher.finalize()), total))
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

/// Unpacks a `.tar.gz` archive (macOS and Linux llama.cpp release tarballs),
/// stripping the single top-level directory so binaries and shared libraries
/// from companion archives land side by side with symlinks and mode bits intact.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn unpack_tar_gz(archive: &Path, into: &Path) -> Result<(), String> {
    let unpacked = Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("--strip-components=1")
        .arg("-C")
        .arg(into)
        .stdin(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if unpacked {
        Ok(())
    } else {
        Err(format!(
            "Could not unpack {}. Ensure `tar` is installed on PATH.",
            archive.display()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use std::thread;

    fn sha256_hex(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        crate::hex::encode(&h.finalize())
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let mut r = [0u8; 4];
        getrandom::fill(&mut r).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "turnq-download-{tag}-{:08x}",
            u32::from_ne_bytes(r)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn parse_range_start(req: &str) -> Option<u64> {
        req.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if !k.eq_ignore_ascii_case("range") {
                return None;
            }
            v.trim()
                .strip_prefix("bytes=")?
                .split_once('-')?
                .0
                .parse::<u64>()
                .ok()
        })
    }

    fn parse_header<'a>(req: &'a str, name: &str) -> Option<&'a str> {
        req.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }

    #[test]
    fn resumes_after_mid_stream_drop_and_verifies_sha256() {
        let payload: Vec<u8> = (0..131_072u32).map(|i| (i % 251) as u8).collect();
        let expected = sha256_hex(&payload);
        let payload_srv = payload.clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
        let seen_ranges = Arc::new(std::sync::Mutex::new(Vec::<Option<u64>>::new()));
        let seen_clone = Arc::clone(&seen_ranges);

        let handle = thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let start = parse_range_start(&req);
                seen_clone.lock().unwrap().push(start);
                if attempt == 0 {
                    let half = payload_srv.len() / 2;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\netag: \"v1\"\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        payload_srv.len()
                    );
                    let _ = stream.write_all(&payload_srv[..half]);
                } else {
                    assert_eq!(parse_header(&req, "if-range"), Some("\"v1\""));
                    let offset = start.unwrap() as usize;
                    let rest = &payload_srv[offset..];
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\netag: \"v1\"\r\ncontent-range: bytes {offset}-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        payload_srv.len() - 1,
                        payload_srv.len(),
                        rest.len()
                    );
                    let _ = stream.write_all(rest);
                }
            }
        });

        let dir = temp_dir("resume-drop");
        let dest = dir.join("model.gguf");
        fetch_verified(&url, &dest, &expected, false, &AtomicBool::new(false)).unwrap();
        handle.join().unwrap();

        assert_eq!(fs::read(&dest).unwrap(), payload);
        assert_eq!(
            *seen_ranges.lock().unwrap(),
            vec![None, Some((payload.len() / 2) as u64)]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn restarts_cleanly_when_etag_changes_or_206_has_wrong_offset() {
        let new_payload = b"GGUF-new-upstream-version-bytes".to_vec();
        let expected = sha256_hex(&new_payload);

        // 1. Upstream file changed between runs (ETag mismatch on 206) -> restarts from 0.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/changed.gguf", listener.local_addr().unwrap());
        let srv_payload = new_payload.clone();
        let h1 = thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                if attempt == 0 {
                    // Server ignores If-Range and sends 206 with a NEW ETag -> client must reject & restart.
                    let offset = parse_range_start(&req).unwrap() as usize;
                    let rest = &srv_payload[offset..];
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\netag: \"v2\"\r\ncontent-range: bytes {offset}-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        srv_payload.len() - 1,
                        srv_payload.len(),
                        rest.len()
                    );
                    let _ = stream.write_all(rest);
                } else {
                    assert_eq!(parse_range_start(&req), None);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\netag: \"v2\"\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        srv_payload.len()
                    );
                    let _ = stream.write_all(&srv_payload);
                }
            }
        });
        let dir = temp_dir("etag-offset");
        let dest = dir.join("changed.gguf");
        let part = part_path_for(&dest);
        fs::write(&part, b"GGUF-old-b").unwrap();
        write_etag(&part, "\"v1\"");
        fetch_verified(&url, &dest, &expected, false, &AtomicBool::new(false)).unwrap();
        h1.join().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), new_payload);

        // 2. Server returns 206 with wrong Content-Range start offset -> client discards and restarts from 0.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let url2 = format!("http://{}/badoffset.gguf", listener2.local_addr().unwrap());
        let srv_payload2 = new_payload.clone();
        let h2 = thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener2.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                if attempt == 0 {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes 99-120/{}\r\ncontent-length: 4\r\nconnection: close\r\n\r\nJUNK",
                        srv_payload2.len()
                    );
                } else {
                    assert_eq!(parse_range_start(&req), None);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        srv_payload2.len()
                    );
                    let _ = stream.write_all(&srv_payload2);
                }
            }
        });
        let dest2 = dir.join("badoffset.gguf");
        fs::write(part_path_for(&dest2), b"GGUF-old").unwrap();
        fetch_verified(&url2, &dest2, &expected, false, &AtomicBool::new(false)).unwrap();
        h2.join().unwrap();
        assert_eq!(fs::read(&dest2).unwrap(), new_payload);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn handles_416_already_complete_and_refreshes_expired_url_on_403() {
        let payload = b"GGUF-complete-payload-for-416-and-403-refresh-tests".to_vec();
        let expected = sha256_hex(&payload);

        // 1. 416 with matching total length verifies existing `.part` without re-downloading.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/done.bin", listener.local_addr().unwrap());
        let len = payload.len();
        let h1 = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = write!(
                stream,
                "HTTP/1.1 416 Range Not Satisfiable\r\ncontent-range: bytes */{len}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
        });
        let dir = temp_dir("416-403");
        let dest = dir.join("done.bin");
        fs::write(part_path_for(&dest), &payload).unwrap();
        fetch_verified(&url, &dest, &expected, false, &AtomicBool::new(false)).unwrap();
        h1.join().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), payload);

        // 2. 403 triggers resolve_url(true) without burning retry budget, then resumes cleanly.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let p2 = payload.clone();
        let h2 = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener2.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.starts_with("GET /expired ") {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                    );
                } else {
                    let offset = parse_range_start(&req).unwrap_or(0) as usize;
                    let rest = &p2[offset..];
                    let _ = write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {offset}-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        p2.len() - 1,
                        p2.len(),
                        rest.len()
                    );
                    let _ = stream.write_all(rest);
                }
            }
        });
        let part2 = dir.join("refresh.bin.part");
        fs::write(&part2, &payload[..10]).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (sha, total, _lock) = rt
            .block_on(stream_resumable(
                move |refresh| {
                    let c = calls_ref.fetch_add(1, Ordering::SeqCst);
                    async move {
                        if refresh || c > 0 {
                            Ok(format!("http://{addr2}/fresh"))
                        } else {
                            Ok(format!("http://{addr2}/expired"))
                        }
                    }
                },
                &part2,
                None,
                "refresh.bin",
                false,
                &AtomicBool::new(false),
            ))
            .unwrap();
        h2.join().unwrap();
        assert_eq!(sha, expected);
        assert_eq!(total, payload.len() as u64);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn part_lock_rejects_concurrent_download_and_reclaims_stale_lock() {
        let dir = temp_dir("part-lock");
        let part = dir.join("weights.gguf.part");
        let guard = PartLock::acquire(&part, "weights.gguf").unwrap();
        let err = PartLock::acquire(&part, "weights.gguf")
            .err()
            .expect("second lock must fail while first is held");
        assert!(err.contains("already downloading"), "{err}");
        drop(guard);

        // Stale lock from a reaped child PID is reclaimed cleanly.
        let mut child = Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let dead_pid = child.id();
        let _ = child.wait();
        fs::write(lock_path_for(&part), format!("{dead_pid}\n")).unwrap();
        let reclaimed = PartLock::acquire(&part, "weights.gguf").unwrap();
        drop(reclaimed);
        assert!(!lock_path_for(&part).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fetch_verified_reuses_already_verified_dest_without_network() {
        let dir = temp_dir("verified-cache");
        let dest = dir.join("archive.tar.gz");
        let payload = b"already verified archive contents";
        fs::write(&dest, payload).unwrap();
        let expected = sha256_hex(payload);
        // Unreachable port proves fetch_verified returns immediately from the verified file.
        fetch_verified(
            "http://127.0.0.1:1/archive.tar.gz",
            &dest,
            &expected,
            false,
            &AtomicBool::new(false),
        )
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stream_resumable_resets_refresh_budget_after_progress() {
        let payload: Vec<u8> = (0..60u8).collect();
        let expected = sha256_hex(&payload);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let p = payload.clone();
        let srv = thread::spawn(move || {
            // 1: /v1 -> 403; 2: /v2 -> 200 partial (20 bytes) then drop;
            // 3: /v2 -> 403 (second expiry after progress); 4: /v3 -> 206 remaining 40 bytes.
            for step in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                match step {
                    0 => {
                        assert!(req.starts_with("GET /v1 "), "{req}");
                        let _ = write!(
                            stream,
                            "HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        );
                    }
                    1 => {
                        assert!(req.starts_with("GET /v2 "), "{req}");
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                            p.len()
                        );
                        let _ = stream.write_all(&p[..20]);
                    }
                    2 => {
                        assert!(req.starts_with("GET /v2 "), "{req}");
                        let _ = write!(
                            stream,
                            "HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                        );
                    }
                    _ => {
                        assert!(req.starts_with("GET /v3 "), "{req}");
                        let offset = parse_range_start(&req).unwrap() as usize;
                        assert_eq!(offset, 20);
                        let rest = &p[offset..];
                        let _ = write!(
                            stream,
                            "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {offset}-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                            p.len() - 1,
                            p.len(),
                            rest.len()
                        );
                        let _ = stream.write_all(rest);
                    }
                }
            }
        });

        let dir = temp_dir("multi-refresh");
        let part = dir.join("multi.bin.part");
        let version = Arc::new(AtomicUsize::new(1));
        let v_ref = Arc::clone(&version);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (sha, total, _lock) = rt
            .block_on(stream_resumable(
                move |refresh| {
                    let v = if refresh {
                        v_ref.fetch_add(1, Ordering::SeqCst) + 1
                    } else {
                        v_ref.load(Ordering::SeqCst)
                    };
                    async move { Ok(format!("http://{addr}/v{v}")) }
                },
                &part,
                None,
                "multi.bin",
                false,
                &AtomicBool::new(false),
            ))
            .unwrap();
        srv.join().unwrap();
        assert_eq!(sha, expected);
        assert_eq!(total, payload.len() as u64);
        assert_eq!(version.load(Ordering::SeqCst), 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn retry_backoff_honors_cancel_promptly() {
        let dir = temp_dir("cancel-backoff");
        let part = dir.join("slow.bin.part");
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            cancel_bg.store(true, Ordering::Relaxed);
        });
        let started = Instant::now();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt
            .block_on(retry_backoff(3, false, "slow.bin", "drop", &part, &cancel))
            .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "expected prompt cancel, waited {:?}",
            started.elapsed()
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
