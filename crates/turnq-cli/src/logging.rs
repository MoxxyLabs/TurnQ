//! Lightweight diagnostic and crash logging for TurnQ (`~/.turnq/turnq.log`).
//!
//! Writes bounded, `0o600`-protected log lines with UTC timestamps and installs
//! a global panic hook that records the thread, location, payload, and full
//! backtrace before exiting. Never logs user prompts or secret values.

use crate::provider::daemon;
use std::backtrace::Backtrace;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::panic::PanicHookInfo;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024; // 5 MiB before rotating to turnq.log.1
const DEFAULT_TAIL_LINES: usize = 100;

static WRITE_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn enabled() -> bool {
    !matches!(
        std::env::var("TURNQ_LOG")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "off" | "false" | "none")
    )
}

pub(crate) fn log_path() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("TURNQ_LOG_FILE") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }
    daemon::state_dir().map(|dir| dir.join("turnq.log"))
}

fn rotated_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".1");
    PathBuf::from(name)
}

pub(crate) fn info(target: &str, message: &str) {
    write_record("INFO", target, message);
}

pub(crate) fn warn(target: &str, message: &str) {
    write_record("WARN", target, message);
}

pub(crate) fn error(target: &str, message: &str) {
    write_record("ERROR", target, message);
}

/// Install a panic hook that appends the panic details + backtrace to `turnq.log`
/// and prints a concise pointer to stderr so terminal crashes leave diagnostics behind.
pub(crate) fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let details = format_panic(info);
        write_record("PANIC", "crash", &details);
        if let Some(path) = log_path().filter(|_| enabled()) {
            let _ = writeln!(
                std::io::stderr(),
                "\nturnq: unexpected crash. Diagnostic details saved to {}",
                path.display()
            );
        }
        previous(info);
    }));
}

fn format_panic(info: &PanicHookInfo<'_>) -> String {
    let thread = std::thread::current();
    let thread_name = thread.name().unwrap_or("<unnamed>");
    let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = info.payload().downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    };
    let location = info.location().map_or_else(
        || "<unknown location>".to_owned(),
        |loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()),
    );
    let bt = Backtrace::force_capture();
    format!("thread={thread_name} location={location} message={payload}\nbacktrace:\n{bt}")
}

fn write_record(level: &str, target: &str, message: &str) {
    if !enabled() {
        return;
    }
    let Some(path) = log_path() else {
        return;
    };
    let _ = write_record_to(&path, level, target, message, MAX_LOG_BYTES);
}

fn write_record_to(
    path: &Path,
    level: &str,
    target: &str,
    message: &str,
    max_bytes: u64,
) -> std::io::Result<()> {
    let _guard = WRITE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() >= max_bytes {
            let backup = rotated_path(path);
            let _ = fs::remove_file(&backup);
            let _ = fs::rename(path, &backup);
        }
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    let ts = format_utc_now();
    let pid = std::process::id();
    let cleaned = sanitize_message(message);
    writeln!(file, "{ts} [{level}] pid={pid} {target}: {cleaned}")?;
    file.flush()
}

fn sanitize_message(message: &str) -> String {
    // Keep newlines for multi-line backtraces, but strip NUL and ANSI control characters.
    message
        .chars()
        .filter(|&c| c == '\n' || c == '\t' || !c.is_control())
        .collect()
}

pub(crate) fn default_tail_lines() -> usize {
    DEFAULT_TAIL_LINES
}

pub(crate) fn read_tail(path: &Path, max_lines: usize) -> Result<Option<String>, String> {
    let content = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("Cannot read {}: {err}.", path.display())),
    };
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Ok(None);
    }
    let start = lines.len().saturating_sub(max_lines.max(1));
    Ok(Some(lines[start..].join("\n")))
}

pub(crate) fn clear_logs() -> Result<String, String> {
    let Some(path) = log_path() else {
        return Err("Could not resolve TurnQ log path.".into());
    };
    let _guard = WRITE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut removed = false;
    for candidate in [path.clone(), rotated_path(&path)] {
        match fs::remove_file(&candidate) {
            Ok(()) => removed = true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(format!("Cannot remove {}: {err}.", candidate.display()));
            }
        }
    }
    if removed {
        Ok(format!("Cleared {}", path.display()))
    } else {
        Ok(format!("No log file at {}", path.display()))
    }
}

pub(crate) fn run_cli(raw_args: &[&str]) -> Result<(), crate::CliError> {
    let mut engine = false;
    let mut path_only = false;
    let mut clear = false;
    let mut lines: Option<usize> = None;
    let mut iter = raw_args.iter().copied();
    while let Some(arg) = iter.next() {
        match arg {
            "-h" | "--help" => {
                if let Some(help) = crate::cli_help::command_help("logs") {
                    println!("{help}");
                }
                return Ok(());
            }
            "--engine" => engine = true,
            "--path" => path_only = true,
            "--clear" => clear = true,
            "-n" | "--lines" => {
                let Some(val) = iter.next() else {
                    return Err(crate::CliError::usage(format!("{arg} requires a number.")));
                };
                let parsed = val
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        crate::CliError::usage(format!("{arg} must be a positive integer."))
                    })?;
                lines = Some(parsed);
            }
            other => {
                return Err(crate::CliError::usage(format!(
                    "Unexpected option {other:?} for turnq logs. Use turnq logs --help."
                )));
            }
        }
    }

    if path_only {
        if engine {
            let p = daemon::engine_log_path()
                .ok_or_else(|| crate::CliError::runtime("Could not resolve engine log path."))?;
            println!("{}", p.display());
        } else {
            let p = log_path()
                .ok_or_else(|| crate::CliError::runtime("Could not resolve TurnQ log path."))?;
            println!("{}", p.display());
        }
        return Ok(());
    }

    if clear {
        if engine {
            return Err(crate::CliError::usage(
                "--clear applies to TurnQ logs; engine.log is replaced automatically on each engine start.",
            ));
        }
        let msg = clear_logs().map_err(crate::CliError::runtime)?;
        println!("{msg}");
        return Ok(());
    }

    let target_path = if engine {
        daemon::engine_log_path()
            .ok_or_else(|| crate::CliError::runtime("Could not resolve engine log path."))?
    } else {
        log_path().ok_or_else(|| crate::CliError::runtime("Could not resolve TurnQ log path."))?
    };
    let count = lines.unwrap_or_else(default_tail_lines);
    match read_tail(&target_path, count).map_err(crate::CliError::runtime)? {
        Some(text) => println!("{text}"),
        None => println!("No log entries yet at {}", target_path.display()),
    }
    Ok(())
}

fn format_utc_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format_utc_secs(secs)
}

fn format_utc_secs(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil_from_days algorithm (UTC, proleptic Gregorian).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_log(label: &str) -> PathBuf {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let dir =
            std::env::temp_dir().join(format!("turnq-log-{label}-{:08x}", u32::from_ne_bytes(r)));
        fs::create_dir_all(&dir).unwrap();
        dir.join("turnq.log")
    }

    #[test]
    fn formats_utc_timestamps_accurately() {
        assert_eq!(format_utc_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_secs(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc_secs(1_796_587_200), "2026-12-06T20:00:00Z");
    }

    #[test]
    fn writes_rotates_and_tails_log_files() {
        let path = temp_log("rotate");
        write_record_to(&path, "INFO", "startup", "line one", 128).unwrap();
        write_record_to(&path, "ERROR", "engine", "line two\x1b[31m!", 128).unwrap();
        let first_text = fs::read_to_string(&path).unwrap();
        assert!(first_text.contains("[INFO]"));
        assert!(first_text.contains("startup: line one"));
        assert!(first_text.contains("engine: line two[31m!"));
        assert!(!first_text.contains('\x1b'));

        // Exceed small rotation cap (128 bytes) -> rotates into turnq.log.1
        write_record_to(&path, "WARN", "after", &"x".repeat(200), 128).unwrap();
        write_record_to(&path, "INFO", "fresh", "newest entry", 128).unwrap();
        assert!(rotated_path(&path).exists());

        let tail = read_tail(&path, 1).unwrap().unwrap();
        assert!(tail.contains("fresh: newest entry"), "{tail}");
        assert!(!tail.contains("after:"));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
