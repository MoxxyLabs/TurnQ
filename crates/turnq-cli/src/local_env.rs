//! Small local filesystem, PATH, and browser helpers shared across CLI modules
//! without pulling in any remote registry or account logic.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(crate) fn home_dir() -> Result<PathBuf, String> {
    if cfg!(windows) {
        env::var_os("USERPROFILE")
            .or_else(|| env::var_os("HOME"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                "Cannot determine home directory (USERPROFILE/HOME unset); set TURNQ_CREDENTIALS_PATH or pass --dir.".into()
            })
    } else {
        env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                "Cannot determine home directory (HOME unset); set TURNQ_CREDENTIALS_PATH or pass --dir.".into()
            })
    }
}

pub fn credentials_path() -> Result<PathBuf, String> {
    if let Ok(custom) = env::var("TURNQ_CREDENTIALS_PATH") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    Ok(home_dir()?.join(".turnq").join("credentials.json"))
}

pub fn default_adapters_dir() -> Result<PathBuf, String> {
    Ok(home_dir()?.join(".turnq").join("adapters"))
}

pub(crate) fn default_models_dir() -> Result<PathBuf, String> {
    if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .or_else(|| env::var_os("APPDATA"))
            .map(PathBuf::from)
            .map(|p| p.join("TurnQ").join("models"))
            .ok_or_else(|| "Cannot determine model directory; pass --dir PATH.".into())
    } else {
        env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
            .map(|p| p.join("turnq").join("models"))
            .ok_or_else(|| "Cannot determine model directory; pass --dir PATH.".into())
    }
}

pub fn is_engine_on_path(engine: &str) -> bool {
    let p = Path::new(engine);
    if p.components().count() > 1 {
        return p.is_file();
    }
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| {
        let candidate = dir.join(engine);
        #[cfg(windows)]
        {
            candidate.is_file() || dir.join(format!("{engine}.exe")).is_file()
        }
        #[cfg(not(windows))]
        {
            candidate.is_file()
        }
    })
}

pub(crate) fn open_browser(url: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let status = Command::new("open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    #[cfg(target_os = "linux")]
    let status = Command::new("xdg-open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    #[cfg(target_os = "windows")]
    let status = Command::new("cmd")
        .args(["/c", "start", "", url])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let status: io::Result<std::process::Child> = Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "unsupported platform",
    ));

    status
        .map(|_| ())
        .map_err(|e| format!("Could not open browser automatically ({e})."))
}

pub(crate) fn no_browser_env() -> bool {
    matches!(
        env::var("TURNQ_NO_BROWSER").ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}
