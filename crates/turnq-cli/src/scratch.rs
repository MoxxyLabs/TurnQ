//! Per-chat temporary scratchpad scripts (`scratch_script` tool + `/scratch`).
//!
//! Lets the model write and run reusable helper scripts (`bash`, `python3`, `node`)
//! in a private per-chat directory (`~/.turnq/sessions/<id>.scratch/`) outside the
//! git workspace. Ideal for multi-step data transforms, screenshot/pixel analysis,
//! automation helpers, or repeated verification probes without cluttering the repo.
//!
//! Lifecycle:
//! - Strictly scoped to one chat session (`~/.turnq/sessions/<id>.scratch/`).
//! - Cleaned automatically on `/new`, `/scratch clear`, and session deletion.
//! - Ephemeral fallback directory (used when no session ID is bound) is removed on `Drop`.

use crate::coding_tools::{kill_with_children, truncate_output};
use crate::paths::PathExt;
use crate::session_store;
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

pub const TOOL_NAME: &str = "scratch_script";

const MAX_SCRIPTS_PER_CHAT: usize = 32;
const MAX_NAME_CHARS: usize = 64;
const MAX_CODE_BYTES: usize = 128 * 1024;
const DEFAULT_TIMEOUT_SECS: u64 = 30;
const MAX_TIMEOUT_SECS: u64 = 300;
const LEFT_RUNNING_WAIT: Duration = Duration::from_millis(200);

/// Explicit safe environment allowlist forwarded to `scratch_script` child processes.
///
/// Everything outside this list (API keys, cloud tokens, `TURNQ_*`, `LLAMA_API_KEY`,
/// `SSH_AUTH_SOCK`, proxy credentials, `BASH_ENV`, `LD_PRELOAD`, etc.) is cleared
/// before spawning so model-written scripts cannot read host secrets.
const SCRATCH_ENV_ALLOWLIST: &[&str] = &[
    // Core POSIX / cross-platform execution & temp dirs
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "TEMP",
    "TMP",
    // Locale, timezone, and terminal formatting
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TERM",
    "NO_COLOR",
    // Non-secret runtime paths for Python/Node/native shared libraries
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "PYTHONPATH",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
    "NODE_PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    // Windows OS / shell / runtime essentials
    "SystemRoot",
    "SystemDrive",
    "WINDIR",
    "ComSpec",
    "PATHEXT",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "CommonProgramFiles",
    "OS",
    "NUMBER_OF_PROCESSORS",
];

fn apply_scrubbed_env(cmd: &mut Command) {
    cmd.env_clear();
    for &name in SCRATCH_ENV_ALLOWLIST {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchEntry {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
}

#[derive(Debug, Default)]
pub struct Scratchpad {
    session_id: Option<String>,
    ephemeral_dir: Option<PathBuf>,
}

impl Drop for Scratchpad {
    fn drop(&mut self) {
        if let Some(dir) = self.ephemeral_dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

impl Scratchpad {
    pub fn bind_session(&mut self, session_id: String) {
        if let Some(dir) = self.ephemeral_dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
        self.session_id = Some(session_id);
    }

    pub fn clear(&mut self) {
        if let Some(dir) = self.ephemeral_dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
        if let Some(id) = &self.session_id {
            delete_for_session(id);
        }
    }

    fn resolve_dir(&mut self, create: bool) -> Result<PathBuf, String> {
        let dir = if let Some(id) = &self.session_id {
            scratch_dir_for_session(id)
                .ok_or_else(|| "Could not resolve ~/.turnq/sessions.".to_owned())?
        } else {
            if self.ephemeral_dir.is_none() {
                if !create {
                    return Err("No scratchpad scripts yet.".to_owned());
                }
                let mut rand = [0u8; 4];
                let _ = getrandom::fill(&mut rand);
                let dir = std::env::temp_dir().join(format!(
                    "turnq-scratch-{}-{:08x}",
                    std::process::id(),
                    u32::from_ne_bytes(rand)
                ));
                self.ephemeral_dir = Some(dir);
            }
            self.ephemeral_dir.clone().expect("ephemeral dir set")
        };
        if create {
            ensure_private_dir(&dir)?;
        }
        Ok(dir)
    }

    pub fn list(&self) -> Vec<ScratchEntry> {
        let dir = match (&self.session_id, &self.ephemeral_dir) {
            (Some(id), _) => match scratch_dir_for_session(id) {
                Some(d) => d,
                None => return Vec::new(),
            },
            (None, Some(d)) => d.clone(),
            (None, None) => return Vec::new(),
        };
        list_in(&dir)
    }

    pub fn count(&self) -> usize {
        self.list().len()
    }

    pub fn format_summary(&self) -> String {
        format_entries(&self.list())
    }

    pub fn read_script(&self, raw_name: &str) -> Result<(ScratchEntry, String), String> {
        let name = validate_name(raw_name)?;
        let dir = match (&self.session_id, &self.ephemeral_dir) {
            (Some(id), _) => scratch_dir_for_session(id)
                .ok_or_else(|| "Could not resolve ~/.turnq/sessions.".to_owned())?,
            (None, Some(d)) => d.clone(),
            (None, None) => return Err(format!("No scratch script named {name:?}.")),
        };
        read_script_in(&dir, &name)
    }

    pub fn execute(
        &mut self,
        workspace: &Path,
        args: &Value,
        max_output_bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<Value, String> {
        let raw_name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or("scratch_script requires a string `name` (e.g. \"probe.py\").")?;
        let name = validate_name(raw_name)?;
        let raw_runtime = args
            .get("runtime")
            .and_then(Value::as_str)
            .ok_or("scratch_script requires `runtime`: \"bash\", \"python3\", or \"node\".")?;
        let runtime = parse_runtime(raw_runtime)?;
        let code = match args.get("code") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => return Err("scratch_script `code` must be a string.".to_owned()),
        };
        let script_args: Vec<String> = match args.get("args") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item
                        .as_str()
                        .ok_or("scratch_script `args` must be an array of strings.")?;
                    out.push(s.to_owned());
                }
                out
            }
            Some(_) => return Err("scratch_script `args` must be an array of strings.".to_owned()),
        };
        let timeout_secs = args
            .get("timeout_secs")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_TIMEOUT_SECS)
            .clamp(1, MAX_TIMEOUT_SECS);

        let dir = if code.is_some() {
            self.resolve_dir(true)?
        } else {
            match self.resolve_dir(false) {
                Ok(dir) => dir,
                Err(_) => {
                    return Err(format!(
                        "Scratch script {name:?} does not exist yet. Provide `code` to create it."
                    ));
                }
            }
        };
        let script_path = dir.join(&name);

        let mut evicted: Vec<String> = Vec::new();
        let wrote = if let Some(code) = code {
            if code.len() > MAX_CODE_BYTES {
                return Err(format!(
                    "Script {name:?} is too large ({} bytes; max {MAX_CODE_BYTES} bytes).",
                    code.len()
                ));
            }
            if !script_path.exists() {
                let existing = list_in(&dir);
                if existing.len() >= MAX_SCRIPTS_PER_CHAT {
                    evicted = evict_oldest_in(&dir, MAX_SCRIPTS_PER_CHAT - 1)?;
                }
            }
            write_private_script(&script_path, code)?;
            true
        } else {
            if !script_path.is_file() {
                return Err(format!(
                    "Scratch script {name:?} does not exist yet. Provide `code` to create it."
                ));
            }
            false
        };

        let root = workspace
            .canonical()
            .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;

        // A bare `bash` on Windows is the WSL launcher, which sees other files.
        if cfg!(windows)
            && matches!(runtime, Runtime::Bash | Runtime::Sh)
            && crate::shell::current().git_bash().is_none()
        {
            return Err(
                "The bash runtime needs Git for Windows, which was not found. Use runtime \"python3\" or \"node\"."
                    .to_owned(),
            );
        }
        let (program, prefix_args) = runtime.command_spec();
        let mut cmd = Command::new(&program);
        apply_scrubbed_env(&mut cmd);
        cmd.args(prefix_args);
        if cfg!(windows) && matches!(runtime, Runtime::Bash | Runtime::Sh) {
            cmd.arg(script_path.to_string_lossy().replace('\\', "/"));
        } else {
            cmd.arg(&script_path);
        }
        cmd.args(&script_args)
            .current_dir(&root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd.spawn().map_err(|error| {
            format!(
                "Cannot launch runtime {:?} for scratch script {name:?}: {error}.",
                runtime.label()
            )
        })?;

        let cap = max_output_bytes.saturating_mul(4).max(65_536);
        let (reading, read) = mpsc::channel::<()>();
        let stdout_kept = keep_output(child.stdout.take(), cap, reading.clone());
        let stderr_kept = keep_output(child.stderr.take(), cap, reading);

        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let mut timed_out = false;
        let status = loop {
            if cancel.load(Ordering::Relaxed) {
                kill_with_children(&mut child);
                return Err("cancelled: scratch script interrupted.".into());
            }
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        kill_with_children(&mut child);
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(error) => return Err(format!("Failed waiting for scratch script: {error}.")),
            }
        };

        let _ = read.recv_timeout(LEFT_RUNNING_WAIT);
        let taken = |kept: &Mutex<Vec<u8>>| {
            let bytes =
                std::mem::take(&mut *kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let stdout_raw = taken(&stdout_kept);
        let stderr_raw = taken(&stderr_kept);
        let half = (max_output_bytes / 2).max(256);
        let (stdout, out_trunc) = truncate_output(&stdout_raw, half);
        let (stderr, err_trunc) = truncate_output(&stderr_raw, half);
        let exit_code = status.and_then(|s| s.code());
        let ok = !timed_out && exit_code == Some(0);

        let mut payload = json!({
            "ok": ok,
            "name": name,
            "path": script_path.to_string_lossy(),
            "runtime": runtime.label(),
            "wrote": wrote,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "truncated": out_trunc || err_trunc,
            "stdout": stdout,
            "stderr": stderr,
        });
        if !evicted.is_empty() {
            payload["evicted"] = json!(evicted);
            payload["note"] = json!(format!(
                "Scratchpad reached {MAX_SCRIPTS_PER_CHAT}-script cap; automatically evicted oldest script(s) ({}) to make room. Reuse existing script names when iterating.",
                evicted.join(", ")
            ));
        }
        Ok(payload)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Runtime {
    Bash,
    Sh,
    Cmd,
    PowerShell,
    Python3,
    Node,
}

impl Runtime {
    fn label(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Sh => "sh",
            Self::Cmd => "cmd",
            Self::PowerShell => "powershell",
            Self::Python3 => "python3",
            Self::Node => "node",
        }
    }

    fn command_spec(self) -> (PathBuf, &'static [&'static str]) {
        match self {
            Self::Bash => {
                #[cfg(windows)]
                {
                    (resolve_windows_bash(), &[])
                }
                #[cfg(not(windows))]
                {
                    (PathBuf::from("bash"), &[])
                }
            }
            Self::Sh => {
                #[cfg(windows)]
                {
                    (resolve_windows_bash(), &[])
                }
                #[cfg(not(windows))]
                {
                    (PathBuf::from("sh"), &[])
                }
            }
            Self::Cmd => (PathBuf::from("cmd"), &["/C"]),
            Self::PowerShell => (
                PathBuf::from("powershell"),
                &["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"],
            ),
            Self::Python3 => {
                if cfg!(windows) {
                    (PathBuf::from("python"), &[])
                } else {
                    (PathBuf::from("python3"), &[])
                }
            }
            Self::Node => (PathBuf::from("node"), &[]),
        }
    }
}

#[cfg(windows)]
fn resolve_windows_bash() -> PathBuf {
    crate::shell::current()
        .git_bash()
        .map_or_else(|| PathBuf::from("bash"), Path::to_path_buf)
}

fn parse_runtime(raw: &str) -> Result<Runtime, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bash" => Ok(Runtime::Bash),
        "sh" => Ok(Runtime::Sh),
        "cmd" | "bat" => Ok(Runtime::Cmd),
        "powershell" | "pwsh" | "ps1" => Ok(Runtime::PowerShell),
        "python3" | "python" | "py" => Ok(Runtime::Python3),
        "node" | "js" => Ok(Runtime::Node),
        other => Err(format!(
            "Unsupported runtime {other:?}. Use \"bash\", \"python3\", \"node\", \"cmd\", or \"powershell\"."
        )),
    }
}

pub fn validate_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Scratch script name cannot be empty.".to_owned());
    }
    if trimmed.len() > MAX_NAME_CHARS {
        return Err(format!(
            "Scratch script name {trimmed:?} is too long (max {MAX_NAME_CHARS} chars)."
        ));
    }
    if trimmed.starts_with('.') || trimmed.contains("..") {
        return Err(format!(
            "Invalid scratch script name {trimmed:?}: cannot start with '.' or contain '..'."
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        || !trimmed.chars().any(|c| c.is_ascii_alphanumeric())
    {
        return Err(format!(
            "Invalid scratch script name {trimmed:?}: use only letters, digits, '_', '-', and '.' (no path separators)."
        ));
    }
    Ok(trimmed.to_owned())
}

pub fn scratch_dir_for_session(session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || !session_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return None;
    }
    session_store::sessions_dir().map(|dir| dir.join(format!("{session_id}.scratch")))
}

pub fn delete_for_session(session_id: &str) {
    if let Some(dir) = scratch_dir_for_session(session_id) {
        let _ = fs::remove_dir_all(dir);
    }
}

pub fn list_for_session(session_id: &str) -> Vec<ScratchEntry> {
    let Some(dir) = scratch_dir_for_session(session_id) else {
        return Vec::new();
    };
    list_in(&dir)
}

pub fn format_summary_for_session(session_id: &str) -> String {
    format_entries(&list_for_session(session_id))
}

pub fn read_script_for_session(
    session_id: &str,
    raw_name: &str,
) -> Result<(ScratchEntry, String), String> {
    let name = validate_name(raw_name)?;
    let dir = scratch_dir_for_session(session_id)
        .ok_or_else(|| "Could not resolve ~/.turnq/sessions.".to_owned())?;
    read_script_in(&dir, &name)
}

fn evict_oldest_in(dir: &Path, keep_max: usize) -> Result<Vec<String>, String> {
    let entries = list_in(dir);
    if entries.len() <= keep_max {
        return Ok(Vec::new());
    }
    let mut ranked: Vec<(std::time::SystemTime, ScratchEntry)> = entries
        .into_iter()
        .map(|entry| {
            let mtime = fs::metadata(&entry.path)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            (mtime, entry)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.name.cmp(&b.1.name)));

    let remove_count = ranked.len().saturating_sub(keep_max);
    let mut evicted = Vec::with_capacity(remove_count);
    for (_, entry) in ranked.into_iter().take(remove_count) {
        fs::remove_file(&entry.path).map_err(|error| {
            format!(
                "Scratchpad limit reached ({MAX_SCRIPTS_PER_CHAT} scripts) and failed to evict oldest script {:?}: {error}.",
                entry.name
            )
        })?;
        evicted.push(entry.name);
    }
    Ok(evicted)
}

fn list_in(dir: &Path) -> Vec<ScratchEntry> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for entry in read_dir.filter_map(Result::ok) {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        entries.push(ScratchEntry {
            name: name.to_owned(),
            path,
            bytes: meta.len(),
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}

fn read_script_in(dir: &Path, name: &str) -> Result<(ScratchEntry, String), String> {
    let path = dir.join(name);
    let meta = fs::metadata(&path)
        .map_err(|_| format!("No scratch script named {name:?}. Use /scratch to list scripts."))?;
    let content = fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read scratch script {name:?}: {e}."))?;
    Ok((
        ScratchEntry {
            name: name.to_owned(),
            path,
            bytes: meta.len(),
        },
        content,
    ))
}

fn format_entries(entries: &[ScratchEntry]) -> String {
    if entries.is_empty() {
        return "No scratchpad scripts in this chat yet.\nThe model can create and run private temporary scripts with `scratch_script` without cluttering your git workspace.".to_owned();
    }
    let noun = if entries.len() == 1 {
        "script"
    } else {
        "scripts"
    };
    let mut lines = vec![format!("Scratchpad ({} {noun})", entries.len())];
    for entry in entries {
        lines.push(format!("  {}  ({} B)", entry.name, entry.bytes));
    }
    lines.push("Use /scratch view NAME to inspect or /scratch clear to remove.".to_owned());
    lines.join("\n")
}

fn ensure_private_dir(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("Cannot create scratch directory {}: {e}.", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn write_private_script(path: &Path, code: &str) -> Result<(), String> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o700);
    }
    let mut file = opts
        .open(path)
        .map_err(|e| format!("Cannot write scratch script {}: {e}.", path.display()))?;
    file.write_all(code.as_bytes())
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush scratch script {}: {e}.", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn keep_output(
    pipe: Option<impl Read + Send + 'static>,
    cap: usize,
    reading: mpsc::Sender<()>,
) -> Arc<Mutex<Vec<u8>>> {
    let kept = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&kept);
    std::thread::spawn(move || {
        let _reading = reading;
        let Some(mut pipe) = pipe else {
            return;
        };
        let mut chunk = [0_u8; 16 * 1024];
        while let Ok(read) = pipe.read(&mut chunk) {
            if read == 0 {
                break;
            }
            let mut kept = sink.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let room = cap.saturating_sub(kept.len()).min(read);
            kept.extend_from_slice(&chunk[..room]);
        }
    });
    kept
}

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Write and run a private chat scratch script (outside git). Omit code to re-run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "runtime": {"type": "string", "enum": ["bash", "python3", "node"]},
                    "code": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "timeout_secs": {"type": "integer", "minimum": 1, "maximum": 300}
                },
                "required": ["name", "runtime"]
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_safe_script_names_only() {
        assert_eq!(validate_name("probe.py").unwrap(), "probe.py");
        assert_eq!(validate_name("check_ui-1.sh").unwrap(), "check_ui-1.sh");
        assert!(validate_name("").is_err());
        assert!(validate_name("../evil.sh").is_err());
        assert!(validate_name("sub/script.py").is_err());
        assert!(validate_name(".hidden.sh").is_err());
        assert!(validate_name("...").is_err());
        assert!(validate_name("bad name.sh").is_err());
    }

    #[test]
    fn write_run_rerun_and_clear_scratch_script() {
        let workspace = std::env::temp_dir();
        let cancel = AtomicBool::new(false);
        let mut pad = Scratchpad::default();
        let (name, runtime, code, expected_snippet) = if cfg!(windows) {
            ("greet.cmd", "cmd", "@echo hello:%1", "hello:%1")
        } else {
            ("greet.sh", "bash", "echo \"hello:$1\"", "hello:$1")
        };

        let created = pad
            .execute(
                &workspace,
                &json!({
                    "name": name,
                    "runtime": runtime,
                    "code": code,
                    "args": ["turnq"]
                }),
                4096,
                &cancel,
            )
            .expect("create and run");
        assert_eq!(created["ok"], json!(true), "payload: {created}");
        assert_eq!(created["wrote"], json!(true));
        assert_eq!(created["exit_code"], json!(0));
        assert_eq!(created["stdout"].as_str().unwrap().trim(), "hello:turnq");
        assert_eq!(pad.count(), 1);

        // Re-run without `code` and with different args.
        let rerun = pad
            .execute(
                &workspace,
                &json!({
                    "name": name,
                    "runtime": runtime,
                    "args": ["again"]
                }),
                4096,
                &cancel,
            )
            .expect("rerun existing");
        assert_eq!(rerun["ok"], json!(true), "payload: {rerun}");
        assert_eq!(rerun["wrote"], json!(false));
        assert_eq!(rerun["stdout"].as_str().unwrap().trim(), "hello:again");

        let (entry, content) = pad.read_script(name).expect("read saved script");
        assert_eq!(entry.name, name);
        assert!(content.contains(expected_snippet));

        pad.clear();
        assert_eq!(pad.count(), 0);
        assert!(pad.read_script(name).is_err());
    }

    #[test]
    fn full_scratchpad_evicts_oldest_script_and_recovers_cleanly() {
        let workspace = std::env::temp_dir();
        let cancel = AtomicBool::new(false);
        let mut pad = Scratchpad::default();
        let (runtime, code, ext) = if cfg!(windows) {
            ("cmd", "@echo x", ".cmd")
        } else {
            ("bash", "echo x", ".sh")
        };
        for n in 0..MAX_SCRIPTS_PER_CHAT {
            pad.execute(
                &workspace,
                &json!({"name": format!("s{n:02}{ext}"), "runtime": runtime, "code": code}),
                4096,
                &cancel,
            )
            .expect("room left");
        }
        assert_eq!(pad.count(), MAX_SCRIPTS_PER_CHAT);

        // Overwriting an existing script at cap does not evict anything.
        let reused = pad
            .execute(
                &workspace,
                &json!({"name": format!("s01{ext}"), "runtime": runtime, "code": code}),
                4096,
                &cancel,
            )
            .expect("overwriting an existing name still works");
        assert_eq!(reused["ok"], json!(true));
        assert!(reused.get("evicted").is_none());
        assert_eq!(pad.count(), MAX_SCRIPTS_PER_CHAT);

        // Creating a 33rd distinct script automatically evicts the oldest script and succeeds.
        let overflow = pad
            .execute(
                &workspace,
                &json!({"name": format!("one_more{ext}"), "runtime": runtime, "code": code}),
                4096,
                &cancel,
            )
            .expect("auto-eviction recovers cleanly at 32-script cap");
        assert_eq!(overflow["ok"], json!(true));
        assert_eq!(pad.count(), MAX_SCRIPTS_PER_CHAT);
        let evicted = overflow["evicted"]
            .as_array()
            .expect("evicted array present");
        assert_eq!(evicted.len(), 1);
        let note = overflow["note"].as_str().unwrap_or("");
        assert!(!note.contains("/scratch"), "{note}");
        assert!(note.contains("evicted oldest"), "{note}");
        assert!(pad.read_script(&format!("one_more{ext}")).is_ok());
    }

    #[test]
    fn rejects_missing_script_without_code() {
        let workspace = std::env::temp_dir();
        let cancel = AtomicBool::new(false);
        let mut pad = Scratchpad::default();
        let err = pad
            .execute(
                &workspace,
                &json!({"name": "missing.sh", "runtime": "bash"}),
                4096,
                &cancel,
            )
            .unwrap_err();
        assert!(err.contains("does not exist"));
    }

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            Self { key, prev }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn allowlist_excludes_secret_and_injection_variables() {
        let mut seen = std::collections::HashSet::new();
        for &name in SCRATCH_ENV_ALLOWLIST {
            assert!(seen.insert(name), "duplicate allowlist entry: {name}");
        }
        for required in ["PATH", "HOME", "SystemRoot"] {
            assert!(
                SCRATCH_ENV_ALLOWLIST.contains(&required),
                "missing essential allowlist entry: {required}"
            );
        }
        for forbidden in [
            "HF_TOKEN",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "GITHUB_TOKEN",
            "LLAMA_API_KEY",
            "SSH_AUTH_SOCK",
            "BASH_ENV",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "NODE_OPTIONS",
        ] {
            assert!(
                !SCRATCH_ENV_ALLOWLIST.contains(&forbidden),
                "forbidden secret/injection var in allowlist: {forbidden}"
            );
        }
    }

    #[test]
    fn scrubs_host_secrets_from_child_environment() {
        const SECRET_KEY: &str = "TURNQ_TEST_SCRATCH_HOST_SECRET";
        const SECRET_VAL: &str = "top-secret-host-value-9f8e7d";
        const CANARY_KEY: &str = "TURNQ_TEST_OPENAI_API_KEY_CANARY";
        const CANARY_VAL: &str = "sk-test-canary-secret-42";

        let _g1 = EnvVarGuard::set(SECRET_KEY, SECRET_VAL);
        let _g2 = EnvVarGuard::set(CANARY_KEY, CANARY_VAL);

        let workspace = std::env::temp_dir();
        let cancel = AtomicBool::new(false);
        let mut pad = Scratchpad::default();

        // 1. Shell runtime (bash on Unix, cmd on Windows)
        let (name, runtime, code) = if cfg!(windows) {
            (
                "env_check.cmd",
                "cmd",
                format!(
                    "@echo off\r\nif defined {SECRET_KEY} (echo LEAK_SECRET=%{SECRET_KEY}%) else (echo SECRET=ABSENT)\r\nif defined {CANARY_KEY} (echo LEAK_CANARY=%{CANARY_KEY}%) else (echo CANARY=ABSENT)\r\nif defined PATH (echo PATH=PRESENT) else (echo PATH=MISSING)\r\n"
                ),
            )
        } else {
            (
                "env_check.sh",
                "bash",
                format!(
                    "printf 'SECRET=%s\\n' \"${{{SECRET_KEY}-ABSENT}}\"\nprintf 'CANARY=%s\\n' \"${{{CANARY_KEY}-ABSENT}}\"\n[ -n \"${{PATH-}}\" ] && echo 'PATH=PRESENT' || echo 'PATH=MISSING'\n"
                ),
            )
        };

        let res = pad
            .execute(
                &workspace,
                &json!({"name": name, "runtime": runtime, "code": code}),
                4096,
                &cancel,
            )
            .expect("shell env check runs cleanly");
        assert_eq!(res["ok"], json!(true), "payload: {res}");
        let stdout = res["stdout"].as_str().unwrap_or("");
        let stderr = res["stderr"].as_str().unwrap_or("");
        assert!(
            !stdout.contains(SECRET_VAL) && !stderr.contains(SECRET_VAL),
            "leaked secret: {stdout}"
        );
        assert!(
            !stdout.contains(CANARY_VAL) && !stderr.contains(CANARY_VAL),
            "leaked canary: {stdout}"
        );
        assert!(stdout.contains("SECRET=ABSENT"), "stdout: {stdout}");
        assert!(stdout.contains("CANARY=ABSENT"), "stdout: {stdout}");
        assert!(stdout.contains("PATH=PRESENT"), "stdout: {stdout}");

        // 2. Python3 runtime (when available on host)
        let py_bin = if cfg!(windows) { "python" } else { "python3" };
        if Command::new(py_bin)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            let py_code = format!(
                "import os\nprint('SECRET=' + os.environ.get({SECRET_KEY:?}, 'ABSENT'))\nprint('CANARY=' + os.environ.get({CANARY_KEY:?}, 'ABSENT'))\nprint('PATH=' + ('PRESENT' if os.environ.get('PATH') else 'MISSING'))\n"
            );
            let py_res = pad
                .execute(
                    &workspace,
                    &json!({"name": "env_check.py", "runtime": "python3", "code": py_code}),
                    4096,
                    &cancel,
                )
                .expect("python3 env check runs cleanly");
            assert_eq!(py_res["ok"], json!(true), "payload: {py_res}");
            let py_out = py_res["stdout"].as_str().unwrap_or("");
            assert!(
                !py_out.contains(SECRET_VAL),
                "python3 leaked secret: {py_out}"
            );
            assert!(
                !py_out.contains(CANARY_VAL),
                "python3 leaked canary: {py_out}"
            );
            assert!(py_out.contains("SECRET=ABSENT"), "py_out: {py_out}");
            assert!(py_out.contains("CANARY=ABSENT"), "py_out: {py_out}");
            assert!(py_out.contains("PATH=PRESENT"), "py_out: {py_out}");
        }

        // 3. Node runtime (when available on host)
        if Command::new("node")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            let node_code = format!(
                "console.log('SECRET=' + (process.env[{SECRET_KEY:?}] ?? 'ABSENT'));\nconsole.log('CANARY=' + (process.env[{CANARY_KEY:?}] ?? 'ABSENT'));\nconsole.log('PATH=' + (process.env.PATH ? 'PRESENT' : 'MISSING'));\n"
            );
            let node_res = pad
                .execute(
                    &workspace,
                    &json!({"name": "env_check.js", "runtime": "node", "code": node_code}),
                    4096,
                    &cancel,
                )
                .expect("node env check runs cleanly");
            assert_eq!(node_res["ok"], json!(true), "payload: {node_res}");
            let node_out = node_res["stdout"].as_str().unwrap_or("");
            assert!(
                !node_out.contains(SECRET_VAL),
                "node leaked secret: {node_out}"
            );
            assert!(
                !node_out.contains(CANARY_VAL),
                "node leaked canary: {node_out}"
            );
            assert!(node_out.contains("SECRET=ABSENT"), "node_out: {node_out}");
            assert!(node_out.contains("CANARY=ABSENT"), "node_out: {node_out}");
            assert!(node_out.contains("PATH=PRESENT"), "node_out: {node_out}");
        }
    }
}
