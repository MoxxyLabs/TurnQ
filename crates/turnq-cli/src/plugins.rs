//! Manifests, process lifecycle and RPC for TurnQ stdio plugins.

use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

pub(crate) const PROTOCOL_MAJOR: u64 = 1;
pub(crate) const PROTOCOL_MINOR: u64 = 0;
pub(crate) const MAX_FRAME: usize = 1 << 20;
const MAX_MANIFEST: usize = 64 << 10;
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const TOOL_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_POLL: Duration = Duration::from_millis(25);

type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
struct Manifest {
    schema: u64,
    id: String,
    version: String,
    protocol_major: u64,
    protocol_minor: u64,
    kinds: Vec<String>,
    entrypoint: String,
    #[serde(default)]
    args: Vec<String>,
}

pub(crate) struct Plugin {
    manifest: Manifest,
    path: PathBuf,
    entrypoint: PathBuf,
}

impl Plugin {
    pub(crate) fn bundled_compactor() -> Result<Self> {
        Self::bundled_extension(crate::compaction::PLUGIN_ID, "--stdio-compactor")
    }

    pub(crate) fn bundled_extension(id: &str, flag: &str) -> Result<Self> {
        let entrypoint = env::current_exe().map_err(|error| error.to_string())?;
        let manifest = Manifest {
            schema: 1,
            id: id.into(),
            version: env!("CARGO_PKG_VERSION").into(),
            protocol_major: PROTOCOL_MAJOR,
            protocol_minor: PROTOCOL_MINOR,
            kinds: vec!["extension".into()],
            entrypoint: "turnq".into(),
            args: vec![flag.into()],
        };
        Ok(Self {
            path: entrypoint.clone(),
            entrypoint,
            manifest,
        })
    }

    pub(crate) fn load(path: &Path) -> Result<Self> {
        Self::load_for_kind(path, "tool")
    }

    pub(crate) fn load_for_kind(path: &Path, kind: &str) -> Result<Self> {
        let plugin = Self::load_manifest(path)?;
        if !plugin.manifest.kinds.iter().any(|entry| entry == kind) {
            return Err(format!(
                "plugin {} does not offer kind {kind:?}",
                plugin.id()
            ));
        }
        Ok(plugin)
    }

    fn load_manifest(path: &Path) -> Result<Self> {
        let source = fs::canonicalize(path).map_err(|error| {
            format!(
                "cannot resolve plugin manifest {} ({error})",
                path.display()
            )
        })?;
        let invalid = |message: &str| format!("plugin manifest {}: {message}", source.display());
        let metadata = fs::metadata(&source).map_err(|error| invalid(&error.to_string()))?;
        if !metadata.is_file() || metadata.len() > MAX_MANIFEST as u64 {
            return Err(invalid("expected a regular file of up to 64 KiB"));
        }
        let mut contents = String::new();
        File::open(&source)
            .map_err(|error| invalid(&error.to_string()))?
            .take((MAX_MANIFEST + 1) as u64)
            .read_to_string(&mut contents)
            .map_err(|error| invalid(&error.to_string()))?;
        if contents.len() > MAX_MANIFEST {
            return Err(invalid("file exceeds 64 KiB"));
        }
        let manifest: Manifest = toml::from_str(&contents)
            .map_err(|error| invalid(&format!("invalid TOML ({error})")))?;
        if manifest.schema != 1 || manifest.protocol_major != PROTOCOL_MAJOR {
            return Err(invalid("unsupported manifest schema or protocol major"));
        }
        if !manifest
            .id
            .split_once('/')
            .is_some_and(|(publisher, name)| valid_slug(publisher) && valid_slug(name))
        {
            return Err(invalid("id must be a lowercase publisher/name"));
        }
        if !valid_version(&manifest.version) {
            return Err(invalid("version must be a semantic version"));
        }
        let mut kinds = HashSet::new();
        if manifest.kinds.is_empty()
            || manifest.kinds.iter().any(|kind| {
                !matches!(kind.as_str(), "tool" | "provider" | "extension") || !kinds.insert(kind)
            })
        {
            return Err(invalid("kinds must list supported, unique plugin kinds"));
        }
        if manifest.args.iter().any(|arg| arg.contains('\0')) {
            return Err(invalid("args must not contain NUL"));
        }
        let relative = &manifest.entrypoint;
        if relative.contains(['\0', '\\', ':'])
            || relative.split('/').any(|part| matches!(part, "" | ".."))
            || relative.rsplit('/').next() == Some(".")
        {
            return Err(invalid(
                "entrypoint must be a relative file inside the plugin package",
            ));
        }
        let package = source
            .parent()
            .ok_or_else(|| invalid("manifest has no package directory"))?;
        let entrypoint = fs::canonicalize(package.join(relative))
            .map_err(|error| invalid(&format!("cannot resolve entrypoint ({error})")))?;
        if !entrypoint.starts_with(package) || !entrypoint.is_file() {
            return Err(invalid(
                "entrypoint must resolve to a file inside the plugin package",
            ));
        }
        Ok(Self {
            manifest,
            path: source,
            entrypoint,
        })
    }

    pub(crate) fn id(&self) -> &str {
        &self.manifest.id
    }

    pub(crate) fn tools(&self) -> Result<Value> {
        self.connect(None)?.tools()
    }

    pub(crate) fn tools_with_cancel(&self, cancel: &AtomicBool) -> Result<Value> {
        self.connect(Some(cancel))?.tools()
    }

    pub(crate) fn call(&self, name: &str, arguments: Value) -> Result<Value> {
        self.call_with_policy(name, arguments, false, None)
    }

    pub(crate) fn rpc(
        &self,
        method: &str,
        params: Value,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value> {
        self.connect(cancel)?.rpc(method, params, TOOL_TIMEOUT)
    }

    pub(crate) fn call_read_only_with_cancel(
        &self,
        name: &str,
        arguments: Value,
        cancel: &AtomicBool,
    ) -> Result<Value> {
        self.call_with_policy(name, arguments, true, Some(cancel))
    }

    fn call_with_policy(
        &self,
        name: &str,
        arguments: Value,
        read_only: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value> {
        if !arguments.is_object() {
            return Err("tool arguments must be a JSON object".into());
        }
        let mut session = self.connect(cancel)?;
        let tools = session.tools()?;
        let descriptor = tools["tools"]
            .as_array()
            .and_then(|tools| {
                tools
                    .iter()
                    .find(|tool| tool["name"].as_str() == Some(name))
            })
            .ok_or_else(|| format!("plugin {} does not offer tool {name:?}", self.id()))?;
        if read_only && descriptor["read_only"].as_bool() != Some(true) {
            return Err(format!(
                "plugin {} tool {name:?} is not read-only",
                self.id()
            ));
        }
        session.call(name, arguments)
    }

    fn connect<'a>(&self, cancel: Option<&'a AtomicBool>) -> Result<Session<'a>> {
        let mut session = Session::start(self, cancel)?;
        let result = session.rpc(
            "initialize",
            json!({"protocol_major": PROTOCOL_MAJOR, "protocol_minor": PROTOCOL_MINOR}),
            HANDSHAKE_TIMEOUT,
        )?;
        self.verify_handshake(&result)?;
        Ok(session)
    }

    pub(crate) fn verify_handshake(&self, result: &Value) -> Result<()> {
        let kinds_match = result["kinds"].as_array().is_some_and(|kinds| {
            kinds.len() == self.manifest.kinds.len()
                && self
                    .manifest
                    .kinds
                    .iter()
                    .all(|expected| kinds.iter().any(|kind| kind.as_str() == Some(expected)))
        });
        if result["protocol_major"].as_u64() != Some(PROTOCOL_MAJOR)
            || result["protocol_minor"].as_u64()
                != Some(PROTOCOL_MINOR.min(self.manifest.protocol_minor))
            || result["plugin_id"].as_str() != Some(self.id())
            || !kinds_match
        {
            return Err(format!(
                "plugin {} returned an incompatible handshake",
                self.id()
            ));
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Bundled {
    pub compactor: bool,
    pub subagents: bool,
    pub tasklist: bool,
    pub vault: bool,
}

pub(crate) fn list_manifests(paths: &[PathBuf], enabled: Bundled) -> Result<Value> {
    let mut plugins = BTreeMap::<String, Plugin>::new();
    for path in paths {
        let plugin = Plugin::load_manifest(path)?;
        if let Some(previous) = plugins.get(plugin.id()) {
            if previous.path != plugin.path {
                return Err(format!(
                    "plugin ID {:?} is registered more than once",
                    plugin.id()
                ));
            }
            continue;
        }
        plugins.insert(plugin.id().into(), plugin);
    }
    let bundled = [
        (
            enabled.compactor,
            crate::compaction::PLUGIN_ID,
            "compaction_plugin",
        ),
        (
            enabled.subagents,
            crate::agent_plugin::PLUGIN_ID,
            "subagent_plugin",
        ),
        (
            enabled.tasklist,
            crate::tasklist::PLUGIN_ID,
            "tasklist_plugin",
        ),
        (
            enabled.vault,
            crate::vault_plugin::PLUGIN_ID,
            "vault_plugin",
        ),
    ];
    for (enabled, id, setting) in bundled {
        if enabled && plugins.contains_key(id) {
            return Err(format!(
                "Plugin ID {id:?} is also bundled. Select the replacement with {setting}."
            ));
        }
    }
    let mut plugins: Vec<_> = plugins
        .values()
        .map(|plugin| {
            json!({
                "id": plugin.id(),
                "version": plugin.manifest.version,
                "protocol_major": plugin.manifest.protocol_major,
                "protocol_minor": plugin.manifest.protocol_minor,
                "kinds": plugin.manifest.kinds,
                "manifest": plugin.path.to_string_lossy(),
            })
        })
        .collect();
    for (enabled, id, _) in bundled {
        if !enabled {
            continue;
        }
        plugins.push(json!({
            "id": id,
            "version": env!("CARGO_PKG_VERSION"),
            "protocol_major": PROTOCOL_MAJOR,
            "protocol_minor": PROTOCOL_MINOR,
            "kinds": ["extension"],
            "manifest": null,
            "bundled": true,
        }));
    }
    Ok(json!({"plugins": plugins}))
}

pub(crate) fn list_tools(path: &Path) -> Result<Value> {
    Plugin::load(path)?.tools()
}

pub(crate) fn call_tool(path: &Path, name: &str, arguments: Value) -> Result<Value> {
    Plugin::load(path)?.call(name, arguments)
}

fn valid_slug(slug: &str) -> bool {
    fn alphanumeric(byte: u8) -> bool {
        byte.is_ascii_lowercase() || byte.is_ascii_digit()
    }
    let bytes = slug.as_bytes();
    bytes.first().copied().is_some_and(alphanumeric)
        && bytes.last().copied().is_some_and(alphanumeric)
        && bytes
            .iter()
            .all(|&byte| alphanumeric(byte) || matches!(byte, b'.' | b'-'))
}

fn valid_version(version: &str) -> bool {
    fn identifier(part: &str) -> bool {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    }
    fn number(part: &str) -> bool {
        !part.is_empty()
            && (!part.starts_with('0') || part.len() == 1)
            && part.bytes().all(|byte| byte.is_ascii_digit())
    }
    let (version, build) = version
        .split_once('+')
        .map_or((version, None), |(base, build)| (base, Some(build)));
    let (core, prerelease) = version
        .split_once('-')
        .map_or((version, None), |(core, pre)| (core, Some(pre)));
    core.split('.').count() == 3
        && core.split('.').all(number)
        && prerelease.is_none_or(|pre| {
            pre.split('.').all(|part| {
                identifier(part)
                    && (!part.bytes().all(|byte| byte.is_ascii_digit()) || number(part))
            })
        })
        && build.is_none_or(|build| build.split('.').all(identifier))
}

pub(crate) struct PluginChild {
    process: Child,
    reaped: bool,
}

impl PluginChild {
    pub(crate) fn try_exit_status(&mut self) -> std::io::Result<Option<ExitStatus>> {
        let status = self.process.try_wait()?;
        self.reaped |= status.is_some();
        Ok(status)
    }

    pub(crate) fn graceful_stop(&mut self, grace: Duration) {
        if self.wait_for_exit(grace) {
            return;
        }
        #[cfg(unix)]
        {
            self.signal_group(15);
            self.wait_for_exit(grace);
        }
    }

    fn wait_for_exit(&mut self, grace: Duration) -> bool {
        let deadline = Instant::now() + grace;
        loop {
            match self.try_exit_status() {
                Ok(Some(_)) => return true,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
                _ => return false,
            }
        }
    }

    #[cfg(unix)]
    fn signal_group(&self, signal: std::ffi::c_int) {
        unsafe extern "C" {
            fn kill(pid: std::ffi::c_int, sig: std::ffi::c_int) -> std::ffi::c_int;
        }
        // SAFETY: spawn_stdio assigns the child its own process group. Only signal before reaping.
        unsafe { kill(-(self.process.id() as std::ffi::c_int), signal) };
    }
}

impl Drop for PluginChild {
    fn drop(&mut self) {
        if self.reaped {
            return;
        }
        #[cfg(unix)]
        self.signal_group(9);
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

pub(crate) fn spawn_stdio(
    command: &mut Command,
) -> std::io::Result<(PluginChild, ChildStdin, ChildStdout)> {
    spawn_piped(command, Stdio::null())
}

pub(crate) fn spawn_stdio_with_stderr(
    command: &mut Command,
) -> std::io::Result<(PluginChild, ChildStdin, ChildStdout, ChildStderr)> {
    let (mut child, input, output) = spawn_piped(command, Stdio::piped())?;
    let diagnostic = child.process.stderr.take().expect("piped stdio diagnostic");
    Ok((child, input, output, diagnostic))
}

fn spawn_piped(
    command: &mut Command,
    stderr: Stdio,
) -> std::io::Result<(PluginChild, ChildStdin, ChildStdout)> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr);
    let mut child = spawn_child(command)?;
    let input = child.process.stdin.take().expect("piped stdio input");
    let output = child.process.stdout.take().expect("piped stdio output");
    Ok((child, input, output))
}

fn spawn_child(command: &mut Command) -> std::io::Result<PluginChild> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    Ok(PluginChild {
        process: command.spawn()?,
        reaped: false,
    })
}

struct Session<'a> {
    _child: PluginChild,
    requests: SyncSender<Request>,
    plugin_id: String,
    next_id: u64,
    cancel: Option<&'a AtomicBool>,
}

struct Request {
    frame: Vec<u8>,
    reply: SyncSender<Result<Value>>,
}

impl Plugin {
    pub(crate) fn spawn(&self) -> Result<(PluginChild, ChildStdin, ChildStdout)> {
        let package = self.path.parent().expect("validated package directory");
        let search_path: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .filter(|path| path.is_absolute())
            .collect();
        #[cfg(not(windows))]
        let mut command = Command::new(&self.entrypoint);
        #[cfg(windows)]
        let mut command = self.windows_command(&search_path, package)?;
        command
            .args(&self.manifest.args)
            .current_dir(package)
            .env_clear();
        if !search_path.is_empty() {
            let search_path = env::join_paths(search_path)
                .map_err(|error| format!("cannot prepare plugin PATH ({error})"))?;
            command.env("PATH", search_path);
        }
        #[cfg(unix)]
        {
            if !command.get_envs().any(|(key, _)| key == "PATH") {
                command.env("PATH", "/usr/bin:/bin");
            }
        }
        #[cfg(windows)]
        if let Some(root) = env::var_os("SystemRoot") {
            command.env("SystemRoot", root);
        }
        spawn_stdio(&mut command)
            .map_err(|error| format!("cannot start plugin {} ({error})", self.id()))
    }

    #[cfg(windows)]
    fn windows_command(&self, search_path: &[PathBuf], package: &Path) -> Result<Command> {
        let extension = self
            .entrypoint
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default();
        if extension.eq_ignore_ascii_case("exe") {
            return Ok(Command::new(&self.entrypoint));
        }
        if !extension.eq_ignore_ascii_case("py") {
            return Err(format!(
                "plugin {} requires an .exe or .py entrypoint on Windows",
                self.id()
            ));
        }
        let interpreter = windows_python(search_path, package).ok_or_else(|| {
            format!(
                "plugin {} requires Python 3 on PATH for its .py entrypoint",
                self.id()
            )
        })?;
        let mut command = Command::new(interpreter);
        command
            .args(["-E", "-s", "-B", "-X", "utf8"])
            .arg(&self.entrypoint);
        Ok(command)
    }
}

#[cfg(windows)]
fn windows_python(search_path: &[PathBuf], package: &Path) -> Option<PathBuf> {
    let launch_dir = env::current_dir()
        .ok()
        .and_then(|dir| dir.canonicalize().ok());
    for (directory, name) in search_path
        .iter()
        .flat_map(|directory| ["python.exe", "python3.exe"].map(|name| (directory, name)))
    {
        // Windows Store aliases can launch an installer in place of Python.
        if directory
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("WindowsApps"))
        {
            continue;
        }
        let Ok(interpreter) = directory.join(name).canonicalize() else {
            continue;
        };
        if interpreter.is_file()
            && !interpreter.starts_with(package)
            && interpreter.parent() != launch_dir.as_deref()
        {
            return Some(interpreter);
        }
    }
    None
}

impl<'a> Session<'a> {
    fn start(plugin: &Plugin, cancel: Option<&'a AtomicBool>) -> Result<Self> {
        check_cancel(cancel)?;
        let (child, input, output) = plugin.spawn()?;
        let (sender, receiver) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("turnq-plugin-stdio".into())
            .spawn(move || transport(input, output, receiver))
            .map_err(|error| format!("cannot start plugin I/O ({error})"))?;
        Ok(Self {
            _child: child,
            requests: sender,
            plugin_id: plugin.id().into(),
            next_id: 1,
            cancel,
        })
    }

    fn rpc(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        check_cancel(self.cancel)?;
        let id = self.next_id;
        self.next_id += 1;
        let mut frame = serde_json::to_vec(
            &json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
        )
        .map_err(|error| format!("cannot encode {method} ({error})"))?;
        if frame.len() > MAX_FRAME {
            return Err(format!(
                "plugin {} {method} request exceeds 1 MiB",
                self.plugin_id
            ));
        }
        frame.push(b'\n');
        let (reply, result) = mpsc::sync_channel(1);
        let context = || format!("plugin {} {method}", self.plugin_id);
        self.requests
            .send(Request { frame, reply })
            .map_err(|_| format!("{} I/O stopped", context()))?;
        let deadline = Instant::now() + timeout;
        let mut response = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let wait = self
                .cancel
                .map_or(remaining, |_| remaining.min(CANCEL_POLL));
            let received = result.recv_timeout(wait);
            check_cancel(self.cancel)?;
            match received {
                Ok(response) => {
                    break response.map_err(|error| format!("{}: {error}", context()))?
                }
                Err(mpsc::RecvTimeoutError::Timeout) if wait == remaining => {
                    return Err(format!("plugin_timeout: {} timed out", context()));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(format!("{} I/O stopped", context()));
                }
            }
        };
        if response["jsonrpc"].as_str() != Some("2.0") || response["id"].as_u64() != Some(id) {
            return Err(format!(
                "{} returned an invalid response ID or JSON-RPC version",
                context()
            ));
        }
        let response = response
            .as_object_mut()
            .expect("transport requires a response object");
        match (response.remove("result"), response.remove("error")) {
            (Some(result), None) => Ok(result),
            (None, Some(error)) => match (error["code"].as_i64(), error["message"].as_str()) {
                (Some(code), Some(message)) => {
                    Err(format!("{} failed ({code}, {message:?})", context()))
                }
                _ => Err(format!("{} returned a malformed JSON-RPC error", context())),
            },
            _ => Err(format!(
                "{} must return exactly one of result or error",
                context()
            )),
        }
    }

    fn tools(&mut self) -> Result<Value> {
        let result = self.rpc("tools/list", json!({}), TOOL_TIMEOUT)?;
        let tools = result["tools"]
            .as_array()
            .ok_or_else(|| format!("plugin {} returned an invalid tool list", self.plugin_id))?;
        let mut names = HashSet::new();
        for tool in tools {
            let name = tool["name"].as_str().filter(|name| !name.is_empty());
            if !name.is_some_and(|name| names.insert(name))
                || !tool["description"].is_string()
                || !tool["input_schema"].is_object()
                || tool
                    .get("read_only")
                    .is_some_and(|value| !value.is_boolean())
            {
                return Err(format!(
                    "plugin {} returned an invalid or duplicate tool descriptor",
                    self.plugin_id
                ));
            }
        }
        Ok(result)
    }

    fn call(&mut self, name: &str, arguments: Value) -> Result<Value> {
        let result = self.rpc(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
            TOOL_TIMEOUT,
        )?;
        let content = result["content"]
            .as_array()
            .ok_or_else(|| format!("plugin {} returned invalid tool content", self.plugin_id))?;
        if content.iter().any(|item| match item["type"].as_str() {
            Some("text") => !item["text"].is_string(),
            Some(kind) => kind.is_empty(),
            None => true,
        }) {
            return Err(format!(
                "plugin {} returned invalid tool content",
                self.plugin_id
            ));
        }
        Ok(result)
    }
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cancelled: plugin invocation cancelled".into());
    }
    Ok(())
}

fn transport(mut input: ChildStdin, output: ChildStdout, requests: Receiver<Request>) {
    let mut output = BufReader::new(output);
    for request in requests {
        let result = input
            .write_all(&request.frame)
            .and_then(|()| input.flush())
            .map_err(|error| format!("cannot write to plugin ({error})"))
            .and_then(|()| read_response(&mut output));
        let failed = result.is_err();
        if request.reply.send(result).is_err() || failed {
            break;
        }
    }
}

fn read_response(output: &mut impl BufRead) -> Result<Value> {
    loop {
        let response = read_frame(output)?;
        if response["jsonrpc"].as_str() == Some("2.0")
            && response["method"].is_string()
            && response.get("id").is_none()
            && response.get("result").is_none()
            && response.get("error").is_none()
        {
            continue;
        }
        return Ok(response);
    }
}

/// Serve a bundled extension through the same bounded stdio protocol as replacements.
pub(crate) fn serve_extension(
    plugin_id: &str,
    dispatch: impl Fn(&str, &Value) -> std::result::Result<Value, (i32, String)>,
) -> Result<()> {
    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    let mut ready = false;
    let mut line = Vec::new();
    loop {
        line.clear();
        let size = (&mut input)
            .take((MAX_FRAME + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?;
        if size == 0 {
            return Ok(());
        }
        if line.last() != Some(&b'\n') {
            return Err("Incomplete or oversized extension RPC frame.".into());
        }
        let mut reply = json!({"jsonrpc":"2.0","id":null});
        let result = match serde_json::from_slice::<Value>(&line) {
            Err(_) => Err((-32700, "Invalid JSON".to_owned())),
            Ok(request) => {
                let id = &request["id"];
                if request["jsonrpc"] == "2.0"
                    && request["method"].is_string()
                    && request.get("id").is_none()
                {
                    continue;
                }
                if request["jsonrpc"] != "2.0"
                    || !(id.is_string() || id.is_i64() || id.is_u64())
                    || !request["method"].is_string()
                {
                    Err((-32600, "Invalid RPC request".into()))
                } else {
                    reply["id"] = id.clone();
                    let params = &request["params"];
                    match request["method"].as_str().expect("checked above") {
                        "initialize" if ready => Err((-32002, "Already initialized".into())),
                        "initialize"
                            if params["protocol_major"] == PROTOCOL_MAJOR
                                && params["protocol_minor"].is_u64() =>
                        {
                            ready = true;
                            Ok(
                                json!({"protocol_major":PROTOCOL_MAJOR,"protocol_minor":PROTOCOL_MINOR,"plugin_id":plugin_id,"kinds":["extension"]}),
                            )
                        }
                        "initialize" => Err((-32001, "Incompatible protocol version".into())),
                        _ if !ready => Err((-32000, "Initialize the plugin first".into())),
                        method => dispatch(method, params),
                    }
                }
            }
        };
        match result {
            Ok(value) => reply["result"] = value,
            Err((code, message)) => reply["error"] = json!({"code":code,"message":message}),
        }
        serde_json::to_writer(&mut out, &reply).map_err(|e| e.to_string())?;
        out.write_all(b"\n")
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
    }
}

pub(crate) fn read_frame(output: &mut impl BufRead) -> Result<Value> {
    let mut frame = Vec::new();
    output
        .take((MAX_FRAME + 1) as u64)
        .read_until(b'\n', &mut frame)
        .map_err(|error| format!("cannot read plugin response ({error})"))?;
    if frame.last() != Some(&b'\n') {
        return Err(if frame.len() > MAX_FRAME {
            "response exceeds 1 MiB".into()
        } else {
            "process closed stdout before a complete reply".into()
        });
    }
    frame.pop();
    let response: Value = serde_json::from_slice(&frame)
        .map_err(|error| format!("invalid JSON-RPC response ({error})"))?;
    if !response.is_object() {
        return Err("expected one JSON-RPC response object".into());
    }
    Ok(response)
}

#[cfg(test)]
mod inventory_tests {
    use super::*;

    #[test]
    fn lists_only_selected_bundled_extensions_without_executing_them() {
        let listing = list_manifests(
            &[],
            Bundled {
                tasklist: true,
                vault: true,
                ..Bundled::default()
            },
        )
        .unwrap();
        let rows = listing["plugins"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (row, id) in rows.iter().zip(["turnq/tasklist", "turnq/vault"]) {
            assert_eq!(row["id"], id);
            assert_eq!(row["bundled"], true);
            assert_eq!(row["kinds"], json!(["extension"]));
            assert!(row["manifest"].is_null());
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};

    const INITIALIZE: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"protocol_major":1,"protocol_minor":0,"plugin_id":"test/fixture","kinds":["tool"]}}"#;
    const LIST: &str = r#"{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"Echo input.","input_schema":{},"read_only":true}]}}"#;
    const CALL: &str =
        r#"{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"ok"}]}}"#;
    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct Fixture(PathBuf);

    impl Fixture {
        fn new(script: &str) -> Self {
            let root = env::temp_dir().join(format!(
                "turnq-plugin-test-{}-{}",
                std::process::id(),
                NEXT_DIR.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            let fixture = Self(root);
            let program = fixture.0.join("fixture.sh");
            fs::write(&program, format!("#!/bin/sh\n{script}\n")).unwrap();
            fs::set_permissions(program, fs::Permissions::from_mode(0o700)).unwrap();
            fixture.manifest("./fixture.sh", 1);
            fixture
        }

        fn path(&self) -> PathBuf {
            self.0.join("turnq-plugin.toml")
        }

        fn manifest(&self, entrypoint: &str, major: u64) {
            fs::write(
                self.path(),
                format!(
                    "schema=1\nid=\"test/fixture\"\nversion=\"0.1.0-alpha.1+build.03\"\nprotocol_major={major}\nprotocol_minor=0\nkinds=[\"tool\"]\nentrypoint={entrypoint:?}\n"
                ),
            )
            .unwrap();
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn reply(line: &str) -> String {
        format!("IFS= read -r request\nprintf '%s\\n' '{line}'\n")
    }

    #[test]
    fn stdio_round_trip_rechecks_policy_before_calling() {
        let fixture = Fixture::new(&format!(
            "{}{}{}",
            reply(INITIALIZE),
            reply(LIST),
            reply(CALL)
        ));
        assert_eq!(
            list_tools(&fixture.path()).unwrap()["tools"][0]["name"],
            "echo"
        );
        let plugin = Plugin::load(&fixture.path()).unwrap();
        let cancel = AtomicBool::new(false);
        let result = plugin
            .call_read_only_with_cancel("echo", json!({}), &cancel)
            .unwrap();
        assert_eq!(result["content"][0]["text"], "ok");

        let side_effects = LIST.replace("true", "false");
        let fixture = Fixture::new(&format!(
            "{}{}{}",
            reply(INITIALIZE),
            reply(&side_effects),
            reply(CALL)
        ));
        let plugin = Plugin::load(&fixture.path()).unwrap();
        assert!(plugin
            .call_read_only_with_cancel("echo", json!({}), &cancel)
            .unwrap_err()
            .contains("read-only"));
        assert!(call_tool(&fixture.path(), "echo", json!({})).is_ok());
    }

    #[test]
    fn registry_deduplicates_paths_and_rejects_conflicting_ids() {
        let one = Fixture::new("exit 1");
        let two = Fixture::new("exit 1");
        let listing = list_manifests(&[one.path(), one.path()], Bundled::default()).unwrap();
        assert_eq!(listing["plugins"].as_array().unwrap().len(), 1);
        assert!(
            list_manifests(&[one.path(), two.path()], Bundled::default())
                .unwrap_err()
                .contains("registered more than once")
        );
        one.manifest("./fixture.sh", 2);
        assert!(list_manifests(&[one.path()], Bundled::default())
            .unwrap_err()
            .contains("protocol major"));
    }

    #[test]
    fn manifest_rejects_escape_by_path_or_symlink() {
        let fixture = Fixture::new("exit 1");
        fixture.manifest("../fixture.sh", 1);
        assert!(list_manifests(&[fixture.path()], Bundled::default())
            .unwrap_err()
            .contains("relative file"));
        symlink("/bin/sh", fixture.0.join("escape")).unwrap();
        fixture.manifest("escape", 1);
        assert!(list_manifests(&[fixture.path()], Bundled::default())
            .unwrap_err()
            .contains("inside the plugin package"));
    }

    #[test]
    fn malformed_or_uncorrelated_responses_end_the_invocation() {
        for (frame, expected_error) in [
            (
                INITIALIZE.replace("test/fixture", "test/other"),
                "incompatible handshake",
            ),
            (
                INITIALIZE.replace("\"id\":1", "\"id\":42"),
                "invalid response ID",
            ),
            ("{".into(), "invalid JSON-RPC response"),
        ] {
            let fixture = Fixture::new(&reply(&frame));
            assert!(list_tools(&fixture.path())
                .unwrap_err()
                .contains(expected_error));
        }
        let fixture = Fixture::new(&format!(
            "{}IFS= read -r request; exit 0",
            reply(INITIALIZE)
        ));
        assert!(list_tools(&fixture.path())
            .unwrap_err()
            .contains("closed stdout before a complete reply"));
    }

    #[test]
    fn oversized_and_unterminated_frames_are_rejected() {
        let mut frame = vec![b'x'; MAX_FRAME + 1];
        assert_eq!(
            read_response(&mut frame.as_slice()).unwrap_err(),
            "response exceeds 1 MiB"
        );
        frame.truncate(MAX_FRAME);
        assert_eq!(
            read_response(&mut frame.as_slice()).unwrap_err(),
            "process closed stdout before a complete reply"
        );
    }

    #[test]
    fn a_stalled_process_does_not_block_the_host() {
        let fixture = Fixture::new("IFS= read -r request\nsleep 30");
        let plugin = Plugin::load(&fixture.path()).unwrap();
        let mut session = Session::start(&plugin, None).unwrap();
        assert!(session
            .rpc("initialize", json!({}), Duration::from_millis(100))
            .unwrap_err()
            .contains("timed out"));
        drop(session);
        let good = Fixture::new(&format!("{}{}", reply(INITIALIZE), reply(LIST)));
        assert!(list_tools(&good.path()).is_ok());
    }

    #[test]
    fn cancellation_interrupts_a_stalled_plugin() {
        let fixture = Fixture::new("IFS= read -r request\nsleep 30");
        let plugin = Plugin::load(&fixture.path()).unwrap();
        let cancel = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(100));
                cancel.store(true, Ordering::Relaxed);
            });
            assert!(plugin
                .tools_with_cancel(&cancel)
                .unwrap_err()
                .starts_with("cancelled:"));
        });
    }
}
