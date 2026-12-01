//! Model Context Protocol client for explicitly configured stdio tools.

use crate::plugins::{read_frame, spawn_stdio, PluginChild, MAX_FRAME};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

const PROTOCOLS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const INITIALIZE_TIMEOUT: Duration = Duration::from_secs(5);
const LIST_TIMEOUT: Duration = Duration::from_secs(10);
const CALL_TIMEOUT: Duration = Duration::from_secs(30);
const CANCEL_POLL: Duration = Duration::from_millis(20);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(100);
const MAX_SERVERS: usize = 8;
const MAX_PAGES: usize = 32;
const MAX_TOOLS: usize = 512;
const MAX_CATALOG_BYTES: usize = 2 * MAX_FRAME;
const MAX_RESULT_BYTES: usize = 32 * 1024;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ServerConfig {
    command: PathBuf,
    #[serde(default)]
    args: Vec<String>,
    cwd: Option<PathBuf>,
    #[serde(default)]
    env: Vec<String>,
    #[serde(default)]
    allow_tools: BTreeMap<String, String>,
}

impl ServerConfig {
    pub(crate) fn restrict_tools(&mut self, names: &std::collections::BTreeSet<String>) {
        self.allow_tools.retain(|name, _| names.contains(name));
    }

    pub(crate) fn allowed_tools(&self) -> &BTreeMap<String, String> {
        &self.allow_tools
    }

    pub(crate) fn resolve(&mut self, alias: &str, directory: &Path) -> Result<(), String> {
        if !valid_model_name(alias) {
            return Err(
                "MCP server names must use 1–64 ASCII letters, numbers, underscores, or hyphens."
                    .into(),
            );
        }
        let invalid = |message: &str| format!("MCP server {alias:?}: {message}");
        if self.command.as_os_str().is_empty()
            || self.command.as_os_str().as_encoded_bytes().contains(&0)
            || self.args.iter().any(|arg| arg.contains('\0'))
        {
            return Err(invalid("set a command and arguments without NUL bytes"));
        }
        #[cfg(windows)]
        if self
            .command
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bat") || ext.eq_ignore_ascii_case("cmd"))
        {
            return Err(invalid(
                "use an executable or launch the server through its interpreter",
            ));
        }
        if self.env.iter().any(|name| !valid_env_name(name)) {
            return Err(invalid("env must list environment variable names"));
        }
        if self.allow_tools.len() > MAX_TOOLS
            || self.allow_tools.iter().any(|(model, native)| {
                !valid_model_name(model)
                    || native.is_empty()
                    || native.len() > 512
                    || native.chars().any(char::is_control)
            })
        {
            return Err(invalid(
                "allow_tools must map valid model aliases to exact tool names",
            ));
        }
        if self
            .command
            .parent()
            .is_some_and(|parent| !parent.as_os_str().is_empty())
        {
            self.command = directory.join(&self.command);
        }
        self.cwd = Some(
            self.cwd
                .as_deref()
                .map_or_else(|| directory.to_path_buf(), |cwd| directory.join(cwd)),
        );
        Ok(())
    }

    fn command(&self, alias: &str) -> Result<Command, Error> {
        let mut command = Command::new(&self.command);
        command.args(&self.args).env_clear();
        if let Some(directory) = &self.cwd {
            command.current_dir(directory);
        }
        for name in [
            "HOME",
            "USERPROFILE",
            "SystemRoot",
            "WINDIR",
            "TMP",
            "TEMP",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "XDG_DATA_HOME",
            "XDG_CACHE_HOME",
            "APPDATA",
            "LOCALAPPDATA",
        ] {
            if let Some(value) = env::var_os(name) {
                command.env(name, value);
            }
        }
        for name in &self.env {
            let value = env::var_os(name).ok_or_else(|| {
                Error::new(
                    "mcp_config",
                    format!("MCP server {alias:?} needs environment variable {name:?}."),
                )
            })?;
            command.env(name, value);
        }
        let search_path: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .filter(|path| path.is_absolute())
            .collect();
        if !search_path.is_empty() {
            command.env(
                "PATH",
                env::join_paths(search_path).map_err(|_| {
                    Error::new(
                        "mcp_config",
                        format!("Cannot prepare PATH for MCP server {alias:?}."),
                    )
                })?,
            );
        } else {
            #[cfg(unix)]
            command.env("PATH", "/usr/bin:/bin");
        }
        Ok(command)
    }
}

fn valid_model_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn valid_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

#[derive(Debug)]
pub(crate) struct Error {
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

impl Error {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn cancelled() -> Self {
        Self::new("cancelled", "MCP request cancelled.")
    }
}

pub(crate) struct RegisteredMcpTool {
    pub(crate) alias: String,
    pub(crate) definition: Value,
    server: Rc<RefCell<Client>>,
    name: String,
    server_id: String,
}

impl RegisteredMcpTool {
    pub(crate) fn server_id(&self) -> &str {
        &self.server_id
    }

    pub(crate) fn call(&self, arguments: Value, cancel: &AtomicBool) -> Result<Value, Error> {
        self.server
            .borrow_mut()
            .call(&self.name, arguments, Some(cancel))
    }
}

pub(crate) fn discover(
    configs: &BTreeMap<String, ServerConfig>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<RegisteredMcpTool>, Error> {
    if configs.len() > MAX_SERVERS {
        return Err(Error::new(
            "mcp_config",
            format!("A profile may configure at most {MAX_SERVERS} MCP servers."),
        ));
    }
    let mut tools = Vec::new();
    for (alias, config) in configs {
        if config.allow_tools.is_empty() {
            continue;
        }
        let mut client = Client::connect(alias, config, cancel)?;
        let listed = client.list(cancel)?;
        let server = Rc::new(RefCell::new(client));
        let server_id = format!("mcp/{alias}");
        for (model_name, server_name) in &config.allow_tools {
            let descriptor = listed.get(server_name).ok_or_else(|| {
                Error::new(
                    "mcp_config",
                    format!("MCP server {alias:?} does not list the allowed tool {server_name:?}."),
                )
            })?;
            let function = json!({
                "name": model_name,
                "description": descriptor["description"].as_str().unwrap_or_default(),
                "parameters": descriptor["inputSchema"],
            });
            tools.push(RegisteredMcpTool {
                alias: model_name.clone(),
                definition: json!({"type": "function", "function": function}),
                server: server.clone(),
                name: server_name.clone(),
                server_id: server_id.clone(),
            });
        }
    }
    Ok(tools)
}

struct Client {
    child: PluginChild,
    input: SyncSender<WriteCommand>,
    output: Option<Receiver<Result<Value, Error>>>,
    alias: String,
    next_id: u64,
}

enum WriteCommand {
    Frame(Vec<u8>),
    Close,
}

fn queue_frame(input: &SyncSender<WriteCommand>, value: Value) -> Result<(), Error> {
    let mut frame = serde_json::to_vec(&value)
        .map_err(|_| Error::new("mcp_protocol", "could not encode an MCP message"))?;
    if frame.len() > MAX_FRAME {
        return Err(Error::new(
            "mcp_protocol",
            "request exceeds the 1 MiB stdio frame limit",
        ));
    }
    frame.push(b'\n');
    input
        .try_send(WriteCommand::Frame(frame))
        .map_err(|_| Error::new("mcp_io", "stdin is stalled or closed"))
}

fn incoming_message(
    message: Value,
    input: &SyncSender<WriteCommand>,
) -> Result<Option<Value>, Error> {
    let protocol = |message| Error::new("mcp_protocol", message);
    if message["jsonrpc"].as_str() != Some("2.0") {
        return Err(protocol("returned an invalid JSON-RPC version"));
    }
    let Some(method) = message.get("method") else {
        return Ok(Some(message));
    };
    let method = method
        .as_str()
        .ok_or_else(|| protocol("returned an invalid method"))?;
    if message.get("result").is_some() || message.get("error").is_some() {
        return Err(protocol("mixed a request or notification with a response"));
    }
    if let Some(id) = message.get("id") {
        if !(id.is_string() || id.is_i64() || id.is_u64()) {
            return Err(protocol("sent an invalid server request ID"));
        }
        let response = if method == "ping" {
            json!({"jsonrpc": "2.0", "id": id, "result": {}})
        } else {
            json!({"jsonrpc": "2.0", "id": id,
                "error": {"code": -32601, "message": "Client method unavailable"}})
        };
        queue_frame(input, response)?;
    }
    Ok(None)
}

impl Client {
    fn connect(
        alias: &str,
        config: &ServerConfig,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self, Error> {
        check_cancel(cancel)?;
        let mut command = config.command(alias)?;
        let (child, mut stdin, stdout) = spawn_stdio(&mut command).map_err(|error| {
            Error::new(
                "mcp_start",
                format!("Cannot start MCP server {alias:?} ({error})."),
            )
        })?;
        let (input, pending) = mpsc::sync_channel(4);
        let (events, output) = mpsc::sync_channel(4);
        let write_events = events.clone();
        thread::Builder::new()
            .name("turnq-mcp-write".into())
            .spawn(move || {
                for command in pending {
                    let WriteCommand::Frame(frame) = command else {
                        break;
                    };
                    if stdin
                        .write_all(&frame)
                        .and_then(|()| stdin.flush())
                        .is_err()
                    {
                        let _ = write_events
                            .send(Err(Error::new("mcp_io", "could not write to stdin")));
                        break;
                    }
                }
            })
            .map_err(|_| Error::new("mcp_start", "Cannot start MCP input worker."))?;
        let read_input = input.clone();
        thread::Builder::new()
            .name("turnq-mcp-read".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    match read_frame(&mut reader)
                        .map_err(|message| Error::new("mcp_protocol", message))
                        .and_then(|frame| incoming_message(frame, &read_input))
                    {
                        Ok(Some(response)) => {
                            if events.send(Ok(response)).is_err() {
                                break;
                            }
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let _ = events.send(Err(error));
                            break;
                        }
                    }
                }
            })
            .map_err(|_| Error::new("mcp_start", "Cannot start MCP output worker."))?;
        let mut client = Self {
            child,
            input,
            output: Some(output),
            alias: alias.to_owned(),
            next_id: 1,
        };
        let initialized = client.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOLS[0],
                "capabilities": {},
                "clientInfo": {"name": "turnq", "version": env!("CARGO_PKG_VERSION")}
            }),
            Instant::now() + INITIALIZE_TIMEOUT,
            cancel,
        )?;
        let version = initialized["protocolVersion"].as_str();
        if !version.is_some_and(|version| PROTOCOLS.contains(&version)) {
            return Err(client.error("mcp_version", "returned an unsupported protocol version"));
        }
        if initialized["serverInfo"]["name"]
            .as_str()
            .is_none_or(str::is_empty)
            || initialized["serverInfo"]["version"]
                .as_str()
                .is_none_or(str::is_empty)
        {
            return Err(client.error("mcp_protocol", "returned invalid serverInfo"));
        }
        if !initialized["capabilities"]["tools"].is_object() {
            return Err(client.error("mcp_capability", "does not advertise tools capability"));
        }
        client.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        Ok(client)
    }

    fn error(&self, code: &'static str, detail: &str) -> Error {
        Error::new(code, format!("MCP server {:?} {detail}.", self.alias))
    }

    fn send(&self, value: Value) -> Result<(), Error> {
        queue_frame(&self.input, value).map_err(|error| self.error(error.code, &error.message))
    }

    fn request(
        &mut self,
        method: &str,
        params: Value,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        check_cancel(cancel)?;
        if Instant::now() >= deadline {
            return Err(self.error("mcp_timeout", &format!("{method} timed out")));
        }
        let id = self.next_id;
        self.next_id += 1;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let outcome = self.response(id, method, deadline, cancel);
        if method != "initialize"
            && outcome
                .as_ref()
                .is_err_and(|error| matches!(error.code, "cancelled" | "mcp_timeout"))
        {
            let _ = self.send(json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": id, "reason": "TurnQ stopped waiting for this request"}
            }));
        }
        outcome
    }

    fn response(
        &self,
        id: u64,
        method: &str,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        let output = self.output.as_ref().expect("MCP output active");
        loop {
            check_cancel(cancel)?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(self.error("mcp_timeout", &format!("{method} timed out")));
            }
            let wait = cancel.map_or(remaining, |_| remaining.min(CANCEL_POLL));
            let received = output.recv_timeout(wait);
            check_cancel(cancel)?;
            let mut message = match received {
                Ok(value) => value.map_err(|error| self.error(error.code, &error.message))?,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(self.error("mcp_io", "disconnected before replying"));
                }
            };
            if message["id"].as_u64() != Some(id) {
                return Err(self.error("mcp_protocol", "returned an unexpected response ID"));
            }
            let object = message.as_object_mut().expect("MCP frame is a JSON object");
            return match (object.remove("result"), object.remove("error")) {
                (Some(result), None) => Ok(result),
                (None, Some(error)) => match (error["code"].as_i64(), error["message"].is_string())
                {
                    (Some(code), true) => {
                        Err(self.error("mcp_rpc", &format!("{method} failed (JSON-RPC {code})")))
                    }
                    _ => Err(self.error("mcp_protocol", "returned a malformed JSON-RPC error")),
                },
                _ => Err(self.error("mcp_protocol", "must send exactly one of result or error")),
            };
        }
    }

    fn list(&mut self, cancel: Option<&AtomicBool>) -> Result<BTreeMap<String, Value>, Error> {
        let deadline = Instant::now() + LIST_TIMEOUT;
        let mut tools = BTreeMap::new();
        let mut cursor: Option<String> = None;
        let mut cursors = BTreeSet::new();
        let mut catalog_bytes = 0;
        for _ in 0..MAX_PAGES {
            let params = cursor
                .as_ref()
                .map_or_else(|| json!({}), |cursor| json!({"cursor": cursor}));
            let result = self.request("tools/list", params, deadline, cancel)?;
            catalog_bytes += result.to_string().len();
            if catalog_bytes > MAX_CATALOG_BYTES {
                return Err(self.error("mcp_protocol", "tool catalog exceeds 2 MiB"));
            }
            let page = result["tools"]
                .as_array()
                .ok_or_else(|| self.error("mcp_protocol", "returned an invalid tool list"))?;
            for tool in page {
                let name = tool["name"]
                    .as_str()
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| self.error("mcp_protocol", "returned a tool without a name"))?;
                if !tool["inputSchema"].is_object()
                    || tool["inputSchema"]["type"].as_str() != Some("object")
                    || tool
                        .get("description")
                        .is_some_and(|value| !value.is_string())
                {
                    return Err(self.error("mcp_protocol", "returned an invalid tool descriptor"));
                }
                // Task-augmented tools are outside the capabilities offered at initialize.
                if tool["execution"]["taskSupport"].as_str() == Some("required") {
                    continue;
                }
                let descriptor = json!({
                    "description": tool["description"].as_str().unwrap_or_default(),
                    "inputSchema": tool["inputSchema"],
                });
                if tools.insert(name.to_owned(), descriptor).is_some() {
                    return Err(self.error("mcp_protocol", "returned duplicate tool names"));
                }
                if tools.len() > MAX_TOOLS {
                    return Err(self.error("mcp_protocol", "returned more than 512 tools"));
                }
            }
            match result.get("nextCursor") {
                None => return Ok(tools),
                Some(value) if value.is_null() => return Ok(tools),
                Some(value) => {
                    let value = value.as_str().ok_or_else(|| {
                        self.error("mcp_protocol", "returned an invalid pagination cursor")
                    })?;
                    if !cursors.insert(value.to_owned()) {
                        return Err(self.error("mcp_protocol", "repeated a pagination cursor"));
                    }
                    cursor = Some(value.to_owned());
                }
            }
        }
        Err(self.error("mcp_protocol", "tool list exceeded 32 pages"))
    }

    fn call(
        &mut self,
        name: &str,
        arguments: Value,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        if !arguments.is_object() {
            return Err(self.error(
                "mcp_protocol",
                "requires tool arguments to be a JSON object",
            ));
        }
        let result = self.request(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
            Instant::now() + CALL_TIMEOUT,
            cancel,
        )?;
        let content = result["content"]
            .as_array()
            .ok_or_else(|| self.error("mcp_protocol", "returned invalid tool content"))?;
        let mut text = Vec::new();
        for entry in content {
            match entry["type"].as_str() {
                Some("text") if entry["text"].is_string() => {
                    text.push(json!({"type": "text", "text": entry["text"]}))
                }
                Some("text") | None => {
                    return Err(self.error("mcp_protocol", "returned an invalid tool content block"))
                }
                Some(_) => {}
            }
        }
        let mut normalized = json!({"content": text});
        if content.len() > text.len() {
            normalized["omittedContentBlocks"] = json!(content.len() - text.len());
        }
        if let Some(structured) = result.get("structuredContent") {
            if !structured.is_object() {
                return Err(self.error("mcp_protocol", "returned invalid structured tool content"));
            }
            normalized["structuredContent"] = structured.clone();
        }
        if let Some(is_error) = result.get("isError") {
            if !is_error.is_boolean() {
                return Err(self.error("mcp_protocol", "returned an invalid tool error flag"));
            }
            normalized["isError"] = is_error.clone();
        }
        if normalized.to_string().len() > MAX_RESULT_BYTES {
            return Err(self.error("mcp_result_limit", "tool result exceeds 32 KiB"));
        }
        Ok(normalized)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.input.try_send(WriteCommand::Close);
        self.output.take();
        self.child.graceful_stop(SHUTDOWN_GRACE);
    }
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<(), Error> {
    if cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed)) {
        Err(Error::cancelled())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn cancellation_reaches_the_server_and_closes_its_stdio() {
        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let marker = env::temp_dir().join(format!(
            "turnq-mcp-cancel-{:016x}",
            u64::from_ne_bytes(random),
        ));
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mcp_server.py");
        let python = if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        };
        let config = ServerConfig {
            command: python.into(),
            args: vec![
                fixture.to_str().unwrap().into(),
                "cancel".into(),
                marker.to_str().unwrap().into(),
            ],
            cwd: None,
            env: vec![],
            allow_tools: BTreeMap::new(),
        };
        let mut server = Client::connect("fixture", &config, None).unwrap();
        server.list(None).unwrap();
        let cancel = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = Instant::now() + Duration::from_secs(3);
                while !marker.is_file() {
                    assert!(
                        Instant::now() < deadline,
                        "MCP server did not start its tool call"
                    );
                    thread::sleep(Duration::from_millis(5));
                }
                cancel.store(true, Ordering::Relaxed);
            });
            assert_eq!(
                server
                    .call("echo.native", json!({"text":"test"}), Some(&cancel))
                    .unwrap_err()
                    .code,
                "cancelled",
            );
        });
        drop(server);
        let observed = fs::read_to_string(&marker);
        let _ = fs::remove_file(marker);
        assert_eq!(observed.unwrap(), "cancelled");
    }
}
