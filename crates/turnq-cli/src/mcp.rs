//! MCP servers from `[mcp_servers]` in config.toml. Their tools are offered to the model.
mod cli;
mod client;
pub(crate) mod oauth;

pub(crate) use cli::run as run_cli;

use crate::coding_tools;
use crate::config_store;
use crate::events::ApprovalRequest;
use base64::Engine as _;
use client::{Client, Error as ClientError, RemoteTool};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 30;
const DEFAULT_TOOL_TIMEOUT_SECS: u64 = 120;
const MAX_TOOL_NAME_BYTES: usize = 64;
const WAIT_POLL: Duration = Duration::from_millis(50);
const MAX_SHOWN_ARGUMENT_CHARS: usize = 160;
/// Saved images and audio older than this are deleted when a new one is saved.
const SAVED_FILE_LIFETIME: Duration = Duration::from_secs(7 * 24 * 60 * 60);

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub cwd: Option<PathBuf>,
    pub url: Option<String>,
    pub bearer_token_env_var: Option<String>,
    #[serde(default)]
    pub http_headers: BTreeMap<String, String>,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    pub enabled_tools: Option<Vec<String>>,
    pub startup_timeout_sec: Option<u64>,
    pub tool_timeout_sec: Option<u64>,
    #[serde(default)]
    pub approval: ApprovalMode,
    pub oauth: Option<OAuthClient>,
}

fn enabled_by_default() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalMode {
    /// Ask before each call of a tool the server does not mark read-only.
    #[default]
    Prompt,
    Auto,
}

/// An OAuth client registered by hand, for authorization servers without dynamic registration.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OAuthClient {
    pub client_id: Option<String>,
    pub client_secret_env_var: Option<String>,
    pub callback_port: Option<u16>,
}

impl ServerConfig {
    /// Check one `[mcp_servers.NAME]` entry and resolve `cwd` against the config's directory.
    pub(crate) fn resolve(&mut self, name: &str, directory: &Path) -> Result<(), String> {
        if !valid_name(name) {
            return Err(format!(
                "MCP server name {name:?} must be 1 to 32 letters, digits, - or _."
            ));
        }
        let invalid = |detail: &str| format!("mcp_servers.{name}: {detail}.");
        match (&self.command, &self.url) {
            (Some(command), None) => {
                if command.trim().is_empty() {
                    return Err(invalid("command is empty"));
                }
                if self.bearer_token_env_var.is_some() || !self.http_headers.is_empty() {
                    return Err(invalid("bearer_token_env_var and http_headers need url"));
                }
            }
            (None, Some(url)) => {
                let parsed =
                    reqwest::Url::parse(url).map_err(|_| invalid("url is not a valid URL"))?;
                if !matches!(parsed.scheme(), "http" | "https") {
                    return Err(invalid("url must start with http:// or https://"));
                }
                if !self.args.is_empty() || !self.env.is_empty() || self.cwd.is_some() {
                    return Err(invalid("args, env and cwd need command"));
                }
            }
            (Some(_), Some(_)) => return Err(invalid("set command or url, not both")),
            (None, None) => {
                return Err(invalid(
                    "set command for a local server or url for a remote one",
                ))
            }
        }
        if self.startup_timeout_sec == Some(0) || self.tool_timeout_sec == Some(0) {
            return Err(invalid("timeouts must be at least 1 second"));
        }
        if let Some(oauth) = &self.oauth {
            if self.url.is_none() {
                return Err(invalid("oauth needs url"));
            }
            if self.bearer_token_env_var.is_some() {
                return Err(invalid("set oauth or bearer_token_env_var, not both"));
            }
            if oauth
                .client_id
                .as_deref()
                .is_some_and(|id| id.trim().is_empty())
            {
                return Err(invalid("oauth.client_id is empty"));
            }
            if oauth.client_secret_env_var.is_some() && oauth.client_id.is_none() {
                return Err(invalid("oauth.client_secret_env_var needs oauth.client_id"));
            }
            if oauth.callback_port == Some(0) {
                return Err(invalid("oauth.callback_port must be a port number"));
            }
        }
        if let Some(cwd) = &mut self.cwd {
            *cwd = directory.join(&*cwd);
        }
        Ok(())
    }

    pub(crate) fn transport(&self) -> &'static str {
        if self.url.is_some() {
            "http"
        } else {
            "stdio"
        }
    }

    /// The command line or URL, for display.
    pub(crate) fn target(&self) -> String {
        match (&self.command, &self.url) {
            (Some(command), _) => std::iter::once(command)
                .chain(&self.args)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(" "),
            (None, Some(url)) => url.clone(),
            (None, None) => String::new(),
        }
    }
}

pub(crate) fn valid_name(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

/// A server tool as the model sees it.
#[derive(Clone)]
pub(crate) struct Tool {
    pub name: String,
    pub definition: Value,
    remote: String,
    server: usize,
    read_only: bool,
}

pub(crate) struct Cancelled;

/// The configured servers and their connections. Clones share them.
#[derive(Clone, Default)]
pub(crate) struct Mcp {
    servers: Arc<Vec<Arc<Server>>>,
    /// The config.toml that "always allow" writes to.
    config: Option<Arc<PathBuf>>,
    notices: Arc<Mutex<Vec<String>>>,
}

struct Server {
    name: String,
    index: usize,
    config: ServerConfig,
    state: Mutex<State>,
    changed: Condvar,
    client: Mutex<Option<Client>>,
    reported: AtomicBool,
    /// Bumped by every connection attempt, so a superseded one cannot report.
    attempt: AtomicU64,
    /// Tools the user allowed for the rest of this chat.
    approved: Mutex<BTreeSet<String>>,
    /// Its tools run without asking.
    auto: AtomicBool,
}

enum State {
    Disabled,
    Connecting,
    Ready { tools: Vec<Tool>, hidden: usize },
    NeedsLogin,
    Failed(String),
}

pub(crate) enum Status {
    Disabled,
    Connecting,
    Ready,
    NeedsLogin,
    Failed(String),
}

pub(crate) struct Report {
    pub name: String,
    pub config: ServerConfig,
    pub status: Status,
    /// What the server calls each offered tool, and its description.
    pub tools: Vec<(String, String)>,
    /// Tools left out by `enabled_tools`.
    pub hidden: usize,
    /// Bytes of the tool definitions the model reads with every request.
    pub definition_bytes: usize,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Mcp {
    /// Connect to every enabled server in the background. With `config`,
    /// "always allow" saves itself to that file.
    pub(crate) fn start(configs: &BTreeMap<String, ServerConfig>, config: Option<&Path>) -> Self {
        let servers: Vec<_> = configs
            .iter()
            .enumerate()
            .map(|(index, (name, config))| {
                Arc::new(Server {
                    name: name.clone(),
                    index,
                    config: config.clone(),
                    state: Mutex::new(if config.enabled {
                        State::Connecting
                    } else {
                        State::Disabled
                    }),
                    changed: Condvar::new(),
                    client: Mutex::new(None),
                    reported: AtomicBool::new(false),
                    attempt: AtomicU64::new(0),
                    approved: Mutex::new(BTreeSet::new()),
                    auto: AtomicBool::new(config.approval == ApprovalMode::Auto),
                })
            })
            .collect();
        for server in servers.iter().filter(|server| server.config.enabled) {
            Server::spawn_connect(server);
        }
        Self {
            servers: Arc::new(servers),
            config: config.map(|path| Arc::new(path.to_path_buf())),
            notices: Arc::default(),
        }
    }

    /// Connect to one server again, as after a sign-in. False when it is not configured.
    pub(crate) fn reconnect(&self, name: &str) -> bool {
        let Some(server) = self.servers.iter().find(|server| server.name == name) else {
            return false;
        };
        lock(&server.client).take();
        server.reported.store(false, Ordering::Relaxed);
        server.set(State::Connecting);
        Server::spawn_connect(server);
        true
    }

    /// The tools of the connected servers. With `wait`, first wait for servers
    /// still connecting, unless `wait` is set to cancel.
    pub(crate) fn tools(&self, wait: Option<&AtomicBool>) -> Result<Vec<Tool>, Cancelled> {
        let mut tools = Vec::new();
        for server in self.servers.iter() {
            let mut state = lock(&server.state);
            if let Some(cancel) = wait {
                while matches!(*state, State::Connecting) {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(Cancelled);
                    }
                    state = server
                        .changed
                        .wait_timeout(state, WAIT_POLL)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
            if let State::Ready { tools: offered, .. } = &*state {
                tools.extend(offered.iter().cloned());
            }
        }
        Ok(tools)
    }

    /// Wait until no server is still connecting.
    pub(crate) fn wait(&self) {
        let _ = self.tools(Some(&AtomicBool::new(false)));
    }

    /// What to ask the user before calling `tool`, or `None` when no approval is needed.
    pub(crate) fn approval(&self, tool: &Tool, arguments: &Value) -> Option<ApprovalRequest> {
        let server = &self.servers[tool.server];
        if server.auto.load(Ordering::Relaxed)
            || tool.read_only
            || lock(&server.approved).contains(&tool.remote)
        {
            return None;
        }
        let mut shown = arguments.to_string();
        if shown == "{}" {
            shown.clear();
        } else if shown.chars().count() > MAX_SHOWN_ARGUMENT_CHARS {
            shown = shown.chars().take(MAX_SHOWN_ARGUMENT_CHARS - 1).collect();
            shown.push('…');
        }
        Some(ApprovalRequest {
            server: server.name.clone(),
            tool: tool.remote.clone(),
            arguments: shown,
        })
    }

    /// Stop asking about `tool` until TurnQ exits.
    pub(crate) fn approve_for_chat(&self, tool: &Tool) {
        lock(&self.servers[tool.server].approved).insert(tool.remote.clone());
    }

    /// Stop asking about any tool of `tool`'s server, and save approval = "auto" for it.
    pub(crate) fn approve_server(&self, tool: &Tool) {
        let server = &self.servers[tool.server];
        server.auto.store(true, Ordering::Relaxed);
        let Some(path) = &self.config else {
            return;
        };
        if let Err(error) = save_auto_approval(path, &server.name) {
            lock(&self.notices).push(format!(
                "Could not save approval = \"auto\" for MCP server {}: {error} Its tools run without asking until TurnQ exits.",
                server.name
            ));
        }
    }

    pub(crate) fn call(
        &self,
        tool: &Tool,
        arguments: Value,
        max_output_bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<(Value, Vec<crate::images::ToolImage>), Cancelled> {
        let server = &self.servers[tool.server];
        let mut slot = lock(&server.client);
        let Some(client) = slot.as_mut() else {
            return Ok((
                json!({"error": format!("MCP server {} is not connected.", server.name)}),
                Vec::new(),
            ));
        };
        let timeout = Duration::from_secs(
            server
                .config
                .tool_timeout_sec
                .unwrap_or(DEFAULT_TOOL_TIMEOUT_SECS),
        );
        match client.call_tool(&tool.remote, arguments, Instant::now() + timeout, cancel) {
            Ok(result) => {
                let (payload, images) = tool_output_with_images(
                    &result,
                    max_output_bytes,
                    files_dir().as_deref(),
                    &tool.name,
                );
                Ok((payload, images))
            }
            Err(ClientError::Cancelled) => Err(Cancelled),
            Err(ClientError::NeedsLogin) => {
                slot.take();
                server.reported.store(false, Ordering::Relaxed);
                server.set(State::NeedsLogin);
                Ok((
                    json!({"error": format!("MCP server {} needs a new sign-in.", server.name)}),
                    Vec::new(),
                ))
            }
            Err(ClientError::Failed(message)) => {
                if !client.is_alive() {
                    slot.take();
                    server.reported.store(false, Ordering::Relaxed);
                    server.set(State::Failed(message.clone()));
                }
                Ok((
                    json!({"error": format!("MCP server {}: {message}", server.name)}),
                    Vec::new(),
                ))
            }
        }
    }

    pub(crate) fn reports(&self) -> Vec<Report> {
        self.servers
            .iter()
            .map(|server| {
                let state = lock(&server.state);
                let (status, tools, hidden) = match &*state {
                    State::Disabled => (Status::Disabled, &[][..], 0),
                    State::Connecting => (Status::Connecting, &[][..], 0),
                    State::Ready { tools, hidden } => (Status::Ready, &tools[..], *hidden),
                    State::NeedsLogin => (Status::NeedsLogin, &[][..], 0),
                    State::Failed(message) => (Status::Failed(message.clone()), &[][..], 0),
                };
                Report {
                    name: server.name.clone(),
                    config: server.config.clone(),
                    status,
                    tools: tools
                        .iter()
                        .map(|tool| {
                            let description = tool.definition["function"]["description"]
                                .as_str()
                                .unwrap_or_default();
                            (tool.remote.clone(), description.to_owned())
                        })
                        .collect(),
                    hidden,
                    definition_bytes: tools
                        .iter()
                        .map(|tool| tool.definition.to_string().len())
                        .sum(),
                }
            })
            .collect()
    }

    /// Servers that failed and settings that could not be saved since the last call, as notices.
    pub(crate) fn take_failures(&self) -> Vec<String> {
        let saved: Vec<_> = lock(&self.notices).drain(..).collect();
        self.servers
            .iter()
            .filter_map(|server| {
                let notice = match &*lock(&server.state) {
                    State::Failed(message) => {
                        format!("MCP server {} is unavailable: {message}.", server.name)
                    }
                    State::NeedsLogin => format!(
                        "MCP server {0} needs a sign-in: turnq mcp login {0}, or /mcp login {0} in the chat.",
                        server.name
                    ),
                    _ => return None,
                };
                (!server.reported.swap(true, Ordering::Relaxed)).then_some(notice)
            })
            .chain(saved)
            .collect()
    }

    /// What /mcp shows in the chat.
    pub(crate) fn summary(&self) -> String {
        if self.servers.is_empty() {
            return "No MCP servers are configured. Add one with `turnq mcp add NAME -- COMMAND [ARGS...]` or `turnq mcp add NAME --url URL`, then start TurnQ again.".into();
        }
        let mut lines = vec!["MCP servers".to_owned()];
        for report in self.reports() {
            let kind = report.config.transport();
            match &report.status {
                Status::Ready => {
                    lines.push(format!(
                        "✓ {} · {kind} · {} · {}",
                        report.name,
                        tool_count(report.tools.len(), report.hidden),
                        approximate_tokens(report.definition_bytes)
                    ));
                    if !report.tools.is_empty() {
                        let names: Vec<_> =
                            report.tools.iter().map(|(name, _)| name.as_str()).collect();
                        lines.push(format!("  {}", names.join(", ")));
                    }
                }
                Status::Connecting => {
                    lines.push(format!("… {} · {kind} · connecting", report.name))
                }
                Status::NeedsLogin => lines.push(format!(
                    "! {} · {kind} · needs a sign-in: /mcp login {}",
                    report.name, report.name
                )),
                Status::Failed(message) => {
                    lines.push(format!("✗ {} · {kind} · {message}", report.name))
                }
                Status::Disabled => lines.push(format!("– {} · {kind} · disabled", report.name)),
            }
        }
        lines.push("turnq mcp get NAME shows one server in detail.".into());
        lines.join("\n")
    }
}

/// Set approval = "auto" in the server's entry of config.toml.
fn save_auto_approval(path: &Path, name: &str) -> Result<(), String> {
    config_store::update(path, None, |doc| {
        let entry = doc
            .get_mut("mcp_servers")
            .and_then(toml_edit::Item::as_table_like_mut)
            .and_then(|servers| servers.get_mut(name))
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| format!("{} has no [mcp_servers.{name}] entry.", path.display()))?;
        entry.insert("approval", toml_edit::value("auto"));
        Ok(())
    })
    .map(|_| ())
}

pub(crate) fn tool_count(offered: usize, hidden: usize) -> String {
    let noun = if offered == 1 { "tool" } else { "tools" };
    if hidden == 0 {
        format!("{offered} {noun}")
    } else {
        format!("{offered} of {} tools", offered + hidden)
    }
}

/// A rough count: tool definitions run near four bytes a token.
pub(crate) fn approximate_tokens(bytes: usize) -> String {
    let tokens = bytes.div_ceil(4);
    if tokens < 1000 {
        format!("≈{tokens} tokens")
    } else {
        format!("≈{:.1}k tokens", tokens as f64 / 1000.0)
    }
}

impl Server {
    fn set(&self, state: State) {
        *lock(&self.state) = state;
        self.changed.notify_all();
    }

    fn spawn_connect(server: &Arc<Self>) {
        let attempt = server.attempt.fetch_add(1, Ordering::Relaxed) + 1;
        let worker = Arc::clone(server);
        let spawned = thread::Builder::new()
            .name(format!("turnq-mcp-{}", server.name))
            .spawn(move || worker.connect(attempt));
        if spawned.is_err() {
            server.set(State::Failed("cannot start a connection thread".into()));
        }
    }

    fn connect(&self, attempt: u64) {
        let timeout = Duration::from_secs(
            self.config
                .startup_timeout_sec
                .unwrap_or(DEFAULT_STARTUP_TIMEOUT_SECS),
        );
        let deadline = Instant::now() + timeout;
        let connected =
            Client::connect(&self.name, &self.config, deadline, None).and_then(|mut client| {
                let listed = client.list_tools(deadline, None)?;
                Ok((client, listed))
            });
        let mut slot = lock(&self.client);
        if self.attempt.load(Ordering::Relaxed) != attempt {
            return;
        }
        let state = match connected {
            Ok((client, listed)) => {
                let (tools, hidden) = self.offer(listed);
                *slot = Some(client);
                State::Ready { tools, hidden }
            }
            Err(ClientError::NeedsLogin) => State::NeedsLogin,
            Err(ClientError::Failed(message)) => State::Failed(message),
            Err(ClientError::Cancelled) => State::Failed("cancelled".into()),
        };
        self.set(state);
        drop(slot);
    }

    fn offer(&self, listed: Vec<RemoteTool>) -> (Vec<Tool>, usize) {
        let total = listed.len();
        let mut names = BTreeSet::new();
        let tools: Vec<_> = listed
            .into_iter()
            .filter(|tool| {
                self.config
                    .enabled_tools
                    .as_ref()
                    .is_none_or(|enabled| enabled.contains(&tool.name))
            })
            .filter_map(|tool| {
                let name = model_name(&self.name, &tool.name);
                if !names.insert(name.clone()) {
                    return None;
                }
                let mut parameters = tool.input_schema;
                if let Some(schema) = parameters.as_object_mut() {
                    schema.remove("$schema");
                }
                Some(Tool {
                    definition: json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": tool.description,
                            "parameters": parameters,
                        }
                    }),
                    name,
                    remote: tool.name,
                    server: self.index,
                    read_only: tool.read_only,
                })
            })
            .collect();
        let hidden = total - tools.len();
        (tools, hidden)
    }
}

/// `mcp__SERVER__TOOL`, limited to the characters and length tool names may use.
fn model_name(server: &str, tool: &str) -> String {
    let raw = format!("mcp__{server}__{tool}");
    let name: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if name.len() <= MAX_TOOL_NAME_BYTES {
        return name;
    }
    let digest = crate::hex::encode(&Sha256::digest(raw.as_bytes()));
    format!("{}_{}", &name[..MAX_TOOL_NAME_BYTES - 9], &digest[..8])
}

/// The text of a tool result for the model, plus any decoded images for visual inspection.
/// Images, audio and binary resources are also saved under `files` when available.
fn tool_output_with_images(
    result: &Value,
    max_bytes: usize,
    files: Option<&Path>,
    source: &str,
) -> (Value, Vec<crate::images::ToolImage>) {
    let mut parts = Vec::new();
    let mut attached_images = Vec::new();
    for block in result["content"].as_array().into_iter().flatten() {
        let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
        let resource = &block["resource"];
        match block["type"].as_str().unwrap_or_default() {
            "text" => parts.push(text(&block["text"])),
            "resource" => match (resource["text"].as_str(), resource.get("blob")) {
                (Some(content), _) => parts.push(content.to_owned()),
                (None, Some(blob)) => {
                    parts.push(save(files, blob, &resource["mimeType"], "resource"))
                }
                (None, None) => parts.push(format!("[resource {}]", text(&resource["uri"]))),
            },
            "resource_link" => parts.push(format!("[resource {}]", text(&block["uri"]))),
            "image" => {
                parts.push(save(files, &block["data"], &block["mimeType"], "image"));
                if let Some(img) = decode_mcp_image(&block["data"], &block["mimeType"]) {
                    attached_images.push(crate::images::ToolImage {
                        source: source.to_owned(),
                        data: img,
                    });
                }
            }
            "audio" => parts.push(save(files, &block["data"], &block["mimeType"], "audio")),
            "" => {}
            kind => parts.push(format!("[{kind} content left out]")),
        }
    }
    if parts.is_empty() {
        if let Some(structured) = result
            .get("structuredContent")
            .filter(|value| !value.is_null())
        {
            parts.push(structured.to_string());
        }
    }
    let (text, _) = coding_tools::truncate_output(&parts.join("\n"), max_bytes);
    let payload = if result["isError"].as_bool() == Some(true) {
        let message = if text.is_empty() {
            "The tool failed without a message.".to_owned()
        } else {
            text
        };
        json!({"error": message})
    } else {
        json!({"output": text})
    };
    (payload, attached_images)
}

#[cfg(test)]
fn tool_output(result: &Value, max_bytes: usize, files: Option<&Path>) -> Value {
    tool_output_with_images(result, max_bytes, files, "mcp").0
}

fn decode_mcp_image(data: &Value, mime: &Value) -> Option<crate::images::ImageAttachment> {
    let bytes = data
        .as_str()
        .and_then(|raw| base64::engine::general_purpose::STANDARD.decode(raw).ok())?;
    let mime = crate::images::sniff_mime(&bytes).or_else(|| {
        mime.as_str()
            .map(|m| m.split(';').next().unwrap_or_default().trim())
            .filter(|m| matches!(*m, "image/png" | "image/jpeg" | "image/webp" | "image/gif"))
    })?;
    crate::images::ImageAttachment::new(mime, bytes).ok()
}

fn files_dir() -> Option<PathBuf> {
    crate::portal::credentials_path()
        .ok()
        .map(|path| path.with_file_name("mcp-files"))
}

/// Write base64 `data` to a file and describe it for the model, which reads only text.
fn save(files: Option<&Path>, data: &Value, mime: &Value, kind: &str) -> String {
    let mime = mime.as_str().unwrap_or("application/octet-stream");
    let Some(bytes) = data
        .as_str()
        .and_then(|data| base64::engine::general_purpose::STANDARD.decode(data).ok())
    else {
        return format!("[{kind} content left out: it is not valid base64]");
    };
    let Some(directory) = files else {
        return format!("[{mime} {kind} left out]");
    };
    match write_file(directory, &bytes, mime) {
        Ok(path) => format!(
            "[{mime} {kind} saved to {} ({})]",
            path.display(),
            size(bytes.len())
        ),
        Err(error) => format!("[{mime} {kind} could not be saved: {error}]"),
    }
}

fn write_file(directory: &Path, bytes: &[u8], mime: &str) -> std::io::Result<PathBuf> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(directory)?;
    for entry in fs::read_dir(directory)?.flatten() {
        let old = entry
            .metadata()
            .and_then(|metadata| metadata.modified())
            .is_ok_and(|modified| modified.elapsed().unwrap_or_default() > SAVED_FILE_LIFETIME);
        if old {
            let _ = fs::remove_file(entry.path());
        }
    }
    let digest = crate::hex::encode(&Sha256::digest(bytes));
    let path = directory.join(format!("{}.{}", &digest[..16], extension(mime)));
    fs::write(&path, bytes)?;
    Ok(path)
}

fn extension(mime: &str) -> &'static str {
    match mime.split(';').next().unwrap_or_default().trim() {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "image/svg+xml" => "svg",
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/mpeg" => "mp3",
        "audio/ogg" => "ogg",
        "application/pdf" => "pdf",
        "application/json" => "json",
        "text/plain" => "txt",
        _ => "bin",
    }
}

fn size(bytes: usize) -> String {
    match bytes {
        0..1024 => format!("{bytes} bytes"),
        1024..1_048_576 => format!("{} KB", bytes.div_ceil(1024)),
        _ => format!("{:.1} MB", bytes as f64 / 1_048_576.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_names_fit_the_function_name_rules() {
        assert_eq!(model_name("fs", "read_file"), "mcp__fs__read_file");
        assert_eq!(model_name("git", "log.show"), "mcp__git__log_show");
        let long = model_name("server", &"x".repeat(80));
        assert_eq!(long.len(), MAX_TOOL_NAME_BYTES);
        assert_ne!(long, model_name("server", &"x".repeat(81)));
    }

    #[test]
    fn results_keep_text_and_mark_errors() {
        let result = json!({"content": [
            {"type": "text", "text": "one"},
            {"type": "resource", "resource": {"uri": "file:///a", "text": "two"}},
            {"type": "video", "data": "aW1n"}
        ]});
        assert_eq!(
            tool_output(&result, 1024, None),
            json!({"output": "one\ntwo\n[video content left out]"})
        );
        let failed = json!({"content": [{"type": "text", "text": "no access"}], "isError": true});
        assert_eq!(
            tool_output(&failed, 1024, None),
            json!({"error": "no access"})
        );
        let structured = json!({"content": [], "structuredContent": {"n": 1}});
        assert_eq!(
            tool_output(&structured, 1024, None),
            json!({"output": "{\"n\":1}"})
        );
    }

    #[test]
    fn images_and_binary_resources_are_saved_for_the_model() {
        let directory =
            std::env::temp_dir().join(format!("turnq-mcp-files-{}", std::process::id()));
        let result = json!({"content": [
            {"type": "image", "data": "iVBORw==", "mimeType": "image/png"},
            {"type": "resource", "resource": {"uri": "file:///r", "blob": "JVBERg==", "mimeType": "application/pdf"}},
            {"type": "audio", "data": "not base64!", "mimeType": "audio/wav"}
        ]});
        let (output, images) =
            tool_output_with_images(&result, 4096, Some(&directory), "mcp__browser__shot");
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].source, "mcp__browser__shot");
        assert_eq!(images[0].data.mime_type, "image/png");
        assert_eq!(images[0].data.bytes, b"\x89PNG");
        let text = output["output"].as_str().unwrap();
        let lines: Vec<_> = text.lines().collect();
        let image = lines[0]
            .strip_prefix("[image/png image saved to ")
            .and_then(|rest| rest.strip_suffix(" (4 bytes)]"))
            .unwrap_or_else(|| panic!("{text}"));
        assert_eq!(fs::read(image).unwrap(), b"\x89PNG");
        assert!(image.ends_with(".png"), "{image}");
        assert!(
            lines[1].starts_with("[application/pdf resource saved to "),
            "{text}"
        );
        assert!(lines[1].contains(".pdf (4 bytes)]"), "{text}");
        assert_eq!(lines[2], "[audio content left out: it is not valid base64]");
        assert_eq!(
            tool_output(&result, 4096, None)["output"]
                .as_str()
                .unwrap()
                .lines()
                .next(),
            Some("[image/png image left out]")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&directory).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn always_allow_saves_auto_approval_in_the_servers_entry() {
        let path =
            std::env::temp_dir().join(format!("turnq-mcp-approval-{}.toml", std::process::id()));
        fs::write(
            &path,
            "schema = 1\n\n[mcp_servers.fs]\ncommand = \"npx\" # keep me\n\n[mcp_servers]\nnotes = { url = \"https://example.com/mcp\" }\n",
        )
        .unwrap();
        save_auto_approval(&path, "fs").unwrap();
        save_auto_approval(&path, "notes").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(
            text.contains("command = \"npx\" # keep me\napproval = \"auto\""),
            "{text}"
        );
        assert!(text.contains("approval = \"auto\" }"), "{text}");
        let missing = save_auto_approval(&path, "gone").unwrap_err();
        assert!(missing.contains("no [mcp_servers.gone] entry"), "{missing}");
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_server_needs_exactly_one_of_command_and_url() {
        let parse = |text: &str| toml::from_str::<ServerConfig>(text).unwrap();
        let dir = Path::new("/config");
        assert!(parse("command = 'npx'\nargs = ['-y', 'server']")
            .resolve("fs", dir)
            .is_ok());
        assert!(parse("url = 'https://example.com/mcp'")
            .resolve("remote", dir)
            .is_ok());
        let both = parse("command = 'a'\nurl = 'https://example.com'").resolve("x", dir);
        assert!(both.unwrap_err().contains("not both"));
        let neither = parse("enabled = false").resolve("x", dir);
        assert!(neither.unwrap_err().contains("set command"));
        let headers = parse("command = 'a'\nbearer_token_env_var = 'T'").resolve("x", dir);
        assert!(headers.unwrap_err().contains("need url"));
        let name = parse("command = 'a'").resolve("bad name", dir);
        assert!(name.unwrap_err().contains("letters, digits"));
        let oauth = |extra: &str| {
            parse(&format!("url = 'https://example.com/mcp'\n{extra}")).resolve("remote", dir)
        };
        assert!(
            oauth("approval = 'auto'\n[oauth]\nclient_id = 'app'\ncallback_port = 8765").is_ok()
        );
        assert!(oauth("[oauth]\ncallback_port = 8765").is_ok());
        let secret = oauth("[oauth]\nclient_secret_env_var = 'S'");
        assert!(secret.unwrap_err().contains("needs oauth.client_id"));
        let both = oauth("bearer_token_env_var = 'T'\n[oauth]\nclient_id = 'app'");
        assert!(both.unwrap_err().contains("not both"));
        let local = parse("command = 'a'\n[oauth]\nclient_id = 'app'").resolve("x", dir);
        assert!(local.unwrap_err().contains("oauth needs url"));
        assert!(toml::from_str::<ServerConfig>("command = 'a'\napproval = 'never'").is_err());
        let mut relative = parse("command = 'a'\ncwd = 'servers'");
        relative.resolve("x", dir).unwrap();
        assert_eq!(relative.cwd.unwrap(), dir.join("servers"));
    }
}
