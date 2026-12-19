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
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

pub(crate) const LOAD_TOOL_NAME: &str = "mcp_load";
pub(crate) const CALL_TOOL_NAME: &str = "mcp_call";

const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 30;
const DEFAULT_TOOL_TIMEOUT_SECS: u64 = 120;
const MAX_TOOL_NAME_BYTES: usize = 64;
const WAIT_POLL: Duration = Duration::from_millis(50);
const MAX_SHOWN_ARGUMENT_CHARS: usize = 160;
const MAX_CATALOG_DESC_CHARS: usize = 160;
const MAX_CATALOG_SAMPLE_TOOLS: usize = 6;
/// Saved images and audio older than this are deleted when a new one is saved.
const SAVED_FILE_LIFETIME: Duration = Duration::from_secs(7 * 24 * 60 * 60);

static CATALOG_LOCK: Mutex<()> = Mutex::new(());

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
    pub description: Option<String>,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    #[serde(default)]
    pub eager: bool,
    pub enabled_tools: Option<Vec<String>>,
    /// Explicit allowlist of remote tool names treated as read-only for this server,
    /// evaluated independently of `approval = "auto"`. When set, only listed tools
    /// count as read-only (overriding remote `readOnlyHint` annotations).
    #[serde(default)]
    pub read_only_tools: Option<Vec<String>>,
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
        if let Some(read_only_tools) = &self.read_only_tools {
            if read_only_tools.iter().any(|tool| tool.trim().is_empty()) {
                return Err(invalid("read_only_tools entries must be non-empty"));
            }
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

#[derive(Debug)]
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
    /// Stable short summary shown to the model in `mcp_load` for this session.
    catalog_description: String,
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
    Idle,
    Connecting,
    Ready {
        tools: Vec<Tool>,
        hidden: usize,
        instructions: Option<String>,
    },
    NeedsLogin,
    Failed(String),
}

pub(crate) enum Status {
    Disabled,
    Idle,
    Connecting,
    Ready,
    NeedsLogin,
    Failed(String),
}

pub(crate) struct Report {
    pub name: String,
    pub config: ServerConfig,
    pub description: String,
    pub status: Status,
    /// What the server calls each offered tool, and its description.
    pub tools: Vec<(String, String)>,
    /// Tools left out by `enabled_tools`.
    pub hidden: usize,
    /// Bytes of the tool definitions if injected into requests.
    pub definition_bytes: usize,
}

pub(crate) enum LoadOutcome {
    Unknown {
        available: Vec<String>,
    },
    Disabled,
    Ready {
        tools: Vec<Tool>,
        hidden: usize,
        instructions: Option<String>,
        eager: bool,
    },
    NeedsLogin,
    Failed(String),
}

pub(crate) enum UnloadOutcome {
    Unknown,
    Disabled,
    Unloaded { was_active: bool },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CatalogStore {
    #[serde(default)]
    servers: BTreeMap<String, CatalogEntry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CatalogEntry {
    #[serde(default)]
    target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    sample_tools: Vec<String>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn catalog_path() -> Option<PathBuf> {
    crate::local_env::credentials_path()
        .ok()
        .map(|path| path.with_file_name("mcp-catalog.json"))
}

fn load_catalog() -> CatalogStore {
    let Some(path) = catalog_path() else {
        return CatalogStore::default();
    };
    let Ok(Some(text)) = config_store::read_regular(&path) else {
        return CatalogStore::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn save_catalog_entry(name: &str, entry: CatalogEntry) {
    let _guard = lock(&CATALOG_LOCK);
    let Some(path) = catalog_path() else {
        return;
    };
    let original = config_store::read_regular(&path).ok().flatten();
    let mut store = original
        .as_deref()
        .and_then(|text| serde_json::from_str::<CatalogStore>(text).ok())
        .unwrap_or_default();
    store.servers.insert(name.to_owned(), entry);
    if let Ok(mut text) = serde_json::to_string_pretty(&store) {
        text.push('\n');
        let _ = config_store::write_atomic(&path, original.as_deref(), &text);
    }
}

pub(crate) fn forget_catalog_entry(name: &str) {
    let _guard = lock(&CATALOG_LOCK);
    let Some(path) = catalog_path() else {
        return;
    };
    let Ok(Some(original)) = config_store::read_regular(&path) else {
        return;
    };
    let Ok(mut store) = serde_json::from_str::<CatalogStore>(&original) else {
        return;
    };
    if store.servers.remove(name).is_none() {
        return;
    }
    if let Ok(mut text) = serde_json::to_string_pretty(&store) {
        text.push('\n');
        let _ = config_store::write_atomic(&path, Some(&original), &text);
    }
}

fn clip_single_line(raw: &str, max_chars: usize) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let mut out: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    out.push('…');
    out
}

fn derive_catalog_description(
    name: &str,
    config: &ServerConfig,
    cached: Option<&CatalogEntry>,
) -> String {
    if let Some(desc) = config
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return clip_single_line(desc, MAX_CATALOG_DESC_CHARS);
    }
    let target = config.target();
    if let Some(entry) = cached.filter(|entry| entry.target == target) {
        if let Some(instructions) = entry
            .instructions
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return clip_single_line(instructions, MAX_CATALOG_DESC_CHARS);
        }
        let title = entry
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case(name));
        let tools_preview = match (entry.tool_count, entry.sample_tools.is_empty()) {
            (Some(count), false) if count > 0 => {
                let noun = if count == 1 { "tool" } else { "tools" };
                let joined = entry.sample_tools.join(", ");
                if count > entry.sample_tools.len() {
                    Some(format!("{count} {noun}: {joined}, …"))
                } else {
                    Some(format!("{count} {noun}: {joined}"))
                }
            }
            (Some(0), _) => Some("0 tools".to_owned()),
            _ => None,
        };
        match (title, tools_preview) {
            (Some(t), Some(p)) => {
                return clip_single_line(&format!("{t} · {p}"), MAX_CATALOG_DESC_CHARS)
            }
            (Some(t), None) => return clip_single_line(t, MAX_CATALOG_DESC_CHARS),
            (None, Some(p)) => return clip_single_line(&p, MAX_CATALOG_DESC_CHARS),
            (None, None) => {}
        }
    }
    "on-demand MCP server (call mcp_load to inspect tools)".to_owned()
}

impl Mcp {
    /// Start MCP servers for a chat or run. Only `eager = true` servers connect
    /// at startup; all other enabled servers stay idle until loaded on demand.
    /// With `config`, "always allow" saves itself to that file.
    pub(crate) fn start(configs: &BTreeMap<String, ServerConfig>, config: Option<&Path>) -> Self {
        Self::new(configs, config, false)
    }

    /// Connect to every enabled server immediately (used by `turnq mcp list/get/add`).
    pub(crate) fn connect_all(
        configs: &BTreeMap<String, ServerConfig>,
        config: Option<&Path>,
    ) -> Self {
        Self::new(configs, config, true)
    }

    fn new(
        configs: &BTreeMap<String, ServerConfig>,
        config: Option<&Path>,
        connect_lazy: bool,
    ) -> Self {
        let catalog = load_catalog();
        let servers: Vec<_> = configs
            .iter()
            .enumerate()
            .map(|(index, (name, config))| {
                let should_connect = config.enabled && (connect_lazy || config.eager);
                let initial = if !config.enabled {
                    State::Disabled
                } else if should_connect {
                    State::Connecting
                } else {
                    State::Idle
                };
                Arc::new(Server {
                    name: name.clone(),
                    index,
                    catalog_description: derive_catalog_description(
                        name,
                        config,
                        catalog.servers.get(name),
                    ),
                    config: config.clone(),
                    state: Mutex::new(initial),
                    changed: Condvar::new(),
                    client: Mutex::new(None),
                    reported: AtomicBool::new(false),
                    attempt: AtomicU64::new(0),
                    approved: Mutex::new(BTreeSet::new()),
                    auto: AtomicBool::new(config.approval == ApprovalMode::Auto),
                })
            })
            .collect();
        for server in servers
            .iter()
            .filter(|server| server.config.enabled && (connect_lazy || server.config.eager))
        {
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

    /// Names of enabled servers that use on-demand lazy loading.
    pub(crate) fn lazy_server_names(&self) -> Vec<String> {
        self.servers
            .iter()
            .filter(|server| server.config.enabled && !server.config.eager)
            .map(|server| server.name.clone())
            .collect()
    }

    /// Fixed tool definition for `mcp_load`, immutable for the lifetime of this session.
    pub(crate) fn load_tool_definition(&self) -> Option<Value> {
        let lazy: Vec<_> = self
            .servers
            .iter()
            .filter(|server| server.config.enabled && !server.config.eager)
            .collect();
        if lazy.is_empty() {
            return None;
        }
        let mut description = String::from(
            "Load an on-demand MCP server and inspect its available tools and parameter schemas before calling them with mcp_call. Only load a server when the user's request needs it.\nAvailable MCP servers:",
        );
        for server in &lazy {
            description.push_str(&format!(
                "\n- {}: {}",
                server.name, server.catalog_description
            ));
        }
        let names: Vec<_> = lazy.iter().map(|s| s.name.as_str()).collect();
        Some(json!({
            "type": "function",
            "function": {
                "name": LOAD_TOOL_NAME,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": {
                            "type": "string",
                            "enum": names,
                            "description": "Name of the configured MCP server to load."
                        },
                        "query": {
                            "type": "string",
                            "description": "Optional filter to match specific tool names or descriptions."
                        }
                    },
                    "required": ["server"]
                }
            }
        }))
    }

    /// Fixed tool definition for `mcp_call`, immutable for the lifetime of this session.
    pub(crate) fn call_tool_definition(&self) -> Option<Value> {
        let names = self.lazy_server_names();
        if names.is_empty() {
            return None;
        }
        Some(json!({
            "type": "function",
            "function": {
                "name": CALL_TOOL_NAME,
                "description": "Call a tool on an on-demand MCP server. Call mcp_load first if you do not yet know the server's tool names or argument schema.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": {
                            "type": "string",
                            "enum": names,
                            "description": "Name of the configured MCP server."
                        },
                        "tool": {
                            "type": "string",
                            "description": "Tool name reported by mcp_load."
                        },
                        "arguments": {
                            "type": "object",
                            "description": "JSON object of arguments matching the tool's parameter schema."
                        }
                    },
                    "required": ["server", "tool"]
                }
            }
        }))
    }

    /// True if `name` is configured and currently idle (not yet connected).
    pub(crate) fn is_server_idle(&self, name: &str) -> bool {
        self.servers
            .iter()
            .find(|server| server.name == name)
            .is_some_and(|server| matches!(*lock(&server.state), State::Idle))
    }

    /// Ensure `name` is connected and return its tools/status.
    pub(crate) fn load_server(
        &self,
        name: &str,
        cancel: &AtomicBool,
    ) -> Result<LoadOutcome, Cancelled> {
        let Some(server) = self.servers.iter().find(|server| server.name == name) else {
            let available = self
                .servers
                .iter()
                .filter(|server| server.config.enabled)
                .map(|server| server.name.clone())
                .collect();
            return Ok(LoadOutcome::Unknown { available });
        };
        if !server.config.enabled {
            return Ok(LoadOutcome::Disabled);
        }
        let need_spawn = {
            let mut state = lock(&server.state);
            match &*state {
                State::Idle | State::Failed(_) | State::NeedsLogin => {
                    server.reported.store(false, Ordering::Relaxed);
                    *state = State::Connecting;
                    true
                }
                _ => false,
            }
        };
        if need_spawn {
            Server::spawn_connect(server);
        }
        let mut state = lock(&server.state);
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
        Ok(match &*state {
            State::Ready {
                tools,
                hidden,
                instructions,
            } => LoadOutcome::Ready {
                tools: tools.clone(),
                hidden: *hidden,
                instructions: instructions.clone(),
                eager: server.config.eager,
            },
            State::NeedsLogin => LoadOutcome::NeedsLogin,
            State::Failed(message) => LoadOutcome::Failed(message.clone()),
            State::Disabled => LoadOutcome::Disabled,
            State::Idle | State::Connecting => {
                LoadOutcome::Failed("connection did not finish".into())
            }
        })
    }

    /// Disconnect one enabled server and return it to idle state.
    pub(crate) fn unload_server(&self, name: &str) -> UnloadOutcome {
        let Some(server) = self.servers.iter().find(|server| server.name == name) else {
            return UnloadOutcome::Unknown;
        };
        if !server.config.enabled {
            return UnloadOutcome::Disabled;
        }
        server.attempt.fetch_add(1, Ordering::Relaxed);
        lock(&server.client).take();
        server.reported.store(false, Ordering::Relaxed);
        let was_active = !matches!(*lock(&server.state), State::Idle | State::Disabled);
        server.set(State::Idle);
        UnloadOutcome::Unloaded { was_active }
    }

    /// Load `name` on demand and build the JSON payload returned to the model by `mcp_load`.
    pub(crate) fn inspect_server(
        &self,
        name: &str,
        query: Option<&str>,
        max_bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<Value, Cancelled> {
        let outcome = self.load_server(name, cancel)?;
        Ok(match outcome {
            LoadOutcome::Unknown { available } => json!({
                "error": if available.is_empty() {
                    format!("Unknown MCP server {name:?}. No MCP servers are enabled.")
                } else {
                    format!("Unknown MCP server {name:?}. Available servers: {}.", available.join(", "))
                }
            }),
            LoadOutcome::Disabled => json!({
                "error": format!("MCP server {name} is disabled in config.toml.")
            }),
            LoadOutcome::NeedsLogin => json!({
                "error": format!("MCP server {name} needs a sign-in: turnq mcp login {name}, or /mcp login {name} in the chat.")
            }),
            LoadOutcome::Failed(message) => json!({
                "error": format!("MCP server {name} is unavailable: {message}.")
            }),
            LoadOutcome::Ready {
                tools,
                instructions,
                eager,
                ..
            } => format_inspect_payload(
                name,
                instructions.as_deref(),
                &tools,
                query,
                max_bytes,
                eager,
            ),
        })
    }

    /// Ensure `server_name` is connected and look up `tool_name` (by remote name or prefixed model name).
    pub(crate) fn resolve_tool(
        &self,
        server_name: &str,
        tool_name: &str,
        cancel: &AtomicBool,
    ) -> Result<Result<Tool, String>, Cancelled> {
        let outcome = self.load_server(server_name, cancel)?;
        Ok(match outcome {
            LoadOutcome::Unknown { available } => Err(if available.is_empty() {
                format!("Unknown MCP server {server_name:?}. No MCP servers are enabled.")
            } else {
                format!(
                    "Unknown MCP server {server_name:?}. Available servers: {}.",
                    available.join(", ")
                )
            }),
            LoadOutcome::Disabled => {
                Err(format!("MCP server {server_name} is disabled in config.toml."))
            }
            LoadOutcome::NeedsLogin => Err(format!(
                "MCP server {server_name} needs a sign-in: turnq mcp login {server_name}, or /mcp login {server_name} in the chat."
            )),
            LoadOutcome::Failed(message) => {
                Err(format!("MCP server {server_name} is unavailable: {message}."))
            }
            LoadOutcome::Ready { tools, .. } => {
                if let Some(found) = tools
                    .iter()
                    .find(|tool| tool.remote == tool_name || tool.name == tool_name)
                {
                    Ok(found.clone())
                } else {
                    let available: Vec<_> = tools.iter().map(|t| t.remote.as_str()).collect();
                    Err(if available.is_empty() {
                        format!("MCP server {server_name} offers no tools.")
                    } else {
                        format!(
                            "MCP server {server_name} has no tool {tool_name:?}. Available tools: {}.",
                            available.join(", ")
                        )
                    })
                }
            }
        })
    }

    /// The tools of eager (`eager = true`) servers. With `wait`, first wait for
    /// eager servers still connecting, unless `wait` is set to cancel.
    pub(crate) fn tools(&self, wait: Option<&AtomicBool>) -> Result<Vec<Tool>, Cancelled> {
        let mut tools = Vec::new();
        for server in self.servers.iter().filter(|server| server.config.eager) {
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
        for server in self.servers.iter() {
            let mut state = lock(&server.state);
            while matches!(*state, State::Connecting) {
                state = server
                    .changed
                    .wait_timeout(state, WAIT_POLL)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }

    /// True ONLY when `tool` is explicitly read-only, completely independent of
    /// `approval = "auto"`, per-chat approvals, or YOLO/Goal auto-approval.
    ///
    /// When `[mcp_servers.<name>]` defines `read_only_tools`, that explicit allowlist
    /// is authoritative (fail-closed: unlisted tools are treated as mutating even if
    /// the remote server sets `readOnlyHint = true`). Otherwise falls back to the
    /// server's non-destructive `readOnlyHint = true` annotation.
    pub(crate) fn is_tool_read_only(&self, tool: &Tool) -> bool {
        let server = &self.servers[tool.server];
        server.is_remote_tool_read_only(&tool.remote, tool.read_only)
    }

    /// Guard for read-only, batch, and automated MCP execution paths.
    /// Rejects any mutating/write tool regardless of `approval = "auto"` or
    /// per-chat approvals.
    pub(crate) fn check_read_only_allowed(&self, tool: &Tool) -> Result<(), String> {
        if self.is_tool_read_only(tool) {
            return Ok(());
        }
        let server = &self.servers[tool.server];
        Err(format!(
            "Blocked mutating MCP tool {} on server {} in read-only/automated mode. \
             approval = \"auto\" does not authorize write tools here; add read-only tools to \
             [mcp_servers.{}].read_only_tools (or mark the tool readOnlyHint = true when no allowlist is set).",
            tool.remote, server.name, server.name
        ))
    }

    /// Approval check aware of read-only/automated execution mode.
    /// In `read_only_mode`, mutating tools return `Err(...)` even when `approval = "auto"`
    /// is enabled on the server.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn approval_for_mode(
        &self,
        tool: &Tool,
        arguments: &Value,
        read_only_mode: bool,
    ) -> Result<Option<ApprovalRequest>, String> {
        if read_only_mode {
            self.check_read_only_allowed(tool)?;
            return Ok(None);
        }
        Ok(self.approval(tool, arguments))
    }

    /// What to ask the user before calling `tool`, or `None` when no approval is needed.
    pub(crate) fn approval(&self, tool: &Tool, arguments: &Value) -> Option<ApprovalRequest> {
        let server = &self.servers[tool.server];
        if server.auto.load(Ordering::Relaxed)
            || self.is_tool_read_only(tool)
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
            custom_question: None,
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

    #[cfg(test)]
    pub(crate) fn for_test_server(
        name: &str,
        config: ServerConfig,
        listed_tools: Vec<(&str, bool)>,
    ) -> (Self, Vec<Tool>) {
        let auto = config.approval == ApprovalMode::Auto;
        let server = Arc::new(Server {
            name: name.to_owned(),
            index: 0,
            config,
            catalog_description: String::new(),
            state: Mutex::new(State::Idle),
            changed: Condvar::new(),
            client: Mutex::new(None),
            reported: AtomicBool::new(true),
            attempt: AtomicU64::new(0),
            approved: Mutex::new(BTreeSet::new()),
            auto: AtomicBool::new(auto),
        });
        let remote_tools: Vec<RemoteTool> = listed_tools
            .into_iter()
            .map(|(remote, read_only)| RemoteTool {
                name: remote.to_owned(),
                description: format!("Test tool {remote}"),
                input_schema: json!({"type": "object", "properties": {}}),
                read_only,
            })
            .collect();
        let (tools, hidden) = server.offer(remote_tools);
        *lock(&server.state) = State::Ready {
            tools: tools.clone(),
            hidden,
            instructions: None,
        };
        let mcp = Self {
            servers: Arc::new(vec![server]),
            config: None,
            notices: Arc::new(Mutex::new(Vec::new())),
        };
        (mcp, tools)
    }

    pub(crate) fn call_in_mode(
        &self,
        tool: &Tool,
        arguments: Value,
        max_output_bytes: usize,
        read_only_mode: bool,
        cancel: &AtomicBool,
    ) -> Result<(Value, Vec<crate::images::ToolImage>), Cancelled> {
        if read_only_mode {
            if let Err(message) = self.check_read_only_allowed(tool) {
                return Ok((json!({"error": message}), Vec::new()));
            }
        }
        self.call(tool, arguments, max_output_bytes, cancel)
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
                    State::Idle => (Status::Idle, &[][..], 0),
                    State::Connecting => (Status::Connecting, &[][..], 0),
                    State::Ready { tools, hidden, .. } => (Status::Ready, &tools[..], *hidden),
                    State::NeedsLogin => (Status::NeedsLogin, &[][..], 0),
                    State::Failed(message) => (Status::Failed(message.clone()), &[][..], 0),
                };
                Report {
                    name: server.name.clone(),
                    config: server.config.clone(),
                    description: server.catalog_description.clone(),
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
            let mode = if report.config.eager {
                "eager"
            } else {
                "on demand"
            };
            match &report.status {
                Status::Ready => {
                    let state_label = if report.config.eager {
                        "eager"
                    } else {
                        "loaded"
                    };
                    lines.push(format!(
                        "✓ {} · {kind} · {state_label} · {} · {}",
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
                Status::Idle => {
                    lines.push(format!(
                        "○ {} · {kind} · {mode} · {}",
                        report.name, report.description
                    ));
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
        lines.push(
            "/mcp load NAME connects now, /mcp unload NAME disconnects, turnq mcp get NAME shows details."
                .into(),
        );
        lines.join("\n")
    }
}

fn format_inspect_payload(
    name: &str,
    instructions: Option<&str>,
    tools: &[Tool],
    query: Option<&str>,
    max_bytes: usize,
    eager: bool,
) -> Value {
    let total = tools.len();
    let trimmed_query = query.map(str::trim).filter(|q| !q.is_empty());
    let matched: Vec<&Tool> = match trimmed_query {
        None => tools.iter().collect(),
        Some(q) => {
            let tokens: Vec<String> = q
                .split_whitespace()
                .map(|t| t.to_ascii_lowercase())
                .collect();
            let all_match: Vec<_> = tools
                .iter()
                .filter(|tool| {
                    let haystack = format!(
                        "{} {}",
                        tool.remote.to_ascii_lowercase(),
                        tool.definition["function"]["description"]
                            .as_str()
                            .unwrap_or_default()
                            .to_ascii_lowercase()
                    );
                    tokens.iter().all(|tok| haystack.contains(tok))
                })
                .collect();
            if !all_match.is_empty() || tokens.len() <= 1 {
                all_match
            } else {
                tools
                    .iter()
                    .filter(|tool| {
                        let haystack = format!(
                            "{} {}",
                            tool.remote.to_ascii_lowercase(),
                            tool.definition["function"]["description"]
                                .as_str()
                                .unwrap_or_default()
                                .to_ascii_lowercase()
                        );
                        tokens.iter().any(|tok| haystack.contains(tok))
                    })
                    .collect()
            }
        }
    };

    let full_entry = |tool: &Tool| {
        json!({
            "name": tool.remote,
            "description": tool.definition["function"]["description"].as_str().unwrap_or_default(),
            "read_only": tool.read_only,
            "parameters": tool.definition["function"]["parameters"],
        })
    };
    let build = |entries: Vec<Value>, truncated: bool, hint: Option<&str>| {
        let mut obj = serde_json::Map::new();
        obj.insert("server".into(), json!(name));
        if let Some(instr) = instructions.filter(|s| !s.is_empty()) {
            obj.insert("instructions".into(), json!(instr));
        }
        obj.insert("tool_count".into(), json!(total));
        if trimmed_query.is_some() {
            obj.insert("matched_count".into(), json!(matched.len()));
        }
        if eager {
            obj.insert(
                "note".into(),
                json!(format!(
                    "This server is eager; its tools are also directly available as mcp__{name}__<tool>."
                )),
            );
        }
        if truncated {
            obj.insert("truncated".into(), json!(true));
        }
        if let Some(h) = hint {
            obj.insert("hint".into(), json!(h));
        }
        obj.insert("tools".into(), Value::Array(entries));
        Value::Object(obj)
    };

    let full_entries: Vec<Value> = matched.iter().map(|t| full_entry(t)).collect();
    let full_payload = build(full_entries, false, None);
    if full_payload.to_string().len() <= max_bytes {
        return full_payload;
    }

    // Too large for one response without a filter: return a compact directory
    // of every tool (name + short description, no full parameter schemas) so the
    // model can narrow with `query` without broken truncated JSON.
    if trimmed_query.is_none() {
        let compact_hint =
            "Parameter schemas were omitted because this server has many tools. Call mcp_load with query to inspect the full parameter schema for the specific tools you need.";
        let mut compact_entries = Vec::with_capacity(matched.len());
        for tool in &matched {
            let desc = clip_single_line(
                tool.definition["function"]["description"]
                    .as_str()
                    .unwrap_or_default(),
                100,
            );
            compact_entries.push(json!({
                "name": tool.remote,
                "description": desc,
                "read_only": tool.read_only,
            }));
        }
        let compact = build(compact_entries.clone(), true, Some(compact_hint));
        if compact.to_string().len() <= max_bytes {
            return compact;
        }
        // Still over budget: trim directory cleanly to fit.
        let mut kept = Vec::new();
        for entry in compact_entries {
            kept.push(entry);
            if build(kept.clone(), true, Some(compact_hint))
                .to_string()
                .len()
                > max_bytes
            {
                kept.pop();
                break;
            }
        }
        return build(kept, true, Some(compact_hint));
    }

    // Filtered query still exceeded max_bytes: include as many complete tool
    // schemas as fit inside the budget.
    let hint =
        "Some matching tools were omitted to stay within the output limit. Use a narrower query.";
    let mut kept = Vec::new();
    for tool in &matched {
        kept.push(full_entry(tool));
        if build(kept.clone(), true, Some(hint)).to_string().len() > max_bytes {
            kept.pop();
            break;
        }
    }
    build(kept, true, Some(hint))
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
                let info = client.server_info().clone();
                let (tools, hidden) = self.offer(listed);
                let sample_tools = tools
                    .iter()
                    .take(MAX_CATALOG_SAMPLE_TOOLS)
                    .map(|tool| tool.remote.clone())
                    .collect();
                save_catalog_entry(
                    &self.name,
                    CatalogEntry {
                        target: self.config.target(),
                        title: info.title,
                        instructions: info.instructions.clone(),
                        tool_count: Some(tools.len()),
                        sample_tools,
                    },
                );
                *slot = Some(client);
                State::Ready {
                    tools,
                    hidden,
                    instructions: info.instructions,
                }
            }
            Err(ClientError::NeedsLogin) => State::NeedsLogin,
            Err(ClientError::Failed(message)) => State::Failed(message),
            Err(ClientError::Cancelled) => State::Failed("cancelled".into()),
        };
        self.set(state);
        drop(slot);
    }

    fn is_remote_tool_read_only(&self, remote_name: &str, remote_read_only_hint: bool) -> bool {
        match &self.config.read_only_tools {
            Some(allowlist) => allowlist.iter().any(|name| name == remote_name),
            None => remote_read_only_hint,
        }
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
                let read_only = self.is_remote_tool_read_only(&tool.name, tool.read_only);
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
                    read_only,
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
    crate::local_env::credentials_path()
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
        let lazy = parse("command = 'a'\ndescription = 'Docs server'");
        assert!(!lazy.eager);
        assert_eq!(lazy.description.as_deref(), Some("Docs server"));
        let eager = parse("command = 'a'\neager = true");
        assert!(eager.eager);
    }

    #[test]
    fn catalog_description_prefers_config_then_matching_cache() {
        let mut config: ServerConfig = toml::from_str("command = 'srv'\nargs = ['--a']").unwrap();
        let entry = CatalogEntry {
            target: config.target(),
            title: Some("Widget Server".into()),
            instructions: Some("Manage widgets\nand gizmos.".into()),
            tool_count: Some(3),
            sample_tools: vec!["list".into(), "get".into(), "create".into()],
        };
        assert_eq!(
            derive_catalog_description("widgets", &config, Some(&entry)),
            "Manage widgets and gizmos."
        );
        let no_instructions = CatalogEntry {
            instructions: None,
            ..entry.clone()
        };
        assert_eq!(
            derive_catalog_description("widgets", &config, Some(&no_instructions)),
            "Widget Server · 3 tools: list, get, create"
        );
        // Changing the command invalidates the cached description.
        config.args.push("--b".into());
        assert!(derive_catalog_description("widgets", &config, Some(&entry)).contains("mcp_load"));
        // Explicit description in config.toml always wins.
        config.description = Some("My custom widget helper".into());
        assert_eq!(
            derive_catalog_description("widgets", &config, Some(&entry)),
            "My custom widget helper"
        );
    }

    #[test]
    fn inspect_payload_filters_and_compacts_large_tool_lists() {
        let make_tool = |remote: &str, desc: &str, schema_pad: usize| Tool {
            name: model_name("srv", remote),
            remote: remote.to_owned(),
            server: 0,
            read_only: remote.starts_with("get"),
            definition: json!({
                "type": "function",
                "function": {
                    "name": model_name("srv", remote),
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "input": {"type": "string", "description": "x".repeat(schema_pad)}
                        }
                    }
                }
            }),
        };
        let tools = vec![
            make_tool("get_issue", "Fetch a GitHub issue", 300),
            make_tool("create_pull_request", "Open a new pull request", 300),
            make_tool("list_repos", "List repositories", 300),
        ];

        // Small budget without query falls back to a valid compact directory without parameters.
        let compact = format_inspect_payload("github", Some("GH tools"), &tools, None, 600, false);
        assert_eq!(compact["truncated"], true);
        assert_eq!(compact["tool_count"], 3);
        let listed = compact["tools"].as_array().unwrap();
        assert_eq!(listed.len(), 3);
        assert!(listed[0].get("parameters").is_none());
        assert!(compact.to_string().len() <= 600);

        // Query narrows to matching tools with full parameter schemas intact.
        let filtered = format_inspect_payload(
            "github",
            Some("GH tools"),
            &tools,
            Some("pull request"),
            4096,
            false,
        );
        assert!(filtered.get("truncated").is_none());
        assert_eq!(filtered["matched_count"], 1);
        let matched = filtered["tools"].as_array().unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0]["name"], "create_pull_request");
        assert!(matched[0]["parameters"]["properties"]["input"].is_object());
    }

    #[test]
    fn lazy_start_leaves_non_eager_servers_idle_and_unload_resets_state() {
        let mut configs = BTreeMap::new();
        configs.insert(
            "docs".to_owned(),
            toml::from_str("command = 'turnq-no-such-binary'\ndescription = 'Docs'").unwrap(),
        );
        let mcp = Mcp::start(&configs, None);
        assert!(mcp.is_server_idle("docs"));
        assert!(mcp.tools(None).unwrap().is_empty());
        let load_def = mcp.load_tool_definition().unwrap();
        assert!(load_def["function"]["description"]
            .as_str()
            .unwrap()
            .contains("- docs: Docs"));
        assert_eq!(
            load_def["function"]["parameters"]["properties"]["server"]["enum"],
            json!(["docs"])
        );
        assert!(mcp.call_tool_definition().is_some());
        assert!(matches!(
            mcp.unload_server("docs"),
            UnloadOutcome::Unloaded { was_active: false }
        ));
        assert!(matches!(
            mcp.unload_server("missing"),
            UnloadOutcome::Unknown
        ));
    }

    #[test]
    fn read_only_tools_config_validates_non_empty_entries() {
        let dir = Path::new("/config");
        let valid: ServerConfig = toml::from_str(
            "command = 'srv'\napproval = 'auto'\nread_only_tools = ['get_issue', 'list_repos']",
        )
        .unwrap();
        assert!(valid.clone().resolve("gh", dir).is_ok());
        assert_eq!(
            valid.read_only_tools.as_deref(),
            Some(&["get_issue".to_owned(), "list_repos".to_owned()][..])
        );

        let mut invalid: ServerConfig =
            toml::from_str("command = 'srv'\nread_only_tools = ['get_issue', '   ']").unwrap();
        let err = invalid.resolve("gh", dir).unwrap_err();
        assert!(err.contains("read_only_tools"), "{err}");
    }

    #[test]
    fn auto_approved_server_still_blocks_write_tools_in_read_only_mode() {
        // Server has approval = "auto" and NO explicit read_only_tools allowlist.
        let cfg: ServerConfig = toml::from_str("command = 'srv'\napproval = 'auto'").unwrap();
        let (mcp, tools) = Mcp::for_test_server(
            "gh",
            cfg,
            vec![("get_issue", true), ("delete_issue", false)],
        );
        let get_issue = &tools[0];
        let delete_issue = &tools[1];

        // Even with per-chat approval + approval = "auto", write tools stay non-read-only.
        mcp.approve_for_chat(delete_issue);
        assert!(mcp.is_tool_read_only(get_issue));
        assert!(!mcp.is_tool_read_only(delete_issue));

        // Interactive mode honors approval = "auto" (no prompt).
        assert!(mcp.approval(delete_issue, &json!({})).is_none());
        assert!(mcp
            .approval_for_mode(delete_issue, &json!({}), false)
            .unwrap()
            .is_none());

        // Read-only / automated mode allows read-only tool and hard-blocks write tool.
        assert!(mcp.check_read_only_allowed(get_issue).is_ok());
        assert!(mcp
            .approval_for_mode(get_issue, &json!({}), true)
            .unwrap()
            .is_none());

        let err = mcp.check_read_only_allowed(delete_issue).unwrap_err();
        assert!(
            err.contains("Blocked mutating MCP tool delete_issue"),
            "{err}"
        );
        assert!(mcp
            .approval_for_mode(delete_issue, &json!({}), true)
            .is_err());

        // Defense-in-depth: call_in_mode(..., read_only_mode = true) also blocks before transport.
        let cancel = AtomicBool::new(false);
        let (payload, _) = mcp
            .call_in_mode(delete_issue, json!({}), 4096, true, &cancel)
            .unwrap();
        let call_err = payload["error"].as_str().unwrap_or("");
        assert!(
            call_err.contains("Blocked mutating MCP tool delete_issue"),
            "{payload}"
        );
    }

    #[test]
    fn explicit_read_only_allowlist_overrides_remote_hint_and_is_independent_of_auto() {
        // Server has approval = "auto" AND explicit read_only_tools allowlist.
        let cfg: ServerConfig =
            toml::from_str("command = 'srv'\napproval = 'auto'\nread_only_tools = ['get_issue']")
                .unwrap();
        // `spoofed_write` claims readOnlyHint = true remotely, but is NOT in read_only_tools.
        // `get_issue` has readOnlyHint = false remotely, but IS in read_only_tools.
        let (mcp, tools) = Mcp::for_test_server(
            "gh",
            cfg,
            vec![
                ("get_issue", false),
                ("spoofed_write", true),
                ("create_pr", false),
            ],
        );
        let get_issue = &tools[0];
        let spoofed_write = &tools[1];
        let create_pr = &tools[2];

        assert!(mcp.is_tool_read_only(get_issue));
        assert!(!mcp.is_tool_read_only(spoofed_write));
        assert!(!mcp.is_tool_read_only(create_pr));

        // Explicit allowlist passes in read-only mode; both unlisted tools are blocked
        // regardless of approval = "auto" or spoofed remote readOnlyHint = true.
        assert!(mcp.check_read_only_allowed(get_issue).is_ok());
        assert!(mcp.check_read_only_allowed(spoofed_write).is_err());
        assert!(mcp.check_read_only_allowed(create_pr).is_err());

        // Under approval = "prompt", spoofed_write still prompts because allowlist is authoritative.
        let prompt_cfg: ServerConfig =
            toml::from_str("command = 'srv'\napproval = 'prompt'\nread_only_tools = ['get_issue']")
                .unwrap();
        let (prompt_mcp, prompt_tools) = Mcp::for_test_server(
            "gh",
            prompt_cfg,
            vec![("get_issue", false), ("spoofed_write", true)],
        );
        assert!(prompt_mcp.approval(&prompt_tools[0], &json!({})).is_none());
        assert!(prompt_mcp.approval(&prompt_tools[1], &json!({})).is_some());
    }
}
