//! One MCP connection over stdio, streamable HTTP or the older HTTP with SSE,
//! driven by blocking calls.
use super::ServerConfig;
use crate::provider::sse::Sse;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const PROTOCOL: &str = "2025-06-18";
const PROTOCOLS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const POLL: Duration = Duration::from_millis(25);
const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_PAGES: usize = 32;
const MAX_TOOLS: usize = 512;
const STDERR_TAIL_BYTES: usize = 2048;
const SHUTDOWN_GRACE: Duration = Duration::from_millis(300);

#[derive(Debug)]
pub(crate) enum Error {
    Cancelled,
    /// The server wants an OAuth sign-in TurnQ does not have yet.
    NeedsLogin,
    Failed(String),
}

impl Error {
    fn failed(message: impl Into<String>) -> Self {
        Self::Failed(message.into())
    }
}

/// A tool as the server lists it.
#[derive(Clone, Debug)]
pub(crate) struct RemoteTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// The server says the tool changes nothing.
    pub read_only: bool,
}

/// Metadata returned by the server during `initialize`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ServerInfo {
    pub title: Option<String>,
    pub instructions: Option<String>,
}

pub(crate) struct Client {
    transport: Transport,
    next_id: u64,
    info: ServerInfo,
}

enum Transport {
    Stdio(StdioPipe),
    Http(Box<HttpSession>),
    Sse(Box<SseSession>),
}

impl Client {
    pub(crate) fn connect(
        name: &str,
        config: &ServerConfig,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self, Error> {
        let transport = match (&config.command, &config.url) {
            (Some(command), None) => Transport::Stdio(StdioPipe::spawn(command, config)?),
            (None, Some(url)) => Transport::Http(Box::new(HttpSession::new(name, url, config)?)),
            _ => return Err(Error::failed("set either command or url")),
        };
        let mut client = Self {
            transport,
            next_id: 1,
            info: ServerInfo::default(),
        };
        let initialized = match client.initialize(deadline, cancel) {
            // Servers from before streamable HTTP refuse the POST and take a GET for an event stream.
            Err(Error::Failed(message)) if client.refused_post() => {
                let Transport::Http(http) = &client.transport else {
                    return Err(Error::Failed(message));
                };
                client.transport = match SseSession::open(http, deadline, cancel) {
                    Ok(sse) => Transport::Sse(Box::new(sse)),
                    Err(Error::Failed(_)) => return Err(Error::Failed(message)),
                    Err(error) => return Err(error),
                };
                client.initialize(deadline, cancel)?
            }
            other => other?,
        };
        let version = initialized["protocolVersion"].as_str().unwrap_or_default();
        if !PROTOCOLS.contains(&version) {
            return Err(Error::failed(format!(
                "the server speaks MCP {version:?}, which TurnQ does not support"
            )));
        }
        client.info = ServerInfo {
            title: initialized["serverInfo"]["title"]
                .as_str()
                .or_else(|| initialized["serverInfo"]["name"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            instructions: initialized["instructions"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
        };
        if let Transport::Http(http) = &mut client.transport {
            http.protocol = Some(version.to_owned());
        }
        client.notify("notifications/initialized", deadline)?;
        Ok(client)
    }

    pub(crate) fn server_info(&self) -> &ServerInfo {
        &self.info
    }

    fn initialize(
        &mut self,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        self.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "turnq", "version": env!("CARGO_PKG_VERSION")}
            }),
            deadline,
            cancel,
        )
    }

    fn refused_post(&self) -> bool {
        matches!(&self.transport, Transport::Http(http) if matches!(http.refused, Some(400 | 404 | 405)))
    }

    pub(crate) fn list_tools(
        &mut self,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<RemoteTool>, Error> {
        let mut tools = Vec::new();
        let mut names = BTreeSet::new();
        let mut cursors = BTreeSet::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let params = match &cursor {
                Some(cursor) => json!({"cursor": cursor}),
                None => json!({}),
            };
            let page = self.request("tools/list", params, deadline, cancel)?;
            let listed = page["tools"]
                .as_array()
                .ok_or_else(|| Error::failed("tools/list returned no tool array"))?;
            for tool in listed {
                let Some(name) = tool["name"].as_str().filter(|name| !name.is_empty()) else {
                    return Err(Error::failed("tools/list returned a tool without a name"));
                };
                if !names.insert(name.to_owned()) {
                    continue;
                }
                let mut input_schema = tool["inputSchema"].clone();
                if !input_schema.is_object() {
                    input_schema = json!({"type": "object", "properties": {}});
                }
                let read_only = tool["annotations"]["readOnlyHint"].as_bool() == Some(true)
                    && tool["annotations"]["destructiveHint"].as_bool() != Some(true);
                tools.push(RemoteTool {
                    name: name.to_owned(),
                    description: tool["description"].as_str().unwrap_or_default().to_owned(),
                    input_schema,
                    read_only,
                });
                if tools.len() > MAX_TOOLS {
                    return Err(Error::failed(format!(
                        "the server lists more than {MAX_TOOLS} tools"
                    )));
                }
            }
            match page["nextCursor"].as_str() {
                Some(next) if !next.is_empty() => {
                    if !cursors.insert(next.to_owned()) {
                        return Err(Error::failed("tools/list repeated a page cursor"));
                    }
                    cursor = Some(next.to_owned());
                }
                _ => return Ok(tools),
            }
        }
        Err(Error::failed(format!(
            "tools/list ran past {MAX_PAGES} pages"
        )))
    }

    pub(crate) fn call_tool(
        &mut self,
        name: &str,
        arguments: Value,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> Result<Value, Error> {
        self.request(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
            deadline,
            Some(cancel),
        )
    }

    /// False once a stdio server has exited.
    pub(crate) fn is_alive(&mut self) -> bool {
        match &mut self.transport {
            Transport::Stdio(pipe) => matches!(pipe.child.try_wait(), Ok(None)),
            Transport::Http(_) => true,
            Transport::Sse(sse) => !sse.closed.load(Ordering::Relaxed),
        }
    }

    fn request(
        &mut self,
        method: &str,
        params: Value,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        let id = self.next_id;
        self.next_id += 1;
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let outcome = match &mut self.transport {
            Transport::Stdio(pipe) => pipe.request(id, &message, deadline, cancel),
            Transport::Http(http) => http.request(id, &message, deadline, cancel),
            Transport::Sse(sse) => sse.request(id, &message, deadline, cancel),
        };
        let timed_out = Instant::now() >= deadline;
        let outcome = match outcome {
            Err(Error::Failed(_)) if timed_out => Err(Error::failed(format!("{method} timed out"))),
            other => other,
        };
        if method != "initialize" && (timed_out || matches!(outcome, Err(Error::Cancelled))) {
            let _ = self.notify_with(
                "notifications/cancelled",
                json!({"requestId": id, "reason": "TurnQ stopped waiting"}),
                Instant::now() + Duration::from_secs(1),
            );
        }
        let response = outcome?;
        if let Some(error) = response.get("error") {
            let text = error["message"].as_str().unwrap_or("unknown error");
            return Err(Error::failed(format!("{method} failed: {text}")));
        }
        Ok(response.get("result").cloned().unwrap_or(Value::Null))
    }

    fn notify(&mut self, method: &str, deadline: Instant) -> Result<(), Error> {
        self.notify_with(method, Value::Null, deadline)
    }

    fn notify_with(&mut self, method: &str, params: Value, deadline: Instant) -> Result<(), Error> {
        let mut message = json!({"jsonrpc": "2.0", "method": method});
        if !params.is_null() {
            message["params"] = params;
        }
        match &mut self.transport {
            Transport::Stdio(pipe) => pipe.send(&message),
            Transport::Http(http) => http.notify(&message, deadline),
            Transport::Sse(sse) => sse.post(&message, deadline, None),
        }
    }
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed))
}

/// A server's reply to a request it sent us. TurnQ answers ping and declines the rest.
fn answer_server_request(message: &Value) -> Option<Value> {
    let id = message.get("id")?;
    let method = message.get("method")?.as_str()?;
    Some(if method == "ping" {
        json!({"jsonrpc": "2.0", "id": id, "result": {}})
    } else {
        json!({"jsonrpc": "2.0", "id": id,
            "error": {"code": -32601, "message": "TurnQ does not support this request"}})
    })
}

/// `program.cmd` or `program.bat` on PATH, for a command given without an extension.
#[cfg(windows)]
fn batch_launcher(program: &str) -> Option<std::path::PathBuf> {
    if std::path::Path::new(program).extension().is_some() {
        return None;
    }
    let search = std::env::var_os("PATH")?;
    std::env::split_paths(&search).find_map(|dir| {
        ["cmd", "bat"]
            .into_iter()
            .map(|extension| dir.join(format!("{program}.{extension}")))
            .find(|script| script.is_file())
    })
}

struct StdioPipe {
    child: Child,
    stdin: Option<ChildStdin>,
    messages: Receiver<Value>,
    stderr: Arc<Mutex<String>>,
}

impl StdioPipe {
    fn spawn(program: &str, config: &ServerConfig) -> Result<Self, Error> {
        let build = |program: &std::ffi::OsStr, args: &[String]| {
            let mut command = Command::new(program);
            command
                .args(args)
                .envs(&config.env)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if let Some(cwd) = &config.cwd {
                command.current_dir(cwd);
            }
            command
        };
        let spawned = build(program.as_ref(), &config.args).spawn();
        // npx and other launchers are .cmd scripts on Windows. Started by their
        // full path, the standard library quotes their arguments for cmd.exe,
        // which a plain `cmd /C npx ...` would split at `&` or `|`.
        #[cfg(windows)]
        let spawned = match spawned {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match batch_launcher(program) {
                    Some(script) => build(script.as_os_str(), &config.args).spawn(),
                    None => Err(error),
                }
            }
            other => other,
        };
        let mut child = spawned.map_err(|error| {
            Error::failed(if error.kind() == std::io::ErrorKind::NotFound {
                format!("command {program:?} was not found")
            } else {
                format!("cannot start {program:?} ({error})")
            })
        })?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr_pipe = child.stderr.take().expect("piped stderr");
        let (sender, messages) = mpsc::channel();
        let spawn_reader = thread::Builder::new()
            .name("turnq-mcp-read".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = Vec::new();
                loop {
                    line.clear();
                    match (&mut reader)
                        .take(MAX_LINE_BYTES as u64)
                        .read_until(b'\n', &mut line)
                    {
                        Ok(0) | Err(_) => return,
                        Ok(_) => {}
                    }
                    // Servers may log to stdout before they speak JSON-RPC.
                    let Ok(message) = serde_json::from_slice::<Value>(&line) else {
                        if line.last() != Some(&b'\n') && line.len() >= MAX_LINE_BYTES {
                            return;
                        }
                        continue;
                    };
                    if sender.send(message).is_err() {
                        return;
                    }
                }
            });
        let stderr = Arc::new(Mutex::new(String::new()));
        let tail = Arc::clone(&stderr);
        let spawn_stderr = thread::Builder::new()
            .name("turnq-mcp-stderr".into())
            .spawn(move || {
                let mut reader = BufReader::new(stderr_pipe);
                let mut chunk = [0; 1024];
                while let Ok(read) = reader.read(&mut chunk) {
                    if read == 0 {
                        return;
                    }
                    if let Ok(mut tail) = tail.lock() {
                        tail.push_str(&String::from_utf8_lossy(&chunk[..read]));
                        if tail.len() > STDERR_TAIL_BYTES {
                            let mut cut = tail.len() - STDERR_TAIL_BYTES;
                            while !tail.is_char_boundary(cut) {
                                cut += 1;
                            }
                            tail.drain(..cut);
                        }
                    }
                }
            });
        if spawn_reader.is_err() || spawn_stderr.is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::failed("cannot start the MCP reader threads"));
        }
        Ok(Self {
            child,
            stdin,
            messages,
            stderr,
        })
    }

    fn send(&mut self, message: &Value) -> Result<(), Error> {
        let mut line = message.to_string();
        line.push('\n');
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(Error::failed("the server's stdin is closed"));
        };
        let written = stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.flush());
        written.map_err(|_| self.exited())
    }

    fn request(
        &mut self,
        id: u64,
        message: &Value,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        self.send(message)?;
        loop {
            if cancelled(cancel) {
                return Err(Error::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::failed("no reply"));
            }
            match self.messages.recv_timeout(remaining.min(POLL)) {
                Ok(message) => {
                    if message.get("method").is_some() {
                        if let Some(reply) = answer_server_request(&message) {
                            self.send(&reply)?;
                        }
                    } else if message["id"].as_u64() == Some(id) {
                        return Ok(message);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err(self.exited()),
            }
        }
    }

    /// Why the server stopped answering, with the end of what it wrote to stderr.
    fn exited(&mut self) -> Error {
        let deadline = Instant::now() + Duration::from_millis(200);
        let status = loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                _ => break None,
            }
        };
        let mut message = match status {
            Some(status) => format!("the server exited ({status})"),
            None => "the server closed its output".to_owned(),
        };
        let tail = self
            .stderr
            .lock()
            .map(|tail| tail.trim().lines().last().unwrap_or_default().to_owned())
            .unwrap_or_default();
        if !tail.is_empty() {
            message.push_str(": ");
            message.push_str(&tail);
        }
        Error::failed(message)
    }
}

impl Drop for StdioPipe {
    fn drop(&mut self) {
        // Closing stdin asks a stdio server to exit.
        self.stdin.take();
        let deadline = Instant::now() + SHUTDOWN_GRACE;
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct HttpSession {
    runtime: tokio::runtime::Runtime,
    client: reqwest::Client,
    url: reqwest::Url,
    headers: reqwest::header::HeaderMap,
    session: Option<String>,
    protocol: Option<String>,
    /// Signs in with OAuth, rather than with a token from the environment.
    oauth: bool,
    /// The HTTP status of the last request the server did not accept.
    refused: Option<u16>,
}

impl HttpSession {
    fn new(name: &str, url: &str, config: &ServerConfig) -> Result<Self, Error> {
        use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION};
        let url = reqwest::Url::parse(url).map_err(|_| Error::failed("the url is invalid"))?;
        let mut headers = HeaderMap::new();
        for (name, value) in &config.http_headers {
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| Error::failed(format!("header name {name:?} is invalid")))?;
            let value = HeaderValue::from_str(value)
                .map_err(|_| Error::failed(format!("the value of header {name} is invalid")))?;
            headers.insert(name, value);
        }
        if let Some(variable) = &config.bearer_token_env_var {
            let token = env::var(variable)
                .ok()
                .filter(|token| !token.is_empty())
                .ok_or_else(|| Error::failed(format!("set {variable} to the server's token")))?;
            let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                .map_err(|_| Error::failed(format!("{variable} holds an invalid token")))?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }
        let oauth = config.bearer_token_env_var.is_none() && !headers.contains_key(AUTHORIZATION);
        if oauth {
            if let Some(token) = super::oauth::token(name, url.as_str()) {
                let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                    .map_err(|_| Error::failed("the saved sign-in is invalid"))?;
                value.set_sensitive(true);
                headers.insert(AUTHORIZATION, value);
            }
        }
        let (runtime, client) = http_parts()?;
        Ok(Self {
            runtime,
            client,
            url,
            headers,
            session: None,
            protocol: None,
            oauth,
            refused: None,
        })
    }

    fn post(&self, message: &Value) -> reqwest::RequestBuilder {
        let mut request = self
            .client
            .post(self.url.clone())
            .headers(self.headers.clone())
            .header("accept", "application/json, text/event-stream")
            .json(message);
        if let Some(session) = &self.session {
            request = request.header("mcp-session-id", session);
        }
        if let Some(protocol) = &self.protocol {
            request = request.header("mcp-protocol-version", protocol);
        }
        request
    }

    fn notify(&mut self, message: &Value, deadline: Instant) -> Result<(), Error> {
        let request = self.post(message);
        let oauth = self.oauth;
        let send = async {
            let response = request.send().await.map_err(transport_error)?;
            check_status(&response, oauth)?;
            Ok(())
        };
        block_on(&self.runtime, send, deadline, None)
    }

    fn request(
        &mut self,
        id: u64,
        message: &Value,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        let request = self.post(message);
        let oauth = self.oauth;
        let mut status = None;
        let exchange = async {
            let mut response = request.send().await.map_err(transport_error)?;
            status = Some(response.status().as_u16());
            check_status(&response, oauth)?;
            let session = response
                .headers()
                .get("mcp-session-id")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let streamed = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|kind| kind.starts_with("text/event-stream"));
            let reply = if streamed {
                let mut parser = Sse::default();
                let mut found = None;
                while found.is_none() {
                    let Some(bytes) = response.chunk().await.map_err(transport_error)? else {
                        break;
                    };
                    parser
                        .push(&bytes, |data| {
                            found = serde_json::from_slice::<Value>(data)
                                .ok()
                                .and_then(|value| matching(value, id));
                            Ok(found.is_some())
                        })
                        .map_err(|error| Error::failed(error.message))?;
                }
                found
            } else {
                let body = response.bytes().await.map_err(transport_error)?;
                serde_json::from_slice::<Value>(&body)
                    .ok()
                    .and_then(|value| matching(value, id))
            };
            let reply = reply.ok_or_else(|| Error::failed("the server sent no reply"))?;
            Ok((reply, session))
        };
        let outcome = block_on(&self.runtime, exchange, deadline, cancel);
        self.refused = status.filter(|status| !(200..300).contains(status));
        let (reply, session) = outcome?;
        if session.is_some() {
            self.session = session;
        }
        Ok(reply)
    }
}

fn block_on<T>(
    runtime: &tokio::runtime::Runtime,
    task: impl std::future::Future<Output = Result<T, Error>>,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> Result<T, Error> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    runtime.block_on(async {
        tokio::select! {
            biased;
            () = async {
                while !cancelled(cancel) {
                    tokio::time::sleep(POLL).await;
                }
            } => Err(Error::Cancelled),
            result = tokio::time::timeout(remaining, task) => {
                result.unwrap_or_else(|_| Err(Error::failed("no reply")))
            }
        }
    })
}

fn http_parts() -> Result<(tokio::runtime::Runtime, reqwest::Client), Error> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| Error::failed("cannot start the HTTP runtime"))?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(|_| Error::failed("cannot configure the HTTP client"))?;
    Ok((runtime, client))
}

enum Incoming {
    /// Where to POST messages, as the first event of the stream names it.
    Endpoint(String),
    Message(Value),
}

/// The HTTP with SSE transport of MCP 2024-11-05: replies arrive on a
/// long-lived event stream, and requests are POSTed to the endpoint it names.
struct SseSession {
    runtime: tokio::runtime::Runtime,
    client: reqwest::Client,
    endpoint: reqwest::Url,
    headers: reqwest::header::HeaderMap,
    oauth: bool,
    messages: Receiver<Result<Incoming, Error>>,
    stop: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
}

impl SseSession {
    fn open(
        http: &HttpSession,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self, Error> {
        let (runtime, client) = http_parts()?;
        let (sender, messages) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let closed = Arc::new(AtomicBool::new(false));
        let reader = EventReader {
            url: http.url.clone(),
            headers: http.headers.clone(),
            oauth: http.oauth,
            sender,
            stop: Arc::clone(&stop),
            closed: Arc::clone(&closed),
        };
        thread::Builder::new()
            .name("turnq-mcp-sse".into())
            .spawn(move || reader.run())
            .map_err(|_| Error::failed("cannot start the event stream reader"))?;
        let mut session = Self {
            runtime,
            client,
            endpoint: http.url.clone(),
            headers: http.headers.clone(),
            oauth: http.oauth,
            messages,
            stop,
            closed,
        };
        let path = loop {
            match session.next(deadline, cancel)? {
                Incoming::Endpoint(path) => break path,
                Incoming::Message(_) => {}
            }
        };
        let endpoint = http
            .url
            .join(&path)
            .map_err(|_| Error::failed("the server named an invalid message endpoint"))?;
        if endpoint.origin() != http.url.origin() {
            return Err(Error::failed(
                "the server named a message endpoint on another host",
            ));
        }
        session.endpoint = endpoint;
        Ok(session)
    }

    fn next(&self, deadline: Instant, cancel: Option<&AtomicBool>) -> Result<Incoming, Error> {
        loop {
            if cancelled(cancel) {
                return Err(Error::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::failed("no reply"));
            }
            match self.messages.recv_timeout(remaining.min(POLL)) {
                Ok(incoming) => return incoming,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::failed("the server closed the event stream"))
                }
            }
        }
    }

    fn post(
        &self,
        message: &Value,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), Error> {
        let request = self
            .client
            .post(self.endpoint.clone())
            .headers(self.headers.clone())
            .json(message);
        let oauth = self.oauth;
        let send = async {
            let response = request.send().await.map_err(transport_error)?;
            check_status(&response, oauth)
        };
        block_on(&self.runtime, send, deadline, cancel)
    }

    fn request(
        &mut self,
        id: u64,
        message: &Value,
        deadline: Instant,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, Error> {
        self.post(message, deadline, cancel)?;
        loop {
            let Incoming::Message(message) = self.next(deadline, cancel)? else {
                continue;
            };
            if message.get("method").is_some() {
                if let Some(reply) = answer_server_request(&message) {
                    self.post(&reply, deadline, cancel)?;
                }
            } else if let Some(reply) = matching(message, id) {
                return Ok(reply);
            }
        }
    }
}

impl Drop for SseSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

struct EventReader {
    url: reqwest::Url,
    headers: reqwest::header::HeaderMap,
    oauth: bool,
    sender: mpsc::Sender<Result<Incoming, Error>>,
    stop: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
}

impl EventReader {
    fn run(self) {
        if let Err(error) = self.read() {
            let _ = self.sender.send(Err(error));
        }
        self.closed.store(true, Ordering::Relaxed);
    }

    fn read(&self) -> Result<(), Error> {
        let (runtime, client) = http_parts()?;
        let stopped = || async {
            while !self.stop.load(Ordering::Relaxed) {
                tokio::time::sleep(POLL).await;
            }
        };
        runtime.block_on(async {
            let request = client
                .get(self.url.clone())
                .headers(self.headers.clone())
                .header("accept", "text/event-stream");
            let mut response = tokio::select! {
                () = stopped() => return Ok(()),
                response = request.send() => response.map_err(transport_error)?,
            };
            check_status(&response, self.oauth)?;
            let mut parser = Sse::default();
            loop {
                let chunk = tokio::select! {
                    () = stopped() => return Ok(()),
                    chunk = response.chunk() => chunk.map_err(transport_error)?,
                };
                let Some(bytes) = chunk else {
                    return Err(Error::failed("the server closed the event stream"));
                };
                let mut events = Vec::new();
                parser
                    .push(&bytes, |data| {
                        events.extend(incoming(data));
                        Ok(false)
                    })
                    .map_err(|error| Error::failed(error.message))?;
                for event in events {
                    if self.sender.send(Ok(event)).is_err() {
                        return Ok(());
                    }
                }
            }
        })
    }
}

/// Messages are JSON. The endpoint event carries a bare path.
fn incoming(data: &[u8]) -> Option<Incoming> {
    match serde_json::from_slice::<Value>(data) {
        Ok(message @ (Value::Object(_) | Value::Array(_))) => Some(Incoming::Message(message)),
        Ok(Value::String(path)) => Some(Incoming::Endpoint(path)),
        _ => {
            let path = String::from_utf8_lossy(data).trim().to_owned();
            (!path.is_empty()).then_some(Incoming::Endpoint(path))
        }
    }
}

/// The response to request `id` in a single message or a batch.
fn matching(value: Value, id: u64) -> Option<Value> {
    match value {
        Value::Array(messages) => messages
            .into_iter()
            .find(|message| message["id"].as_u64() == Some(id)),
        message if message["id"].as_u64() == Some(id) => Some(message),
        _ => None,
    }
}

fn check_status(response: &reqwest::Response, oauth: bool) -> Result<(), Error> {
    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    if oauth && status.as_u16() == 401 {
        return Err(Error::NeedsLogin);
    }
    Err(Error::failed(match status.as_u16() {
        401 | 403 => format!("the server refused the credentials (HTTP {status})"),
        404 => format!("no MCP endpoint at this url (HTTP {status})"),
        _ => format!("HTTP {status}"),
    }))
}

fn transport_error(error: reqwest::Error) -> Error {
    if error.is_connect() {
        Error::failed("cannot connect to the server")
    } else if error.is_timeout() {
        Error::failed("the server did not answer in time")
    } else {
        Error::failed("the connection failed")
    }
}
