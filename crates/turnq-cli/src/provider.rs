use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use reqwest::{Client, StatusCode, Url};
use serde_json::{json, Value};
use tokio::runtime::{Builder, Runtime};
use tokio::task::JoinHandle;

pub(crate) mod control_tags;
pub mod daemon;
mod demo;
mod diagnostics;
mod managed;
pub(crate) mod sse;

#[cfg(test)]
mod tests;

use managed::Managed;
use sse::{CompletionStream, Sse};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
// A local engine sends nothing while it evaluates a long prompt, which can take
// minutes on a laptop. Ctrl+C and a dead engine both end the wait sooner.
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(900);
const CANCEL_POLL: Duration = Duration::from_millis(20);
const PROPS_TIMEOUT: Duration = Duration::from_secs(2);
const PROPS_MAX_BYTES: u64 = 1 << 20;
const PROPS_MAX_AGE: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalAdapter {
    pub alias: String,
    pub path: PathBuf,
    pub digest: Option<String>,
    pub base_digest: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointAdapter {
    pub alias: String,
    pub file: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlamaOptions {
    pub cache_prompt: bool,
    pub kv_cache_type: Option<String>,
    pub spec_type: Option<String>,
    pub spec_draft_model: Option<PathBuf>,
    pub spec_draft_sha256: Option<String>,
    pub spec_draft_n_max: Option<u32>,
    pub parallel_sessions: Option<u32>,
    pub extra_args: Vec<String>,
}

impl Default for LlamaOptions {
    fn default() -> Self {
        Self {
            cache_prompt: true,
            kv_cache_type: None,
            spec_type: None,
            spec_draft_model: None,
            spec_draft_sha256: None,
            spec_draft_n_max: None,
            parallel_sessions: None,
            extra_args: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backend {
    Demo,
    LocalEndpoint {
        base_url: String,
        api_key_env: Option<String>,
        /// Send the thinking level as `reasoning_effort`. Cloud APIs only: KERN's chat
        /// template behind a local server rejects efforts other than low, medium and xhigh.
        reasoning_effort: bool,
        /// Profile override for image input. `None` asks llama-server's `/props`.
        vision: Option<bool>,
        /// Allow non-LAN HTTPS endpoints (explicit opt-in; default allows loopback and private LAN).
        allow_remote: bool,
        /// Optional declared adapters served by a local llama-server endpoint.
        adapters: Vec<EndpointAdapter>,
    },
    /// Built-in RustingStrata GGUF engine daemon (`turnq __engine-serve`, Windows/Linux x86_64).
    Strata {
        model_file: PathBuf,
        model_digest: Option<String>,
        context_tokens: u32,
        adapters: Vec<LocalAdapter>,
        options: LlamaOptions,
    },
    Llama {
        engine: PathBuf,
        model_file: PathBuf,
        model_digest: Option<String>,
        context_tokens: u32,
        adapters: Vec<LocalAdapter>,
        options: LlamaOptions,
    },
}

impl Backend {
    pub(crate) fn is_managed(&self) -> bool {
        matches!(self, Self::Strata { .. } | Self::Llama { .. })
    }

    pub(crate) fn is_strata(&self) -> bool {
        matches!(self, Self::Strata { .. })
    }

    pub(crate) fn managed_model_file(&self) -> Option<&std::path::Path> {
        match self {
            Self::Strata { model_file, .. } | Self::Llama { model_file, .. } => {
                Some(model_file.as_path())
            }
            _ => None,
        }
    }

    pub(crate) fn managed_context_tokens_mut(&mut self) -> Option<&mut u32> {
        match self {
            Self::Strata { context_tokens, .. } | Self::Llama { context_tokens, .. } => {
                Some(context_tokens)
            }
            _ => None,
        }
    }

    /// Whether this backend can accept multimodal `image_url` inputs.
    ///
    /// Managed `llama-server` profiles need `--mmproj` (or `-mm`) to enable visual
    /// recognition. Built-in Strata currently runs text/coding models. External endpoints
    /// use the profile's `vision` setting, else what `/props` reports, else assume images are accepted.
    pub fn supports_vision(&self) -> bool {
        match self {
            Self::Strata { .. } => false,
            Self::Llama { options, .. } => has_mmproj_flag(&options.extra_args),
            Self::LocalEndpoint {
                base_url,
                api_key_env,
                vision,
                ..
            } => vision.unwrap_or_else(|| {
                endpoint_vision(base_url, api_key_env.as_deref(), PROPS_MAX_AGE).unwrap_or(true)
            }),
            Self::Demo => true,
        }
    }

    /// Pure local check (no network probe) for whether `take_screenshot` should
    /// be included in the fixed session tool list: true when `--mmproj` is
    /// attached on managed llama.cpp or `vision = true` is explicitly set.
    pub fn configured_vision(&self) -> bool {
        match self {
            Self::Strata { .. } => false,
            Self::Llama { options, .. } => has_mmproj_flag(&options.extra_args),
            Self::LocalEndpoint { vision, .. } => vision.unwrap_or(false),
            Self::Demo => false,
        }
    }
}

/// `modalities.vision` from llama-server's `GET /props`. An answer, or the lack of
/// one, is reused for `max_age`, so a server started or restarted later is asked again.
fn endpoint_vision(base_url: &str, api_key_env: Option<&str>, max_age: Duration) -> Option<bool> {
    static PROBED: OnceLock<Mutex<HashMap<String, (Instant, Option<bool>)>>> = OnceLock::new();
    let probed = PROBED.get_or_init(Default::default);
    if let Some((_, known)) = probed
        .lock()
        .ok()
        .and_then(|map| map.get(base_url).copied())
        .filter(|(asked, _)| asked.elapsed() < max_age)
    {
        return known;
    }
    let api_key = api_key_env.and_then(|name| api_key_from_env(name).ok());
    let found = probe_props(base_url, api_key.as_deref());
    if let Ok(mut map) = probed.lock() {
        map.insert(base_url.to_owned(), (Instant::now(), found));
    }
    found
}

fn probe_props(base_url: &str, api_key: Option<&str>) -> Option<bool> {
    let url = Url::parse(base_url).ok()?;
    if url.scheme() != "http" {
        return None;
    }
    let host = url.host_str()?;
    let port = url.port_or_known_default()?;
    let path = url.path().trim_end_matches('/');
    let root = path.strip_suffix("/v1").unwrap_or(path);
    // localhost resolves to ::1 first on macOS, while llama-server listens on 127.0.0.1.
    let mut stream = (host.trim_matches(['[', ']']), port)
        .to_socket_addrs()
        .ok()?
        .find_map(|address| TcpStream::connect_timeout(&address, PROPS_TIMEOUT).ok())?;
    stream.set_read_timeout(Some(PROPS_TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(PROPS_TIMEOUT)).ok()?;
    let auth = api_key
        .map(|key| format!("Authorization: Bearer {key}\r\n"))
        .unwrap_or_default();
    write!(
        stream,
        "GET {root}/props HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}Accept: application/json\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut response = Vec::new();
    let _ = stream.take(PROPS_MAX_BYTES).read_to_end(&mut response);
    vision_from_props(&response)
}

fn vision_from_props(response: &[u8]) -> Option<bool> {
    let head_end = response.windows(4).position(|w| w == b"\r\n\r\n")?;
    let status = response[..head_end].split(|&b| b == b'\n').next()?;
    if status.split(|&b| b == b' ').nth(1) != Some(b"200".as_slice()) {
        return None;
    }
    let body = &response[head_end + 4..];
    let start = body.iter().position(|&b| b == b'{')?;
    let props = serde_json::Deserializer::from_slice(&body[start..])
        .into_iter::<Value>()
        .next()?
        .ok()?;
    props.get("modalities")?.get("vision")?.as_bool()
}

fn has_mmproj_flag(extra_args: &[String]) -> bool {
    let mut enabled = false;
    let mut iter = extra_args.iter();
    while let Some(arg) = iter.next() {
        let trimmed = arg.trim();
        if trimmed == "--no-mmproj" {
            enabled = false;
        } else if trimmed == "--mmproj" || trimmed == "-mm" {
            if iter.next().is_some_and(|val| !val.trim().is_empty()) {
                enabled = true;
            }
        } else if let Some(val) = trimmed
            .strip_prefix("--mmproj=")
            .or_else(|| trimmed.strip_prefix("-mm="))
        {
            if !val.trim().is_empty() {
                enabled = true;
            }
        }
    }
    enabled
}

pub(crate) use managed::record_verified_artifact;

pub struct Request<'a> {
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub adapter: Option<(&'a str, f64)>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub dry_multiplier: Option<f64>,
    pub seed: Option<u64>,
    pub include_usage: bool,
    pub include_reasoning: bool,
    pub thinking: crate::config::Thinking,
    pub preserve_thinking: Option<bool>,
    pub model_family: crate::hardware::ModelFamily,
    pub reasoning_budget_tokens: Option<i64>,
    pub loop_guard: bool,
    pub escape_control_tags: bool,
}

/// What every turn of a conversation starts with, for the engine to read before
/// the first message arrives.
pub(crate) struct Opening {
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub adapter: Option<(String, f64)>,
    pub thinking: crate::config::Thinking,
    pub preserve_thinking: Option<bool>,
    pub model_family: crate::hardware::ModelFamily,
    pub escape_control_tags: bool,
}

impl Opening {
    fn request(&self) -> Request<'_> {
        Request {
            messages: &self.messages,
            tools: &self.tools,
            adapter: self
                .adapter
                .as_ref()
                .map(|(alias, scale)| (alias.as_str(), *scale)),
            // The engine reads the whole prompt before it writes a token.
            max_tokens: Some(1),
            temperature: None,
            presence_penalty: None,
            dry_multiplier: None,
            seed: None,
            include_usage: false,
            include_reasoning: false,
            thinking: self.thinking,
            preserve_thinking: self.preserve_thinking,
            model_family: self.model_family,
            reasoning_budget_tokens: None,
            loop_guard: false,
            escape_control_tags: self.escape_control_tags,
        }
    }
}

/// Prompt-processing and decode timings reported by `llama-server`.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Timings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_n: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_per_second: Option<f64>,
}

impl Timings {
    pub fn cache_hit_percent(&self) -> Option<u64> {
        let cached = self.cache_n?;
        let prompt = self.prompt_n.unwrap_or(0);
        let total = cached.saturating_add(prompt);
        if total == 0 {
            return None;
        }
        Some(((cached as u128 * 100 + (total as u128 / 2)) / total as u128) as u64)
    }

    pub fn format_compact(&self) -> Option<String> {
        let ms = self.prompt_ms.filter(|ms| ms.is_finite() && *ms >= 0.0)?;
        let secs = if ms >= 10_000.0 {
            format!("{:.0}s", ms / 1000.0)
        } else {
            format!("{:.1}s", ms / 1000.0)
        };
        let suffix = match (self.cache_n, self.prompt_n.unwrap_or(0)) {
            (Some(0), p) if p >= 128 => " (cold)".to_owned(),
            (Some(_), _) => self
                .cache_hit_percent()
                .map_or_else(String::new, |pct| format!(" ({pct}% cache)")),
            _ => String::new(),
        };
        Some(format!("TTFT {secs}{suffix}"))
    }
}

#[derive(Debug, Default)]
pub struct Completion {
    pub tool_calls: Vec<Value>,
    pub usage: Option<Value>,
    pub tokens_per_second: Option<f64>,
    pub timings: Option<Timings>,
    pub truncated: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum StreamDelta<'a> {
    Text(&'a str),
    ReasoningDelta(&'a str),
    ToolCallProgress(&'a str),
}

#[derive(Debug)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
    pub retry_after: Option<String>,
    /// Tokens the engine counted in a prompt it rejected as too long.
    pub prompt_tokens: Option<u64>,
}

impl Error {
    pub(super) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            retry_after: None,
            prompt_tokens: None,
        }
    }

    fn cancelled() -> Self {
        Self::new("cancelled", "Generation cancelled.")
    }

    fn protocol(message: impl Into<String>) -> Self {
        Self::new("provider_protocol", message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Independent client state for ordinary endpoints and a lease on the selected
/// single-slot llama-server. Other callers may continue using it after stop().
#[derive(Default)]
pub struct Provider {
    direct: Connection,
    worker: Option<managed::Lease>,
    warm_ups: Vec<WarmUp>,
}

/// A background start of an engine.
struct WarmUp {
    cancel: Arc<AtomicBool>,
    stage: Arc<Mutex<Option<String>>>,
    thread: std::thread::JoinHandle<()>,
    // A resident engine is recorded and watched, so it may outlive TurnQ.
    resident: bool,
}

impl Drop for Provider {
    fn drop(&mut self) {
        // The process ending cuts a warm-up thread off before it can stop the
        // engine it started, and that engine would keep the model loaded.
        self.warm_ups.retain(|warm_up| !warm_up.resident);
        self.cancel_warm_ups();
        for warm_up in self.warm_ups.drain(..) {
            let _ = warm_up.thread.join();
        }
    }
}

impl Provider {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_ready(&mut self) -> bool {
        self.worker.as_ref().is_some_and(managed::Lease::is_ready)
    }

    pub fn stop(&mut self) {
        self.worker = None;
        self.cancel_warm_ups();
    }

    fn cancel_warm_ups(&self) {
        for warm_up in &self.warm_ups {
            warm_up.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Start (or attach to) the managed local `llama-server` on a background
    /// thread so it warms up while the user reads the screen and types their
    /// first prompt, then have it read `opening`. Returns a shared status slot
    /// polled by the TUI header.
    pub(crate) fn prewarm_async(
        &mut self,
        backend: &Backend,
        model: &str,
        opening: impl FnOnce(&AtomicBool) -> Option<Opening> + Send + 'static,
    ) -> Option<Arc<Mutex<Option<String>>>> {
        if cfg!(test) || !backend.is_managed() {
            return None;
        }
        if !self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.matches(backend, model))
        {
            self.worker = Some(managed::Lease::acquire(backend, model));
        }
        let lease = self.worker.as_ref()?.clone();
        if lease.is_ready() {
            return None;
        }
        let status = Arc::new(Mutex::new(Some("Warming up local engine".to_owned())));
        let status_bg = Arc::clone(&status);
        let backend_owned = backend.clone();
        let model_owned = model.to_owned();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let thread = std::thread::Builder::new()
            .name("turnq-prewarm".into())
            .spawn(move || {
                let cancel = &*cancel_bg;
                let mut report = |stage: &str| {
                    if let Ok(mut guard) = status_bg.lock() {
                        *guard = Some(stage.to_owned());
                    }
                };
                // A turn sent before this thread got the engine has read more
                // than the opening already.
                let unused = |conn: &Connection| {
                    conn.managed
                        .as_ref()
                        .is_some_and(|engine| !engine.was_used())
                };
                let loaded = lease.connection(cancel).is_ok_and(|mut conn| {
                    let ready = conn.ensure_managed_ready(
                        &backend_owned,
                        &model_owned,
                        cancel,
                        &mut report,
                    );
                    ready.is_ok() && unused(&conn)
                });
                // The opening may wait for MCP servers, so the engine stays free meanwhile.
                if let Some(opening) = loaded.then(|| opening(cancel)).flatten() {
                    if let Ok(mut conn) = lease.connection(cancel) {
                        if unused(&conn) {
                            report("Reading the system prompt");
                            let _ = conn.generate(
                                &backend_owned,
                                &model_owned,
                                opening.request(),
                                cancel,
                                None,
                                |_| Ok(()),
                            );
                        }
                    }
                }
                if let Ok(mut guard) = status_bg.lock() {
                    *guard = None;
                }
            });
        if let Ok(thread) = thread {
            let persist = match backend {
                Backend::Strata { .. } => daemon::should_persist_strata(),
                Backend::Llama { engine, .. } => daemon::should_persist_engine(engine),
                _ => false,
            };
            if backend.is_managed() {
                self.warm_ups
                    .retain(|warm_up| !warm_up.thread.is_finished());
                self.warm_ups.push(WarmUp {
                    cancel,
                    stage: Arc::clone(&status),
                    thread,
                    resident: persist && daemon::keeps_engine_resident(),
                });
            }
        }
        Some(status)
    }

    pub fn validate_adapter(&self, backend: &Backend, alias: &str) -> Result<(), Error> {
        if let Some(worker) = &self.worker {
            if let Some(connection) = worker.try_connection() {
                return connection.validate_adapter(backend, alias);
            }
        }
        self.direct.validate_adapter(backend, alias)
    }

    pub(crate) fn generate_with_status(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        mut on_status: Option<&mut dyn FnMut(&str)>,
        emit: impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        check_cancel(cancel)?;
        if !backend.is_managed() {
            self.stop();
            return self
                .direct
                .generate(backend, model, request, cancel, on_status, emit);
        }
        let mut connection = self.engine(backend, model, cancel, &mut on_status)?;
        connection.generate(backend, model, request, cancel, on_status, emit)
    }

    /// Tokens of the request's prompt by the engine's own chat template and
    /// tokenizer. `None` when the engine cannot count them.
    pub(crate) fn count_tokens(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        mut on_status: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Option<usize>, Error> {
        check_cancel(cancel)?;
        if !backend.is_managed() {
            return Ok(None);
        }
        let mut connection = self.engine(backend, model, cancel, &mut on_status)?;
        connection.count_tokens(backend, model, &request, cancel, on_status)
    }

    /// The connection to the engine for this model, once no one else holds it.
    fn engine(
        &mut self,
        backend: &Backend,
        model: &str,
        cancel: &AtomicBool,
        on_status: &mut Option<&mut dyn FnMut(&str)>,
    ) -> Result<MutexGuard<'_, Connection>, Error> {
        if !self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.matches(backend, model))
        {
            self.worker = Some(managed::Lease::acquire(backend, model));
        }
        let worker = self.worker.as_ref().expect("assigned managed lease");
        let mut shown = None;
        loop {
            check_cancel(cancel)?;
            if let Some(connection) = worker.try_connection() {
                return Ok(connection);
            }
            // A warm-up holds the engine. Its stage is this turn's status until
            // it lets go.
            let stage = self
                .warm_ups
                .last()
                .and_then(|warm_up| warm_up.stage.lock().ok()?.clone());
            if stage.is_some() && stage != shown {
                if let (Some(report), Some(stage)) = (on_status.as_deref_mut(), &stage) {
                    report(stage);
                }
                shown = stage;
            }
            std::thread::sleep(CANCEL_POLL);
        }
    }
}

#[derive(Clone, Debug)]
struct EndpointAdapterMap {
    all_ids: Vec<u64>,
    alias_to_id: HashMap<String, u64>,
}

#[derive(Default)]
struct Connection {
    transport: Option<Transport>,
    managed: Option<Managed>,
    recovery: Option<JoinHandle<Option<Managed>>>,
    endpoint_adapters: HashMap<String, EndpointAdapterMap>,
}

impl Connection {
    pub fn is_ready(&mut self) -> bool {
        if self.recovery.as_ref().is_some_and(JoinHandle::is_finished) {
            let _ = self.finish_recovery(&AtomicBool::new(false));
        }
        self.managed.as_mut().is_some_and(Managed::is_running)
    }

    pub fn stop(&mut self) {
        self.managed.take();
        if let Some(task) = self.recovery.take() {
            task.abort();
            drop(self.transport().runtime.block_on(task));
        }
    }

    fn transport(&self) -> &Transport {
        self.transport.as_ref().expect("transport initialized")
    }

    fn ensure_managed_ready(
        &mut self,
        backend: &Backend,
        model: &str,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<(), Error> {
        if !backend.is_managed() {
            return Ok(());
        }
        validate_backend(backend)?;
        self.finish_recovery(cancel)?;
        if self.transport.is_none() {
            self.transport = Some(Transport::new()?);
        }
        let transport = self.transport.as_ref().expect("transport initialized");
        if !self.managed.as_mut().is_some_and(|engine| {
            engine.matches(backend) && engine.has_model(model) && engine.is_running()
        }) {
            self.managed.take();
            self.managed = Some(Managed::start(
                backend, model, transport, cancel, on_status,
            )?);
        }
        Ok(())
    }

    fn finish_recovery(&mut self, cancel: &AtomicBool) -> Result<(), Error> {
        if let Some(task) = &mut self.recovery {
            let transport = self.transport.as_ref().expect("transport initialized");
            self.managed = transport.runtime.block_on(wait_or_cancel(
                async { Ok(task.await.ok().flatten()) },
                cancel,
            ))?;
            self.recovery.take();
        }
        Ok(())
    }

    pub fn validate_adapter(&self, backend: &Backend, alias: &str) -> Result<(), Error> {
        match backend {
            Backend::Strata {
                model_file,
                model_digest,
                adapters,
                ..
            }
            | Backend::Llama {
                model_file,
                model_digest,
                adapters,
                ..
            } => {
                let adapter = adapters
                    .iter()
                    .find(|adapter| adapter.alias == alias)
                    .ok_or_else(|| {
                        Error::new("adapter_unsupported", format!("Unknown adapter '{alias}'."))
                    })?;
                if let Some(engine) = self
                    .managed
                    .as_ref()
                    .filter(|engine| engine.matches(backend))
                {
                    return engine.check_files();
                }
                managed::validate_adapter(model_file, model_digest.as_deref(), adapter)
            }
            Backend::LocalEndpoint { adapters, .. } if !adapters.is_empty() => {
                if adapters.iter().any(|adapter| adapter.alias == alias) {
                    Ok(())
                } else {
                    Err(Error::new(
                        "adapter_unsupported",
                        format!("Unknown adapter '{alias}'."),
                    ))
                }
            }
            _ => Err(Error::new(
                "adapter_unsupported",
                "Adapters require a llama.cpp profile with configured adapters.",
            )),
        }
    }

    fn count_tokens(
        &mut self,
        backend: &Backend,
        model: &str,
        request: &Request<'_>,
        cancel: &AtomicBool,
        mut on_status: Option<&mut dyn FnMut(&str)>,
    ) -> Result<Option<usize>, Error> {
        let mut report = |stage: &str| {
            if let Some(cb) = on_status.as_deref_mut() {
                cb(stage);
            }
        };
        self.ensure_managed_ready(backend, model, cancel, &mut report)?;
        let (Some(transport), Some(engine)) = (&self.transport, &self.managed) else {
            return Ok(None);
        };
        let body = chat_body(model, request);
        let counted = engine.count_tokens(&transport.client, &body);
        transport
            .runtime
            .block_on(wait_or_cancel(async { Ok(counted.await) }, cancel))
    }

    pub fn generate(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        mut on_status: Option<&mut dyn FnMut(&str)>,
        mut emit: impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        check_cancel(cancel)?;
        if let Some((alias, scale)) = request.adapter {
            if !scale.is_finite() || !(0.0..=2.0).contains(&scale) {
                return Err(Error::new(
                    "adapter_unsupported",
                    "Adapter scale must be finite and between 0 and 2.",
                ));
            }
            let backend_has_adapter = match backend {
                Backend::Strata { adapters, .. } | Backend::Llama { adapters, .. } => {
                    adapters.iter().any(|entry| entry.alias == alias)
                }
                Backend::LocalEndpoint { adapters, .. } => {
                    adapters.iter().any(|entry| entry.alias == alias)
                }
                Backend::Demo => false,
            };
            if !backend_has_adapter {
                return Err(Error::new(
                    "adapter_unsupported",
                    format!("Adapter '{alias}' is not configured for this backend."),
                ));
            }
        }
        if matches!(backend, Backend::Demo) {
            self.stop();
            return demo::generate(request, cancel, &mut |text: &str| {
                emit(StreamDelta::Text(text))
            });
        }
        validate_backend(backend)?;
        if backend.is_managed() {
            self.finish_recovery(cancel)?;
        } else {
            self.stop();
        }
        if self.transport.is_none() {
            self.transport = Some(Transport::new()?);
        }
        let transport = self.transport.as_ref().expect("transport initialized");
        let (endpoint, key, scales) = match backend {
            Backend::LocalEndpoint {
                base_url,
                api_key_env,
                allow_remote,
                adapters,
                ..
            } => {
                let endpoint = Endpoint::new_with_policy(base_url, *allow_remote)?;
                let key = api_key_env.as_deref().map(api_key_from_env).transpose()?;
                let scales = if adapters.is_empty() {
                    None
                } else {
                    let map = resolve_endpoint_adapters(
                        &mut self.endpoint_adapters,
                        transport,
                        base_url,
                        key.as_deref(),
                        adapters,
                        cancel,
                    )?;
                    Some(build_endpoint_lora_scales(&map, request.adapter)?)
                };
                (endpoint, key, scales)
            }
            Backend::Demo => unreachable!("handled without HTTP transport"),
            Backend::Strata { .. } | Backend::Llama { .. } => {
                let requested_strata_lora =
                    Managed::normalize_strata_lora(backend, request.adapter);
                if !self.managed.as_mut().is_some_and(|engine| {
                    engine.matches(backend)
                        && engine.has_model(model)
                        && engine.matches_strata_lora(&requested_strata_lora)
                        && engine.is_running()
                }) {
                    self.managed.take();
                    let mut report = |stage: &str| {
                        if let Some(cb) = on_status.as_deref_mut() {
                            cb(stage);
                        }
                    };
                    self.managed = Some(Managed::start_with_strata_lora(
                        backend,
                        model,
                        requested_strata_lora,
                        transport,
                        cancel,
                        &mut report,
                    )?);
                }
                let engine = self.managed.as_ref().expect("managed process started");
                if let Err(error) = engine.check_files() {
                    self.managed.take();
                    return Err(error);
                }
                (
                    engine.endpoint().clone(),
                    Some(engine.key().to_owned()),
                    engine.scales(request.adapter),
                )
            }
        };
        let escape_control_tags = request.escape_control_tags;
        let mut body = chat_body(model, &request);
        if let Backend::LocalEndpoint {
            reasoning_effort: true,
            ..
        } = backend
        {
            if let Some(effort) = request.thinking.reasoning_effort() {
                body["reasoning_effort"] = json!(effort);
            }
        }
        if let Some(engine) = self.managed.as_mut() {
            let cache_prompt = engine.begin_request(&scales);
            body["cache_prompt"] = json!(cache_prompt);
            if let Some(scales) = scales {
                body["lora"] = scales;
            }
        } else if let Some(scales) = scales {
            body["lora"] = scales;
        }
        if let Some(cb) = on_status {
            cb("Processing prompt");
        }
        let wire_request = HttpRequest {
            endpoint: &endpoint,
            key: key.as_deref(),
            body,
            include_reasoning: request.include_reasoning,
            loop_guard: request.loop_guard,
            escape_control_tags,
        };
        let mut result = transport.runtime.block_on(wait_or_cancel(
            stream_request(transport, wire_request, cancel, &mut emit),
            cancel,
        ));
        if let Err(error) = &mut result {
            if error.code == "engine_compute" {
                if self.managed.is_some() && daemon::engine_logged_out_of_memory() {
                    error.message = "The GPU ran out of memory while computing the reply.".into();
                }
                if let Some(note) = daemon::free_memory_note() {
                    error.message.push_str(&note);
                }
                error.message.push_str(
                    " Close apps that use a lot of memory, or pick a smaller model with /model.",
                );
                if let Some(engine) = self.managed.take() {
                    engine.discard();
                    error
                        .message
                        .push_str(" TurnQ stopped the engine. The next message starts it again.");
                }
            } else if matches!(
                error.code,
                "cancelled"
                    | "loop_detected"
                    | "output"
                    | "stream_interrupted"
                    | "provider_protocol"
                    | "transport"
            ) {
                if let Some(engine) = self.managed.take() {
                    let client = transport.client.clone();
                    self.recovery = Some(transport.runtime.spawn(async move {
                        engine.wait_for_idle(&client).await.then_some(engine)
                    }));
                }
            }
        }
        result
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn validate_backend(backend: &Backend) -> Result<(), Error> {
    match backend {
        Backend::LocalEndpoint {
            base_url,
            api_key_env,
            allow_remote,
            ..
        } => {
            Endpoint::new_with_policy(base_url, *allow_remote)?;
            if api_key_env
                .as_ref()
                .is_some_and(|name| !valid_env_name(name))
            {
                return Err(Error::new(
                    "configuration",
                    "Invalid API key environment variable name.",
                ));
            }
        }
        Backend::Strata { context_tokens, .. } | Backend::Llama { context_tokens, .. }
            if *context_tokens == 0 =>
        {
            return Err(Error::new(
                "configuration",
                "Managed local engine context_tokens must be greater than zero.",
            ));
        }
        Backend::Demo | Backend::Strata { .. } | Backend::Llama { .. } => {}
    }
    Ok(())
}

fn is_private_lan_ip(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        IpAddr::V6(v6) => {
            let seg0 = v6.segments()[0];
            v6.is_loopback()
                || (seg0 & 0xfe00) == 0xfc00
                || (seg0 & 0xffc0) == 0xfe80
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_loopback() || v4.is_private() || v4.is_link_local())
        }
    }
}

fn is_local_or_lan_host(host: &str) -> bool {
    let bare = host.trim_matches(['[', ']']);
    if bare.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(addr) = bare.parse::<IpAddr>() {
        return is_private_lan_ip(addr);
    }
    let lower = bare.to_ascii_lowercase();
    lower.len() > ".local".len() && lower.ends_with(".local") && !lower.ends_with("..local")
}

#[derive(Clone)]
struct Endpoint {
    url: Url,
}

impl Endpoint {
    fn new(base_url: &str) -> Result<Self, Error> {
        Self::new_with_policy(base_url, false)
    }

    fn new_with_policy(base_url: &str, allow_remote: bool) -> Result<Self, Error> {
        let mut url = Url::parse(base_url)
            .map_err(|_| Error::new("configuration", "Invalid provider base URL."))?;
        let local_or_lan = url.host_str().is_some_and(is_local_or_lan_host);
        if !url.has_host()
            || url.query().is_some()
            || url.fragment().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err(Error::new(
                "configuration",
                "Provider base URL must include a host and omit credentials, query, and fragment.",
            ));
        }
        if !matches!(url.scheme(), "http" | "https") {
            return Err(Error::new(
                "configuration",
                "Provider base URL must use http:// or https://.",
            ));
        }
        if !local_or_lan && !(allow_remote && url.scheme() == "https") {
            return Err(Error::new(
                "configuration",
                "Only loopback and private LAN URLs are allowed by default (e.g. http://127.0.0.1:1234/v1, http://192.168.1.20:8080/v1, or http://macbook.local:8080/v1). Set allow_remote = true for a remote https:// endpoint.",
            ));
        }
        let path = format!("{}/chat/completions", url.path().trim_end_matches('/'));
        url.set_path(&path);
        Ok(Self { url })
    }
}

struct Transport {
    runtime: Runtime,
    client: Client,
}

impl Transport {
    fn new() -> Result<Self, Error> {
        let runtime = Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("turnq-http")
            .enable_all()
            .build()
            .map_err(|_| Error::new("transport", "Cannot start the provider I/O runtime."))?;
        let client = Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(STREAM_IDLE_TIMEOUT)
            .retry(reqwest::retry::never())
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .resolve("localhost", SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .build()
            .map_err(|_| Error::new("transport", "Cannot configure the loopback HTTP client."))?;
        Ok(Self { runtime, client })
    }
}

pub(crate) fn valid_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn api_key_from_env(name: &str) -> Result<String, Error> {
    let key = std::env::var(name).map_err(|_| {
        Error::new(
            "auth",
            format!("Set the configured API key environment variable '{name}'."),
        )
    })?;
    if key.is_empty() || !key.bytes().all(|byte| matches!(byte, b'!'..=b'~')) {
        return Err(Error::new(
            "auth",
            format!("The configured API key environment variable '{name}' is invalid."),
        ));
    }
    Ok(key)
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), Error> {
    if cancel.load(Ordering::Relaxed) {
        Err(Error::cancelled())
    } else {
        Ok(())
    }
}

async fn wait_or_cancel<T>(
    task: impl Future<Output = Result<T, Error>>,
    cancel: &AtomicBool,
) -> Result<T, Error> {
    check_cancel(cancel)?;
    tokio::select! {
        biased;
        result = async {
            loop {
                tokio::time::sleep(CANCEL_POLL).await;
                check_cancel(cancel)?;
            }
        } => result,
        result = task => result,
    }
}

fn chat_body(model: &str, request: &Request<'_>) -> Value {
    let mut body = if request.escape_control_tags {
        let messages: Vec<Cow<'_, Value>> = request
            .messages
            .iter()
            .map(control_tags::escape_message)
            .collect();
        json!({"model": model, "messages": messages, "stream": true})
    } else {
        json!({"model": model, "messages": request.messages, "stream": true})
    };
    if request.include_usage {
        body["stream_options"] = json!({"include_usage": true});
    }
    if !request.tools.is_empty() {
        if request.escape_control_tags {
            let tools = control_tags::escape_tools(request.tools);
            body["tools"] = json!(tools.as_ref());
        } else {
            body["tools"] = json!(request.tools);
        }
    }
    if let Some(max_tokens) = request.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(presence_penalty) = request.presence_penalty {
        body["presence_penalty"] = json!(presence_penalty);
    }
    if let Some(dry_multiplier) = request.dry_multiplier.filter(|&v| v > 0.0) {
        body["dry_multiplier"] = json!(dry_multiplier);
        body["dry_base"] = json!(crate::config::KERN_QWEN4_DEFAULT_DRY_BASE);
        body["dry_allowed_length"] = json!(crate::config::KERN_QWEN4_DEFAULT_DRY_ALLOWED_LENGTH);
    }
    if let Some(seed) = request.seed {
        body["seed"] = json!(seed);
    }
    if let Some(kwargs) = request
        .thinking
        .template_kwargs_for(request.model_family, request.preserve_thinking)
    {
        body["chat_template_kwargs"] = kwargs;
    }
    if let Some(budget) = request.reasoning_budget_tokens.or_else(|| {
        request
            .thinking
            .reasoning_budget_tokens(request.max_tokens, !request.tools.is_empty())
    }) {
        body["reasoning_budget_tokens"] = json!(budget);
    }
    body
}

struct HttpRequest<'a> {
    endpoint: &'a Endpoint,
    key: Option<&'a str>,
    body: Value,
    include_reasoning: bool,
    loop_guard: bool,
    escape_control_tags: bool,
}

async fn stream_request(
    transport: &Transport,
    wire: HttpRequest<'_>,
    cancel: &AtomicBool,
    emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
) -> Result<Completion, Error> {
    let mut request = transport
        .client
        .post(wire.endpoint.url.clone())
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&wire.body);
    if let Some(key) = wire.key {
        request = request.bearer_auth(key);
    }
    let mut response = request.send().await.map_err(|error| {
        if error.is_timeout() {
            Error::new(
                "transport",
                "Provider timed out before returning response headers.",
            )
        } else {
            Error::new(
                "transport",
                "Could not connect to the provider or read its response headers.",
            )
        }
    })?;
    if !response.status().is_success() {
        return Err(status_error(response).await);
    }
    let mut parser = Sse::default();
    let mut completion = CompletionStream::new(wire.loop_guard, wire.escape_control_tags);
    let stream_res: Result<(), Error> = async {
        while let Some(bytes) = response.chunk().await.map_err(|_| {
            Error::new(
                "stream_interrupted",
                "Provider connection closed or timed out during generation.",
            )
        })? {
            let done = parser.push(&bytes, |frame| {
                check_cancel(cancel)?;
                completion.accept(frame, wire.include_reasoning, emit)
            })?;
            if done {
                break;
            }
        }
        Ok(())
    }
    .await;
    if let Err(err) = stream_res {
        let _ = completion.flush_pending(wire.include_reasoning, emit);
        return Err(err);
    }
    check_cancel(cancel)?;
    completion.flush_pending(wire.include_reasoning, emit)?;
    completion.finish()
}

fn emit_delta(
    emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    delta: StreamDelta<'_>,
) -> Result<(), Error> {
    let nonempty = match delta {
        StreamDelta::Text(text)
        | StreamDelta::ReasoningDelta(text)
        | StreamDelta::ToolCallProgress(text) => !text.is_empty(),
    };
    if nonempty {
        emit(delta).map_err(|_| Error::new("output", "Could not write model output."))?;
    }
    Ok(())
}

async fn status_error(mut response: reqwest::Response) -> Error {
    let status = response.status();
    let (code, message) = match status {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            ("auth", "Provider rejected authentication or permission.")
        }
        StatusCode::PAYMENT_REQUIRED => ("insufficient_credits", "Provider requires payment. Check the account balance and spending limit, or switch profiles."),
        StatusCode::NOT_FOUND => (
            "endpoint_or_model",
            "Provider endpoint or model was not found.",
        ),
        StatusCode::TOO_MANY_REQUESTS => ("rate_limited", "Provider rate limit reached."),
        status if status.is_server_error() => {
            ("server_error", "The local model engine failed to finish the request.")
        }
        _ => (
            "provider_request",
            "Provider rejected the generation request. Check the model, endpoint and generation settings.",
        ),
    };
    let mut error = Error::new(code, message);
    if status.is_client_error() || status.is_server_error() {
        // A broken endpoint must not keep chat waiting on a diagnostic body.
        let details = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            let mut body = Vec::new();
            while let Some(chunk) = response.chunk().await.ok()? {
                if body.len() + chunk.len() > 16 * 1024 {
                    return None;
                }
                body.extend_from_slice(&chunk);
            }
            let value: Value = serde_json::from_slice(&body).ok()?;
            let err_obj = value.get("error").unwrap_or(&value);
            if let Some(classified) = diagnostics::classify(err_obj) {
                return Some(classified);
            }
            diagnostics::safe_reason(err_obj).map(|reason| Error::new(code, reason))
        })
        .await;
        if let Ok(Some(classified)) = details {
            error = classified;
        }
    }
    error
        .message
        .push_str(&format!(" (HTTP {})", status.as_u16()));
    if error.code == "rate_limited" {
        error.retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|header| header.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok())
            .map(|seconds| seconds.to_string());
        if let Some(retry_after) = &error.retry_after {
            error
                .message
                .push_str(&format!(" Retry-After: {retry_after}."));
        }
    }
    error
}

fn endpoint_lora_adapters_url(base_url: &str) -> Result<Url, Error> {
    let mut url = Url::parse(base_url)
        .map_err(|_| Error::new("configuration", "Invalid endpoint base_url."))?;
    let path = url.path().trim_end_matches('/');
    let root = path.strip_suffix("/v1").unwrap_or(path);
    let lora_path = if root.is_empty() {
        "/lora-adapters".to_owned()
    } else {
        format!("{root}/lora-adapters")
    };
    url.set_path(&lora_path);
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

fn resolve_endpoint_adapters(
    cache: &mut HashMap<String, EndpointAdapterMap>,
    transport: &Transport,
    base_url: &str,
    api_key: Option<&str>,
    declared: &[EndpointAdapter],
    cancel: &AtomicBool,
) -> Result<EndpointAdapterMap, Error> {
    if let Some(existing) = cache.get(base_url) {
        if declared
            .iter()
            .all(|entry| existing.alias_to_id.contains_key(&entry.alias))
        {
            return Ok(existing.clone());
        }
    }
    let url = endpoint_lora_adapters_url(base_url)?;
    let fetch = async {
        let mut req = transport.client.get(url).timeout(Duration::from_secs(5));
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }
        let response = req.send().await.map_err(|_| {
            Error::new(
                "adapter_incompatible",
                "Could not query GET /lora-adapters on the llama-server endpoint.",
            )
        })?;
        if !response.status().is_success() {
            return Err(Error::new(
                "adapter_incompatible",
                format!(
                    "Endpoint rejected GET /lora-adapters (HTTP {}). Per-request LoRA requires llama-server.",
                    response.status().as_u16()
                ),
            ));
        }
        let bytes = response.bytes().await.map_err(|_| {
            Error::new(
                "adapter_incompatible",
                "Could not read GET /lora-adapters response body.",
            )
        })?;
        serde_json::from_slice::<Value>(&bytes).map_err(|_| {
            Error::new(
                "adapter_incompatible",
                "GET /lora-adapters returned invalid JSON.",
            )
        })
    };
    let entries = transport.runtime.block_on(wait_or_cancel(fetch, cancel))?;
    let list = entries.as_array().ok_or_else(|| {
        Error::new(
            "adapter_incompatible",
            "GET /lora-adapters did not return a JSON array.",
        )
    })?;

    struct ServerAdapter {
        id: u64,
        path: String,
        alias: Option<String>,
    }
    let mut server_adapters = Vec::with_capacity(list.len());
    let mut all_ids = Vec::with_capacity(list.len());
    for item in list {
        let Some(id) = item["id"].as_u64() else {
            return Err(Error::new(
                "adapter_incompatible",
                "GET /lora-adapters entry is missing integer `id`.",
            ));
        };
        let path = item["path"].as_str().unwrap_or("").to_owned();
        let alias = item["alias"].as_str().map(str::to_owned);
        all_ids.push(id);
        server_adapters.push(ServerAdapter { id, path, alias });
    }
    all_ids.sort_unstable();
    all_ids.dedup();

    let mut alias_to_id = HashMap::new();
    for entry in declared {
        let matches: Vec<u64> = server_adapters
            .iter()
            .filter(|srv| {
                if let Some(expected_file) = &entry.file {
                    let srv_path = std::path::Path::new(&srv.path);
                    if srv_path == expected_file.as_path() {
                        return true;
                    }
                    if let (Ok(a), Ok(b)) = (
                        crate::paths::canonical(srv_path),
                        crate::paths::canonical(expected_file),
                    ) {
                        if a == b {
                            return true;
                        }
                    }
                }
                if srv.alias.as_deref() == Some(entry.alias.as_str()) {
                    return true;
                }
                if srv.path == entry.alias {
                    return true;
                }
                let srv_path = std::path::Path::new(&srv.path);
                let name_match = srv_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n == entry.alias);
                let stem_match = srv_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s == entry.alias);
                name_match || stem_match
            })
            .map(|srv| srv.id)
            .collect();
        match matches.as_slice() {
            [id] => {
                alias_to_id.insert(entry.alias.clone(), *id);
            }
            [] => {
                return Err(Error::new(
                    "adapter_incompatible",
                    format!(
                        "Adapter '{}' was not found in endpoint GET /lora-adapters.",
                        entry.alias
                    ),
                ));
            }
            _ => {
                return Err(Error::new(
                    "adapter_incompatible",
                    format!(
                        "Adapter '{}' matched multiple entries in endpoint GET /lora-adapters.",
                        entry.alias
                    ),
                ));
            }
        }
    }

    let map = EndpointAdapterMap {
        all_ids,
        alias_to_id,
    };
    cache.insert(base_url.to_owned(), map.clone());
    Ok(map)
}

fn build_endpoint_lora_scales(
    map: &EndpointAdapterMap,
    selection: Option<(&str, f64)>,
) -> Result<Value, Error> {
    let selected_id = match selection {
        Some((alias, scale)) => {
            let Some(&id) = map.alias_to_id.get(alias) else {
                return Err(Error::new(
                    "adapter_incompatible",
                    format!("Adapter '{alias}' is not resolved on this endpoint."),
                ));
            };
            Some((id, scale))
        }
        None => None,
    };
    let scales = map
        .all_ids
        .iter()
        .map(|&id| {
            let scale = selected_id
                .filter(|(sel_id, _)| *sel_id == id)
                .map_or(0.0, |(_, s)| s);
            json!({ "id": id, "scale": scale })
        })
        .collect();
    Ok(Value::Array(scales))
}
