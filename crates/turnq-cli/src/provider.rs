use std::fmt;
use std::future::Future;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::{Client, StatusCode, Url};
use serde_json::{json, Value};
use tokio::runtime::{Builder, Runtime};
use tokio::task::JoinHandle;

mod anthropic;
mod cloud_cli;
pub mod daemon;
mod demo;
mod diagnostics;
mod external;
mod managed;
mod responses;
mod sse;
mod vision;

#[cfg(test)]
mod tests;

use managed::Managed;
use sse::{CompletionStream, Sse};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const CANCEL_POLL: Duration = Duration::from_millis(20);
pub(crate) const NATIVE_ASSISTANT: &str = "_turnq_native_assistant";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalAdapter {
    pub alias: String,
    pub path: PathBuf,
    pub digest: Option<String>,
    pub base_digest: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlamaOptions {
    pub cache_prompt: bool,
    pub kv_cache_type: Option<String>,
    pub reasoning: Option<String>,
    pub spec_type: Option<String>,
    pub spec_draft_model: Option<PathBuf>,
    pub spec_draft_sha256: Option<String>,
    pub spec_draft_n_max: Option<u32>,
    pub extra_args: Vec<String>,
}

impl Default for LlamaOptions {
    fn default() -> Self {
        Self {
            cache_prompt: true,
            kv_cache_type: None,
            reasoning: None,
            spec_type: None,
            spec_draft_model: None,
            spec_draft_sha256: None,
            spec_draft_n_max: None,
            extra_args: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Backend {
    Demo,
    LocalEndpoint {
        base_url: String,
    },
    Llama {
        engine: PathBuf,
        model_file: PathBuf,
        model_digest: Option<String>,
        context_tokens: u32,
        adapters: Vec<LocalAdapter>,
        options: LlamaOptions,
    },
    OpenAi {
        base_url: String,
        api_key_env: Option<String>,
    },
    OpenAiResponses {
        base_url: String,
        api_key_env: String,
    },
    Anthropic {
        base_url: String,
        api_key_env: String,
    },
    Plugin {
        manifest: PathBuf,
    },
    CloudCli {
        flavor: CloudFlavor,
        executable: PathBuf,
    },
}

pub use cloud_cli::CloudFlavor;
pub(crate) use daemon::recommended_context_tokens;
pub(crate) use managed::record_verified_artifact;

pub struct Request<'a> {
    pub turn_id: &'a str,
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub adapter: Option<(&'a str, f64)>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    pub include_usage: bool,
    pub include_reasoning: bool,
}

#[derive(Debug, Default)]
pub struct Completion {
    pub tool_calls: Vec<Value>,
    pub usage: Option<Value>,
    pub native_assistant: Option<Value>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum StreamDelta<'a> {
    Text(&'a str),
    ReasoningStarted,
    ReasoningDelta(&'a str),
    ReasoningSummary(&'a str),
}

#[derive(Debug)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
    pub retry_after: Option<String>,
}

impl Error {
    pub(super) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            retry_after: None,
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
}

impl Provider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retain the matching worker before a background job is handed to its thread.
    /// The process and HTTP transport are still started lazily at the first request.
    pub(crate) fn for_backend(backend: &Backend, model: &str) -> Self {
        Self {
            worker: matches!(backend, Backend::Llama { .. })
                .then(|| managed::Lease::acquire(backend, model)),
            ..Self::default()
        }
    }

    pub fn is_ready(&mut self) -> bool {
        self.worker.as_ref().is_some_and(managed::Lease::is_ready)
    }

    pub fn stop(&mut self) {
        self.worker = None;
    }

    /// Start (or attach to) the managed local `llama-server` on a background
    /// thread so it warms up while the user reads the screen and types their
    /// first prompt. Returns a shared status slot polled by the TUI header.
    pub(crate) fn prewarm_async(
        &mut self,
        backend: &Backend,
        model: &str,
    ) -> Option<Arc<Mutex<Option<String>>>> {
        if cfg!(test) || !matches!(backend, Backend::Llama { .. }) {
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
        let _ = std::thread::Builder::new()
            .name("turnq-prewarm".into())
            .spawn(move || {
                let cancel = AtomicBool::new(false);
                if let Ok(mut conn) = lease.connection(&cancel) {
                    let mut report = |stage: &str| {
                        if let Ok(mut guard) = status_bg.lock() {
                            *guard = Some(stage.to_owned());
                        }
                    };
                    let _ = conn.ensure_managed_ready(
                        &backend_owned,
                        &model_owned,
                        &cancel,
                        &mut report,
                    );
                }
                if let Ok(mut guard) = status_bg.lock() {
                    *guard = None;
                }
            });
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

    pub(crate) fn generate_in_profile(
        &mut self,
        current: &crate::session::Selection<'_>,
        vault: Option<&crate::vault::Vault>,
        request: Request<'_>,
        cancel: &AtomicBool,
        mut on_status: impl FnMut(&str),
        mut emit: impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        let Some(auth) = vault.and_then(|v| v.authorization(current)) else {
            return self.generate_with_status(
                &current.backend,
                &current.profile.model,
                request,
                cancel,
                Some(&mut on_status),
                emit,
            );
        };
        // The authorization is borrowed for this single request. Connection pools
        // retain sockets, never a vault entry or an authorization header.
        self.stop();
        let mut guard = auth.response_guard();
        let completion = self.direct.generate(
            &current.backend,
            &current.profile.model,
            request,
            cancel,
            Some(&auth),
            Some(&mut on_status),
            |delta| guard.forward(delta, &mut emit),
        );
        guard.finish(completion, &mut emit)
    }

    pub fn generate(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        emit: impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        self.generate_with_status(backend, model, request, cancel, None, emit)
    }

    fn generate_with_status(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        on_status: Option<&mut dyn FnMut(&str)>,
        emit: impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        check_cancel(cancel)?;
        if !matches!(backend, Backend::Llama { .. }) {
            self.stop();
            return self
                .direct
                .generate(backend, model, request, cancel, None, on_status, emit);
        }

        if !self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.matches(backend, model))
        {
            self.worker = Some(managed::Lease::acquire(backend, model));
        }
        self.worker
            .as_ref()
            .expect("assigned managed lease")
            .connection(cancel)?
            .generate(backend, model, request, cancel, None, on_status, emit)
    }
}

#[derive(Default)]
struct Connection {
    transport: Option<Transport>,
    managed: Option<Managed>,
    recovery: Option<JoinHandle<Option<Managed>>>,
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
        if !matches!(backend, Backend::Llama { .. }) {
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
        let Backend::Llama {
            model_file,
            model_digest,
            adapters,
            ..
        } = backend
        else {
            return Err(Error::new(
                "adapter_unsupported",
                "Adapters require a managed llama-server profile.",
            ));
        };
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

    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        vault_auth: Option<&crate::vault::Authorization<'_>>,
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
            if !matches!(backend, Backend::Llama { adapters, .. } if adapters.iter().any(|entry| entry.alias == alias))
            {
                return Err(Error::new(
                    "adapter_unsupported",
                    format!("Adapter '{alias}' is not configured for this backend."),
                ));
            }
        }
        if let Backend::Plugin { manifest } = backend {
            self.stop();
            return external::generate(manifest, model, request, cancel, &mut |text: &str| {
                emit(StreamDelta::Text(text))
            });
        }
        if let Backend::CloudCli { flavor, executable } = backend {
            self.stop();
            return cloud_cli::generate(*flavor, executable, model, request, cancel, &mut emit);
        }
        if matches!(backend, Backend::Demo) {
            self.stop();
            return demo::generate(request, cancel, &mut |text: &str| {
                emit(StreamDelta::Text(text))
            });
        }
        validate_backend(backend)?;
        if matches!(backend, Backend::Llama { .. }) {
            self.finish_recovery(cancel)?;
        } else {
            self.stop();
        }
        if self.transport.is_none() {
            self.transport = Some(Transport::new()?);
        }
        let transport = self.transport.as_ref().expect("transport initialized");
        let load_key = |name: &str| {
            if vault_auth.is_some() {
                Ok(None)
            } else {
                api_key_from_env(name).map(Some)
            }
        };
        let (api, endpoint, key, scales) = match backend {
            Backend::LocalEndpoint { base_url } => {
                (HttpApi::Chat, Endpoint::new(base_url, true)?, None, None)
            }
            Backend::OpenAi {
                base_url,
                api_key_env,
            } => (
                HttpApi::Chat,
                Endpoint::new(base_url, false)?,
                api_key_env.as_deref().map(load_key).transpose()?.flatten(),
                None,
            ),
            Backend::OpenAiResponses {
                base_url,
                api_key_env,
            } => (
                HttpApi::Responses,
                Endpoint::for_api(base_url, false, HttpApi::Responses)?,
                load_key(api_key_env)?,
                None,
            ),
            Backend::Anthropic {
                base_url,
                api_key_env,
            } => (
                HttpApi::Anthropic,
                Endpoint::for_api(base_url, false, HttpApi::Anthropic)?,
                load_key(api_key_env)?,
                None,
            ),
            Backend::Demo | Backend::Plugin { .. } | Backend::CloudCli { .. } => {
                unreachable!("handled without HTTP transport")
            }
            Backend::Llama { .. } => {
                if !self.managed.as_mut().is_some_and(|engine| {
                    engine.matches(backend) && engine.has_model(model) && engine.is_running()
                }) {
                    self.managed.take();
                    let mut report = |stage: &str| {
                        if let Some(cb) = on_status.as_deref_mut() {
                            cb(stage);
                        }
                    };
                    self.managed = Some(Managed::start(
                        backend,
                        model,
                        transport,
                        cancel,
                        &mut report,
                    )?);
                }
                let engine = self.managed.as_ref().expect("managed process started");
                engine.touch_heartbeat();
                if let Err(error) = engine.check_files() {
                    self.managed.take();
                    return Err(error);
                }
                (
                    HttpApi::Chat,
                    engine.endpoint().clone(),
                    Some(engine.key().to_owned()),
                    engine.scales(request.adapter),
                )
            }
        };
        let mut body = match api {
            HttpApi::Chat => chat_body(model, &request),
            HttpApi::Responses => responses::body(model, &request)?,
            HttpApi::Anthropic => anthropic::body(model, &request)?,
        };
        if let Some(engine) = self.managed.as_mut() {
            // Reuse KV prefix cache across turns when the active LoRA adapter
            // and scale are unchanged; flush on startup or any adapter switch
            // so stale adapter activations never contaminate another request.
            let cache_prompt = engine.should_cache_prompt(&scales);
            body["cache_prompt"] = json!(cache_prompt);
            if let Some(scales) = scales {
                body["lora"] = scales;
            }
        }
        if let Some(cb) = on_status {
            cb("Processing prompt");
        }
        let wire_request = HttpRequest {
            api,
            endpoint: &endpoint,
            key: key.as_deref(),
            vault_auth,
            body,
            include_reasoning: request.include_reasoning,
        };
        let result = transport.runtime.block_on(wait_or_cancel(
            stream_request(transport, wire_request, cancel, &mut emit),
            cancel,
        ));
        if let Err(error) = &result {
            if matches!(
                error.code,
                "cancelled" | "output" | "stream_interrupted" | "provider_protocol" | "transport"
            ) {
                if let Some(engine) = self.managed.take() {
                    let client = transport.client(&endpoint).clone();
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
        Backend::LocalEndpoint { base_url } => {
            Endpoint::new(base_url, true)?;
        }
        Backend::OpenAi {
            base_url,
            api_key_env,
        } => {
            Endpoint::new(base_url, false)?;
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
        Backend::OpenAiResponses {
            base_url,
            api_key_env,
        }
        | Backend::Anthropic {
            base_url,
            api_key_env,
        } => {
            // Both native methods share the same URL and environment key policy.
            Endpoint::new(base_url, false)?;
            if !valid_env_name(api_key_env) {
                return Err(Error::new(
                    "configuration",
                    "Invalid API key environment variable name.",
                ));
            }
        }
        Backend::Llama { context_tokens, .. } if *context_tokens == 0 => {
            return Err(Error::new(
                "configuration",
                "Managed llama-server context_tokens must be greater than zero.",
            ));
        }
        Backend::Demo | Backend::Llama { .. } => {}
        Backend::Plugin { manifest } => external::validate(manifest)?,
        Backend::CloudCli { flavor, executable } => cloud_cli::validate(*flavor, executable)?,
    }
    Ok(())
}

#[derive(Clone)]
struct Endpoint {
    url: Url,
    loopback: bool,
}

impl Endpoint {
    fn new(base_url: &str, local_only: bool) -> Result<Self, Error> {
        Self::for_api(base_url, local_only, HttpApi::Chat)
    }

    fn for_api(base_url: &str, local_only: bool, api: HttpApi) -> Result<Self, Error> {
        let mut url = Url::parse(base_url)
            .map_err(|_| Error::new("configuration", "Invalid provider base URL."))?;
        let loopback = url.host_str().is_some_and(|host| {
            host.eq_ignore_ascii_case("localhost")
                || host
                    .trim_matches(['[', ']'])
                    .parse::<IpAddr>()
                    .is_ok_and(|address| address.is_loopback())
        });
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
        if local_only && !loopback {
            return Err(Error::new(
                "configuration",
                "Local provider URLs must use a loopback address.",
            ));
        }
        if !(url.scheme() == "https" || (loopback && url.scheme() == "http")) {
            return Err(Error::new(
                "configuration",
                "Provider URLs require HTTPS outside loopback.",
            ));
        }
        let path = format!("{}/{}", url.path().trim_end_matches('/'), api.path());
        url.set_path(&path);
        Ok(Self { url, loopback })
    }
}

struct Transport {
    runtime: Runtime,
    local: Client,
    remote: Client,
}

impl Transport {
    fn new() -> Result<Self, Error> {
        fn builder() -> reqwest::ClientBuilder {
            Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .read_timeout(STREAM_IDLE_TIMEOUT)
                .retry(reqwest::retry::never())
                .redirect(reqwest::redirect::Policy::none())
        }
        let runtime = Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("turnq-http")
            .enable_all()
            .build()
            .map_err(|_| Error::new("transport", "Cannot start the provider I/O runtime."))?;
        let local = builder()
            .no_proxy()
            .resolve("localhost", SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .build()
            .map_err(|_| Error::new("transport", "Cannot configure the loopback HTTP client."))?;
        let remote = builder()
            .build()
            .map_err(|_| Error::new("transport", "Cannot configure the HTTPS client."))?;
        Ok(Self {
            runtime,
            local,
            remote,
        })
    }

    fn client(&self, endpoint: &Endpoint) -> &Client {
        if endpoint.loopback {
            &self.local
        } else {
            &self.remote
        }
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

#[derive(Clone, Copy)]
enum HttpApi {
    Chat,
    Responses,
    Anthropic,
}

impl HttpApi {
    fn path(self) -> &'static str {
        match self {
            Self::Chat => "chat/completions",
            Self::Responses => "responses",
            Self::Anthropic => "messages",
        }
    }
}

fn chat_body(model: &str, request: &Request<'_>) -> Value {
    let mut body = json!({"model": model, "messages": request.messages, "stream": true});
    if request.include_usage {
        body["stream_options"] = json!({"include_usage": true});
    }
    if !request.tools.is_empty() {
        body["tools"] = json!(request.tools);
    }
    if let Some(max_tokens) = request.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(seed) = request.seed {
        body["seed"] = json!(seed);
    }
    body
}

struct HttpRequest<'a> {
    api: HttpApi,
    endpoint: &'a Endpoint,
    key: Option<&'a str>,
    vault_auth: Option<&'a crate::vault::Authorization<'a>>,
    body: Value,
    include_reasoning: bool,
}

enum Decoder {
    Chat(CompletionStream),
    Responses(responses::Stream),
    Anthropic(anthropic::Stream),
}

impl Decoder {
    fn new(api: HttpApi) -> Self {
        match api {
            HttpApi::Chat => Self::Chat(CompletionStream::default()),
            HttpApi::Responses => Self::Responses(responses::Stream::default()),
            HttpApi::Anthropic => Self::Anthropic(anthropic::Stream::default()),
        }
    }

    fn accept(
        &mut self,
        frame: &[u8],
        include_reasoning: bool,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<bool, Error> {
        match self {
            Self::Chat(stream) => stream.accept(frame, include_reasoning, emit),
            Self::Responses(stream) => stream.accept(frame, include_reasoning, emit),
            Self::Anthropic(stream) => stream.accept(frame, include_reasoning, emit),
        }
    }

    fn finish(self) -> Result<Completion, Error> {
        match self {
            Self::Chat(stream) => stream.finish(),
            Self::Responses(stream) => stream.finish(),
            Self::Anthropic(stream) => stream.finish(),
        }
    }
}

async fn stream_request(
    transport: &Transport,
    wire: HttpRequest<'_>,
    cancel: &AtomicBool,
    emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
) -> Result<Completion, Error> {
    let mut request = transport
        .client(wire.endpoint)
        .post(wire.endpoint.url.clone())
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&wire.body);
    if matches!(wire.api, HttpApi::Anthropic) {
        request = request.header("anthropic-version", anthropic::VERSION);
    }
    if let Some(auth) = wire.vault_auth {
        request = auth.apply(request)?;
    } else if let Some(key) = wire.key {
        if matches!(wire.api, HttpApi::Anthropic) {
            let mut value = reqwest::header::HeaderValue::from_str(key)
                .map_err(|_| Error::new("auth", "Invalid Anthropic API key."))?;
            value.set_sensitive(true);
            request = request.header("x-api-key", value);
        } else {
            request = request.bearer_auth(key);
        }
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
    let mut completion = Decoder::new(wire.api);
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
    check_cancel(cancel)?;
    completion.finish()
}

fn native_frame(frame: &[u8]) -> Result<Option<Value>, Error> {
    let frame = std::str::from_utf8(frame)
        .map_err(|_| Error::protocol("Provider SSE event was not valid UTF-8."))?
        .trim();
    if frame.is_empty() || frame == "[DONE]" {
        return Ok(None);
    }
    serde_json::from_str(frame)
        .map(Some)
        .map_err(|_| Error::protocol("Provider SSE event was not valid JSON."))
}

fn emit_delta(
    emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    delta: StreamDelta<'_>,
) -> Result<(), Error> {
    let nonempty = match delta {
        StreamDelta::ReasoningStarted => true,
        StreamDelta::Text(text)
        | StreamDelta::ReasoningDelta(text)
        | StreamDelta::ReasoningSummary(text) => !text.is_empty(),
    };
    if nonempty {
        emit(delta).map_err(|_| Error::new("output", "Could not write model output."))?;
    }
    Ok(())
}

fn token_usage(prompt: u64, completion: u64) -> Value {
    json!({ "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt.saturating_add(completion) })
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
        status if status.is_server_error() => ("server_error", "Provider reported a server error."),
        _ => (
            "provider_request",
            "Provider rejected the generation request. Check the model, endpoint and generation settings.",
        ),
    };
    let mut error = Error::new(code, message);
    if status.is_client_error() {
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
            diagnostics::classify(value.get("error").unwrap_or(&value))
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
