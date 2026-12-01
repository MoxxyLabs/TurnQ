use std::fmt;
use std::future::Future;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use reqwest::{Client, StatusCode, Url};
use serde_json::{json, Value};
use tokio::runtime::{Builder, Runtime};
use tokio::task::JoinHandle;

mod demo;
mod external;
mod managed;
mod sse;

#[cfg(test)]
mod tests;

use managed::Managed;
use sse::{CompletionStream, Sse};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const CANCEL_POLL: Duration = Duration::from_millis(20);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalAdapter {
    pub alias: String,
    pub path: PathBuf,
    pub digest: Option<String>,
    pub base_digest: Option<String>,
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
    },
    OpenAi {
        base_url: String,
        api_key_env: Option<String>,
    },
    Plugin {
        manifest: PathBuf,
    },
}

pub struct Request<'a> {
    pub turn_id: &'a str,
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub adapter: Option<(&'a str, f64)>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    pub include_usage: bool,
}

#[derive(Debug, Default)]
pub struct Completion {
    pub tool_calls: Vec<Value>,
    pub usage: Option<Value>,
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

#[derive(Default)]
pub struct Provider {
    transport: Option<Transport>,
    managed: Option<Managed>,
    recovery: Option<JoinHandle<Option<Managed>>>,
}

impl Provider {
    pub fn new() -> Self {
        Self::default()
    }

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

    pub fn generate(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        mut emit: impl FnMut(&str) -> io::Result<()>,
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
            return external::generate(manifest, model, request, cancel, &mut emit);
        }
        if matches!(backend, Backend::Demo) {
            self.stop();
            return demo::generate(request, cancel, &mut emit);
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
        let (endpoint, key, scales) = match backend {
            Backend::LocalEndpoint { base_url } => (Endpoint::new(base_url, true)?, None, None),
            Backend::OpenAi {
                base_url,
                api_key_env,
            } => (
                Endpoint::new(base_url, false)?,
                api_key_env.as_deref().map(api_key_from_env).transpose()?,
                None,
            ),
            Backend::Demo | Backend::Plugin { .. } => {
                unreachable!("handled without HTTP transport")
            }
            Backend::Llama { .. } => {
                if !self.managed.as_mut().is_some_and(|engine| {
                    engine.matches(backend) && engine.has_model(model) && engine.is_running()
                }) {
                    self.managed.take();
                    self.managed = Some(Managed::start(backend, model, transport, cancel)?);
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
        let mut body = json!({
            "model": model,
            "messages": request.messages,
            "stream": true
        });
        if request.include_usage {
            body["stream_options"] = json!({ "include_usage": true });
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
        if self.managed.is_some() {
            // Always start from the complete message list. Adapters and scale
            // changes must never reuse another request's prompt state.
            body["cache_prompt"] = json!(false);
            if let Some(scales) = scales {
                body["lora"] = scales;
            }
        }
        let result = transport.runtime.block_on(wait_or_cancel(
            stream_request(
                transport,
                &endpoint,
                key.as_deref(),
                &body,
                cancel,
                &mut emit,
            ),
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

impl Drop for Provider {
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
        Backend::Llama { context_tokens, .. } if *context_tokens == 0 => {
            return Err(Error::new(
                "configuration",
                "Managed llama-server context_tokens must be greater than zero.",
            ));
        }
        Backend::Demo | Backend::Llama { .. } => {}
        Backend::Plugin { manifest } => external::validate(manifest)?,
    }
    Ok(())
}

#[derive(Clone)]
struct Endpoint {
    completions: Url,
    loopback: bool,
}

impl Endpoint {
    fn new(base_url: &str, local_only: bool) -> Result<Self, Error> {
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
        let path = format!("{}/chat/completions", url.path().trim_end_matches('/'));
        url.set_path(&path);
        Ok(Self {
            completions: url,
            loopback,
        })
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

fn valid_env_name(name: &str) -> bool {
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

async fn stream_request(
    transport: &Transport,
    endpoint: &Endpoint,
    key: Option<&str>,
    body: &Value,
    cancel: &AtomicBool,
    emit: &mut impl FnMut(&str) -> io::Result<()>,
) -> Result<Completion, Error> {
    let mut request = transport
        .client(endpoint)
        .post(endpoint.completions.clone())
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(body);
    if let Some(key) = key {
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
        return Err(status_error(&response));
    }
    let mut parser = Sse::default();
    let mut completion = CompletionStream::default();
    while let Some(bytes) = response.chunk().await.map_err(|_| {
        Error::new(
            "stream_interrupted",
            "Provider connection closed or timed out during generation.",
        )
    })? {
        let done = parser.push(&bytes, |frame| {
            check_cancel(cancel)?;
            completion.accept(frame, emit)
        })?;
        if done {
            break;
        }
    }
    check_cancel(cancel)?;
    completion.finish()
}

fn status_error(response: &reqwest::Response) -> Error {
    let status = response.status();
    let (code, message) = match status {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            ("auth", "Provider rejected authentication or permission.")
        }
        StatusCode::NOT_FOUND => (
            "endpoint_or_model",
            "Provider endpoint or model was not found.",
        ),
        StatusCode::TOO_MANY_REQUESTS => ("rate_limited", "Provider rate limit reached."),
        status if status.is_server_error() => ("server_error", "Provider reported a server error."),
        _ => (
            "provider_request",
            "Provider rejected the generation request.",
        ),
    };
    let mut error = Error::new(code, format!("{message} (HTTP {})", status.as_u16()));
    if status == StatusCode::TOO_MANY_REQUESTS {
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
