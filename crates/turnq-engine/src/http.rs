//! Local loopback HTTP/1.1 + SSE server compatible with TurnQ's managed daemon contract.
//!
//! Non-blocking probe routes (`/health`, `/slots`, `/props`, `/v1/models`) and read-only
//! prompt routes (`/tokenize`, `/apply-template`) answer immediately on the connection thread
//! without waiting behind active GPU prefill or decode.

use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rusting_strata::serve::{self, Keys};
use serde_json::{Value, json};

use crate::config::{ServeConfig, is_loopback_host};
use crate::runner::{LoadedEngine, PromptTools, RequestError, open_and_run_with_engine};

/// Lock-free prompt helpers (`/apply-template`, `/tokenize`) that run concurrently with decode.
pub trait PromptBackend: Send + Sync {
    fn apply_template(&self, body: &[u8]) -> Result<String>;
    fn tokenize(&self, content: &str, add_special: bool) -> Result<Vec<u32>>;
}

impl PromptBackend for PromptTools {
    fn apply_template(&self, body: &[u8]) -> Result<String> {
        PromptTools::apply_template(self, body)
    }

    fn tokenize(&self, content: &str, add_special: bool) -> Result<Vec<u32>> {
        PromptTools::tokenize(self, content, add_special)
    }
}

/// Handler seam allowing full loopback HTTP/SSE tests without loading multi-GB GGUF weights.
pub trait EngineBackend: Send {
    fn alias(&self) -> &str;
    fn context_tokens(&self) -> usize;
    fn prompt_backend(&self) -> Arc<dyn PromptBackend>;
    fn chat_completion(
        &mut self,
        stream: &mut TcpStream,
        body: &[u8],
        request_id: u64,
    ) -> std::result::Result<(), RequestError>;
}

impl EngineBackend for LoadedEngine<'_> {
    fn alias(&self) -> &str {
        LoadedEngine::alias(self)
    }

    fn context_tokens(&self) -> usize {
        LoadedEngine::context_tokens(self)
    }

    fn prompt_backend(&self) -> Arc<dyn PromptBackend> {
        LoadedEngine::prompt_tools(self)
    }

    fn chat_completion(
        &mut self,
        stream: &mut TcpStream,
        body: &[u8],
        request_id: u64,
    ) -> std::result::Result<(), RequestError> {
        LoadedEngine::handle_chat_completion(self, stream, body, request_id)
    }
}

struct SharedProbeState {
    keys: Keys,
    alias: String,
    context_tokens: AtomicUsize,
    ready: AtomicBool,
    busy: AtomicBool,
    next_id: AtomicU64,
}

impl SharedProbeState {
    fn new(api_key: Option<String>, alias: String, context_tokens: usize) -> Self {
        Self {
            keys: Keys {
                admin: api_key,
                users: Vec::new(),
            },
            alias,
            context_tokens: AtomicUsize::new(context_tokens),
            ready: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            next_id: AtomicU64::new(1),
        }
    }

    fn authorized(&self, auth_header: &str) -> bool {
        self.keys.any() && self.keys.who(auth_header).is_some()
    }
}

/// Accepts probe connections during cold model load and immediately returns HTTP 503
/// (`loading model`) so callers never hit connection timeouts while weights load.
struct LoadingProbeServer {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LoadingProbeServer {
    fn spawn(listener: &TcpListener) -> Result<Self> {
        let cloned = listener
            .try_clone()
            .context("could not clone listener for startup probe")?;
        cloned
            .set_nonblocking(true)
            .context("could not put startup probe listener in nonblocking mode")?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("turnq-loading-probe".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match cloned.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = respond_loading(&mut stream);
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    }
                }
            })
            .context("could not spawn startup probe thread")?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    fn finish(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LoadingProbeServer {
    fn drop(&mut self) {
        self.finish();
    }
}

fn respond_loading(stream: &mut TcpStream) -> Result<()> {
    let req = {
        let mut reader = BufReader::new(serve::Deadline::new(
            stream,
            Instant::now() + Duration::from_secs(2),
        ));
        match serve::read_request_limited(&mut reader, 64 * 1024, &|_| false) {
            Ok(req) => req,
            Err(_) => return Ok(()),
        }
    };
    let path = req
        .path
        .split_once('?')
        .map_or(req.path.as_str(), |(p, _)| p);
    let body = if req.method == "GET" && path == "/health" {
        json!({ "status": "loading model" }).to_string()
    } else {
        json!({ "error": { "message": "loading model", "type": "unavailable" } }).to_string()
    };
    serve::send(stream, "503 Service Unavailable", "application/json", &body);
    Ok(())
}

/// Runs the embedded TurnQ Strata daemon on `cfg.host:cfg.port`.
pub fn run_serve(cfg: ServeConfig) -> Result<()> {
    if !is_loopback_host(&cfg.host) {
        bail!(
            "embedded engine only binds loopback addresses (127.0.0.1, ::1, localhost), got {:?}",
            cfg.host
        );
    }
    if cfg
        .api_key
        .as_deref()
        .is_none_or(|key| key.trim().is_empty())
    {
        bail!("embedded engine requires an API key (set TURNQ_ENGINE_API_KEY or --api-key)");
    }

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .with_context(|| format!("could not bind embedded engine on {bind_addr}"))?;
    let mut loading_probe = LoadingProbeServer::spawn(&listener)?;

    let probe = Arc::new(SharedProbeState::new(
        cfg.api_key.clone(),
        cfg.alias.clone(),
        cfg.context_tokens,
    ));

    open_and_run_with_engine(&cfg, |engine| {
        probe
            .context_tokens
            .store(engine.context_tokens(), Ordering::Release);
        loading_probe.finish();
        let _ = listener.set_nonblocking(false);
        probe.ready.store(true, Ordering::Release);
        eprintln!("server is listening on http://{bind_addr}");
        serve_loop(listener, probe, engine, None)
    })
}

/// Serves HTTP requests on `listener` until `stop` becomes true (or forever when `None`).
fn serve_loop<'e, B: EngineBackend + 'e>(
    listener: TcpListener,
    probe: Arc<SharedProbeState>,
    engine: B,
    stop: Option<Arc<AtomicBool>>,
) -> Result<()> {
    if stop.is_some() {
        let _ = listener.set_nonblocking(true);
    }
    let prompt_tools = engine.prompt_backend();
    let engine = Arc::new(Mutex::new(engine));
    std::thread::scope(|scope| {
        loop {
            if stop.as_ref().is_some_and(|s| s.load(Ordering::Acquire)) {
                break;
            }
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let probe = Arc::clone(&probe);
                    let prompt_tools = Arc::clone(&prompt_tools);
                    let engine = Arc::clone(&engine);
                    scope.spawn(move || {
                        let _ = handle_connection(stream, &probe, prompt_tools.as_ref(), &engine);
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    eprintln!("turnq-engine: accept error: {err}");
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        }
    });
    Ok(())
}

/// Test helper that runs `serve_loop` on an ephemeral port using any `EngineBackend`.
#[cfg(test)]
pub fn spawn_test_server<B: EngineBackend + 'static>(
    api_key: Option<String>,
    engine: B,
) -> (u16, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let probe = Arc::new(SharedProbeState::new(
        api_key,
        engine.alias().to_owned(),
        engine.context_tokens(),
    ));
    probe.ready.store(true, Ordering::Release);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        let _ = serve_loop(listener, probe, engine, Some(stop_flag));
    });
    (port, stop, handle)
}

fn handle_connection<B: EngineBackend>(
    mut stream: TcpStream,
    probe: &SharedProbeState,
    prompt_tools: &dyn PromptBackend,
    engine: &Mutex<B>,
) -> Result<()> {
    let req = {
        let mut reader = BufReader::new(serve::Deadline::new(
            &stream,
            Instant::now() + serve::REQUEST_TIME,
        ));
        match serve::read_request_limited(&mut reader, 32 << 20, &|_| false) {
            Ok(req) => req,
            Err(_) => return Ok(()),
        }
    };

    let (path, query) = req
        .path
        .split_once('?')
        .map_or((req.path.as_str(), ""), |(p, q)| (p, q));
    let max_ctx = probe.context_tokens.load(Ordering::Acquire);

    // Unauthenticated health probe (matches llama-server).
    if req.method == "GET" && path == "/health" {
        if probe.ready.load(Ordering::Acquire) {
            let body = json!({
                "status": "ok",
                "engine": "turnq-strata",
                "max_context": max_ctx,
            })
            .to_string();
            serve::send(&mut stream, "200 OK", "application/json", &body);
        } else {
            let body = json!({ "status": "loading model" }).to_string();
            serve::send(
                &mut stream,
                "503 Service Unavailable",
                "application/json",
                &body,
            );
        }
        return Ok(());
    }

    if req.method == "GET" && path == "/props" {
        let body = json!({
            "modalities": { "vision": false },
            "default_generation_settings": { "n_ctx": max_ctx },
            "engine": "turnq-strata",
        })
        .to_string();
        serve::send(&mut stream, "200 OK", "application/json", &body);
        return Ok(());
    }

    if !probe.authorized(&req.auth) {
        let body = json!({
            "error": { "message": "Invalid or missing API key.", "type": "authentication_error" }
        })
        .to_string();
        serve::send(&mut stream, "401 Unauthorized", "application/json", &body);
        return Ok(());
    }

    if req.method == "GET" && path == "/slots" {
        let busy = probe.busy.load(Ordering::Acquire);
        let fail_on_no_slot = query
            .split('&')
            .any(|pair| pair == "fail_on_no_slot=1" || pair == "fail_on_no_slot=true");
        if busy && fail_on_no_slot {
            let body =
                json!({ "error": { "message": "slot busy", "type": "unavailable" } }).to_string();
            serve::send(
                &mut stream,
                "503 Service Unavailable",
                "application/json",
                &body,
            );
            return Ok(());
        }
        let body = json!([{
            "id": 0,
            "is_processing": busy,
            "n_ctx": max_ctx,
        }])
        .to_string();
        serve::send(&mut stream, "200 OK", "application/json", &body);
        return Ok(());
    }

    if req.method == "GET" && path == "/v1/models" {
        let body = json!({
            "object": "list",
            "data": [{
                "id": probe.alias,
                "object": "model",
                "owned_by": "turnq",
                "max_context": max_ctx,
            }]
        })
        .to_string();
        serve::send(&mut stream, "200 OK", "application/json", &body);
        return Ok(());
    }

    if req.method == "POST" && path == "/apply-template" {
        match prompt_tools.apply_template(&req.body) {
            Ok(prompt) => {
                let body = json!({ "prompt": prompt }).to_string();
                serve::send(&mut stream, "200 OK", "application/json", &body);
            }
            Err(err) => {
                let body = json!({
                    "error": { "message": format!("{err:#}"), "type": "invalid_request_error" }
                })
                .to_string();
                serve::send(&mut stream, "400 Bad Request", "application/json", &body);
            }
        }
        return Ok(());
    }

    if req.method == "POST" && path == "/tokenize" {
        let parsed: Value = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(err) => {
                let body = json!({
                    "error": { "message": err.to_string(), "type": "invalid_request_error" }
                })
                .to_string();
                serve::send(&mut stream, "400 Bad Request", "application/json", &body);
                return Ok(());
            }
        };
        let content = parsed["content"].as_str().unwrap_or("");
        let add_special = parsed["add_special"].as_bool().unwrap_or(false);
        match prompt_tools.tokenize(content, add_special) {
            Ok(tokens) => {
                let body = json!({ "tokens": tokens }).to_string();
                serve::send(&mut stream, "200 OK", "application/json", &body);
            }
            Err(err) => {
                let body = json!({
                    "error": { "message": format!("{err:#}"), "type": "invalid_request_error" }
                })
                .to_string();
                serve::send(&mut stream, "400 Bad Request", "application/json", &body);
            }
        }
        return Ok(());
    }

    if req.method == "POST" && path == "/v1/chat/completions" {
        struct BusyGuard<'a>(&'a AtomicBool);
        impl Drop for BusyGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let request_id = probe.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = engine.lock().unwrap_or_else(|e| e.into_inner());
        if serve::gone(&stream) {
            return Ok(());
        }
        probe.busy.store(true, Ordering::Release);
        let _busy = BusyGuard(&probe.busy);
        let result = guard.chat_completion(&mut stream, &req.body, request_id);
        drop(_busy);
        if let Err(err) = result {
            let (status, err_type) = match &err {
                RequestError::BadRequest(_) => ("400 Bad Request", "invalid_request_error"),
                RequestError::ContextOverflow(_) => {
                    ("400 Bad Request", "exceed_context_size_error")
                }
                RequestError::Internal(_) => ("500 Internal Server Error", "server_error"),
            };
            let body = json!({
                "error": { "message": err.to_string(), "type": err_type }
            })
            .to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.flush();
        }
        return Ok(());
    }

    let body = json!({
        "error": { "message": format!("unknown route {} {}", req.method, path), "type": "not_found" }
    })
    .to_string();
    serve::send(&mut stream, "404 Not Found", "application/json", &body);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    struct FakePromptBackend;

    impl PromptBackend for FakePromptBackend {
        fn apply_template(&self, _body: &[u8]) -> Result<String> {
            Ok("<|im_start|>user\nhi<|im_end|>".into())
        }

        fn tokenize(&self, content: &str, _add_special: bool) -> Result<Vec<u32>> {
            Ok((0..content.split_whitespace().count() as u32).collect())
        }
    }

    struct FakeEngine;

    impl EngineBackend for FakeEngine {
        fn alias(&self) -> &str {
            "kern-35b-test"
        }

        fn context_tokens(&self) -> usize {
            32_768
        }

        fn prompt_backend(&self) -> Arc<dyn PromptBackend> {
            Arc::new(FakePromptBackend)
        }

        fn chat_completion(
            &mut self,
            stream: &mut TcpStream,
            body: &[u8],
            _request_id: u64,
        ) -> std::result::Result<(), RequestError> {
            let req: Value = serde_json::from_slice(body)
                .map_err(|e| RequestError::BadRequest(e.to_string()))?;
            if req["simulate_overflow"].as_bool() == Some(true) {
                return Err(RequestError::ContextOverflow(
                    "prompt (40000 tokens) exceeds context window (32768 tokens)".into(),
                ));
            }
            if req["stream"].as_bool() == Some(true) {
                stream.write_all(serve::sse_head(stream).as_bytes())?;
                write!(
                    stream,
                    "data: {}\n\n",
                    json!({"choices":[{"index":0,"delta":{"content":"hello from strata"}}]})
                )?;
                write!(
                    stream,
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})
                )?;
                stream.flush()?;
            } else {
                let payload = json!({
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}]
                })
                .to_string();
                serve::send(stream, "200 OK", "application/json", &payload);
            }
            Ok(())
        }
    }

    fn http_call(port: u16, raw: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn loading_probe_answers_503_immediately_while_model_loads() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut probe = LoadingProbeServer::spawn(&listener).unwrap();

        let health = http_call(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(
            health.starts_with("HTTP/1.1 503 Service Unavailable"),
            "{health}"
        );
        assert!(health.contains("loading model"), "{health}");

        probe.finish();
    }

    #[test]
    fn health_slots_auth_tokenize_overflow_and_streaming_chat_work_over_loopback() {
        let key = "turnq-secret-test-key-123456";
        let (port, stop, handle) = spawn_test_server(Some(key.into()), FakeEngine);

        let health = http_call(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200 OK"), "{health}");
        assert!(health.contains("\"turnq-strata\""), "{health}");

        let unauth = http_call(
            port,
            "GET /slots?fail_on_no_slot=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"), "{unauth}");

        let authed = http_call(
            port,
            &format!(
                "GET /slots?fail_on_no_slot=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\n\r\n"
            ),
        );
        assert!(authed.starts_with("HTTP/1.1 200 OK"), "{authed}");
        assert!(authed.contains("\"is_processing\":false"), "{authed}");

        let tpl_body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let tpl = http_call(
            port,
            &format!(
                "POST /apply-template HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{tpl_body}",
                tpl_body.len()
            ),
        );
        assert!(tpl.starts_with("HTTP/1.1 200 OK"), "{tpl}");
        assert!(tpl.contains("<|im_start|>"), "{tpl}");

        let tok_body = r#"{"content":"one two three","add_special":true}"#;
        let tok = http_call(
            port,
            &format!(
                "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{tok_body}",
                tok_body.len()
            ),
        );
        assert!(tok.starts_with("HTTP/1.1 200 OK"), "{tok}");
        assert!(tok.contains("[0,1,2]"), "{tok}");

        // Context overflow and invalid JSON return HTTP 400 (not 500).
        let overflow_body =
            r#"{"messages":[{"role":"user","content":"big"}],"simulate_overflow":true}"#;
        let overflow = http_call(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{overflow_body}",
                overflow_body.len()
            ),
        );
        assert!(
            overflow.starts_with("HTTP/1.1 400 Bad Request"),
            "{overflow}"
        );
        assert!(overflow.contains("exceed_context_size_error"), "{overflow}");

        let chat_body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let chat = http_call(
            port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{chat_body}",
                chat_body.len()
            ),
        );
        assert!(chat.starts_with("HTTP/1.1 200 OK"), "{chat}");
        assert!(chat.contains("hello from strata"), "{chat}");
        assert!(chat.contains("data: [DONE]"), "{chat}");

        stop.store(true, Ordering::Release);
        handle.join().unwrap();
    }

    #[test]
    fn slots_and_tokenize_stay_responsive_while_completion_is_in_flight() {
        use std::sync::mpsc;

        struct BlockingEngine {
            entered: mpsc::Sender<()>,
            release: mpsc::Receiver<()>,
        }

        impl EngineBackend for BlockingEngine {
            fn alias(&self) -> &str {
                "busy-test"
            }
            fn context_tokens(&self) -> usize {
                4096
            }
            fn prompt_backend(&self) -> Arc<dyn PromptBackend> {
                Arc::new(FakePromptBackend)
            }
            fn chat_completion(
                &mut self,
                stream: &mut TcpStream,
                _body: &[u8],
                _request_id: u64,
            ) -> std::result::Result<(), RequestError> {
                let _ = self.entered.send(());
                let _ = self.release.recv_timeout(Duration::from_secs(5));
                let payload = json!({
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]
                })
                .to_string();
                serve::send(stream, "200 OK", "application/json", &payload);
                Ok(())
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let key = "busy-slot-key";
        let (port, stop, handle) = spawn_test_server(
            Some(key.into()),
            BlockingEngine {
                entered: entered_tx,
                release: release_rx,
            },
        );

        let chat_thread = std::thread::spawn(move || {
            let body = r#"{"messages":[{"role":"user","content":"wait"}],"stream":false}"#;
            http_call(
                port,
                &format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        });

        entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let plain_slots = http_call(
            port,
            &format!(
                "GET /slots HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\n\r\n"
            ),
        );
        assert!(plain_slots.starts_with("HTTP/1.1 200 OK"), "{plain_slots}");
        assert!(
            plain_slots.contains("\"is_processing\":true"),
            "{plain_slots}"
        );
        let busy_slots = http_call(
            port,
            &format!(
                "GET /slots?fail_on_no_slot=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\n\r\n"
            ),
        );
        assert!(
            busy_slots.starts_with("HTTP/1.1 503 Service Unavailable"),
            "{busy_slots}"
        );
        assert!(busy_slots.contains("slot busy"), "{busy_slots}");

        // `/tokenize` must answer immediately without blocking behind the active completion.
        let tok_body = r#"{"content":"still responsive","add_special":false}"#;
        let tok = http_call(
            port,
            &format!(
                "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{tok_body}",
                tok_body.len()
            ),
        );
        assert!(tok.starts_with("HTTP/1.1 200 OK"), "{tok}");
        assert!(tok.contains("[0,1]"), "{tok}");

        let _ = release_tx.send(());
        let chat_resp = chat_thread.join().unwrap();
        assert!(chat_resp.starts_with("HTTP/1.1 200 OK"), "{chat_resp}");

        stop.store(true, Ordering::Release);
        handle.join().unwrap();
    }
}
