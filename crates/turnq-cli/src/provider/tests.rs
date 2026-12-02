use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::*;

struct RecordedRequest {
    line: String,
    headers: String,
    body: Value,
}

fn read_request(stream: &mut TcpStream) -> RecordedRequest {
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    let mut headers = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" {
            break;
        }
        assert!(
            !line.is_empty(),
            "HTTP request ended before its header separator"
        );
        headers.push_str(&line);
    }
    let body_size = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .unwrap()
        .1
        .trim()
        .parse::<usize>()
        .unwrap();
    let mut body = vec![0; body_size];
    reader.read_exact(&mut body).unwrap();
    RecordedRequest {
        line,
        headers,
        body: serde_json::from_slice(&body).unwrap(),
    }
}

fn server(
    reply: impl FnOnce(TcpStream) + Send + 'static,
) -> (
    String,
    mpsc::Receiver<RecordedRequest>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let (sender, request) = mpsc::channel();
    let handle = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    // Darwin can inherit the listener's nonblocking mode.
                    stream.set_nonblocking(false).unwrap();
                    sender.send(read_request(&mut stream)).unwrap();
                    reply(stream);
                    return;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "HTTP client did not connect");
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("HTTP listener failed: {error}"),
            }
        }
    });
    (format!("http://{address}/v1/"), request, handle)
}

pub(super) fn test_request(messages: &[Value]) -> Request<'_> {
    Request {
        turn_id: "test",
        messages,
        tools: &[],
        adapter: None,
        max_tokens: None,
        temperature: None,
        seed: None,
        include_usage: false,
        include_reasoning: false,
    }
}

fn reply(stream: &mut TcpStream, status: &str, headers: &str, body: &[u8]) {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n{headers}\r\n",
        body.len()
    )
    .unwrap();
    stream.write_all(body).unwrap();
}

#[test]
fn emits_text_and_assembles_tools_usage_over_http() {
    let (url, recorded, server) = server(|mut stream| {
        let body = concat!(
            ": keep-alive\r\n\r\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Cześć\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"echo\",\"arguments\":\"{\\\"text\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"test\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        );
        reply(
            &mut stream,
            "200 OK",
            "Content-Type: text/event-stream\r\n",
            body.as_bytes(),
        );
    });
    let tools = [json!({"type": "function","function": {"name": "echo"}})];
    let messages = [json!({"role": "user", "content": "hello"})];
    let request = Request {
        tools: &tools,
        include_usage: true,
        max_tokens: Some(12),
        temperature: Some(0.1),
        seed: Some(42),
        ..test_request(&messages)
    };
    let mut text = String::new();
    let completion = Provider::new()
        .generate(
            &Backend::LocalEndpoint { base_url: url },
            "local",
            request,
            &AtomicBool::new(false),
            |delta| {
                if let StreamDelta::Text(delta) = delta {
                    text.push_str(delta);
                }
                Ok(())
            },
        )
        .unwrap();
    server.join().unwrap();
    let sent = recorded.recv().unwrap();
    assert_eq!(sent.line, "POST /v1/chat/completions HTTP/1.1\r\n");
    assert!(sent
        .headers
        .to_ascii_lowercase()
        .contains("accept: text/event-stream"));
    assert_eq!(sent.body["model"], "local");
    assert_eq!(sent.body["stream"], true);
    assert_eq!(sent.body["max_tokens"], 12);
    assert_eq!(sent.body["temperature"], 0.1);
    assert_eq!(sent.body["seed"], 42);
    assert_eq!(sent.body["stream_options"]["include_usage"], true);
    assert_eq!(sent.body["messages"], json!(messages));
    assert_eq!(sent.body["tools"], json!(tools));
    assert!(sent.body.get("lora").is_none());
    assert_eq!(text, "Cześć");
    assert_eq!(completion.tool_calls[0]["id"], "call_1");
    assert_eq!(completion.tool_calls[0]["function"]["name"], "echo");
    assert_eq!(
        completion.tool_calls[0]["function"]["arguments"],
        "{\"text\":\"test\"}"
    );
    assert_eq!(completion.usage.unwrap()["completion_tokens"], 1);
}

#[test]
fn accepts_utf8_split_at_each_byte_and_confirmed_eof() {
    let mut parser = Sse::default();
    let mut completion = CompletionStream::default();
    let mut actual = String::new();
    let frames = concat!(
        "\u{feff}: comment\r\n\r\n",
        "event: message\r",
        "data: {\"choices\":[\r",
        "data: {\"delta\":{\"content\":\"你好🌲\"},\"finish_reason\":\"stop\"}]}\r\r",
        "data: {\"choices\":[],\"usage\":{\"total_tokens\":3}}\n\n",
    );
    for byte in frames.as_bytes().chunks(1) {
        assert!(!parser
            .push(byte, |frame| completion.accept(
                frame,
                false,
                &mut |delta| {
                    if let StreamDelta::Text(text) = delta {
                        actual.push_str(text);
                    }
                    Ok(())
                }
            ))
            .unwrap());
    }
    assert_eq!(actual, "你好🌲");
    assert_eq!(
        completion.finish().unwrap().usage.unwrap()["total_tokens"],
        3
    );
}

#[test]
fn detects_interrupted_stream_and_malformed_data() {
    for (body, code) in [
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            "stream_interrupted",
        ),
        ("data: {typo}\n\n", "provider_protocol"),
    ] {
        let (url, _recorded, server) = server(move |mut stream| {
            reply(
                &mut stream,
                "200 OK",
                "Content-Type: text/event-stream\r\n",
                body.as_bytes(),
            );
        });
        let result = Provider::new().generate(
            &Backend::LocalEndpoint { base_url: url },
            "local",
            test_request(&[]),
            &AtomicBool::new(false),
            |_| Ok(()),
        );
        server.join().unwrap();
        assert_eq!(result.unwrap_err().code, code);
    }
}

#[test]
fn maps_status_codes_and_never_uses_provider_error_body() {
    for (status, code) in [
        ("401 Unauthorized", "auth"),
        ("403 Forbidden", "auth"),
        ("402 Payment Required", "insufficient_credits"),
        ("404 Not Found", "endpoint_or_model"),
        ("429 Too Many Requests", "rate_limited"),
        ("502 Bad Gateway", "server_error"),
    ] {
        let (url, _recorded, server) = server(move |mut stream| {
            reply(
                &mut stream,
                status,
                "Retry-After: 20\r\n",
                b"sensitive error body",
            );
        });
        let result = Provider::new().generate(
            &Backend::OpenAi {
                base_url: url,
                api_key_env: None,
            },
            "remote",
            test_request(&[]),
            &AtomicBool::new(false),
            |_| Ok(()),
        );
        server.join().unwrap();
        let error = result.unwrap_err();
        assert_eq!(error.code, code);
        assert!(!error.message.contains("sensitive error body"));
        if code == "rate_limited" {
            assert_eq!(error.retry_after.as_deref(), Some("20"));
        }
    }
}

#[test]
fn distinguishes_exhausted_credit_from_transient_throttling_without_echoing_details() {
    let (url, _recorded, server) = server(|mut stream| {
        reply(
            &mut stream,
            "429 Too Many Requests",
            "Retry-After: 20\r\n",
            br#"{"error":{"code":"insufficient_quota","message":"secret-account-id"}}"#,
        );
    });
    let error = Provider::new()
        .generate(
            &Backend::OpenAi {
                base_url: url,
                api_key_env: None,
            },
            "remote",
            test_request(&[]),
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .unwrap_err();
    server.join().unwrap();
    assert_eq!(error.code, "insufficient_credits");
    assert!(error.retry_after.is_none());
    assert!(!error.message.contains("secret-account-id"));
}

#[test]
fn cancellation_drops_an_open_response() {
    let (url, _recorded, server) = server(|mut stream| {
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 10000\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n")
            .unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        // Cancellation must close the stream while the client remains alive.
        assert_eq!(
            stream
                .read(&mut [0])
                .expect("observe a client disconnect before the read deadline"),
            0
        );
    });
    let cancel = AtomicBool::new(false);
    let start = Instant::now();
    let mut received = String::new();
    let mut provider = Provider::new();
    let result = provider.generate(
        &Backend::LocalEndpoint { base_url: url },
        "local",
        test_request(&[]),
        &cancel,
        |delta| {
            if let StreamDelta::Text(delta) = delta {
                received.push_str(delta);
            }
            cancel.store(true, Ordering::Relaxed);
            Ok(())
        },
    );
    assert_eq!(result.unwrap_err().code, "cancelled");
    assert_eq!(received, "first");
    assert!(start.elapsed() < Duration::from_secs(1));
    server.join().unwrap();
    drop(provider);
}

#[test]
fn normalized_urls_require_tls_or_loopback_and_reject_credentials() {
    let url = Endpoint::new("https://example.com/encoded%20space/v1///", false).unwrap();
    assert_eq!(
        url.url.as_str(),
        "https://example.com/encoded%20space/v1/chat/completions"
    );
    assert!(Endpoint::new("http://[::1]:8000", true).is_ok());
    assert!(Endpoint::new("http://localhost:8000", true).is_ok());
    for bad in [
        "http://example.com/v1",
        "https://password@example.com",
        "https://example.com?v=1",
        "https://example.com/v1#extra",
        "mailto:example@example.com",
    ] {
        assert!(Endpoint::new(bad, false).is_err(), "{bad}");
    }
    assert!(Endpoint::new("https://example.com/v1", true).is_err());
    let local_address: SocketAddr = "127.0.0.1:8000".parse().unwrap();
    assert!(Endpoint::new(&format!("http://{local_address}"), true).is_ok());
}

#[test]
fn rejects_redirects_before_forwarding_messages() {
    let second = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    second.set_nonblocking(true).unwrap();
    let destination = second.local_addr().unwrap();
    let (url, _recorded, server) = server(move |mut stream| {
        reply(
            &mut stream,
            "307 Temporary Redirect",
            &format!("Location: http://{destination}/v1/chat/completions\r\n"),
            b"",
        );
    });
    let result = Provider::new().generate(
        &Backend::OpenAi {
            base_url: url,
            api_key_env: None,
        },
        "remote",
        test_request(&[json!({"role": "user", "content": "private"})]),
        &AtomicBool::new(false),
        |_| Ok(()),
    );
    server.join().unwrap();
    assert_eq!(result.unwrap_err().code, "provider_request");
    assert_eq!(
        second.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

mod native;

#[test]
#[cfg(unix)]
fn managed_jobs_share_one_process_and_can_cancel_while_queued() {
    use std::{fs, os::unix::fs::symlink, path::Path};

    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let mut random = [0; 8];
    getrandom::fill(&mut random).unwrap();
    let fixture = Fixture(
        std::env::temp_dir().join(format!("turnq-shared-{:x}", u64::from_ne_bytes(random))),
    );
    fs::create_dir(&fixture.0).unwrap();
    let engine = fixture.0.join("engine");
    symlink(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama_routing.py"),
        &engine,
    )
    .unwrap();
    let model_file = fixture.0.join("base.gguf");
    let adapter_file = fixture.0.join("style.gguf");
    fs::write(&model_file, b"GGUF fixture").unwrap();
    fs::write(&adapter_file, b"GGUF fixture").unwrap();
    let backend = Backend::Llama {
        engine,
        model_file,
        model_digest: None,
        context_tokens: 1024,
        adapters: vec![LocalAdapter {
            alias: "style".into(),
            path: adapter_file,
            digest: None,
            base_digest: None,
        }],
        options: LlamaOptions::default(),
    };
    let messages = [json!({"role":"user","content":"parent"})];
    let child_messages = [json!({"role":"user","content":"child"})];
    let mut parent = Provider::new();
    let cancel = AtomicBool::new(false);
    let mut request = test_request(&messages);
    request.adapter = Some(("style", 0.6));
    parent
        .generate(&backend, "base", request, &cancel, |_| Ok(()))
        .unwrap();
    let endpoint = {
        let connection = parent.worker.as_ref().unwrap().try_connection().unwrap();
        connection
            .managed
            .as_ref()
            .unwrap()
            .endpoint()
            .url
            .socket_addrs(|| None)
            .unwrap()[0]
    };
    let mut child = Provider::for_backend(&backend, "base");
    let mut sibling = Provider::for_backend(&backend, "base");
    thread::scope(|scope| {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (finish_tx, finish_rx) = mpsc::channel();
        let backend_ref = &backend;
        let cancel_ref = &cancel;
        scope.spawn(move || {
            child
                .generate(
                    backend_ref,
                    "base",
                    test_request(&child_messages),
                    cancel_ref,
                    |_| {
                        entered_tx.send(()).unwrap();
                        finish_rx.recv_timeout(Duration::from_secs(8)).unwrap();
                        Ok(())
                    },
                )
                .unwrap();
        });
        entered_rx.recv_timeout(Duration::from_secs(8)).unwrap();
        parent.stop(); // The live job still owns its server.
        let queued_cancel = &AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(60));
                queued_cancel.store(true, Ordering::Relaxed);
            });
            let start = Instant::now();
            let error = sibling
                .generate(
                    &backend,
                    "base",
                    test_request(&messages),
                    queued_cancel,
                    |_| Ok(()),
                )
                .unwrap_err();
            assert_eq!(error.code, "cancelled");
            assert!(start.elapsed() < Duration::from_secs(2));
        });
        finish_tx.send(()).unwrap();
    });
    sibling
        .generate(&backend, "base", test_request(&messages), &cancel, |_| {
            Ok(())
        })
        .unwrap();
    let log = fs::read_to_string(fixture.0.join("requests.jsonl")).unwrap();
    let requests: Vec<Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(requests.len(), 3); // The cancelled waiter never sent a request.
    assert!(requests.iter().all(|row| row["pid"] == requests[0]["pid"]));
    // Request 0: startup with style=0.6 -> flush KV (cache_prompt=false).
    // Request 1: adapter switched to off (scale=0.0) -> flush KV (cache_prompt=false).
    // Request 2: same adapter state (off) -> reuse KV prefix (cache_prompt=true).
    assert_eq!(requests[0]["body"]["cache_prompt"], false);
    assert_eq!(requests[1]["body"]["cache_prompt"], false);
    assert_eq!(requests[2]["body"]["cache_prompt"], true);
    assert_eq!(requests[0]["body"]["lora"][0]["scale"], 0.6);
    assert_eq!(requests[1]["body"]["lora"][0]["scale"], 0.0);
    assert_eq!(
        requests[1]["body"]["messages"],
        json!([{"role":"user","content":"child"}])
    );
    drop(sibling);
    assert!(TcpStream::connect_timeout(&endpoint, Duration::from_millis(250)).is_err());
}

mod vault_auth;
