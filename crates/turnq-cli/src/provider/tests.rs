use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::*;
use crate::config::Thinking;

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

impl Provider {
    fn generate(
        &mut self,
        backend: &Backend,
        model: &str,
        request: Request<'_>,
        cancel: &AtomicBool,
        emit: impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        self.generate_with_status(backend, model, request, cancel, None, emit)
    }
}

fn local(base_url: String) -> Backend {
    Backend::LocalEndpoint {
        base_url,
        api_key_env: None,
        reasoning_effort: false,
        vision: None,
        allow_remote: false,
        adapters: Vec::new(),
    }
}

fn test_request(messages: &[Value]) -> Request<'_> {
    Request {
        messages,
        tools: &[],
        adapter: None,
        max_tokens: None,
        temperature: None,
        presence_penalty: None,
        dry_multiplier: None,
        seed: None,
        include_usage: false,
        include_reasoning: false,
        thinking: Thinking::Auto,
        preserve_thinking: None,
        model_family: crate::hardware::ModelFamily::Other,
        reasoning_budget_tokens: None,
        loop_guard: false,
        escape_control_tags: false,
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
            &local(url),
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
    assert!(sent.body.get("chat_template_kwargs").is_none());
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
            &local(url),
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
            &local(url),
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
            &local(url),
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
    let result = provider.generate(&local(url), "local", test_request(&[]), &cancel, |delta| {
        if let StreamDelta::Text(delta) = delta {
            received.push_str(delta);
        }
        cancel.store(true, Ordering::Relaxed);
        Ok(())
    });
    assert_eq!(result.unwrap_err().code, "cancelled");
    assert_eq!(received, "first");
    assert!(start.elapsed() < Duration::from_secs(1));
    server.join().unwrap();
    drop(provider);
}

#[test]
fn urls_are_normalized_and_allow_loopback_and_private_lan() {
    let url = Endpoint::new("http://localhost:8000/encoded%20space/v1///").unwrap();
    assert_eq!(
        url.url.as_str(),
        "http://localhost:8000/encoded%20space/v1/chat/completions"
    );
    for ok in [
        "http://[::1]:8000",
        "https://127.0.0.1:8443/v1",
        "http://192.168.1.20:8080/v1",
        "http://10.0.0.5:1234/v1",
        "http://172.16.0.10:8080/v1",
        "http://169.254.1.2:8080/v1",
        "http://[fd00::1]:8080/v1",
        "http://[fe80::1]:8080/v1",
        "http://macbook-pro.local:8080/v1",
    ] {
        assert!(Endpoint::new(ok).is_ok(), "{ok}");
    }
    let local_address: SocketAddr = "127.0.0.1:8000".parse().unwrap();
    assert!(Endpoint::new(&format!("http://{local_address}")).is_ok());
    for bad in [
        "http://example.com/v1",
        "https://example.com/v1",
        "http://100.64.0.1:8080/v1",
        "http://.local:8080/v1",
        "http://host..local:8080/v1",
        "http://password@localhost:8000",
        "http://localhost:8000?v=1",
        "http://localhost:8000/v1#extra",
        "mailto:example@example.com",
    ] {
        assert!(Endpoint::new(bad).is_err(), "{bad}");
    }
    assert!(Endpoint::new_with_policy("https://example.com/v1", true).is_ok());
    assert!(Endpoint::new_with_policy("http://example.com/v1", true).is_err());
}

#[test]
fn cloud_profiles_send_the_thinking_level_as_reasoning_effort() {
    for (cloud, thinking, expected) in [
        (true, Thinking::Low, json!("low")),
        (true, Thinking::Medium, json!("medium")),
        (true, Thinking::High, json!("high")),
        (true, Thinking::XHigh, json!("xhigh")),
        (true, Thinking::On, Value::Null),
        (true, Thinking::Off, Value::Null),
        (true, Thinking::Auto, Value::Null),
        (false, Thinking::High, Value::Null),
    ] {
        let (url, recorded, server) = server(|mut stream| {
            let body = concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n",
            );
            reply(
                &mut stream,
                "200 OK",
                "Content-Type: text/event-stream\r\n",
                body.as_bytes(),
            );
        });
        let backend = Backend::LocalEndpoint {
            base_url: url,
            api_key_env: None,
            reasoning_effort: cloud,
            vision: None,
            allow_remote: false,
            adapters: Vec::new(),
        };
        let messages = [json!({"role": "user", "content": "hello"})];
        let request = Request {
            thinking,
            ..test_request(&messages)
        };
        Provider::new()
            .generate(&backend, "cloud", request, &AtomicBool::new(false), |_| {
                Ok(())
            })
            .unwrap();
        server.join().unwrap();
        let sent = recorded.recv().unwrap();
        assert_eq!(
            sent.body["reasoning_effort"], expected,
            "{cloud} {thinking:?}"
        );
    }
}

#[test]
fn thinking_switch_travels_with_the_request_and_reasoning_stays_apart_from_the_reply() {
    for (thinking, include_reasoning, kwargs, budget) in [
        (
            Thinking::Low,
            true,
            json!({"enable_thinking": true, "reasoning_effort": "low"}),
            json!(1024),
        ),
        (
            Thinking::Medium,
            true,
            json!({"enable_thinking": true, "reasoning_effort": "medium"}),
            json!(2048),
        ),
        (
            Thinking::High,
            true,
            json!({"enable_thinking": true, "reasoning_effort": "xhigh"}),
            json!(4096),
        ),
        (
            Thinking::XHigh,
            true,
            json!({"enable_thinking": true, "reasoning_effort": "xhigh"}),
            json!(8192),
        ),
        (
            Thinking::On,
            true,
            json!({"enable_thinking": true}),
            json!(4096),
        ),
        (
            Thinking::Off,
            false,
            json!({"enable_thinking": false}),
            json!(0),
        ),
        (Thinking::Auto, true, Value::Null, Value::Null),
    ] {
        let (url, recorded, server) = server(|mut stream| {
            let body = concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"weigh \",\"reasoning\":\"ignored\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"options\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"42\"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n",
            );
            reply(
                &mut stream,
                "200 OK",
                "Content-Type: text/event-stream\r\n",
                body.as_bytes(),
            );
        });
        let messages = [json!({"role": "user", "content": "hello"})];
        let request = Request {
            thinking,
            include_reasoning,
            ..test_request(&messages)
        };
        let (mut text, mut reasoning) = (String::new(), String::new());
        let completion = Provider::new()
            .generate(
                &local(url),
                "local",
                request,
                &AtomicBool::new(false),
                |delta| {
                    match delta {
                        StreamDelta::Text(delta) => text.push_str(delta),
                        StreamDelta::ReasoningDelta(delta) => reasoning.push_str(delta),
                        StreamDelta::ToolCallProgress(_) => {}
                    }
                    Ok(())
                },
            )
            .unwrap();
        server.join().unwrap();
        let sent = recorded.recv().unwrap();
        assert_eq!(sent.body["chat_template_kwargs"], kwargs);
        assert_eq!(sent.body["reasoning_budget_tokens"], budget);
        assert_eq!(text, "42");
        assert_eq!(
            reasoning,
            if include_reasoning {
                "weigh options"
            } else {
                ""
            }
        );
        assert!(!completion.truncated);
        assert!(completion.tokens_per_second.is_none());
    }
}

#[test]
fn qwen4_template_kwargs_map_medium_to_high_and_carry_preserve_thinking() {
    let qwen4 = crate::hardware::ModelFamily::KernQwen4;
    assert_eq!(
        Thinking::Medium.template_kwargs_for(qwen4, Some(true)),
        Some(json!({
            "enable_thinking": true,
            "reasoning_effort": "high",
            "preserve_thinking": true
        }))
    );
    assert_eq!(
        Thinking::High.template_kwargs_for(qwen4, Some(true)),
        Some(json!({
            "enable_thinking": true,
            "reasoning_effort": "high",
            "preserve_thinking": true
        }))
    );
    assert_eq!(
        Thinking::XHigh.template_kwargs_for(qwen4, Some(true)),
        Some(json!({
            "enable_thinking": true,
            "reasoning_effort": "xhigh",
            "preserve_thinking": true
        }))
    );
    assert_eq!(
        Thinking::On.template_kwargs_for(qwen4, Some(false)),
        Some(json!({
            "enable_thinking": true,
            "preserve_thinking": false
        }))
    );
    assert_eq!(
        Thinking::Off.template_kwargs_for(qwen4, Some(true)),
        Some(json!({
            "enable_thinking": false,
            "preserve_thinking": true
        }))
    );
    assert_eq!(
        Thinking::Off.template_kwargs_for(qwen4, Some(false)),
        Some(json!({
            "enable_thinking": false,
            "preserve_thinking": false
        }))
    );
    assert_eq!(
        Thinking::Auto.template_kwargs_for(qwen4, Some(true)),
        Some(json!({"preserve_thinking": true}))
    );
}

#[test]
fn reports_a_reply_cut_at_the_output_limit_and_the_engine_decode_speed() {
    let mut completion = CompletionStream::default();
    let mut emit = |_: StreamDelta<'_>| Ok(());
    for frame in [
        r#"{"choices":[{"index":0,"delta":{"content":"partial"}}]}"#,
        r#"{"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8},"timings":{"predicted_per_second":41.5}}"#,
    ] {
        completion
            .accept(frame.as_bytes(), false, &mut emit)
            .unwrap();
    }
    let completion = completion.finish().unwrap();
    assert!(completion.truncated);
    assert_eq!(completion.tokens_per_second, Some(41.5));
    assert_eq!(completion.usage.unwrap()["prompt_tokens"], 12);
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
        &local(url),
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
    let mut child = Provider::new();
    let mut sibling = Provider::new();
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
    // llama-server drops a slot's cache itself when the LoRA scales change.
    assert!(requests
        .iter()
        .all(|row| row["body"]["cache_prompt"] == true));
    assert_eq!(requests[0]["body"]["lora"][0]["scale"], 0.6);
    assert_eq!(requests[1]["body"]["lora"][0]["scale"], 0.0);
    assert_eq!(
        requests[1]["body"]["messages"],
        json!([{"role":"user","content":"child"}])
    );
    drop(sibling);
    assert!(TcpStream::connect_timeout(&endpoint, Duration::from_millis(250)).is_err());
}

#[test]
fn thinking_on_picks_the_budget_by_task_type() {
    assert_eq!(Thinking::On.reasoning_budget_tokens(None, true), Some(1024));
    assert_eq!(
        Thinking::On.reasoning_budget_tokens(None, false),
        Some(4096)
    );
    // A short step keeps a quarter of its output for the reply or tool call.
    assert_eq!(
        Thinking::On.reasoning_budget_tokens(Some(768), false),
        Some(576)
    );
    assert_eq!(
        Thinking::On.reasoning_budget_tokens(Some(8192), true),
        Some(1024)
    );
    for has_tools in [true, false] {
        assert_eq!(
            Thinking::Auto.reasoning_budget_tokens(None, has_tools),
            None
        );
        assert_eq!(
            Thinking::Off.reasoning_budget_tokens(None, has_tools),
            Some(0)
        );
        assert_eq!(
            Thinking::High.reasoning_budget_tokens(None, has_tools),
            Some(4096)
        );
        assert_eq!(
            Thinking::XHigh.reasoning_budget_tokens(None, has_tools),
            Some(8192)
        );
    }
}

#[test]
fn explicit_reasoning_budget_override_travels_in_request_body() {
    let (url, recorded, server) = server(|mut stream| {
        let body = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"WINNER: A\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        reply(
            &mut stream,
            "200 OK",
            "Content-Type: text/event-stream\r\n",
            body.as_bytes(),
        );
    });
    let messages = [json!({"role": "user", "content": "compare A and B"})];
    let request = Request {
        max_tokens: Some(4096),
        temperature: Some(0.0),
        seed: Some(42),
        thinking: Thinking::On,
        reasoning_budget_tokens: Some(256),
        ..test_request(&messages)
    };
    Provider::new()
        .generate(
            &local(url),
            "local",
            request,
            &AtomicBool::new(false),
            |_| Ok(()),
        )
        .unwrap();
    server.join().unwrap();
    let sent = recorded.recv().unwrap();
    assert_eq!(sent.body["max_tokens"], json!(4096));
    assert_eq!(sent.body["reasoning_budget_tokens"], json!(256));
    assert_eq!(sent.body["seed"], json!(42));
}

#[test]
fn vision_from_props_reads_llama_server_modalities() {
    let reply = |status: &str, body: &str| {
        format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\r\n{body}").into_bytes()
    };
    let off = r#"{"modalities":{"vision":false}}"#;
    assert_eq!(vision_from_props(&reply("200 OK", off)), Some(false));
    assert_eq!(
        vision_from_props(&reply("200 OK", r#"{"modalities":{"vision":true}}"#)),
        Some(true)
    );
    let chunked = format!("1f\r\n{off}\r\n0\r\n\r\n");
    assert_eq!(vision_from_props(&reply("200 OK", &chunked)), Some(false));
    assert_eq!(vision_from_props(&reply("404 Not Found", off)), None);
    assert_eq!(
        vision_from_props(&reply("200 OK", r#"{"model":"x"}"#)),
        None
    );
}

#[test]
fn endpoint_without_vision_setting_asks_props_once() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut request_line = String::new();
        reader.read_line(&mut request_line).unwrap();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                break;
            }
        }
        let body = r#"{"modalities":{"vision":false}}"#;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        request_line
    });
    let backend = local(base_url.clone());
    assert!(!backend.supports_vision());
    assert_eq!(server.join().unwrap(), "GET /props HTTP/1.1\r\n");
    assert!(!backend.supports_vision(), "the answer is cached");
    let overridden = Backend::LocalEndpoint {
        base_url,
        api_key_env: None,
        reasoning_effort: false,
        vision: Some(true),
        allow_remote: false,
        adapters: Vec::new(),
    };
    assert!(overridden.supports_vision());
}

/// Answers one `/props` request per reply, on 127.0.0.1 only, and returns the requests.
fn props_server(replies: Vec<&'static str>) -> (u16, thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        replies
            .into_iter()
            .map(|reply| {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    head.push_str(&line);
                }
                stream.write_all(reply.as_bytes()).unwrap();
                head
            })
            .collect()
    });
    (port, server)
}

const PROPS_NOT_FOUND: &str =
    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
const PROPS_TEXT_ONLY: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 31\r\nConnection: close\r\n\r\n{\"modalities\":{\"vision\":false}}";

#[test]
fn endpoint_vision_asks_again_once_the_answer_is_old() {
    let (port, server) = props_server(vec![PROPS_NOT_FOUND, PROPS_TEXT_ONLY]);
    let base_url = format!("http://127.0.0.1:{port}/v1");
    assert_eq!(endpoint_vision(&base_url, None, Duration::ZERO), None);
    assert_eq!(
        endpoint_vision(&base_url, None, Duration::ZERO),
        Some(false)
    );
    assert_eq!(server.join().unwrap().len(), 2);
}

#[test]
fn endpoint_vision_sends_the_api_key_and_tries_every_localhost_address() {
    std::env::set_var("TURNQ_TEST_PROPS_KEY", "props-secret");
    let (port, server) = props_server(vec![PROPS_TEXT_ONLY]);
    let base_url = format!("http://localhost:{port}/v1");
    assert_eq!(
        endpoint_vision(&base_url, Some("TURNQ_TEST_PROPS_KEY"), Duration::ZERO),
        Some(false)
    );
    let requests = server.join().unwrap();
    assert!(requests[0].contains("\r\nAuthorization: Bearer props-secret\r\n"));
}

#[test]
fn endpoint_that_does_not_answer_props_keeps_images_on() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    drop(listener);
    assert!(local(base_url).supports_vision());
}

#[test]
fn configured_vision_is_purely_local_and_explicit() {
    let llama = |extra_args: Vec<String>| Backend::Llama {
        engine: PathBuf::from("llama-server"),
        model_file: PathBuf::from("model.gguf"),
        model_digest: None,
        context_tokens: 32_768,
        adapters: Vec::new(),
        options: LlamaOptions {
            extra_args,
            ..LlamaOptions::default()
        },
    };
    assert!(!llama(Vec::new()).configured_vision());
    assert!(llama(vec!["--mmproj".into(), "mmproj.gguf".into()]).configured_vision());
    assert!(!llama(vec![
        "--mmproj".into(),
        "mmproj.gguf".into(),
        "--no-mmproj".into()
    ])
    .configured_vision());

    let endpoint = |vision: Option<bool>| Backend::LocalEndpoint {
        base_url: "http://127.0.0.1:9/v1".into(),
        api_key_env: None,
        reasoning_effort: false,
        vision,
        allow_remote: false,
        adapters: Vec::new(),
    };
    assert!(!endpoint(None).configured_vision());
    assert!(!endpoint(Some(false)).configured_vision());
    assert!(endpoint(Some(true)).configured_vision());
    assert!(!Backend::Demo.configured_vision());
}
