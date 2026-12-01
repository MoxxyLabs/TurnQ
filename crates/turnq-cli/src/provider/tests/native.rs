use super::*;

fn send_events(mut stream: TcpStream, events: &[Value]) {
    let events = events
        .iter()
        .map(|event| {
            format!(
                "event: {}\r\ndata: {event}\r\n\r\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect::<String>();
    reply(
        &mut stream,
        "200 OK",
        "Content-Type: text/event-stream\r\n",
        events.as_bytes(),
    );
}

fn capture(
    api: HttpApi,
    request: &Request<'_>,
    events: Vec<Value>,
) -> (
    Result<Completion, Error>,
    RecordedRequest,
    Vec<(String, String)>,
) {
    let (url, received, server) = server(move |stream| send_events(stream, &events));
    let endpoint = Endpoint::for_api(&url, false, api).unwrap();
    let transport = Transport::new().unwrap();
    let body = match api {
        HttpApi::Chat => chat_body("fixture-model", request),
        HttpApi::Responses => responses::body("fixture-model", request).unwrap(),
        HttpApi::Anthropic => anthropic::body("fixture-model", request).unwrap(),
    };
    let mut output = Vec::new();
    let result = transport.runtime.block_on(stream_request(
        &transport,
        HttpRequest {
            api,
            endpoint: &endpoint,
            key: Some("fixture-key"),
            vault_auth: None,
            body,
            include_reasoning: request.include_reasoning,
        },
        &AtomicBool::new(false),
        &mut |event| {
            let (kind, text) = match event {
                StreamDelta::Text(text) => ("text", text),
                StreamDelta::ReasoningStarted => ("started", ""),
                StreamDelta::ReasoningDelta(text) => ("reasoning", text),
                StreamDelta::ReasoningSummary(text) => ("summary", text),
            };
            output.push((kind.to_owned(), text.to_owned()));
            Ok(())
        },
    ));
    server.join().unwrap();
    (result, received.recv().unwrap(), output)
}

fn echo_definition() -> Value {
    json!({"type":"function", "function": {
        "name":"echo", "description":"Echo input",
        "parameters":{"type":"object","properties":{"text":{"type":"string"}}}
    }})
}

#[test]
fn responses_uses_public_summary_events_and_round_trips_tool_calls() {
    let input = [
        json!({"role":"system","content":"Use plain language"}),
        json!({"role":"user","content":"Echo the input"}),
    ];
    let tools = [echo_definition()];
    let request = Request {
        tools: &tools,
        include_reasoning: true,
        max_tokens: Some(4096),
        ..test_request(&input)
    };
    let response_items = json!([
        {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque-openai-secret"},
        {"type":"function_call","id":"fc_1","call_id":"call_1","name":"echo","arguments":"{\"text\":\"hi\"}","status":"completed"}
    ]);
    let (completion, sent, output) = capture(
        HttpApi::Responses,
        &request,
        vec![
            json!({"type":"response.output_item.added", "item":{"type":"reasoning","id":"rs_1","summary":[]}}),
            json!({"type":"response.reasoning_text.delta", "delta":"private-looking field"}),
            json!({"type":"response.reasoning_summary_text.delta","delta":"Check the input."}),
            json!({"type":"response.function_call_arguments.delta", "delta":"{\"text\":"}),
            json!({"type":"response.function_call_arguments.delta", "delta":"\"hi\"}"}),
            json!({"type":"response.completed", "response":{"output":response_items,"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}),
        ],
    );
    assert_eq!(sent.line, "POST /v1/responses HTTP/1.1\r\n");
    assert!(sent
        .headers
        .to_ascii_lowercase()
        .contains("authorization: bearer fixture-key"));
    assert_eq!(sent.body["input"], json!(input));
    assert_eq!(sent.body["max_output_tokens"], 4096);
    assert_eq!(sent.body["reasoning"]["summary"], "auto");
    assert_eq!(sent.body["reasoning"]["effort"], "low");
    assert_eq!(sent.body["store"], false);
    assert_eq!(sent.body["tools"][0]["name"], "echo");
    assert_eq!(sent.body["tools"][0]["strict"], false);
    assert_eq!(
        output,
        [
            ("started".into(), "".into()),
            ("summary".into(), "Check the input.".into())
        ]
    );
    let completion = completion.unwrap();
    assert_eq!(completion.usage, Some(token_usage(10, 5)));
    assert_eq!(completion.tool_calls[0]["id"], "call_1");
    assert_eq!(
        completion.tool_calls[0]["function"]["arguments"],
        "{\"text\":\"hi\"}"
    );

    let current = [
        input[0].clone(),
        input[1].clone(),
        json!({"role":"assistant", "content":null, NATIVE_ASSISTANT:completion.native_assistant}),
        json!({"role":"tool","tool_call_id":"call_1","content":"hi"}),
    ];
    let continuation = Request {
        messages: &current,
        ..request
    };
    let (completion, sent, output) = capture(
        HttpApi::Responses,
        &continuation,
        vec![
            json!({"type":"response.output_text.delta","delta":"The result"}),
            json!({"type":"response.output_text.delta","delta":" is hi."}),
            json!({"type":"response.completed", "response":{"output":[],"usage":{"input_tokens":16,"output_tokens":4}}}),
        ],
    );
    assert_eq!(
        sent.body["input"][2]["encrypted_content"],
        "opaque-openai-secret"
    );
    assert_eq!(sent.body["input"][3]["call_id"], "call_1");
    assert_eq!(
        sent.body["input"][4],
        json!({"type":"function_call_output", "call_id":"call_1", "output":"hi"})
    );
    assert_eq!(
        output,
        [
            ("text".into(), "The result".into()),
            ("text".into(), " is hi.".into())
        ]
    );
    assert!(completion.unwrap().native_assistant.is_none());
}

#[test]
fn anthropic_preserves_signed_and_redacted_blocks_for_a_tool_follow_up() {
    let messages = [
        json!({"role":"system","content":"Use plain language"}),
        json!({"role":"user","content":"Echo the input"}),
    ];
    let tools = [echo_definition()];
    let request = Request {
        tools: &tools,
        include_reasoning: true,
        max_tokens: Some(8192),
        ..test_request(&messages)
    };
    let start = json!({"type":"message_start", "message":{
        "content":[], "usage":{"input_tokens":10, "cache_read_input_tokens":3, "cache_creation_input_tokens":2, "output_tokens":1},
    }});
    let (completion, sent, output) = capture(
        HttpApi::Anthropic,
        &request,
        vec![
            start.clone(),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            json!({"type":"ping"}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"First examine the data."}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed-private-state"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"redacted-private-state"}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"echo","input":{}}}),
            json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"text\":"}}),
            json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"hi\"}"}}),
            json!({"type":"content_block_stop","index":2}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}),
            json!({"type":"message_stop"}),
        ],
    );
    assert_eq!(sent.line, "POST /v1/messages HTTP/1.1\r\n");
    let headers = sent.headers.to_ascii_lowercase();
    assert!(headers.contains("x-api-key: fixture-key"));
    assert!(headers.contains("anthropic-version: 2026-10-21"));
    assert!(!headers.contains("authorization:"));
    assert_eq!(sent.body["system"], "Use plain language");
    assert_eq!(sent.body["max_tokens"], 8192);
    assert_eq!(
        sent.body["thinking"],
        json!({"type":"adaptive","display":"summarized"})
    );
    assert_eq!(sent.body["tools"][0]["input_schema"]["type"], "object");
    assert_eq!(
        sent.body["messages"][0]["content"][0]["text"],
        "Echo the input"
    );
    assert_eq!(
        output,
        [
            ("started".into(), "".into()),
            ("summary".into(), "First examine the data.".into())
        ]
    );
    let completion = completion.unwrap();
    assert_eq!(completion.usage, Some(token_usage(15, 7)));
    assert_eq!(completion.tool_calls[0]["id"], "toolu_1");
    assert_eq!(
        completion.tool_calls[0]["function"]["arguments"],
        "{\"text\":\"hi\"}"
    );

    let current = [
        messages[0].clone(),
        messages[1].clone(),
        json!({"role":"assistant", "content":null, NATIVE_ASSISTANT:completion.native_assistant}),
        json!({"role":"tool","tool_call_id":"toolu_1","content":"hi"}),
    ];
    let continuation = Request {
        messages: &current,
        ..request
    };
    let (completion, sent, output) = capture(
        HttpApi::Anthropic,
        &continuation,
        vec![
            start,
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The result is hi."}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":8}}),
            json!({"type":"message_stop"}),
        ],
    );
    let assistant = &sent.body["messages"][1]["content"];
    assert_eq!(
        assistant[0],
        json!({"type":"thinking","thinking":"First examine the data.","signature":"signed-private-state"})
    );
    assert_eq!(
        assistant[1],
        json!({"type":"redacted_thinking","data":"redacted-private-state"})
    );
    assert_eq!(assistant[2]["input"], json!({"text":"hi"}));
    assert_eq!(
        sent.body["messages"][2],
        json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"hi"}]})
    );
    assert_eq!(output, [("text".into(), "The result is hi.".into())]);
    assert!(completion.unwrap().native_assistant.is_none());
}

#[test]
fn native_terminal_events_are_required_and_reasoning_is_opt_in() {
    let messages = [json!({"role":"user", "content":"prompt"})];
    let request = test_request(&messages);

    let (result, sent, output) = capture(
        HttpApi::Responses,
        &request,
        vec![
            json!({"type":"response.output_item.added","item":{"type":"reasoning"}}),
            json!({"type":"response.reasoning_summary_text.delta","delta":"hidden by default"}),
            json!({"type":"response.output_text.delta","delta":"partial"}),
        ],
    );
    assert!(sent.body.get("reasoning").is_none());
    assert_eq!(result.unwrap_err().code, "stream_interrupted");
    assert_eq!(output, [("text".into(), "partial".into())]);

    let (result, sent, output) = capture(
        HttpApi::Anthropic,
        &request,
        vec![
            json!({"type":"message_start","message":{"content":[]}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hidden by default"}}),
            json!({"type":"content_block_stop","index":0}),
        ],
    );
    assert!(sent.body.get("thinking").is_none());
    assert_eq!(result.unwrap_err().code, "stream_interrupted");
    assert!(output.is_empty());

    let (result, _, output) = capture(
        HttpApi::Responses,
        &request,
        vec![
            json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}),
        ],
    );
    assert_eq!(result.unwrap_err().code, "output_limit");
    assert!(output.is_empty());

    let (result, _, output) = capture(
        HttpApi::Anthropic,
        &request,
        vec![
            json!({"type":"error","error":{"type":"overloaded_error","message":"provider-secret-like details"}}),
        ],
    );
    let error = result.unwrap_err();
    assert_eq!(error.code, "server_error");
    assert!(!error.message.contains("provider-secret-like"));
    assert!(output.is_empty());
}

#[test]
fn local_compatible_reasoning_is_public_only_and_does_not_change_the_request() {
    let mut stream = CompletionStream::default();
    let frame = r#"{"choices":[{"index":0,"delta":{"reasoning_content":"detail","reasoning":"duplicate","content":"answer"}}]}"#;
    let mut observed = Vec::new();
    stream
        .accept(frame.as_bytes(), true, &mut |delta| {
            observed.push(match delta {
                StreamDelta::ReasoningDelta(text) => format!("reasoning:{text}"),
                StreamDelta::Text(text) => format!("text:{text}"),
                _ => panic!("unexpected event"),
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(observed, ["reasoning:detail", "text:answer"]);

    let mut plain = CompletionStream::default();
    plain
        .accept(frame.as_bytes(), false, &mut |delta| {
            assert_eq!(delta, StreamDelta::Text("answer"));
            Ok(())
        })
        .unwrap();
    let messages = [json!({"role":"user","content":"prompt"})];
    let request = test_request(&messages);
    let with_reasoning = Request {
        include_reasoning: true,
        ..request
    };
    assert_eq!(
        chat_body("model", &request),
        chat_body("model", &with_reasoning)
    );
}

#[test]
fn cancel_closes_both_native_http_streams_while_the_client_lives() {
    for (api, first_events) in [
        (
            HttpApi::Responses,
            vec![json!({"type":"response.output_text.delta", "delta":"first"})],
        ),
        (
            HttpApi::Anthropic,
            vec![
                json!({"type":"message_start", "message":{"content":[]}}),
                json!({"type":"content_block_start", "index":0, "content_block":{"type":"text","text":"first"}}),
            ],
        ),
    ] {
        let (url, _request, server) = server(move |mut stream| {
            stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 8192\r\n\r\n"
            ).unwrap();
            for event in first_events {
                write!(stream, "data: {event}\r\n\r\n").unwrap();
            }
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(
                stream
                    .read(&mut [0])
                    .expect("observe the native client disconnect"),
                0
            );
        });
        let transport = Transport::new().unwrap();
        let endpoint = Endpoint::for_api(&url, false, api).unwrap();
        let cancel = AtomicBool::new(false);
        let result = transport.runtime.block_on(wait_or_cancel(
            stream_request(
                &transport,
                HttpRequest {
                    api,
                    endpoint: &endpoint,
                    key: Some("fixture-key"),
                    vault_auth: None,
                    body: json!({"model":"fixture","stream":true}),
                    include_reasoning: false,
                },
                &cancel,
                &mut |event| {
                    assert_eq!(event, StreamDelta::Text("first"));
                    cancel.store(true, Ordering::Relaxed);
                    Ok(())
                },
            ),
            &cancel,
        ));
        assert_eq!(result.unwrap_err().code, "cancelled");
        server.join().unwrap();
        drop(transport);
    }
}

#[test]
fn http_apis_send_ordered_image_parts_using_each_native_schema() {
    let messages = [json!({"role":"user","content":[
        {"type":"text","text":"before"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},
        {"type":"text","text":"after"}
    ]})];
    let request = test_request(&messages);
    assert_eq!(chat_body("model", &request)["messages"], json!(messages));
    assert_eq!(
        responses::body("model", &request).unwrap()["input"][0]["content"],
        json!([
            {"type":"input_text","text":"before"},
            {"type":"input_image","image_url":"data:image/png;base64,YQ=="},
            {"type":"input_text","text":"after"}
        ])
    );
    assert_eq!(
        anthropic::body("model", &request).unwrap()["messages"][0]["content"],
        json!([
            {"type":"text","text":"before"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"YQ=="}},
            {"type":"text","text":"after"}
        ])
    );
}

#[test]
fn session_submits_pasted_image_and_keeps_text_only_profiles_off_the_network() {
    use crate::config::Profile;
    use crate::events::{OutputMode, TurnOutput};
    use crate::images::ImageAttachment;
    use crate::session::{Selection, Session};

    let (url, received, server) = server(|mut stream| {
        reply(&mut stream, "200 OK", "Content-Type: text/event-stream\r\n",
            b"data: {\"choices\":[{\"delta\":{\"content\":\"A screenshot.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
    });
    let profile: Profile = toml::from_str(&format!(
        "provider='llama.cpp'\nbase_url='{url}'\nmodel='test'"
    ))
    .unwrap();
    let mut selection = Selection {
        name: "test",
        profile: &profile,
        backend: Backend::LocalEndpoint { base_url: url },
        adapter: None,
        manual_adapter: false,
    };
    let images = [ImageAttachment {
        id: 1,
        mime: "image/png",
        bytes: vec![0; 32000],
    }];
    let mut session = Session::new();
    let mut log = Vec::new();
    session
        .generate_with_images(
            &selection,
            "inspect [Image#1]",
            &images,
            None,
            &AtomicBool::new(false),
            &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
        )
        .unwrap();
    server.join().unwrap();
    let body = received.recv().unwrap().body;
    assert_eq!(body["messages"][0]["content"][0]["text"], "inspect ");
    let payload = body["messages"][0]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap();
    assert!(payload.starts_with("data:image/png;base64,") && payload.len() > images[0].bytes.len());
    assert!(!String::from_utf8_lossy(&log).contains("base64"));
    // Follow-up requests replay actual images, including after switching profiles.
    let text_profile: Profile =
        toml::from_str("provider='local-openai-compatible'\nmodel='text'\nimage_input=false")
            .unwrap();
    selection.profile = &text_profile;
    let failure = session
        .generate(
            &selection,
            "what color?",
            None,
            &AtomicBool::new(false),
            &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 2),
        )
        .unwrap_err();
    assert_eq!(failure.code, "images_unsupported");
    session.clear_history();
    let failure = session
        .generate_with_images(
            &selection,
            "[Image#1]",
            &images,
            None,
            &AtomicBool::new(false),
            &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 3),
        )
        .unwrap_err();
    assert_eq!(failure.code, "images_unsupported");
    assert_eq!(session.history_count(), 0);
}
