//! Coding turns in which the model stops making progress, over real HTTP and real tools.
//!
//! A loopback server plays the model: it answers each request with the next scripted
//! stream and keeps what it received. The tools run for real in a temporary workspace.
use super::*;
use crate::events::OutputMode;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static NEXT_WORKSPACE: AtomicU64 = AtomicU64::new(0);

/// Visible text a coding turn may write without progress before TurnQ steps in.
const ALLOWANCE: usize = 12 * 1024;

struct Workspace(PathBuf);

impl Workspace {
    fn new(files: &[(&str, &str)]) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-stall-{}-{}",
            std::process::id(),
            NEXT_WORKSPACE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        for (name, contents) in files {
            fs::write(root.join(name), contents).unwrap();
        }
        Self(root)
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap_or_default()
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Answers request N with `replies[N]`; requests past the script get a 500.
fn model_server(replies: Vec<String>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let received = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&received);
    std::thread::spawn(move || {
        for (index, stream) in listener.incoming().enumerate() {
            let Ok(mut stream) = stream else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut length = 0;
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 && line.trim() != "" {
                if let Some((name, value)) = line.trim().split_once(':') {
                    if name.eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap();
                    }
                }
                line.clear();
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            log.lock()
                .unwrap()
                .push(serde_json::from_slice(&body).unwrap());
            let (status, payload) = match replies.get(index) {
                Some(payload) => ("200 OK", payload.as_str()),
                None => ("500 Internal Server Error", ""),
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.flush();
        }
    });
    (url, received)
}

fn frame(delta: Value, finish: Option<&str>) -> String {
    let mut choice = json!({"index": 0, "delta": delta});
    if let Some(reason) = finish {
        choice["finish_reason"] = json!(reason);
    }
    format!("data: {}\n\n", json!({"choices": [choice]}))
}

/// A reply streamed in pieces, as a model writes it.
fn says(pieces: &[String]) -> String {
    let mut stream: String = pieces
        .iter()
        .map(|piece| frame(json!({"content": piece}), None))
        .collect();
    stream.push_str(&frame(json!({}), Some("stop")));
    stream + "data: [DONE]\n\n"
}

fn calls(text: &str, id: &str, tool: &str, arguments: Value) -> String {
    let mut stream = String::new();
    if !text.is_empty() {
        stream.push_str(&frame(json!({"content": text}), None));
    }
    let call = json!([{"index": 0, "id": id, "type": "function",
        "function": {"name": tool, "arguments": arguments.to_string()}}]);
    stream.push_str(&frame(json!({"tool_calls": call}), Some("tool_calls")));
    stream + "data: [DONE]\n\n"
}

/// Analysis that never repeats a sentence word for word, so only the lack of
/// progress can tell that it goes nowhere. Each piece is one sentence.
fn rumination(sentences: usize) -> Vec<String> {
    (0..sentences)
        .map(|i| {
            format!(
                "Let me reconsider case {i}: the watermark of source {} may lag behind session {} because the retention check compares {} with the boundary. ",
                i % 7,
                i * 13,
                i * 31
            )
        })
        .collect()
}

/// The visible text of the stalled reply ends in three copies of one paragraph,
/// which is how the recorded KERN run finally tripped the repetition check.
fn rumination_then_repeats(sentences: usize) -> Vec<String> {
    let mut pieces = rumination(sentences);
    let repeated =
        "Hmm, but re-reading the design, the minimum watermark is intended, so the stall is expected and probably not the bug.";
    for _ in 0..3 {
        pieces.push(format!("\n\n{repeated}"));
    }
    pieces.push("\n\n".into());
    pieces
}

fn profile(url: &str, extra: &str) -> Profile {
    toml::from_str(&format!(
        "provider='local-openai-compatible'\nmodel='kern'\nbase_url='{url}'\ncontext_tokens=131072\nmax_output_tokens=8192\ntools=true\ncoding_tools=true\ncompletion_check=false\n{extra}"
    ))
    .unwrap()
}

fn selection<'a>(profile: &'a Profile, url: &str) -> Selection<'a> {
    Selection {
        name: "kern",
        profile,
        backend: Backend::LocalEndpoint {
            base_url: url.to_owned(),
            api_key_env: None,
        },
        adapter: None,
        manual_adapter: false,
        thinking: Thinking::Auto,
    }
}

fn events(log: &[u8]) -> Vec<Value> {
    std::str::from_utf8(log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Bytes of visible text between the `n`th finished tool call and the next event
/// that is neither text nor reasoning.
fn text_after_tool(events: &[Value], n: usize) -> usize {
    let start = events
        .iter()
        .enumerate()
        .filter(|(_, event)| event["type"] == "tool.completed")
        .nth(n - 1)
        .map(|(index, _)| index + 1)
        .unwrap();
    events[start..]
        .iter()
        .take_while(|event| {
            matches!(
                event["type"].as_str(),
                Some("text.delta" | "reasoning.delta")
            )
        })
        .filter_map(|event| event["text"].as_str())
        .map(str::len)
        .sum()
}

fn user_messages(request: &Value) -> Vec<String> {
    request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "user")
        .filter_map(|message| message["content"].as_str().map(str::to_owned))
        .collect()
}

#[test]
fn a_coding_turn_that_stops_making_progress_is_resumed_once_with_a_concrete_next_step() {
    // The recorded KERN run: it reads the code, reads the same file again, then
    // analyses on screen without calling a tool until a paragraph repeats.
    let workspace = Workspace::new(&[("app.txt", "watermark = min(sources)\n")]);
    let (url, received) = model_server(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        calls(
            &"Let me look more carefully at the remaining files. ".repeat(10),
            "r2",
            "read_file",
            json!({"path": "app.txt"}),
        ),
        says(&rumination_then_repeats(260)),
        calls(
            "",
            "w1",
            "write_file",
            json!({"path": "app.txt", "content": "watermark = max(sources)\n"}),
        ),
        calls(
            "",
            "c1",
            "run_command",
            json!({"command": "echo run >> ran.log"}),
        ),
        says(&["Fixed the watermark.".into()]),
    ]);
    let profile = profile(&url, "");
    let mut session = Session::new();
    session.workspace_root = Some(workspace.0.clone());
    let cancel = AtomicBool::new(false);
    let mut log = Vec::new();
    let report = session.generate(
        &selection(&profile, &url),
        "Fix the session window bugs.",
        &cancel,
        &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
    );
    let events = events(&log);

    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    // The stalled reply is cut once it has written the allowance for a turn
    // without progress, long before its paragraphs start to repeat.
    let stalled = text_after_tool(&events, 2);
    assert!(stalled <= ALLOWANCE + 256, "{stalled} bytes");
    let loops: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "loop.detected")
        .collect();
    assert_eq!(loops.len(), 1);
    assert_eq!(loops[0]["resumed"], true);

    let requests = received.lock().unwrap();
    assert_eq!(requests.len(), 6);
    // The resume keeps the turn: both read results are still there, and it
    // names the next step instead of asking for more analysis.
    let resumed = &requests[3];
    let results = resumed["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "tool")
        .count();
    assert_eq!(results, 2);
    let nudge = user_messages(resumed).pop().unwrap();
    assert!(nudge.contains("app.txt"), "{nudge}");
    assert!(nudge.contains("edit_file"), "{nudge}");
    assert!(nudge.contains("run_command"), "{nudge}");
    assert!(nudge.contains("do not read"), "{nudge}");
    // Nothing that already ran is run again.
    assert_eq!(workspace.read("app.txt"), "watermark = max(sources)\n");
    assert_eq!(workspace.read("ran.log").lines().count(), 1);
}

#[test]
fn a_long_coding_turn_that_keeps_making_progress_is_not_stopped() {
    // Thirty steps that each explain a little and read a new file write far more
    // than the allowance in all, but every step moves the turn forward.
    let files: Vec<(String, String)> = (0..30)
        .map(|i| (format!("part{i}.txt"), format!("part {i}\n")))
        .collect();
    let workspace = Workspace::new(
        &files
            .iter()
            .map(|(name, body)| (name.as_str(), body.as_str()))
            .collect::<Vec<_>>(),
    );
    let mut replies: Vec<String> = (0..30)
        .map(|i| {
            let note: String = rumination(20)
                .into_iter()
                .map(|sentence| sentence.replace("case", &format!("part {i} case")))
                .collect();
            calls(
                &note,
                &format!("r{i}"),
                "read_file",
                json!({"path": format!("part{i}.txt")}),
            )
        })
        .collect();
    replies.push(calls(
        &rumination(60).concat(),
        "w1",
        "write_file",
        json!({"path": "summary.txt", "content": "all parts read\n"}),
    ));
    replies.push(says(&rumination(25)));
    let (url, received) = model_server(replies);
    let profile = profile(&url, "");
    let mut session = Session::new();
    session.workspace_root = Some(workspace.0.clone());
    let cancel = AtomicBool::new(false);
    let mut log = Vec::new();
    let report = session.generate(
        &selection(&profile, &url),
        "Read every part and summarize them.",
        &cancel,
        &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
    );
    let events = events(&log);

    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    let written: usize = events
        .iter()
        .filter(|event| event["type"] == "text.delta")
        .filter_map(|event| event["text"].as_str())
        .map(str::len)
        .sum();
    assert!(written > 4 * ALLOWANCE, "{written} bytes");
    assert!(events.iter().all(|event| event["type"] != "loop.detected"));
    assert_eq!(received.lock().unwrap().len(), 32);
    assert_eq!(workspace.read("summary.txt"), "all parts read\n");
}

#[test]
fn a_resume_that_led_to_progress_leaves_room_for_another_after_a_later_stall() {
    // The repeated KERN run: resumed, it fixed a file, then stalled again before
    // running any check. That second stall gets its own resume and next step.
    let workspace = Workspace::new(&[("app.txt", "watermark = min(sources)\n")]);
    let (url, received) = model_server(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        says(&rumination(160)),
        calls(
            "",
            "w1",
            "write_file",
            json!({"path": "app.txt", "content": "watermark = max(sources)\n"}),
        ),
        says(&rumination(160)),
        calls(
            "",
            "c1",
            "run_command",
            json!({"command": "echo run >> ran.log"}),
        ),
        says(&["Fixed and checked.".into()]),
    ]);
    let profile = profile(&url, "");
    let mut session = Session::new();
    session.workspace_root = Some(workspace.0.clone());
    let cancel = AtomicBool::new(false);
    let mut log = Vec::new();
    let report = session.generate(
        &selection(&profile, &url),
        "Fix the session window bugs.",
        &cancel,
        &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
    );
    let events = events(&log);

    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    let resumed: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "loop.detected")
        .map(|event| event["resumed"].clone())
        .collect();
    assert_eq!(resumed, [json!(true), json!(true)]);
    let requests = received.lock().unwrap();
    assert_eq!(requests.len(), 6);
    let nudge = user_messages(&requests[4]).pop().unwrap();
    assert!(
        nudge.contains("You changed app.txt. Next step: run the tests"),
        "{nudge}"
    );
    assert_eq!(workspace.read("ran.log").lines().count(), 1);
}

#[test]
fn a_turn_that_stalls_again_after_its_one_resume_ends_with_a_clear_reason() {
    let workspace = Workspace::new(&[("app.txt", "watermark = min(sources)\n")]);
    let (url, received) = model_server(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        says(&rumination(160)),
        says(&rumination(160)),
        says(&["Not reached.".into()]),
    ]);
    let profile = profile(&url, "");
    let mut session = Session::new();
    session.workspace_root = Some(workspace.0.clone());
    let cancel = AtomicBool::new(false);
    let mut log = Vec::new();
    let error = session
        .generate(
            &selection(&profile, &url),
            "Fix the session window bugs.",
            &cancel,
            &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
        )
        .unwrap_err();
    let events = events(&log);

    assert_eq!(error.code, "loop_detected");
    assert!(
        error.message.contains("after one resume"),
        "{}",
        error.message
    );
    assert!(
        error.message.contains("No files changed"),
        "{}",
        error.message
    );
    assert_eq!(received.lock().unwrap().len(), 3);
    let resumed: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "loop.detected")
        .map(|event| event["resumed"].clone())
        .collect();
    assert_eq!(resumed, [json!(true), json!(false)]);
    // The conversation keeps what the turn did, so "continue" can pick it up.
    let kept = &session.history[0];
    assert!(kept.iter().any(|message| message["role"] == "tool"));
    assert_eq!(workspace.read("app.txt"), "watermark = min(sources)\n");
}

#[test]
fn cancelling_when_a_stall_is_detected_stops_the_turn_before_the_resume() {
    let workspace = Workspace::new(&[("app.txt", "watermark = min(sources)\n")]);
    let (url, received) = model_server(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        says(&rumination(160)),
        says(&["Not reached.".into()]),
    ]);
    let profile = profile(&url, "");
    let mut session = Session::new();
    session.workspace_root = Some(workspace.0.clone());
    let cancel = AtomicBool::new(false);
    // The user presses Ctrl+C the moment TurnQ reports the stall.
    let mut seen = Vec::new();
    let mut sink = |kind: &str, _: &Value| {
        seen.push(kind.to_owned());
        if kind == "loop.detected" {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    };
    let error = session
        .generate(
            &selection(&profile, &url),
            "Fix the session window bugs.",
            &cancel,
            &mut TurnOutput::observe(1, &mut sink),
        )
        .unwrap_err();

    assert_eq!(error.code, "cancelled");
    assert_eq!(received.lock().unwrap().len(), 2);
    assert!(seen.iter().any(|kind| kind == "loop.detected"));
    assert_eq!(seen.last().map(String::as_str), Some("turn.cancelled"));
}
