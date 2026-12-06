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

/// A name without digits: 0 is "a", 25 is "z", 26 is "ba".
fn letters(mut n: usize) -> String {
    let mut name = Vec::new();
    loop {
        name.push(b'a' + (n % 26) as u8);
        n /= 26;
        if n == 0 {
            break;
        }
    }
    name.reverse();
    String::from_utf8(name).unwrap()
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
    // than the allowance in all, but every step moves the turn forward. Each step
    // writes about its own part, named in letters: notes that differ only in their
    // numbers would be the same finding coming back.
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
                .map(|sentence| sentence.replace("case", &format!("part {} case", letters(i))))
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

/// Runs `replies` as one coding turn in a workspace holding app.txt.
fn turn(
    replies: Vec<String>,
) -> (
    Result<TurnReport, Failure>,
    Vec<Value>,
    Vec<Value>,
    Workspace,
) {
    let workspace = Workspace::new(&[("app.txt", "watermark = min(sources)\n")]);
    let (url, received) = model_server(replies);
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
    let requests = received.lock().unwrap().clone();
    (report, events(&log), requests, workspace)
}

fn check(text: &str, id: &str, command: &str) -> String {
    calls(text, id, "run_command", json!({ "command": command }))
}

fn loops(events: &[Value]) -> Vec<Value> {
    events
        .iter()
        .filter(|event| event["type"] == "loop.detected")
        .cloned()
        .collect()
}

fn last_user_message(request: &Value) -> String {
    user_messages(request).last().cloned().unwrap_or_default()
}

/// What KERN wrote before each check in the run that timed out: the same finding
/// every time, only with other numbers.
fn same_finding(bridge: u32) -> String {
    format!(
        "Bridge at {bridge} still did not merge A: {bridge} is past {}, so it is not within A, \
         and below {}, so it matched neither.\n\nTry {} next.",
        bridge - 3,
        bridge + 2,
        bridge + 1
    )
}

#[test]
fn different_checks_that_keep_finding_the_same_thing_are_a_stall() {
    // Every check is a new command and prints other numbers, so neither the calls
    // nor their results repeat; only the model's finding goes round in circles.
    let probe = |id: &str, bridge: u32| {
        check(
            &same_finding(bridge),
            id,
            &format!("echo bridge={bridge} sessions=2 merged=0"),
        )
    };
    let (report, events, requests, workspace) = turn(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        probe("c1", 113),
        probe("c2", 108),
        probe("c3", 111),
        probe("c4", 109),
        calls(
            "",
            "w1",
            "write_file",
            json!({"path": "app.txt", "content": "watermark = max(sources)\n"}),
        ),
        check("Checking the fix.", "c5", "echo 9 passed"),
        says(&["Fixed the watermark.".into()]),
    ]);

    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    let detected = loops(&events);
    assert_eq!(detected.len(), 1, "{detected:?}");
    assert_eq!(detected[0]["resumed"], true);
    assert_eq!(detected[0]["reason"], "repeated_findings");
    // The third time the finding comes back, TurnQ answers the check as usual and
    // then names the next step, once.
    assert!(!last_user_message(&requests[3]).contains("Next step"));
    assert!(last_user_message(&requests[4]).contains("Next step"));
    let messages = requests[4]["messages"].as_array().unwrap();
    let answered = &messages[messages.len() - 2];
    assert_eq!(answered["role"], "tool");
    assert_eq!(answered["tool_call_id"], "c3");
    assert_eq!(requests.len(), 8);
    assert_eq!(workspace.read("app.txt"), "watermark = max(sources)\n");
}

#[test]
fn a_diagnostic_series_whose_checks_narrow_the_cause_runs_without_a_resume() {
    // Every check exits 0, like the stalled ones, but each prints something the
    // turn had not seen, and the model's findings move on with them.
    let (report, events, requests, workspace) = turn(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        check(
            "Two sessions exist and none of them merged, so the merge never ran.\n\n\
             Next I check whether the late event reaches the merger at all.",
            "c1",
            "echo sessions=2 merged=0",
        ),
        check(
            "The late event at t=7 arrives after watermark 9, so the merger drops it.\n\n\
             Next I check what the garbage collector does with session 1.",
            "c2",
            "echo late event t=7 arrives after watermark 9",
        ),
        check(
            "The collector reclaimed session 1 at watermark 9, before the event came.\n\n\
             Next I compare the retention with the gap between the two sessions.",
            "c3",
            "echo gc reclaimed session 1 at watermark 9",
        ),
        check(
            "Retention 5 is shorter than the gap of 10, which is why the session goes.\n\n\
             Next I look at which timestamp the collector compares.",
            "c4",
            "echo retention 5 is shorter than gap 10",
        ),
        check(
            "It compares created_at=3 with the watermark instead of the last event.\n\n\
             One more check to confirm that this is the whole cause.",
            "c5",
            "echo session 1 created_at=3 compared with watermark 9",
        ),
        check(
            "Confirmed: the collector compares created_at with the watermark.\n\n\
             I will change it to use the last event time.",
            "c6",
            "echo cause: gc compares created_at with the watermark",
        ),
        calls(
            "",
            "w1",
            "write_file",
            json!({"path": "app.txt", "content": "watermark = max(sources)\n"}),
        ),
        check("Checking the fix.", "c7", "echo all checks pass"),
        says(&["Fixed the watermark.".into()]),
    ]);

    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    assert!(loops(&events).is_empty(), "{:?}", loops(&events));
    assert_eq!(requests.len(), 10);
    assert_eq!(workspace.read("app.txt"), "watermark = max(sources)\n");
}

#[test]
fn a_long_final_summary_after_a_checked_fix_is_not_cut() {
    // A thorough answer just under the allowance, with distinct lines, as a model
    // writes after it fixed and checked the code.
    let summary: Vec<String> = (0..110)
        .map(|i| {
            format!(
                "- Finding {i}: session {} now keeps late event {} because the retention window starts at its end.\n",
                i * 3,
                i * 7
            )
        })
        .collect();
    let written: usize = summary.iter().map(String::len).sum();
    assert!(
        written > ALLOWANCE * 3 / 4 && written < ALLOWANCE,
        "{written}"
    );
    let (report, events, requests, _workspace) = turn(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        calls(
            "",
            "w1",
            "write_file",
            json!({"path": "app.txt", "content": "watermark = max(sources)\n"}),
        ),
        check("Checking the fix.", "c1", "echo 9 passed"),
        says(&summary),
    ]);

    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    assert!(loops(&events).is_empty(), "{:?}", loops(&events));
    assert_eq!(requests.len(), 4);
}

#[test]
fn cancelling_when_a_finding_comes_back_stops_the_turn_before_the_next_step() {
    let workspace = Workspace::new(&[("app.txt", "watermark = min(sources)\n")]);
    let probe =
        |id: &str, bridge: u32| check(&same_finding(bridge), id, &format!("echo bridge={bridge}"));
    let (url, received) = model_server(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        probe("c1", 113),
        probe("c2", 108),
        probe("c3", 111),
        says(&["Fixed.".into()]),
    ]);
    let profile = profile(&url, "");
    let mut session = Session::new();
    session.workspace_root = Some(workspace.0.clone());
    let cancel = AtomicBool::new(false);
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
    assert_eq!(received.lock().unwrap().len(), 4);
    assert_eq!(seen.last().map(String::as_str), Some("turn.cancelled"));
}

/// The visible text the user got after the last tool result.
fn final_answer(events: &[Value]) -> String {
    let start = events
        .iter()
        .rposition(|event| event["type"] == "tool.completed")
        .map_or(0, |index| index + 1);
    events[start..]
        .iter()
        .filter(|event| event["type"] == "text.delta")
        .filter_map(|event| event["text"].as_str())
        .collect()
}

#[test]
fn steps_worded_alike_whose_results_show_real_progress_run_without_a_resume() {
    // Each step says the same thing with other numbers, but every check shows
    // fewer failing tests: the turn is getting somewhere, so nothing steps in.
    let progress_note = |failed: u32, passed: u32| {
        format!(
            "The suite now reports {failed} failed and {passed} passed, so the last change \
             helped and the cause is narrower.\n\nNext I fix the following failure and run \
             the suite again."
        )
    };
    let mut replies = vec![calls("", "r1", "read_file", json!({"path": "app.txt"}))];
    for (index, failed) in [7u32, 5, 3, 1].into_iter().enumerate() {
        let passed = 9 - failed;
        replies.push(check(
            &progress_note(failed, passed),
            &format!("c{index}"),
            &format!("echo {failed} failed, {passed} passed"),
        ));
    }
    replies.push(check(&progress_note(1, 8), "c4", "echo 0 failed, 9 passed"));
    replies.push(says(&["All 9 tests pass now.".into()]));
    let (report, events, requests, _workspace) = turn(replies);

    let nudged: Vec<usize> = requests
        .iter()
        .enumerate()
        .filter(|(_, request)| last_user_message(request).contains("Next step"))
        .map(|(index, _)| index)
        .collect();
    assert!(
        loops(&events).is_empty(),
        "{:?}; forced next step in requests {nudged:?}: {:?}",
        loops(&events),
        nudged
            .first()
            .map(|&index| last_user_message(&requests[index]))
    );
    assert!(report.is_ok(), "{:?}", report.err().map(|e| e.message));
    assert!(
        requests
            .iter()
            .all(|request| !last_user_message(request).contains("Next step")),
        "a request carried a forced next step"
    );
    assert_eq!(requests.len(), 7);
}

#[test]
fn a_correct_summary_longer_than_the_allowance_reaches_the_user_whole() {
    // A summary after a checked fix, past the stall allowance in bytes, with no
    // sentence repeated: every line names another file, function and effect.
    let files = [
        "app/gc.py",
        "app/merger.py",
        "app/sessions.py",
        "app/events.py",
        "app/emitter.py",
        "app/types.py",
        "app/clock.py",
    ];
    let changes = [
        "moved the watermark check",
        "kept late events",
        "split the retention test",
        "renamed the bridge helper",
        "stopped dropping empty sessions",
    ];
    let places = [
        "collect", "merge", "bridge", "emit", "advance", "close", "open", "flush", "track",
        "expire", "restore",
    ];
    let effects = [
        "so sessions that touch merge once",
        "so a late event finds its session",
        "so the collector waits for the gap",
    ];
    let mut summary: Vec<String> = (0..150)
        .map(|i| {
            format!(
                "- {}: {} in {}(), {} (case {i}).\n",
                files[i % files.len()],
                changes[i % changes.len()],
                places[i % places.len()],
                effects[i % effects.len()]
            )
        })
        .collect();
    let ending = "That is everything this turn changed, and all 9 tests pass.";
    summary.push(ending.into());
    let whole: String = summary.concat();
    assert!(whole.len() > ALLOWANCE, "{} bytes", whole.len());
    let (report, events, requests, _workspace) = turn(vec![
        calls("", "r1", "read_file", json!({"path": "app.txt"})),
        calls(
            "",
            "w1",
            "write_file",
            json!({"path": "app.txt", "content": "watermark = max(sources)\n"}),
        ),
        check("Checking the fix.", "c1", "echo 9 passed"),
        says(&summary),
    ]);

    let shown = final_answer(&events);
    assert!(
        loops(&events).is_empty(),
        "{:?}; the user got {} of {} bytes, ending {:?}; turn: {:?}",
        loops(&events),
        shown.len(),
        whole.len(),
        &shown[shown.len().saturating_sub(80)..],
        report.as_ref().err().map(|e| (&e.code, &e.message))
    );
    assert!(
        report.is_ok(),
        "{:?}",
        report.as_ref().err().map(|e| (&e.code, &e.message))
    );
    assert_eq!(requests.len(), 4);
    assert!(
        shown.ends_with(ending),
        "ends with: {:?}",
        &shown[shown.len().saturating_sub(120)..]
    );
    assert_eq!(shown, whole);
}
