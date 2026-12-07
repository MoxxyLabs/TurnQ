use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new(config_contents: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-goal-cli-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("create fixture dir");
        fs::write(root.join("config.toml"), config_contents).expect("write config");
        Self { root }
    }

    fn config_path(&self) -> PathBuf {
        self.root.join("config.toml")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn local_config(url: &str) -> String {
    format!(
        "schema = 1\ndefault_profile = \"local\"\n\n[profiles.local]\nprovider = \"local-openai-compatible\"\nbase_url = \"{url}\"\nmodel = \"mock-goal\"\ncoding_tools = true\n"
    )
}

fn sse_text(content: &str) -> String {
    let payload = json!({
        "choices": [{
            "delta": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10}
    });
    format!("data: {payload}\r\n\r\ndata: [DONE]\r\n\r\n")
}

fn sse_tool_call(id: &str, name: &str, args: &Value) -> String {
    let payload = json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args.to_string()
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 30, "completion_tokens": 15}
    });
    format!("data: {payload}\r\n\r\ndata: [DONE]\r\n\r\n")
}

fn mocked_endpoint(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock endpoint");
    listener.set_nonblocking(true).expect("set nonblocking");
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        responses
            .into_iter()
            .map(|response| {
                let mut conn = accept(&listener);
                let req = read_request(&conn);
                write!(
                    conn,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{response}",
                    response.len()
                )
                .unwrap();
                req
            })
            .collect()
    });
    (format!("http://127.0.0.1:{port}/v1/"), server)
}

fn accept(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match listener.accept() {
            Ok((conn, _)) => {
                conn.set_nonblocking(false).unwrap();
                conn.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                return conn;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("mock endpoint accept failed: {e}"),
        }
    }
}

fn read_request(stream: &TcpStream) -> Value {
    let mut reader = BufReader::new(stream);
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).unwrap_or(Value::Null)
}

fn run_turnq(config: &Path, args: &[&str], stdin_data: Option<&str>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_turnq"));
    cmd.env_remove("TURNQ_CONFIG")
        .env_remove("TURNQ_PROFILE")
        .env("TURNQ_PLAIN", "1")
        .current_dir(config.parent().unwrap())
        .arg("--config")
        .arg(config)
        .args(args);
    match stdin_data {
        Some(input) => {
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn turnq");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(input.as_bytes())
                .unwrap();
            child.wait_with_output().expect("wait turnq")
        }
        None => cmd.output().expect("run turnq"),
    }
}

#[test]
fn goal_mode_auto_continues_verifies_reviews_and_completes() {
    let responses = vec![
        // Iter 1: Model stops early with plain text (no goal_finish). Orchestrator must auto-continue!
        sse_text("I looked around and will start implementing next."),
        // Iter 2 step 1: Model creates checklist via goal_update
        sse_tool_call(
            "g1",
            "goal_update",
            &json!({
                "summary": "Created checklist",
                "criteria": [{"id": "1", "title": "Create done.txt", "status": "done"}]
            }),
        ),
        // Iter 2 step 2: Model tries goal_finish BEFORE creating done.txt -> --verify `test -f done.txt` fails!
        sse_tool_call(
            "g2",
            "goal_finish",
            &json!({"status": "done", "summary": "Finished prematurely"}),
        ),
        // Iter 2 step 3: Model sees verify failure, writes done.txt!
        sse_tool_call(
            "g3",
            "write_file",
            &json!({"path": "done.txt", "content": "verified!\n"}),
        ),
        // Iter 2 step 4: Model calls goal_finish again -> --verify passes!
        sse_tool_call(
            "g4",
            "goal_finish",
            &json!({"status": "done", "summary": "Created done.txt", "evidence": "test -f done.txt exited 0"}),
        ),
        // Iter 2 final reply
        sse_text("Created done.txt and verified it exists."),
        // Fresh-context Review Round 1: critic finds a gap (NEEDS_WORK)!
        sse_text("VERDICT: NEEDS_WORK\n- Also add version line to done.txt."),
        // Iter 3 step 1: Model updates done.txt
        sse_tool_call(
            "g5",
            "write_file",
            &json!({"path": "done.txt", "content": "verified!\nv2\n"}),
        ),
        // Iter 3 step 2: Model calls goal_finish again
        sse_tool_call(
            "g6",
            "goal_finish",
            &json!({"status": "done", "summary": "Updated done.txt with v2", "evidence": "test -f done.txt passed"}),
        ),
        // Iter 3 final reply
        sse_text("Updated done.txt with v2."),
        // Fresh-context Review Round 2: critic approves (PASS)!
        sse_text("VERDICT: PASS\nAll requirements satisfied."),
    ];

    let (url, server) = mocked_endpoint(responses);
    let fixture = Fixture::new(&local_config(&url));

    let out = run_turnq(
        &fixture.config_path(),
        &[
            "goal",
            "--verify",
            "test -f done.txt",
            "--review",
            "--no-auto-check",
            "--jsonl",
            "Create done.txt with verified content",
        ],
        None,
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "expected exit 0, got {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
    assert_eq!(
        fs::read_to_string(fixture.root.join("done.txt")).unwrap(),
        "verified!\nv2\n"
    );

    let events: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonl"))
        .collect();
    assert!(events.iter().any(|e| e["type"] == "goal.started"));
    assert!(events.iter().any(|e| e["type"] == "goal.updated"));
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.verify.completed" && e["passed"] == false));
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.verify.completed" && e["passed"] == true));
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.completed" && e["status"] == "done"));

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 11);
    // Verify the independent review requests had NO tools and clean 2-message context (system + user)
    assert_eq!(requests[6]["messages"].as_array().unwrap().len(), 2);
    assert!(requests[6].get("tools").is_none());
    assert_eq!(requests[10]["messages"].as_array().unwrap().len(), 2);
}

#[test]
fn repl_goal_command_and_stall_guard_work() {
    // 2 unproductive turns with --max-iters 5 -> stall detector stops cleanly (max_stalled = 4, let's set --max-stalled 2 via REPL!)
    let responses = vec![
        sse_text("Thinking about it..."),
        sse_text("Still thinking..."),
        sse_text("Not doing anything..."),
    ];
    let (url, server) = mocked_endpoint(responses);
    let fixture = Fixture::new(&local_config(&url));

    let out = run_turnq(
        &fixture.config_path(),
        &[],
        Some("/goal --max-stalled 2 --no-review --no-auto-check Do nothing test\n/goal status\n/goal stop\n/exit\n"),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr:\n{stderr}");
    assert!(stderr.contains("Goal Mode started"), "stderr:\n{stderr}");
    assert!(
        stderr.contains("Goal stopped: no workspace or checklist progress"),
        "stderr:\n{stderr}"
    );
    assert!(stderr.contains("Goal (stalled)"), "stderr:\n{stderr}");
    assert!(
        stderr.contains("Goal stopped and cleared."),
        "stderr:\n{stderr}"
    );
    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 3);
}
