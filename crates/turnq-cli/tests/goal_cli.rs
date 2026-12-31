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
        .env("TURNQ_STATE_DIR", config.parent().unwrap().join("state"))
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

fn jsonl_events(out: &Output) -> Vec<Value> {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonl"))
        .collect()
}

fn user_texts(request: &Value) -> Vec<&str> {
    request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "user")
        .filter_map(|m| m["content"].as_str())
        .collect()
}

#[test]
fn persistent_goal_rewinds_files_and_conversation_when_the_model_asks() {
    let responses = vec![
        sse_tool_call(
            "p1",
            "goal_update",
            &json!({
                "summary": "Planned",
                "criteria": [{"id": "1", "title": "Write out.txt", "status": "done"}]
            }),
        ),
        sse_tool_call(
            "p2",
            "write_file",
            &json!({"path": "wrong.txt", "content": "a dead end\n"}),
        ),
        // The turn ends here: TurnQ rewinds and asks no further step of it.
        sse_tool_call(
            "p3",
            "goal_rewind",
            &json!({"reason": "wrong.txt was the wrong file to write"}),
        ),
        sse_tool_call(
            "p4",
            "goal_update",
            &json!({
                "summary": "Planned again",
                "criteria": [{"id": "1", "title": "Write out.txt", "status": "done"}]
            }),
        ),
        sse_tool_call(
            "p5",
            "write_file",
            &json!({"path": "out.txt", "content": "right\n"}),
        ),
        sse_tool_call(
            "p6",
            "goal_finish",
            &json!({"status": "done", "summary": "Wrote out.txt"}),
        ),
        sse_text("Wrote out.txt."),
    ];
    let (url, server) = mocked_endpoint(responses);
    let fixture = Fixture::new(&local_config(&url));

    let out = run_turnq(
        &fixture.config_path(),
        &[
            "goal",
            "--persistent",
            "--no-auto-check",
            "--jsonl",
            "Write out.txt",
        ],
        None,
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr:\n{stderr}");
    assert!(!fixture.root.join("wrong.txt").exists());
    assert_eq!(
        fs::read_to_string(fixture.root.join("out.txt")).unwrap(),
        "right\n"
    );

    let events = jsonl_events(&out);
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.started" && e["persistent"] == true));
    let rewound = events
        .iter()
        .find(|e| e["type"] == "goal.rewound")
        .expect("a goal.rewound event");
    assert!(
        rewound["notice"]
            .as_str()
            .unwrap()
            .contains("start of iteration 1 (1 turn(s) dropped, 1 file(s) put back)"),
        "{rewound}"
    );
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.completed" && e["status"] == "done"));

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 7);
    let system = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert!(system.contains("PERSISTENT MODE"), "{system}");
    let tools: Vec<_> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    assert!(tools.contains(&"goal_rewind"), "{tools:?}");
    // The iteration after the rewind starts from an empty conversation.
    let after = requests[3]["messages"].as_array().unwrap();
    assert_eq!(after.len(), 2, "{after:?}");
    let prompt = after[1]["content"].as_str().unwrap();
    assert!(
        prompt.contains("TurnQ rewound this goal to the start of iteration 1"),
        "{prompt}"
    );
    assert!(
        prompt.contains("these files are as they were then: wrong.txt."),
        "{prompt}"
    );
    assert!(
        prompt.contains("Your reason: wrong.txt was the wrong file to write"),
        "{prompt}"
    );
    // The checklist went back with the files.
    assert!(prompt.contains("First call `goal_update`"), "{prompt}");
    // Nothing recorded for rewinds outlives the run.
    let leftovers: Vec<_> = fs::read_dir(fixture.root.join("state/sessions"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".rewind"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn persistent_goal_rewinds_a_stall_instead_of_stopping() {
    let responses = vec![
        sse_tool_call(
            "s1",
            "write_file",
            &json!({"path": "a.txt", "content": "a\n"}),
        ),
        sse_text("Wrote a.txt."),
        // Two iterations in a row that change nothing.
        sse_text("Considering the options."),
        sse_text("Still considering the options."),
        sse_tool_call(
            "s2",
            "goal_update",
            &json!({
                "summary": "Done",
                "criteria": [{"id": "1", "title": "Write a.txt", "status": "done"}]
            }),
        ),
        sse_tool_call(
            "s3",
            "goal_finish",
            &json!({"status": "done", "summary": "Wrote a.txt"}),
        ),
        sse_text("Finished."),
    ];
    let (url, server) = mocked_endpoint(responses);
    let fixture = Fixture::new(&local_config(&url));
    // The stall detector reads the workspace through git.
    let git = Command::new("git")
        .args(["init", "--quiet"])
        .current_dir(&fixture.root)
        .status()
        .expect("git init");
    assert!(git.success());
    fs::write(fixture.root.join(".gitignore"), "state/\n").unwrap();

    let out = run_turnq(
        &fixture.config_path(),
        &[
            "goal",
            "--persistent",
            "--no-auto-check",
            "--jsonl",
            "Write a.txt",
        ],
        None,
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr:\n{stderr}");
    assert_eq!(
        fs::read_to_string(fixture.root.join("a.txt")).unwrap(),
        "a\n"
    );
    let events = jsonl_events(&out);
    let rewound = events
        .iter()
        .find(|e| e["type"] == "goal.rewound")
        .expect("a goal.rewound event");
    assert!(
        rewound["notice"]
            .as_str()
            .unwrap()
            .contains("start of iteration 2 (2 turn(s) dropped, 0 file(s) put back)"),
        "{rewound}"
    );

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 7);
    // The stalled iterations left the conversation. The one before them stayed.
    let texts = user_texts(&requests[4]);
    assert_eq!(texts.len(), 2, "{texts:?}");
    assert!(
        texts[0].contains("AUTONOMOUS GOAL MODE ACTIVE"),
        "{texts:?}"
    );
    let prompt = texts[1];
    assert!(
        prompt.contains("TurnQ rewound this goal to the start of iteration 2"),
        "{prompt}"
    );
    assert!(
        prompt.contains("- iterations 2 to 3: No workspace or checklist progress."),
        "{prompt}"
    );
    let all = requests[4]["messages"].to_string();
    assert!(all.contains("Wrote a.txt."), "{all}");
    assert!(!all.contains("onsidering the options"), "{all}");
}

#[test]
fn repl_persistent_goal_rewinds_and_goes_on() {
    let responses = vec![
        sse_tool_call(
            "r1",
            "write_file",
            &json!({"path": "wrong.txt", "content": "a dead end\n"}),
        ),
        sse_tool_call(
            "r2",
            "goal_rewind",
            &json!({"reason": "wrong.txt was the wrong file to write"}),
        ),
        sse_tool_call(
            "r3",
            "goal_update",
            &json!({
                "summary": "Nothing to write after all",
                "criteria": [{"id": "1", "title": "Leave the folder clean", "status": "done"}]
            }),
        ),
        sse_tool_call(
            "r4",
            "goal_finish",
            &json!({"status": "done", "summary": "Left the folder clean"}),
        ),
        sse_text("Left the folder clean."),
    ];
    let (url, server) = mocked_endpoint(responses);
    let fixture = Fixture::new(&local_config(&url));

    let out = run_turnq(
        &fixture.config_path(),
        &[],
        Some("/persistent --no-auto-check Leave the folder clean\n/goal status\n/exit\n"),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("Persistent Goal Mode started (unlimited iters · unlimited time"),
        "stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("Goal rewound to the start of iteration 1 (1 turn(s) dropped, 1 file(s) put back): wrong.txt was the wrong file to write"),
        "stderr:\n{stderr}"
    );
    assert!(stderr.contains("Goal completed!"), "stderr:\n{stderr}");
    assert!(
        stderr.contains("Goal (done, persistent)") && stderr.contains("rewinds 1"),
        "stderr:\n{stderr}"
    );
    assert!(!fixture.root.join("wrong.txt").exists());
    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 5);
    assert_eq!(requests[2]["messages"].as_array().unwrap().len(), 2);
}

#[test]
fn goal_mode_qa_critic_runs_adversarial_checks_blocks_edits_and_drives_fix() {
    let responses = vec![
        // Iter 1: agent establishes checklist, writes buggy calc.py (fails on 0), finishes
        sse_tool_call(
            "a1",
            "goal_update",
            &json!({
                "summary": "Checklist created",
                "criteria": [{"id": "1", "title": "Handle all integers including 0 in calc.py", "status": "done"}]
            }),
        ),
        sse_tool_call(
            "a2",
            "write_file",
            &json!({
                "path": "calc.py",
                "content": "import sys\nn = int(sys.argv[1])\nif n == 0:\n    sys.exit(1)\nprint(n * 2)\n"
            }),
        ),
        sse_tool_call(
            "a3",
            "goal_finish",
            &json!({"status": "done", "summary": "Wrote calc.py", "evidence": "python3 calc.py 5 printed 10"}),
        ),
        sse_text("Wrote calc.py and verified positive inputs."),
        // Fresh-context QA Round 1:
        // Step 1: reads calc.py
        sse_tool_call("q1", "read_file", &json!({"path": "calc.py"})),
        // Step 2: attempts disallowed write_file -> TurnQ must block it cleanly!
        sse_tool_call(
            "q2",
            "write_file",
            &json!({"path": "calc.py", "content": "TAMPERED"}),
        ),
        // Step 3: runs adversarial boundary check on input 0 via run_command
        sse_tool_call("q3", "run_command", &json!({"command": "python3 calc.py 0"})),
        // Step 4: emits NEEDS_WORK at the end of its findings
        sse_text("Ran boundary tests against calc.py:\n1. read_file showed explicit sys.exit(1) on n==0.\n2. `python3 calc.py 0` exited with code 1.\n\nVERDICT: NEEDS_WORK\n- Fix calc.py to print 0 and exit 0 when input is 0."),
        // Iter 2: agent fixes calc.py and calls goal_finish
        sse_tool_call(
            "a4",
            "write_file",
            &json!({
                "path": "calc.py",
                "content": "import sys\nn = int(sys.argv[1])\nprint(n * 2)\n"
            }),
        ),
        sse_tool_call(
            "a5",
            "goal_finish",
            &json!({"status": "done", "summary": "Fixed calc.py for 0", "evidence": "python3 calc.py 0 prints 0"}),
        ),
        sse_text("Fixed calc.py to handle 0."),
        // Fresh-context QA Round 2: re-runs boundary check and approves
        sse_tool_call("q4", "run_command", &json!({"command": "python3 calc.py 0"})),
        sse_text("Verified `python3 calc.py 0` printed 0 and exited 0.\nVERDICT: PASS"),
    ];

    let (url, server) = mocked_endpoint(responses);
    let fixture = Fixture::new(&local_config(&url));
    let traj_path = fixture.root.join("state/episodes.jsonl");
    let traj_arg = traj_path.to_string_lossy().into_owned();

    let out = run_turnq(
        &fixture.config_path(),
        &[
            "goal",
            "--qa",
            "--no-auto-check",
            "--export-trajectories",
            &traj_arg,
            "--jsonl",
            "Write calc.py that prints 2*n for every integer n including 0",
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
    let final_code = fs::read_to_string(fixture.root.join("calc.py")).unwrap();
    assert!(!final_code.contains("TAMPERED"));
    assert!(!final_code.contains("sys.exit(1)"));

    let events = jsonl_events(&out);
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.started" && e["qa_review"] == true));
    assert!(events.iter().any(|e| e["type"] == "goal.review.started"
        && e["qa"] == true
        && e["can_run_commands"] == true));
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.review.completed" && e["verdict"] == "needs_work"));
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.review.completed" && e["verdict"] == "pass"));
    assert!(events.iter().any(|e| e["type"] == "tool.completed"
        && e["name"] == "write_file"
        && e["ok"] == false
        && e["review"] == true));
    assert!(events
        .iter()
        .any(|e| e["type"] == "goal.completed" && e["status"] == "done"));

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 13);
    // QA request #4 must expose ONLY read/search/run_command (no edit_file/write_file/goal_*)
    let qa_tools: Vec<&str> = requests[4]["tools"]
        .as_array()
        .expect("qa request exposes bounded tools")
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    assert!(qa_tools.contains(&"read_file"), "{qa_tools:?}");
    assert!(qa_tools.contains(&"glob_files"), "{qa_tools:?}");
    assert!(qa_tools.contains(&"grep_files"), "{qa_tools:?}");
    assert!(qa_tools.contains(&"run_command"), "{qa_tools:?}");
    assert!(!qa_tools.contains(&"write_file"), "{qa_tools:?}");
    assert!(!qa_tools.contains(&"edit_file"), "{qa_tools:?}");
    assert!(!qa_tools.contains(&"goal_finish"), "{qa_tools:?}");
    // QA request #4 started fresh (only 2 messages: system + user) and includes non-git touched files
    assert_eq!(requests[4]["messages"].as_array().unwrap().len(), 2);
    let qa_user = requests[4]["messages"][1]["content"].as_str().unwrap();
    assert!(qa_user.contains("calc.py"), "{qa_user}");
    // Step 6 received the blocked write_file tool error
    let blocked_tool_msg = requests[6]["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        blocked_tool_msg.contains("cannot call `write_file`"),
        "{blocked_tool_msg}"
    );

    // Verify --export-trajectories wrote both bounded goal episodes and fresh QA passes!
    let traj_rows: Vec<Value> = fs::read_to_string(&traj_path)
        .expect("read exported goal trajectories")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonl row"))
        .collect();
    assert_eq!(
        traj_rows.len(),
        4,
        "2 goal episodes + 2 QA review passes: {traj_rows:?}"
    );
    assert_eq!(traj_rows[0]["kind"], "goal_episode");
    assert_eq!(traj_rows[0]["iteration"], 1);
    assert!(traj_rows[0]["messages"].as_array().unwrap().len() >= 4);
    assert_eq!(traj_rows[1]["kind"], "goal_qa_review");
    assert_eq!(traj_rows[1]["qa"], true);
    assert_eq!(traj_rows[1]["verdict"], "needs_work");
    assert!(traj_rows[1]["messages"].as_array().unwrap().len() >= 6);
    assert_eq!(traj_rows[2]["kind"], "goal_episode");
    assert_eq!(traj_rows[2]["iteration"], 2);
    assert_eq!(traj_rows[3]["kind"], "goal_qa_review");
    assert_eq!(traj_rows[3]["verdict"], "pass");
}
