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
            "turnq-candidates-cli-{}-{}",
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

    fn init_git_repo(&self) -> PathBuf {
        let repo = self.root.join("repo");
        fs::create_dir_all(repo.join("src")).expect("create repo src");
        fs::write(
            repo.join("src/lib.js"),
            "export function add(a, b) {\n  return a - b;\n}\n",
        )
        .expect("write initial src/lib.js");
        run_git(&repo, &["init", "-q"]);
        run_git(&repo, &["config", "user.name", "Test"]);
        run_git(&repo, &["config", "user.email", "test@local"]);
        run_git(&repo, &["add", "-A"]);
        run_git(&repo, &["commit", "-q", "-m", "initial"]);
        repo
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn run_git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run git");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn qwen4_config(url: &str) -> String {
    format!(
        "schema = 1\ndefault_profile = \"kern-qwen4\"\n\n[profiles.kern-qwen4]\nprovider = \"local-openai-compatible\"\nbase_url = \"{url}\"\nmodel = \"kern-qwen4\"\ncontext_tokens = 65536\nmax_output_tokens = 16384\ncoding_tools = true\n"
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

fn accept(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).expect("set blocking");
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .expect("set timeout");
                return stream;
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline, "mock server accept timed out");
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => panic!("accept failed: {err}"),
        }
    }
}

fn read_request(stream: &TcpStream) -> Value {
    let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
    let mut header_line = String::new();
    let mut content_length = 0usize;
    loop {
        header_line.clear();
        let n = reader.read_line(&mut header_line).expect("read header");
        if n == 0 || header_line == "\r\n" || header_line == "\n" {
            break;
        }
        let lower = header_line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("content-length:") {
            content_length = rest.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).expect("read body");
    serde_json::from_slice(&body).expect("parse request json")
}

fn mocked_dynamic_endpoint<F>(
    expected_requests: usize,
    mut responder: F,
) -> (String, thread::JoinHandle<Vec<Value>>)
where
    F: FnMut(usize, &Value) -> String + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock endpoint");
    listener.set_nonblocking(true).expect("set nonblocking");
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let mut requests = Vec::with_capacity(expected_requests);
        for idx in 0..expected_requests {
            let mut conn = accept(&listener);
            let req = read_request(&conn);
            let response = responder(idx, &req);
            write!(
                conn,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{response}",
                response.len()
            )
            .expect("write response");
            let _ = conn.flush();
            requests.push(req);
        }
        requests
    });
    (format!("http://127.0.0.1:{port}/v1"), server)
}

fn run_turnq(cwd: &Path, config: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_turnq"));
    cmd.current_dir(cwd)
        .env("TURNQ_CONFIG", config)
        .env("NO_COLOR", "1")
        // The verify commands below are written for cmd.exe on Windows.
        .env("TURNQ_SHELL", "cmd")
        .args(args)
        .stdin(Stdio::null());
    cmd.output().expect("run turnq")
}

#[test]
fn rejects_invalid_candidate_counts_and_non_run_subcommands() {
    let fixture = Fixture::new(&qwen4_config("http://127.0.0.1:1/v1"));
    let repo = fixture.init_git_repo();

    for bad in ["0", "9", "abc"] {
        let out = run_turnq(
            &repo,
            &fixture.config_path(),
            &["run", "--candidates", bad, "fix bug"],
        );
        assert_eq!(out.status.code(), Some(2), "bad={bad} out={out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--candidates must be an integer"),
            "{stderr}"
        );
    }

    let interactive = run_turnq(&repo, &fixture.config_path(), &["--candidates", "2"]);
    assert_eq!(interactive.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&interactive.stderr);
    assert!(
        stderr.contains("require turnq run or turnq goal"),
        "{stderr}"
    );

    let non_git = fixture.root.join("plain_dir");
    fs::create_dir_all(&non_git).unwrap();
    let out = run_turnq(
        &non_git,
        &fixture.config_path(),
        &["run", "--candidates", "2", "fix bug"],
    );
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("git repository"), "{stderr}");
}

#[test]
fn candidates_runs_isolated_worktrees_and_selects_winner_with_verifier_v2() {
    let (url, server) = mocked_dynamic_endpoint(6, |idx, req| match idx {
        // Candidate 1: wrong patch (a * b)
        0 => sse_tool_call(
            "call_1",
            "edit_file",
            &json!({
                "path": "src/lib.js",
                "old_string": "return a - b;",
                "new_string": "return a * b;"
            }),
        ),
        1 => sse_text("Candidate 1 updated lib.js"),
        // Candidate 2: right patch (a + b)
        2 => sse_tool_call(
            "call_2",
            "edit_file",
            &json!({
                "path": "src/lib.js",
                "old_string": "return a - b;",
                "new_string": "return a + b;"
            }),
        ),
        3 => sse_text("Candidate 2 fixed add() cleanly."),
        // Verifier v2 Stage 4 pairwise judge (AB and BA)
        4 | 5 => {
            let user_msg = req["messages"][1]["content"].as_str().unwrap_or("");
            let pos_a = user_msg.find("## Candidate A").unwrap_or(0);
            let pos_b = user_msg.find("## Candidate B").unwrap_or(user_msg.len());
            let a_block = &user_msg[pos_a..pos_b];
            if a_block.contains("return a + b;") {
                sse_text("Candidate A correctly adds a and b.\nWINNER: A")
            } else {
                sse_text("Candidate B correctly adds a and b.\nWINNER: B")
            }
        }
        _ => unreachable!(),
    });

    let fixture = Fixture::new(&qwen4_config(&url));
    let repo = fixture.init_git_repo();

    let out = run_turnq(
        &repo,
        &fixture.config_path(),
        &[
            "run",
            "--candidates",
            "2",
            "--no-auto-check",
            "--jsonl",
            "Fix add() so it returns a + b",
        ],
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 6);

    // Locked default SWE reasoning_budget=1024 on kern-qwen4 coding tool turns.
    assert_eq!(requests[0]["reasoning_budget_tokens"], json!(1024));
    assert_eq!(requests[2]["reasoning_budget_tokens"], json!(1024));
    // Candidate 1 keeps profile default temperature (0.2); candidate 2 diversifies to 0.6.
    assert!((requests[0]["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);
    assert!((requests[2]["temperature"].as_f64().unwrap() - 0.6).abs() < 1e-6);
    assert_ne!(requests[0]["seed"], requests[2]["seed"]);

    // Verifier v2 pairwise judge requests use 4,096 output / 256 reasoning / temp 0.0 / seed 42.
    for judge_req in [&requests[4], &requests[5]] {
        assert_eq!(judge_req["max_tokens"], json!(4096));
        assert_eq!(judge_req["reasoning_budget_tokens"], json!(256));
        assert_eq!(judge_req["temperature"], json!(0.0));
        assert_eq!(judge_req["seed"], json!(42));
    }

    let events: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonl"))
        .collect();
    let selected = events
        .iter()
        .find(|e| e["type"] == "candidates.selected")
        .expect("candidates.selected event");
    assert_eq!(selected["winner"], json!(2));
    assert_eq!(selected["mode"], json!("pairwise_v2_gated"));
    assert_eq!(selected["judge_calls"], json!(2));
    assert_eq!(selected["applied_patch"], json!(true));
    assert_eq!(selected["kept_branches"], json!(["turnq/candidate-1"]));

    // Winning patch applied cleanly to user's working tree.
    let final_src = fs::read_to_string(repo.join("src/lib.js")).unwrap();
    assert!(final_src.contains("return a + b;"), "{final_src}");

    // Losing candidate preserved as branch turnq/candidate-1.
    let branch_src = run_git(&repo, &["show", "turnq/candidate-1:src/lib.js"]);
    assert!(branch_src.contains("return a * b;"), "{branch_src}");

    // Zero leaked temporary git worktrees.
    let worktrees = run_git(&repo, &["worktree", "list", "--porcelain"]);
    let wt_count = worktrees
        .lines()
        .filter(|l| l.starts_with("worktree "))
        .count();
    assert_eq!(wt_count, 1, "leaked worktrees:\n{worktrees}");
}

#[test]
fn candidates_stage2_verify_gate_filters_broken_patch_with_zero_judge_calls() {
    let (url, server) = mocked_dynamic_endpoint(4, |idx, _req| match idx {
        0 => sse_tool_call(
            "call_1",
            "edit_file",
            &json!({
                "path": "src/lib.js",
                "old_string": "return a - b;",
                "new_string": "return a * b;"
            }),
        ),
        1 => sse_text("Candidate 1 done"),
        2 => sse_tool_call(
            "call_2",
            "edit_file",
            &json!({
                "path": "src/lib.js",
                "old_string": "return a - b;",
                "new_string": "return a + b;"
            }),
        ),
        3 => sse_text("Candidate 2 done"),
        _ => unreachable!(),
    });

    let fixture = Fixture::new(&qwen4_config(&url));
    let repo = fixture.init_git_repo();

    let verify_cmd = if cfg!(windows) {
        "findstr /C:\"return a + b;\" src\\lib.js"
    } else {
        "grep -q 'return a + b;' src/lib.js"
    };
    let out = run_turnq(
        &repo,
        &fixture.config_path(),
        &[
            "run",
            "--candidates",
            "2",
            "--verify",
            verify_cmd,
            "--jsonl",
            "Fix add()",
        ],
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 4, "stage 2 gate should avoid judge calls");

    let events: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonl"))
        .collect();
    let selected = events
        .iter()
        .find(|e| e["type"] == "candidates.selected")
        .expect("candidates.selected event");
    assert_eq!(selected["winner"], json!(2));
    assert_eq!(selected["mode"], json!("single_cluster_gated"));
    assert_eq!(selected["judge_calls"], json!(0));
    assert_eq!(selected["applied_patch"], json!(true));

    let final_src = fs::read_to_string(repo.join("src/lib.js")).unwrap();
    assert!(final_src.contains("return a + b;"), "{final_src}");
}
