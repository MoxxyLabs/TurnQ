use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn binary() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
    command
        .env_remove("TURNQ_CONFIG")
        .env_remove("TURNQ_PROFILE");
    command
}

fn sse_edit(path: &str, old: &str, new: &str) -> String {
    let args = serde_json::json!({
        "path": path,
        "old_string": old,
        "new_string": new,
    })
    .to_string();
    let frame = serde_json::json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_edit_1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": args,
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    format!("data: {frame}\n\ndata: [DONE]\n\n")
}

fn sse_done(reply: &str) -> String {
    let frame = serde_json::json!({
        "choices": [{
            "delta": { "content": reply },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 120, "completion_tokens": 10, "total_tokens": 130 },
        "timings": {
            "cache_n": 100,
            "prompt_n": 20,
            "prompt_ms": 40.0,
            "predicted_n": 10,
            "predicted_per_second": 50.0
        }
    });
    format!("data: {frame}\n\ndata: [DONE]\n\n")
}

fn mocked_endpoint(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock endpoint");
    listener
        .set_nonblocking(true)
        .expect("set listener timeout mode");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let mut bodies = Vec::new();
        for body in responses {
            let deadline = Instant::now() + Duration::from_secs(15);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "mock server timed out waiting");
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(e) => panic!("accept failed: {e}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            let req = read_http_json(&mut stream);
            bodies.push(req);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
        bodies
    });
    (format!("http://127.0.0.1:{port}/v1"), handle)
}

fn read_http_json(stream: &mut TcpStream) -> Value {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut buf = vec![0u8; content_length];
    reader.read_exact(&mut buf).unwrap();
    serde_json::from_slice(&buf).unwrap()
}

fn init_fixture_repo(repo: &Path) {
    fs::create_dir_all(repo.join("src")).unwrap();
    fs::write(repo.join("src/a.txt"), "a=1\n").unwrap();
    fs::write(repo.join("src/b.txt"), "b=1\n").unwrap();
    let git = |args: &[&str]| {
        let status = Command::new("git")
            .current_dir(repo)
            .env("GIT_AUTHOR_NAME", "TurnQ Test")
            .env("GIT_AUTHOR_EMAIL", "test@moxxylabs.com")
            .env("GIT_COMMITTER_NAME", "TurnQ Test")
            .env("GIT_COMMITTER_EMAIL", "test@moxxylabs.com")
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);
    git(&["config", "core.autocrlf", "false"]);
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "initial"]);
}

#[test]
fn eval_runs_isolated_repo_suite_compares_baseline_enforces_gates_and_exports_traces() {
    let fixture = TempDir::new("turnq-eval-e2e");
    let repo = fixture.path().join("target-repo");
    init_fixture_repo(&repo);

    let check_a = if cfg!(windows) {
        "findstr /L a=2 src\\a.txt"
    } else {
        "grep -q 'a=2' src/a.txt"
    };
    let check_b = if cfg!(windows) {
        "findstr /L b=2 src\\b.txt"
    } else {
        "grep -q 'b=2' src/b.txt"
    };

    let suite = fixture.path().join("suite.jsonl");
    fs::write(
        &suite,
        format!(
            "{}\n{}\n",
            serde_json::json!({"id": "fix-a", "prompt": "Set a=2 in src/a.txt", "checks": [check_a]}),
            serde_json::json!({"id": "fix-b", "prompt": "Set b=2 in src/b.txt", "checks": [check_b]}),
        ),
    )
    .unwrap();

    // Baseline run: fix-a passes, fix-b edits wrong value and fails check_b.
    let (base_url, base_server) = mocked_endpoint(vec![
        sse_edit("src/a.txt", "a=1", "a=2"),
        sse_done("Updated src/a.txt."),
        sse_edit("src/b.txt", "b=1", "b=999"),
        sse_done("Updated src/b.txt."),
    ]);
    let config_path = fixture.path().join("config.toml");
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{base_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();

    let base_report_path = fixture.path().join("base.json");
    let base_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .arg("--out")
        .arg(&base_report_path)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        base_out.status.success(),
        "baseline eval failed: {}",
        String::from_utf8_lossy(&base_out.stderr)
    );
    let _ = base_server.join().unwrap();

    // Target repo working tree must remain untouched.
    assert_eq!(fs::read_to_string(repo.join("src/a.txt")).unwrap(), "a=1\n");
    assert_eq!(fs::read_to_string(repo.join("src/b.txt")).unwrap(), "b=1\n");

    let base_json: Value = serde_json::from_slice(&base_out.stdout).unwrap();
    assert_eq!(base_json["total"], 2);
    assert_eq!(base_json["passed"], 1);
    assert_eq!(base_json["tasks"][0]["id"], "fix-a");
    assert_eq!(base_json["tasks"][0]["passed"], true);
    assert_eq!(base_json["tasks"][0]["timings"]["cache_n"], 100);
    // Per-attempt outcomes must be persisted on each task.
    assert_eq!(
        base_json["tasks"][0]["attempts"].as_array().unwrap().len(),
        1
    );
    assert_eq!(base_json["tasks"][0]["attempts"][0]["passed_gate"], true);
    assert_eq!(base_json["tasks"][0]["attempts"][0]["steps"], 2);
    assert!(
        base_json["tasks"][0]["attempts"][0]["generated_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(base_json["tasks"][1]["id"], "fix-b");
    assert_eq!(base_json["tasks"][1]["passed"], false);
    assert_eq!(
        base_json["tasks"][1]["attempts"].as_array().unwrap().len(),
        1
    );
    assert_eq!(base_json["tasks"][1]["attempts"][0]["passed_gate"], false);
    assert!(base_json["tasks"][1]["rejected_reason"]
        .as_str()
        .unwrap()
        .starts_with("check_failed:"));

    // Candidate run: both tasks pass -> net_delta = +1, losses = 0, exports 2 traces.
    let (cand_url, cand_server) = mocked_endpoint(vec![
        sse_edit("src/a.txt", "a=1", "a=2"),
        sse_done("Fixed a."),
        sse_edit("src/b.txt", "b=1", "b=2"),
        sse_done("Fixed b."),
    ]);
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{cand_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();

    let cand_report_path = fixture.path().join("cand.json");
    let traces_path = fixture.path().join("traces.jsonl");
    let cand_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .arg("--baseline")
        .arg(&base_report_path)
        .args(["--min-net", "1", "--no-regressions", "--out"])
        .arg(&cand_report_path)
        .arg("--export-traces")
        .arg(&traces_path)
        .output()
        .unwrap();
    assert!(
        cand_out.status.success(),
        "candidate eval failed: stdout={} stderr={}",
        String::from_utf8_lossy(&cand_out.stdout),
        String::from_utf8_lossy(&cand_out.stderr)
    );
    let _ = cand_server.join().unwrap();

    let summary = String::from_utf8_lossy(&cand_out.stdout);
    assert!(summary.contains("2/2 passed"), "{summary}");
    assert!(summary.contains("net +1, W=1, L=0"), "{summary}");

    let cand_json: Value =
        serde_json::from_str(&fs::read_to_string(&cand_report_path).unwrap()).unwrap();
    assert_eq!(cand_json["paired_vs_baseline"]["wins"], 1);
    assert_eq!(cand_json["paired_vs_baseline"]["losses"], 0);
    assert_eq!(cand_json["paired_vs_baseline"]["net_delta"], 1);

    let traces = fs::read_to_string(&traces_path).unwrap();
    let trace_lines: Vec<Value> = traces
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(trace_lines.len(), 2);
    assert_eq!(trace_lines[0]["verified"], true);
    assert_eq!(trace_lines[0]["source"], "turnq-eval");
    assert_eq!(trace_lines[0]["format"], "multi-turn-trajectory");
    let msgs = trace_lines[0]["messages"].as_array().unwrap();
    assert!(
        msgs.iter().any(|m| m["role"] == "tool"),
        "exported trace must be a full multi-turn trajectory with tool results, got: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()),
        "exported trace must include real assistant tool_calls, got: {msgs:?}"
    );

    // Gate failure: --min-net 2 fails with exit code 1 even though report is printed.
    let (gate_url, gate_server) = mocked_endpoint(vec![
        sse_edit("src/a.txt", "a=1", "a=2"),
        sse_done("Fixed a."),
        sse_edit("src/b.txt", "b=1", "b=2"),
        sse_done("Fixed b."),
    ]);
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{gate_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();

    let gate_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .arg("--baseline")
        .arg(&base_report_path)
        .args(["--min-net", "2"])
        .output()
        .unwrap();
    assert_eq!(gate_out.status.code(), Some(1));
    let _ = gate_server.join().unwrap();
    assert!(String::from_utf8_lossy(&gate_out.stderr).contains("below required --min-net 2"));
}

#[test]
fn eval_help_and_flag_validation_work_offline() {
    let help = binary().args(["eval", "--help"]).output().unwrap();
    assert!(help.status.success());
    let text = String::from_utf8_lossy(&help.stdout);
    assert!(text.contains("Usage: turnq eval"));
    assert!(text.contains("--export-traces"));
    assert!(text.contains("--repo"));

    let bad = binary()
        .args(["run", "--suite", "x.jsonl", "hi"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("require turnq eval"));
}

fn read_http_request(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut request_line = String::new();
    reader.read_line(&mut request_line).unwrap();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut buf = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut buf).unwrap();
    }
    (request_line, buf)
}

#[test]
fn eval_abba_interleaves_lora_scales_and_computes_paired_bootstrap_ci() {
    let fixture = TempDir::new("turnq-eval-abba");
    let repo = fixture.path().join("target-repo");
    init_fixture_repo(&repo);

    let check_a = if cfg!(windows) {
        "findstr /L a=2 src\\a.txt"
    } else {
        "grep -q 'a=2' src/a.txt"
    };
    let check_b = if cfg!(windows) {
        "findstr /L b=2 src\\b.txt"
    } else {
        "grep -q 'b=2' src/b.txt"
    };
    let suite = fixture.path().join("suite.jsonl");
    fs::write(
        &suite,
        format!(
            "{}\n{}\n",
            serde_json::json!({"id": "fix-a", "prompt": "Set a=2 in src/a.txt", "checks": [check_a]}),
            serde_json::json!({"id": "fix-b", "prompt": "Set b=2 in src/b.txt", "checks": [check_b]}),
        ),
    )
    .unwrap();

    // Dynamic llama-server mock: serves GET /lora-adapters and inspects body["lora"] on chat calls.
    // Arm A (scale=0.0) writes wrong value (fails check); Arm B (scale=1.0) writes right value (passes).
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let lora_json = r#"[{"id":0,"path":"/opt/adapters/mod-nextjs16.gguf","scale":0.0},{"id":1,"path":"/opt/adapters/other.gguf","scale":0.0}]"#;
    // 2 tasks * k=3 pairs * 2 arms * 2 steps (edit + done) = 24 chat requests + 1 GET /lora-adapters = 25
    let server = thread::spawn(move || {
        let mut lora_queries = 0usize;
        let mut seen_chat_loras = Vec::new();
        for _ in 0..25 {
            let (mut stream, _) = listener.accept().unwrap();
            let (req_line, raw_body) = read_http_request(&mut stream);
            if req_line.starts_with("GET /lora-adapters") {
                lora_queries += 1;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    lora_json.len(),
                    lora_json
                );
                stream.write_all(resp.as_bytes()).unwrap();
                continue;
            }
            let body: Value = serde_json::from_slice(&raw_body).unwrap();
            let lora = body["lora"].clone();
            seen_chat_loras.push((lora.clone(), body["seed"].as_u64()));
            let msgs = body["messages"].as_array().unwrap();
            let has_tool_result = msgs.iter().any(|m| m["role"] == "tool");
            let sse = if has_tool_result {
                sse_done("Done.")
            } else {
                let user_text = msgs
                    .iter()
                    .find(|m| m["role"] == "user")
                    .and_then(|m| m["content"].as_str())
                    .unwrap_or("");
                let is_arm_b = lora
                    .as_array()
                    .and_then(|arr| arr.iter().find(|e| e["id"] == 0))
                    .and_then(|e| e["scale"].as_f64())
                    .is_some_and(|s| (s - 1.0).abs() < 1e-6);
                if user_text.contains("src/a.txt") {
                    sse_edit("src/a.txt", "a=1", if is_arm_b { "a=2" } else { "a=999" })
                } else {
                    sse_edit("src/b.txt", "b=1", if is_arm_b { "b=2" } else { "b=999" })
                }
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
        (lora_queries, seen_chat_loras)
    });

    let config_path = fixture.path().join("config.toml");
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'llama.cpp'\nbase_url = 'http://127.0.0.1:{port}/v1'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();

    // --abba with --k 2 must fail loudly.
    let bad_k = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .args(["--abba", "--k", "2", "--adapter", "mod-nextjs16"])
        .output()
        .unwrap();
    assert_eq!(bad_k.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_k.stderr).contains("--abba requires --k >= 3"));

    let out_report = fixture.path().join("abba.json");
    let out_traces = fixture.path().join("abba_traces.jsonl");
    let out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .args([
            "--abba",
            "--k",
            "3",
            "--adapter",
            "mod-nextjs16",
            "--max-steps",
            "4",
            "--max-gen-tokens",
            "500",
            "--min-ci-lower",
            "50.0",
            "--bootstrap-samples",
            "1000",
            "--out",
        ])
        .arg(&out_report)
        .arg("--export-traces")
        .arg(&out_traces)
        .arg("--json")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ABBA eval failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let (lora_queries, seen_chat_loras) = server.join().unwrap();
    assert_eq!(
        lora_queries, 1,
        "GET /lora-adapters should be queried once and cached"
    );
    assert_eq!(seen_chat_loras.len(), 24);
    let zero_vec = serde_json::json!([{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]);
    let active_vec = serde_json::json!([{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]);
    assert_eq!(
        seen_chat_loras
            .iter()
            .filter(|(l, _)| *l == zero_vec)
            .count(),
        12,
        "Arm A must send explicit zero-scale base vector on all 12 steps"
    );
    assert_eq!(
        seen_chat_loras
            .iter()
            .filter(|(l, _)| *l == active_vec)
            .count(),
        12,
        "Arm B must send active LoRA vector on all 12 steps"
    );

    let report: Value = serde_json::from_str(&fs::read_to_string(&out_report).unwrap()).unwrap();
    assert_eq!(report["abba"]["k"], 3);
    assert_eq!(report["abba"]["arm_a"]["passed_attempts"], 0);
    assert_eq!(report["abba"]["arm_b"]["passed_attempts"], 6);
    assert_eq!(report["abba"]["task_wins"], 2);
    assert_eq!(report["abba"]["task_losses"], 0);
    assert_eq!(report["abba"]["paired_bootstrap_ci_95"]["lower_pct"], 100.0);
    assert_eq!(
        report["tasks"][0]["abba"]["order"],
        serde_json::json!(["A", "B", "B", "A", "A", "B"])
    );
    assert_eq!(
        report["tasks"][1]["abba"]["order"],
        serde_json::json!(["B", "A", "A", "B", "B", "A"])
    );
    // Identical pair seeds within each (A, B) pair
    assert_eq!(
        report["tasks"][0]["abba"]["arm_a_attempts"][0]["seed"],
        report["tasks"][0]["abba"]["arm_b_attempts"][0]["seed"]
    );

    // Multi-turn traces exported for passing unique B attempts (1 unique diff per task = 2 traces)
    let trace_lines: Vec<Value> = fs::read_to_string(&out_traces)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(trace_lines.len(), 2);
    assert_eq!(trace_lines[0]["arm"], "B");
    assert_eq!(trace_lines[0]["adapter"], "mod-nextjs16");
    assert_eq!(trace_lines[0]["format"], "multi-turn-trajectory");
}

#[test]
fn eval_enforces_step_cap_token_cap_empty_checks_and_strict_baseline_equality() {
    let fixture = TempDir::new("turnq-eval-caps");
    let repo = fixture.path().join("target-repo");
    init_fixture_repo(&repo);

    let check_a = if cfg!(windows) {
        "findstr /L a=2 src\\a.txt"
    } else {
        "grep -q 'a=2' src/a.txt"
    };

    // 1. Step cap: model calls edit_file on step 1; --max-steps 1 stops before step 2,
    //    records stop_reason="step_cap", AND still evaluates the valid worktree diff!
    let suite_cap = fixture.path().join("suite_cap.jsonl");
    fs::write(
        &suite_cap,
        format!(
            "{}\n",
            serde_json::json!({"id": "fix-a", "prompt": "Set a=2 in src/a.txt", "checks": [check_a]}),
        ),
    )
    .unwrap();

    let (cap_url, cap_server) = mocked_endpoint(vec![sse_edit("src/a.txt", "a=1", "a=2")]);
    let config_path = fixture.path().join("config.toml");
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{cap_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();

    let cap_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite_cap)
        .arg("--repo")
        .arg(&repo)
        .args(["--max-steps", "1", "--json"])
        .output()
        .unwrap();
    assert!(
        cap_out.status.success(),
        "step-cap eval failed: {}",
        String::from_utf8_lossy(&cap_out.stderr)
    );
    let _ = cap_server.join().unwrap();
    let cap_json: Value = serde_json::from_slice(&cap_out.stdout).unwrap();
    assert_eq!(cap_json["tasks"][0]["passed"], true);
    assert_eq!(cap_json["tasks"][0]["attempts"][0]["steps"], 1);
    assert_eq!(
        cap_json["tasks"][0]["attempts"][0]["stop_reason"],
        "step_cap"
    );

    // 2. Generated-token cap: step 1 reports completion_tokens=20 > --max-gen-tokens 15 -> stops with token_cap.
    let sse_edit_with_usage = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_tok_1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": serde_json::json!({
                                "path": "src/a.txt",
                                "old_string": "a=1",
                                "new_string": "a=2"
                            }).to_string()
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120 }
        })
    );
    let (tok_url, tok_server) = mocked_endpoint(vec![sse_edit_with_usage]);
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{tok_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();
    let tok_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite_cap)
        .arg("--repo")
        .arg(&repo)
        .args(["--max-gen-tokens", "15", "--json"])
        .output()
        .unwrap();
    assert!(tok_out.status.success());
    let _ = tok_server.join().unwrap();
    let tok_json: Value = serde_json::from_slice(&tok_out.stdout).unwrap();
    assert_eq!(tok_json["tasks"][0]["attempts"][0]["generated_tokens"], 20);
    assert_eq!(
        tok_json["tasks"][0]["attempts"][0]["stop_reason"],
        "token_cap"
    );

    // 3. Empty-check task must NEVER pass as verified.
    let suite_empty_checks = fixture.path().join("suite_nochecks.jsonl");
    fs::write(
        &suite_empty_checks,
        format!(
            "{}\n",
            serde_json::json!({"id": "unchecked-a", "prompt": "Set a=2 in src/a.txt", "checks": []}),
        ),
    )
    .unwrap();
    let (nc_url, nc_server) = mocked_endpoint(vec![
        sse_edit("src/a.txt", "a=1", "a=2"),
        sse_done("Edited."),
    ]);
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{nc_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();
    let nc_report = fixture.path().join("nc.json");
    let nc_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite_empty_checks)
        .arg("--repo")
        .arg(&repo)
        .arg("--out")
        .arg(&nc_report)
        .arg("--json")
        .output()
        .unwrap();
    assert!(nc_out.status.success());
    let _ = nc_server.join().unwrap();
    let nc_json: Value = serde_json::from_slice(&nc_out.stdout).unwrap();
    assert_eq!(nc_json["passed"], 0);
    assert_eq!(
        nc_json["tasks"][0]["rejected_reason"],
        "no_checks_configured"
    );

    // 4. Strict task-set equality: comparing suite_cap ("fix-a") against nc_report ("unchecked-a") must error!
    let (mm_url, mm_server) =
        mocked_endpoint(vec![sse_edit("src/a.txt", "a=1", "a=2"), sse_done("Done.")]);
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{mm_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();
    let mm_out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite_cap)
        .arg("--repo")
        .arg(&repo)
        .arg("--baseline")
        .arg(&nc_report)
        .output()
        .unwrap();
    assert_eq!(mm_out.status.code(), Some(1));
    let _ = mm_server.join().unwrap();
    assert!(
        String::from_utf8_lossy(&mm_out.stderr).contains("identical task ID sets"),
        "expected strict task-set mismatch error, got: {}",
        String::from_utf8_lossy(&mm_out.stderr)
    );
}
