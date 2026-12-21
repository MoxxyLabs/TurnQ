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
        .env_remove("TURNQ_PROFILE")
        // The checks below are written for cmd.exe on Windows.
        .env("TURNQ_SHELL", "cmd");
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
    assert_eq!(base_json["tasks"][1]["id"], "fix-b");
    assert_eq!(base_json["tasks"][1]["passed"], false);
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

fn mocked_llama_endpoint(
    lora_adapters: Value,
    handler: impl Fn(usize, &Value) -> String + Send + 'static,
) -> (String, thread::JoinHandle<(usize, Vec<Value>)>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock llama endpoint");
    listener
        .set_nonblocking(true)
        .expect("set listener nonblocking");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let mut lora_queries = 0usize;
        let mut bodies = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let mut stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(e) => panic!("accept failed: {e}"),
            };
            stream.set_nonblocking(false).unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            reader.read_line(&mut req_line).unwrap();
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
            if req_line.starts_with("GET /lora-adapters") {
                lora_queries += 1;
                let body = lora_adapters.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).unwrap();
                stream.flush().unwrap();
                continue;
            }
            if req_line.starts_with("POST /__shutdown") {
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(resp.as_bytes());
                break;
            }
            let mut buf = vec![0u8; content_length];
            reader.read_exact(&mut buf).unwrap();
            let req: Value = serde_json::from_slice(&buf).unwrap();
            let idx = bodies.len();
            let body = handler(idx, &req);
            bodies.push(req);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
        (lora_queries, bodies)
    });
    (format!("http://127.0.0.1:{port}/v1"), handle)
}

fn shutdown_mock_llama(base_url: &str) {
    let addr = base_url
        .trim_start_matches("http://")
        .trim_end_matches("/v1");
    if let Ok(mut s) = TcpStream::connect(addr) {
        let _ = s.write_all(
            b"POST /__shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n",
        );
    }
}

#[test]
fn eval_paired_abba_uses_endpoint_lora_with_explicit_zero_scale_and_exports_full_trajectories() {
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

    // Adapter arm (scale == 1.0) always writes the correct fix; base arm (scale == 0.0) writes a wrong fix.
    let (base_url, server) = mocked_llama_endpoint(
        serde_json::json!([{"id": 0, "path": "/adapters/mod-jsts-repro.gguf", "scale": 0.0}]),
        |_idx, req| {
            let msgs = req["messages"].as_array().unwrap();
            let has_tool_result = msgs.iter().any(|m| m["role"] == "tool");
            if has_tool_result {
                return sse_done("Done.");
            }
            let adapter_on = req["lora"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|e| e["scale"].as_f64())
                .unwrap_or(0.0)
                > 0.5;
            let prompt = msgs
                .iter()
                .find(|m| m["role"] == "user")
                .and_then(|m| m["content"].as_str())
                .unwrap_or("");
            if prompt.contains("src/a.txt") {
                if adapter_on {
                    sse_edit("src/a.txt", "a=1", "a=2")
                } else {
                    sse_edit("src/a.txt", "a=1", "a=999")
                }
            } else if adapter_on {
                sse_edit("src/b.txt", "b=1", "b=2")
            } else {
                sse_edit("src/b.txt", "b=1", "b=999")
            }
        },
    );

    let config_path = fixture.path().join("config.toml");
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'llama.cpp'\nbase_url = '{base_url}'\nmodel = 'kern-qwen4'\nadapters = ['mod-jsts-repro']\n"
        ),
    )
    .unwrap();

    let report_path = fixture.path().join("abba.json");
    let attempts_path = fixture.path().join("attempts.jsonl");
    let traces_path = fixture.path().join("traces.jsonl");
    let traj_path = fixture.path().join("trajectories.jsonl");

    let out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .args([
            "--paired",
            "off,mod-jsts-repro",
            "--k",
            "2",
            "--order",
            "abba",
            "--max-steps",
            "4",
            "--max-generated-tokens",
            "500",
            "--require-complete-pairs",
            "--min-net",
            "2",
            "--no-regressions",
            "--out",
        ])
        .arg(&report_path)
        .arg("--attempts-out")
        .arg(&attempts_path)
        .arg("--export-traces")
        .arg(&traces_path)
        .arg("--export-trajectories")
        .arg(&traj_path)
        .output()
        .unwrap();

    shutdown_mock_llama(&base_url);
    let (lora_queries, bodies) = server.join().unwrap();

    assert!(
        out.status.success(),
        "paired eval failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        lora_queries, 1,
        "should query GET /lora-adapters once and cache"
    );

    // 2 tasks * 2 replicates * 2 arms * 2 steps/attempt = 16 requests.
    assert_eq!(bodies.len(), 16);
    // Every single request must include explicit per-request `lora` array.
    let attempt_scales: Vec<f64> = bodies
        .iter()
        .step_by(2)
        .map(|b| {
            let arr = b["lora"].as_array().expect("explicit lora scale array");
            assert_eq!(arr.len(), 1);
            assert_eq!(arr[0]["id"], 0);
            arr[0]["scale"].as_f64().unwrap()
        })
        .collect();
    // Counterbalanced ABBA: task 0 -> [0.0, 1.0, 1.0, 0.0], task 1 -> [1.0, 0.0, 0.0, 1.0]
    assert_eq!(attempt_scales, vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);

    let report: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    let ab = &report["paired_ab"];
    assert_eq!(ab["complete_pairs"], true);
    assert_eq!(ab["arm_a"]["arm"], "off");
    assert_eq!(ab["arm_a"]["mean_pass_pct"], 0.0);
    assert_eq!(ab["arm_b"]["arm"], "mod-jsts-repro");
    assert_eq!(ab["arm_b"]["mean_pass_pct"], 100.0);
    assert_eq!(ab["mean_diff_pp"], 100.0);
    assert_eq!(ab["oracle_wins"], 2);
    assert_eq!(ab["oracle_losses"], 0);
    assert_eq!(ab["oracle_net_delta"], 2);

    // Attempts JSONL must persist all 8 individual attempts (4 pass + 4 fail).
    let attempts_raw = fs::read_to_string(&attempts_path).unwrap();
    let attempt_rows: Vec<Value> = attempts_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(attempt_rows.len(), 8);
    assert_eq!(
        attempt_rows
            .iter()
            .filter(|r| r["verified"] == true)
            .count(),
        4
    );
    assert_eq!(
        attempt_rows
            .iter()
            .filter(|r| r["verified"] == false)
            .count(),
        4
    );

    // Trajectories JSONL must carry FULL multi-turn tool messages for BOTH passing and failing attempts.
    let traj_raw = fs::read_to_string(&traj_path).unwrap();
    let traj_rows: Vec<Value> = traj_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(traj_rows.len(), 8);
    for row in &traj_rows {
        let msgs = row["messages"].as_array().unwrap();
        assert!(
            msgs.iter().any(|m| m["role"] == "tool"),
            "expected multi-turn tool messages in trajectory: {row}"
        );
        assert!(
            msgs.iter().any(|m| m.get("tool_calls").is_some()),
            "expected assistant tool_calls in trajectory: {row}"
        );
    }

    // Verified traces export must contain ONLY the 2 winning verified tasks with real multi-turn messages.
    let traces_raw = fs::read_to_string(&traces_path).unwrap();
    let trace_rows: Vec<Value> = traces_raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(trace_rows.len(), 2);
    assert!(trace_rows[0]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["role"] == "tool"));
}

#[test]
fn eval_enforces_cumulative_max_steps_and_max_generated_tokens_caps() {
    let fixture = TempDir::new("turnq-eval-budgets");
    let repo = fixture.path().join("target-repo");
    init_fixture_repo(&repo);

    let check_a = if cfg!(windows) {
        "findstr /L a=2 src\\a.txt"
    } else {
        "grep -q 'a=2' src/a.txt"
    };
    let suite = fixture.path().join("suite.jsonl");
    fs::write(
        &suite,
        format!(
            "{}\n",
            serde_json::json!({"id": "fix-a", "prompt": "Set a=2 in src/a.txt", "checks": [check_a]})
        ),
    )
    .unwrap();

    // Step 1 makes the real edit; subsequent steps would spin on edit calls forever if uncapped.
    let sse_step_with_tokens = |path: &str, old: &str, new: &str, comp_tokens: u64| -> String {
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
                        "id": "call_1",
                        "type": "function",
                        "function": { "name": "edit_file", "arguments": args }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": comp_tokens, "total_tokens": 100 + comp_tokens }
        });
        format!("data: {frame}\n\ndata: [DONE]\n\n")
    };

    let (base_url, server) = mocked_llama_endpoint(serde_json::json!([]), move |idx, _req| {
        if idx == 0 {
            sse_step_with_tokens("src/a.txt", "a=1", "a=2", 40)
        } else {
            sse_step_with_tokens("src/b.txt", "b=1", "b=1", 40)
        }
    });
    let config_path = fixture.path().join("config.toml");
    fs::write(
        &config_path,
        format!(
            "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'local-openai-compatible'\nbase_url = '{base_url}'\nmodel = 'fixture-qwen4'\n"
        ),
    )
    .unwrap();

    // Cap at 50 generated tokens: step 1 uses 40, step 2 must clamp max_tokens=10 and terminate.
    let report_path = fixture.path().join("budget.json");
    let out = binary()
        .current_dir(fixture.path())
        .arg("--config")
        .arg(&config_path)
        .args(["eval", "--suite"])
        .arg(&suite)
        .arg("--repo")
        .arg(&repo)
        .args(["--max-steps", "10", "--max-generated-tokens", "50", "--out"])
        .arg(&report_path)
        .output()
        .unwrap();

    shutdown_mock_llama(&base_url);
    let (_lq, bodies) = server.join().unwrap();

    assert!(
        out.status.success(),
        "budget eval failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[1]["max_tokens"], 10);

    let report: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(
        report["passed"], 1,
        "worktree diff from step 1 must still be graded"
    );
    let att = &report["tasks"][0]["attempts"][0];
    assert_eq!(att["termination_reason"], "max_generated_tokens");
    assert_eq!(att["model_steps"], 2);
    assert_eq!(att["generated_tokens"], 80);
}
