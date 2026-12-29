use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT_CONFIG: AtomicU64 = AtomicU64::new(0);
const STREAM: &str = concat!(
    ": keep-alive\r\n\r\n",
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\r\n\r\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hé\"}}]}\r\n\r\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\"llo\"},\"finish_reason\":\"stop\"}]}\r\n\r\n",
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\r\n\r\n",
    "data: [DONE]\r\n\r\n",
);
const READ_FILE_STREAM: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"read1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"notes.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n",
    "data: [DONE]\r\n\r\n"
);
const NOTES: &str = "The release ships on Friday.";

struct ConfigFile {
    root: PathBuf,
}

impl ConfigFile {
    fn new(contents: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-cli-{}-{}",
            std::process::id(),
            NEXT_CONFIG.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).expect("create fixture directory");
        fs::write(root.join("config.toml"), contents).expect("write fixture config");
        Self { root }
    }

    fn path(&self) -> PathBuf {
        self.root.join("config.toml")
    }
}

impl Drop for ConfigFile {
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

fn run(config: &Path, args: &[&str], input: Option<&str>) -> Output {
    let mut cmd = binary();
    // Coding tools work in the current directory. Keep them inside the fixture.
    cmd.current_dir(config.parent().expect("fixture directory"));
    cmd.arg("--config").arg(config).args(args);
    match input {
        Some(input) => {
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("start turnq with stdin");
            child
                .stdin
                .take()
                .expect("piped stdin")
                .write_all(input.as_bytes())
                .expect("provide input");
            child.wait_with_output().expect("collect turnq output")
        }
        None => cmd.output().expect("start turnq"),
    }
}

fn mocked_endpoint(
    status: &str,
    responses: Vec<&'static str>,
) -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock endpoint");
    listener
        .set_nonblocking(true)
        .expect("set listener timeout mode");
    let port = listener.local_addr().unwrap().port();
    let status = status.to_owned();
    let server = thread::spawn(move || {
        responses.into_iter().map(|response| {
        let mut connection = accept(&listener);
        let request = read_request(&connection);
        write!(connection, "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{response}", response.len()).unwrap();
        request
    }).collect()
    });
    (format!("http://127.0.0.1:{port}/v1/"), server)
}

fn accept(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        match listener.accept() {
            Ok((connection, _)) => {
                // Darwin can inherit the listener's nonblocking mode.
                connection.set_nonblocking(false).unwrap();
                connection
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                return connection;
            }
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => panic!("mock endpoint awaited a client request: {error}"),
        }
    }
}

fn read_request(connection: &TcpStream) -> Value {
    let mut reader = BufReader::new(connection);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.starts_with("POST /v1/chat/completions "), "{line}");
    let mut size = None;
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        let header = line.to_ascii_lowercase();
        if let Some(length) = header.strip_prefix("content-length:") {
            size = Some(length.trim().parse::<usize>().unwrap());
        }
    }
    let mut body = vec![0; size.expect("Content-Length")];
    reader.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).expect("decode model request")
}

fn events(output: &Output) -> Vec<Value> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("decode event"))
        .collect()
}

fn assert_event_order(events: &[Value], types: &[&str]) {
    assert_eq!(events.len(), types.len());
    for (sequence, (event, expected)) in events.iter().zip(types).enumerate() {
        assert_eq!(event["v"], 1);
        assert_eq!(event["turn_id"], "t1");
        assert_eq!(event["seq"], sequence);
        assert_eq!(event["type"], *expected);
    }
}

fn local_config(url: &str) -> String {
    format!("schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'llama.cpp'\nbase_url = '{url}'\nmodel = 'fixture'\nseed = 1\ntemperature = 0.0\ninclude_usage = true\n")
}

fn coding_config(url: &str) -> ConfigFile {
    let config = ConfigFile::new(&format!("{}coding_tools = true\n", local_config(url)));
    fs::write(config.root.join("notes.txt"), NOTES).unwrap();
    config
}

fn conversation(messages: &Value) -> &[Value] {
    let slice = messages.as_array().unwrap().as_slice();
    if slice.first().is_some_and(|m| m["role"] == "system") {
        &slice[1..]
    } else {
        slice
    }
}

#[test]
fn version_and_help_work_without_configuration() {
    let result = binary()
        .args(["--config", "not-a-real-config", "--version"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    let result = binary()
        .env("TURNQ_CONFIG", "not-a-real-config")
        .arg("--version")
        .output()
        .unwrap();
    assert!(result.status.success());
    assert_eq!(
        String::from_utf8_lossy(&result.stdout).trim(),
        format!("turnq {}", env!("CARGO_PKG_VERSION"))
    );
    assert!(result.stderr.is_empty());

    let help = binary()
        .env("TURNQ_CONFIG", "not-a-real-config")
        .args(["run", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: turnq"));

    for args in [&["run"][..], &["--unknown"], &["--help", "extra"]] {
        let result = binary().args(args).output().unwrap();
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stdout.is_empty());
        assert!(!result.stderr.is_empty());
    }
}

#[test]
fn missing_config_points_to_setup() {
    let config = ConfigFile::new("");
    let result = run(&config.root.join("absent.toml"), &[], None);
    assert_eq!(result.status.code(), Some(2));
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("setup guide"));
}

#[test]
fn streams_plain_text_and_versioned_jsonl_with_stdin() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM, STREAM]);
    let config = ConfigFile::new(&local_config(&url));
    let plain = run(
        &config.path(),
        &["run", "--profile", "local", "Hello"],
        None,
    );
    assert!(plain.status.success(), "{plain:?}");
    assert_eq!(plain.stdout, "Héllo".as_bytes());
    assert!(plain.stderr.is_empty());
    let result = run(&config.path(), &["run", "--jsonl", "-"], Some("one\ntwo\n"));
    assert!(result.status.success(), "{result:?}");
    let events = events(&result);
    assert_event_order(
        &events,
        &["turn.started", "text.delta", "text.delta", "turn.completed"],
    );
    assert_eq!(events[1]["text"], "Hé");
    assert_eq!(events[2]["text"], "llo");
    assert_eq!(events[3]["usage"]["completion_tokens"], 2);
    assert!(result.stderr.is_empty());
    let requests = server.join().unwrap();
    assert_eq!(requests[0]["model"], "fixture");
    assert_eq!(requests[0]["stream"], true);
    assert_eq!(requests[0]["seed"], 1);
    assert_eq!(requests[0]["temperature"], 0.0);
    assert_eq!(
        requests[0]["messages"],
        json!([{"role":"user","content":"Hello"}])
    );
    assert_eq!(requests[1]["messages"][0]["content"], "one\ntwo\n");
}

#[test]
fn provider_failure_closes_jsonl_once() {
    let (url, server) = mocked_endpoint("401 Unauthorized", vec!["never echo credentials"]);
    let config = ConfigFile::new(&local_config(&url));
    let result = run(&config.path(), &["run", "--jsonl", "Hello"], None);
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stderr.is_empty());
    let events = events(&result);
    assert_event_order(&events, &["turn.started", "turn.failed"]);
    assert_eq!(events[1]["code"], "auth");
    assert!(!events[1]["message"]
        .as_str()
        .unwrap()
        .contains("credentials"));
    assert_eq!(server.join().unwrap().len(), 1);
}

/// A model reply that reads notes.txt at a distinct offset for each call ID.
fn reads(ids: std::ops::Range<usize>) -> &'static str {
    let calls: Vec<String> = ids
        .enumerate()
        .map(|(index, id)| {
            let offset = id + 1;
            format!(
                "{{\"index\":{index},\"id\":\"read{id}\",\"type\":\"function\",\"function\":{{\"name\":\"read_file\",\"arguments\":\"{{\\\"path\\\":\\\"notes.txt\\\",\\\"offset\\\":{offset},\\\"limit\\\":1}}\"}}}}"
            )
        })
        .collect();
    Box::leak(
        format!(
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":\"tool_calls\"}}]}}\r\n\r\ndata: [DONE]\r\n\r\n",
            calls.join(",")
        )
        .into_boxed_str(),
    )
}

/// A model reply that reads notes.txt with identical arguments.
fn same_read(id: usize) -> &'static str {
    Box::leak(
        format!(
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"same{id}\",\"type\":\"function\",\"function\":{{\"name\":\"read_file\",\"arguments\":\"{{\\\"path\\\":\\\"notes.txt\\\"}}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}]}}\r\n\r\ndata: [DONE]\r\n\r\n"
        )
        .into_boxed_str(),
    )
}

#[test]
fn a_long_coding_turn_is_not_cut_at_forty_steps_or_by_legacy_max_steps() {
    let mut replies: Vec<&'static str> = (0..45).map(|step| reads(step..step + 1)).collect();
    replies.push(STREAM);
    let (url, server) = mocked_endpoint("200 OK", replies);
    // Legacy `max_steps` in older config files is accepted and ignored.
    // Give the 45-step mock enough context headroom so the host environment preamble
    // does not trigger an extra compaction request on Linux hosts with many PATH tools.
    let config = ConfigFile::new(&format!(
        "{}coding_tools = true\ncontext_tokens = 32768\nmax_steps = 4\n",
        local_config(&url)
    ));
    fs::write(config.root.join("notes.txt"), NOTES).unwrap();
    let result = run(&config.path(), &["run", "Read the notes many times."], None);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(server.join().unwrap().len(), 46);

    // Nine calls in one step run without a call-count cap.
    let (url, server) = mocked_endpoint("200 OK", vec![reads(0..9), STREAM]);
    let config = coding_config(&url);
    let result = run(&config.path(), &["run", "Read the notes."], None);
    assert!(result.status.success(), "{result:?}");
    let requests = server.join().unwrap();
    let results = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "tool")
        .count();
    assert_eq!(results, 9);
}

#[test]
fn repeated_identical_tool_calls_steer_once_and_can_recover_or_stop() {
    // Model recovers after the skipped-call steer (4 identical runs, 5th steers).
    let replies = vec![
        same_read(0),
        same_read(1),
        same_read(2),
        same_read(3),
        same_read(4),
        STREAM,
    ];
    let (url, server) = mocked_endpoint("200 OK", replies);
    let config = coding_config(&url);
    let result = run(&config.path(), &["run", "Read notes."], None);
    assert!(result.status.success(), "{result:?}");
    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 6);
    let last_tool = requests[5]["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        last_tool.contains("Skipped repeated tool call"),
        "{last_tool}"
    );

    // Model ignores the steer and keeps repeating -> a single run gets two more
    // tries, each with a fresh guard, then stops with tool_loop.
    let replies: Vec<_> = (0..18).map(same_read).collect();
    let (url, server) = mocked_endpoint("200 OK", replies);
    let config = coding_config(&url);
    let result = run(&config.path(), &["run", "--jsonl", "Read notes."], None);
    assert!(!result.status.success());
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("\"code\":\"tool_loop\""), "{stdout}");
    assert_eq!(
        stdout.matches("\"type\":\"run.recovered\"").count(),
        2,
        "{stdout}"
    );
    assert_eq!(server.join().unwrap().len(), 18);

    // TURNQ_SOFT_LOOP=0 keeps the first stop final.
    let replies: Vec<_> = (0..6).map(same_read).collect();
    let (url, server) = mocked_endpoint("200 OK", replies);
    let config = coding_config(&url);
    let result = binary()
        .current_dir(&config.root)
        .env("TURNQ_SOFT_LOOP", "0")
        .arg("--config")
        .arg(config.path())
        .args(["run", "--jsonl", "Read notes."])
        .output()
        .expect("start turnq");
    assert!(!result.status.success());
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("\"code\":\"tool_loop\""), "{stdout}");
    assert!(!stdout.contains("run.recovered"), "{stdout}");
    assert_eq!(server.join().unwrap().len(), 6);
}

#[test]
fn grep_loop_varying_only_context_steers_then_gets_another_try() {
    let grep_call = |id: usize, ctx: usize| -> &'static str {
        Box::leak(
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"grep{id}\",\"type\":\"function\",\"function\":{{\"name\":\"run_command\",\"arguments\":\"{{\\\"command\\\":\\\"grep -n -C {ctx} card styles.css\\\"}}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}]}}\r\n\r\ndata: [DONE]\r\n\r\n"
            )
            .into_boxed_str(),
        )
    };
    let replies = vec![
        grep_call(0, 2),
        grep_call(1, 5),
        grep_call(2, 10),
        grep_call(3, 15),
        grep_call(4, 20),
        grep_call(5, 25),
        grep_call(6, 30),
        STREAM,
    ];
    let (url, server) = mocked_endpoint("200 OK", replies);
    let config = coding_config(&url);
    fs::write(
        config.root.join("styles.css"),
        ".card {\n  display: flex;\n}\n",
    )
    .unwrap();
    let result = run(
        &config.path(),
        &["run", "--jsonl", "Fix the CSS card layout."],
        None,
    );
    assert!(result.status.success(), "{result:?}");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("\"guard\":\"tool_loop\""), "{stdout}");
    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 8);
    let steered = requests[6]["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        steered.contains("Skipped repeated search call"),
        "{steered}"
    );
    // The seventh call would have ended the turn: it is not sent back, the
    // model is asked for a different action instead.
    let recovered = requests[7]["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(recovered["role"], "user");
    assert!(
        recovered["content"]
            .as_str()
            .unwrap()
            .starts_with("Stop repeating the previous approach."),
        "{recovered}"
    );
}

#[test]
fn project_agents_md_is_attached_to_system_prompt_at_conversation_start() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = ConfigFile::new(&format!(
        "{}system_prompt = \"Base profile prompt.\"\n",
        local_config(&url)
    ));
    fs::write(
        config.root.join("AGENTS.md"),
        "Use Tailwind tokens and run pnpm test before finishing.",
    )
    .unwrap();
    let result = run(&config.path(), &["run", "Hello"], None);
    assert!(result.status.success(), "{result:?}");
    let requests = server.join().unwrap();
    let messages = requests[0]["messages"].as_array().unwrap();
    assert_eq!(messages[0]["role"], "system");
    let system = messages[0]["content"].as_str().unwrap();
    assert!(system.contains("Base profile prompt."), "{system}");
    assert!(system.contains("## AGENTS.md"), "{system}");
    assert!(
        system.contains("Use Tailwind tokens and run pnpm test before finishing."),
        "{system}"
    );
    assert_eq!(messages[1], json!({"role": "user", "content": "Hello"}));
}

#[test]
fn coding_tools_session_attaches_detected_environment_preamble() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = coding_config(&url);
    let result = run(&config.path(), &["run", "Hello"], None);
    assert!(result.status.success(), "{result:?}");
    let requests = server.join().unwrap();
    let messages = requests[0]["messages"].as_array().unwrap();
    assert_eq!(messages[0]["role"], "system");
    let system = messages[0]["content"].as_str().unwrap();
    assert!(
        system.contains("Environment:"),
        "expected detected environment preamble, got: {system}"
    );
    assert!(
        system.contains("working directory is the workspace root"),
        "expected workspace root guidance, got: {system}"
    );
    assert!(
        !system.contains(&config.root.display().to_string()),
        "environment preamble leaked absolute workspace path: {system}"
    );
    assert_eq!(messages[1], json!({"role": "user", "content": "Hello"}));
}

#[test]
fn environment_preamble_can_be_disabled_and_is_off_for_non_coding_profiles() {
    // 1. Explicit `environment_preamble = false` suppresses the note on coding profiles.
    let (url1, server1) = mocked_endpoint("200 OK", vec![STREAM]);
    let disabled = ConfigFile::new(&format!(
        "{}coding_tools = true\nenvironment_preamble = false\n",
        local_config(&url1)
    ));
    let out1 = run(&disabled.path(), &["run", "Hello"], None);
    assert!(out1.status.success(), "{out1:?}");
    let reqs1 = server1.join().unwrap();
    let msgs1 = reqs1[0]["messages"].as_array().unwrap();
    assert_eq!(msgs1, &[json!({"role": "user", "content": "Hello"})]);

    // 2. Non-coding profiles (`coding_tools = false`) never attach the note.
    let (url2, server2) = mocked_endpoint("200 OK", vec![STREAM]);
    let non_coding = ConfigFile::new(&local_config(&url2));
    let out2 = run(&non_coding.path(), &["run", "Hello"], None);
    assert!(out2.status.success(), "{out2:?}");
    let reqs2 = server2.join().unwrap();
    let msgs2 = reqs2[0]["messages"].as_array().unwrap();
    assert_eq!(msgs2, &[json!({"role": "user", "content": "Hello"})]);
}

#[test]
fn environment_preamble_is_identical_across_worktrees_and_subdirectories() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM, STREAM]);
    let cfg_a = coding_config(&url);
    let cfg_b = coding_config(&url);
    let subdir = cfg_b.root.join("packages").join("web");
    fs::create_dir_all(&subdir).unwrap();

    let out_a = run(&cfg_a.path(), &["run", "Hello"], None);
    assert!(out_a.status.success(), "{out_a:?}");

    let out_b = binary()
        .current_dir(&subdir)
        .arg("--config")
        .arg(cfg_b.path())
        .args(["run", "Hello"])
        .output()
        .expect("start turnq in subdirectory");
    assert!(out_b.status.success(), "{out_b:?}");

    let reqs = server.join().unwrap();
    assert_eq!(reqs.len(), 2);
    let sys_a = reqs[0]["messages"][0]["content"].as_str().unwrap();
    let sys_b = reqs[1]["messages"][0]["content"].as_str().unwrap();
    assert_eq!(
        sys_a, sys_b,
        "different worktree/subdirectory produced different system prompts"
    );
    assert!(!sys_a.contains(&cfg_a.root.display().to_string()));
    assert!(!sys_b.contains(&subdir.display().to_string()));
    assert!(!sys_b.contains("packages"));
}

#[test]
fn model_can_read_a_workspace_file_and_continue_its_turn() {
    let (url, server) = mocked_endpoint("200 OK", vec![READ_FILE_STREAM, STREAM]);
    let config = coding_config(&url);
    let result = run(
        &config.path(),
        &["run", "--jsonl", "What do the notes say?"],
        None,
    );
    assert!(result.status.success(), "{result:?}");
    let events = events(&result);
    assert_event_order(
        &events,
        &[
            "turn.started",
            "tool.started",
            "tool.completed",
            "text.delta",
            "text.delta",
            "turn.completed",
        ],
    );
    assert_eq!(events[1]["detail"], "notes.txt");
    assert_eq!(events[2]["ok"], true);
    let requests = server.join().unwrap();
    let offered: Vec<_> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert!(offered.contains(&"read_file") && offered.contains(&"edit_file"));
    let continuation = conversation(&requests[1]["messages"]);
    assert_eq!(continuation[1]["tool_calls"][0]["id"], "read1");
    assert_eq!(continuation[2]["role"], "tool");
    assert_eq!(continuation[2]["tool_call_id"], "read1");
    assert!(continuation[2]["content"].as_str().unwrap().contains(NOTES));
}

#[test]
fn rewind_puts_back_what_the_rewound_turns_wrote() {
    const REWRITE_NOTES: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"w1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"notes.txt\",\"content\":\"rewritten\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        "\n\ndata: [DONE]\n\n",
    );
    const ADD_FILE: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"w2","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"src/added.txt\",\"content\":\"new\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        "\n\ndata: [DONE]\n\n",
    );
    let (url, server) = mocked_endpoint(
        "200 OK",
        vec![REWRITE_NOTES, STREAM, ADD_FILE, STREAM, STREAM],
    );
    let config = coding_config(&url);
    let mut child = binary()
        .current_dir(&config.root)
        .env("TURNQ_STATE_DIR", config.root.join("state"))
        .arg("--config")
        .arg(config.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            b"rewrite the notes\nadd a file\n/rewind 1\n/rewind 1 code\n/rewind 2 both\nwhat now\n/exit\n",
        )
        .unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success(), "{result:?}");
    let shown = String::from_utf8_lossy(&result.stderr);
    assert!(
        shown.contains(
            "Those turns changed 1 file. Use /rewind 1 both, /rewind 1 chat or /rewind 1 code."
        ),
        "{shown}"
    );
    assert!(
        shown.contains("Restored 1 file. The conversation is unchanged."),
        "{shown}"
    );
    assert!(
        shown.contains("Rewound 2 turns (0 remaining). Restored 1 file."),
        "{shown}"
    );
    assert_eq!(
        fs::read_to_string(config.root.join("notes.txt")).unwrap(),
        NOTES
    );
    assert!(!config.root.join("src/added.txt").exists());
    let requests = server.join().unwrap();
    let last = requests[4]["messages"].to_string();
    assert!(
        last.contains("what now") && !last.contains("rewrite the notes"),
        "{last}"
    );
}

#[test]
fn an_invented_tool_or_broken_arguments_are_reported_to_the_model_and_the_turn_goes_on() {
    const BAD_CALLS: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"bad1","type":"function","function":{"name":"search_web","arguments":"{}"}},{"index":1,"id":"bad2","type":"function","function":{"name":"read_file","arguments":"{\"path\":"}}]},"finish_reason":"tool_calls"}]}"#,
        "\n\ndata: [DONE]\n\n",
    );
    let (url, server) = mocked_endpoint("200 OK", vec![BAD_CALLS, STREAM]);
    let config = coding_config(&url);
    let result = run(&config.path(), &["run", "Look it up"], None);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, "Héllo".as_bytes());
    let requests = server.join().unwrap();
    let messages = conversation(&requests[1]["messages"]);
    assert!(messages[2]["content"]
        .as_str()
        .unwrap()
        .contains("Unknown tool"));
    assert!(messages[2]["content"]
        .as_str()
        .unwrap()
        .contains("read_file"));
    assert_eq!(messages[3]["tool_call_id"], "bad2");
    assert!(messages[3]["content"]
        .as_str()
        .unwrap()
        .contains("valid JSON object"));
    assert_eq!(messages[1]["tool_calls"][1]["function"]["arguments"], "{}");
}

#[test]
fn a_call_cut_off_at_the_output_limit_goes_back_with_arguments_a_server_can_parse() {
    const CUT_OFF: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"cut1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"big.txt\",\"content\":\"first lines"}}]},"finish_reason":"length"}]}"#,
        "\n\ndata: [DONE]\n\n",
    );
    let (url, server) = mocked_endpoint("200 OK", vec![CUT_OFF, STREAM]);
    let config = coding_config(&url);
    let result = run(&config.path(), &["run", "Write the file"], None);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, "Héllo".as_bytes());
    assert!(!config.root.join("big.txt").exists());
    let requests = server.join().unwrap();
    let messages = conversation(&requests[1]["messages"]);
    assert_eq!(messages[1]["tool_calls"][0]["function"]["arguments"], "{}");
    assert_eq!(messages[2]["tool_call_id"], "cut1");
    let told = messages[2]["content"].as_str().unwrap();
    assert!(told.contains("output tokens"), "{told}");
    assert!(told.contains("did not run"), "{told}");
    assert!(told.contains("in parts"), "{told}");
}

#[test]
fn thinking_follows_the_profile_the_flag_and_the_chat_command_which_is_saved() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM; 5]);
    let config = ConfigFile::new(&local_config(&url));
    let unset = run(&config.path(), &["run", "one"], None);
    assert!(unset.status.success(), "{unset:?}");
    let flagged = run(&config.path(), &["run", "--think", "on", "two"], None);
    assert!(flagged.status.success(), "{flagged:?}");
    let chat = run(
        &config.path(),
        &[],
        Some("/think low\nthree\n/think\nfour\n/status\n/think\n/think sometimes\n/exit\n"),
    );
    assert!(chat.status.success(), "{chat:?}");
    let console = String::from_utf8_lossy(&chat.stderr);
    assert!(console.contains("Thinking low."), "{console}");
    assert!(console.contains("off, low, medium, high"), "{console}");
    assert!(console.contains("Thinking off."), "{console}");
    assert!(console.contains("Thinking off\n"), "{console}");
    assert!(console.contains("Thinking medium."), "{console}");
    let saved: toml::Value = fs::read_to_string(config.path()).unwrap().parse().unwrap();
    assert_eq!(
        saved["profiles"]["local"]["reasoning"].as_str(),
        Some("medium")
    );
    let later = run(&config.path(), &["run", "five"], None);
    assert!(later.status.success(), "{later:?}");
    let requests = server.join().unwrap();
    assert!(requests[0].get("chat_template_kwargs").is_none());
    for (request, kwargs) in [
        (1, json!({"enable_thinking": true})),
        (
            2,
            json!({"enable_thinking": true, "reasoning_effort": "low"}),
        ),
        (3, json!({"enable_thinking": false})),
        (
            4,
            json!({"enable_thinking": true, "reasoning_effort": "medium"}),
        ),
    ] {
        assert_eq!(
            requests[request]["chat_template_kwargs"], kwargs,
            "request {request}"
        );
    }
    let invalid = run(&config.path(), &["run", "--think", "maybe", "six"], None);
    assert_eq!(invalid.status.code(), Some(2));
}

#[test]
fn reasoning_returns_to_the_model_with_the_reply_it_belongs_to() {
    const PLAN: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Open the notes.\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"read1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"notes.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n",
        "data: [DONE]\r\n\r\n"
    );
    const ANSWER: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"It names a day.\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"Friday\"},\"finish_reason\":\"stop\"}]}\r\n\r\n",
        "data: [DONE]\r\n\r\n"
    );
    for (provider, carried) in [("llama.cpp", true), ("local-openai-compatible", false)] {
        let (url, server) = mocked_endpoint("200 OK", vec![PLAN, ANSWER, STREAM]);
        let config = coding_config(&url);
        let text = fs::read_to_string(config.path()).unwrap();
        fs::write(config.path(), text.replace("llama.cpp", provider)).unwrap();
        let chat = run(
            &config.path(),
            &[],
            Some("What do the notes say?\nThanks\n/exit\n"),
        );
        assert!(chat.status.success(), "{chat:?}");
        let requests = server.join().unwrap();
        let during = conversation(&requests[1]["messages"]);
        let after = conversation(&requests[2]["messages"]);
        assert_eq!(during[1]["tool_calls"][0]["id"], "read1");
        assert_eq!(after[3]["content"], "Friday");
        if carried {
            assert_eq!(during[1]["reasoning_content"], "Open the notes.");
            for message in [&after[1], &after[3]] {
                assert!(message.get("reasoning_content").is_none(), "{message}");
            }
        } else {
            for message in [&during[1], &after[1], &after[3]] {
                assert!(message.get("reasoning_content").is_none(), "{message}");
            }
        }
    }
}

#[test]
fn qwen4_preserves_thinking_across_turns_and_maps_medium_to_high() {
    const PLAN: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Open the notes.\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"read1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"notes.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n",
        "data: [DONE]\r\n\r\n"
    );
    const ANSWER: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"It names a day.\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"Friday\"},\"finish_reason\":\"stop\"}]}\r\n\r\n",
        "data: [DONE]\r\n\r\n"
    );
    // Default Qwen4 profile preserves reasoning across turns and maps `medium` to `high`.
    let (url, server) = mocked_endpoint("200 OK", vec![PLAN, ANSWER, STREAM]);
    let config = coding_config(&url);
    let text = fs::read_to_string(config.path()).unwrap();
    fs::write(
        config.path(),
        text.replace(
            "model = 'fixture'",
            "model = 'kern-qwen4'\nreasoning = 'medium'",
        ),
    )
    .unwrap();
    let chat = run(
        &config.path(),
        &[],
        Some("What do the notes say?\nThanks\n/exit\n"),
    );
    assert!(chat.status.success(), "{chat:?}");
    let requests = server.join().unwrap();
    assert_eq!(
        requests[0]["chat_template_kwargs"],
        json!({
            "enable_thinking": true,
            "reasoning_effort": "high",
            "preserve_thinking": true
        })
    );
    let after = conversation(&requests[2]["messages"]);
    assert_eq!(after[1]["reasoning_content"], "Open the notes.");
    assert_eq!(after[3]["reasoning_content"], "It names a day.");

    // Explicit `preserve_thinking = false` strips historical reasoning and passes `false` on wire.
    let (url2, server2) = mocked_endpoint("200 OK", vec![PLAN, ANSWER, STREAM]);
    let config2 = coding_config(&url2);
    let text2 = fs::read_to_string(config2.path()).unwrap();
    fs::write(
        config2.path(),
        text2.replace(
            "model = 'fixture'",
            "model = 'kern-qwen4'\npreserve_thinking = false",
        ),
    )
    .unwrap();
    let chat2 = run(
        &config2.path(),
        &[],
        Some("What do the notes say?\nThanks\n/exit\n"),
    );
    assert!(chat2.status.success(), "{chat2:?}");
    let requests2 = server2.join().unwrap();
    assert_eq!(
        requests2[0]["chat_template_kwargs"],
        json!({
            "enable_thinking": true,
            "preserve_thinking": false
        })
    );
    let after2 = conversation(&requests2[2]["messages"]);
    assert!(after2[1].get("reasoning_content").is_none());
    assert!(after2[3].get("reasoning_content").is_none());
}

#[test]
fn a_reply_cut_at_the_output_limit_says_how_to_get_the_rest() {
    const CUT: &str = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Half an ans\"},\"finish_reason\":\"length\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let (url, server) = mocked_endpoint("200 OK", vec![CUT]);
    let config = ConfigFile::new(&format!("{}max_output_tokens = 64\n", local_config(&url)));
    let output = run(&config.path(), &[], Some("Explain everything\n/exit\n"));
    assert!(output.status.success(), "{output:?}");
    let console = String::from_utf8_lossy(&output.stderr);
    assert!(console.contains("output limit (64 tokens)"), "{console}");
    assert!(console.contains("continue"), "{console}");
    assert_eq!(server.join().unwrap()[0]["max_tokens"], 64);
}

#[test]
fn only_local_servers_are_accepted_and_removed_options_name_themselves() {
    for (config, expected) in [
        (
            "schema = 1\ndefault_profile = 'far'\n[profiles.far]\nprovider = 'openai-compatible'\nbase_url = 'https://api.example.com/v1'\nmodel = 'm'\n",
            "loopback and private LAN",
        ),
        (
            "schema = 1\ndefault_profile = 'old'\n[profiles.old]\nprovider = 'anthropic'\nmodel = 'm'\n",
            "this provider was removed",
        ),
        (
            "schema = 1\ndefault_profile = 'old'\n[profiles.old]\nprovider = 'demo'\nmodel = 'm'\nskills = ['skills']\n",
            "`skills` was removed",
        ),
        (
            "schema = 1\ndefault_profile = 'old'\n[statusline]\nenabled = true\n[profiles.old]\nprovider = 'demo'\nmodel = 'm'\n",
            "`statusline` was removed",
        ),
    ] {
        let config = ConfigFile::new(config);
        let output = run(&config.path(), &["run", "Hello"], None);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(expected), "{message}");
    }
    let removed = binary().args(["verify", "x"]).output().unwrap();
    assert_eq!(removed.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&removed.stderr).contains("was removed"));
}

#[test]
fn clear_keeps_model_history_and_new_starts_fresh_on_the_same_profile() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM; 3]);
    let config = ConfigFile::new(&local_config(&url));
    let output = run(
        &config.path(),
        &[],
        Some("remember this\n/clear\nfollow up\n/new\nfresh question\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    let console = String::from_utf8_lossy(&output.stderr);
    assert!(
        console.contains("The model still has the conversation"),
        "{console}"
    );
    assert!(console.contains("New conversation started"), "{console}");
    assert!(!console.contains('\x1b'), "plain pipes must stay plain");
    let requests = server.join().unwrap();
    assert_eq!(
        requests[1]["messages"],
        json!([
            {"role":"user","content":"remember this"},
            {"role":"assistant","content":"Héllo"},
            {"role":"user","content":"follow up"},
        ]),
    );
    assert_eq!(
        requests[2]["messages"],
        json!([{"role":"user","content":"fresh question"}])
    );
}

#[test]
fn switching_models_keeps_the_conversation() {
    let (first_url, first_server) = mocked_endpoint("200 OK", vec![STREAM]);
    let (second_url, second_server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = ConfigFile::new(&format!(
        "{}\n[profiles.other]\nprovider = 'local-openai-compatible'\nbase_url = '{second_url}'\nmodel = 'second-fixture'\n",
        local_config(&first_url)
    ));
    let result = run(
        &config.path(),
        &[],
        Some("/status\nfirst prompt\n/model other\nsecond prompt\n/model nowhere\n/exit\n"),
    );
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, "Héllo\nHéllo\n".as_bytes());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("local (llama.cpp)"), "{stderr}");
    assert!(stderr.contains("other (local server)"), "{stderr}");
    assert!(stderr.contains("No model named \"nowhere\""), "{stderr}");
    assert_eq!(first_server.join().unwrap().len(), 1);
    let second = second_server.join().unwrap();
    assert_eq!(second[0]["model"], "second-fixture");
    assert_eq!(
        second[0]["messages"],
        json!([
            {"role":"user","content":"first prompt"},
            {"role":"assistant","content":"Héllo"},
            {"role":"user","content":"second prompt"},
        ])
    );
}

#[test]
fn a_revised_prompt_after_a_failure_keeps_what_the_tools_did() {
    let (url, server) = mocked_endpoint(
        "200 OK",
        vec![READ_FILE_STREAM, "data: invalid\n\n", STREAM],
    );
    let config = coding_config(&url);
    let output = run(
        &config.path(),
        &[],
        Some("original task\nrevised task\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    let ui = String::from_utf8_lossy(&output.stderr);
    assert!(ui.contains("A tool already ran"), "{ui}");
    assert!(ui.contains("/send to retry"), "{ui}");
    let requests = server.join().unwrap();
    // Full raw prefix (including the system message) must stay byte-for-byte identical.
    let prev_all = requests[1]["messages"].as_array().unwrap();
    let revised_all = requests[2]["messages"].as_array().unwrap();
    assert_eq!(revised_all[..prev_all.len()], prev_all[..]);
    let prev = conversation(&requests[1]["messages"]);
    assert_eq!(prev[2]["role"], "tool");
    let revised = conversation(&requests[2]["messages"]);
    assert_eq!(revised[..3], prev[..]);
    assert_eq!(revised[3]["role"], "assistant");
    let note = revised[3]["content"].as_str().unwrap();
    assert!(note.starts_with("[Turn interrupted."), "{note}");
    assert_eq!(revised[4], json!({"role":"user","content":"revised task"}));
    assert_eq!(revised.len(), 5);
}

#[test]
fn a_failed_message_can_be_sent_again_after_switching_models() {
    let (first_url, first_server) = mocked_endpoint("429 Too Many Requests", vec!["{}"]);
    let (second_url, second_server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = ConfigFile::new(&format!(
        "{}\n[profiles.other]\nprovider='local-openai-compatible'\nbase_url='{second_url}'\nmodel='other'\n",
        local_config(&first_url)
    ));
    let output = run(
        &config.path(),
        &[],
        Some("saved draft\n/model other\n/send\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("/send to retry"));
    assert_eq!(first_server.join().unwrap().len(), 1);
    assert_eq!(
        second_server.join().unwrap()[0]["messages"],
        json!([{"role":"user","content":"saved draft"}])
    );
}

#[cfg(unix)]
#[test]
fn ctrl_c_cancels_the_active_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let (close, waiting) = std::sync::mpsc::channel();
    let server = thread::spawn(move || {
        let mut stream = accept(&listener);
        let _ = read_request(&stream);
        stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n").unwrap();
        let _ = waiting.recv_timeout(Duration::from_secs(4));
    });
    let config = ConfigFile::new(&local_config(&format!("http://127.0.0.1:{port}/v1")));
    let mut cmd = binary()
        .arg("--config")
        .arg(config.path())
        .args(["run", "--jsonl", "Hello"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut output = BufReader::new(cmd.stdout.take().unwrap());
    let mut prefix = String::new();
    output.read_line(&mut prefix).unwrap();
    output.read_line(&mut prefix).unwrap();
    assert!(prefix.contains("text.delta"), "{prefix}");
    assert!(Command::new("kill")
        .args(["-INT", &cmd.id().to_string()])
        .status()
        .unwrap()
        .success());
    output.read_to_string(&mut prefix).unwrap();
    let result = cmd.wait_with_output().unwrap();
    let _ = close.send(());
    server.join().unwrap();
    assert_eq!(result.status.code(), Some(130), "{result:?}");
    let transcript: Vec<_> = prefix
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_event_order(
        &transcript,
        &["turn.started", "text.delta", "turn.cancelled"],
    );
}

#[test]
fn compaction_runs_manually_and_before_an_overflowing_request() {
    for manual in [true, false] {
        let (url, server) = mocked_endpoint("200 OK", vec![STREAM; 2]);
        // Prompt bytes are budgeted at three per token until the engine reports counts.
        let config = ConfigFile::new(&format!(
            "{}context_tokens = 177\nmax_output_tokens = 50\n",
            local_config(&url)
        ));
        let first = format!("SQLite is required. {}", "A".repeat(165));
        let next = format!("Continue the work. {}", "B".repeat(95));
        let command = if manual { "/compact\n" } else { "" };
        let output = run(
            &config.path(),
            &[],
            Some(&format!("{first}\n{command}{next}\n/exit\n")),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let label = if manual {
            "Compacted"
        } else {
            "Automatically compacted"
        };
        assert!(
            stderr.contains(&format!("{label} conversation history from")),
            "{stderr}"
        );
        assert!(!stderr.contains("from model context"), "{stderr}");
        assert_eq!(output.stdout, "Héllo\nHéllo\n".as_bytes());
        let requests = server.join().unwrap();
        let messages = requests[1]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        let summary = messages[0]["content"].as_str().unwrap();
        assert!(summary.starts_with("Earlier conversation:"), "{summary}");
        assert!(summary.contains("SQLite"), "{summary}");
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[2]["content"], next);
        let estimate: usize = messages
            .iter()
            .map(|message| message.to_string().len() + 8)
            .sum();
        assert!(estimate + 8 <= (177 - 50) * 3);
    }
}

#[test]
fn grouped_help_subcommand_help_and_doctor_json_work_offline() {
    let primary = binary().arg("--help").output().unwrap();
    assert!(primary.status.success());
    let primary_text = String::from_utf8_lossy(&primary.stdout);
    assert!(primary_text.contains("turnq doctor"));
    assert!(primary_text.contains("--help-all"));

    let full = binary().arg("--help-all").output().unwrap();
    assert!(full.status.success());
    let full_text = String::from_utf8_lossy(&full.stdout);
    assert!(full_text.contains("engine dflash"));
    assert!(full_text.contains("turnq pull"));

    for (cmd, expected) in [
        ("install", "Usage: turnq install"),
        ("doctor", "Usage: turnq doctor"),
        ("engine", "Usage: turnq engine"),
        ("run", "--think MODE"),
    ] {
        let out = binary().args([cmd, "--help"]).output().unwrap();
        assert!(out.status.success(), "{cmd} --help failed");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains(expected),
            "{cmd} --help missing {expected}"
        );
    }

    let missing_dir = ConfigFile::new("");
    let missing_cfg = missing_dir.root.join("does-not-exist.toml");
    // Doctor refreshes an expired login: keep it off the developer's own.
    let bad = binary()
        .env(
            "TURNQ_CREDENTIALS_PATH",
            missing_dir.root.join("credentials.json"),
        )
        .args([
            "doctor",
            "--config",
            missing_cfg.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(1));
    assert!(bad.stderr.is_empty());
    let bad_json: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(bad_json["schema_version"], 1);
    assert_eq!(bad_json["ok"], false);

    let ok_cfg = ConfigFile::new(
        "schema = 1\ndefault_profile = \"demo\"\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n",
    );
    let good = binary()
        .env(
            "TURNQ_CREDENTIALS_PATH",
            ok_cfg.root.join("credentials.json"),
        )
        .args([
            "doctor",
            "--config",
            ok_cfg.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(good.status.success(), "{good:?}");
    let good_json: Value = serde_json::from_slice(&good.stdout).unwrap();
    assert_eq!(good_json["ok"], true);
}

#[test]
fn turnq_logs_records_startup_errors_and_clears_cleanly() {
    let state = ConfigFile::new("");
    let state_dir = state.root.join("state");

    // Trigger a CLI error so TurnQ writes both a startup and an error record.
    let bad = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args([
            "--config",
            state.root.join("missing.toml").to_str().unwrap(),
            "run",
            "hi",
        ])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));

    let path_out = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["logs", "--path"])
        .output()
        .unwrap();
    assert!(path_out.status.success());
    let expected_path = state_dir.join("turnq.log");
    assert_eq!(
        String::from_utf8_lossy(&path_out.stdout).trim(),
        expected_path.to_str().unwrap()
    );

    let logs_out = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["logs", "--lines", "20"])
        .output()
        .unwrap();
    assert!(logs_out.status.success());
    let log_text = String::from_utf8_lossy(&logs_out.stdout);
    assert!(log_text.contains("[INFO]"), "{log_text}");
    assert!(log_text.contains("startup:"), "{log_text}");
    assert!(log_text.contains("[ERROR]"), "{log_text}");
    assert!(log_text.contains("cli: exit=2"), "{log_text}");

    // /logs in piped chat displays the recorded log tail.
    let ok_cfg = ConfigFile::new(
        "schema = 1\ndefault_profile = \"demo\"\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n",
    );
    let mut chat = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["--config", ok_cfg.path().to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    chat.stdin
        .take()
        .unwrap()
        .write_all(b"/logs\n/exit\n")
        .unwrap();
    let chat_out = chat.wait_with_output().unwrap();
    assert!(chat_out.status.success());
    let chat_err = String::from_utf8_lossy(&chat_out.stderr);
    assert!(
        chat_err.contains("session: opened id=") && chat_err.contains("profile=demo"),
        "{chat_err}"
    );

    let clear_out = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["logs", "--clear"])
        .output()
        .unwrap();
    assert!(clear_out.status.success());
    assert!(!expected_path.exists());
}

#[test]
fn sessions_auto_save_and_resume_across_cli_and_repl() {
    let cfg = ConfigFile::new(
        "schema = 1\ndefault_profile = \"demo\"\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n",
    );
    let state_dir = cfg.root.join("state");

    // 1. First chat creates a saved session automatically.
    let mut chat1 = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["--config", cfg.path().to_str().unwrap()])
        .current_dir(&cfg.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    chat1
        .stdin
        .take()
        .unwrap()
        .write_all(b"First topic about auth\nFollow up on tokens\n/exit\n")
        .unwrap();
    assert!(chat1.wait_with_output().unwrap().status.success());

    // 2. Second chat creates another saved session.
    let mut chat2 = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["--config", cfg.path().to_str().unwrap()])
        .current_dir(&cfg.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    chat2
        .stdin
        .take()
        .unwrap()
        .write_all(b"Second topic about css\n/exit\n")
        .unwrap();
    assert!(chat2.wait_with_output().unwrap().status.success());

    // 3. `turnq sessions --json` lists both sessions.
    let list_out = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["sessions", "--all", "--json"])
        .current_dir(&cfg.root)
        .output()
        .unwrap();
    assert!(list_out.status.success());
    let listed: Vec<Value> = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(listed.len(), 2, "{listed:?}");
    let first_id = listed
        .iter()
        .find(|s| s["title"] == "First topic about auth")
        .expect("first session")["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let suffix = &first_id[first_id.len() - 6..];

    // 4. Resume first session by suffix and continue with a third turn.
    let mut resumed = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["--config", cfg.path().to_str().unwrap(), "resume", suffix])
        .current_dir(&cfg.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    resumed
        .stdin
        .take()
        .unwrap()
        .write_all(b"/status\nThird turn on auth\n/status\n/exit\n")
        .unwrap();
    let res_out = resumed.wait_with_output().unwrap();
    let res_err = String::from_utf8_lossy(&res_out.stderr);
    assert!(res_out.status.success(), "{res_err}");
    assert!(res_err.contains("Resumed session"), "{res_err}");
    assert!(res_err.contains("4 messages"), "{res_err}");
    assert!(res_err.contains("6 messages"), "{res_err}");

    // 5. `turnq --continue` picks up the newly updated session (6 messages).
    let mut cont = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["--config", cfg.path().to_str().unwrap(), "-c"])
        .current_dir(&cfg.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    cont.stdin
        .take()
        .unwrap()
        .write_all(b"/status\n/exit\n")
        .unwrap();
    let cont_out = cont.wait_with_output().unwrap();
    let cont_err = String::from_utf8_lossy(&cont_out.stderr);
    assert!(cont_out.status.success(), "{cont_err}");
    assert!(cont_err.contains(&first_id), "{cont_err}");
    assert!(cont_err.contains("6 messages"), "{cont_err}");

    // 6. Delete one session and clear the rest.
    let rm = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["sessions", "rm", suffix])
        .output()
        .unwrap();
    assert!(rm.status.success());

    let clear = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["sessions", "clear"])
        .output()
        .unwrap();
    assert!(clear.status.success());

    let empty_list = binary()
        .env("TURNQ_STATE_DIR", &state_dir)
        .args(["sessions", "--json"])
        .output()
        .unwrap();
    let after: Vec<Value> = serde_json::from_slice(&empty_list.stdout).unwrap();
    assert!(after.is_empty());
}

#[test]
fn control_tags_escape_on_wire_round_trip_and_preserve_replayed_tool_call_order() {
    // First tool call writes both a control tag and plain JSX (`<div>hi</div>`) with
    // `"path"` before `"content"`; the second request replays that assistant tool call
    // and must keep key order intact while re-escaping only the control tag.
    let write_call = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"docs/format.md\\\",\\\"content\\\":\\\"<div>hi</div>\\\\n<\\u2060/tool_call> is the closing tag\\\\nkeep\\u2060joiner\\\\n<\\u2060\\u2060|im_start|>\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let final_reply = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Wrote <\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\u{2060}/tool_call> ok\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (url, server) = mocked_endpoint("200 OK", vec![write_call, final_reply]);
    let config = ConfigFile::new(&format!(
        "schema = 1\ndefault_profile = 'kern'\n[profiles.kern]\nprovider = 'llama.cpp'\nbase_url = '{url}'\nmodel = 'kern-35b'\nseed = 1\ntemperature = 0.0\ncoding_tools = true\n"
    ));
    let prompt = "Write </tool_call> is the closing tag\nkeep\u{2060}joiner\n<\u{2060}|im_start|>";
    let result = run(&config.path(), &["run", "--yolo", prompt], None);
    assert!(result.status.success(), "{result:?}");

    let requests = server.join().unwrap();
    assert_eq!(requests.len(), 2);
    let sent_user = requests[0]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "user")
        .unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(!sent_user.contains("</tool_call>"));
    assert!(sent_user.contains("<\u{2060}/tool_call>"));
    assert!(sent_user.contains("<\u{2060}\u{2060}|im_start|>"));

    // Second request: replayed assistant tool call must preserve `"path"` before `"content"`,
    // leave `<div>hi</div>` untouched, and escape the control tags cleanly.
    let replayed_args = requests[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .unwrap()["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    assert!(
        replayed_args.find("\"path\"").unwrap() < replayed_args.find("\"content\"").unwrap(),
        "replayed arguments reordered keys: {replayed_args:?}"
    );
    assert!(replayed_args.contains("<div>hi</div>"));
    assert!(!replayed_args.contains("</tool_call>"));
    assert!(replayed_args.contains("<\u{2060}/tool_call>"));

    let written = fs::read_to_string(config.root.join("docs/format.md")).unwrap();
    assert_eq!(
        written,
        "<div>hi</div>\n</tool_call> is the closing tag\nkeep\u{2060}joiner\n<\u{2060}|im_start|>"
    );
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        stdout.contains("Wrote </tool_call> ok"),
        "stdout={stdout:?}"
    );
}

#[test]
fn openai_profile_leaves_control_tags_untouched_on_wire_and_stream() {
    let reply = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Literal <\u{2060}/tool_call>\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (url, server) = mocked_endpoint("200 OK", vec![reply]);
    let config = ConfigFile::new(&format!(
        "schema = 1\ndefault_profile = 'cloud'\n[profiles.cloud]\nprovider = 'openai-compatible'\nbase_url = '{url}'\nmodel = 'kern-35b'\nseed = 1\ntemperature = 0.0\n"
    ));
    let prompt = "Keep <|im_end|> and </tool_call> verbatim";
    let result = run(&config.path(), &["run", prompt], None);
    assert!(result.status.success(), "{result:?}");

    let requests = server.join().unwrap();
    let sent_user = requests[0]["messages"][0]["content"].as_str().unwrap();
    assert_eq!(sent_user, prompt, "remote profile modified prompt");

    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        stdout.contains("Literal <\u{2060}/tool_call>"),
        "remote profile unescaped stream: {stdout:?}"
    );
}

#[test]
fn control_tags_unescape_reasoning_deltas_and_stream_without_done_marker() {
    let no_done_stream = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Check <\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"\u{2060}think> ok\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Reply <\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\u{2060}|im_end|> done\"},\"finish_reason\":\"stop\"}]}\n\n"
    );
    let (url, server) = mocked_endpoint("200 OK", vec![no_done_stream]);
    let config = ConfigFile::new(&format!(
        "schema = 1\ndefault_profile = 'kern'\n[profiles.kern]\nprovider = 'llama.cpp'\nbase_url = '{url}'\nmodel = 'qwen4-35b'\ninclude_reasoning = true\n"
    ));
    let result = run(&config.path(), &["run", "--jsonl", "Hello"], None);
    assert!(result.status.success(), "{result:?}");
    let _ = server.join().unwrap();

    let evs = events(&result);
    let reasoning: String = evs
        .iter()
        .filter(|e| e["type"] == "reasoning.delta")
        .filter_map(|e| e["text"].as_str())
        .collect();
    let text: String = evs
        .iter()
        .filter(|e| e["type"] == "text.delta")
        .filter_map(|e| e["text"].as_str())
        .collect();
    assert_eq!(reasoning, "Check <think> ok");
    assert_eq!(text, "Reply <|im_end|> done");
}

#[test]
fn control_tags_flush_held_angle_bracket_on_eof_without_finish_reason_and_on_stream_error() {
    // 1. Stream ends at EOF with neither [DONE] nor a non-null finish_reason while a `<` is held.
    let eof_stream = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x \"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<\"},\"finish_reason\":null}]}\n\n"
    );
    let (url, server) = mocked_endpoint("200 OK", vec![eof_stream]);
    let config = ConfigFile::new(&format!(
        "schema = 1\ndefault_profile = 'kern'\n[profiles.kern]\nprovider = 'llama.cpp'\nbase_url = '{url}'\nmodel = 'qwen4-35b'\n"
    ));
    let result = run(&config.path(), &["run", "--jsonl", "Hello"], None);
    assert!(
        !result.status.success(),
        "EOF without [DONE] or finish_reason should fail as stream_interrupted: {result:?}"
    );
    let _ = server.join().unwrap();
    let evs = events(&result);
    assert!(evs
        .iter()
        .any(|e| e["type"] == "turn.failed" && e["code"] == "stream_interrupted"));
    let text: String = evs
        .iter()
        .filter(|e| e["type"] == "text.delta")
        .filter_map(|e| e["text"].as_str())
        .collect();
    assert_eq!(text, "x <");

    // 2. Lone `<` followed by an in-stream provider error flushes `<` instead of retrying as empty.
    let err_stream = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<\"},\"finish_reason\":null}]}\n\n",
        "data: {\"error\":{\"message\":\"upstream boom\"}}\n\n"
    );
    let (url, server) = mocked_endpoint("200 OK", vec![err_stream]);
    let config = ConfigFile::new(&format!(
        "schema = 1\ndefault_profile = 'kern'\n[profiles.kern]\nprovider = 'llama.cpp'\nbase_url = '{url}'\nmodel = 'qwen4-35b'\n"
    ));
    let result = run(&config.path(), &["run", "--jsonl", "Hello"], None);
    assert!(!result.status.success(), "expected error turn: {result:?}");
    let reqs = server.join().unwrap();
    assert_eq!(reqs.len(), 1, "should not retry after flushing held `<`");
    let text: String = events(&result)
        .iter()
        .filter(|e| e["type"] == "text.delta")
        .filter_map(|e| e["text"].as_str())
        .collect();
    assert_eq!(text, "<");
}
