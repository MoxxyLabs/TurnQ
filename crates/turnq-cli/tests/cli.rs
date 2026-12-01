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
const LOAD_SKILL_STREAM: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"skill1\",\"type\":\"function\",\"function\":{\"name\":\"load_skill\",\"arguments\":\"{\\\"name\\\":\\\"release-notes\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\r\n\r\n",
    "data: [DONE]\r\n\r\n"
);
const SKILL_TEXT: &str = "Start with a short summary of user-visible changes.";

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

fn skill_config(url: &str, paths: &[&str], with_tools: bool) -> ConfigFile {
    let paths = toml::Value::Array(
        paths
            .iter()
            .map(|path| toml::Value::String((*path).into()))
            .collect(),
    );
    let config = ConfigFile::new(&format!(
        "{}\nskills = {paths}\ntools = {with_tools}\n",
        local_config(url),
    ));
    let dir = config.root.join("skills/release-notes");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("SKILL.md"),
        include_str!("../../../examples/skills/release-notes/SKILL.md"),
    )
    .unwrap();
    config
}

#[test]
fn configured_skill_is_listed_and_sent_with_an_explicit_prompt() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = skill_config(&url, &["skills"], false);
    let listed = run(&config.path(), &["skills", "list"], None);
    assert!(listed.status.success(), "{listed:?}");
    let listing = std::str::from_utf8(&listed.stdout).unwrap();
    assert!(listing.contains("release-notes"));
    assert!(listing.contains("Turn a list of changes into concise release notes"));
    let output = run(
        &config.path(),
        &[
            "run",
            "--skill",
            "release-notes",
            "Draft notes for the menu fix",
        ],
        None,
    );
    assert!(output.status.success(), "{output:?}");
    let requests = server.join().unwrap();
    let messages = requests[0]["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "system");
    assert!(messages[0]["content"]
        .as_str()
        .unwrap()
        .contains(SKILL_TEXT));
    assert_eq!(
        messages[1],
        json!({"role": "user", "content": "Draft notes for the menu fix"})
    );
}

#[test]
fn the_model_can_read_a_skill_without_retaining_its_instructions() {
    let (url, server) = mocked_endpoint("200 OK", vec![LOAD_SKILL_STREAM, STREAM, STREAM]);
    let config = skill_config(&url, &["skills/release-notes/SKILL.md"], true);
    let output = run(
        &config.path(),
        &[],
        Some("Draft the release notes\nNext question\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, "Héllo\nHéllo\n".as_bytes());
    let requests = server.join().unwrap();
    let function = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| &tool["function"])
        .find(|function| function["name"] == "load_skill")
        .unwrap();
    assert_eq!(
        function["parameters"]["properties"]["name"]["enum"],
        json!(["release-notes"])
    );
    assert!(!requests[0].to_string().contains(SKILL_TEXT));
    let tool_result = &requests[1]["messages"][2];
    assert_eq!(tool_result["role"], "tool");
    assert_eq!(tool_result["tool_call_id"], "skill1");
    assert!(tool_result["content"]
        .as_str()
        .unwrap()
        .contains(SKILL_TEXT));
    assert!(!requests[2].to_string().contains(SKILL_TEXT));
    assert_eq!(requests[2]["messages"][2]["tool_call_id"], "skill1");
}

#[test]
fn duplicate_skill_names_across_explicit_paths_are_rejected() {
    let config = skill_config(
        "http://127.0.0.1:8080/v1",
        &["skills", "skills/release-notes"],
        false,
    );
    let output = run(&config.path(), &["skills", "list"], None);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(std::str::from_utf8(&output.stderr)
        .unwrap()
        .contains("Duplicate skill name"));
}

#[test]
fn trusted_slash_action_writes_locally_and_prompt_hook_reaches_the_provider() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM]);
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/prompt-style/turnq-plugin.toml");
    let quoted = toml::Value::String(manifest.to_str().unwrap().to_owned());
    let config = ConfigFile::new(&format!(
        "{}\n[[profiles.local.extensions]]\nmanifest = {quoted}\nactions = true\nprompt_hook = true\n",
        local_config(&url),
    ));
    let output = run(
        &config.path(),
        &[],
        Some("/style Show   this\nDraft a heading\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, "Héllo\n".as_bytes());
    let console = std::str::from_utf8(&output.stderr).unwrap();
    assert!(
        console.contains("Answer concisely. Preview: Show   this"),
        "{console}"
    );
    let requests = server.join().unwrap();
    assert_eq!(
        requests[0]["messages"][0]["content"],
        "Answer concisely.\n\nDraft a heading"
    );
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

#[test]
fn model_can_invoke_the_public_echo_tool_and_continue_its_turn() {
    const TOOL_CALL: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_echo","type":"function","function":{"name":"echo","arguments":"{\"text\":"}}]}}]}"#,
        "\n\n",
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"tool input\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        "\n\ndata: [DONE]\n\n",
    );
    let (url, server) = mocked_endpoint("200 OK", vec![TOOL_CALL, STREAM]);
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/echo/turnq-plugin.toml");
    let manifest = serde_json::to_string(manifest.to_str().expect("UTF-8 manifest path")).unwrap();
    let config = ConfigFile::new(&format!(
        "{}tools = true\nplugins = [{manifest}]\n",
        local_config(&url)
    ));
    let result = run(&config.path(), &["run", "--jsonl", "Try echo"], None);
    assert!(result.status.success(), "{result:?}");
    assert_event_order(
        &events(&result),
        &[
            "turn.started",
            "tool.started",
            "tool.completed",
            "text.delta",
            "text.delta",
            "turn.completed",
        ],
    );
    let requests = server.join().unwrap();
    assert_eq!(requests[0]["tools"][0]["function"]["name"], "echo");
    let continuation = &requests[1]["messages"];
    assert_eq!(continuation[1]["tool_calls"][0]["id"], "call_echo");
    assert_eq!(continuation[2]["role"], "tool");
    assert_eq!(continuation[2]["tool_call_id"], "call_echo");
    let echo_result: Value =
        serde_json::from_str(continuation[2]["content"].as_str().unwrap()).unwrap();
    assert_eq!(
        echo_result,
        json!({"content":[{"type":"text","text":"tool input"}]})
    );
}

#[test]
fn remote_stdin_requires_explicit_profile_when_default_selects_cloud() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = ConfigFile::new(&format!("schema = 1\ndefault_profile = 'cloud'\n[profiles.cloud]\nprovider = 'openai-compatible'\nbase_url = '{url}'\nmodel = 'remote-fixture'\n"));
    let implicit = run(&config.path(), &["run", "-"], None);
    assert_eq!(implicit.status.code(), Some(2));
    assert!(implicit.stdout.is_empty());
    assert!(String::from_utf8_lossy(&implicit.stderr).contains("Specify --profile"));
    let explicit = run(
        &config.path(),
        &["run", "--profile", "cloud", "-"],
        Some("remote only"),
    );
    assert!(explicit.status.success(), "{explicit:?}");
    let requests = server.join().unwrap();
    assert_eq!(requests[0]["model"], "remote-fixture");
    assert_eq!(requests[0]["messages"][0]["content"], "remote only");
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
    assert!(console.contains("Conversation context kept"), "{console}");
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
fn piped_session_preserves_local_history_and_starts_remote_fresh() {
    let (local_url, local_server) = mocked_endpoint("200 OK", vec![STREAM, STREAM]);
    let (cloud_url, cloud_server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = ConfigFile::new(&format!("{}\n[profiles.cloud]\nprovider = 'openai-compatible'\nbase_url = '{cloud_url}'\nmodel = 'remote-fixture'\n", local_config(&local_url)));
    let result = run(&config.path(), &[], Some("/status\nprivate local prompt\n/provider cloud\nsecond local prompt\n/provider cloud new\nnew remote prompt\n/exit\n"));
    assert!(result.status.success(), "{result:?}");
    assert_eq!(result.stdout, "Héllo\nHéllo\nHéllo\n".as_bytes());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("Local · local (llama.cpp)"), "{stderr}");
    assert!(
        stderr.contains("Carrying history requires a terminal confirmation"),
        "{stderr}"
    );
    assert!(
        stderr.contains("Local · cloud (openai-compatible)"),
        "{stderr}"
    );
    let locals = local_server.join().unwrap();
    assert_eq!(
        locals[1]["messages"],
        json!([
            {"role":"user","content":"private local prompt"},
            {"role":"assistant","content":"Héllo"},
            {"role":"user","content":"second local prompt"},
        ])
    );
    let remote = cloud_server.join().unwrap();
    assert_eq!(
        remote[0]["messages"],
        json!([{"role":"user","content":"new remote prompt"}])
    );
}

#[test]
fn restore_after_tool_failure_allows_edit_without_replaying_tools() {
    let (url, server) = mocked_endpoint(
        "200 OK",
        vec![LOAD_SKILL_STREAM, "data: invalid\n\n", STREAM],
    );
    let config = skill_config(&url, &["skills"], true);
    let output = run(
        &config.path(),
        &[],
        Some("original task\n/restore\nrevised task\n/restore\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    let ui = String::from_utf8_lossy(&output.stderr);
    assert!(ui.contains("A tool already started"), "{ui}");
    assert!(ui.contains("Restored message:\noriginal task"), "{ui}");
    assert!(ui.contains("There is no failed message to restore"), "{ui}");
    let requests = server.join().unwrap();
    assert_eq!(requests[1]["messages"][2]["role"], "tool");
    assert_eq!(
        requests[2]["messages"],
        json!([{"role":"user","content":"revised task"}])
    );
}

#[test]
fn switching_to_new_remote_preserves_a_failed_draft_until_explicit_send() {
    let (local_url, local_server) = mocked_endpoint("429 Too Many Requests", vec!["{}"]);
    let (remote_url, remote_server) = mocked_endpoint("200 OK", vec![STREAM]);
    let config = ConfigFile::new(&format!(
        "{}\n[profiles.remote]\nprovider='openai-compatible'\nbase_url='{remote_url}'\nmodel='remote'\n",
        local_config(&local_url)
    ));
    let output = run(
        &config.path(),
        &[],
        Some("saved draft\n/provider remote new\n/restore\n/send\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("Restored message:\nsaved draft"));
    assert_eq!(local_server.join().unwrap().len(), 1);
    assert_eq!(
        remote_server.join().unwrap()[0]["messages"],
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
fn compact_plugin_runs_manually_and_before_an_overflowing_request() {
    for manual in [true, false] {
        let (url, server) = mocked_endpoint("200 OK", vec![STREAM; 2]);
        let config = ConfigFile::new(&format!(
            "{}context_tokens = 430\nmax_output_tokens = 50\n",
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
        assert!(estimate + 8 + 50 <= 430);
    }
}

#[test]
fn replacement_compaction_plugin_preserves_history_on_failure_and_can_retry() {
    let (url, server) = mocked_endpoint("200 OK", vec![STREAM; 3]);
    let config = ConfigFile::new(&format!(
        "{}compaction_plugin = 'compactor.toml'\n",
        local_config(&url)
    ));
    fs::write(
        config.root.join("compactor.toml"),
        include_str!("fixtures/compactor/compactor.toml"),
    )
    .unwrap();
    let script = config.root.join("compact.py");
    fs::write(&script, include_str!("fixtures/compactor/compact.py")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let output = run(
        &config.path(),
        &[],
        Some("keep my goal and project requirements intact during this conversation\n/compact\nfollow up\n/compact\ncheck again\n/exit\n"),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("compaction_error"), "{stderr}");
    assert!(stderr.contains("empty or invalid summary"), "{stderr}");
    let requests = server.join().unwrap();
    assert_eq!(
        requests[1]["messages"][0]["content"],
        "keep my goal and project requirements intact during this conversation"
    );
    assert_eq!(requests[1]["messages"][1]["content"], "Héllo");
    assert_eq!(
        requests[2]["messages"][0]["content"],
        "Earlier conversation:\nKeep goal"
    );
}

#[test]
fn an_agent_can_append_a_persistent_statusline_segment_from_chat() {
    const EDIT_LINE: &str = concat!(
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"status1","type":"function","function":{"name":"configure_statusline","arguments":"{\"operation\":\"add\",\"segments\":[\"Branch {branch}\",\"PR #{pr}\"]}"}}]},"finish_reason":"tool_calls"}]}"#,
        "\n\ndata: [DONE]\n\n",
    );
    let (url, server) = mocked_endpoint("200 OK", vec![EDIT_LINE, STREAM]);
    let config = ConfigFile::new(&format!("{}tools = true\n", local_config(&url)));
    let output = run(
        &config.path(),
        &[],
        Some("Show my branch and PR in the footer\n/statusline\n/exit\n"),
    );
    assert!(output.status.success(), "{output:?}");
    let requests = server.join().unwrap();
    assert!(requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["function"]["name"] == "configure_statusline"));
    assert_eq!(requests[1]["messages"][2]["tool_call_id"], "status1");
    assert!(String::from_utf8_lossy(&output.stderr).contains("PR #{pr}"));
    let saved: toml::Value = fs::read_to_string(config.path()).unwrap().parse().unwrap();
    assert_eq!(
        saved["statusline"]["segments"][0].as_str(),
        Some("Branch {branch}")
    );
    assert_eq!(saved["statusline"]["enabled"].as_bool(), Some(true));
}
