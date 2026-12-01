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
        stderr.contains("Remote · cloud (openai-compatible)"),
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
