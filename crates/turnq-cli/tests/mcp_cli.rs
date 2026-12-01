use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new(base_url: &str, mode: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "turnq-mcp-cli-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        let server = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mcp_server.py");
        let fixture = Self(path);
        fs::write(
            fixture.0.join("config.toml"),
            format!(
                r#"schema = 1
default_profile = "local"
[profiles.local]
provider = "llama.cpp"
model = "fixture"
base_url = {base_url:?}
tools = true

[profiles.local.mcp.echo]
command = {python:?}
args = [{server}, {mode:?}]

[profiles.local.mcp.echo.allow_tools]
mcp_echo = "echo.native"
"#,
                python = if cfg!(windows) {
                    "python.exe"
                } else {
                    "python3"
                },
                server = serde_json::to_string(&server).unwrap(),
            ),
        )
        .unwrap();
        fixture
    }

    fn run(&self) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_turnq"))
            .arg("--config")
            .arg(self.0.join("config.toml"))
            .args(["run", "--profile", "local", "--jsonl", "Try MCP echo"])
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn accept_request(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        match listener.accept() {
            Ok((connection, _)) => {
                connection.set_nonblocking(false).unwrap();
                connection
                    .set_read_timeout(Some(Duration::from_secs(3)))
                    .unwrap();
                return connection;
            }
            Err(error)
                if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => panic!("test model did not receive request: {error}"),
        }
    }
}

fn post_response(connection: &mut TcpStream, events: &[Value]) -> Value {
    let mut buffer = BufReader::new(&mut *connection);
    let mut line = String::new();
    buffer.read_line(&mut line).unwrap();
    assert!(line.starts_with("POST /v1/chat/completions "));
    let mut body_size = None;
    loop {
        line.clear();
        assert_ne!(buffer.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(value) = lower.strip_prefix("content-length:") {
            body_size = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let mut body = vec![0; body_size.unwrap()];
    buffer.read_exact(&mut body).unwrap();
    let mut response = String::new();
    for event in events {
        response += &format!("data: {event}\n\n");
    }
    response += "data: [DONE]\n\n";
    write!(
        connection,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{response}",
        response.len()
    )
    .unwrap();
    serde_json::from_slice(&body).unwrap()
}

fn listener() -> (String, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    (
        format!("http://{}/v1", listener.local_addr().unwrap()),
        listener,
    )
}

fn tool_proposal(name: &str) -> Value {
    json!({"choices":[{"delta":{"tool_calls":[{
        "index":0, "id":"call_mcp", "type":"function",
        "function":{"name":name, "arguments":"{\"text\":\"hello MCP\"}"}
    }]},"finish_reason":"tool_calls"}]})
}

fn transcript(output: &std::process::Output) -> Vec<Value> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn mcp_pagination_ping_and_tool_result_reach_the_model() {
    let (base_url, listener) = listener();
    let server = thread::spawn(move || {
        let first = post_response(&mut accept_request(&listener), &[tool_proposal("mcp_echo")]);
        let second = post_response(
            &mut accept_request(&listener),
            &[json!({"choices":[{"delta":{"content":"echoed by MCP"},"finish_reason":"stop"}]})],
        );
        (first, second)
    });
    let output = Fixture::new(&base_url, "normal").run();
    assert!(output.status.success(), "{output:?}");
    let (first, second) = server.join().unwrap();
    let tools = first["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], "mcp_echo");
    assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    let tool = &second["messages"][2];
    assert_eq!(tool["tool_call_id"], "call_mcp");
    let result: Value = serde_json::from_str(tool["content"].as_str().unwrap()).unwrap();
    assert_eq!(
        result,
        json!({
            "content": [{"type":"text", "text":"hello MCP"}],
            "structuredContent": {"value":"hello MCP"},
            "omittedContentBlocks": 1,
        })
    );
    let events = transcript(&output);
    assert_eq!(
        events
            .iter()
            .map(|event| event["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "turn.started",
            "tool.started",
            "tool.completed",
            "text.delta",
            "turn.completed"
        ]
    );
}

#[test]
fn mcp_annotations_cannot_expose_an_unapproved_tool() {
    let (base_url, listener) = listener();
    let server = thread::spawn(move || {
        post_response(
            &mut accept_request(&listener),
            &[tool_proposal("unapproved")],
        )
    });
    let output = Fixture::new(&base_url, "normal").run();
    assert!(!output.status.success(), "{output:?}");
    let request = server.join().unwrap();
    assert_eq!(request["tools"].as_array().unwrap().len(), 1);
    assert_eq!(
        transcript(&output).last().unwrap()["code"],
        "tool_unavailable"
    );
}

#[test]
fn mcp_rejects_repeated_cursor_and_unsupported_version_before_generation() {
    for (mode, code) in [("cursor", "mcp_protocol"), ("version", "mcp_version")] {
        let (base_url, listener) = listener();
        let output = Fixture::new(&base_url, mode).run();
        assert!(!output.status.success(), "{output:?}");
        assert_eq!(transcript(&output).last().unwrap()["code"], code);
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}
