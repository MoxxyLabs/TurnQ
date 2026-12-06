#![cfg(unix)]
//! `turnq mcp` against fixture servers: a local stdio one, an older HTTP with
//! SSE one, and remote ones behind OAuth.
use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new(config: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-mcp-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("config.toml"), config).unwrap();
        Self { root }
    }

    fn config(&self) -> PathBuf {
        self.root.join("config.toml")
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
        command
            .current_dir(&self.root)
            .env_remove("TURNQ_CONFIG")
            .env_remove("TURNQ_PROFILE")
            .env("TURNQ_CONFIG", self.config())
            .env("TURNQ_CREDENTIALS_PATH", self.root.join("credentials.json"))
            .env("TURNQ_NO_BROWSER", "1")
            .args(args);
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        let output = self.command(args).output().unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
        output
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn server_script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mcp_server.py")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap()
}

/// A model endpoint that answers each request with the next scripted stream.
fn model(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        responses
            .into_iter()
            .map(|response| {
                let (mut connection, _) = listener.accept().unwrap();
                let request = read_body(&connection);
                write!(
                    connection,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{response}",
                    response.len()
                )
                .unwrap();
                serde_json::from_slice(&request).unwrap()
            })
            .collect()
    });
    (format!("http://127.0.0.1:{port}/v1"), server)
}

fn read_body(connection: &TcpStream) -> Vec<u8> {
    let mut reader = BufReader::new(connection);
    let mut length = 0;
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" {
            break;
        }
        if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    body
}

fn stream(delta: &str, finish: &str) -> String {
    format!(
        "data: {{\"choices\":[{{\"delta\":{delta},\"finish_reason\":\"{finish}\"}}]}}\r\n\r\ndata: [DONE]\r\n\r\n"
    )
}

fn profile(url: &str) -> String {
    format!(
        "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'llama.cpp'\nbase_url = '{url}'\nmodel = 'fixture'\n"
    )
}

fn calls(calls: &[(&str, &str)]) -> String {
    let calls: Vec<_> = calls
        .iter()
        .enumerate()
        .map(|(index, (name, arguments))| {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            serde_json::json!({"index": index, "id": format!("call{id}"), "type": "function",
                "function": {"name": name, "arguments": arguments}})
        })
        .collect();
    stream(
        &serde_json::json!({ "tool_calls": calls }).to_string(),
        "tool_calls",
    )
}

#[test]
fn a_local_server_is_added_checked_used_by_the_model_and_removed() {
    let load_call = calls(&[("mcp_load", r#"{"server":"echo"}"#)]);
    let run_calls = calls(&[
        (
            "mcp_call",
            r#"{"server":"echo","tool":"echo","arguments":{"text":"hi"}}"#,
        ),
        (
            "mcp_call",
            r#"{"server":"echo","tool":"fail","arguments":{}}"#,
        ),
    ]);
    let (url, requests) = model(vec![
        load_call,
        run_calls,
        stream(r#"{"content":"Done."}"#, "stop"),
    ]);
    let fixture = Fixture::new(&profile(&url));
    let script = server_script();
    let added = fixture.run(&[
        "mcp",
        "add",
        "echo",
        "--",
        "python3",
        script.to_str().unwrap(),
        "stdio",
    ]);
    assert!(
        stdout(&added).contains("Connected: 2 tools."),
        "{}",
        stdout(&added)
    );
    let duplicate = fixture
        .command(&["mcp", "add", "echo", "--", "python3"])
        .output()
        .unwrap();
    assert!(!duplicate.status.success());

    let listed = json(&fixture.run(&["mcp", "list", "--json"]));
    assert_eq!(listed[0]["name"], "echo");
    assert_eq!(listed[0]["status"], "connected");
    assert_eq!(listed[0]["eager"], false);
    assert_eq!(listed[0]["tools"], serde_json::json!(["echo", "fail"]));
    let shown = stdout(&fixture.run(&["mcp", "get", "echo"]));
    assert!(shown.contains("loading: on demand"), "{shown}");
    assert!(shown.contains("✓ connected · 2 tools"), "{shown}");
    assert!(shown.contains("Repeat the text back."), "{shown}");

    let answered = fixture.run(&["run", "--jsonl", "Say hi through echo"]);
    assert!(stdout(&answered).contains("Done."));
    let requests = requests.join().unwrap();
    let offered: Vec<_> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(offered, ["mcp_call", "mcp_load"]);
    // Catalog description cached during `turnq mcp add` is surfaced in mcp_load.
    let load_tool = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["function"]["name"] == "mcp_load")
        .unwrap();
    let load_desc = load_tool["function"]["description"].as_str().unwrap();
    assert!(
        load_desc.contains("- echo: Echo fixture server for testing."),
        "{load_desc}"
    );
    // Tool definitions stay identical across steps so KV cache prefix is never invalidated.
    assert_eq!(requests[0]["tools"], requests[1]["tools"]);
    assert_eq!(requests[0]["tools"], requests[2]["tools"]);

    // mcp_load returns full tool schemas with $schema stripped.
    let loaded_payload: Value =
        serde_json::from_str(requests[1]["messages"][2]["content"].as_str().unwrap()).unwrap();
    assert_eq!(loaded_payload["server"], "echo");
    assert_eq!(loaded_payload["tool_count"], 2);
    assert!(
        loaded_payload["tools"][0]["parameters"]
            .get("$schema")
            .is_none(),
        "{loaded_payload}"
    );

    // mcp_call invokes read-only tools directly and respects approval for non-read-only tools.
    let echo_result = &requests[2]["messages"][4];
    assert_eq!(echo_result["role"], "tool");
    assert_eq!(echo_result["content"], r#"{"output":"echo: hi"}"#);
    // fail is not read-only, and a run without a terminal cannot ask about it.
    let declined = requests[2]["messages"][5]["content"].as_str().unwrap();
    assert!(declined.contains("needs the user's approval"), "{declined}");
    let warning = String::from_utf8_lossy(&answered.stderr);
    assert!(
        warning.contains("approval = \"auto\" under [mcp_servers.echo]"),
        "{warning}"
    );

    fixture.run(&["mcp", "remove", "echo"]);
    fixture.run(&[
        "mcp",
        "add",
        "echo",
        "--description",
        "Custom echo helper",
        "--approval",
        "auto",
        "--",
        "python3",
        script.to_str().unwrap(),
        "stdio",
    ]);
    let shown = stdout(&fixture.run(&["mcp", "get", "echo"]));
    assert!(shown.contains("desc:    Custom echo helper"), "{shown}");
    assert!(shown.contains("approval: auto"), "{shown}");
    let wrong = fixture
        .command(&["mcp", "add", "x", "--approval", "never", "--", "python3"])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("--approval takes auto or prompt."));
    let call = calls(&[("mcp_call", r#"{"server":"echo","tool":"fail"}"#)]);
    let (url, requests) = model(vec![call, stream(r#"{"content":"Done."}"#, "stop")]);
    let config = fs::read_to_string(fixture.config()).unwrap();
    let base = config
        .lines()
        .find(|line| line.starts_with("base_url"))
        .unwrap();
    fs::write(
        fixture.config(),
        config.replace(base, &format!("base_url = '{url}'")),
    )
    .unwrap();
    fixture.run(&["run", "--jsonl", "Try fail"]);
    let requests = requests.join().unwrap();
    let load_tool = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["function"]["name"] == "mcp_load")
        .unwrap();
    assert!(
        load_tool["function"]["description"]
            .as_str()
            .unwrap()
            .contains("- echo: Custom echo helper"),
        "{load_tool}"
    );
    assert_eq!(
        requests[1]["messages"][2]["content"],
        r#"{"error":"it broke"}"#
    );

    fixture.run(&["mcp", "remove", "echo"]);
    let config = fs::read_to_string(fixture.config()).unwrap();
    assert!(!config.contains("mcp_servers"), "{config}");
    let catalog = fs::read_to_string(fixture.root.join("mcp-catalog.json")).unwrap_or_default();
    assert!(!catalog.contains("\"echo\""), "{catalog}");
}

#[test]
fn a_lazy_server_is_not_started_when_the_model_does_not_use_it() {
    let (url, requests) = model(vec![stream(r#"{"content":"Just chatting."}"#, "stop")]);
    let mut cfg = profile(&url);
    cfg.push_str(
        "[mcp_servers.never]\ncommand = 'turnq-no-such-lazy-server'\ndescription = 'Unused server'\n",
    );
    let fixture = Fixture::new(&cfg);
    let answered = fixture.run(&["run", "--jsonl", "Say hello"]);
    assert!(stdout(&answered).contains("Just chatting."));
    // Because `never` is lazy and was never loaded, TurnQ never spawned it and logged no failure.
    let stderr = String::from_utf8_lossy(&answered.stderr);
    assert!(
        !stderr.contains("turnq-no-such-lazy-server") && !stderr.contains("is unavailable"),
        "{stderr}"
    );
    let requests = requests.join().unwrap();
    let offered: Vec<_> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(offered, ["mcp_call", "mcp_load"]);
}

#[test]
fn an_eager_server_offers_direct_tools_at_startup() {
    let call = calls(&[("mcp__echo__echo", r#"{"text":"eager hi"}"#)]);
    let (url, requests) = model(vec![call, stream(r#"{"content":"Done."}"#, "stop")]);
    let fixture = Fixture::new(&profile(&url));
    let script = server_script();
    fixture.run(&[
        "mcp",
        "add",
        "echo",
        "--eager",
        "--approval",
        "auto",
        "--",
        "python3",
        script.to_str().unwrap(),
        "stdio",
    ]);
    let answered = fixture.run(&["run", "--jsonl", "Say hi eagerly"]);
    assert!(stdout(&answered).contains("Done."));
    let requests = requests.join().unwrap();
    let offered: Vec<_> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(offered, ["mcp__echo__echo", "mcp__echo__fail"]);
    assert_eq!(
        requests[1]["messages"][2]["content"],
        r#"{"output":"echo: eager hi"}"#
    );
}

#[test]
fn a_broken_server_is_reported_without_stopping_the_others() {
    let fixture = Fixture::new(
        "schema = 1\n[mcp_servers.missing]\ncommand = 'turnq-no-such-server'\n[mcp_servers.off]\ncommand = 'x'\nenabled = false\n",
    );
    let listed = json(&fixture.run(&["mcp", "list", "--json"]));
    assert_eq!(listed[0]["name"], "missing");
    assert_eq!(listed[0]["status"], "failed");
    assert!(listed[0]["error"].as_str().unwrap().contains("not found"));
    assert_eq!(listed[1]["status"], "disabled");
    let table = stdout(&fixture.run(&["mcp"]));
    assert!(
        table.contains("✗ command \"turnq-no-such-server\" was not found"),
        "{table}"
    );
}

struct Remote(Child);

impl Drop for Remote {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Start the fixture server in a remote mode and return it with its port.
fn remote(mode: &[&str]) -> (Remote, String) {
    let mut child = Command::new("python3")
        .arg(server_script())
        .args(mode)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut port = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut port)
        .unwrap();
    (Remote(child), port.trim().to_owned())
}

#[test]
fn a_server_on_the_older_http_with_sse_transport_works() {
    let call = calls(&[(
        "mcp_call",
        r#"{"server":"legacy","tool":"echo","arguments":{"text":"over sse"}}"#,
    )]);
    let (url, requests) = model(vec![call, stream(r#"{"content":"Done."}"#, "stop")]);
    let (_server, port) = remote(&["sse"]);
    let fixture = Fixture::new(&profile(&url));
    let added = fixture.run(&[
        "mcp",
        "add",
        "legacy",
        "--url",
        &format!("http://127.0.0.1:{port}/sse"),
    ]);
    assert!(
        stdout(&added).contains("Connected: 2 tools."),
        "{}",
        stdout(&added)
    );
    let answered = fixture.run(&["run", "--jsonl", "Echo over SSE"]);
    assert!(stdout(&answered).contains("Done."));
    let requests = requests.join().unwrap();
    assert_eq!(
        requests[1]["messages"][2]["content"],
        r#"{"output":"echo: over sse"}"#
    );
}

/// Run `turnq mcp login NAME`, act as the browser, and return the sign-in
/// link and what the command printed after it.
fn sign_in(fixture: &Fixture, name: &str, env: &[(&str, &str)]) -> (String, Vec<String>) {
    let mut login = fixture
        .command(&["mcp", "login", name])
        .envs(env.iter().copied())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(login.stdout.take().unwrap()).lines();
    let deadline = Instant::now() + Duration::from_secs(20);
    let link = loop {
        assert!(Instant::now() < deadline, "no sign-in link");
        let line = lines.next().unwrap().unwrap();
        if let Some(link) = line.trim().strip_prefix("http") {
            break format!("http{link}");
        }
    };
    // The browser: the authorization server approves and redirects to TurnQ.
    let (status, callback) = http_get(&link);
    assert!(status.contains("302"), "{status}");
    let (status, _) = http_get(&callback);
    assert!(status.contains("200"), "{status}");
    let rest: Vec<_> = lines.map_while(Result::ok).collect();
    assert!(login.wait().unwrap().success(), "{rest:?}");
    (link, rest)
}

fn http_get(url: &str) -> (String, String) {
    let rest = url.strip_prefix("http://").unwrap();
    let (host, path) = rest.split_once('/').unwrap();
    let mut connection = TcpStream::connect(host).unwrap();
    connection
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    write!(
        connection,
        "GET /{path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut response = String::new();
    connection.read_to_string(&mut response).unwrap();
    let status = response.lines().next().unwrap_or_default().to_owned();
    let location = response
        .lines()
        .find_map(|line| line.strip_prefix("Location: "))
        .unwrap_or_default()
        .to_owned();
    (status, location)
}

#[test]
fn a_remote_server_signs_in_through_the_browser_and_keeps_the_token() {
    let (_server, port) = remote(&["http"]);
    let fixture = Fixture::new(&format!(
        "schema = 1\n[mcp_servers.remote]\nurl = 'http://127.0.0.1:{port}/mcp'\n"
    ));
    let before = json(&fixture.run(&["mcp", "list", "--json"]));
    assert_eq!(before[0]["status"], "needs_login");

    let (_, rest) = sign_in(&fixture, "remote", &[]);
    assert!(
        rest.contains(&"Signed in to remote.".to_owned()),
        "{rest:?}"
    );
    assert!(
        rest.iter()
            .any(|line| line.starts_with("Connected: 2 tools.")),
        "{rest:?}"
    );

    let saved = fixture.root.join("mcp-oauth.json");
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&saved).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let shown = stdout(&fixture.run(&["mcp", "get", "remote"]));
    assert!(shown.contains("✓ connected · 2 tools"), "{shown}");

    let signed_out = stdout(&fixture.run(&["mcp", "logout", "remote"]));
    assert!(signed_out.contains("Signed out of remote."), "{signed_out}");
    let after = json(&fixture.run(&["mcp", "list", "--json"]));
    assert_eq!(after[0]["status"], "needs_login");
}

#[test]
fn a_server_without_client_registration_signs_in_with_a_configured_client() {
    let (_server, port) = remote(&["http", "static"]);
    let url = format!("http://127.0.0.1:{port}/mcp");
    let fixture = Fixture::new(&format!("schema = 1\n[mcp_servers.plain]\nurl = '{url}'\n"));
    let refused = fixture
        .command(&["mcp", "login", "plain"])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(
        message.contains("does not let TurnQ register itself")
            && message.contains("[mcp_servers.plain.oauth]"),
        "{message}"
    );

    let callback_port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
        .to_string();
    let added = fixture.run(&[
        "mcp",
        "add",
        "app",
        "--url",
        &url,
        "--client-id",
        "static-client",
        "--client-secret-env-var",
        "FIXTURE_SECRET",
        "--callback-port",
        &callback_port,
    ]);
    assert!(
        stdout(&added).contains("app needs a sign-in."),
        "{}",
        stdout(&added)
    );
    let config = fs::read_to_string(fixture.config()).unwrap();
    assert!(
        config.contains("oauth = { client_id = \"static-client\", client_secret_env_var = \"FIXTURE_SECRET\", callback_port = "),
        "{config}"
    );
    let missing = fixture.command(&["mcp", "login", "app"]).output().unwrap();
    assert!(String::from_utf8_lossy(&missing.stderr).contains("Set FIXTURE_SECRET"));

    let (link, rest) = sign_in(&fixture, "app", &[("FIXTURE_SECRET", "shh")]);
    assert!(link.contains("client_id=static-client"), "{link}");
    assert!(
        link.contains(&format!(
            "redirect_uri=http%3A%2F%2F127.0.0.1%3A{callback_port}%2Fcallback"
        )),
        "{link}"
    );
    assert!(
        rest.iter()
            .any(|line| line.starts_with("Connected: 2 tools.")),
        "{rest:?}"
    );
    let shown = stdout(&fixture.run(&["mcp", "get", "app"]));
    assert!(
        shown.contains(&format!("oauth:   client static-client, secret from $FIXTURE_SECRET, callback port {callback_port}")),
        "{shown}"
    );
}
