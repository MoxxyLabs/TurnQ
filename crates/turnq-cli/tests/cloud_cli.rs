#![cfg(unix)]

use std::fs;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new(provider: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-cloud-cli-test-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let fixture = Self(root);
        let executable = if provider == "codex" {
            "codex"
        } else {
            "claude"
        };
        let path = fixture.0.join(executable);
        fs::write(&path, include_bytes!("fixtures/cloud_cli.py")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(fixture.config(), format!(
            "schema = 1\n[profiles.test]\nprovider = {provider:?}\nmodel = \"fixture-model\"\nengine = \"./{executable}\"\nsystem_prompt = \"fixture instructions\"\ninclude_usage = true\ninclude_reasoning = true\n",
        )).unwrap();
        fixture
    }

    fn config(&self) -> PathBuf {
        self.0.join("config.toml")
    }

    fn command(&self, prompt: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
        command
            .args(["run", "--config"])
            .arg(self.config())
            .args(["--profile", "test", "--jsonl", prompt])
            .env("CLAUDE_CODE_OAUTH_TOKEN", "synthetic-fixture-token")
            .env("OPENAI_API_KEY", "other-account-key")
            .env("ANTHROPIC_API_KEY", "other-account-key")
            .env("NOT_FOR_PROVIDER", "private environment marker");
        command
    }

    fn run(&self, prompt: &str) -> Output {
        self.command(prompt).output().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn events(output: &Output) -> Vec<Value> {
    std::str::from_utf8(&output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn codex_cli_uses_chatgpt_auth_and_separates_the_reasoning_phase_and_summary() {
    let output = Fixture::new("codex").run("Hello");
    assert!(output.status.success(), "{output:?}");
    let events = events(&output);
    assert_eq!(events[0]["type"], "turn.started");
    assert_eq!(events[1]["type"], "reasoning.started");
    assert!(events[1]["text"].is_null());
    assert_eq!(events[2]["type"], "reasoning.summary");
    assert_eq!(events[2]["text"], "Provider summary");
    assert_eq!(events[3]["type"], "text.delta");
    assert_eq!(events[3]["text"], "Codex response");
    assert_eq!(events[4]["type"], "turn.completed");
    assert_eq!(
        events[4]["usage"],
        json!({"input_tokens":9,"output_tokens":3})
    );
    assert_eq!(events.len(), 5);
}

#[test]
fn claude_cli_streams_text_once_with_token_only_auth_and_no_tools() {
    let fixture = Fixture::new("claude-code");
    let output = fixture.run("Hello");
    assert!(output.status.success(), "{output:?}");
    let events = events(&output);
    assert_eq!(events[0]["type"], "turn.started");
    assert_eq!(events[1]["type"], "reasoning.started");
    assert!(events[1]["text"].is_null());
    assert_eq!(events[2]["type"], "text.delta");
    assert_eq!(events[2]["text"], "Claude ");
    assert_eq!(events[3]["type"], "text.delta");
    assert_eq!(events[3]["text"], "response");
    assert_eq!(events[4]["type"], "turn.completed");
    assert_eq!(
        events[4]["usage"],
        json!({"input_tokens":9,"output_tokens":3})
    );
    assert_eq!(events.len(), 5);
}

#[test]
fn either_provider_can_hide_its_reasoning_events() {
    for flavor in ["codex", "claude-code"] {
        let fixture = Fixture::new(flavor);
        let config = fs::read_to_string(fixture.config()).unwrap();
        fs::write(
            fixture.config(),
            config.replace("include_reasoning = true", "include_reasoning = false"),
        )
        .unwrap();
        let output = fixture.run("Hello");
        assert!(output.status.success(), "{output:?}");
        assert!(events(&output)
            .iter()
            .all(|event| !event["type"].as_str().unwrap().starts_with("reasoning.")));
    }
}

#[test]
fn native_errors_are_actionable_and_do_not_echo_tool_or_auth_diagnostics() {
    let fixture = Fixture::new("codex");
    let output = fixture.run("auth-failure");
    assert!(!output.status.success());
    let frames = events(&output);
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[1]["type"], "turn.failed");
    assert_eq!(frames[1]["code"], "auth");
    assert!(frames[1]["message"]
        .as_str()
        .unwrap()
        .contains("codex login"));
    assert!(!frames[1]["message"].as_str().unwrap().contains("sensitive"));
    assert!(output.stderr.is_empty());

    let output = fixture.run("tool-failure");
    assert!(!output.status.success());
    let frames = events(&output);
    assert_eq!(frames[1]["code"], "cli_policy");
    assert!(!frames[1]["message"].as_str().unwrap().contains("sensitive"));

    for mode in ["no-login", "api-only"] {
        let marker = fixture.0.join(mode);
        fs::write(&marker, "").unwrap();
        let output = fixture.run("Hello");
        let frames = events(&output);
        assert!(!output.status.success());
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1]["code"], "auth");
        assert!(!frames[1]["message"]
            .as_str()
            .unwrap()
            .contains("private marker"));
        fs::remove_file(marker).unwrap();
    }

    let fixture = Fixture::new("claude-code");
    let output = fixture
        .command("Hello")
        .env_remove("CLAUDE_CODE_OAUTH_TOKEN")
        .output()
        .unwrap();
    let frames = events(&output);
    assert!(!output.status.success());
    assert_eq!(frames[1]["code"], "auth");
    assert!(frames[1]["message"]
        .as_str()
        .unwrap()
        .contains("CLAUDE_CODE_OAUTH_TOKEN"));
}

#[test]
fn cancelling_a_cli_turn_reaps_the_native_child() {
    let fixture = Fixture::new("codex");
    let mut child = fixture
        .command("cancel")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let (send, receive) = mpsc::channel();
    let output = thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if send
                .send(serde_json::from_str::<Value>(&line).unwrap())
                .is_err()
            {
                break;
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs(8);
    let done = loop {
        match receive.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(frame) if frame["type"] == "text.delta" => break true,
            Ok(_) => continue,
            Err(_) => break false,
        }
    };
    if !done {
        let _ = child.kill();
        let _ = child.wait();
        panic!("provider produced no delta before the cancellation deadline");
    }
    assert!(Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .unwrap()
        .success());
    let cancelled = receive.recv_timeout(Duration::from_secs(5));
    if cancelled.is_err() {
        let _ = child.kill();
    }
    assert_eq!(child.wait().unwrap().code(), Some(130));
    output.join().unwrap();
    assert_eq!(cancelled.unwrap()["type"], "turn.cancelled");
    let pid = fs::read_to_string(fixture.0.join("child.pid")).unwrap();
    assert!(!Command::new("kill")
        .args(["-0", pid.trim()])
        .output()
        .unwrap()
        .status
        .success());
}
