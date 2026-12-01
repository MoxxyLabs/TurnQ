use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-setup-cli-{:016x}",
            u64::from_ne_bytes(random)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
        command
            .env("TURNQ_CONFIG", self.0.join("config.toml"))
            .env_remove("TURNQ_PROFILE")
            .stdin(Stdio::null());
        command
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn missing_configuration_and_explicit_setup_leave_piped_sessions_untouched() {
    let fixture = Fixture::new();
    for (args, diagnostic) in [
        (&[][..], "Configuration not found"),
        (&["setup"][..], "requires an interactive terminal"),
    ] {
        let output = fixture.command().args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains(diagnostic));
        assert!(output.stdout.is_empty());
        assert!(!fixture.0.join("config.toml").exists());
    }
}

#[test]
fn offline_demo_runs_through_the_normal_jsonl_path() {
    let fixture = Fixture::new();
    fs::write(
        fixture.0.join("config.toml"),
        "schema = 1\ndefault_profile = \"demo\"\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n",
    )
    .unwrap();
    let output = fixture
        .command()
        .args(["run", "--jsonl", "hello demo"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let events: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events[0]["type"], "turn.started");
    assert_eq!(events.last().unwrap()["type"], "turn.completed");
    assert!(events
        .iter()
        .any(|event| event["type"] == "text.delta" && event["text"] == "hello demo"));
}
