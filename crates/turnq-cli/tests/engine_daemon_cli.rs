use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

struct DaemonFixture {
    root: PathBuf,
    state_dir: PathBuf,
}

impl DaemonFixture {
    fn new() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("turnq-daemon-e2e-{pid}-{nanos}"));
        let state_dir = root.join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let fixture_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("llama_routing.py");
        let mock_engine = root.join("mock-llama.py");
        fs::copy(&fixture_src, &mock_engine).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&mock_engine, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let model = root.join("base.gguf");
        fs::write(&model, b"GGUF daemon fixture").unwrap();

        let engine_str = mock_engine.display().to_string().replace('\\', "\\\\");
        let model_str = model.display().to_string().replace('\\', "\\\\");
        let config = format!(
            r#"schema = 1
default_profile = "local"

[models.base]
file = "{model_str}"

[profiles.local]
provider = "llama.cpp"
engine = "{engine_str}"
model = "base"
context_tokens = 4096
"#
        );
        fs::write(root.join("config.toml"), config).unwrap();
        Self { root, state_dir }
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_turnq"));
        c.current_dir(&self.root)
            .env("TURNQ_STATE_DIR", &self.state_dir)
            .env("TURNQ_PERSIST_ENGINE", "1")
            .env("TURNQ_ENGINE_IDLE_SECS", "120")
            .env("TURNQ_CONFIG", self.root.join("config.toml"));
        c
    }
}

impl Drop for DaemonFixture {
    fn drop(&mut self) {
        let _ = self.cmd().args(["engine", "stop"]).output();
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[cfg(unix)]
#[test]
fn persistent_daemon_reuses_same_pid_across_invocations_and_stops_cleanly() {
    let fixture = DaemonFixture::new();

    // 1. First invocation spawns the daemon and persists its PID.
    let first = fixture
        .cmd()
        .args(["run", "--profile", "local", "hello one"])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "first run failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );

    // 2. `turnq engine status --json` reports the live daemon.
    let status_out = fixture
        .cmd()
        .args(["engine", "status", "--json"])
        .output()
        .unwrap();
    assert!(status_out.status.success());
    let status: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status["running"], true);
    let pid1 = status["pid"].as_u64().expect("live daemon pid");
    assert_eq!(status["model"], "base");

    // 3. Second invocation attaches to the exact same daemon PID (zero cold start).
    let second = fixture
        .cmd()
        .args(["run", "--profile", "local", "hello two"])
        .output()
        .unwrap();
    assert!(
        second.status.success(),
        "second run failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    let req_log = fs::read_to_string(fixture.root.join("requests.jsonl")).unwrap();
    let rows: Vec<Value> = req_log
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["pid"].as_u64(), Some(pid1));
    assert_eq!(rows[1]["pid"].as_u64(), Some(pid1));

    // 4. `turnq engine stop --json` terminates the daemon cleanly.
    let stop_out = fixture
        .cmd()
        .args(["engine", "stop", "--json"])
        .output()
        .unwrap();
    assert!(stop_out.status.success());
    let stop: Value = serde_json::from_slice(&stop_out.stdout).unwrap();
    assert_eq!(stop["stopped"], true);
    assert_eq!(stop["pid"].as_u64(), Some(pid1));

    let after_out = fixture
        .cmd()
        .args(["engine", "status", "--json"])
        .output()
        .unwrap();
    assert!(after_out.status.success());
    let after: Value = serde_json::from_slice(&after_out.stdout).unwrap();
    assert_eq!(after["running"], false);
}
