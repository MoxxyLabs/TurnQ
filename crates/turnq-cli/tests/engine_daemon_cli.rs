use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct DaemonFixture {
    root: PathBuf,
    state_dir: PathBuf,
}

impl DaemonFixture {
    fn new() -> Self {
        Self::with_engine("mock-llama.py")
    }

    /// TurnQ shares an engine named `llama-server` between its processes.
    fn with_engine(engine: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pid = std::process::id();
        // Two tests can read the same microsecond, so the clock alone would let
        // them share a directory and stop each other's engine.
        let serial = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("turnq-daemon-e2e-{pid}-{nanos}-{serial}"));
        let state_dir = root.join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let fixture_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("llama_routing.py");
        let mock_engine = root.join(engine);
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

    /// Without the request to keep the engine after TurnQ closes.
    fn shared_cmd(&self) -> Command {
        let mut c = self.cmd();
        c.env_remove("TURNQ_PERSIST_ENGINE");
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
    // The second process reuses the prompt the first one left in the engine.
    assert_eq!(rows[1]["body"]["cache_prompt"], true);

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

#[cfg(unix)]
#[test]
fn an_engine_that_runs_out_of_gpu_memory_is_stopped_and_the_next_message_starts_a_new_one() {
    let fixture = DaemonFixture::new();
    let run = |prompt: &str| {
        fixture
            .cmd()
            .args(["run", "--profile", "local", prompt])
            .output()
            .unwrap()
    };
    let status = || -> Value {
        let out = fixture
            .cmd()
            .args(["engine", "status", "--json"])
            .output()
            .unwrap();
        serde_json::from_slice(&out.stdout).unwrap()
    };

    assert!(run("hello").status.success());
    let first = status()["pid"].as_u64().expect("live engine");

    let broken = run("Exhaust the GPU");
    assert_eq!(broken.status.code(), Some(1));
    let message = String::from_utf8_lossy(&broken.stderr);
    assert!(message.contains("The GPU ran out of memory"), "{message}");
    assert!(message.contains("stopped the engine"), "{message}");
    assert_eq!(status()["running"], false);

    assert!(run("hello again").status.success());
    let second = status()["pid"].as_u64().expect("a new engine");
    assert_ne!(first, second);
}

#[cfg(unix)]
fn alive(pid: u64) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

#[cfg(unix)]
fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    // A hosted macOS runner takes more than a minute to start the engine under load.
    let deadline = Instant::now() + Duration::from_secs(300);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// A chat that stays open until its input closes, and the engine it started.
#[cfg(unix)]
fn open_chat(fixture: &DaemonFixture) -> (Child, u64) {
    let mut chat = fixture
        .shared_cmd()
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    chat.stdin.as_mut().unwrap().write_all(b"hello\n").unwrap();
    let log = fixture.root.join("requests.jsonl");
    wait_until("the first reply", || {
        fs::read_to_string(&log).is_ok_and(|rows| rows.contains("hello"))
    });
    let engine = fs::read_to_string(fixture.root.join("engine.pid")).unwrap();
    (chat, engine.trim().parse().unwrap())
}

#[cfg(unix)]
fn engine_status(fixture: &DaemonFixture) -> Value {
    let out = fixture
        .shared_cmd()
        .args(["engine", "status", "--json"])
        .output()
        .unwrap();
    serde_json::from_slice(&out.stdout).unwrap()
}

#[cfg(unix)]
#[test]
fn an_engine_stops_when_the_last_turnq_using_it_exits() {
    let fixture = DaemonFixture::with_engine("llama-server");
    let (mut chat, engine) = open_chat(&fixture);
    assert_eq!(engine_status(&fixture)["pid"].as_u64(), Some(engine));

    // A second TurnQ shares the engine and leaves it to the first.
    let second = fixture
        .shared_cmd()
        .args(["run", "--profile", "local", "hello two"])
        .output()
        .unwrap();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let rows = fs::read_to_string(fixture.root.join("requests.jsonl")).unwrap();
    assert!(rows.contains("hello two"));
    for row in rows.lines() {
        let row: Value = serde_json::from_str(row).unwrap();
        assert_eq!(row["pid"].as_u64(), Some(engine));
    }
    assert!(alive(engine));

    drop(chat.stdin.take());
    assert!(chat.wait().unwrap().success());
    assert!(!alive(engine));
    assert_eq!(engine_status(&fixture)["running"], false);
}

#[cfg(unix)]
#[test]
fn a_killed_turnq_does_not_leave_its_engine_behind() {
    let fixture = DaemonFixture::with_engine("llama-server");
    let (mut chat, engine) = open_chat(&fixture);
    assert!(alive(engine));

    chat.kill().unwrap();
    chat.wait().unwrap();
    wait_until("the engine to stop", || !alive(engine));
    assert_eq!(engine_status(&fixture)["running"], false);
}
