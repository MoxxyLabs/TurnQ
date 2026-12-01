use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let mut id = [0; 8];
        getrandom::fill(&mut id).unwrap();
        let root =
            std::env::temp_dir().join(format!("turnq-checkpoint-{:x}", u64::from_ne_bytes(id)));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("other")).unwrap();
        fs::write(root.join("config.toml"), "schema = 1\ndefault_profile = 'demo'\n[profiles.demo]\nprovider = 'demo'\nmodel = 'first'\n[profiles.second]\nprovider = 'demo'\nmodel = 'second'\n").unwrap();
        Self(root)
    }

    fn chat(&self, cwd: &Path, profile: &str, script: &str) -> Output {
        let output = self.invoke(cwd, &["--profile", profile], script);
        assert!(output.status.success(), "{output:?}");
        output
    }

    fn invoke(&self, cwd: &Path, args: &[&str], script: &str) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_turnq"))
            .arg("--config")
            .arg(self.0.join("config.toml"))
            .args(args)
            .current_dir(cwd)
            .env("XDG_STATE_HOME", self.0.join("state"))
            .env("LOCALAPPDATA", self.0.join("state"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(script.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn restores_profile_and_transcript_across_restarts_only_in_its_working_directory() {
    let fixture = Fixture::new();
    let saved = fixture.chat(&fixture.0, "demo", "Remember cobalt\n/save\n/exit\n");
    assert!(String::from_utf8_lossy(&saved.stderr).contains("Saved latest"));
    let restored = fixture.chat(&fixture.0, "second", "/resume\n/status\n/exit\n");
    let display = String::from_utf8_lossy(&restored.stderr);
    assert!(
        display.contains("YOU\nRemember cobalt")
            && display.contains("Resumed latest · demo · model first")
            && display.contains("2 history messages"),
        "{display}"
    );
    let other = fixture.chat(
        &fixture.0.join("other"),
        "second",
        "/resume\n/status\n/exit\n",
    );
    let display = String::from_utf8_lossy(&other.stderr);
    assert!(
        display.contains("No saved sessions") && display.contains("0 history messages"),
        "{display}"
    );
}

#[test]
fn a_changed_remote_destination_in_a_pipe_keeps_the_current_session_intact() {
    let fixture = Fixture::new();
    fixture.chat(&fixture.0, "demo", "Original history\n/save saved\n/exit\n");
    let config = fixture.0.join("config.toml");
    let edited = fs::read_to_string(&config).unwrap().replacen(
        "provider = 'demo'",
        "provider = 'openai-compatible'\nbase_url = 'http://127.0.0.1:9/v1'",
        1,
    );
    fs::write(config, edited).unwrap();
    let output = fixture.chat(
        &fixture.0,
        "second",
        "Current session\n/resume saved\n/status\n/exit\n",
    );
    let display = String::from_utf8_lossy(&output.stderr);
    assert!(
        display.contains("terminal to confirm")
            && display.contains("model")
            && display.contains("2 history messages"),
        "{display}"
    );
    assert!(!display.contains("Original history"), "{display}");
}

#[test]
fn the_visible_transcript_and_the_models_retained_context_survive_independently() {
    let fixture = Fixture::new();
    let saved = fixture.chat(&fixture.0, "demo", "Original visible question\nSecond visible question\n/compact\n/save compacted\n/clear\n/save cleared\n/exit\n");
    let display = String::from_utf8_lossy(&saved.stderr);
    assert!(
        display.contains("Saved compacted") && display.contains("Saved cleared"),
        "{display}"
    );
    let compacted = fixture.chat(&fixture.0, "demo", "/resume compacted\n/status\n/exit\n");
    let display = String::from_utf8_lossy(&compacted.stderr);
    assert!(
        display.contains("YOU\nOriginal visible question")
            && display.contains("YOU\nSecond visible question"),
        "{display}"
    );
    let cleared = fixture.chat(&fixture.0, "demo", "/resume cleared\n/status\n/exit\n");
    let display = String::from_utf8_lossy(&cleared.stderr);
    assert!(
        display.contains("Resumed cleared")
            && !display.contains("0 history messages")
            && !display.contains("Original visible question"),
        "{display}"
    );
    let list = fixture.chat(&fixture.0, "demo", "/resume\n/status\n/exit\n");
    let display = String::from_utf8_lossy(&list.stderr);
    assert!(
        display.contains("/resume compacted")
            && display.contains("/resume cleared")
            && display.contains("0 history messages"),
        "{display}"
    );
}

#[test]
fn startup_resume_opens_named_history_and_fails_before_reading_input_on_error() {
    let fixture = Fixture::new();
    fixture.chat(&fixture.0, "demo", "Saved content\n/save notebook\n/exit\n");
    let restored = fixture.invoke(&fixture.0, &["resume", "notebook"], "/status\n/exit\n");
    assert!(restored.status.success());
    let display = String::from_utf8_lossy(&restored.stderr);
    assert!(
        display.contains("2 history messages") && display.contains("Saved content"),
        "{display}"
    );

    let missing = fixture.invoke(&fixture.0, &["resume", "absent"], "must never run\n");
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());

    let config = fixture.0.join("config.toml");
    let remote = fs::read_to_string(&config).unwrap().replacen(
        "provider = 'demo'",
        "provider = 'openai-compatible'\nbase_url = 'http://127.0.0.1:9/v1'",
        1,
    );
    fs::write(config, remote).unwrap();
    let changed = fixture.invoke(&fixture.0, &["resume", "notebook"], "must never run\n");
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("terminal to confirm"));
    assert!(changed.stdout.is_empty());
}
