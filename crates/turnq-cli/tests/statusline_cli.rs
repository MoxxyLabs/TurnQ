use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn chat(config: &Path, commands: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_turnq"))
        .args(["--profile", "demo", "--config"])
        .arg(config)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(commands.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn statusline_toggle_persists_across_sessions_and_preserves_existing_toml() {
    let directory = std::env::temp_dir().join(format!("turnq-statusline-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let config = directory.join("config.toml");
    let original = "schema = 1\n# Keep this setup comment.\n[profiles.demo]\nprovider = 'demo'\nmodel = 'demo'\n";
    fs::write(&config, original).unwrap();
    let updated = chat(
        &config,
        "/statusline model off\n/statusline duration on\n/exit\n",
    );
    let text = fs::read_to_string(&config).unwrap();
    let reopened = chat(&config, "/statusline\n/exit\n");
    fs::remove_dir_all(&directory).unwrap();

    assert!(updated.status.success(), "{updated:?}");
    assert!(updated.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&updated.stderr);
    assert!(stderr.contains("Statusline Model: off."), "{stderr}");
    assert!(stderr.contains("Statusline Duration: on."), "{stderr}");
    assert!(text.contains("# Keep this setup comment."));
    let settings = &toml::from_str::<toml::Value>(&text).unwrap()["statusline"];
    assert_eq!(settings["model"].as_bool(), Some(false));
    assert_eq!(settings["duration"].as_bool(), Some(true));
    assert!(reopened.status.success(), "{reopened:?}");
    let stderr = String::from_utf8_lossy(&reopened.stderr);
    assert!(stderr.contains("Model  [Off"), "{stderr}");
    assert!(stderr.contains("Duration  [On"), "{stderr}");
}
