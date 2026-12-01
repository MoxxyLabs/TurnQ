use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn action_presentations_have_english_linear_fallbacks() {
    let config =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/prompt-style/config.toml");
    let mut child = Command::new(env!("CARGO_BIN_EXE_turnq"))
        .arg("--config")
        .arg(config)
        .args(["--profile", "echo"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start turnq");
    child.stdin.take().unwrap().write_all(
        b"/style Legacy preview\n/style-panel Rail context\n/style-details Modal context\n/exit\n",
    ).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(
        output.stdout.is_empty(),
        "an action must not run a model turn"
    );
    let console = String::from_utf8(output.stderr)
        .unwrap()
        .replace("\r\n", "\n");
    assert!(
        console.contains("Answer concisely. Preview: Legacy preview"),
        "{console}"
    );
    assert!(
        console.contains("Prompt style\nRail context\nPrefix: Answer concisely."),
        "{console}"
    );
    assert!(
        console.contains("Prompt style details\nModal context\nPrompt prefix\nAnswer concisely."),
        "{console}"
    );
}
