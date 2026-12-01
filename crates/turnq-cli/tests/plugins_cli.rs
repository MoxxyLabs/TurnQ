use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

fn echo_manifest() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/echo/turnq-plugin.toml")
        .canonicalize()
        .expect("public Echo plugin manifest")
}

fn tool_command(operation: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
    command
        .args(["tool", operation, "--plugin"])
        .arg(echo_manifest());
    command
}

fn output_json(command: &mut Command) -> Value {
    let output = command.output().expect("start turnq");
    assert!(
        output.status.success(),
        "turnq failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("turnq returned JSON")
}

#[test]
fn discovers_and_calls_the_public_echo_plugin() {
    let list = output_json(&mut tool_command("list"));
    assert_eq!(list["tools"][0]["name"], "echo");
    assert_eq!(list["tools"][0]["read_only"], true);

    let text = "TurnQ says: Zażółć gęślą jaźń.\n你好 👋";
    let result =
        output_json(tool_command("call").args(["echo", &json!({"text": text}).to_string()]));
    assert_eq!(result, json!({"content": [{"type": "text", "text": text}]}));
}
