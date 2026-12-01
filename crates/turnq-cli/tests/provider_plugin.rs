use std::path::Path;
use std::process::Command;

use serde_json::Value;

#[test]
fn echo_provider_streams_through_the_public_cli() {
    let config =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/provider-echo/config.toml");
    let prompt = "Hello from a provider 🦀\nSecond line.";
    let output = Command::new(env!("CARGO_BIN_EXE_turnq"))
        .args(["run", "--config"])
        .arg(config)
        .args(["--profile", "echo", "--jsonl", prompt])
        .output()
        .expect("run TurnQ with the example provider");
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    let events: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("CLI emits one JSON event per line"))
        .collect();
    let kinds: Vec<_> = events
        .iter()
        .map(|event| event["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        ["turn.started", "text.delta", "text.delta", "turn.completed"]
    );
    for (seq, event) in events.iter().enumerate() {
        assert_eq!(event["v"], 1);
        assert_eq!(event["turn_id"], "t1");
        assert_eq!(event["seq"], seq);
    }
    let text = events[1..3]
        .iter()
        .map(|event| event["text"].as_str().unwrap())
        .collect::<String>();
    assert_eq!(text, prompt);
}
