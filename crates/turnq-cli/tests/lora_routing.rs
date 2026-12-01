#![cfg(unix)]

use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SETTINGS: &str = r#"
[profiles.local.lora_routing]
default = "off"
model_select = true

[profiles.local.lora_routing.descriptions]
frontend = "Use for user interface tasks."

[[profiles.local.lora_routing.rules]]
contains = ["css", "style sheet"]
adapter = "frontend"
scale = 0.8
"#;

const SKILL_RULE: &str = r#"
[[profiles.local.lora_routing.rules]]
skill = "write-docs"
adapter = "documentation"
scale = 0.4
"#;

struct Fixture(PathBuf);

impl Fixture {
    fn new(routing: &str, frontend_base: &str) -> Self {
        let mut random = [0; 16];
        getrandom::fill(&mut random).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-routing-{:032x}",
            u128::from_ne_bytes(random)
        ));
        fs::create_dir(&root).unwrap();
        let fixture = Self(root);
        let engine = fixture.0.join("mock-llama.py");
        let executable =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama_routing.py");
        // A sibling fork may inherit a temporary executable's write handle and make exec fail.
        symlink(executable, &engine).unwrap();
        for name in ["base", "frontend", "docs"] {
            fs::write(fixture.0.join(format!("{name}.gguf")), b"GGUF fixture").unwrap();
        }
        let config = format!(
            r#"schema = 1
default_profile = "local"

[profiles.local]
provider = "llama.cpp"
engine = "./mock-llama.py"
model = "base"
adapters = ["frontend", "documentation"]
tools = true

{routing}

[models.base]
file = "base.gguf"

[adapters.frontend]
file = "frontend.gguf"
base = "{frontend_base}"

[adapters.documentation]
file = "docs.gguf"
base = "base"
"#
        );
        fs::write(fixture.0.join("config.toml"), config).unwrap();
        fixture
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
        command
            .env_remove("TURNQ_PROFILE")
            .arg("--config")
            .arg(self.0.join("config.toml"));
        command
    }

    fn enable_skill(&self) {
        let config_path = self.0.join("config.toml");
        let config = fs::read_to_string(&config_path).unwrap();
        fs::write(
            config_path,
            config.replacen(
                "tools = true",
                "tools = true\nskills = [\"./write-docs\"]",
                1,
            ),
        )
        .unwrap();
        let skill = self.0.join("write-docs");
        fs::create_dir(&skill).unwrap();
        fs::write(skill.join("SKILL.md"), "---\nname: write-docs\ndescription: Help write developer documentation.\n---\n\nUse short sentences.\n").unwrap();
    }

    fn enable_alternate(&self) {
        let config_path = self.0.join("config.toml");
        let mut config = fs::read_to_string(&config_path).unwrap();
        config.push_str(
            r#"
[profiles.alternate]
provider = "llama.cpp"
engine = "./mock-llama.py"
model = "base"
adapters = ["frontend", "documentation"]
tools = true

[profiles.alternate.lora_routing]
default = "documentation"
default_scale = 0.5
"#,
        );
        fs::write(config_path, config).unwrap();
    }

    fn run(&self, arguments: &[&str]) -> std::process::Output {
        self.command()
            .args(["run", "--profile", "local", "--jsonl"])
            .args(arguments)
            .output()
            .unwrap()
    }

    fn session(&self, input: &str) -> std::process::Output {
        let mut child = self
            .command()
            .args(["--profile", "local"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }

    fn requests(&self) -> Vec<Value> {
        json_lines(&fs::read(self.0.join("requests.jsonl")).unwrap())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn json_lines(input: &[u8]) -> Vec<Value> {
    std::str::from_utf8(input)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn scales(request: &Value) -> (f64, f64) {
    // IDs come from the engine's returned paths, and its values are not file indices.
    let mut values = (None, None);
    for loaded in request["adapters"].as_array().unwrap() {
        let entry = request["body"]["lora"]
            .as_array()
            .unwrap()
            .iter()
            .find(|scale| scale["id"] == loaded["id"])
            .unwrap();
        let path = loaded["path"].as_str().unwrap();
        if path.ends_with("frontend.gguf") {
            values.0 = entry["scale"].as_f64();
        } else if path.ends_with("docs.gguf") {
            values.1 = entry["scale"].as_f64();
        }
    }
    (values.0.unwrap(), values.1.unwrap())
}

fn selected(output: &std::process::Output) -> Vec<Value> {
    assert!(output.status.success(), "{output:?}");
    json_lines(&output.stdout)
        .into_iter()
        .filter(|event| event["type"] == "adapter.selected")
        .map(|event| json!({"alias":event["alias"], "scale":event["scale"], "reason":event["reason"]}))
        .collect()
}

#[test]
fn routes_rules_defaults_and_manual_pins_into_real_request_scales() {
    let fixture = Fixture::new(SETTINGS, "base");
    assert_eq!(
        selected(&fixture.run(&["Review CSS"])),
        [json!({"alias":"frontend", "scale":0.8, "reason":"rule"})],
    );
    assert_eq!(
        selected(&fixture.run(&["Tell a story"])),
        [json!({"alias":null, "scale":0.0, "reason":"default"})],
    );
    assert_eq!(
        selected(&fixture.run(&["--adapter", "off", "Review CSS"])),
        [json!({"alias":null, "scale":0.0, "reason":"manual"})],
    );
    assert_eq!(
        selected(&fixture.run(&[
            "--adapter",
            "documentation",
            "--scale",
            "0.4",
            "Decide with model"
        ])),
        [json!({"alias":"documentation", "scale":0.4, "reason":"manual"})],
    );
    let requests = fixture.requests();
    assert_eq!(
        requests.iter().map(scales).collect::<Vec<_>>(),
        [(0.8, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.4)]
    );
    assert!(requests[3]["body"].get("tools").is_none());
}

#[test]
fn model_selection_changes_the_next_request_on_the_same_warm_process() {
    let fixture = Fixture::new(SETTINGS, "base");
    let output = fixture.run(&["Decide with model"]);
    assert_eq!(
        selected(&output),
        [
            json!({"alias":null, "scale":0.0, "reason":"default"}),
            json!({"alias":"frontend", "scale":0.6, "reason":"model"}),
        ],
    );
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["pid"], requests[1]["pid"]);
    assert_eq!(scales(&requests[0]), (0.0, 0.0));
    assert_eq!(scales(&requests[1]), (0.6, 0.0));
    let tool = &requests[0]["body"]["tools"][0]["function"];
    assert_eq!(
        tool["parameters"]["properties"]["adapter"]["enum"],
        json!(["off", "frontend", "documentation"])
    );
    assert!(tool["description"]
        .as_str()
        .unwrap()
        .contains("user interface tasks"));
    assert!(!tool.to_string().contains(".gguf"));
    assert!(requests[1]["body"].get("tools").is_none());
}

#[test]
fn model_selection_does_not_persist_into_the_next_turns_history() {
    let fixture = Fixture::new(SETTINGS, "base");
    let output = fixture.session("Decide with model\nTell a story\n/exit\n");
    assert!(output.status.success(), "{output:?}");
    let requests = fixture.requests();
    assert_eq!(
        requests.len(),
        3,
        "requests: {requests:?}\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(requests[1]["pid"], requests[2]["pid"]);
    assert_eq!(scales(&requests[1]), (0.6, 0.0));
    assert_eq!(scales(&requests[2]), (0.0, 0.0));
    let history = &requests[2]["body"]["messages"];
    assert!(history.to_string().contains("Decide with model"));
    assert!(!history.to_string().contains("routing-call"));
    assert!(!history.to_string().contains("select_adapter"));
}

#[test]
fn a_profile_switch_clears_the_manual_pin_without_restarting_the_same_model() {
    let fixture = Fixture::new(SETTINGS, "base");
    fixture.enable_alternate();
    let output = fixture.session(
        "/adapter frontend 0.3\nFirst turn\n/provider alternate new\nSecond turn\n/exit\n",
    );
    assert!(output.status.success(), "{output:?}");
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["pid"], requests[1]["pid"]);
    assert_eq!(scales(&requests[0]), (0.3, 0.0));
    assert_eq!(scales(&requests[1]), (0.0, 0.5));
    assert_eq!(
        requests[1]["body"]["messages"],
        json!([{"role":"user","content":"Second turn"}])
    );
}

#[test]
fn loading_a_skill_routes_the_next_request_without_selector_permission() {
    let settings = format!(
        "{}{SKILL_RULE}",
        SETTINGS.replace("model_select = true", "model_select = false")
    );
    let fixture = Fixture::new(&settings, "base");
    fixture.enable_skill();
    assert_eq!(
        selected(&fixture.run(&["Load skill"])),
        [
            json!({"alias":null, "scale":0.0, "reason":"default"}),
            json!({"alias":"documentation", "scale":0.4, "reason":"rule"}),
        ]
    );
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["pid"], requests[1]["pid"]);
    assert_eq!(scales(&requests[1]), (0.0, 0.4));
    assert_eq!(requests[0]["body"]["tools"].as_array().unwrap().len(), 1);
    assert_eq!(
        requests[0]["body"]["tools"][0]["function"]["name"],
        "load_skill"
    );

    assert_eq!(
        selected(&fixture.run(&["--adapter", "off", "Load skill"])),
        [json!({"alias":null, "scale":0.0, "reason":"manual"}),]
    );
    let requests = fixture.requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(scales(&requests[3]), (0.0, 0.0));
}

#[test]
fn a_model_adapter_choice_wins_over_the_loaded_skill_in_either_order() {
    let settings = format!("{SETTINGS}{SKILL_RULE}");
    for prompt in ["Load skill first", "Select adapter first"] {
        let fixture = Fixture::new(&settings, "base");
        fixture.enable_skill();
        assert_eq!(
            selected(&fixture.run(&[prompt])),
            [
                json!({"alias":null, "scale":0.0, "reason":"default"}),
                json!({"alias":"frontend", "scale":0.6, "reason":"model"}),
            ]
        );
        let requests = fixture.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(scales(&requests[1]), (0.6, 0.0));
    }
}

#[test]
fn rejects_a_second_model_choice_and_wrong_profile_targets() {
    let fixture = Fixture::new(SETTINGS, "base");
    let output = fixture.run(&["Choose twice"]);
    assert_eq!(output.status.code(), Some(1));
    let events = json_lines(&output.stdout);
    assert_eq!(events.last().unwrap()["code"], "tool_unavailable");
    assert_eq!(fixture.requests().len(), 1);
    assert!(!events.iter().any(|event| event["reason"] == "model"));

    for (settings, base, expected) in [
        (
            SETTINGS.replace("adapter = \"frontend\"", "adapter = \"unknown\""),
            "base",
            "not enabled",
        ),
        (SETTINGS.to_owned(), "other", "targets \"other\""),
    ] {
        let fixture = Fixture::new(&settings, base);
        let output = fixture.run(&["Review CSS"]);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
        assert!(!fixture.0.join("requests.jsonl").exists());
    }
}

#[test]
fn profiles_without_routing_still_support_manual_adapters() {
    let fixture = Fixture::new("", "base");
    assert!(selected(&fixture.run(&["--adapter", "frontend", "Hello"])).is_empty());
    assert_eq!(scales(&fixture.requests()[0]), (1.0, 0.0));
}

#[test]
fn wait_for_the_authenticated_startup_slot_probe_after_health_is_ready() {
    let fixture = Fixture::new(SETTINGS, "base");
    fs::write(fixture.0.join("slow-slots"), []).unwrap();
    assert_eq!(
        selected(&fixture.run(&["Review CSS"])),
        [json!({"alias":"frontend", "scale":0.8, "reason":"rule"})]
    );
    assert_eq!(scales(&fixture.requests()[0]), (0.8, 0.0));
}
