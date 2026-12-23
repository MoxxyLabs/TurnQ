#![cfg(unix)]

use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

// A hosted macOS runner takes more than a minute to start the engine under load.
const ENGINE_START: Duration = Duration::from_secs(300);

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
fn a_package_rule_follows_the_workspace_and_limits_what_the_model_can_pick() {
    let fixture = Fixture::new(
        r#"
[profiles.local.lora_routing]
default = "off"
model_select = true

[[profiles.local.lora_routing.rules]]
packages = ["next"]
adapter = "frontend"
"#,
        "base",
    );
    let app = fixture.0.join("app");
    fs::create_dir_all(app.join("apps/web")).unwrap();
    fs::write(
        app.join("apps/web/package.json"),
        r#"{"dependencies":{"next":"16.0.0"}}"#,
    )
    .unwrap();
    let game = fixture.0.join("game");
    fs::create_dir_all(&game).unwrap();
    fs::write(
        game.join("package.json"),
        r#"{"dependencies":{"three":"0.160.0"}}"#,
    )
    .unwrap();
    let run_in = |dir: &Path| {
        fixture
            .command()
            .current_dir(dir)
            .args(["run", "--profile", "local", "--jsonl", "Make a game"])
            .output()
            .unwrap()
    };
    assert_eq!(
        selected(&run_in(&app)),
        [json!({"alias":"frontend", "scale":1.0, "reason":"workspace"})],
    );
    assert_eq!(
        selected(&run_in(&game)),
        [json!({"alias":null, "scale":0.0, "reason":"default"})],
    );
    let choices = |request: &Value| -> Vec<Value> {
        request["body"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["function"]["name"] == "select_adapter")
            .map(|tool| {
                tool["function"]["parameters"]["properties"]["adapter"]["enum"]
                    .as_array()
                    .unwrap()
                    .clone()
            })
            .unwrap()
    };
    let requests = fixture.requests();
    assert_eq!(
        choices(&requests[0]),
        [json!("off"), json!("frontend"), json!("documentation")]
    );
    assert_eq!(
        choices(&requests[1]),
        [json!("off"), json!("documentation")]
    );
}

#[test]
fn a_pack_rule_mounts_the_cartridge_for_the_library_version_the_project_uses() {
    let fixture = Fixture::new(
        r#"
[profiles.local.lora_routing]
default = "off"

[[profiles.local.lora_routing.rules]]
packs = ["react19"]
adapter = "frontend"

[[profiles.local.lora_routing.rules]]
packs = ["fastapi"]
adapter = "documentation"
"#,
        "base",
    );
    let foundry = fixture.0.join("foundry");
    fs::create_dir_all(foundry.join("packs")).unwrap();
    fs::write(
        foundry.join("packs/react19.json"),
        json!({
            "name": "react19",
            "title": "React 19.x",
            "version": "19.x",
            "ecosystem": "npm",
            "semver_range": ">=19.0.0 <20.0.0",
            "packages": ["react"],
            "chunks": [{
                "path": "packs/react19.md",
                "kind": "doc",
                "symbol": "useActionState",
                "start_line": 0,
                "end_line": 0,
                "content": "React 19 replaces useFormState with useActionState."
            }]
        })
        .to_string(),
    )
    .unwrap();
    let project = |name: &str, react: &str| {
        let dir = fixture.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("package.json"),
            json!({"dependencies": {"react": react}}).to_string(),
        )
        .unwrap();
        dir
    };
    let run_in = |dir: &Path| {
        fixture
            .command()
            .env("TURNQ_FOUNDRY_DIR", &foundry)
            .current_dir(dir)
            .args(["run", "--profile", "local", "--jsonl", "Fix the form"])
            .output()
            .unwrap()
    };
    assert_eq!(
        selected(&run_in(&project("new", "^19.1.0"))),
        [json!({"alias":"frontend", "scale":1.0, "reason":"workspace"})],
    );
    assert_eq!(
        selected(&run_in(&project("old", "^18.2.0"))),
        [json!({"alias":null, "scale":0.0, "reason":"default"})],
    );
    assert_eq!(
        fixture.requests().iter().map(scales).collect::<Vec<_>>(),
        [(1.0, 0.0), (0.0, 0.0)]
    );
}

#[test]
fn a_patch_cartridge_runs_in_place_of_the_base_file_in_projects_that_match_its_packs() {
    use sha2::{Digest, Sha256};
    let fixture = Fixture::new("", "base");
    let sha = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    fs::write(fixture.0.join("patched.gguf"), b"GGUF patched").unwrap();
    let base_sha = sha(b"GGUF fixture");
    let config_path = fixture.0.join("config.toml");
    let config = fs::read_to_string(&config_path)
        .unwrap()
        .replace(
            "file = \"base.gguf\"",
            &format!("file = \"base.gguf\"\nsha256 = \"{base_sha}\""),
        )
        // An adapter pinned to the base file still loads when a cartridge is mounted.
        .replace(
            "file = \"docs.gguf\"",
            &format!("file = \"docs.gguf\"\nbase_sha256 = \"{base_sha}\""),
        );
    fs::write(
        &config_path,
        format!(
            r#"{config}
[cartridges.react]
file = "patched.gguf"
base = "base"
sha256 = "{}"
base_sha256 = "{base_sha}"
packs = ["react19"]

[cartridges.other-quant]
file = "patched.gguf"
base = "base"
sha256 = "{}"
base_sha256 = "0000"
packs = ["react18"]
"#,
            sha(b"GGUF patched"),
            sha(b"GGUF patched"),
        ),
    )
    .unwrap();
    let foundry = fixture.0.join("foundry");
    fs::create_dir_all(foundry.join("packs")).unwrap();
    for (name, range) in [
        ("react19", ">=19.0.0 <20.0.0"),
        ("react18", ">=18.0.0 <19.0.0"),
    ] {
        fs::write(
            foundry.join(format!("packs/{name}.json")),
            json!({
                "name": name,
                "title": name,
                "version": "x",
                "ecosystem": "npm",
                "semver_range": range,
                "packages": ["react"],
                "chunks": [{
                    "path": "packs/react.md",
                    "kind": "doc",
                    "symbol": "useActionState",
                    "start_line": 0,
                    "end_line": 0,
                    "content": "React replaces useFormState with useActionState."
                }]
            })
            .to_string(),
        )
        .unwrap();
    }
    let model_in = |name: &str, react: &str| {
        let dir = fixture.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("package.json"),
            json!({"dependencies": {"react": react}}).to_string(),
        )
        .unwrap();
        let output = fixture
            .command()
            .env("TURNQ_FOUNDRY_DIR", &foundry)
            .current_dir(&dir)
            .args(["run", "--profile", "local", "--jsonl", "Fix the form"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let model = fixture.requests().last().unwrap()["model"].clone();
        PathBuf::from(model.as_str().unwrap())
            .file_name()
            .unwrap()
            .to_owned()
    };
    assert_eq!(model_in("new", "^19.1.0"), "patched.gguf");
    // The React 18 cartridge was made from another file of the model.
    assert_eq!(model_in("old", "^18.2.0"), "base.gguf");
    assert_eq!(fixture.requests().len(), 2);
}

#[test]
fn pinning_an_adapter_meant_for_another_kind_of_project_warns() {
    let fixture = Fixture::new(
        r#"
[profiles.local.lora_routing]
default = "off"

[[profiles.local.lora_routing.rules]]
packages = ["next"]
adapter = "frontend"
"#,
        "base",
    );
    let app = fixture.0.join("app");
    fs::create_dir_all(&app).unwrap();
    fs::write(
        app.join("package.json"),
        r#"{"dependencies":{"next":"16.0.0"}}"#,
    )
    .unwrap();
    let game = fixture.0.join("game");
    fs::create_dir_all(&game).unwrap();
    let pin_in = |dir: &Path| {
        let mut child = fixture
            .command()
            .current_dir(dir)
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
            .write_all(b"/adapter frontend\n/exit\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let warning = "meant for a different kind of project";
    let stderr = pin_in(&game);
    assert!(stderr.contains("Selected adapter frontend"), "{stderr}");
    assert!(stderr.contains(warning), "{stderr}");
    let stderr = pin_in(&app);
    assert!(stderr.contains("Selected adapter frontend"), "{stderr}");
    assert!(!stderr.contains(warning), "{stderr}");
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
    let output = fixture
        .session("/adapter frontend 0.3\nFirst turn\n/model alternate\nSecond turn\n/exit\n");
    assert!(output.status.success(), "{output:?}");
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["pid"], requests[1]["pid"]);
    assert_eq!(scales(&requests[0]), (0.3, 0.0));
    assert_eq!(scales(&requests[1]), (0.0, 0.5));
    assert_eq!(
        requests[1]["body"]["messages"],
        json!([
            {"role":"user","content":"First turn"},
            {"role":"assistant","content":"route complete"},
            {"role":"user","content":"Second turn"},
        ])
    );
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

#[test]
fn leaving_while_the_engine_warms_up_stops_the_engine() {
    let fixture = Fixture::new(SETTINGS, "base");
    let slow = fixture.0.join("slow-slots");
    fs::write(&slow, []).unwrap();
    let mut child = fixture
        .command()
        .args(["--profile", "local"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The engine removes the marker when the startup probe reaches it, then keeps
    // TurnQ waiting for the answer.
    let deadline = Instant::now() + ENGINE_START;
    while slow.exists() {
        assert!(Instant::now() < deadline, "the engine never started");
        std::thread::sleep(Duration::from_millis(5));
    }
    let engine = fs::read_to_string(fixture.0.join("engine.pid")).unwrap();
    drop(child.stdin.take());
    assert!(child.wait_with_output().unwrap().status.success());
    let signal = |name: &str| {
        Command::new("kill")
            .args([name, &engine])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    };
    let outlived = signal("-0");
    if outlived {
        signal("-9");
    }
    assert!(!outlived, "the engine kept running after TurnQ exited");
}

#[test]
fn the_engine_reads_the_system_prompt_and_tools_before_the_first_message() {
    let fixture = Fixture::new(
        "system_prompt = \"Answer in one line.\"\ncoding_tools = true\nreasoning = \"off\"",
        "base",
    );
    let mut child = fixture
        .command()
        .args(["--profile", "local"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let log = fixture.0.join("requests.jsonl");
    let deadline = Instant::now() + ENGINE_START;
    while !fs::read(&log).is_ok_and(|requests| requests.ends_with(b"\n")) {
        assert!(Instant::now() < deadline, "the engine was never warmed up");
        std::thread::sleep(Duration::from_millis(5));
    }
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"Hello\n/exit\n")
        .unwrap();
    assert!(child.wait_with_output().unwrap().status.success());
    let requests = fixture.requests();
    assert_eq!(requests.len(), 2, "{requests:?}");
    let (opening, turn) = (&requests[0]["body"], &requests[1]["body"]);
    assert_eq!(opening["max_tokens"], 1);
    assert_eq!(opening["messages"][0]["role"], "system");
    let opening_sys = opening["messages"][0]["content"].as_str().unwrap();
    assert!(opening_sys.starts_with("Answer in one line.\n\nEnvironment:"));
    assert!(opening_sys.contains("working directory is the workspace root"));
    assert_eq!(opening["messages"].as_array().unwrap().len(), 2);
    assert!(!opening["tools"].as_array().unwrap().is_empty());
    // The first turn starts with exactly what the engine has read, so the engine
    // may answer it from its cache.
    assert_eq!(turn["messages"][0], opening["messages"][0]);
    assert_eq!(turn["messages"][1]["content"], "Hello");
    for part in ["tools", "chat_template_kwargs", "lora"] {
        assert_eq!(turn[part], opening[part], "{part}");
    }
    assert_eq!(turn["cache_prompt"], true);
}

#[test]
fn slash_adapters_shows_active_adapters_and_toggles_them_on_and_off() {
    let fixture = Fixture::new(
        r#"
[profiles.local.lora_routing]
default = "off"
[[profiles.local.lora_routing.rules]]
contains = ["css"]
adapter = "frontend"
scale = 1.0
"#,
        "base",
    );
    let output = fixture.session(
        "fix css button\n/adapters\n/adapters disable frontend\n/adapters\nfix css button\n/adapters enable frontend\nfix css button\n/exit\n",
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("LoRA adapters"), "{stderr}");
    assert!(
        stderr.contains("● active (auto @ 1)"),
        "expected active indicator in /adapters output:\n{stderr}"
    );
    assert!(stderr.contains("Disabled adapter frontend"), "{stderr}");
    assert!(
        stderr.contains("○ disabled · Enter to enable"),
        "expected disabled indicator in /adapters output:\n{stderr}"
    );
    assert!(stderr.contains("Enabled adapter frontend"), "{stderr}");

    let requests = fixture.requests();
    assert_eq!(requests.len(), 3, "{requests:?}");
    // Turn 1: frontend enabled -> scale 1.0
    assert_eq!(scales(&requests[0]), (1.0, 0.0));
    // Turn 2: frontend disabled -> base weights (0.0, 0.0)
    assert_eq!(scales(&requests[1]), (0.0, 0.0));
    // Turn 3: frontend re-enabled -> scale 1.0
    assert_eq!(scales(&requests[2]), (1.0, 0.0));
}
