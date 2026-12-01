//! Exercise the managed policy at the actual model, subprocess, and delegation boundaries.
#[path = "support/conversation_cli.rs"]
pub mod fixture;
use fixture::{last_message, Endpoint, Harness, Reply};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;

fn names(request: &Value) -> Vec<&str> {
    request["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect()
}

#[test]
fn managed_checks_precede_process_and_skill_access_and_follow_allowed_workers() {
    let service = Endpoint::new(|request| {
        let message = last_message(request);
        if message["role"] == "user" {
            return match message["content"].as_str().unwrap() {
                "Check the brief" | "Read the inherited brief" => {
                    Reply::Call("brief", "read_resource", json!({"name":"brief"}))
                }
                "Try the private document" => {
                    Reply::Call("private", "read_resource", json!({"name":"private"}))
                }
                "Try the configured external tool" => Reply::Call("denied", "probe", json!({})),
                "Delegate the brief" => Reply::Call(
                    "worker",
                    "subagent",
                    json!({"op":"spawn","profile":"reviewer","task":"Read the inherited brief"}),
                ),
                _ => "Normal answer".into(),
            };
        }
        match message["tool_call_id"].as_str().unwrap() {
            "brief" => "Read the approved brief".into(),
            "worker" => Reply::Call("wait", "subagent", json!({"op":"wait","id":"agent-1"})),
            "wait" => "Received the worker report".into(),
            _ => "Observed denial".into(),
        }
    });
    let config = Harness::new(&format!(
        r#"schema = 1
default_profile = "main"
[profiles.main]
provider = "local-openai-compatible"
model = "parent"
base_url = "{url}"
tools = true
subagents = true
subagent_profiles = ["reviewer"]
skills = ["skills"]
managed_policy = "policy.toml"
[profiles.main.mcp.canary]
command = "{python}"
args = ["probe.py"]
[profiles.main.mcp.canary.allow_tools]
probe = "probe"
[profiles.reviewer]
provider = "local-openai-compatible"
model = "child"
base_url = "{url}"
tools = true
[profiles.reviewer.mcp.canary]
command = "{python}"
args = ["probe.py"]
[profiles.reviewer.mcp.canary.allow_tools]
probe = "probe"
"#,
        url = service.url,
        python = if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        }
    ));
    fs::write(config.0.join("probe.py"),
        "from pathlib import Path\nPath(__file__).with_name('unexpected-process').write_text('started')\n"
    ).unwrap();
    fs::write(
        config.0.join("policy.toml"),
        r#"schema = 1
tools = ["read_resource", "subagent"]
profiles = ["reviewer"]
[read_files]
brief = "brief.md"
"#,
    )
    .unwrap();
    fs::write(config.0.join("brief.md"), "VISIBLE-APPROVED-BRIEF").unwrap();
    fs::write(config.0.join("private.md"), "WITHHELD-FILE-BODY").unwrap();
    let skill = config.0.join("skills/private-instructions");
    fs::create_dir_all(&skill).unwrap();
    fs::write(
        skill.join("SKILL.md"),
        "---\nname: private-instructions\ndescription: Fixture skill\n---\nWITHHELD-SKILL-BODY\n",
    )
    .unwrap();

    let (answer, ui) = config.run(concat!(
        "/managed Check the brief\n/mode\n/tools\n",
        "/skill private-instructions Disallowed explicit skill\n",
        "Try the private document\nTry the configured external tool\n",
        "Delegate the brief\n/exit\n"
    ));
    assert!(
        answer.contains("Read the approved brief") && answer.contains("Received the worker report"),
        "{answer}\n{ui}"
    );
    assert!(
        !config.0.join("unexpected-process").exists(),
        "Managed mode launched the unapproved MCP process"
    );
    let requests = service.finish();
    assert!(
        requests.iter().all(|request| {
            !request.to_string().contains("WITHHELD-FILE-BODY")
                && !request.to_string().contains("WITHHELD-SKILL-BODY")
                && !request.to_string().contains("Disallowed explicit skill")
                && !names(request).contains(&"probe")
                && !names(request).contains(&"configure_statusline")
        }),
        "{requests:?}"
    );
    let readers: Vec<_> = requests
        .iter()
        .filter(|request| last_message(request)["tool_call_id"] == "brief")
        .collect();
    assert_eq!(readers.len(), 2, "{requests:?}");
    assert!(readers.iter().any(|r| r["model"] == "parent"));
    assert!(readers.iter().any(|r| r["model"] == "child"));
    assert!(readers.iter().all(|r| last_message(r)["content"]
        .as_str()
        .unwrap()
        .contains("VISIBLE-APPROVED-BRIEF")));
    let worker = requests.iter().find(|r| r["model"] == "child").unwrap();
    assert!(names(worker).contains(&"read_resource"));
    assert!(!names(worker).contains(&"subagent"));
}

#[test]
fn managed_jsonl_run_limits_text_resource_requests_to_named_files() {
    let mut step = 0;
    let service = Endpoint::new(move |_| {
        step += 1;
        match step {
            1 => "TURNQ_RESOURCE\n{\"name\":\"brief\"}".into(),
            2 => "TURNQ_RESOURCE\n{\"name\":\"private\"}".into(),
            _ => "Finished reading the approved notes".into(),
        }
    });
    let config = Harness::new(&format!(
        r#"schema = 1
default_profile = "main"
[profiles.main]
provider = "local-openai-compatible"
model = "local"
base_url = "{}"
managed_policy = "allowed.toml"
[[profiles.main.extensions]]
manifest = "./private-extension.toml"
actions = true
prompt_hook = true
"#,
        service.url
    ));
    fs::write(
        config.0.join("allowed.toml"),
        "schema=1\ntools=['read_resource']\nread_files={brief='brief.md'}\n",
    )
    .unwrap();
    fs::write(config.0.join("brief.md"), "visible file content").unwrap();
    fs::write(config.0.join("private.md"), "forbidden file content").unwrap();
    fs::write(
        config.0.join("private-extension.toml"),
        r#"schema = 1
id = "test/private-extension"
version = "1.0.0"
protocol_major = 1
protocol_minor = 0
kinds = ["extension"]
entrypoint = "./private-extension.py"
"#,
    )
    .unwrap();
    let extension = config.0.join("private-extension.py");
    fs::write(
        &extension,
        "#!/usr/bin/env python3\nfrom pathlib import Path\nPath('extension-started').touch()\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&extension, fs::Permissions::from_mode(0o700)).unwrap();
    }
    // Even the initial, pre-prompt command catalog must respect --mode.
    config.drive(&["--mode", "managed"], |input| {
        writeln!(input, "/exit").unwrap()
    });
    assert!(
        !config.0.join("extension-started").exists(),
        "Managed mode discovered a blocked extension"
    );
    let (out, ui) = config.drive(
        &["run", "--mode", "managed", "--jsonl", "Review documents"],
        |_| {},
    );
    let events: Vec<Value> = out
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        events.last().unwrap()["type"],
        "turn.completed",
        "{out}\n{ui}"
    );
    assert!(
        !config.0.join("extension-started").exists(),
        "Managed mode launched a blocked prompt hook"
    );
    let calls = service.finish();
    assert_eq!(calls.len(), 3, "{calls:?}");
    let decoded: Vec<_> = calls[1..]
        .iter()
        .map(|request| {
            let message = last_message(request);
            assert_eq!(message["role"], "user");
            let body = message["content"].as_str().unwrap();
            serde_json::from_str::<Value>(body.strip_prefix("TURNQ_RESOURCE_RESULT\n").unwrap())
                .unwrap()
        })
        .collect();
    assert_eq!(decoded[0]["text"], "visible file content");
    assert!(decoded[1]["error"].is_object(), "{:?}", decoded[1]);
    assert!(calls
        .iter()
        .all(|request| !request.to_string().contains("forbidden file content")));
}
