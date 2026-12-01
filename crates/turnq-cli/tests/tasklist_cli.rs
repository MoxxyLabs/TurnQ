//! Exercise the checklist through the real REPL, JSONL protocol and model transports.
#[path = "support/conversation_cli.rs"]
pub mod fixture;
use fixture::{last_message, Endpoint, Harness, Reply};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

fn configured(url: &str, tools: bool, mcp: bool) -> Harness {
    let mut config = format!(
        r#"
schema = 1
default_profile = "main"
[profiles.main]
provider = "local-openai-compatible"
base_url = "{url}"
model = "primary"
tools = {tools}
tasklist = true
subagents = true
subagent_profiles = ["reviewer"]
[profiles.reviewer]
provider = "local-openai-compatible"
base_url = "{url}"
model = "reviewer"
tools = true
tasklist = true
subagents = true
"#
    );
    if mcp {
        let python = if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        };
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mcp_server.py");
        let script = serde_json::to_string(&script).unwrap();
        for profile in ["main", "reviewer"] {
            config.push_str(&format!(
                r#"
[profiles.{profile}.mcp.test]
command = "{python}"
args = [{script}, "normal"]
[profiles.{profile}.mcp.test.allow_tools]
mcp_echo = "echo.native"
"#
            ));
        }
    }
    Harness::new(&config)
}

fn advertised(request: &Value, name: &str) -> bool {
    request["tools"]
        .as_array()
        .is_some_and(|tools| tools.iter().any(|tool| tool["function"]["name"] == name))
}

fn result(message: &Value) -> Value {
    serde_json::from_str(message["content"].as_str().unwrap()).unwrap()
}

#[test]
fn checklist_and_mode_survive_named_save_and_resume_and_clear_on_new() {
    let endpoint = Endpoint::new(|request| {
        if last_message(request)["role"] == "user" {
            Reply::Call("inspect", "tasklist", json!({"op":"list"}))
        } else {
            "Checklist inspected".into()
        }
    });
    let config = configured(&endpoint.url, true, false);
    let (_, ui) = config.run(concat!(
        "/mode plan\n/tasks add Verify editor\n/tasks add Check release\n",
        "/tasks start 1\n/tasks done 1\n/tasks start 2\n",
        "/tasks summary Editor verified\n/tasks\n/save milestones\n",
        "/mode build\nread in build\n/new\nread after new\n",
        "/resume milestones\nread restored plan\n",
        "/tasks reopen 1\n/tasks done 2\nread revised plan\n/exit\n"
    ));
    assert!(
        ui.contains("Saved milestones") && ui.contains("Resumed milestones"),
        "{ui}"
    );
    assert!(
        ui.contains("Tasks · 1/2 done") && ui.contains("Summary: Editor verified"),
        "{ui}"
    );
    let calls = endpoint.finish();
    assert_eq!(calls.len(), 8, "{ui}\n{calls:?}");
    let states: Vec<_> = calls
        .chunks_exact(2)
        .map(|pair| result(last_message(&pair[1])))
        .collect();
    let build = &states[0];
    assert_eq!(
        build["tasks"],
        json!([
            {"id":1, "title":"Verify editor", "status":"done"},
            {"id":2, "title":"Check release", "status":"in_progress"}
        ])
    );
    assert_eq!(build["summary"], "Editor verified");
    assert_eq!(states[1]["tasks"], json!([]));
    assert_eq!(&states[2], build);
    assert_eq!(states[3]["tasks"][0]["status"], "pending");
    assert_eq!(states[3]["tasks"][1]["status"], "done");
    // Capability checks exercise the restored mode independently of its display label.
    assert!(advertised(&calls[0], "configure_statusline"));
    assert!(!advertised(&calls[4], "configure_statusline"));
}

#[test]
fn native_task_updates_are_streamed_with_their_full_state() {
    let mut cycle = 0;
    let endpoint = Endpoint::new(move |_| {
        cycle += 1;
        match cycle {
            1 => Reply::Call(
                "create",
                "tasklist",
                json!({"op":"create", "tasks":["Read files", "Write notes"]}),
            ),
            2 => Reply::Call(
                "start",
                "tasklist",
                json!({"op":"set", "id":1, "status":"in_progress"}),
            ),
            3 => Reply::Call(
                "finish",
                "tasklist",
                json!({"op":"set", "id":1, "status":"done"}),
            ),
            4 => Reply::Call(
                "summarize",
                "tasklist",
                json!({"op":"summary", "text":"Files reviewed"}),
            ),
            _ => "One task left".into(),
        }
    });
    let config = configured(&endpoint.url, true, false);
    let (out, ui) = config.drive(
        &["run", "--mode", "plan", "--jsonl", "Track these steps"],
        |_| {},
    );
    let events: Vec<Value> = out
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let updates: Vec<_> = events
        .iter()
        .filter(|e| e["type"] == "tasklist.updated")
        .collect();
    assert_eq!(updates.len(), 4, "{out}\n{ui}");
    assert_eq!(updates[0]["tasks"].as_array().unwrap().len(), 2);
    assert_eq!(updates[1]["tasks"][0]["status"], "in_progress");
    assert_eq!(updates[2]["tasks"][0]["status"], "done");
    assert_eq!(updates[3]["summary"], "Files reviewed");
    assert_eq!(updates[3]["tasks"][1]["status"], "pending");
    assert_eq!(events.last().unwrap()["type"], "turn.completed");
    let calls = endpoint.finish();
    assert_eq!(calls.len(), 5);
    assert!(advertised(&calls[0], "tasklist"));
    assert!(advertised(&calls[0], "subagent"));
}

#[test]
fn text_model_can_update_tasks_and_delegate_in_the_same_turn() {
    let mut step = 0;
    let endpoint = Endpoint::new(move |request| {
        if request["model"] == "reviewer" {
            return "Reviewed successfully".into();
        }
        step += 1;
        match step {
            1 => "TURNQ_TASKLIST\n{\"op\":\"create\",\"tasks\":[\"Review report\"]}".into(),
            2 => "TURNQ_SUBAGENT\n{\"op\":\"spawn\",\"profile\":\"reviewer\",\"task\":\"Review report\"}".into(),
            3 => "TURNQ_SUBAGENT\n{\"op\":\"wait\",\"id\":\"agent-1\"}".into(),
            4 => "TURNQ_TASKLIST\n{\"op\":\"set\",\"id\":1,\"status\":\"done\"}".into(),
            _ => "Report reviewed and checked off".into(),
        }
    });
    let config = configured(&endpoint.url, false, false);
    let (out, ui) = config.run("/mode plan\nOrganize the review\n/tasks\n/exit\n");
    assert!(
        out.contains("Report reviewed and checked off"),
        "{out}\n{ui}"
    );
    assert!(!out.contains("TURNQ_"), "{out}");
    let calls = endpoint.finish();
    let parents: Vec<_> = calls.iter().filter(|r| r["model"] == "primary").collect();
    assert_eq!(parents.len(), 5, "{ui}\n{calls:?}");
    let prefixes = [
        "TURNQ_TASKLIST_RESULT\n",
        "TURNQ_SUBAGENT_RESULT\n",
        "TURNQ_SUBAGENT_RESULT\n",
        "TURNQ_TASKLIST_RESULT\n",
    ];
    for (request, prefix) in parents[1..].iter().zip(prefixes) {
        let msg = last_message(request);
        assert_eq!(msg["role"], "user");
        assert!(
            msg["content"].as_str().unwrap().starts_with(prefix),
            "{msg}"
        );
    }
    assert!(last_message(parents[3])["content"]
        .as_str()
        .unwrap()
        .contains("Reviewed successfully"));
    let marked: Value = serde_json::from_str(
        last_message(parents[4])["content"]
            .as_str()
            .unwrap()
            .strip_prefix(prefixes[3])
            .unwrap(),
    )
    .unwrap();
    assert_eq!(marked["tasks"][0]["status"], "done");
}

#[test]
fn plan_filters_and_rejects_writes_in_the_parent_and_its_child_but_build_can_call_mcp() {
    let endpoint = Endpoint::new(|request| {
        let msg = last_message(request);
        if msg["role"] == "user" {
            return match msg["content"].as_str().unwrap() {
                "delegate planning" => Reply::Call(
                    "delegate",
                    "subagent",
                    json!({"op":"spawn","profile":"reviewer","task":"child attempts MCP"}),
                ),
                "attempt persistent write" => Reply::Call(
                    "persist",
                    "configure_statusline",
                    json!({"operation":"add","segments":["outside plan"]}),
                ),
                _ => Reply::Call("call-mcp", "mcp_echo", json!({"text":"test-approved-MCP"})),
            };
        }
        match msg["tool_call_id"].as_str().unwrap() {
            "delegate" => Reply::Call(
                "check-worker",
                "subagent",
                json!({"op":"wait","id":"agent-1"}),
            ),
            "check-worker" => "Worker result reviewed".into(),
            _ => "Approved tool ran".into(),
        }
    });
    let config = configured(&endpoint.url, true, true);
    let original = fs::read(config.0.join("config.toml")).unwrap();
    let (out, ui) = config.run(concat!(
        "/mode plan\nparent attempts MCP\nattempt persistent write\ndelegate planning\n",
        "/mode build\nexecute approved MCP\n/exit\n"
    ));
    assert!(
        out.contains("Worker result reviewed") && out.contains("Approved tool ran"),
        "{out}\n{ui}"
    );
    assert_eq!(fs::read(config.0.join("config.toml")).unwrap(), original);
    let calls = endpoint.finish();
    let plan_request = &calls[0];
    assert!(advertised(plan_request, "tasklist") && advertised(plan_request, "subagent"));
    assert!(
        !advertised(plan_request, "mcp_echo") && !advertised(plan_request, "configure_statusline")
    );
    let children: Vec<_> = calls.iter().filter(|r| r["model"] == "reviewer").collect();
    assert_eq!(children.len(), 1);
    for unavailable in ["mcp_echo", "subagent", "configure_statusline", "tasklist"] {
        assert!(
            !advertised(children[0], unavailable),
            "worker unexpectedly exposes {unavailable}"
        );
    }
    let waited = calls
        .iter()
        .map(last_message)
        .find(|m| m["tool_call_id"] == "check-worker")
        .unwrap();
    assert_eq!(result(waited)["state"], "failed");
    let build = calls
        .iter()
        .find(|r| last_message(r)["content"] == "execute approved MCP")
        .unwrap();
    assert!(advertised(build, "mcp_echo"));
    assert!(advertised(build, "configure_statusline"));
    let called = last_message(calls.last().unwrap());
    assert_eq!(called["tool_call_id"], "call-mcp");
    assert_eq!(
        result(called)["structuredContent"]["value"],
        "test-approved-MCP"
    );
}
