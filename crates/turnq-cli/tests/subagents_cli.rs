//! Exercise TurnQ, its bundled subagent plugin, and loopback model providers.
#[path = "support/conversation_cli.rs"]
pub mod fixture;
use fixture::{last_message, Endpoint, Harness, Reply, DEADLINE};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::sync::mpsc;

fn configured(url: &str, tools: bool, enabled: bool) -> Harness {
    let allow = if enabled {
        "subagent_profiles = ['reviewer']"
    } else {
        ""
    };
    let config = format!(
        r#"
schema = 1
default_profile = "main"
[profiles.main]
provider = "local-openai-compatible"
base_url = "{url}"
model = "primary-model"
subagents = {enabled}
tools = {tools}
{allow}
[profiles.reviewer]
provider = "openai-compatible"
base_url = "{url}"
model = "review-model"
subagents = true
tools = true
skills = ["skills"]
[profiles.other]
provider = "local-openai-compatible"
base_url = "{url}"
model = "unapproved-model"
"#
    );
    let fixture = Harness::new(&config);
    let skill = fixture.0.join("skills/release-notes");
    fs::create_dir_all(&skill).unwrap();
    fs::write(
        skill.join("SKILL.md"),
        include_str!("../../../examples/skills/release-notes/SKILL.md"),
    )
    .unwrap();
    fixture
}

fn advertises_subagent(request: &Value) -> bool {
    request["tools"].as_array().is_some_and(|tools| {
        tools
            .iter()
            .any(|tool| tool["function"]["name"] == "subagent")
    })
}

fn check_delegation_guidance(request: &Value) {
    let system = request["messages"][0]["content"].as_str().unwrap();
    for rule in [
        "call subagent to spawn real workers",
        "Respect solo requests",
        "independent research or verification",
        "Wait for results",
        "Cite each confirmed job ID with its finding or failure",
    ] {
        assert!(system.contains(rule), "missing {rule}: {system}");
    }
}

fn subagent_result(request: &Value, native: bool) -> Value {
    let message = last_message(request);
    let text = message["content"].as_str().unwrap();
    let data = if native {
        assert_eq!(message["role"], "tool");
        text
    } else {
        assert_eq!(message["role"], "user");
        text.strip_prefix("TURNQ_SUBAGENT_RESULT\n").unwrap()
    };
    serde_json::from_str(data).unwrap()
}

#[test]
fn slash_commands_run_isolated_tasks_and_report_failures() {
    let endpoint = Endpoint::new(|request| {
        if last_message(request)["content"] == "task with a backend error" {
            Reply::Rejected
        } else if last_message(request)["content"] == "try nested delegation" {
            Reply::Call(
                "recurse",
                "subagent",
                json!({"op":"spawn","task":"nested worker"}),
            )
        } else {
            "A distinct worker result".into()
        }
    });
    let config = configured(&endpoint.url, false, true);
    let (_, ui) = config.run(concat!(
        "/agent spawn --name Checker --profile reviewer inspect only this task\n",
        "/agent list\n/agent status agent-1\n/agent wait agent-1\n",
        "/agent spawn --profile reviewer task with a backend error\n/agent wait agent-2\n",
        "/agent spawn --profile reviewer try nested delegation\n/agent wait agent-3\n",
        "/agent spawn --profile other must stay local\n/agent status absent-id\n",
        "/exit\n"
    ));
    for expected in [
        "agent-1",
        "Checker",
        "reviewer",
        "A distinct worker result",
        "agent-2",
        "failed",
        "absent-id",
    ] {
        assert!(
            ui.to_lowercase().contains(&expected.to_lowercase()),
            "missing {expected}: {ui}"
        );
    }
    assert!(ui.contains("not allowed"), "{ui}");
    let requests = endpoint.finish();
    assert!(ui.contains("tool_unavailable"), "{ui}");
    assert_eq!(requests.len(), 3, "{requests:?}");
    assert!(requests
        .iter()
        .all(|r| r["model"] == "review-model" && !advertises_subagent(r)));
}

#[test]
fn native_delegation_waits_for_the_named_child_without_sharing_parent_history() {
    let mut parent_calls = 0;
    let endpoint = Endpoint::new(move |request| {
        if request["model"] == "review-model" {
            if last_message(request)["role"] == "tool" {
                return "A finding from the reviewer".into();
            }
            return Reply::Call("consult", "load_skill", json!({"name":"release-notes"}));
        }
        parent_calls += 1;
        match parent_calls {
            1 => "Private note received".into(),
            2 => Reply::Call(
                "launch",
                "subagent",
                json!({
                    "op":"spawn","name":"FactCheck","profile":"reviewer","task":"Check this one assertion"
                }),
            ),
            3 => Reply::Call("await", "subagent", json!({"op":"wait","id":"agent-1"})),
            _ => {
                let result = subagent_result(request, true);
                Reply::Text(format!(
                    "{}: {}",
                    result["id"].as_str().unwrap(),
                    result["output"].as_str().unwrap()
                ))
            }
        }
    });
    let config = configured(&endpoint.url, true, true);
    let (answer, ui) =
        config.run("PRIVATE-PARENT-NOTE\nUżyj subagentów do sprawdzenia tego twierdzenia. Podaj ich ustalenia.\n/exit\n");
    assert!(
        answer.contains("agent-1") && answer.contains("A finding from the reviewer"),
        "{answer}\n{ui}"
    );
    let requests = endpoint.finish();
    let children: Vec<_> = requests
        .iter()
        .filter(|r| r["model"] == "review-model")
        .collect();
    assert_eq!(children.len(), 2, "{requests:?}");
    let child = children[0];
    assert!(child.to_string().contains("Check this one assertion"));
    assert!(
        !child.to_string().contains("PRIVATE-PARENT-NOTE"),
        "{child}"
    );
    let names: Vec<_> = child["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    assert_eq!(names, ["load_skill"], "{child}");
    assert_eq!(last_message(children[1])["tool_call_id"], "consult");
    assert!(last_message(children[1])["content"]
        .as_str()
        .unwrap()
        .contains("Start with a short summary of user-visible changes."));
    let parents: Vec<_> = requests
        .iter()
        .filter(|r| r["model"] == "primary-model")
        .collect();
    assert_eq!(parents.len(), 4, "{requests:?}");
    assert!(advertises_subagent(parents[1]), "{}", parents[1]);
    check_delegation_guidance(parents[1]);
    let spawned = last_message(parents[2]);
    assert_eq!(spawned["role"], "tool");
    assert_eq!(spawned["tool_call_id"], "launch");
    assert!(
        spawned["content"].as_str().unwrap().contains("agent-1"),
        "{spawned}"
    );
    let waited = last_message(parents[3]);
    let record: Value = serde_json::from_str(waited["content"].as_str().unwrap()).unwrap();
    assert_eq!(record["name"], "FactCheck");
    assert_eq!(record["profile"], "reviewer");
    assert_eq!(record["state"], "completed");
    assert!(
        record["activity"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["type"] == "tool.completed" && e["name"] == "load_skill"),
        "{record}"
    );
    assert_eq!(waited["tool_call_id"], "await");
    assert!(
        waited["content"]
            .as_str()
            .unwrap()
            .contains("A finding from the reviewer"),
        "{waited}"
    );
}

#[test]
fn tool_less_parent_requires_a_complete_text_frame() {
    const FENCED: &str =
        "Example:\n```\nTURNQ_SUBAGENT\n{\"op\":\"spawn\",\"task\":\"quoted\"}\n```";
    const MALFORMED: &str = "TURNQ_SUBAGENT\n{\"op\":";
    let mut parent_calls = 0;
    let endpoint = Endpoint::new(move |request| {
        if request["model"] == "review-model" {
            return "Only the genuine frame invoked me".into();
        }
        parent_calls += 1;
        match parent_calls {
            1 => FENCED.into(),
            2 => MALFORMED.into(),
            3 => {
                "TURNQ_SUBAGENT\n{\"op\":\"spawn\",\"profile\":\"reviewer\",\"task\":\"real task\"}"
                    .into()
            }
            4 => "TURNQ_SUBAGENT\n{\"op\":\"wait\",\"id\":\"agent-1\"}".into(),
            5 => {
                let result = subagent_result(request, false);
                Reply::Text(format!(
                    "{}: {}",
                    result["id"].as_str().unwrap(),
                    result["output"].as_str().unwrap()
                ))
            }
            _ => "End of the next turn".into(),
        }
    });
    let config = configured(&endpoint.url, false, true);
    let (answer, ui) = config
        .run("Show an example\nShow incomplete JSON\nUżyj subagentów do researchu i przytocz ich wyniki.\nOne more message\n/exit\n");
    for expected in [
        FENCED,
        MALFORMED,
        "agent-1",
        "Only the genuine frame invoked me",
    ] {
        assert!(answer.contains(expected), "{answer}\n{ui}");
    }
    let requests = endpoint.finish();
    let children: Vec<_> = requests
        .iter()
        .filter(|r| r["model"] == "review-model")
        .collect();
    assert_eq!(children.len(), 1, "{requests:?}");
    assert!(children[0].to_string().contains("real task"));
    let parents: Vec<_> = requests
        .iter()
        .filter(|r| r["model"] == "primary-model")
        .collect();
    assert_eq!(parents.len(), 6);
    check_delegation_guidance(parents[2]);
    assert!(
        !parents[5]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["role"] == "user"
                && m["content"]
                    .as_str()
                    .unwrap_or("")
                    .starts_with("TURNQ_SUBAGENT_RESULT\n")),
        "Synthetic result leaked into the next turn: {}",
        parents[5]
    );
    for continuation in [parents[3], parents[4]] {
        assert!(!advertises_subagent(continuation));
        let result = last_message(continuation);
        assert_eq!(result["role"], "user");
        assert!(
            result["content"]
                .as_str()
                .unwrap()
                .starts_with("TURNQ_SUBAGENT_RESULT\n"),
            "{result}"
        );
    }
    assert!(last_message(parents[4])["content"]
        .as_str()
        .unwrap()
        .contains("Only the genuine frame invoked me"));
}

#[test]
fn disabled_subagents_do_not_act_on_commands_or_model_output() {
    let frame = "TURNQ_SUBAGENT\n{\"op\":\"spawn\",\"task\":\"do not execute\"}";
    let endpoint = Endpoint::new(move |_| frame.into());
    let config = configured(&endpoint.url, false, false);
    let (answer, _) = config.run("/agent spawn disabled task\nordinary message\n/exit\n");
    assert!(answer.contains(frame), "{answer}");
    let requests = endpoint.finish();
    assert_eq!(requests.len(), 1);
    assert!(!advertises_subagent(&requests[0]));
}

#[test]
fn optional_assess_reports_capacity_and_solo_decisions_without_contacting_workers() {
    for native in [true, false] {
        let endpoint = Endpoint::new(move |request| {
            let content = last_message(request)["content"].as_str().unwrap();
            let intent = match content {
                "Assess parallel research" => "auto",
                "Keep this research solo" => "solo",
                _ => return "Assessment received".into(),
            };
            let args = json!({"op":"assess","intent":intent,"tasks":[
                {"task":"Review the release notes","independent":true},
                {"task":"Verify the chronology","independent":true,"profile":"reviewer"}
            ]});
            if native {
                Reply::Call("assess-split", "subagent", args)
            } else {
                Reply::Text(format!("TURNQ_SUBAGENT\n{args}"))
            }
        });
        let config = configured(&endpoint.url, native, true);
        let (answer, ui) = config.run("Assess parallel research\nKeep this research solo\n/exit\n");
        assert_eq!(
            answer.matches("Assessment received").count(),
            2,
            "{answer}\n{ui}"
        );
        let requests = endpoint.finish();
        assert_eq!(requests.len(), 4, "{requests:?}");
        assert!(requests
            .iter()
            .all(|request| request["model"] == "primary-model"));
        let system = requests[0]["messages"][0]["content"].as_str().unwrap();
        if native {
            let schema = requests[0]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .find(|tool| tool["function"]["name"] == "subagent")
                .unwrap();
            assert!(schema["function"]["parameters"]["properties"]["op"]["enum"]
                .as_array()
                .unwrap()
                .contains(&json!("assess")));
        } else {
            assert!(
                system.contains("assess advises without starting workers")
                    && system.contains("TURNQ_SUBAGENT")
            );
        }
        for (request, intent, action) in [
            (&requests[1], "auto", "spawn"),
            (&requests[3], "solo", "local"),
        ] {
            let report = subagent_result(request, native);
            assert_eq!(report["intent"], intent, "{report}");
            assert_eq!(report["available"], 4, "{report}");
            let decisions = report["decisions"].as_array().unwrap();
            assert_eq!(decisions.len(), 2, "{report}");
            assert!(
                decisions
                    .iter()
                    .all(|decision| decision["action"] == action),
                "{report}"
            );
        }
    }
}

#[test]
fn native_chat_can_collect_a_short_local_job_with_a_4096_token_window() {
    let endpoint = Endpoint::new(|request| {
        let last = last_message(request);
        if last["content"] == "Check the date" {
            return "The date is June 8".into();
        }
        if last["role"] == "tool" {
            let result = subagent_result(request, true);
            return if let Some(output) = result["output"].as_str() {
                Reply::Text(format!("{}: {output}", result["id"].as_str().unwrap()))
            } else {
                Reply::Call("wait", "subagent", json!({"op":"wait","id":result["id"]}))
            };
        }
        Reply::Call(
            "launch",
            "subagent",
            json!({"op":"spawn","task":"Check the date"}),
        )
    });
    let config = Harness::new(&format!(
        r#"
schema = 1
default_profile = "main"
[profiles.main]
provider = "local-openai-compatible"
model = "local"
base_url = "{}"
tools = true
subagents = true
context_tokens = 4096
"#,
        endpoint.url
    ));
    let (answer, ui) = config.run("Użyj subagenta, aby sprawdzić datę.\n/exit\n");
    assert!(
        answer.contains("agent-1: The date is June 8"),
        "{answer}\n{ui}"
    );
    let requests = endpoint.finish();
    assert_eq!(requests.len(), 4, "{requests:?}");
    assert!(requests.iter().all(|request| request["model"] == "local"));
}

#[test]
fn cancel_and_new_release_inflight_workers_without_committing_their_turns() {
    let (started, live) = mpsc::channel();
    let endpoint = Endpoint::new(move |request| {
        if request["model"] == "review-model" {
            started.send(()).unwrap();
            Reply::Pending
        } else {
            "Main session still usable".into()
        }
    });
    let config = configured(&endpoint.url, false, true);
    let (answer, ui) = config.drive(&[], |stdin| {
        writeln!(
            stdin,
            "/agent spawn --name First --profile reviewer pending one"
        )
        .unwrap();
        live.recv_timeout(DEADLINE)
            .expect("first worker reached provider");
        writeln!(
            stdin,
            "/agent spawn --name Second --profile reviewer pending two"
        )
        .unwrap();
        live.recv_timeout(DEADLINE)
            .expect("second worker reached provider while first was active");
        writeln!(
            stdin,
            "/agent list\n/agent status agent-1\n/agent cancel agent-1\n/agent wait agent-1"
        )
        .unwrap();
        writeln!(
            stdin,
            "/new\n/agent list\n/agent status agent-2\nnew parent question\n/exit"
        )
        .unwrap();
    });
    assert!(ui.contains("agent-1 · First · running"), "{ui}");
    assert!(ui.contains("agent-1 · First · cancelled"), "{ui}");
    assert!(ui.contains("No subagents in this conversation"), "{ui}");
    assert!(ui.contains("Unknown subagent ID"), "{ui}");
    assert!(answer.contains("Main session still usable"), "{answer}");
    let calls = endpoint.finish();
    assert_eq!(calls.len(), 3, "{calls:?}");
    assert!(!calls[2].to_string().contains("pending one"));
    assert!(!calls[2].to_string().contains("pending two"));
}

#[test]
fn model_cannot_select_an_unapproved_target() {
    let endpoint = Endpoint::new(|request| {
        if last_message(request)["role"] == "user" {
            Reply::Call(
                "bad-target",
                "subagent",
                json!({"op":"spawn","profile":"other","task":"stay private"}),
            )
        } else {
            "Delegation denied".into()
        }
    });
    let config = configured(&endpoint.url, true, true);
    let (answer, ui) = config.run("Try the other profile\n/exit\n");
    assert!(answer.contains("Delegation denied"), "{answer}\n{ui}");
    let calls = endpoint.finish();
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert!(calls.iter().all(|r| r["model"] == "primary-model"));
    let result: Value =
        serde_json::from_str(last_message(&calls[1])["content"].as_str().unwrap()).unwrap();
    assert_eq!(result["error"]["code"], "subagent_error");
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not allowed"),
        "{result}"
    );
}
