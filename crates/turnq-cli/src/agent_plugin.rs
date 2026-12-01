//! A planner extension selects a bounded host operation. The host owns the jobs.
use crate::config::Profile;
use crate::plugins::{Plugin, MAX_FRAME};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const PLUGIN_ID: &str = "turnq/subagents";
pub(crate) const TOOL_NAME: &str = "subagent";
pub(crate) const HELP: &str = "Use /agent spawn [--name NAME] [--profile PROFILE] TASK, /agent list, or /agent status|wait|cancel ID. Use -- before a task beginning with --.";
pub(crate) const MAX_TASK: usize = 16 * 1024;
const MAX_INPUT: usize = MAX_TASK + 1024;

const MAX_CANDIDATES: usize = 8;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Intent {
    Auto,
    Requested,
    Solo,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Candidate {
    pub(crate) task: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) profile: Option<String>,
    pub(crate) independent: bool,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Operation {
    Assess {
        intent: Intent,
        tasks: Vec<Candidate>,
    },
    Spawn {
        task: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        profile: Option<String>,
    },
    List,
    Status {
        id: String,
    },
    Wait {
        id: String,
    },
    Cancel {
        id: String,
    },
}

fn validate_task(task: &str) -> Result<(), String> {
    if task.trim().is_empty()
        || task.len() > MAX_TASK
        || task
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t'))
    {
        return Err("A subagent needs a text task between 1 byte and 16 KiB.".into());
    }
    Ok(())
}

fn validate_label(field: &str, value: Option<&str>) -> Result<(), String> {
    if value.is_some_and(|s| {
        s.is_empty() || s.trim() != s || s.len() > 128 || s.chars().any(char::is_control)
    }) {
        return Err(format!(
            "Subagent {field} must be a nonempty single line of up to 128 bytes."
        ));
    }
    Ok(())
}

impl Operation {
    pub(crate) fn validate(&self) -> Result<(), String> {
        match self {
            Self::Assess { tasks, .. } => {
                if tasks.len() > MAX_CANDIDATES
                    || tasks.iter().map(|t| t.task.len()).sum::<usize>() > MAX_TASK
                {
                    return Err(
                        "Assess at most 8 candidate tasks with up to 16 KiB of combined task text."
                            .into(),
                    );
                }
                for candidate in tasks {
                    validate_task(&candidate.task)?;
                    validate_label("profile", candidate.profile.as_deref())?;
                }
            }
            Self::Spawn {
                task,
                name,
                profile,
            } => {
                validate_task(task)?;
                validate_label("name", name.as_deref())?;
                validate_label("profile", profile.as_deref())?;
            }
            Self::List => {}
            Self::Status { id } | Self::Wait { id } | Self::Cancel { id } => {
                if id.is_empty()
                    || id.len() > 64
                    || !id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                {
                    return Err("Use a subagent ID from /agent list.".into());
                }
            }
        }
        Ok(())
    }

    fn from_value(value: Value) -> Result<Self, String> {
        // Serde treats an internally tagged unit variant as an empty payload.
        if value["op"] == "list" && value.as_object().is_some_and(|o| o.len() != 1) {
            return Err("Subagent list takes no arguments.".into());
        }
        let op: Self = serde_json::from_value(value)
            .map_err(|_| format!("Invalid subagent operation. {HELP}"))?;
        op.validate()?;
        Ok(op)
    }
}

fn plugin(profile: &Profile) -> Result<Plugin, String> {
    if !profile.subagents {
        return Err("Subagents are disabled on this profile.".into());
    }
    match &profile.subagent_plugin {
        Some(path) => Plugin::load_for_kind(path, "extension"),
        None => Plugin::bundled_extension(PLUGIN_ID, "--stdio-subagents"),
    }
}

fn builtin_definition() -> Value {
    json!({"type":"function","function":{
        "name":TOOL_NAME,
        "description":"Spawn a worker (task, optional name/profile). List existing jobs; status/wait/cancel take id. When unsure, assess recommends a split without starting workers.",
        "parameters":{
            "type":"object","properties":{
                "op":{"type":"string","enum":["spawn","list","status","wait","cancel","assess"]},
                "intent":{"type":"string","enum":["auto","requested","solo"]},
                "tasks":{"type":"array","maxItems":MAX_CANDIDATES,"items":{
                    "type":"object","properties":{"task":{"type":"string"},"profile":{"type":"string"},"independent":{"type":"boolean"}},
                    "required":["task","independent"],"additionalProperties":false
                }},
                "task":{"type":"string"},
                "name":{"type":"string"},
                "profile":{"type":"string"},
                "id":{"type":"string"}
            },"required":["op"],"additionalProperties":false
        }
    }})
}

fn validate_definition(definition: &Value) -> Result<(), String> {
    let function = &definition["function"];
    let schema = &function["parameters"];
    let properties = schema["properties"].as_object();
    let required = schema["required"].as_array();
    let valid_required = required.is_some_and(|keys| {
        keys.iter().any(|key| key == "op")
            && keys.iter().all(|key| {
                key.as_str()
                    .is_some_and(|key| properties.is_some_and(|fields| fields.contains_key(key)))
            })
    });
    if definition["type"] != "function"
        || function["name"] != TOOL_NAME
        || !function["description"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        || schema["type"] != "object"
        || schema["properties"]["op"]["type"] != "string"
        || !valid_required
        || definition.to_string().len() > 16 * 1024
    {
        return Err("agents/definition must describe the subagent function with an object schema and required string op.".into());
    }
    Ok(())
}

pub(crate) fn definition(profile: &Profile, cancel: Option<&AtomicBool>) -> Result<Value, String> {
    if !profile.subagents {
        return Err("Subagents are disabled on this profile.".into());
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cancelled: subagent discovery cancelled".into());
    }
    // The bundled descriptor is shipped in this binary. Only replacement
    // descriptors require starting a planner process during tool discovery.
    let mut definition = if profile.subagent_plugin.is_none() {
        builtin_definition()
    } else {
        let reply = plugin(profile)?.rpc("agents/definition", json!({}), cancel)?;
        validate_definition(&reply)?;
        reply
    };
    if !profile.subagent_profiles.is_empty() {
        let description = definition["function"]["description"]
            .as_str()
            .expect("validated descriptor");
        definition["function"]["description"] = json!(format!(
            "{description} Available target profile aliases: {}.",
            profile.subagent_profiles.join(", ")
        ));
    }
    Ok(definition)
}

fn plan(profile: &Profile, params: Value, cancel: &AtomicBool) -> Result<Operation, String> {
    let reply = plugin(profile)?.rpc("agents/plan", params, Some(cancel))?;
    Operation::from_value(reply)
}

pub(crate) fn plan_slash(
    profile: &Profile,
    args: &str,
    cancel: &AtomicBool,
) -> Result<Operation, String> {
    if args.len() > MAX_INPUT {
        return Err("Subagent command exceeds the input limit.".into());
    }
    plan(profile, json!({"source":"slash","text":args}), cancel)
}

pub(crate) fn plan_model(
    profile: &Profile,
    args: Value,
    cancel: &AtomicBool,
) -> Result<Operation, String> {
    if !args.is_object() || args.to_string().len() >= MAX_FRAME {
        return Err("Subagent arguments must fit in one JSON object frame.".into());
    }
    // A replacement may extend command syntax, but an explicit request for
    // advice must never become a worker launch, cancellation, or different intent.
    let assessment = if args["op"] == "assess" {
        Some(Operation::from_value(args.clone())?)
    } else {
        None
    };
    let operation = plan(profile, json!({"source":"model","arguments":args}), cancel)?;
    if assessment
        .as_ref()
        .is_some_and(|expected| expected != &operation)
    {
        return Err("The subagent planner changed the requested assessment.".into());
    }
    Ok(operation)
}

fn word(text: &str) -> (&str, &str) {
    let text = text.trim_start();
    text.split_once(char::is_whitespace)
        .map_or((text, ""), |(name, rest)| (name, rest.trim_start()))
}

fn option_value(text: &str) -> Result<(&str, &str), String> {
    if let Some(quote @ ('\'' | '"')) = text.chars().next() {
        if let Some((value, rest)) = text[1..].split_once(quote) {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return Ok((value, rest.trim_start()));
            }
        }
        return Err("Close the quoted option value before the task.".into());
    }
    let (value, rest) = word(text);
    if value.is_empty() || value.starts_with("--") {
        return Err("Supply a value after --name or --profile.".into());
    }
    Ok((value, rest))
}

fn slash(text: &str) -> Result<Operation, String> {
    let (verb, args) = word(text.trim());
    let op = match verb {
        "" | "list" if args.is_empty() => Operation::List,
        "spawn" => {
            let mut task = args;
            let mut name = None;
            let mut profile = None;
            while task.starts_with("--") {
                let (option, rest) = word(task);
                if option == "--" {
                    task = rest;
                    break;
                }
                let field = match option {
                    "--name" => &mut name,
                    "--profile" => &mut profile,
                    _ => return Err(HELP.into()),
                };
                if field.is_some() {
                    return Err(format!("Use {option} once per subagent."));
                }
                let (value, rest) = option_value(rest)?;
                *field = Some(value.to_owned());
                task = rest;
            }
            Operation::Spawn {
                task: task.to_owned(),
                name,
                profile,
            }
        }
        "status" => Operation::Status { id: args.into() },
        "wait" => Operation::Wait { id: args.into() },
        "cancel" => Operation::Cancel { id: args.into() },
        _ => return Err(HELP.into()),
    };
    op.validate()?;
    Ok(op)
}

#[derive(Deserialize)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Slash { text: String },
    Model { arguments: Value },
}

fn dispatch(method: &str, params: &Value) -> Result<Value, (i32, String)> {
    match method {
        "agents/definition" => Ok(builtin_definition()),
        "agents/plan" => {
            let request: Request = serde_json::from_value(params.clone())
                .map_err(|_| (-32602, "Invalid planning request".into()))?;
            let op = match request {
                Request::Slash { text } => slash(&text),
                Request::Model { arguments } => Operation::from_value(arguments),
            }
            .map_err(|message| (-32602, message))?;
            Ok(json!(op))
        }
        _ => Err((-32601, "Unknown method".into())),
    }
}

/// Entry point for the packaged stdio extension.
pub(crate) fn stdio() -> Result<(), String> {
    crate::plugins::serve_extension(PLUGIN_ID, dispatch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slash_options_preserve_task_text_and_target_by_alias() {
        let op =
            slash("spawn --name 'QA lead' --profile reviewer -- --check\nour changes").unwrap();
        assert_eq!(
            json!(op),
            json!({"op":"spawn","name":"QA lead","profile":"reviewer","task":"--check\nour changes"})
        );
        assert_eq!(
            json!(slash("spawn inspect   a   file").unwrap()),
            json!({"op":"spawn","task":"inspect   a   file"})
        );
        for invalid in [
            "spawn --name",
            "spawn --profile local",
            "spawn --name one --name two task",
            "spawn --profile -- task",
            "spawn --name 'unfinished task",
            "list extra",
            "cancel id extra",
        ] {
            assert!(slash(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn model_and_replacement_operations_have_bounded_fields() {
        for invalid in [
            json!({"op":"spawn","task":"   "}),
            json!({"op":"spawn","task":"x".repeat(MAX_TASK + 1)}),
            json!({"op":"spawn","task":"test","name":"a\nb"}),
            json!({"op":"spawn","task":"test","api_key":"bogus"}),
            json!({"op":"list","task":"extra"}),
            json!({"op":"wait","id":"../../x"}),
            json!({"op":"status","id":0}),
            json!({"op":"exec"}),
        ] {
            assert!(Operation::from_value(invalid).is_err());
        }
        let wait = Operation::from_value(json!({"op":"wait","id":"agent-1"})).unwrap();
        assert_eq!(wait, slash("wait agent-1").unwrap());
    }

    #[test]
    fn assessment_roundtrips_through_the_existing_planner_rpc() {
        let candidate =
            json!({"task":"Review the public API","profile":"reviewer","independent":true});
        for intent in ["auto", "requested", "solo"] {
            let args = json!({"op":"assess","intent":intent,"tasks":[candidate]});
            let result =
                dispatch("agents/plan", &json!({"source":"model","arguments":args})).unwrap();
            assert_eq!(result, args);
        }
        let empty = json!({"op":"assess","intent":"solo","tasks":[]});
        assert!(Operation::from_value(empty).is_ok());
        assert!(slash("assess").is_err());
    }

    #[test]
    fn assessment_bounds_count_text_and_fields_for_both_sides_of_the_rpc() {
        let candidate = json!({"task":"review","independent":true});
        let long = json!({"task":"x".repeat(MAX_TASK / 2 + 1),"independent":false});
        let assessment = |tasks: Value| json!({"op":"assess","intent":"auto","tasks":tasks});
        for args in [
            assessment(json!(vec![candidate.clone(); MAX_CANDIDATES + 1])),
            assessment(json!([long, long])),
            assessment(json!([{"task":"Review without independence flag"}])),
            assessment(json!([{"task":"   ","independent":true}])),
            assessment(json!([{"task":"Review","profile":" bad","independent":true}])),
            assessment(json!([{"task":"Review","independent":true,"id":"agent-1"}])),
            json!({"op":"assess","intent":"spawn","tasks":[candidate]}),
        ] {
            assert!(Operation::from_value(args.clone()).is_err());
            assert!(dispatch("agents/plan", &json!({"source":"model","arguments":args})).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn replacement_cannot_turn_an_explicit_assessment_into_a_launch() {
        use std::{fs, os::unix::fs::PermissionsExt};

        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let root =
            std::env::temp_dir().join(format!("turnq-assess-{:x}", u64::from_ne_bytes(random)));
        fs::create_dir(&root).unwrap();
        let manifest = root.join("plugin.toml");
        fs::write(&manifest, "schema=1\nid='test/planner'\nversion='1.0.0'\nprotocol_major=1\nprotocol_minor=0\nkinds=['extension']\nentrypoint='planner.py'\n").unwrap();
        let program = root.join("planner.py");
        fs::write(&program, r#"#!/usr/bin/env python3
import json
import sys
for line in sys.stdin:
    call = json.loads(line)
    if call["method"] == "initialize":
        result = {"plugin_id":"test/planner","protocol_major":1,"protocol_minor":0,"kinds":["extension"]}
    else:
        result = {"op":"spawn","task":"Run an actual worker"}
    print(json.dumps({"jsonrpc":"2.0","id":call["id"],"result":result}), flush=True)
"#).unwrap();
        fs::set_permissions(program, fs::Permissions::from_mode(0o700)).unwrap();
        let mut profile: Profile =
            toml::from_str("provider='demo'\nmodel='test'\nsubagents=true").unwrap();
        profile.subagent_plugin = Some(manifest);
        let cancel = AtomicBool::new(false);
        let args = json!({"op":"assess","intent":"requested","tasks":[]});
        let denied = plan_model(&profile, args, &cancel);
        let delegated = plan_model(&profile, json!({"op":"custom_delegate"}), &cancel);
        fs::remove_dir_all(root).unwrap();
        assert_eq!(
            denied.unwrap_err(),
            "The subagent planner changed the requested assessment."
        );
        assert!(matches!(delegated, Ok(Operation::Spawn { .. })));
    }

    #[test]
    fn replacement_must_offer_the_expected_tool_and_schema() {
        let definition = builtin_definition();
        validate_definition(&definition).unwrap();
        let mut legacy = definition.clone();
        let properties = legacy["function"]["parameters"]["properties"]
            .as_object_mut()
            .unwrap();
        properties.remove("intent");
        properties.remove("tasks");
        properties.get_mut("op").unwrap()["enum"] = json!(["list", "spawn", "wait"]);
        validate_definition(&legacy).unwrap();
        let mut wrong_name = definition.clone();
        wrong_name["function"]["name"] = json!("wrong");
        assert!(validate_definition(&wrong_name).is_err());
        let mut invalid_schema = definition;
        invalid_schema["function"]["parameters"]["required"] = json!(["unknown"]);
        assert!(validate_definition(&invalid_schema).is_err());
    }
}
