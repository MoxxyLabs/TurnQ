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

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Operation {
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

impl Operation {
    pub(crate) fn validate(&self) -> Result<(), String> {
        match self {
            Self::Spawn {
                task,
                name,
                profile,
            } => {
                if task.trim().is_empty()
                    || task.len() > MAX_TASK
                    || task
                        .chars()
                        .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t'))
                {
                    return Err("A subagent needs a text task between 1 byte and 16 KiB.".into());
                }
                for (field, value) in [("name", name), ("profile", profile)] {
                    if value.as_ref().is_some_and(|s| {
                        s.is_empty()
                            || s.trim() != s
                            || s.len() > 128
                            || s.chars().any(char::is_control)
                    }) {
                        return Err(format!(
                            "Subagent {field} must be a nonempty single line of up to 128 bytes."
                        ));
                    }
                }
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
        "description":"Delegate a focused task to a background agent, list jobs, check status, wait for a result, or cancel a job. Use list to inspect existing session jobs, including jobs started by the user. Use the job ID for follow-up operations.",
        "parameters":{
            "type":"object","properties":{
                "op":{"type":"string","enum":["spawn","list","status","wait","cancel"]},
                "task":{"type":"string","description":"The task for spawn."},
                "name":{"type":"string","description":"Optional display name for spawn."},
                "profile":{"type":"string","description":"Optional allowed profile alias for spawn. Omit to use the current profile."},
                "id":{"type":"string","description":"Job ID for status, wait or cancel."}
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
    plan(profile, json!({"source":"model","arguments":args}), cancel)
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
    fn replacement_must_offer_the_expected_tool_and_schema() {
        let definition = builtin_definition();
        validate_definition(&definition).unwrap();
        let mut wrong_name = definition.clone();
        wrong_name["function"]["name"] = json!("wrong");
        assert!(validate_definition(&wrong_name).is_err());
        let mut invalid_schema = definition;
        invalid_schema["function"]["parameters"]["required"] = json!(["unknown"]);
        assert!(validate_definition(&invalid_schema).is_err());
    }
}
