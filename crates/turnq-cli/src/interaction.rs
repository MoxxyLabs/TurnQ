//! Side channel between the foreground turn and its human operator.
use serde_json::{json, Value};

#[derive(Clone)]
pub(crate) enum Prompt {
    Question {
        text: String,
    },
    Secret {
        name: String,
        reason: String,
        destination: String,
    },
}

// Deliberately neither serializable nor printable. Secret values travel only
// from the trusted terminal control to the in-process vault.
pub(crate) enum Reply {
    Answer(String),
    Secret(crate::vault::Secret),
    Declined,
    Unavailable,
}

pub(crate) fn ask_definition() -> Value {
    json!({"type":"function","function":{"name":"ask_user",
        "description":"Ask the user a clarifying question and wait for an answer. Request credentials only with request_secret.",
        "parameters":{"type":"object","properties":{"question":{"type":"string"}},"required":["question"],"additionalProperties":false}}})
}

pub(crate) fn question(args: Value) -> Result<Prompt, String> {
    let text = args["question"].as_str().map(str::trim).unwrap_or_default();
    if args.as_object().map_or(0, |o| o.len()) != 1
        || text.is_empty()
        || text.len() > 2048
        || text.chars().any(|c| c.is_control() && c != '\n')
    {
        return Err("Supply a clarifying question of 1–2048 bytes.".into());
    }
    Ok(Prompt::Question {
        text: text.to_owned(),
    })
}
