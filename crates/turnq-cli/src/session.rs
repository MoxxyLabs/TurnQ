use crate::config::{AdapterSelection, Config, Profile};
use crate::events::TurnOutput;
use crate::plugins::Plugin;
use crate::provider::{self, Backend, Provider, Request};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_MODEL_STEPS: usize = 4;
const MAX_TOOL_CALLS: usize = 8;

pub struct Selection<'a> {
    pub name: &'a str,
    pub profile: &'a Profile,
    pub backend: Backend,
    pub adapter: Option<AdapterSelection>,
}

impl<'a> Selection<'a> {
    pub fn new(config: &'a Config, name: &'a str) -> Result<Self, String> {
        let profile = config
            .profiles
            .get(name)
            .ok_or_else(|| format!("Unknown profile {name:?}."))?;
        Ok(Self {
            name,
            profile,
            backend: config.backend(profile)?,
            adapter: None,
        })
    }
}

#[derive(Default)]
pub struct Session {
    pub provider: Provider,
    history: Vec<Vec<Value>>,
    next_turn: u64,
}

#[derive(Debug)]
pub struct Failure {
    pub code: &'static str,
    pub message: String,
    retry_after: Option<String>,
}

impl Failure {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            retry_after: None,
        }
    }

    fn cancelled() -> Self {
        Self::new("cancelled", "Generation cancelled.")
    }

    pub fn exit_code(&self) -> u8 {
        match self.code {
            "cancelled" => 130,
            "invalid_prompt" | "configuration" | "plugin_config" => 2,
            _ => 1,
        }
    }
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        Self::new("output", format!("Cannot write the response ({error})."))
    }
}

impl From<provider::Error> for Failure {
    fn from(error: provider::Error) -> Self {
        Self {
            code: error.code,
            message: error.message,
            retry_after: error.retry_after,
        }
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            provider: Provider::new(),
            ..Self::default()
        }
    }

    pub fn next_turn(&mut self) -> u64 {
        self.next_turn += 1;
        self.next_turn
    }

    pub fn history_count(&self) -> usize {
        self.history.iter().map(Vec::len).sum()
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    pub fn generate(
        &mut self,
        selection: &Selection<'_>,
        prompt: &str,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Failure> {
        out.event("turn.started", Value::Null)?;
        match self.converse(selection, prompt, cancel, out) {
            Ok(usage) => {
                let fields = usage.map_or(Value::Null, |usage| json!({"usage": usage}));
                out.event("turn.completed", fields)?;
                Ok(())
            }
            Err(error) => {
                if error.code == "cancelled" {
                    out.event("turn.cancelled", Value::Null)?;
                } else if error.code != "output" {
                    let mut fields = json!({"code": error.code, "message": error.message});
                    if let Some(retry_after) = &error.retry_after {
                        fields["retry_after"] = json!(retry_after);
                    }
                    out.event("turn.failed", fields)?;
                }
                Err(error)
            }
        }
    }

    fn converse(
        &mut self,
        selection: &Selection<'_>,
        prompt: &str,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<Value>, Failure> {
        if prompt.trim().is_empty() {
            return Err(Failure::new(
                "invalid_prompt",
                "Enter a prompt with some text.",
            ));
        }
        check_cancel(cancel)?;
        let profile = selection.profile;
        let turn_id = out.turn_id().to_owned();
        let registry = discover_tools(profile, Some(cancel))?;
        let definitions: Vec<_> = registry
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let system = profile
            .system_prompt
            .as_ref()
            .map(|system_prompt| json!({"role": "system", "content": system_prompt}));
        let mut current = vec![json!({"role": "user", "content": prompt})];
        let mut called = 0;
        let mut ids = BTreeSet::new();
        let mut usage = None;

        for step in 0..MAX_MODEL_STEPS {
            check_cancel(cancel)?;
            let (messages, first_turn) = context_messages(
                profile,
                &self.history,
                &current,
                system.as_ref(),
                &definitions,
            )?;
            let mut text = String::new();
            let completion = self.provider.generate(
                &selection.backend,
                &profile.model,
                Request {
                    turn_id: &turn_id,
                    messages: &messages,
                    tools: &definitions,
                    adapter: selection
                        .adapter
                        .as_ref()
                        .map(|adapter| (adapter.alias.as_str(), adapter.scale)),
                    max_tokens: Some(profile.max_output_tokens()),
                    temperature: profile.temperature,
                    seed: profile.seed,
                    include_usage: profile.include_usage,
                },
                cancel,
                |delta| {
                    text.push_str(delta);
                    out.text(delta)
                },
            )?;
            check_cancel(cancel)?;
            usage = completion.usage.or(usage);
            if completion.tool_calls.is_empty() {
                current.push(json!({"role": "assistant", "content": text}));
                self.history.drain(..first_turn);
                self.history.push(current);
                return Ok(usage);
            }

            called += completion.tool_calls.len();
            if step + 1 == MAX_MODEL_STEPS || called > MAX_TOOL_CALLS {
                return Err(Failure::new(
                    "tool_budget",
                    "This turn reached its model step or tool call limit.",
                ));
            }
            current.push(json!({"role": "assistant", "content": if text.is_empty() { Value::Null } else { json!(text) }, "tool_calls": completion.tool_calls}));
            for call in &completion.tool_calls {
                check_cancel(cancel)?;
                current.push(run_tool(call, &registry, &mut ids, cancel, out)?);
            }
        }
        unreachable!("every model step ends or continues to a bounded tool call")
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), Failure> {
    if cancel.load(Ordering::Relaxed) {
        return Err(Failure::cancelled());
    }
    Ok(())
}

fn context_messages(
    profile: &Profile,
    history: &[Vec<Value>],
    current: &[Value],
    system: Option<&Value>,
    definitions: &[Value],
) -> Result<(Vec<Value>, usize), Failure> {
    // Models use different tokenizers. Count conservatively by UTF-8 bytes
    // and fixed message overhead, preserving complete turn/tool groups.
    let estimate = |value: &Value| value.to_string().len().saturating_add(8);
    let budget = (profile.context_tokens() - profile.max_output_tokens()) as usize;
    let required = current
        .iter()
        .chain(system)
        .chain(definitions)
        .map(estimate)
        .fold(8, usize::saturating_add);
    if required > budget {
        return Err(Failure::new("context_limit", "The current prompt, system message or tool data exceed the configured context estimate."));
    }
    let mut remaining = budget - required;
    let mut first_turn = history.len();
    for turn in history.iter().rev() {
        let tokens = turn.iter().map(estimate).fold(0, usize::saturating_add);
        if tokens > remaining {
            break;
        }
        remaining -= tokens;
        first_turn -= 1;
    }
    Ok((
        system
            .into_iter()
            .chain(history[first_turn..].iter().flatten())
            .chain(current)
            .cloned()
            .collect(),
        first_turn,
    ))
}

pub struct RegisteredTool {
    definition: Value,
    host: std::rc::Rc<Plugin>,
}

impl RegisteredTool {
    pub fn plugin_id(&self) -> &str {
        self.host.id()
    }
}

pub fn discover_tools(
    profile: &Profile,
    cancel: Option<&AtomicBool>,
) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
    let mut tools = BTreeMap::new();
    if !profile.tools {
        return Ok(tools);
    }
    let mut plugins = BTreeSet::new();
    for manifest in &profile.plugins {
        let host = std::rc::Rc::new(Plugin::load(manifest).map_err(plugin_error)?);
        if !plugins.insert(host.id().to_owned()) {
            return Err(Failure::new(
                "plugin_config",
                format!("Duplicate plugin {}.", host.id()),
            ));
        }
        let listed = match cancel {
            Some(cancel) => host.tools_with_cancel(cancel),
            None => host.tools(),
        }
        .map_err(plugin_error)?;
        if let Some(descriptors) = listed["tools"].as_array() {
            for tool in descriptors {
                if tool["read_only"].as_bool() != Some(true) {
                    continue;
                }
                let name = tool["name"].as_str().ok_or_else(|| {
                    Failure::new("plugin_protocol", "A tool descriptor is missing its name.")
                })?;
                if tools.contains_key(name) {
                    return Err(Failure::new(
                        "plugin_config",
                        format!("Multiple plugins offer {name:?}."),
                    ));
                }
                let definition = json!({"type": "function", "function": {"name": name, "description": tool["description"], "parameters": tool["input_schema"]}});
                tools.insert(
                    name.to_owned(),
                    RegisteredTool {
                        definition,
                        host: host.clone(),
                    },
                );
            }
        }
    }
    Ok(tools)
}

fn plugin_error(message: String) -> Failure {
    if message.starts_with("cancelled:") {
        return Failure::cancelled();
    }
    let code = if message.starts_with("plugin_timeout") {
        "plugin_timeout"
    } else {
        "plugin_error"
    };
    Failure::new(code, message)
}

fn run_tool(
    call: &Value,
    registry: &BTreeMap<String, RegisteredTool>,
    ids: &mut BTreeSet<String>,
    cancel: &AtomicBool,
    out: &mut TurnOutput<'_>,
) -> Result<Value, Failure> {
    let id = call["id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .ok_or_else(|| Failure::new("tool_call", "A proposed tool call is missing its ID."))?;
    if !ids.insert(id.to_owned()) {
        return Err(Failure::new(
            "tool_call",
            "A proposed tool call repeats an ID.",
        ));
    }
    let name = call["function"]["name"]
        .as_str()
        .ok_or_else(|| Failure::new("tool_call", "A proposed tool call is missing its name."))?;
    let tool = registry.get(name).ok_or_else(|| {
        Failure::new(
            "tool_unavailable",
            "The model requested a tool that is unavailable for this profile.",
        )
    })?;
    let arguments = call["function"]["arguments"]
        .as_str()
        .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
        .filter(Value::is_object)
        .ok_or_else(|| {
            Failure::new(
                "tool_arguments",
                "The model returned invalid JSON object arguments for a tool.",
            )
        })?;
    out.event("tool.started", json!({"name": name}))?;
    let result = tool
        .host
        .call_read_only_with_cancel(name, arguments, cancel)
        .map_err(plugin_error)?;
    check_cancel(cancel)?;
    out.event("tool.completed", json!({"name": name}))?;
    Ok(json!({"role": "tool", "tool_call_id": id, "content": result.to_string()}))
}
