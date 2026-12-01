use crate::config::{AdapterSelection, Config, Profile};
use crate::events::TurnOutput;
use crate::extensions;
use crate::mcp::{self, RegisteredMcpTool};
use crate::plugins::Plugin;
use crate::provider::{self, Backend, Provider, Request, StreamDelta};
use crate::routing;
use crate::skills;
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
    pub manual_adapter: bool,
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
            manual_adapter: false,
        })
    }
}

#[derive(Default)]
pub struct Session {
    pub provider: Provider,
    history: Vec<Vec<Value>>,
    next_turn: u64,
    applied_adapter: Option<routing::Decision>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextUsage {
    pub used: usize,
    pub limit: usize,
    pub is_estimate: bool,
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
            "invalid_prompt" | "configuration" | "plugin_config" | "skill_config"
            | "mcp_config" => 2,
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

    pub fn context_usage(&self, selection: &Selection<'_>, draft: Option<&str>) -> ContextUsage {
        let draft = draft.filter(|text| !text.trim().is_empty());
        let mut used = self
            .history
            .iter()
            .flatten()
            .map(context_cost)
            .fold(0, usize::saturating_add);
        if used != 0 || draft.is_some() {
            if let Some(system) = &selection.profile.system_prompt {
                used =
                    used.saturating_add(context_cost(&json!({"role":"system", "content":system})));
            }
        }
        if let Some(draft) = draft {
            used = used.saturating_add(context_cost(&json!({"role":"user", "content":draft})));
        }
        ContextUsage {
            used,
            limit: selection.profile.context_tokens() as usize,
            is_estimate: true,
        }
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    pub fn applied_adapter(&self) -> Option<&routing::Decision> {
        self.applied_adapter.as_ref()
    }

    pub fn clear_applied_adapter(&mut self) {
        self.applied_adapter = None;
    }

    pub fn generate(
        &mut self,
        selection: &Selection<'_>,
        prompt: &str,
        skill: Option<&str>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Failure> {
        self.clear_applied_adapter();
        out.event("turn.started", Value::Null)?;
        match self.converse(selection, prompt, skill, cancel, out) {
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
        skill: Option<&str>,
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
        let system_prompt = turn_instructions(profile, skill)?;
        let mut routing = profile.lora_routing.as_ref().map(|settings| {
            settings.start(
                &profile.adapters,
                prompt,
                skill,
                selection.manual_adapter,
                selection.adapter.as_ref(),
            )
        });
        let transformed =
            extensions::transform_prompt(profile, prompt, cancel).map_err(plugin_error)?;
        let prompt = transformed.as_deref().unwrap_or(prompt);
        let registry = discover_tools(profile, Some(cancel))?;
        let has_skill_tool = registry
            .get(skills::TOOL_NAME)
            .is_some_and(RegisteredTool::turn_scoped);
        let has_adapter_tool = registry
            .get(routing::TOOL_NAME)
            .is_some_and(|tool| matches!(&tool.host, RegisteredHost::Adapter));
        let mut definitions: Vec<_> = registry
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let system = system_prompt.map(|content| json!({"role": "system", "content": content}));
        let mut current = vec![json!({"role": "user", "content": prompt})];
        let mut skill_results: Vec<usize> = Vec::new();
        let mut called = 0;
        let mut ids = BTreeSet::new();
        let mut usage = None;
        let mut native_history_start = None;

        for step in 0..MAX_MODEL_STEPS {
            check_cancel(cancel)?;
            if has_adapter_tool && !routing.as_ref().is_some_and(routing::Turn::can_select) {
                definitions
                    .retain(|definition| definition["function"]["name"] != routing::TOOL_NAME);
            }
            let (messages, first_turn) = context_messages(
                profile,
                &self.history,
                &current,
                system.as_ref(),
                &definitions,
                native_history_start,
            )?;
            if let Some(decision) = routing.as_mut().and_then(routing::Turn::pending_decision) {
                out.event("adapter.selected", decision.fields())?;
                self.applied_adapter = Some(decision.clone());
            }
            let adapter = routing
                .as_ref()
                .map_or_else(|| selection.adapter.as_ref(), routing::Turn::adapter);
            let mut text = String::new();
            let completion = self.provider.generate(
                &selection.backend,
                &profile.model,
                Request {
                    turn_id: &turn_id,
                    messages: &messages,
                    tools: &definitions,
                    adapter: adapter.map(|adapter| (adapter.alias.as_str(), adapter.scale)),
                    max_tokens: Some(profile.max_output_tokens()),
                    temperature: profile.temperature,
                    seed: profile.seed,
                    include_usage: profile.include_usage,
                    include_reasoning: profile.include_reasoning,
                },
                cancel,
                |delta| match delta {
                    StreamDelta::Text(delta) => {
                        text.push_str(delta);
                        out.text(delta)
                    }
                    StreamDelta::ReasoningStarted => out.event("reasoning.started", Value::Null),
                    StreamDelta::ReasoningDelta(delta) => {
                        out.event("reasoning.delta", json!({"text": delta}))
                    }
                    StreamDelta::ReasoningSummary(delta) => {
                        out.event("reasoning.summary", json!({"text": delta}))
                    }
                },
            )?;
            check_cancel(cancel)?;
            usage = completion.usage.or(usage);
            if completion.tool_calls.is_empty() {
                current.push(json!({"role": "assistant", "content": text}));
                for index in skill_results {
                    current[index]["content"] =
                        json!("These skill instructions applied to that turn.");
                }
                if let Some(routing) = &routing {
                    routing.remove_control_messages(&mut current);
                }
                for message in &mut current {
                    if let Some(fields) = message.as_object_mut() {
                        fields.remove(provider::NATIVE_ASSISTANT);
                    }
                }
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
            let mut assistant = json!({"role": "assistant", "content": if text.is_empty() { Value::Null } else { json!(text) }, "tool_calls": completion.tool_calls});
            if let Some(native_assistant) = completion.native_assistant {
                // Preserve signed or encrypted provider continuation only until this turn ends.
                native_history_start.get_or_insert(first_turn);
                assistant[provider::NATIVE_ASSISTANT] = native_assistant;
            }
            current.push(assistant);
            for call in &completion.tool_calls {
                check_cancel(cancel)?;
                if has_skill_tool && call["function"]["name"].as_str() == Some(skills::TOOL_NAME) {
                    skill_results.push(current.len());
                }
                current.push(run_tool(
                    call,
                    &registry,
                    &mut ids,
                    routing.as_mut(),
                    cancel,
                    out,
                )?);
            }
        }
        unreachable!("every model step ends or continues to a bounded tool call")
    }
}

fn turn_instructions(profile: &Profile, skill: Option<&str>) -> Result<Option<String>, Failure> {
    let Some(name) = skill else {
        return Ok(profile.system_prompt.clone());
    };
    let skill =
        skills::selected(profile, name).map_err(|error| Failure::new("skill_config", error))?;
    let mut system = profile.system_prompt.clone().unwrap_or_default();
    if !system.is_empty() {
        system.push_str("\n\n");
    }
    system.push_str(&format!(
        "The user selected the {name} skill for this turn.\n\n{}",
        skill.instructions
    ));
    Ok(Some(system))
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
    native_history_start: Option<usize>,
) -> Result<(Vec<Value>, usize), Failure> {
    // Models use different tokenizers. Count conservatively by UTF-8 bytes
    // and fixed message overhead, preserving complete turn/tool groups.
    let budget = (profile.context_tokens() - profile.max_output_tokens()) as usize;
    let required = current
        .iter()
        .chain(system)
        .chain(definitions)
        .map(context_cost)
        .fold(8, usize::saturating_add);
    if required > budget {
        return Err(Failure::new("context_limit", "The current prompt, system message or tool data exceed the configured context estimate."));
    }
    let mut remaining = budget - required;
    let mut first_turn = history.len();
    for (index, turn) in history.iter().enumerate().rev() {
        if native_history_start.is_some_and(|first| index < first) {
            break;
        }
        let tokens = turn.iter().map(context_cost).fold(0, usize::saturating_add);
        if tokens > remaining {
            if native_history_start.is_some() {
                return Err(Failure::new(
                    "context_limit",
                    "This tool turn's provider context cannot fit with its original history.",
                ));
            }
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

fn context_cost(value: &Value) -> usize {
    let bytes = if value.get(provider::NATIVE_ASSISTANT).is_some() {
        // The extra field carries opaque wire data, not another transcript message.
        json!({"role":value["role"], "content":value["content"], "tool_calls":value["tool_calls"]})
            .to_string()
            .len()
    } else {
        value.to_string().len()
    };
    bytes.saturating_add(8)
}

pub struct RegisteredTool {
    definition: Value,
    host: RegisteredHost,
}

enum RegisteredHost {
    Native(std::rc::Rc<Plugin>),
    Mcp(RegisteredMcpTool),
    Skill(BTreeMap<String, skills::Skill>),
    Adapter,
}

impl RegisteredTool {
    pub fn plugin_id(&self) -> &str {
        match &self.host {
            RegisteredHost::Native(host) => host.id(),
            RegisteredHost::Mcp(tool) => tool.server_id(),
            RegisteredHost::Skill(_) => "TurnQ skills",
            RegisteredHost::Adapter => "TurnQ LoRA routing",
        }
    }

    fn turn_scoped(&self) -> bool {
        matches!(&self.host, RegisteredHost::Skill(_))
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
                        host: RegisteredHost::Native(host.clone()),
                    },
                );
            }
        }
    }
    for tool in mcp::discover(&profile.mcp, cancel).map_err(mcp_error)? {
        if tools.contains_key(&tool.alias) {
            return Err(Failure::new(
                "mcp_config",
                format!("Multiple tools use the model alias {:?}.", tool.alias),
            ));
        }
        tools.insert(
            tool.alias.clone(),
            RegisteredTool {
                definition: tool.definition.clone(),
                host: RegisteredHost::Mcp(tool),
            },
        );
    }
    let inventory =
        skills::inventory(profile).map_err(|error| Failure::new("skill_config", error))?;
    if let Some(definition) = skills::tool_definition(&inventory) {
        if tools.contains_key(skills::TOOL_NAME) {
            return Err(Failure::new(
                "skill_config",
                "The tool name load_skill is reserved when the profile includes skills.",
            ));
        }
        tools.insert(
            skills::TOOL_NAME.into(),
            RegisteredTool {
                definition,
                host: RegisteredHost::Skill(inventory),
            },
        );
    }
    if let Some(routing) = profile
        .lora_routing
        .as_ref()
        .filter(|routing| routing.model_select)
    {
        if tools.contains_key(routing::TOOL_NAME) {
            return Err(Failure::new(
                "configuration",
                "The tool name select_adapter is reserved when model LoRA routing is enabled.",
            ));
        }
        tools.insert(
            routing::TOOL_NAME.into(),
            RegisteredTool {
                definition: routing.tool_definition(&profile.adapters),
                host: RegisteredHost::Adapter,
            },
        );
    }
    Ok(tools)
}

fn mcp_error(error: mcp::Error) -> Failure {
    Failure::new(error.code, error.message)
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
    routing: Option<&mut routing::Turn<'_>>,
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
    if matches!(&tool.host, RegisteredHost::Adapter)
        && !routing.as_ref().is_some_and(|routing| routing.can_select())
    {
        return Err(Failure::new(
            "tool_unavailable",
            "Model adapter selection is unavailable for this turn.",
        ));
    }
    out.event("tool.started", json!({"name": name}))?;
    let result = match &tool.host {
        RegisteredHost::Native(host) => host
            .call_read_only_with_cancel(name, arguments, cancel)
            .map_err(plugin_error)?,
        RegisteredHost::Mcp(tool) => tool.call(arguments, cancel).map_err(mcp_error)?,
        RegisteredHost::Adapter => routing
            .expect("routing availability checked")
            .select(id, &arguments)
            .map_err(|error| Failure::new("tool_arguments", error))?,
        RegisteredHost::Skill(skills) => {
            let result = skills::tool_call(skills, &arguments)
                .map_err(|error| Failure::new("tool_arguments", error))?;
            if let (Some(routing), Some(skill)) = (routing, arguments["name"].as_str()) {
                routing.skill_loaded(skill);
            }
            result
        }
    };
    check_cancel(cancel)?;
    out.event("tool.completed", json!({"name": name}))?;
    Ok(json!({"role": "tool", "tool_call_id": id, "content": result.to_string()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_meter_uses_profile_capacity_and_counts_only_a_live_conversation() {
        let profile: Profile = toml::from_str(
            r#"provider = "llama.cpp"
model = "fixture"
context_tokens = 4096
max_output_tokens = 256
system_prompt = "Instructions"
"#,
        )
        .unwrap();
        let selection = Selection {
            name: "fixture",
            profile: &profile,
            backend: Backend::LocalEndpoint {
                base_url: "http://127.0.0.1:8080/v1".into(),
            },
            adapter: None,
            manual_adapter: false,
        };
        let mut session = Session::new();
        assert_eq!(
            session.context_usage(&selection, None),
            ContextUsage {
                used: 0,
                limit: 4096,
                is_estimate: true
            },
        );
        let drafting = session.context_usage(&selection, Some("A draft"));
        assert!(drafting.used > 0);
        session
            .history
            .push(vec![json!({"role":"user","content":"A retained prompt"})]);
        assert!(session.context_usage(&selection, Some("A draft")).used > drafting.used);
        session.clear_history();
        assert_eq!(session.context_usage(&selection, Some(" ")).used, 0);
    }
}
