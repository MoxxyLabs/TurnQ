use crate::compaction;
use crate::config::StatuslineConfig;
use crate::config::{AdapterSelection, Config, Profile};
use crate::events::TurnOutput;
use crate::extensions;
use crate::images::{self, ImageAttachment};
use crate::mcp::{self, RegisteredMcpTool};
use crate::plugins::Plugin;
use crate::provider::{self, Backend, Provider, Request, StreamDelta};
use crate::routing;
use crate::skills;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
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
    pub(crate) last_usage: ReportedUsage,
    applied_adapter: Option<routing::Decision>,
    statusline_path: Option<PathBuf>,
    pub(crate) updated_statusline: Option<StatuslineConfig>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ReportedUsage {
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub total: Option<u64>,
}

impl ReportedUsage {
    fn from_response(usage: Option<&Value>) -> Self {
        let Some(usage) = usage else {
            return Self::default();
        };
        let input = usage["prompt_tokens"]
            .as_u64()
            .or_else(|| usage["input_tokens"].as_u64());
        let output = usage["completion_tokens"]
            .as_u64()
            .or_else(|| usage["output_tokens"].as_u64());
        let total = usage["total_tokens"]
            .as_u64()
            .or_else(|| input?.checked_add(output?));
        Self {
            input,
            output,
            total,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextUsage {
    pub used: usize,
    pub limit: usize,
    pub is_estimate: bool,
}

impl ContextUsage {
    pub(crate) fn percent(&self) -> usize {
        self.rounded(100)
    }

    pub(crate) fn rounded(&self, steps: usize) -> usize {
        let capacity = self.limit.max(1) as u128;
        ((steps as u128 * self.used.min(self.limit) as u128 + capacity / 2) / capacity) as usize
    }
}

#[derive(Debug)]
pub struct Failure {
    pub code: &'static str,
    pub message: String,
    retry_after: Option<String>,
}

impl Failure {
    pub(crate) fn new(code: &'static str, message: impl Into<String>) -> Self {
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

    pub(crate) fn chat(config_path: &Path) -> Self {
        Self {
            statusline_path: Some(config_path.to_owned()),
            ..Self::new()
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

    pub fn compact(
        &mut self,
        selection: &Selection<'_>,
        cancel: &AtomicBool,
    ) -> Result<String, Failure> {
        if self.history.is_empty() {
            return Ok("No conversation history to compact.".into());
        }
        let profile = selection.profile;
        let system = profile
            .system_prompt
            .as_ref()
            .map(|text| json!({"role":"system","content":text}));
        let available = history_budget(profile, &[], system.as_ref(), &[])?;
        let before = compaction::history_cost(&self.history);
        let minimum = compaction::summary_overhead() + 16;
        if before <= minimum {
            return Ok("Conversation history is already compact.".into());
        }
        let target = available.min((before.saturating_mul(2) / 3).max(minimum).min(before - 1));
        let reduced = compaction::reduce(profile, &self.history, target, cancel)?;
        let report = compaction::Report::between(&self.history, &reduced);
        self.history = reduced;
        Ok(report.notice(false))
    }

    pub(crate) fn retained_turns(&self) -> &[Vec<Value>] {
        &self.history
    }

    pub(crate) fn restore_history(&mut self, history: Vec<Vec<Value>>) {
        self.clear_history();
        self.clear_applied_adapter();
        self.history = history;
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
        self.last_usage = ReportedUsage::default();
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
        self.generate_with_images(selection, prompt, &[], skill, cancel, out)
            .map(|_| ())
    }

    pub fn generate_with_images(
        &mut self,
        selection: &Selection<'_>,
        prompt: &str,
        images: &[ImageAttachment],
        skill: Option<&str>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<compaction::Report>, Failure> {
        self.clear_applied_adapter();
        out.event("turn.started", Value::Null)?;
        match self.converse(selection, prompt, images, skill, cancel, out) {
            Ok((usage, compaction)) => {
                if let Some(report) = &compaction {
                    out.event("context.compacted", json!(report))?;
                }
                self.last_usage = ReportedUsage::from_response(usage.as_ref());
                let fields = usage.map_or(Value::Null, |usage| json!({"usage": usage}));
                out.event("turn.completed", fields)?;
                Ok(compaction)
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
        images: &[ImageAttachment],
        skill: Option<&str>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(Option<Value>, Option<compaction::Report>), Failure> {
        if prompt.trim().is_empty() {
            return Err(Failure::new(
                "invalid_prompt",
                "Enter a prompt with some text.",
            ));
        }
        check_cancel(cancel)?;
        let profile = selection.profile;
        if !images.is_empty() && !profile.accepts_images() {
            return Err(unsupported_images(profile));
        }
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
        let registry = discover_tools(profile, self.statusline_path.as_deref(), Some(cancel))?;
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
        let content = images::content(prompt, images)
            .map_err(|error| Failure::new("invalid_prompt", error))?;
        let mut current = vec![json!({"role": "user", "content": content})];
        let mut skill_results: Vec<usize> = Vec::new();
        let mut called = 0;
        let mut ids = BTreeSet::new();
        let mut usage = None;
        let mut compacted_history: Option<Vec<Vec<Value>>> = None;
        let mut native_continuation = false;

        for step in 0..MAX_MODEL_STEPS {
            check_cancel(cancel)?;
            if has_adapter_tool && !routing.as_ref().is_some_and(routing::Turn::can_select) {
                definitions
                    .retain(|definition| definition["function"]["name"] != routing::TOOL_NAME);
            }
            let budget = history_budget(profile, &current, system.as_ref(), &definitions)?;
            let history = compacted_history.as_deref().unwrap_or(&self.history);
            if compaction::history_cost(history) > budget {
                // Signed provider continuation must see the same history on every tool step.
                if native_continuation {
                    return Err(Failure::new(
                        "context_limit",
                        "This tool turn's provider context cannot fit with its original history.",
                    ));
                }
                // Leave room for a tool reply or a follow-up before compacting again.
                let target = (budget - budget / 4)
                    .max(compaction::summary_overhead() + 32)
                    .min(budget);
                compacted_history = Some(compaction::reduce(profile, history, target, cancel)?);
            }
            let history = compacted_history.as_deref().unwrap_or(&self.history);
            let messages: Vec<_> = system
                .iter()
                .chain(history.iter().flatten())
                .chain(&current)
                .cloned()
                .collect();
            if let Some(decision) = routing.as_mut().and_then(routing::Turn::pending_decision) {
                out.event("adapter.selected", decision.fields())?;
                self.applied_adapter = Some(decision.clone());
            }
            let adapter = routing
                .as_ref()
                .map_or_else(|| selection.adapter.as_ref(), routing::Turn::adapter);
            if !profile.accepts_images() && messages.iter().any(images::has_images) {
                return Err(unsupported_images(profile));
            }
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
                let report = compacted_history.map(|history| {
                    let report = compaction::Report::between(&self.history, &history);
                    self.history = history;
                    report
                });
                self.history.push(current);
                return Ok((usage, report));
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
                native_continuation = true;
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
                    &mut self.updated_statusline,
                    cancel,
                    out,
                )?);
            }
        }
        unreachable!("every model step ends or continues to a bounded tool call")
    }
}

fn unsupported_images(profile: &Profile) -> Failure {
    Failure::new("images_unsupported", format!("Model {} in this profile does not support image input. Choose an image-capable profile or start a text-only conversation with /new.", profile.model))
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

fn history_budget(
    profile: &Profile,
    current: &[Value],
    system: Option<&Value>,
    definitions: &[Value],
) -> Result<usize, Failure> {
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
    Ok(budget - required)
}

pub(crate) fn context_cost(value: &Value) -> usize {
    if images::has_images(value) {
        return value["content"]
            .as_array()
            .expect("checked above")
            .iter()
            .fold(32, |cost: usize, part| {
                cost.saturating_add(if part["type"] == "image_url" {
                    images::ESTIMATED_IMAGE_TOKENS
                } else {
                    part.to_string().len()
                })
            });
    }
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
    Statusline(PathBuf),
    Adapter,
}

impl RegisteredTool {
    pub fn plugin_id(&self) -> &str {
        match &self.host {
            RegisteredHost::Native(host) => host.id(),
            RegisteredHost::Mcp(tool) => tool.server_id(),
            RegisteredHost::Skill(_) => "TurnQ skills",
            RegisteredHost::Statusline(_) => "TurnQ statusline",
            RegisteredHost::Adapter => "TurnQ LoRA routing",
        }
    }

    fn turn_scoped(&self) -> bool {
        matches!(&self.host, RegisteredHost::Skill(_))
    }
}

pub fn discover_tools(
    profile: &Profile,
    statusline_path: Option<&Path>,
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
    if let Some(path) = statusline_path {
        if tools.contains_key(crate::statusline::TOOL) {
            return Err(Failure::new(
                "configuration",
                "The tool name configure_statusline is reserved in chat.",
            ));
        }
        tools.insert(
            crate::statusline::TOOL.into(),
            RegisteredTool {
                definition: crate::statusline::definition(),
                host: RegisteredHost::Statusline(path.to_owned()),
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
    updated_statusline: &mut Option<StatuslineConfig>,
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
        RegisteredHost::Statusline(path) => {
            let edit = serde_json::from_value(arguments).map_err(|_| {
                Failure::new(
                    "tool_arguments",
                    "Invalid statusline operation or segments.",
                )
            })?;
            let (prefs, notice) = crate::statusline::save(path, edit)
                .map_err(|error| Failure::new("configuration", error))?;
            let result = json!({"message":notice, "segments":prefs.segments});
            *updated_statusline = Some(prefs);
            result
        }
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
    fn only_a_committed_compaction_emits_estimates_and_removed_image_count() {
        use crate::events::OutputMode;
        let mut profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=600\nmax_output_tokens=64",
        )
        .unwrap();
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/compactor/compactor.toml");
        profile.compaction_plugin = Some(fixture.clone());
        let mut selection = Selection {
            name: "fixture",
            profile: &profile,
            backend: Backend::Plugin {
                manifest: fixture.with_file_name("missing.toml"),
            },
            adapter: None,
            manual_adapter: false,
        };
        let mut session = Session::new();
        let history = vec![vec![
            json!({"role":"user","content":[{"type":"text","text":"follow up"},{"type":"image_url","image_url":{"url":"data:image/png;base64,private"}}]}),
            json!({"role":"assistant","content":"An image of a bridge."}),
        ]];
        session.history = history.clone();
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let generate = |session: &mut Session, selection: &Selection<'_>, log: &mut Vec<u8>| {
            session.generate_with_images(
                selection,
                "What color?",
                &[],
                None,
                &cancel,
                &mut TurnOutput::new(log, OutputMode::Jsonl, 1),
            )
        };
        assert!(generate(&mut session, &selection, &mut log).is_err());
        assert_eq!(session.history, history);
        assert!(String::from_utf8_lossy(&log).contains("turn.failed"));
        assert!(!String::from_utf8_lossy(&log).contains("context.compacted"));
        selection.backend = Backend::Demo;
        log.clear();
        let report = generate(&mut session, &selection, &mut log)
            .unwrap()
            .unwrap();
        assert!(report
            .notice(true)
            .contains("Removed 1 image from model context"));
        let events: Vec<Value> = serde_json::Deserializer::from_slice(&log)
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let event = &events[events.len() - 2];
        assert_eq!(event["type"], "context.compacted");
        assert_eq!(
            event["before_estimated_tokens"],
            compaction::history_cost(&history)
        );
        assert_eq!(
            event["after_estimated_tokens"],
            compaction::history_cost(&session.history[..session.history.len() - 1])
        );
        assert_eq!(event["images_removed"], 1);
        assert_eq!(events.last().unwrap()["type"], "turn.completed");
        assert!(!String::from_utf8_lossy(&log).contains("base64"));
    }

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
