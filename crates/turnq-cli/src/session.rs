mod actions;
mod tools;

use crate::agent_jobs::AgentJobs;
use crate::agent_plugin::TOOL_NAME as AGENT_TOOL;
use crate::compaction;
use crate::config::StatuslineConfig;
use crate::config::{AdapterSelection, Config, Profile};
use crate::events::TurnOutput;
use crate::extensions;
use crate::images::{self, ImageAttachment};
use crate::provider::{self, Backend, Provider, Request, StreamDelta};
use crate::routing;
use crate::skills;
use crate::tasklist;
use actions::{could_be_control_frame, interaction_instructions, parse_control_frame, ModelAction};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tools::{plugin_error, RegisteredTool};

const MAX_MODEL_STEPS: usize = 4;
const MAX_TOOL_CALLS: usize = 8;
const MAX_PARENT_STEPS: usize = 12;
const MAX_PARENT_CALLS: usize = 16;
const MAX_CODING_STEPS: usize = 40;
const MAX_CODING_CALLS: usize = 80;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum WorkMode {
    Plan,
    Managed,
    #[default]
    Build,
}

impl WorkMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Plan => "Plan",
            Self::Managed => "Managed",
            Self::Build => "Build",
        }
    }
}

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
    pub(crate) vault: crate::vault::Vault,
    worker: bool,
    pub(crate) mode: WorkMode,
    pub(crate) policy: Option<Arc<crate::managed_policy::Policy>>,
    pub(crate) tasklist: tasklist::State,
    pub(crate) tasklist_active: bool,
    pub(crate) agent_jobs: AgentJobs,
    pub(crate) agent_config: Option<Arc<Config>>,
    history: Vec<Vec<Value>>,
    next_turn: u64,
    pub(crate) last_usage: ReportedUsage,
    applied_adapter: Option<routing::Decision>,
    statusline_path: Option<PathBuf>,
    pub(crate) workspace_root: Option<PathBuf>,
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

    pub(crate) fn worker(provider: Provider) -> Self {
        Self {
            provider,
            worker: true,
            ..Self::default()
        }
    }

    pub(crate) fn chat(config_path: &Path) -> Self {
        Self {
            statusline_path: Some(config_path.to_owned()),
            ..Self::new()
        }
    }

    pub(crate) fn workspace_dir(&self) -> io::Result<PathBuf> {
        match &self.workspace_root {
            Some(path) => Ok(path.clone()),
            None => std::env::current_dir(),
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
            limit: effective_selection_context_tokens(selection, selection.profile) as usize,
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
        let projected = self.project(selection.profile)?;
        let profile = projected.as_ref();
        let system = profile
            .system_prompt
            .as_ref()
            .map(|text| json!({"role":"system","content":text}));
        let available = history_budget(selection, profile, &[], system.as_ref(), &[])?;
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
        self.agent_jobs.clear();
        self.vault.clear();
        self.mode = WorkMode::Build;
        self.policy = None;
        self.tasklist = tasklist::State::default();
        self.tasklist_active = false;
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
        let projected = self.project(selection.profile)?;
        let effective;
        let selection = if let Cow::Owned(profile) = &projected {
            effective = Selection {
                name: selection.name,
                backend: selection.backend.clone(),
                profile,
                adapter: selection.adapter.clone(),
                manual_adapter: selection.manual_adapter,
            };
            &effective
        } else {
            selection
        };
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
        let allow_agents = self.has_subagents(profile);
        let allow_tasks = self.has_tasklist(profile);
        let ui = self.interactive_actions(profile, out.can_prompt());
        let mut portable = Vec::new();
        if !profile.tools {
            if allow_agents {
                portable.push(ModelAction::Subagent);
            }
            if allow_tasks {
                portable.push(ModelAction::Tasklist);
            }
            if self.resource_access() {
                portable.push(ModelAction::Resource);
            }
        }
        let mut system_prompt = self.instructions(profile, skill, &portable, cancel)?;
        let workspace_dir = self.workspace_dir().ok();
        let mut routing = profile.lora_routing.as_ref().map(|settings| {
            settings.start(
                &profile.adapters,
                prompt,
                skill,
                workspace_dir.as_deref(),
                selection.manual_adapter,
                selection.adapter.as_ref(),
            )
        });
        let transformed =
            extensions::transform_prompt(profile, prompt, cancel).map_err(plugin_error)?;
        let prompt = transformed.as_deref().unwrap_or(prompt);
        let mut registry = self.discover_effective_tools(profile, &ui, Some(cancel))?;
        let content = images::content(prompt, images)
            .map_err(|error| Failure::new("invalid_prompt", error))?;
        let mut current = vec![json!({"role": "user", "content": content})];
        if !ui.is_empty() {
            let mut augmented = system_prompt.clone().unwrap_or_default();
            if !augmented.is_empty() {
                augmented.push_str("\n\n");
            }
            augmented.push_str(interaction_instructions(profile.tools, &ui));
            if !allow_agents && self.mode != WorkMode::Managed {
                augmented.push_str(" Subagents are unavailable. If asked to delegate, say so.");
            }
            let instruction = json!({"role":"system","content":augmented});
            let input_cost = context_cost(&instruction) + context_cost(&current[0]) + 8;
            let tools_cost: usize = registry
                .values()
                .map(|tool| context_cost(&tool.definition))
                .sum();
            let effective_ctx = effective_selection_context_tokens(selection, profile);
            let max_out = profile.max_output_tokens().min(effective_ctx / 2).max(1);
            if input_cost.saturating_add(tools_cost)
                <= effective_ctx.saturating_sub(max_out) as usize
            {
                system_prompt = Some(augmented);
                if !profile.tools {
                    portable.extend(&ui);
                }
            } else {
                // Optional UI capabilities must not turn a previously valid prompt into a context error.
                for action in &ui {
                    registry.remove(action.name());
                }
            }
        }
        let has_skill_tool = registry
            .get(skills::TOOL_NAME)
            .is_some_and(RegisteredTool::turn_scoped);
        let has_adapter_tool = registry
            .get(routing::TOOL_NAME)
            .is_some_and(RegisteredTool::is_adapter);
        let mut definitions: Vec<_> = registry
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let system = system_prompt.map(|content| json!({"role": "system", "content": content}));
        let mut skill_results: Vec<usize> = Vec::new();
        let mut called = 0;
        let mut ids = BTreeSet::new();
        let mut usage = None;
        let mut compacted_history: Option<Vec<Vec<Value>>> = None;
        let mut clarifications = Vec::new();
        let mut native_continuation = false;

        // Each delegated task may need a spawn and a wait before the parent answers.
        // Coding sessions with built-in repo tools need a larger step budget.
        let (steps, calls) = if let Some(custom) = profile.max_steps {
            (custom, custom.saturating_mul(2))
        } else if profile.coding_tools {
            (MAX_CODING_STEPS, MAX_CODING_CALLS)
        } else if allow_agents || allow_tasks {
            (MAX_PARENT_STEPS, MAX_PARENT_CALLS)
        } else {
            (MAX_MODEL_STEPS, MAX_TOOL_CALLS)
        };
        for step in 0..steps {
            check_cancel(cancel)?;
            if has_adapter_tool && !routing.as_ref().is_some_and(routing::Turn::can_select) {
                definitions
                    .retain(|definition| definition["function"]["name"] != routing::TOOL_NAME);
            }
            let budget =
                history_budget(selection, profile, &current, system.as_ref(), &definitions)?;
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
            let mut possible_frame = !portable.is_empty();
            let completion = {
                let out_cell = std::cell::RefCell::new(&mut *out);
                self.provider.generate_in_profile(
                    selection,
                    self.vault
                        .permitted_for(selection, self.mode, self.policy.as_deref()),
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
                    |status| {
                        let _ = out_cell.borrow_mut().status(status);
                    },
                    |delta| {
                        let mut out = out_cell.borrow_mut();
                        match delta {
                            StreamDelta::Text(delta) => {
                                text.push_str(delta);
                                if possible_frame {
                                    possible_frame = could_be_control_frame(&portable, &text);
                                    if possible_frame {
                                        Ok(())
                                    } else {
                                        out.text(&text)
                                    }
                                } else {
                                    out.text(delta)
                                }
                            }
                            StreamDelta::ReasoningStarted => {
                                out.event("reasoning.started", Value::Null)
                            }
                            StreamDelta::ReasoningDelta(delta) => {
                                out.event("reasoning.delta", json!({"text": delta}))
                            }
                            StreamDelta::ReasoningSummary(delta) => {
                                out.event("reasoning.summary", json!({"text": delta}))
                            }
                        }
                    },
                )?
            };
            check_cancel(cancel)?;
            usage = completion.usage.or(usage);
            if possible_frame {
                if let Some((action, args)) = parse_control_frame(&portable, &text)
                    .filter(|_| completion.tool_calls.is_empty())
                {
                    if step + 1 == steps {
                        return Err(Failure::new(
                            "tool_budget",
                            "This turn reached its tool call limit.",
                        ));
                    }
                    out.event("tool.started", json!({"name":action.name()}))?;
                    let question = if action == ModelAction::Ask {
                        args["question"].as_str().map(str::to_owned)
                    } else {
                        None
                    };
                    let result = self.apply_model_action(action, selection, args, cancel, out)?;
                    if let (Some(question), Some(answer)) = (question, result["answer"].as_str()) {
                        clarifications.push((question, answer.to_owned()));
                    }
                    out.event("tool.completed", json!({"name":action.name()}))?;
                    current.push(json!({"role":"assistant", "content":text}));
                    current.push(json!({"role":"user", "content":format!("{}{result}", action.result_prefix())}));
                    continue;
                }
                if !text.is_empty() {
                    out.text(&text)?;
                }
            }
            if completion.tool_calls.is_empty() {
                if !portable.is_empty() {
                    // Keep the user's prompt and the final reply. Protocol frames
                    // and synthetic result messages exist only inside this turn.
                    current.truncate(1);
                }
                let mut exchanges = Vec::new();
                for (question, answer) in clarifications {
                    current.push(json!({"role":"assistant","content":question}));
                    exchanges.push(std::mem::take(&mut current));
                    current.push(json!({"role":"user","content":answer}));
                }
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
                self.history.extend(exchanges);
                self.history.push(current);
                return Ok((usage, report));
            }

            called += completion.tool_calls.len();
            if step + 1 == steps || called > calls {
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
                current.push(self.run_tool(
                    selection,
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
    fn has_subagents(&self, profile: &Profile) -> bool {
        profile.subagents && !self.worker && self.permits(AGENT_TOOL)
    }

    pub(crate) fn has_tasklist(&self, profile: &Profile) -> bool {
        !self.worker
            && (self.tasklist_active || profile.tasklist)
            && self.permits(tasklist::TOOL_NAME)
    }

    pub(crate) fn permits(&self, tool: &str) -> bool {
        self.mode != WorkMode::Managed || self.policy.as_ref().is_some_and(|p| p.permits_tool(tool))
    }

    fn resource_access(&self) -> bool {
        self.mode == WorkMode::Managed
            && self.permits(ModelAction::Resource.name())
            && self.policy.as_ref().is_some_and(|p| p.has_resources())
    }

    pub(crate) fn project<'a>(&self, profile: &'a Profile) -> Result<Cow<'a, Profile>, Failure> {
        if self.mode != WorkMode::Managed {
            return Ok(Cow::Borrowed(profile));
        }
        let policy = self.policy.as_ref().ok_or_else(|| {
            Failure::new(
                "managed_policy",
                "Load a managed policy before using this mode.",
            )
        })?;
        policy
            .project(profile)
            .map(Cow::Owned)
            .map_err(|error| Failure::new("managed_policy", error))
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

fn effective_selection_context_tokens(selection: &Selection<'_>, profile: &Profile) -> u32 {
    match &selection.backend {
        Backend::Llama {
            model_file,
            context_tokens,
            ..
        } => {
            let model_bytes = model_file.metadata().ok().map(|m| m.len());
            provider::daemon::effective_context_tokens(
                *context_tokens,
                provider::daemon::host_ram_bytes(),
                model_bytes,
            )
        }
        _ => profile.context_tokens(),
    }
}

fn history_budget(
    selection: &Selection<'_>,
    profile: &Profile,
    current: &[Value],
    system: Option<&Value>,
    definitions: &[Value],
) -> Result<usize, Failure> {
    let effective_ctx = effective_selection_context_tokens(selection, profile);
    let max_out = profile.max_output_tokens().min(effective_ctx / 2).max(1);
    let budget = effective_ctx.saturating_sub(max_out) as usize;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_skips_mcp_discovery_and_worker_cannot_edit_parent_state() {
        let profile: Profile = toml::from_str(
            r#"
provider="openai-compatible"
model="test"
tools=true
subagents=true
tasklist=true
[mcp.unreachable]
command="unused-in-plan"
allow_tools={manage="manage"}
"#,
        )
        .unwrap();
        let mut session = Session::chat(Path::new("config.toml"));
        session.mode = WorkMode::Plan;
        let tools = session.discover_tools(&profile, false, None).unwrap();
        assert_eq!(
            tools.keys().map(String::as_str).collect::<Vec<_>>(),
            ["subagent", "tasklist"]
        );
        let mut child = Session::worker(Provider::new());
        child.mode = WorkMode::Plan;
        assert!(child
            .discover_tools(&profile, false, None)
            .unwrap()
            .is_empty());
        assert!(child
            .instructions(&profile, None, &[], &AtomicBool::new(false))
            .unwrap()
            .unwrap()
            .contains("Do not execute the plan"));
        session.tasklist_active = true;
        session.clear_history();
        assert_eq!(session.mode, WorkMode::Build);
        assert!(!session.tasklist_active);
    }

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
