mod tools;
pub(crate) use tools::names as tool_names;

use crate::compaction;
use crate::config::{AdapterSelection, Config, Profile, ProviderKind, Thinking};
use crate::events::TurnOutput;
use crate::provider::{self, Backend, Provider, Request, StreamDelta};
use crate::routing;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const MAX_MODEL_STEPS: usize = 4;
const MAX_TOOL_CALLS: usize = 8;
const MAX_CODING_STEPS: usize = 40;
const MAX_CODING_CALLS: usize = 80;
// Prompt JSON bytes per token, used to size a prompt against the token budget.
// Prose, code and JSON run at 3 to 4 bytes a token. Until the engine reports a
// real count this is a guess: the engine rejects a prompt that is too long, and
// the turn then retries counting every byte as a token.
const DEFAULT_RATIO: f64 = 3.0;
// Share of a measured ratio trusted for the next prompt, whose mix may differ.
const RATIO_SAFETY: f64 = 0.85;
const MAX_RATIO: f64 = 4.0;

pub struct Selection<'a> {
    pub name: &'a str,
    pub profile: &'a Profile,
    pub backend: Backend,
    pub adapter: Option<AdapterSelection>,
    pub manual_adapter: bool,
    pub thinking: Thinking,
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
            thinking: profile.thinking(),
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
    pub(crate) workspace_root: Option<PathBuf>,
    // Working bytes-per-token ratio: measured from the engine's token counts, or
    // 1.0 after the engine rejected a prompt as too long.
    ratio: Option<f64>,
}

/// What the engine reported for the last finished turn.
#[derive(Clone, Copy, Default)]
pub(crate) struct ReportedUsage {
    /// Prompt and reply tokens together: the context the next turn starts from.
    pub total: Option<u64>,
    pub tokens_per_second: Option<f64>,
}

impl ReportedUsage {
    fn from_response(usage: Option<&Value>, tokens_per_second: Option<f64>) -> Self {
        let total = usage.and_then(|usage| {
            usage["total_tokens"].as_u64().or_else(|| {
                usage["prompt_tokens"]
                    .as_u64()?
                    .checked_add(usage["completion_tokens"].as_u64()?)
            })
        });
        Self {
            total,
            tokens_per_second,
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

/// What a finished turn needs to tell the user beyond the reply itself.
#[derive(Debug, Default)]
pub struct TurnReport {
    pub compaction: Option<compaction::Report>,
    pub truncated: bool,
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
            "invalid_prompt" | "configuration" => 2,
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

    /// Start the engine in the background and have it read what every turn of
    /// this profile begins with. Returns the stage to show while it works.
    pub(crate) fn warm_up(
        &mut self,
        selection: &Selection<'_>,
    ) -> Option<Arc<Mutex<Option<String>>>> {
        self.provider.prewarm_async(
            &selection.backend,
            &selection.profile.model,
            opening(selection),
        )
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

    fn ratio(&self) -> f64 {
        self.ratio.unwrap_or(DEFAULT_RATIO)
    }

    /// Bytes of prompt JSON that fit in `tokens`, by the measured ratio.
    fn byte_budget(&self, tokens: usize) -> usize {
        (tokens as f64 * self.ratio()) as usize
    }

    fn estimated_tokens(&self, bytes: usize) -> usize {
        (bytes as f64 / self.ratio()).ceil() as usize
    }

    pub fn context_usage(&self, selection: &Selection<'_>, draft: Option<&str>) -> ContextUsage {
        let limit = effective_context_tokens(selection) as usize;
        let draft = draft.filter(|text| !text.trim().is_empty());
        let draft_cost = draft.map_or(0, |draft| {
            self.estimated_tokens(context_cost(&json!({"role":"user", "content":draft})))
        });
        // The engine's count after the last turn is exact, an estimate covers the rest.
        if let Some(total) = self.last_usage.total.filter(|_| !self.history.is_empty()) {
            return ContextUsage {
                used: (total as usize).saturating_add(draft_cost),
                limit,
                is_estimate: false,
            };
        }
        let mut bytes = self
            .history
            .iter()
            .flatten()
            .map(context_cost)
            .fold(0, usize::saturating_add);
        if bytes != 0 || draft.is_some() {
            if let Some(system) = &selection.profile.system_prompt {
                bytes =
                    bytes.saturating_add(context_cost(&json!({"role":"system", "content":system})));
            }
        }
        ContextUsage {
            used: self.estimated_tokens(bytes).saturating_add(draft_cost),
            limit,
            is_estimate: true,
        }
    }

    pub fn compact(&mut self, selection: &Selection<'_>) -> Result<String, Failure> {
        if self.history.is_empty() {
            return Ok("No conversation history to compact.".into());
        }
        let system = system_message(selection.profile);
        let available = self.history_budget(selection, &[], system.as_ref(), &[])?;
        let before = compaction::history_cost(&self.history);
        let minimum = compaction::summary_overhead() + 16;
        if before <= minimum {
            return Ok("Conversation history is already compact.".into());
        }
        let target = available.min((before.saturating_mul(2) / 3).max(minimum).min(before - 1));
        let reduced = compaction::reduce(&self.history, target)?;
        let report = compaction::Report::between(&self.history, &reduced, self.ratio());
        self.history = reduced;
        self.last_usage = ReportedUsage::default();
        Ok(report.notice(false))
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
        self.last_usage = ReportedUsage::default();
    }

    /// Token counts and the measured ratio belong to one model's tokenizer.
    pub fn model_changed(&mut self) {
        self.last_usage = ReportedUsage::default();
        self.ratio = None;
        self.applied_adapter = None;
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
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<TurnReport, Failure> {
        self.clear_applied_adapter();
        out.event("turn.started", Value::Null)?;
        match self.converse(selection, prompt, cancel, out) {
            Ok(turn) => {
                if let Some(report) = &turn.report.compaction {
                    out.event("context.compacted", json!(report))?;
                }
                self.last_usage =
                    ReportedUsage::from_response(turn.usage.as_ref(), turn.tokens_per_second);
                let mut fields = json!({});
                if let Some(usage) = turn.usage {
                    fields["usage"] = usage;
                }
                if let Some(speed) = turn.tokens_per_second {
                    fields["tokens_per_second"] = json!(speed);
                }
                if turn.report.truncated {
                    fields["truncated"] = json!(true);
                }
                out.event("turn.completed", fields)?;
                Ok(turn.report)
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
    ) -> Result<Turn, Failure> {
        if prompt.trim().is_empty() {
            return Err(Failure::new(
                "invalid_prompt",
                "Enter a prompt with some text.",
            ));
        }
        check_cancel(cancel)?;
        let profile = selection.profile;
        let workspace_dir = self.workspace_dir().ok();
        let mut routing = profile.lora_routing.as_ref().map(|settings| {
            settings.start(
                &profile.adapters,
                prompt,
                workspace_dir.as_deref(),
                selection.manual_adapter,
                selection.adapter.as_ref(),
            )
        });
        let registry = tools::discover(profile)?;
        let has_adapter_tool = registry.contains_key(routing::TOOL_NAME);
        let mut definitions: Vec<_> = registry
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let system = system_message(profile);
        let mut current = vec![json!({"role": "user", "content": prompt})];
        let mut called = 0;
        let mut ids = BTreeSet::new();
        let mut usage = None;
        let mut tokens_per_second = None;
        let mut compacted_history: Option<Vec<Vec<Value>>> = None;
        let mut retried_overflow = false;
        // llama-server always reports usage, which keeps the context meter exact.
        let include_usage = profile.include_usage || profile.provider == ProviderKind::Llama;
        // KERN and Qwen templates render earlier replies with their reasoning. Sending
        // it back keeps the model's plan across tool calls and keeps the prompt an
        // exact extension of what the engine has cached.
        let carries_reasoning = profile.provider == ProviderKind::Llama;
        let shows_reasoning = profile.should_include_reasoning();

        let (steps, calls) = if let Some(custom) = profile.max_steps {
            (custom, custom.saturating_mul(2))
        } else if profile.coding_tools {
            (MAX_CODING_STEPS, MAX_CODING_CALLS)
        } else {
            (MAX_MODEL_STEPS, MAX_TOOL_CALLS)
        };
        let mut step = 0;
        while step < steps {
            check_cancel(cancel)?;
            if has_adapter_tool && !routing.as_ref().is_some_and(routing::Turn::can_select) {
                definitions
                    .retain(|definition| definition["function"]["name"] != routing::TOOL_NAME);
            }
            let budget = self.history_budget(selection, &current, system.as_ref(), &definitions)?;
            let history = compacted_history.as_deref().unwrap_or(&self.history);
            if compaction::history_cost(history) > budget {
                // Leave room for a tool reply or a follow-up before compacting again.
                let target = (budget - budget / 4)
                    .max(compaction::summary_overhead() + 32)
                    .min(budget);
                compacted_history = Some(compaction::reduce(history, target)?);
            }
            let history = compacted_history.as_deref().unwrap_or(&self.history);
            let messages: Vec<_> = system
                .iter()
                .chain(history.iter().flatten())
                .chain(&current)
                .cloned()
                .map(|mut message| {
                    if !carries_reasoning {
                        if let Some(fields) = message.as_object_mut() {
                            fields.remove("reasoning_content");
                        }
                    }
                    message
                })
                .collect();
            if let Some(decision) = routing.as_mut().and_then(routing::Turn::pending_decision) {
                out.event("adapter.selected", decision.fields())?;
                self.applied_adapter = Some(decision.clone());
            }
            let adapter = routing
                .as_ref()
                .map_or_else(|| selection.adapter.as_ref(), routing::Turn::adapter);
            let sent_bytes: usize = messages.iter().chain(&definitions).map(context_cost).sum();
            let mut text = String::new();
            let mut reasoning = String::new();
            let result = {
                let out_cell = std::cell::RefCell::new(&mut *out);
                self.provider.generate_with_status(
                    &selection.backend,
                    &profile.model,
                    Request {
                        messages: &messages,
                        tools: &definitions,
                        adapter: adapter.map(|adapter| (adapter.alias.as_str(), adapter.scale)),
                        max_tokens: Some(profile.max_output_tokens()),
                        temperature: profile.temperature,
                        seed: profile.seed,
                        include_usage,
                        include_reasoning: carries_reasoning || shows_reasoning,
                        thinking: selection.thinking,
                    },
                    cancel,
                    Some(&mut |status: &str| {
                        let _ = out_cell.borrow_mut().status(status);
                    }),
                    |delta| {
                        let mut out = out_cell.borrow_mut();
                        match delta {
                            StreamDelta::Text(delta) => {
                                text.push_str(delta);
                                out.text(delta)
                            }
                            StreamDelta::ReasoningDelta(delta) => {
                                reasoning.push_str(delta);
                                if shows_reasoning {
                                    out.event("reasoning.delta", json!({"text": delta}))
                                } else {
                                    Ok(())
                                }
                            }
                            StreamDelta::ToolCallProgress(name) => {
                                out.status(&format!("Calling {name}"))
                            }
                        }
                    },
                )
            };
            let completion = match result {
                Ok(completion) => completion,
                // The estimate was too generous. Count every byte as a token and retry once.
                Err(error)
                    if error.code == "context_limit"
                        && !retried_overflow
                        && text.is_empty()
                        && self.ratio() > 1.0 =>
                {
                    retried_overflow = true;
                    self.ratio = Some(1.0);
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            check_cancel(cancel)?;
            if let Some(prompt_tokens) = completion
                .usage
                .as_ref()
                .and_then(|usage| usage["prompt_tokens"].as_u64())
                .filter(|tokens| *tokens >= 256)
            {
                let measured = sent_bytes as f64 / prompt_tokens as f64;
                self.ratio = Some((measured * RATIO_SAFETY).clamp(1.0, MAX_RATIO));
            }
            usage = completion.usage.or(usage);
            tokens_per_second = completion.tokens_per_second.or(tokens_per_second);
            let mut reply = json!({"role": "assistant", "content": text});
            if !reasoning.is_empty() {
                reply["reasoning_content"] = json!(reasoning);
            }
            if completion.tool_calls.is_empty() {
                current.push(reply);
                if let Some(routing) = &routing {
                    routing.remove_control_messages(&mut current);
                }
                let compaction = compacted_history.map(|history| {
                    let report = compaction::Report::between(&self.history, &history, self.ratio());
                    self.history = history;
                    report
                });
                self.history.push(current);
                return Ok(Turn {
                    usage,
                    tokens_per_second,
                    report: TurnReport {
                        compaction,
                        truncated: completion.truncated,
                    },
                });
            }

            called += completion.tool_calls.len();
            if step + 1 == steps || called > calls {
                return Err(Failure::new(
                    "tool_budget",
                    "This turn reached its model step or tool call limit.",
                ));
            }
            if reply["content"] == "" {
                reply["content"] = Value::Null;
            }
            reply["tool_calls"] = json!(completion.tool_calls);
            current.push(reply);
            for call in &completion.tool_calls {
                check_cancel(cancel)?;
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
            step += 1;
        }
        unreachable!("every model step ends or continues to a bounded tool call")
    }

    fn history_budget(
        &self,
        selection: &Selection<'_>,
        current: &[Value],
        system: Option<&Value>,
        definitions: &[Value],
    ) -> Result<usize, Failure> {
        let context = effective_context_tokens(selection);
        let max_out = selection
            .profile
            .max_output_tokens()
            .min(context / 2)
            .max(1);
        let budget = self.byte_budget(context.saturating_sub(max_out) as usize);
        let required = current
            .iter()
            .chain(system)
            .chain(definitions)
            .map(context_cost)
            .fold(8, usize::saturating_add);
        if required > budget {
            return Err(Failure::new("context_limit", "The current prompt, system message or tool data exceed the model context. Shorten the prompt, start over with /new, or raise context_tokens."));
        }
        Ok(budget - required)
    }
}

struct Turn {
    usage: Option<Value>,
    tokens_per_second: Option<f64>,
    report: TurnReport,
}

/// The system message and tools a turn starts with, when they are known before
/// the prompt. LoRA routing picks the adapter and its tool from the prompt.
fn opening(selection: &Selection<'_>) -> Option<provider::Opening> {
    let profile = selection.profile;
    if profile.lora_routing.is_some() {
        return None;
    }
    let tools: Vec<_> = tools::discover(profile)
        .ok()?
        .values()
        .map(|tool| tool.definition.clone())
        .collect();
    let system = system_message(profile);
    if system.is_none() && tools.is_empty() {
        return None;
    }
    Some(provider::Opening {
        messages: system
            .into_iter()
            .chain([json!({"role": "user", "content": "Hi"})])
            .collect(),
        tools,
        adapter: selection
            .adapter
            .as_ref()
            .map(|adapter| (adapter.alias.clone(), adapter.scale)),
        thinking: selection.thinking,
    })
}

fn system_message(profile: &Profile) -> Option<Value> {
    profile
        .system_prompt
        .as_ref()
        .map(|text| json!({"role": "system", "content": text}))
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), Failure> {
    if cancel.load(Ordering::Relaxed) {
        return Err(Failure::cancelled());
    }
    Ok(())
}

pub(crate) fn effective_context_tokens(selection: &Selection<'_>) -> u32 {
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
        _ => selection.profile.context_tokens(),
    }
}

/// Bytes a message occupies in the request. Compared with a token budget through
/// the session's measured bytes-per-token ratio.
pub(crate) fn context_cost(value: &Value) -> usize {
    value.to_string().len().saturating_add(8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::OutputMode;

    fn selection(profile: &Profile) -> Selection<'_> {
        Selection {
            name: "fixture",
            profile,
            backend: Backend::Demo,
            adapter: None,
            manual_adapter: false,
            thinking: Thinking::Auto,
        }
    }

    #[test]
    fn only_a_committed_compaction_emits_estimates() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=243\nmax_output_tokens=64",
        )
        .unwrap();
        let selection = selection(&profile);
        let mut session = Session::new();
        let history = vec![
            vec![
                json!({"role":"user","content":"first question ".repeat(12)}),
                json!({"role":"assistant","content":"first answer ".repeat(12)}),
            ],
            vec![
                json!({"role":"user","content":"second question ".repeat(8)}),
                json!({"role":"assistant","content":"second answer ".repeat(8)}),
            ],
        ];
        session.history = history.clone();
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let report = session
            .generate(
                &selection,
                "What color?",
                &cancel,
                &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
            )
            .unwrap();
        assert!(report.compaction.is_some());
        let events: Vec<Value> = serde_json::Deserializer::from_slice(&log)
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let event = &events[events.len() - 2];
        assert_eq!(event["type"], "context.compacted");
        let tokens = |history| (compaction::history_cost(history) as f64 / DEFAULT_RATIO).round();
        assert_eq!(event["before_estimated_tokens"], tokens(&history));
        assert_eq!(
            event["after_estimated_tokens"],
            tokens(&session.history[..session.history.len() - 1])
        );
        assert_eq!(events.last().unwrap()["type"], "turn.completed");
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
            backend: Backend::LocalEndpoint {
                base_url: "http://127.0.0.1:8080/v1".into(),
                api_key_env: None,
            },
            ..selection(&profile)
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

    #[test]
    fn measured_token_ratio_widens_the_budget_and_engine_counts_drive_the_meter() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=8192\nmax_output_tokens=1024",
        )
        .unwrap();
        let selection = selection(&profile);
        let mut session = Session::new();
        let unmeasured = session.history_budget(&selection, &[], None, &[]).unwrap();
        assert_eq!(unmeasured, (8192 - 1024) * 3 - 8);

        session.ratio = Some(1.0);
        let strict = session.history_budget(&selection, &[], None, &[]).unwrap();
        assert_eq!(strict, 8192 - 1024 - 8);

        session.ratio = Some(3.5);
        let measured = session.history_budget(&selection, &[], None, &[]).unwrap();
        assert_eq!(measured, (8192 - 1024) * 7 / 2 - 8);

        session
            .history
            .push(vec![json!({"role":"user","content":"hello"})]);
        session.last_usage = ReportedUsage {
            total: Some(1500),
            ..ReportedUsage::default()
        };
        assert_eq!(
            session.context_usage(&selection, None),
            ContextUsage {
                used: 1500,
                limit: 8192,
                is_estimate: false
            },
        );
        session.model_changed();
        assert!(session.context_usage(&selection, None).is_estimate);
    }
}
