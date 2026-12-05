mod tools;
pub(crate) use tools::names as tool_names;

use crate::compaction;
use crate::config::{AdapterSelection, Config, Profile, ProviderKind, Thinking};
use crate::events::TurnOutput;
use crate::provider::{self, Backend, Provider, Request, StreamDelta};
use crate::routing;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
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
// A reported count that puts more bytes than this in a token left part of the
// prompt out, as a server that counts only what it did not have cached does.
const MAX_COUNTED_RATIO: f64 = 8.0;
// Bytes per token assumed for messages the engine has not read yet. Lock files
// and hex run this dense while prose runs near four, and a pasted file or a
// tool result need not look like the conversation before it.
const UNREAD_RATIO: f64 = 2.2;
// Share of the context window a compaction leaves in use. Rewriting the start
// of the prompt makes the engine read all of it again, so compaction is rare
// and deep.
const COMPACT_TO: usize = 4;
// Tokens a summary may take: a sixteenth of the window, within these bounds.
const SUMMARY_TOKENS: (usize, usize) = (64, 768);
// Below this many words a summary is not worth asking the model for.
const MIN_SUMMARY_WORDS: usize = 40;
const DROPPED_RESULT: &str =
    "[Result removed to free context. Call the tool again if you need it.]";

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
    // Valid while the messages it covers are sent unchanged.
    anchor: Option<Anchor>,
    // A compaction the user has not been told about yet.
    compacted: Option<compaction::Report>,
}

/// The engine's own count for the first messages of the conversation.
#[derive(Clone, Copy)]
struct Anchor {
    /// Messages of the history and the running turn that the count covers.
    messages: usize,
    /// Their tokens, together with the system message and the tools.
    tokens: usize,
}

/// Token budgets for the next request.
#[derive(Clone, Copy)]
struct Window {
    context: usize,
    /// The most a prompt may take, which leaves room for the reply.
    limit: usize,
    /// What a compaction brings the prompt down to.
    target: usize,
    summary: usize,
}

impl Window {
    fn of(selection: &Selection<'_>) -> Self {
        let context = effective_context_tokens(selection) as usize;
        let max_out = (selection.profile.max_output_tokens() as usize)
            .min(context / 2)
            .max(1);
        let limit = context.saturating_sub(max_out);
        Self {
            context,
            limit,
            target: (context / COMPACT_TO).min(limit),
            summary: (context / 16).clamp(SUMMARY_TOKENS.0, SUMMARY_TOKENS.1),
        }
    }
}

/// What the engine reported for the last finished turn.
#[derive(Clone, Copy, Default)]
pub(crate) struct ReportedUsage {
    /// Prompt and reply tokens together: the context the next turn starts from.
    pub total: Option<u64>,
    pub tokens_per_second: Option<f64>,
    pub timings: Option<provider::Timings>,
}

impl ReportedUsage {
    fn from_response(
        usage: Option<&Value>,
        tokens_per_second: Option<f64>,
        timings: Option<provider::Timings>,
    ) -> Self {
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
            timings,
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

    /// A compaction stays in place when its turn fails, so the caller reports it then too.
    pub fn take_compaction(&mut self) -> Option<compaction::Report> {
        self.compacted.take()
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

    /// Tokens of a request with these messages: the engine's count for the
    /// part it has counted and an estimate for the rest. `fixed` is the cost
    /// of the system message and the tools.
    fn prompt_tokens(&self, fixed: usize, history: &[Vec<Value>], current: &[Value]) -> usize {
        self.estimate(self.anchor, UNREAD_RATIO, fixed, history, current)
    }

    /// `dense` is the bytes a token taken for what the engine has not read:
    /// `UNREAD_RATIO` to compact by, `MAX_RATIO` to refuse a prompt by, and one
    /// to know that a prompt fits whatever it holds.
    fn estimate(
        &self,
        anchor: Option<Anchor>,
        dense: f64,
        fixed: usize,
        history: &[Vec<Value>],
        current: &[Value],
    ) -> usize {
        // The engine has read the turn up to its own last reply. What came
        // after is new to it.
        let read = history.iter().map(Vec::len).sum::<usize>()
            + current
                .iter()
                .rposition(|message| message["role"] == "assistant")
                .map_or(0, |last| last + 1);
        let counted = anchor.map_or(0, |anchor| anchor.messages);
        let (mut known, mut unread) = (0_usize, 0_usize);
        let messages = history.iter().flatten().chain(current);
        for (index, message) in messages.enumerate().skip(counted) {
            let part = if index < read {
                &mut known
            } else {
                &mut unread
            };
            *part = part.saturating_add(context_cost(message));
        }
        let unread = (unread as f64 / self.ratio().min(dense)).ceil() as usize;
        let known = match anchor {
            Some(anchor) => anchor.tokens.saturating_add(self.estimated_tokens(known)),
            None => self.estimated_tokens(known.saturating_add(fixed)),
        };
        known.saturating_add(unread)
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

    pub fn compact(
        &mut self,
        selection: &Selection<'_>,
        cancel: &AtomicBool,
    ) -> Result<String, Failure> {
        const COMPACT: &str = "Conversation history is already compact.";
        if self.history.is_empty() {
            return Ok("No conversation history to compact.".into());
        }
        if !compaction::can_reduce(&self.history) {
            return Ok(COMPACT.into());
        }
        let system = system_message(selection.profile);
        let definitions: Vec<_> = tools::discover(selection.profile)?
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let adapter = self
            .applied_adapter
            .as_ref()
            .and_then(|decision| decision.adapter.clone())
            .or_else(|| selection.adapter.clone());
        let fixed = fixed_cost(system.as_ref(), &definitions);
        let before = self.prompt_tokens(fixed, &self.history, &[]);
        let mut window = Window::of(selection);
        // Asked for by hand, a compaction at least halves the conversation.
        window.target = window.target.min(before / 2);
        let reduced = self.reduce_history(
            selection,
            system.as_ref(),
            &definitions,
            adapter.as_ref(),
            self.estimated_tokens(fixed),
            window,
            cancel,
        )?;
        if compaction::history_cost(&reduced) >= compaction::history_cost(&self.history) {
            return Ok(COMPACT.into());
        }
        self.history = reduced;
        self.anchor = None;
        self.last_usage = ReportedUsage::default();
        let after = self.prompt_tokens(fixed, &self.history, &[]);
        Ok(compaction::Report::new(before, after).notice(false))
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
        self.last_usage = ReportedUsage::default();
        self.anchor = None;
    }

    /// Token counts and the measured ratio belong to one model's tokenizer.
    pub fn model_changed(&mut self) {
        self.last_usage = ReportedUsage::default();
        self.ratio = None;
        self.anchor = None;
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
                self.last_usage = ReportedUsage::from_response(
                    turn.usage.as_ref(),
                    turn.tokens_per_second,
                    turn.timings,
                );
                let mut fields = json!({});
                if let Some(usage) = turn.usage {
                    fields["usage"] = usage;
                }
                if let Some(speed) = turn.tokens_per_second {
                    fields["tokens_per_second"] = json!(speed);
                }
                if let Some(t) = turn.timings {
                    let mut obj = serde_json::Map::new();
                    if let Some(v) = t.cache_n {
                        obj.insert("cache_n".into(), json!(v));
                    }
                    if let Some(v) = t.prompt_n {
                        obj.insert("prompt_n".into(), json!(v));
                    }
                    if let Some(v) = t.prompt_ms {
                        obj.insert("prompt_ms".into(), json!(v));
                    }
                    if let Some(v) = t.predicted_n {
                        obj.insert("predicted_n".into(), json!(v));
                    }
                    if let Some(v) = t.predicted_per_second {
                        obj.insert("predicted_per_second".into(), json!(v));
                    }
                    if !obj.is_empty() {
                        fields["timings"] = Value::Object(obj);
                    }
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
        let definitions: Vec<_> = registry
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let system = system_message(profile);
        let mut current = vec![json!({"role": "user", "content": prompt})];
        let outcome = self.steps(
            selection,
            &mut routing,
            &registry,
            definitions,
            system.as_ref(),
            &mut current,
            cancel,
            out,
        );
        if let Some(routing) = &routing {
            let cost = |messages: &[Value]| messages.iter().map(context_cost).sum::<usize>();
            let before = cost(&current);
            routing.remove_control_messages(&mut current);
            if cost(&current) != before {
                self.anchor = None;
            }
        }
        match outcome {
            Ok(turn) => {
                self.history.push(current);
                Ok(turn)
            }
            Err(error) => {
                self.keep_interrupted(current, &error);
                Err(error)
            }
        }
    }

    /// Run the model and its tools until it answers. `current` is the turn so
    /// far and ends with the reply.
    #[allow(clippy::too_many_arguments)]
    fn steps(
        &mut self,
        selection: &Selection<'_>,
        routing: &mut Option<routing::Turn<'_>>,
        registry: &BTreeMap<String, tools::RegisteredTool>,
        mut definitions: Vec<Value>,
        system: Option<&Value>,
        current: &mut Vec<Value>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Turn, Failure> {
        let profile = selection.profile;
        let has_adapter_tool = registry.contains_key(routing::TOOL_NAME);
        let mut called = 0;
        let mut ids = BTreeSet::new();
        let mut usage = None;
        let mut tokens_per_second = None;
        let mut timings = None;
        let mut overflows = 0;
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
            if let Some(decision) = routing.as_mut().and_then(routing::Turn::pending_decision) {
                out.event("adapter.selected", decision.fields())?;
                self.applied_adapter = Some(decision.clone());
            }
            let adapter = routing
                .as_ref()
                .map_or_else(|| selection.adapter.as_ref(), routing::Turn::adapter);
            let compacted = self.fit(
                selection,
                system,
                &definitions,
                adapter,
                current,
                cancel,
                out,
            )?;
            self.compacted = compacted.or(self.compacted);
            let messages: Vec<_> = system
                .into_iter()
                .chain(self.history.iter().flatten())
                .chain(current.iter())
                .map(|message| outgoing(message, carries_reasoning))
                .collect();
            let sent_messages = messages.len() - usize::from(system.is_some());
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
                        // The engine reads the compacted conversation from the start.
                        let status = if compacted.is_some() {
                            "Reading the compacted conversation"
                        } else {
                            status
                        };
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
                // The estimate was too generous. The engine's count of the prompt
                // it turned down settles it. Without one, or when that was not
                // enough, count every byte as a token.
                Err(error) if error.code == "context_limit" && overflows < 2 && text.is_empty() => {
                    let counted = error.prompt_tokens.filter(|_| overflows == 0);
                    overflows = if counted.is_some() { 1 } else { 2 };
                    match counted {
                        Some(tokens) => {
                            let tokens = tokens.max(1) as usize;
                            self.anchor = Some(Anchor {
                                messages: sent_messages,
                                tokens,
                            });
                            let measured = sent_bytes as f64 / tokens as f64;
                            self.ratio = Some((measured * RATIO_SAFETY).clamp(1.0, MAX_RATIO));
                        }
                        None if self.ratio() > 1.0 => {
                            self.anchor = None;
                            self.ratio = Some(1.0);
                        }
                        None => return Err(error.into()),
                    }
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
            let counted = completion.usage.as_ref().and_then(|usage| {
                let prompt = usage["prompt_tokens"].as_u64()?;
                let whole = sent_bytes as f64 <= prompt as f64 * MAX_COUNTED_RATIO;
                prompt
                    .checked_add(usage["completion_tokens"].as_u64()?)
                    .filter(|_| whole)
            });
            if let Some(tokens) = counted {
                self.anchor = Some(Anchor {
                    messages: sent_messages + 1,
                    tokens: tokens as usize,
                });
            }
            usage = completion.usage.or(usage);
            tokens_per_second = completion.tokens_per_second.or(tokens_per_second);
            timings = completion.timings.or(timings);
            let mut reply = json!({"role": "assistant", "content": text});
            if !reasoning.is_empty() {
                reply["reasoning_content"] = json!(reasoning);
            }
            if completion.tool_calls.is_empty() {
                current.push(reply);
                return Ok(Turn {
                    usage,
                    tokens_per_second,
                    timings,
                    report: TurnReport {
                        compaction: self.compacted.take(),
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
                    registry,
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

    /// Make the next request fit the context. Old tool results of the running
    /// turn go first, which costs nothing. Earlier turns are summarized when
    /// that leaves too little room.
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        adapter: Option<&AdapterSelection>,
        current: &mut [Value],
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<compaction::Report>, Failure> {
        let window = Window::of(selection);
        let fixed = fixed_cost(system, definitions);
        let mut before = self.prompt_tokens(fixed, &self.history, current);
        // No text takes less than a byte a token, so what fits at that rate
        // needs no count. Anything else the engine counts when it can.
        if self.estimate(self.anchor, 1.0, fixed, &self.history, current) <= window.limit {
            return Ok(None);
        }
        let counted =
            self.engine_count(selection, system, definitions, true, current, cancel, out)?;
        let exact = counted.is_some();
        match counted {
            Some(tokens) if tokens <= window.limit => return Ok(None),
            Some(tokens) => before = tokens,
            None if before <= window.limit => return Ok(None),
            None => {}
        }
        let mut now = before;
        let mut dropped = false;
        // The model has not answered the newest results yet, so they stay.
        let newest = current
            .iter()
            .rposition(|message| message["role"] == "assistant")
            .unwrap_or(0);
        for index in 0..newest {
            if now <= window.target {
                break;
            }
            let message = &mut current[index];
            let large = message["content"]
                .as_str()
                .is_some_and(|text| text.len() > DROPPED_RESULT.len());
            if message["role"] == "tool" && large {
                message["content"] = json!(DROPPED_RESULT);
                self.anchor = None;
                dropped = true;
                now = self.prompt_tokens(fixed, &self.history, current);
            }
        }
        if exact && dropped {
            let counted =
                self.engine_count(selection, system, definitions, true, current, cancel, out)?;
            now = counted.unwrap_or(now);
        }
        let overhead = self.estimated_tokens(compaction::summary_overhead());
        let counted = if exact {
            self.engine_count(selection, system, definitions, false, current, cancel, out)?
        } else {
            None
        };
        let kept = counted.unwrap_or_else(|| {
            Some(self.estimate(None, UNREAD_RATIO, fixed, &[], current))
                .filter(|kept| kept + overhead <= window.limit)
                .unwrap_or_else(|| self.estimate(None, MAX_RATIO, fixed, &[], current))
        });
        // Dropping results that freed less than half of the way to the target
        // would come back within a few steps. A lone summary shrinks only when
        // nothing else makes the request fit, and never on the cautious
        // estimate alone: that would repeat on every step of the turn.
        let worthwhile =
            now > (window.limit + window.target) / 2 && compaction::can_reduce(&self.history);
        let over = |session: &Self, now: usize| {
            now > window.limit
                && (exact
                    || session.estimate(
                        session.anchor,
                        MAX_RATIO,
                        fixed,
                        &session.history,
                        current,
                    ) > window.limit)
        };
        let last_resort = !self.history.is_empty() && over(self, now);
        if (worthwhile || last_resort) && kept + overhead <= window.limit {
            out.status("Compacting the conversation")?;
            let reduced = self.reduce_history(
                selection,
                system,
                definitions,
                adapter,
                kept,
                window,
                cancel,
            );
            match reduced {
                Ok(reduced) => {
                    if compaction::history_cost(&reduced) < compaction::history_cost(&self.history)
                    {
                        self.history = reduced;
                        self.anchor = None;
                        let counted = if exact {
                            self.engine_count(
                                selection,
                                system,
                                definitions,
                                true,
                                current,
                                cancel,
                                out,
                            )?
                        } else {
                            None
                        };
                        now = counted
                            .unwrap_or_else(|| self.prompt_tokens(fixed, &self.history, current));
                    }
                }
                // The request fits as it is, so the turn goes on without a summary.
                Err(error) if now <= window.limit && error.code != "cancelled" => {}
                Err(error) => return Err(error),
            }
        }
        // Past the limit only by the cautious estimate, the engine decides: it
        // turns down what does not fit and names the count.
        if exact && now > window.limit {
            // When the turn alone does not fit, no compaction would help.
            let (what, tokens) = if kept > window.limit {
                ("message", kept)
            } else {
                ("conversation", now)
            };
            return Err(Failure::new(
                "context_limit",
                format!(
                    "The {what} takes {tokens} tokens and the reply needs room for {}, more than the context of {} tokens. Shorten the message, start over with /new, or raise context_tokens.",
                    window.context - window.limit,
                    window.context
                ),
            ));
        }
        if over(self, now) {
            return Err(Failure::new("context_limit", "The current prompt, system message or tool data exceed the model context. Shorten the prompt, start over with /new, or raise context_tokens."));
        }
        if now >= before {
            return Ok(None);
        }
        let report = compaction::Report::new(before, now);
        out.event("context.compacted", json!(report))?;
        Ok(Some(report))
    }

    /// The engine's own count for a request with these messages, `None` when
    /// it cannot count. It is not an anchor: the turn may yet be dropped.
    #[allow(clippy::too_many_arguments)]
    fn engine_count(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        with_history: bool,
        current: &[Value],
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<usize>, Failure> {
        let profile = selection.profile;
        let carries_reasoning = profile.provider == ProviderKind::Llama;
        let history = if with_history { &self.history[..] } else { &[] };
        let messages: Vec<_> = system
            .into_iter()
            .chain(history.iter().flatten())
            .chain(current)
            .map(|message| outgoing(message, carries_reasoning))
            .collect();
        self.provider
            .count_tokens(
                &selection.backend,
                &profile.model,
                Request {
                    messages: &messages,
                    tools: definitions,
                    adapter: None,
                    max_tokens: Some(profile.max_output_tokens()),
                    temperature: profile.temperature,
                    seed: profile.seed,
                    include_usage: false,
                    include_reasoning: false,
                    thinking: selection.thinking,
                },
                cancel,
                Some(&mut |status: &str| {
                    let _ = out.status(status);
                }),
            )
            .map_err(Failure::from)
    }

    /// The earlier turns with their oldest part replaced by a summary. `kept`
    /// is the tokens everything else in the request takes.
    #[allow(clippy::too_many_arguments)]
    fn reduce_history(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        adapter: Option<&AdapterSelection>,
        kept: usize,
        window: Window,
        cancel: &AtomicBool,
    ) -> Result<Vec<Vec<Value>>, Failure> {
        let room = self.byte_budget(window.limit.saturating_sub(kept));
        let aim = self.byte_budget(window.target.saturating_sub(kept));
        let plan = compaction::plan(&self.history, aim, room, self.byte_budget(window.summary))?;
        let written = self.model_summary(
            selection,
            system,
            definitions,
            adapter,
            &plan,
            window.context,
            cancel,
        )?;
        let summary = match written {
            Some(summary) => summary,
            None => compaction::digest(&self.history[..plan.split], plan.summary)?,
        };
        Ok(compaction::replace(&self.history, plan.split, &summary))
    }

    /// Ask the model to summarize the turns a compaction removes. `None` when
    /// it cannot be asked or returns nothing usable.
    #[allow(clippy::too_many_arguments)]
    fn model_summary(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        adapter: Option<&AdapterSelection>,
        plan: &compaction::Plan,
        context: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<String>, Failure> {
        let words = plan.summary / 8;
        if matches!(selection.backend, Backend::Demo) || words < MIN_SUMMARY_WORDS {
            return Ok(None);
        }
        let profile = selection.profile;
        let ask = compaction::request(words);
        let covered = &self.history[..plan.split];
        let reply = self.estimated_tokens(plan.summary);
        let fixed = fixed_cost(system, definitions);
        // The engine's count may reach past the turns this request carries, so
        // their bytes bound it too.
        let bytes = covered
            .iter()
            .flatten()
            .chain([&ask])
            .map(context_cost)
            .fold(fixed, usize::saturating_add);
        let prompt = self
            .prompt_tokens(fixed, covered, std::slice::from_ref(&ask))
            .min(self.estimated_tokens(bytes));
        if prompt + reply > context {
            return Ok(None);
        }
        // The request starts exactly as the turn's own requests do, so the
        // engine reads only the question.
        let carries_reasoning = profile.provider == ProviderKind::Llama;
        let messages: Vec<_> = system
            .into_iter()
            .chain(covered.iter().flatten())
            .chain([&ask])
            .map(|message| outgoing(message, carries_reasoning))
            .collect();
        let thinking = selection.thinking.quiet();
        let max_tokens = if thinking == Thinking::Off {
            reply as u32
        } else {
            profile.max_output_tokens()
        };
        let mut text = String::new();
        let result = self.provider.generate_with_status(
            &selection.backend,
            &profile.model,
            Request {
                messages: &messages,
                tools: definitions,
                adapter: adapter.map(|adapter| (adapter.alias.as_str(), adapter.scale)),
                max_tokens: Some(max_tokens),
                temperature: profile.temperature,
                seed: profile.seed,
                include_usage: false,
                include_reasoning: false,
                thinking,
            },
            cancel,
            None,
            |delta| {
                if let StreamDelta::Text(delta) = delta {
                    text.push_str(delta);
                }
                Ok(())
            },
        );
        match result {
            Ok(completion) if completion.tool_calls.is_empty() && !text.trim().is_empty() => {
                Ok(Some(compaction::squeeze(text.trim(), plan.summary)))
            }
            Err(error) if error.code == "cancelled" => Err(error.into()),
            _ => Ok(None),
        }
    }

    /// Keep what an unfinished turn did, so the model knows which tools ran.
    fn keep_interrupted(&mut self, mut current: Vec<Value>, error: &Failure) {
        // A call the model wrote badly cannot be answered.
        if error.code == "tool_call" {
            if let Some(index) = current
                .iter()
                .rposition(|message| message["tool_calls"].is_array())
            {
                current.truncate(index);
            }
        }
        if current.len() < 2 {
            return;
        }
        let answered: BTreeSet<_> = current
            .iter()
            .filter_map(|message| message["tool_call_id"].as_str())
            .collect();
        let unanswered: Vec<_> = current
            .iter()
            .filter_map(|message| message["tool_calls"].as_array())
            .flatten()
            .filter_map(|call| call["id"].as_str())
            .filter(|id| !answered.contains(id))
            .map(|id| {
                let content = json!({"error": "Not run. The turn was interrupted."}).to_string();
                json!({"role": "tool", "tool_call_id": id, "content": content})
            })
            .collect();
        current.extend(unanswered);
        current.push(json!({
            "role": "assistant",
            "content": format!("[Turn interrupted. {}]", error.message),
        }));
        self.history.push(current);
        self.last_usage.total = None;
    }
}

struct Turn {
    usage: Option<Value>,
    tokens_per_second: Option<f64>,
    timings: Option<provider::Timings>,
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

/// Bytes of what every request of a turn starts with.
fn fixed_cost(system: Option<&Value>, definitions: &[Value]) -> usize {
    system
        .into_iter()
        .chain(definitions)
        .map(context_cost)
        .fold(8, usize::saturating_add)
}

/// A message as the engine gets it.
fn outgoing(message: &Value, carries_reasoning: bool) -> Value {
    let mut message = message.clone();
    if !carries_reasoning {
        if let Some(fields) = message.as_object_mut() {
            fields.remove("reasoning_content");
        }
    }
    message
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
    fn a_compaction_is_reported_with_estimates_before_the_reply() {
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
        let prompt = [json!({"role":"user","content":"What color?"})];
        let before = session.prompt_tokens(8, &history, &prompt);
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
        let kinds: Vec<_> = events.iter().map(|event| &event["type"]).collect();
        assert_eq!(
            kinds[..3],
            ["turn.started", "context.compacted", "text.delta"]
        );
        assert_eq!(events[1]["before_estimated_tokens"], before);
        let compacted = &session.history[..session.history.len() - 1];
        assert_eq!(
            events[1]["after_estimated_tokens"],
            session.prompt_tokens(8, compacted, &prompt)
        );
        assert!(
            before > 243 - 64 && events[1]["after_estimated_tokens"].as_u64() <= Some(243 - 64)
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
    fn the_engines_count_covers_what_it_has_seen_and_the_ratio_the_rest() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=8192\nmax_output_tokens=1024",
        )
        .unwrap();
        let selection = selection(&profile);
        let mut session = Session::new();
        let seen = vec![vec![
            json!({"role":"user","content":"x".repeat(300)}),
            json!({"role":"assistant","content":"y".repeat(300)}),
        ]];
        let next = [json!({"role":"user","content":"z".repeat(300)})];
        // The message the engine has not read counts as dense text.
        let later = context_cost(&next[0]);
        let unread = (later as f64 / UNREAD_RATIO).ceil() as usize;
        let read = compaction::history_cost(&seen) + 8;
        assert_eq!(
            session.prompt_tokens(8, &seen, &next),
            read.div_ceil(3) + unread
        );

        session.anchor = Some(Anchor {
            messages: 2,
            tokens: 1500,
        });
        assert_eq!(session.prompt_tokens(8, &seen, &next), 1500 + unread);
        session.ratio = Some(1.0);
        assert_eq!(session.prompt_tokens(8, &seen, &next), 1500 + later);
        session.anchor = None;
        assert_eq!(session.prompt_tokens(8, &seen, &next), read + later);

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
        session.anchor = Some(Anchor {
            messages: 1,
            tokens: 1500,
        });
        session.model_changed();
        assert!(session.context_usage(&selection, None).is_estimate);
        assert!(session.anchor.is_none());
    }

    fn step(id: &str, result: &str) -> [Value; 2] {
        [
            json!({"role":"assistant","content":null,"tool_calls":[{"id":id,"type":"function","function":{"name":"read_file","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":id,"content":result}),
        ]
    }

    #[test]
    fn old_tool_results_of_the_running_turn_make_room_and_the_newest_stay() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=4000\nmax_output_tokens=1000",
        )
        .unwrap();
        let selection = selection(&profile);
        let mut session = Session::new();
        let earlier = vec![vec![
            json!({"role":"user","content":"Remember the port 7013."}),
            json!({"role":"assistant","content":"Noted."}),
        ]];
        session.history = earlier.clone();
        let result = "r".repeat(3000);
        let mut current = vec![json!({"role":"user","content":"Read the files."})];
        for id in ["a", "b", "c"] {
            current.extend(step(id, &result));
        }
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let mut out = TurnOutput::new(&mut log, OutputMode::Jsonl, 1);
        let before = session.prompt_tokens(8, &earlier, &current);
        assert!(before > 3000);
        let report = session
            .fit(&selection, None, &[], None, &mut current, &cancel, &mut out)
            .unwrap();
        assert!(report.is_some());
        assert_eq!(current[2]["content"], DROPPED_RESULT);
        assert_eq!(current[4]["content"], DROPPED_RESULT);
        assert_eq!(current[6]["content"], result);
        assert_eq!(session.history, earlier);
        assert!(session.prompt_tokens(8, &earlier, &current) <= 2000);
        // Nothing is left to drop, so a second look changes nothing.
        let settled = current.clone();
        let again = session.fit(&selection, None, &[], None, &mut current, &cancel, &mut out);
        assert!(again.unwrap().is_none());
        assert_eq!(current, settled);
    }

    #[test]
    fn the_engines_count_decides_when_earlier_turns_are_summarized() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=4000\nmax_output_tokens=1000",
        )
        .unwrap();
        let selection = selection(&profile);
        let mut session = Session::new();
        let turn = |n: usize| {
            vec![
                json!({"role":"user","content":format!("question {n} {}", "x".repeat(700))}),
                json!({"role":"assistant","content":format!("answer {n} {}", "y".repeat(700))}),
            ]
        };
        session.history = (0..6).map(turn).collect();
        let mut current = vec![json!({"role":"user","content":"And now?"})];
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let mut out = TurnOutput::new(&mut log, OutputMode::Jsonl, 1);
        // By bytes the request looks 3000 tokens long. The engine counted 2400.
        session.anchor = Some(Anchor {
            messages: 12,
            tokens: 2400,
        });
        let fits = session.fit(&selection, None, &[], None, &mut current, &cancel, &mut out);
        assert!(fits.unwrap().is_none());
        assert_eq!(session.history.len(), 6);

        session.anchor = Some(Anchor {
            messages: 12,
            tokens: 3100,
        });
        let report = session
            .fit(&selection, None, &[], None, &mut current, &cancel, &mut out)
            .unwrap();
        assert!(report.is_some() && session.anchor.is_none());
        let summary = session.history[0][0]["content"].as_str().unwrap();
        assert!(summary.starts_with("Earlier conversation:\n") && summary.contains("question 0"));
        assert_eq!(session.history.last(), Some(&turn(5)));
        assert!(session.prompt_tokens(8, &session.history, &current) <= 1000);
    }

    #[test]
    fn an_interrupted_turn_stays_with_every_tool_call_answered() {
        let mut session = Session::new();
        let mut current = vec![json!({"role":"user","content":"Fix it."})];
        current.extend(step("a", "done"));
        current.push(json!({"role":"assistant","content":null,"tool_calls":[
            {"id":"b","type":"function","function":{"name":"edit_file","arguments":"{}"}},
            {"id":"c","type":"function","function":{"name":"read_file","arguments":"{}"}},
        ]}));
        current.push(json!({"role":"tool","tool_call_id":"b","content":"edited"}));
        session.last_usage.total = Some(900);
        session.keep_interrupted(current.clone(), &Failure::cancelled());
        let kept = &session.history[0];
        assert_eq!(kept[..5], current[..]);
        assert_eq!(kept[5]["tool_call_id"], "c");
        assert!(kept[5]["content"].as_str().unwrap().contains("Not run"));
        assert_eq!(
            kept[6],
            json!({"role":"assistant","content":"[Turn interrupted. Generation cancelled.]"})
        );
        assert_eq!(kept.len(), 7);
        assert!(session.last_usage.total.is_none());

        // A call the model wrote badly goes, the work before it stays.
        let broken = Failure::new("tool_call", "A proposed tool call is missing its ID.");
        session.keep_interrupted(current, &broken);
        assert_eq!(session.history[1].len(), 4);
        assert_eq!(session.history[1][2]["tool_call_id"], "a");

        // A turn that only asked leaves nothing behind.
        session.keep_interrupted(
            vec![json!({"role":"user","content":"Hi"})],
            &Failure::cancelled(),
        );
        assert_eq!(session.history.len(), 2);
    }
}
