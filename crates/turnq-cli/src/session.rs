mod environment;
mod instructions;
mod tool_loop;
mod tools;

use crate::compaction;
use crate::completion_check;
use crate::config::{AdapterSelection, Config, Profile, Thinking};
use crate::events::TurnOutput;
use crate::paths::PathExt;
use crate::provider::{self, Backend, Provider, Request, StreamDelta};
use crate::routing;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
const DROPPED_RESULT_PREFIX: &str = "[Result trimmed to free context";
const DROPPED_WRITE_CONTENT: &str = "[Content trimmed to free context; file was already written.]";
const DROPPED_EDIT_TEXT: &str = "[Diff text trimmed to free context; edit was already applied.]";
const COMPACTION_STATE_HEADER: &str = "\n\n## Compaction State (verified before compaction)\n";
const KEEP_RECENT_STEPS: usize = 3;
const KEEP_RECENT_TURNS: usize = 2;
const LARGE_TOOL_ARGS_BYTES: usize = 512;
const MAX_LOOP_STEERS: usize = 3;

/// What the rewind of a persistent goal left for its driver to show and send.
pub(crate) struct GoalRewound {
    pub notice: String,
    pub prompt: String,
    /// The turns that stayed, for the screen, when the conversation was cut back.
    pub shown: Option<Vec<Vec<Value>>>,
}

#[derive(Clone, Copy, Debug)]
struct FitOutcome {
    report: compaction::Report,
    summarized: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttemptBudget {
    pub max_steps: Option<usize>,
    pub max_generated_tokens: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FileReadState {
    OutlineOnly,
    SourceRead,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttemptStats {
    pub model_steps: usize,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub tool_calls: usize,
    pub termination_reason: Option<String>,
    pub compaction_events: u32,
    pub mask_events: u32,
    pub summary_events: u32,
    pub overflow_retries: u32,
    pub fresh_prefill_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub prefill_ms: Option<f64>,
    pub outline_reads: u32,
    pub symbol_reads: u32,
    pub range_reads: u32,
    pub unresolved_symbols: u32,
    pub guard_steers: u32,
}

pub struct Selection<'a> {
    pub name: &'a str,
    pub profile: &'a Profile,
    pub backend: Backend,
    /// The patch cartridge the backend runs in place of the base model file.
    pub cartridge: Option<String>,
    pub adapter: Option<AdapterSelection>,
    pub manual_adapter: bool,
    pub disabled_adapters: BTreeSet<String>,
    pub thinking: Thinking,
    pub context_tokens_override: Option<u32>,
    pub computer_control_override: Option<bool>,
    pub foundry_override: Option<bool>,
    pub foundry_indexes_override: Option<Vec<String>>,
    pub doc_packs_override: Option<crate::foundry_packs::DocPacksMode>,
    pub nav_policy_override: Option<crate::code_nav::ReadPolicy>,
    pub attempt_budget: Option<AttemptBudget>,
}

impl<'a> Selection<'a> {
    pub fn new(config: &'a Config, name: &'a str) -> Result<Self, String> {
        let profile = config
            .profiles
            .get(name)
            .ok_or_else(|| format!("Unknown profile {name:?}."))?;
        let backend = config.backend(profile)?;
        let model_file = backend.managed_model_file();
        let thinking = profile.effective_thinking_for(name, model_file);
        let cartridge = config.cartridge_of(&backend).map(str::to_owned);
        Ok(Self {
            name,
            profile,
            backend,
            cartridge,
            adapter: None,
            manual_adapter: false,
            disabled_adapters: BTreeSet::new(),
            thinking,
            context_tokens_override: None,
            computer_control_override: None,
            foundry_override: None,
            foundry_indexes_override: None,
            doc_packs_override: None,
            nav_policy_override: None,
            attempt_budget: None,
        })
    }

    /// The model as the status shows it, with the mounted cartridge.
    pub(crate) fn model_label(&self) -> String {
        match &self.cartridge {
            Some(cartridge) => format!("{} + cartridge {cartridge}", self.profile.model),
            None => self.profile.model.clone(),
        }
    }

    pub(crate) fn effective_nav_policy(&self) -> crate::code_nav::ReadPolicy {
        self.nav_policy_override
            .unwrap_or_else(|| self.profile.effective_nav_policy())
    }

    pub(crate) fn computer_control_enabled(&self) -> bool {
        self.computer_control_override
            .unwrap_or(self.profile.computer_control)
    }

    pub(crate) fn foundry_enabled(&self) -> bool {
        self.foundry_override.unwrap_or(self.profile.foundry)
            && crate::foundry::session_entitlement_check().is_ok()
    }

    pub(crate) fn active_foundry_indexes(
        &self,
        workspace: Option<&std::path::Path>,
    ) -> Vec<String> {
        if !self.foundry_enabled() {
            return Vec::new();
        }
        let configured = self
            .foundry_indexes_override
            .as_deref()
            .unwrap_or(&self.profile.foundry_indexes);
        let fallback = PathBuf::from(".");
        let dir = workspace.unwrap_or(fallback.as_path());
        crate::foundry::resolve_active_indexes(dir, configured)
    }

    pub(crate) fn active_doc_packs(&self, workspace: Option<&std::path::Path>) -> Vec<String> {
        let mode = self
            .doc_packs_override
            .clone()
            .unwrap_or_else(|| self.profile.effective_doc_packs());
        if mode == crate::foundry_packs::DocPacksMode::Off {
            return Vec::new();
        }
        let fallback = PathBuf::from(".");
        let dir = workspace.unwrap_or(fallback.as_path());
        crate::foundry_packs::resolve_active_packs(dir, &mode)
    }

    pub(crate) fn all_active_foundry_sources(
        &self,
        workspace: Option<&std::path::Path>,
    ) -> Vec<String> {
        let mut sources = self.active_foundry_indexes(workspace);
        for pack in self.active_doc_packs(workspace) {
            if !sources.contains(&pack) {
                sources.push(pack);
            }
        }
        sources
    }

    pub fn set_context_tokens(&mut self, tokens: u32) -> Result<(), String> {
        if tokens < crate::config::MIN_CONTEXT_TOKENS {
            return Err(format!(
                "Context size must be at least {} tokens.",
                crate::config::MIN_CONTEXT_TOKENS
            ));
        }
        self.context_tokens_override = Some(tokens);
        if let Some(context_tokens) = self.backend.managed_context_tokens_mut() {
            *context_tokens = tokens;
        }
        Ok(())
    }

    pub fn configured_context_tokens(&self) -> u32 {
        self.context_tokens_override
            .unwrap_or_else(|| self.profile.context_tokens())
    }

    pub(crate) fn effective_max_output_tokens(&self) -> u32 {
        let limit = effective_context_tokens(self);
        if self.thinking == Thinking::XHigh {
            // Give xhigh enough step headroom for its 8192 reasoning budget plus the reply/tool call.
            return self
                .profile
                .effective_max_output_tokens()
                .max(crate::config::HARD_MAX_STEP_OUTPUT_TOKENS_XHIGH)
                .min(limit / 2)
                .max(1);
        }
        let base = self.profile.effective_max_output_tokens();
        if base >= limit {
            (limit / 2).max(1)
        } else {
            base
        }
    }

    pub(crate) fn supports_vision(&self) -> bool {
        self.backend.supports_vision()
    }

    pub(crate) fn configured_vision(&self) -> bool {
        self.backend.configured_vision()
    }

    pub(crate) fn enabled_adapters(&self) -> Vec<String> {
        self.profile
            .adapters
            .iter()
            .filter(|alias| !self.disabled_adapters.contains(*alias))
            .cloned()
            .collect()
    }

    pub(crate) fn effective_temperature(&self) -> Option<f64> {
        let model_file = self.backend.managed_model_file();
        self.profile
            .effective_temperature_for(self.name, model_file)
    }

    pub(crate) fn effective_presence_penalty(&self) -> Option<f64> {
        let model_file = self.backend.managed_model_file();
        self.profile
            .effective_presence_penalty_for(self.name, model_file)
    }

    pub(crate) fn effective_dry_multiplier(&self) -> Option<f64> {
        let model_file = self.backend.managed_model_file();
        self.profile
            .effective_dry_multiplier_for(self.name, model_file)
    }

    pub(crate) fn effective_escape_control_tags(&self) -> bool {
        let model_file = self.backend.managed_model_file();
        self.profile
            .effective_escape_control_tags_for(self.name, model_file)
    }

    pub(crate) fn model_family(&self) -> crate::hardware::ModelFamily {
        let model_file = self.backend.managed_model_file();
        self.profile.model_family_for(self.name, model_file)
    }

    pub(crate) fn effective_preserve_thinking(&self) -> Option<bool> {
        let model_file = self.backend.managed_model_file();
        self.profile
            .effective_preserve_thinking_for(self.name, model_file)
    }

    fn reasoning_carry(&self) -> ReasoningCarry {
        if self.effective_preserve_thinking() == Some(true) {
            ReasoningCarry::AllTurns
        } else if self.profile.provider.is_local_managed() {
            ReasoningCarry::CurrentTurn
        } else {
            ReasoningCarry::None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReasoningCarry {
    None,
    CurrentTurn,
    AllTurns,
}

impl ReasoningCarry {
    fn keeps_current(self) -> bool {
        self != Self::None
    }

    fn keeps_history(self) -> bool {
        self == Self::AllTurns
    }
}

#[derive(Default)]
pub struct Session {
    pub provider: Provider,
    history: Vec<Vec<Value>>,
    next_turn: u64,
    pub(crate) last_usage: ReportedUsage,
    pub(crate) last_attempt_stats: AttemptStats,
    pub(crate) last_attempt_messages: Vec<Value>,
    pub(crate) last_review_messages: Vec<Value>,
    applied_adapter: Option<routing::Decision>,
    pub(crate) workspace_root: Option<PathBuf>,
    project_instructions: Option<(PathBuf, Option<instructions::ProjectInstructions>)>,
    environment_preamble: Option<environment::EnvironmentPreamble>,
    checks: completion_check::Tracker,
    // Working bytes-per-token ratio: measured from the engine's token counts, or
    // 1.0 after the engine rejected a prompt as too long.
    ratio: Option<f64>,
    // Valid while the messages it covers are sent unchanged.
    anchor: Option<Anchor>,
    // A compaction the user has not been told about yet.
    compacted: Option<compaction::Report>,
    pub(crate) mcp: crate::mcp::Mcp,
    /// When true (e.g. batch `--candidates` or `eval` runs), only explicitly read-only
    /// MCP tools are permitted; mutating/write MCP tools are hard-blocked regardless of
    /// `approval = "auto"` or YOLO/Goal auto-approval.
    pub(crate) mcp_read_only: bool,
    pub(crate) computer: crate::computer_control::ComputerState,
    pub(crate) yolo_mode: bool,
    /// A single unattended run gets two more tries after a loop guard would end the turn.
    pub(crate) soft_loop: bool,
    pub(crate) goal: Option<crate::goal::ActiveGoal>,
    pub(crate) memory: crate::memory::ChatMemory,
    memory_nudged: bool,
    pub(crate) tasks: std::sync::Arc<crate::bg_tasks::TaskManager>,
    pub(crate) scratch: crate::scratch::Scratchpad,
    pub(crate) todo: std::sync::Arc<crate::todo::TodoStore>,
    pub(crate) queue: std::sync::Arc<crate::queue::MessageQueue>,
    pub(crate) workspace_index: std::sync::Arc<crate::workspace_index::WorkspaceIndexHandle>,
    pub(crate) rewind: crate::rewind::Timeline,
    pub(super) step_journal: crate::rewind::StepJournal,
    pub(super) nav_cache: crate::code_nav::NavCache,
    pub(super) nav_read_states: BTreeMap<PathBuf, FileReadState>,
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
        let max_out = (selection.effective_max_output_tokens() as usize)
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

    pub(crate) fn soft_loop_run_default() -> bool {
        std::env::var_os("TURNQ_SOFT_LOOP").is_none_or(|value| value != "0")
    }

    /// Start the engine in the background and have it read what every turn of
    /// this profile begins with. Returns the stage to show while it works.
    pub(crate) fn warm_up(
        &mut self,
        selection: &Selection<'_>,
    ) -> Option<Arc<Mutex<Option<String>>>> {
        let profile = selection.profile.clone();
        let adapter = selection.adapter.clone();
        let thinking = selection.thinking;
        let preserve_thinking = selection.effective_preserve_thinking();
        let model_family = selection.model_family();
        let computer_control = selection.computer_control_enabled();
        let vision_enabled = selection.configured_vision();
        let nav_policy = selection.effective_nav_policy();
        let workspace = self.workspace_dir().ok();
        let foundry_indexes = selection.all_active_foundry_sources(workspace.as_deref());
        let mcp = self.mcp.clone();
        let project = self.project_instructions().cloned();
        let escape_control_tags = selection.effective_escape_control_tags();
        let env_preamble = profile
            .environment_preamble_enabled()
            .then(|| self.environment_preamble().clone());
        self.provider.prewarm_async(
            &selection.backend,
            &selection.profile.model,
            move |cancel| {
                opening(
                    &profile,
                    env_preamble.as_ref(),
                    project.as_ref(),
                    adapter.as_ref(),
                    thinking,
                    preserve_thinking,
                    model_family,
                    computer_control,
                    vision_enabled,
                    nav_policy,
                    &foundry_indexes,
                    escape_control_tags,
                    &mcp,
                    cancel,
                )
            },
        )
    }

    pub(crate) fn workspace_dir(&self) -> io::Result<PathBuf> {
        match &self.workspace_root {
            Some(path) => Ok(path.clone()),
            None => std::env::current_dir(),
        }
    }

    pub(crate) fn project_instructions(&mut self) -> Option<&instructions::ProjectInstructions> {
        let dir = self.workspace_dir().ok()?;
        let needs_load = match &self.project_instructions {
            Some((cached_dir, _)) => cached_dir != &dir,
            None => true,
        };
        if needs_load {
            let loaded = instructions::load(&dir);
            self.project_instructions = Some((dir, loaded));
        }
        self.project_instructions
            .as_ref()
            .and_then(|(_, loaded)| loaded.as_ref())
    }

    pub(crate) fn environment_preamble(&mut self) -> &environment::EnvironmentPreamble {
        self.environment_preamble
            .get_or_insert_with(environment::detect)
    }

    pub(crate) fn project_instructions_summary(&mut self) -> Option<String> {
        self.project_instructions()
            .map(instructions::ProjectInstructions::summary)
    }

    pub(crate) fn cached_project_instructions_summary(&self) -> Option<String> {
        self.project_instructions
            .as_ref()
            .and_then(|(_, loaded)| loaded.as_ref())
            .map(instructions::ProjectInstructions::summary)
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
        let prompt = draft.map(crate::images::PromptInput::text_only);
        self.context_usage_input(selection, prompt.as_ref())
    }

    pub(crate) fn context_usage_input(
        &self,
        selection: &Selection<'_>,
        draft: Option<&crate::images::PromptInput>,
    ) -> ContextUsage {
        let limit = effective_context_tokens(selection) as usize;
        let draft = draft.filter(|prompt| !prompt.is_empty());
        let draft_cost = draft.map_or(0, |draft| {
            self.estimated_tokens(context_cost(&draft.user_message()))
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
            let project = self
                .project_instructions
                .as_ref()
                .and_then(|(_, loaded)| loaded.as_ref());
            let env_preamble = selection
                .profile
                .environment_preamble_enabled()
                .then(|| self.environment_preamble.as_ref())
                .flatten();
            let workspace = self.workspace_dir().ok();
            let foundry_indexes = selection.all_active_foundry_sources(workspace.as_deref());
            let workspace_indexed =
                selection.profile.coding_tools && self.workspace_index.is_active();
            if let Some(system) = system_message(
                selection.profile,
                env_preamble,
                project,
                selection.computer_control_enabled(),
                &foundry_indexes,
                workspace_indexed,
                self.is_goal_running(),
            ) {
                bytes = bytes.saturating_add(context_cost(&system));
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
        let project = self.project_instructions().cloned();
        let env_preamble = selection
            .profile
            .environment_preamble_enabled()
            .then(|| self.environment_preamble().clone());
        let computer_control = selection.computer_control_enabled();
        let workspace = self.workspace_dir().ok();
        let foundry_indexes = selection.all_active_foundry_sources(workspace.as_deref());
        let workspace_indexed = selection.profile.coding_tools && self.workspace_index.is_active();
        let system = system_message(
            selection.profile,
            env_preamble.as_ref(),
            project.as_ref(),
            computer_control,
            &foundry_indexes,
            workspace_indexed,
            self.is_goal_running(),
        );
        let mut reg = tools::discover_with_options(
            selection.profile,
            &selection.profile.adapters,
            computer_control,
            selection.configured_vision(),
            &foundry_indexes,
            self.is_goal_running(),
            selection.effective_nav_policy(),
            &self.mcp,
            Some(cancel),
        )?;
        if self.has_active_goal() {
            reg.remove(crate::todo::TOOL_NAME);
        }
        if workspace_indexed {
            tools::register_workspace_search(&mut reg);
        }
        let definitions: Vec<_> = reg.values().map(|tool| tool.definition.clone()).collect();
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
        self.project_instructions = None;
        self.computer.reset();
        self.goal = None;
        self.memory.clear();
        self.memory_nudged = false;
        // Background processes are scoped to the chat window and intentionally survive /new.
        self.scratch.clear();
        self.todo.clear();
        self.queue.clear();
        self.rewind.clear();
        self.nav_cache.clear();
        self.nav_read_states.clear();
    }

    /// Returns to the state after the turn before the last `count` turns, also when
    /// a compaction has summarised them since. Memory, the workspace index and
    /// running background processes stay as they are.
    pub(crate) fn rewind_turns(&mut self, count: usize) -> Result<crate::rewind::Rewound, String> {
        self.rewind.adopt(&self.history);
        let rewound = self.rewind.rewind(count)?;
        self.history = rewound.context.clone();
        self.anchor = None;
        self.last_usage = ReportedUsage::default();
        self.compacted = None;
        Ok(rewound)
    }

    /// Completed turns `/rewind` can go back over.
    pub(crate) fn rewind_turn_count(&mut self) -> usize {
        self.rewind.adopt(&self.history);
        self.rewind.turns()
    }

    /// Loads the snapshots of a resumed session after its history.
    pub(crate) fn load_rewind(&mut self, session_id: &str) {
        self.rewind.load_for_session(session_id, &self.history);
    }

    /// Files that `edit_file` and `write_file` changed in the last `count` turns.
    pub(crate) fn files_changed_in_last(&self, count: usize) -> Vec<PathBuf> {
        self.rewind.changed_in_last(count)
    }

    /// Puts the files the last `count` turns changed back the way they were before
    /// those turns. The conversation stays as it is.
    pub(crate) fn rewind_files(&self, count: usize) -> crate::rewind::Restored {
        self.rewind.restore_files(count)
    }

    pub(crate) fn is_goal_running(&self) -> bool {
        self.goal
            .as_ref()
            .is_some_and(|g| g.state.status == crate::goal::GoalStatus::Running)
    }

    pub(crate) fn is_persistent_goal_running(&self) -> bool {
        self.is_goal_running()
            && self
                .goal
                .as_ref()
                .is_some_and(|g| g.state.config.persistent)
    }

    /// Carries out the rewind a persistent goal planned: files and conversation
    /// go back to where the iteration began, as `/rewind` would take them.
    pub(crate) fn rewind_goal(
        &mut self,
        plan: &crate::goal::RewindPlan,
        workspace: &Path,
    ) -> Option<GoalRewound> {
        let count = self.rewind_turn_count().saturating_sub(plan.turns);
        let restored = self.rewind_files(count);
        let shown = if count > 0 {
            self.rewind_turns(count).ok().map(|rewound| rewound.shown)
        } else {
            None
        };
        let files: Vec<_> = restored
            .written
            .iter()
            .chain(&restored.removed)
            .map(|path| relative_to(Some(workspace), path))
            .collect();
        let active = self.goal.as_mut()?;
        let (mut notice, prompt) =
            crate::goal::complete_rewind(active, workspace, plan, count, &files);
        if !restored.failed.is_empty() {
            notice.push_str(&format!(
                " {} file(s) could not be put back.",
                restored.failed.len()
            ));
        }
        Some(GoalRewound {
            notice,
            prompt,
            shown,
        })
    }

    /// True while a goal exists in a non-terminal state (running, paused, blocked,
    /// stalled, or budget-exceeded). Tasks (`todo_write` / `/tasks`) are disabled
    /// while a goal is active so Tasks and Goal never run at the same time.
    pub(crate) fn has_active_goal(&self) -> bool {
        self.goal.as_ref().is_some_and(|g| {
            !matches!(
                g.state.status,
                crate::goal::GoalStatus::Done | crate::goal::GoalStatus::Cancelled
            )
        })
    }

    /// True when tool/app approval prompts should be automatically accepted
    /// (either explicitly enabled via YOLO mode or always while Goal Mode is running).
    pub(crate) fn auto_approve_active(&self) -> bool {
        self.yolo_mode || self.is_goal_running()
    }

    pub(crate) fn goal_badge(&self) -> Option<String> {
        let active = self.goal.as_ref()?;
        if active.state.status == crate::goal::GoalStatus::Cancelled {
            return None;
        }
        Some(active.state.badge())
    }

    pub(crate) fn goal_banner(&self) -> Option<crate::terminal::GoalBanner> {
        let active = self.goal.as_ref()?;
        if active.state.status == crate::goal::GoalStatus::Cancelled {
            return None;
        }
        let (done, total) = active.state.counts();
        Some(crate::terminal::GoalBanner {
            objective: active.state.objective.clone(),
            status: active.state.status.label().to_owned(),
            done,
            total,
            current_step: active.state.current_step(),
        })
    }

    /// Replace active in-memory context with a clean episodic Goal Mode handoff turn.
    pub(crate) fn handoff_for_goal(&mut self, summary: &str) {
        let with_memory = self.append_memory_index(summary.to_owned());
        self.history = vec![compaction::summary_turn(&with_memory)];
        self.anchor = None;
        self.last_usage = ReportedUsage::default();
    }

    fn append_memory_index(&self, summary: String) -> String {
        let base = strip_session_indexes(&summary);
        let mut parts: Vec<String> = Vec::new();
        if !base.is_empty() {
            parts.push(base.to_owned());
        }
        if let Some(index) = self.memory.compaction_index() {
            parts.push(index);
        }
        if let Some(tasks_index) = self.tasks.compaction_index() {
            parts.push(tasks_index);
        }
        if self.goal_banner().is_none() {
            if let Some(todo_index) = self.todo.compaction_index() {
                parts.push(todo_index);
            }
        }
        parts.join("\n\n")
    }

    /// Expose loaded per-chat memory keys immediately when entering a resumed chat
    /// (e.g. `turnq -c` or `/resume`), so the model can call `memory_recall` right away
    /// even if earlier turns were truncated or happened in a previous session run.
    pub(crate) fn attach_resumed_memory_index(&mut self) {
        let Some(index) = self.memory.compaction_index() else {
            return;
        };
        if let Some(first_turn) = self.history.first_mut() {
            if let Some(first_msg) = first_turn.first_mut() {
                if let Some(content) = first_msg["content"].as_str() {
                    if let Some(rest) = content.strip_prefix("Earlier conversation:\n") {
                        let base = strip_session_indexes(rest);
                        let updated = if base.is_empty() {
                            format!("Earlier conversation:\n{index}")
                        } else {
                            format!("Earlier conversation:\n{base}\n\n{index}")
                        };
                        first_msg["content"] = json!(updated);
                        return;
                    }
                }
            }
        }
        self.history.insert(0, compaction::summary_turn(&index));
    }

    /// Run a clean, independent fresh-context review pass for Goal Mode without touching
    /// `self.history`. When `qa_review` is enabled on the active goal, exposes bounded
    /// read-only inspection tools plus `run_command` (when auto-approve is active) so the
    /// reviewer can execute adversarial edge-case checks without modifying workspace files.
    pub(crate) fn run_goal_review(
        &mut self,
        selection: &Selection<'_>,
        user_prompt: &str,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<crate::goal::ReviewVerdict, Failure> {
        const MAX_REVIEW_STEPS: usize = 8;
        const REVIEW_MAX_TOOL_OUTPUT_BYTES: usize = 4 * 1024;

        if matches!(selection.backend, Backend::Demo) {
            self.last_review_messages.clear();
            return Ok(crate::goal::ReviewVerdict::Pass(
                "VERDICT: PASS (demo backend)".to_owned(),
            ));
        }
        check_cancel(cancel)?;
        self.last_review_messages.clear();

        let qa_enabled = self.goal.as_ref().is_some_and(|g| g.state.config.qa_review);
        let workspace = if qa_enabled && selection.profile.coding_tools {
            self.workspace_dir().ok()
        } else {
            None
        };
        let can_run_commands = workspace.is_some() && self.auto_approve_active();
        let nav_policy = selection.effective_nav_policy();

        let qa_builtins: Vec<crate::coding_tools::BuiltinTool> = if workspace.is_some() {
            let mut list = vec![
                crate::coding_tools::BuiltinTool::ReadFile,
                crate::coding_tools::BuiltinTool::GlobFiles,
                crate::coding_tools::BuiltinTool::GrepFiles,
            ];
            if can_run_commands {
                list.push(crate::coding_tools::BuiltinTool::RunCommand);
            }
            list
        } else {
            Vec::new()
        };
        let tool_defs: Vec<Value> = qa_builtins
            .iter()
            .map(|tool| tool.definition_for(nav_policy))
            .collect();
        let system_prompt = if tool_defs.is_empty() {
            crate::goal::review_system_prompt()
        } else {
            crate::goal::review_system_prompt_with_tools(can_run_commands)
        };

        let _ = out.status(if tool_defs.is_empty() {
            "Running independent diff review"
        } else {
            "Running fresh-context adversarial QA pass"
        });
        let _ = out.event(
            "goal.review.started",
            json!({
                "qa": !tool_defs.is_empty(),
                "can_run_commands": can_run_commands,
            }),
        );

        let mut messages = vec![
            json!({"role": "system", "content": system_prompt}),
            json!({"role": "user", "content": user_prompt}),
        ];
        let adapter = self
            .applied_adapter
            .as_ref()
            .and_then(|d| d.adapter.as_ref())
            .or(selection.adapter.as_ref());
        let max_tokens = if tool_defs.is_empty() {
            selection.effective_max_output_tokens().clamp(256, 768)
        } else {
            selection.effective_max_output_tokens().clamp(512, 1536)
        };
        let review_thinking = if tool_defs.is_empty() {
            selection.thinking.quiet()
        } else {
            selection.thinking
        };
        let review_reasoning_budget = (!tool_defs.is_empty()).then_some(512);
        let max_steps = if tool_defs.is_empty() {
            0
        } else {
            MAX_REVIEW_STEPS
        };
        let mut seen_ids = BTreeSet::new();

        for step in 0..=max_steps {
            check_cancel(cancel)?;
            if max_steps > 0 && step == max_steps {
                messages.push(json!({
                    "role": "user",
                    "content": "You reached the QA tool check budget. Reply now with your final verdict line (`VERDICT: PASS` or `VERDICT: NEEDS_WORK`) based only on what you verified."
                }));
            }
            let step_tools: &[Value] = if step < max_steps { &tool_defs } else { &[] };
            let mut text = String::new();
            let result = self.provider.generate_with_status(
                &selection.backend,
                &selection.profile.model,
                Request {
                    messages: &messages,
                    tools: step_tools,
                    adapter: adapter.map(|a| (a.alias.as_str(), a.scale)),
                    max_tokens: Some(max_tokens),
                    temperature: Some(0.1),
                    presence_penalty: None,
                    dry_multiplier: None,
                    seed: selection.profile.seed,
                    include_usage: false,
                    include_reasoning: false,
                    thinking: review_thinking,
                    preserve_thinking: selection.effective_preserve_thinking(),
                    model_family: selection.model_family(),
                    reasoning_budget_tokens: review_reasoning_budget,
                    loop_guard: true,
                    escape_control_tags: selection.effective_escape_control_tags(),
                },
                cancel,
                None,
                |delta| {
                    if let StreamDelta::Text(chunk) = delta {
                        text.push_str(chunk);
                    }
                    Ok(())
                },
            );
            let completion = match result {
                Ok(completion) => completion,
                Err(error) if error.code == "cancelled" => return Err(error.into()),
                Err(error) => {
                    crate::logging::warn(
                        "goal",
                        &format!("independent review skipped due to error: {}", error.message),
                    );
                    let verdict = crate::goal::ReviewVerdict::Pass(
                        "VERDICT: PASS (review unavailable)".to_owned(),
                    );
                    let _ = out.event(
                        "goal.review.completed",
                        json!({"verdict": "pass", "steps": step, "skipped": true}),
                    );
                    return Ok(verdict);
                }
            };

            if completion.tool_calls.is_empty() || step == max_steps {
                messages.push(json!({"role": "assistant", "content": text}));
                self.last_review_messages = messages;
                let verdict = crate::goal::parse_review_verdict(&text);
                let label = match &verdict {
                    crate::goal::ReviewVerdict::Pass(_) => "pass",
                    crate::goal::ReviewVerdict::NeedsWork(_) => "needs_work",
                };
                let _ = out.event(
                    "goal.review.completed",
                    json!({"verdict": label, "steps": step}),
                );
                return Ok(verdict);
            }

            let Some(ref ws) = workspace else {
                let verdict = crate::goal::parse_review_verdict(&text);
                return Ok(verdict);
            };
            let mut tool_calls = completion.tool_calls;
            normalize_tool_call_ids(&mut tool_calls, &seen_ids);
            let mut assistant = json!({
                "role": "assistant",
                "content": if text.is_empty() { Value::Null } else { json!(text) },
                "tool_calls": tool_calls.iter().map(replayable).collect::<Vec<_>>(),
            });
            if assistant["content"].is_null() && tool_calls.is_empty() {
                assistant["content"] = json!("");
            }
            messages.push(assistant);

            for call in &tool_calls {
                check_cancel(cancel)?;
                let id = call["id"].as_str().unwrap_or("qa_call").to_owned();
                seen_ids.insert(id.clone());
                let name = call["function"]["name"].as_str().unwrap_or("");
                let args = tools::arguments(call).unwrap_or_else(|| json!({}));
                let allowed = qa_builtins.iter().copied().find(|b| b.name() == name);
                let _ = out.event("tool.started", json!({"name": name, "review": true}));
                let (payload, ok) = match allowed {
                    None => (
                        json!({
                            "error": format!(
                                "Independent QA reviewer cannot call `{name}`. Allowed tools: {}.",
                                qa_builtins
                                    .iter()
                                    .map(|b| b.name())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            )
                        }),
                        false,
                    ),
                    Some(builtin) => {
                        let nav_ctx = crate::coding_tools::SmartNavContext {
                            policy: nav_policy,
                            cache: &mut self.nav_cache,
                            workspace_index: Some(&self.workspace_index),
                        };
                        match crate::coding_tools::execute_with_nav(
                            builtin,
                            ws,
                            &args,
                            REVIEW_MAX_TOOL_OUTPUT_BYTES,
                            cancel,
                            Some(nav_ctx),
                        ) {
                            Ok(output) => {
                                let ok = output.payload.get("error").is_none()
                                    && output
                                        .payload
                                        .get("exit_code")
                                        .and_then(Value::as_i64)
                                        .is_none_or(|c| c == 0);
                                (output.payload, ok)
                            }
                            Err(msg) if msg.starts_with("cancelled:") => {
                                return Err(Failure::cancelled());
                            }
                            Err(msg) => (json!({"error": msg}), false),
                        }
                    }
                };
                let _ = out.event(
                    "tool.completed",
                    json!({"name": name, "ok": ok, "review": true}),
                );
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": payload.to_string(),
                }));
            }
        }

        Ok(crate::goal::ReviewVerdict::Pass(
            "VERDICT: PASS (review budget reached)".to_owned(),
        ))
    }

    /// Run a single fresh-context pairwise candidate judge call (Verifier v2: 4,096 output /
    /// 256 reasoning budget, temperature 0.0, seed 42, no tools).
    pub(crate) fn run_pairwise_judge(
        &mut self,
        selection: &Selection<'_>,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: u32,
        reasoning_budget: i64,
        cancel: &AtomicBool,
    ) -> Result<(String, String), Failure> {
        check_cancel(cancel)?;
        let messages = vec![
            json!({"role": "system", "content": system_prompt}),
            json!({"role": "user", "content": user_prompt}),
        ];
        let adapter = self
            .applied_adapter
            .as_ref()
            .and_then(|d| d.adapter.as_ref())
            .or(selection.adapter.as_ref());
        let ctx_cap = (effective_context_tokens(selection) / 2).max(128);
        let bounded_max_tokens = max_tokens.min(ctx_cap);
        let mut text = String::new();
        let completion = self.provider.generate_with_status(
            &selection.backend,
            &selection.profile.model,
            Request {
                messages: &messages,
                tools: &[],
                adapter: adapter.map(|a| (a.alias.as_str(), a.scale)),
                max_tokens: Some(bounded_max_tokens),
                temperature: Some(0.0),
                presence_penalty: None,
                dry_multiplier: None,
                seed: Some(42),
                include_usage: false,
                include_reasoning: false,
                thinking: Thinking::On,
                preserve_thinking: selection.effective_preserve_thinking(),
                model_family: selection.model_family(),
                reasoning_budget_tokens: Some(reasoning_budget),
                loop_guard: true,
                escape_control_tags: selection.effective_escape_control_tags(),
            },
            cancel,
            None,
            |delta| {
                if let StreamDelta::Text(chunk) = delta {
                    text.push_str(chunk);
                }
                Ok(())
            },
        )?;
        let finish_reason = if completion.truncated {
            "length".to_owned()
        } else {
            "stop".to_owned()
        };
        Ok((text, finish_reason))
    }

    pub fn history(&self) -> &[Vec<Value>] {
        &self.history
    }

    pub fn restore_history(&mut self, history: Vec<Vec<Value>>) {
        // Background processes are scoped to the chat window and intentionally survive /resume.
        self.todo.clear();
        self.memory_nudged = false;
        self.history = history;
        self.last_usage = ReportedUsage::default();
        self.ratio = None;
        self.anchor = None;
        self.compacted = None;
        self.applied_adapter = None;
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
        let input = crate::images::PromptInput::text_only(prompt);
        self.generate_input(selection, &input, cancel, out)
    }

    pub(crate) fn generate_input(
        &mut self,
        selection: &Selection<'_>,
        input: &crate::images::PromptInput,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<TurnReport, Failure> {
        self.clear_applied_adapter();
        out.event("turn.started", Value::Null)?;
        match self.converse(selection, input, cancel, out) {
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
                self.computer.hide_overlay();
                Ok(turn.report)
            }
            Err(error) => {
                self.computer.hide_overlay();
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
        input: &crate::images::PromptInput,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Turn, Failure> {
        if input.is_empty() {
            return Err(Failure::new(
                "invalid_prompt",
                "Enter a prompt with some text.",
            ));
        }
        if input.has_images() && !selection.supports_vision() {
            return Err(Failure::new(
                "vision_disabled",
                crate::images::VISION_DISABLED_NOTICE,
            ));
        }
        check_cancel(cancel)?;
        let profile = selection.profile;
        let workspace_dir = self.workspace_dir().ok();
        let enabled_adapters = selection.enabled_adapters();
        let mut routing = profile.lora_routing.as_ref().map(|settings| {
            settings.start(
                &enabled_adapters,
                &input.text,
                workspace_dir.as_deref(),
                selection.manual_adapter,
                selection.adapter.as_ref(),
            )
        });
        let computer_control = selection.computer_control_enabled();
        let foundry_indexes = selection.active_foundry_indexes(workspace_dir.as_deref());
        let active_doc_packs = selection.active_doc_packs(workspace_dir.as_deref());
        let pack_recs = crate::foundry_packs::pack_recommendations(&active_doc_packs);
        if !active_doc_packs.is_empty() {
            out.event(
                "foundry.packs_active",
                json!({
                    "packs": &active_doc_packs,
                    "recommended_loras": pack_recs.loras.iter().map(|(pack, lora)| json!({
                        "pack": pack,
                        "slug": lora.slug,
                        "version": lora.version,
                        "scale": lora.scale,
                        "when_thinking_off_only": lora.when_thinking_off_only,
                    })).collect::<Vec<_>>(),
                    "recommended_checks": &pack_recs.checks,
                }),
            )?;
            if !selection.manual_adapter && selection.adapter.is_none() {
                if let Some((_pack, adapter)) = crate::foundry_packs::resolve_pack_recommended_lora(
                    &active_doc_packs,
                    &enabled_adapters,
                    selection.thinking == Thinking::Off,
                ) {
                    if let Some(r) = routing.as_mut() {
                        r.apply_pack_recommendation(adapter);
                    } else {
                        routing = Some(routing::Turn::from_pack_recommendation(
                            enabled_adapters.clone(),
                            adapter,
                        ));
                    }
                }
            }
        }
        let mut foundry_sources = foundry_indexes.clone();
        for pack in &active_doc_packs {
            if !foundry_sources.contains(pack) {
                foundry_sources.push(pack.clone());
            }
        }
        let goal_active = self.is_goal_running();
        let goal_persistent = self.is_persistent_goal_running();
        if goal_persistent {
            self.rewind.adopt(&self.history);
            let turns = self.rewind.turns();
            if let Some(active) = self.goal.as_mut() {
                active.state.mark_iteration(turns);
            }
        }
        let workspace_indexed = profile.coding_tools && self.workspace_index.is_active();
        let selectable_adapters = routing
            .as_ref()
            .map_or(enabled_adapters.as_slice(), routing::Turn::selectable);
        let nav_policy = selection.effective_nav_policy();
        let mut registry = tools::discover_with_options(
            profile,
            selectable_adapters,
            computer_control,
            selection.configured_vision(),
            &foundry_sources,
            goal_active,
            nav_policy,
            &self.mcp,
            Some(cancel),
        )?;
        if self.has_active_goal() {
            registry.remove(crate::todo::TOOL_NAME);
        }
        if goal_persistent {
            tools::register_goal_rewind(&mut registry);
        }
        if workspace_indexed {
            tools::register_workspace_search(&mut registry);
        }
        let definitions: Vec<_> = registry
            .values()
            .map(|tool| tool.definition.clone())
            .collect();
        let project = self.project_instructions().cloned();
        let env_preamble = profile
            .environment_preamble_enabled()
            .then(|| self.environment_preamble().clone());
        let system = system_message(
            profile,
            env_preamble.as_ref(),
            project.as_ref(),
            computer_control,
            &foundry_sources,
            workspace_indexed,
            goal_active,
        );
        let system = match (system, self.goal.as_ref().filter(|_| goal_persistent)) {
            (Some(mut message), Some(active)) => {
                message["content"] = json!(format!(
                    "{}\n\n{}",
                    message["content"].as_str().unwrap_or_default(),
                    crate::goal::persistent_guidance(&active.state.config)
                ));
                Some(message)
            }
            (system, _) => system,
        };
        let clean_user_msg = input.user_message();
        if self.history.is_empty()
            && profile.coding_tools
            && effective_context_tokens(selection) >= 4_096
        {
            self.memory.record_initial_context(&input.text);
        }
        let mut injected_foundry_pack = false;
        let turn_system = if let Some(pack) =
            crate::foundry::prefetch_context_pack(&input.text, &foundry_indexes, &active_doc_packs)
        {
            injected_foundry_pack = true;
            Some(attach_foundry_pack_to_system(system, &pack))
        } else {
            system
        };
        self.last_attempt_stats = AttemptStats::default();
        self.last_attempt_messages.clear();
        self.nav_read_states.clear();
        let mut current = vec![clean_user_msg];
        let outcome = self.steps(
            selection,
            &mut routing,
            &registry,
            definitions,
            turn_system.as_ref(),
            &active_doc_packs,
            &pack_recs.checks,
            &mut current,
            cancel,
            out,
        );
        self.step_journal.clear();
        if injected_foundry_pack {
            self.anchor = None;
        }
        if let Some(routing) = &routing {
            let cost = |messages: &[Value]| messages.iter().map(context_cost).sum::<usize>();
            let before = cost(&current);
            routing.remove_control_messages(&mut current);
            if cost(&current) != before {
                self.anchor = None;
            }
        }
        // Snapshot the full multi-turn trajectory (including system prompt,
        // reasoning_content, tool_calls, tool results, and completion-check repairs)
        // before reasoning is stripped for future turns.
        let mut full_messages =
            Vec::with_capacity(current.len() + usize::from(turn_system.is_some()));
        if let Some(sys) = &turn_system {
            full_messages.push(sys.clone());
        }
        full_messages.extend(current.iter().cloned());
        self.last_attempt_messages = full_messages;
        match outcome {
            Ok(turn) => {
                if self.last_attempt_stats.termination_reason.is_none() {
                    self.last_attempt_stats.termination_reason = Some("completed".to_owned());
                }
                if !selection.reasoning_carry().keeps_history() && strip_reasoning(&mut current) {
                    self.anchor = None;
                }
                self.history.push(current);
                self.rewind.finish_turn(&self.history);
                Ok(turn)
            }
            Err(error) => {
                if self.last_attempt_stats.termination_reason.is_none() {
                    self.last_attempt_stats.termination_reason = Some(error.code.to_owned());
                }
                self.keep_interrupted(current, &error);
                Err(error)
            }
        }
    }

    /// Steer once more where a guard would end the turn. Unlike a rewind this
    /// keeps the edits made so far.
    fn recover_loop(
        &mut self,
        recovery: &mut tool_loop::Recovery,
        guard: &mut tool_loop::ToolLoopGuard,
        kind: &str,
        current: &mut Vec<Value>,
        out: &mut TurnOutput<'_>,
    ) -> Result<bool, Failure> {
        let Some(attempt) = recovery.take(self.soft_loop && !self.is_goal_running()) else {
            return Ok(false);
        };
        *guard = Default::default();
        self.anchor = None;
        self.step_journal.clear();
        self.last_attempt_stats.guard_steers += 1;
        let _ = out.status("Loop detected, nudging model to change approach");
        current.push(json!({"role": "user", "content": tool_loop::RECOVERY_STEER}));
        out.event("run.recovered", json!({"guard": kind, "attempt": attempt}))?;
        Ok(true)
    }

    /// Run the model and its tools until it answers. `current` is the turn so
    /// far and ends with the reply.
    #[allow(clippy::too_many_arguments)]
    fn steps(
        &mut self,
        selection: &Selection<'_>,
        routing: &mut Option<routing::Turn>,
        registry: &BTreeMap<String, tools::RegisteredTool>,
        mut definitions: Vec<Value>,
        system: Option<&Value>,
        active_doc_packs: &[String],
        recommended_checks: &[String],
        current: &mut Vec<Value>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Turn, Failure> {
        let profile = selection.profile;
        let has_adapter_tool = registry.contains_key(routing::TOOL_NAME);
        let mut ids = BTreeSet::new();
        let mut hinted_doc_cards: BTreeSet<(String, String)> = BTreeSet::new();
        let mut usage = None;
        let mut tokens_per_second = None;
        let mut timings = None;
        let mut overflows = 0;
        let mut loop_steers = 0;
        let mut transient_retries = 0;
        let mut tool_loop = tool_loop::ToolLoopGuard::default();
        let mut recovery = tool_loop::Recovery::default();
        // Local managed engines always report usage, which keeps the context meter exact.
        let include_usage = profile.include_usage || profile.provider.is_local_managed();
        // KERN and Qwen templates keep reasoning across tool calls within the active
        // turn so the model keeps its plan and extends the cached KV prefix; with
        // `preserve_thinking` enabled (default on Qwen4), prior turns also retain
        // reasoning until compaction trims the oldest thoughts first.
        let reasoning_carry = selection.reasoning_carry();
        let carries_reasoning = reasoning_carry.keeps_current();
        let shows_reasoning = profile.should_include_reasoning();

        // In Goal Mode, deterministic verification is owned by the `goal_finish` gate
        // so intermediate multi-file iterations are not interrupted prematurely.
        let check_settings = if self.is_goal_running() {
            completion_check::Settings::default()
        } else {
            let mut settings = completion_check::Settings::of(profile);
            settings.apply_recommended_checks(profile, recommended_checks);
            settings
        };
        self.checks.begin_turn(check_settings);
        let attempt_budget = selection.attempt_budget;
        loop {
            check_cancel(cancel)?;
            let steps_taken = self.last_attempt_stats.model_steps;
            if let Some(reason) = self
                .goal
                .as_mut()
                .and_then(|active| active.iteration_cut(steps_taken))
            {
                self.last_attempt_stats.termination_reason = Some(reason.to_owned());
                return Ok(Turn {
                    usage,
                    tokens_per_second,
                    timings,
                    report: TurnReport {
                        compaction: self.compacted.take(),
                        truncated: true,
                    },
                });
            }
            if let Some(max_steps) = attempt_budget.and_then(|b| b.max_steps) {
                if self.last_attempt_stats.model_steps >= max_steps {
                    self.last_attempt_stats.termination_reason = Some("max_steps".to_owned());
                    return Ok(Turn {
                        usage,
                        tokens_per_second,
                        timings,
                        report: TurnReport {
                            compaction: self.compacted.take(),
                            truncated: true,
                        },
                    });
                }
            }
            if let Some(max_gen) = attempt_budget.and_then(|b| b.max_generated_tokens) {
                if self.last_attempt_stats.generated_tokens >= max_gen {
                    self.last_attempt_stats.termination_reason =
                        Some("max_generated_tokens".to_owned());
                    return Ok(Turn {
                        usage,
                        tokens_per_second,
                        timings,
                        report: TurnReport {
                            compaction: self.compacted.take(),
                            truncated: true,
                        },
                    });
                }
            }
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
            let fit = self.fit(
                selection,
                system,
                &definitions,
                adapter,
                current,
                cancel,
                out,
            )?;
            let compacted = fit.map(|outcome| outcome.report);
            if let Some(outcome) = fit {
                self.last_attempt_stats.compaction_events += 1;
                if outcome.summarized {
                    self.last_attempt_stats.summary_events += 1;
                } else {
                    self.last_attempt_stats.mask_events += 1;
                }
                tool_loop.on_compaction(outcome.summarized);
                if outcome.summarized {
                    self.step_journal.clear();
                }
                self.nav_cache.reset_navigation_cursors();
            }
            self.compacted = compacted.or(self.compacted);
            let mut step_max_tokens = selection.effective_max_output_tokens().max(1);
            if let Some(max_gen) = attempt_budget.and_then(|b| b.max_generated_tokens) {
                let remaining = max_gen.saturating_sub(self.last_attempt_stats.generated_tokens);
                if remaining == 0 {
                    self.last_attempt_stats.termination_reason =
                        Some("max_generated_tokens".to_owned());
                    return Ok(Turn {
                        usage,
                        tokens_per_second,
                        timings,
                        report: TurnReport {
                            compaction: self.compacted.take(),
                            truncated: true,
                        },
                    });
                }
                step_max_tokens = step_max_tokens
                    .min(remaining.min(u32::MAX as u64) as u32)
                    .max(1);
            }
            let messages = build_messages(system, &self.history, current, reasoning_carry);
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
                        max_tokens: Some(step_max_tokens),
                        temperature: selection.effective_temperature(),
                        presence_penalty: selection.effective_presence_penalty(),
                        dry_multiplier: selection.effective_dry_multiplier(),
                        seed: profile.seed,
                        include_usage,
                        include_reasoning: carries_reasoning || shows_reasoning,
                        thinking: recovery.thinking(selection.thinking),
                        preserve_thinking: selection.effective_preserve_thinking(),
                        model_family: selection.model_family(),
                        reasoning_budget_tokens: None,
                        loop_guard: true,
                        escape_control_tags: selection.effective_escape_control_tags(),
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
                Ok(completion) => {
                    transient_retries = 0;
                    completion
                }
                // Transient local engine hiccup mid-turn (after tools already ran):
                // retry once automatically before interrupting the user's turn.
                Err(error)
                    if current.len() > 1
                        && text.is_empty()
                        && transient_retries < 1
                        && matches!(
                            error.code,
                            "server_error"
                                | "stream_interrupted"
                                | "transport"
                                | "engine_loading"
                                | "engine_busy"
                        ) =>
                {
                    transient_retries += 1;
                    self.anchor = None;
                    let _ = out.status("Engine hiccup, retrying step");
                    if matches!(error.code, "engine_loading" | "engine_busy") {
                        std::thread::sleep(std::time::Duration::from_millis(400));
                    }
                    continue;
                }
                // The estimate was too generous. The engine's count of the prompt
                // it turned down settles it. Without one, or when that was not
                // enough, count every byte as a token.
                Err(error) if error.code == "context_limit" && overflows < 2 && text.is_empty() => {
                    self.last_attempt_stats.overflow_retries += 1;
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
                Err(error) if error.code == "loop_detected" => {
                    if self.soft_loop && !self.is_goal_running() {
                        if self.recover_loop(
                            &mut recovery,
                            &mut tool_loop,
                            "loop_detected",
                            current,
                            out,
                        )? {
                            if !text.is_empty() {
                                let _ = out.text("\n\n");
                            }
                            continue;
                        }
                        return Err(error.into());
                    }
                    if loop_steers >= MAX_LOOP_STEERS {
                        return Err(error.into());
                    }
                    loop_steers += 1;
                    self.anchor = None;
                    if !text.is_empty() {
                        let _ = out.text("\n\n");
                    }
                    let _ = out.status("Repetitive text detected, steering model");
                    let nudge = if profile.coding_tools {
                        "You started repeating yourself without calling a tool. Stop thinking out loud. Either call a tool now to make progress or give a brief final answer based only on what you verified."
                    } else {
                        "You started repeating yourself. Stop repeating and give a concise final answer."
                    };
                    current.push(
                        json!({"role": "assistant", "content": "[Stopped repetitive output.]"}),
                    );
                    current.push(json!({"role": "user", "content": nudge}));
                    self.step_journal.clear();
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
            self.last_attempt_stats.model_steps += 1;
            if let Some(pt) = completion
                .usage
                .as_ref()
                .and_then(|u| u["prompt_tokens"].as_u64())
            {
                self.last_attempt_stats.prompt_tokens =
                    self.last_attempt_stats.prompt_tokens.saturating_add(pt);
            }
            if let Some(t) = completion.timings {
                if let Some(pn) = t.prompt_n {
                    let prev = self.last_attempt_stats.fresh_prefill_tokens.unwrap_or(0);
                    self.last_attempt_stats.fresh_prefill_tokens = Some(prev.saturating_add(pn));
                }
                if let Some(cn) = t.cache_n {
                    let prev = self.last_attempt_stats.cached_tokens.unwrap_or(0);
                    self.last_attempt_stats.cached_tokens = Some(prev.saturating_add(cn));
                }
                if let Some(pms) = t.prompt_ms {
                    let prev = self.last_attempt_stats.prefill_ms.unwrap_or(0.0);
                    self.last_attempt_stats.prefill_ms = Some(prev + pms);
                }
            }
            let step_generated = completion
                .usage
                .as_ref()
                .and_then(|u| u["completion_tokens"].as_u64())
                .or_else(|| completion.timings.and_then(|t| t.predicted_n))
                .unwrap_or_else(|| {
                    let chars = text.len()
                        + reasoning.len()
                        + completion
                            .tool_calls
                            .iter()
                            .map(|c| c.to_string().len())
                            .sum::<usize>();
                    ((chars + 3) / 4).max(1) as u64
                });
            self.last_attempt_stats.generated_tokens = self
                .last_attempt_stats
                .generated_tokens
                .saturating_add(step_generated);
            self.last_attempt_stats.tool_calls = self
                .last_attempt_stats
                .tool_calls
                .saturating_add(completion.tool_calls.len());
            usage = completion.usage.or(usage);
            tokens_per_second = completion.tokens_per_second.or(tokens_per_second);
            timings = completion.timings.or(timings);
            let mut reply = json!({"role": "assistant", "content": text});
            if !reasoning.is_empty() {
                reply["reasoning_content"] = json!(reasoning);
            }
            if let Some(max_gen) = attempt_budget.and_then(|b| b.max_generated_tokens) {
                if self.last_attempt_stats.generated_tokens >= max_gen {
                    if !completion.tool_calls.is_empty() {
                        if reply["content"] == "" {
                            reply["content"] = Value::Null;
                        }
                        reply["tool_calls"] =
                            completion.tool_calls.iter().map(replayable).collect();
                    }
                    current.push(reply);
                    self.last_attempt_stats.termination_reason =
                        Some("max_generated_tokens".to_owned());
                    return Ok(Turn {
                        usage,
                        tokens_per_second,
                        timings,
                        report: TurnReport {
                            compaction: self.compacted.take(),
                            truncated: true,
                        },
                    });
                }
            }
            if completion.tool_calls.is_empty() {
                current.push(reply);
                let repair = match self.workspace_dir() {
                    Ok(workspace) => self
                        .checks
                        .at_final_answer(&workspace, true, cancel, out)
                        .map_err(|completion_check::Cancelled| Failure::cancelled())?,
                    Err(_) => None,
                };
                if let Some(repair) = repair {
                    current.push(json!({"role": "user", "content": repair}));
                    self.step_journal.clear();
                    continue;
                }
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

            let mut tool_calls = completion.tool_calls;
            normalize_tool_call_ids(&mut tool_calls, &ids);
            let (steer, repeats) = match tool_loop.before_step(&tool_calls) {
                tool_loop::Action::Run => (None, 0),
                tool_loop::Action::Steer(message) => (Some(message), 0),
                tool_loop::Action::Rewind { steps, message } => (Some(message), steps),
                tool_loop::Action::Stop(reason) => {
                    if self.recover_loop(
                        &mut recovery,
                        &mut tool_loop,
                        "tool_loop",
                        current,
                        out,
                    )? {
                        continue;
                    }
                    return Err(Failure::new("tool_loop", reason));
                }
            };
            // Steps that only repeated an earlier one leave the turn, and their
            // edits with them, so the model does not read its own loop again.
            let rewound = match self.step_journal.undo(repeats) {
                Some((start, restored)) => {
                    current.truncate(start);
                    tool_loop.rewound(repeats);
                    self.anchor = None;
                    let workspace = self.workspace_dir().ok();
                    out.event(
                        "tool_loop.rewound",
                        json!({"steps": repeats, "files_restored": restored.changed()}),
                    )?;
                    steer.map(|steer| rewind_note(steer, repeats, &restored, workspace.as_deref()))
                }
                None => None,
            };
            if reply["content"] == "" {
                reply["content"] = Value::Null;
            }
            reply["tool_calls"] = tool_calls.iter().map(replayable).collect();
            current.push(reply);
            if let Some(message) = rewound.as_deref().or(steer) {
                self.last_attempt_stats.guard_steers += 1;
                let _ = out.status(if rewound.is_some() {
                    "Repeated tool call detected, taking the repeats back"
                } else {
                    "Repeated tool call detected, steering model"
                });
                for call in &tool_calls {
                    check_cancel(cancel)?;
                    current.push(tools::skip_repeated_call(call, &mut ids, message, out)?);
                }
                self.inject_queued_steering(current, out)?;
                continue;
            }
            self.step_journal.begin_step(current.len() - 1);
            let cut_off_at = completion.truncated.then_some(step_max_tokens);
            let results_start = current.len();
            let mut flags = Vec::with_capacity(tool_calls.len());
            let mut tool_images = Vec::new();
            for call in &tool_calls {
                check_cancel(cancel)?;
                let workspace = self.workspace_dir().ok();
                if let Some(workspace) = &workspace {
                    self.checks
                        .before_tool(workspace, call, cancel, out)
                        .map_err(|completion_check::Cancelled| Failure::cancelled())?;
                }
                let mut result = self.run_tool(
                    selection,
                    call,
                    registry,
                    &mut ids,
                    routing.as_mut(),
                    cut_off_at,
                    cancel,
                    out,
                )?;
                if let Some(workspace) = &workspace {
                    self.checks.after_tool(workspace, call, &result.message);
                }
                if call["function"]["name"].as_str() == Some("run_command")
                    && !active_doc_packs.is_empty()
                {
                    maybe_inject_error_doc_hint(
                        &mut result.message,
                        active_doc_packs,
                        &mut hinted_doc_cards,
                        out,
                    )?;
                }
                flags.push((result.ok, result.hard_error));
                tool_images.extend(result.images);
                current.push(result.message);
            }
            let outcomes: Vec<_> = current[results_start..]
                .iter()
                .zip(flags)
                .map(|(message, (ok, hard_error))| tool_loop::ToolOutcome {
                    content: message["content"].as_str().unwrap_or(""),
                    ok,
                    hard_error,
                })
                .collect();
            if let Err(reason) = tool_loop.after_step(&tool_calls, &outcomes) {
                if self.recover_loop(&mut recovery, &mut tool_loop, "tool_loop", current, out)? {
                    continue;
                }
                return Err(Failure::new("tool_loop", reason));
            }
            if outcomes.iter().any(|o| o.ok) {
                loop_steers = 0;
            }
            if !tool_images.is_empty() {
                current.push(crate::images::tool_images_message(&tool_images));
            }
            self.maybe_nudge_memory(selection, system, &definitions, current);
            self.inject_queued_steering(current, out)?;
        }
    }

    /// Drain any user messages queued while the model was working and inject them
    /// right before the next step so the user can steer the model in-turn.
    fn inject_queued_steering(
        &mut self,
        current: &mut Vec<Value>,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Failure> {
        let steers = self.queue.drain_all();
        if steers.is_empty() {
            return Ok(());
        }
        let texts: Vec<String> = steers
            .iter()
            .map(|item| {
                if item.input.text.trim().is_empty() {
                    item.preview()
                } else {
                    item.input.text.clone()
                }
            })
            .collect();
        crate::queue::append_steering_message(current, &steers);
        // A rewind must never drop what the user wrote.
        self.step_journal.clear();
        out.event(
            "user.injected",
            json!({
                "texts": texts,
                "count": steers.len(),
            }),
        )?;
        let _ = out.status("Applying your queued message");
        Ok(())
    }

    /// Gently remind the model once per compaction cycle to save key facts via
    /// `memory_save` when context usage crosses 75% of the compaction limit.
    /// Injected into the latest tool result so normal-turn KV prefix cache stays
    /// intact and strict role alternation is preserved.
    fn maybe_nudge_memory(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        current: &mut [Value],
    ) {
        if self.memory_nudged || !selection.profile.coding_tools {
            return;
        }
        let window = Window::of(selection);
        if window.context < 4_096 || window.limit == 0 {
            return;
        }
        let fixed = fixed_cost(system, definitions);
        let used = self.prompt_tokens(fixed, &self.history, current);
        let pct = (used.saturating_mul(100)) / window.limit;
        if pct < 75 {
            return;
        }
        let Some(last_tool) = current.iter_mut().rev().find(|m| m["role"] == "tool") else {
            return;
        };
        let Some(raw) = last_tool["content"].as_str() else {
            return;
        };
        let hint = format!(
            "Context is at {pct}% of the compaction limit. Call `memory_save` now for any key file paths, decisions, or commands you want preserved across compaction."
        );
        if let Ok(mut parsed) = serde_json::from_str::<Value>(raw) {
            if let Some(obj) = parsed.as_object_mut() {
                obj.insert("_turnq_hint".to_owned(), json!(hint));
                last_tool["content"] = json!(parsed.to_string());
                self.memory_nudged = true;
                return;
            }
        }
        last_tool["content"] = json!(format!("{raw}\n\n[TurnQ hint: {hint}]"));
        self.memory_nudged = true;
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
        current: &mut Vec<Value>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<FitOutcome>, Failure> {
        let window = Window::of(selection);
        let fixed = fixed_cost(system, definitions);
        let mut before = self.prompt_tokens(fixed, &self.history, current);
        let mut summarized = false;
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
        let step_cutoff = nth_last_assistant(current, KEEP_RECENT_STEPS).unwrap_or(0);
        // The model has not answered the newest results yet, so they stay.
        let newest = current
            .iter()
            .rposition(|message| message["role"] == "assistant")
            .unwrap_or(0);

        // 1. Strip old reasoning_content (from any previous turns and older steps of
        //    the running turn) while keeping the most recent steps' plans intact.
        for turn_idx in 0..self.history.len() {
            if now <= window.target {
                break;
            }
            if strip_reasoning(&mut self.history[turn_idx]) {
                self.anchor = None;
                dropped = true;
                now = self.prompt_tokens(fixed, &self.history, current);
            }
        }
        for index in 0..step_cutoff {
            if now <= window.target {
                break;
            }
            if strip_reasoning_from(&mut current[index]) {
                self.anchor = None;
                dropped = true;
                now = self.prompt_tokens(fixed, &self.history, current);
            }
        }

        // 2. Mask old large tool results and write_file/edit_file payloads in older
        //    history turns and older steps of the running turn, preserving the last
        //    few turns/steps raw so the KV prefix stays valid on normal steps.
        let history_recent_cutoff = self.history.len().saturating_sub(KEEP_RECENT_TURNS);
        for turn_idx in 0..history_recent_cutoff {
            let call_meta = collect_tool_call_meta(&self.history[turn_idx]);
            for msg_idx in 0..self.history[turn_idx].len() {
                if now <= window.target {
                    break;
                }
                let masked = mask_tool_payload(&mut self.history[turn_idx][msg_idx], &call_meta)
                    || crate::images::strip_images_in_place(&mut self.history[turn_idx][msg_idx]);
                if masked {
                    self.anchor = None;
                    dropped = true;
                    now = self.prompt_tokens(fixed, &self.history, current);
                }
            }
        }
        let current_call_meta = collect_tool_call_meta(current);
        for index in 0..step_cutoff {
            if now <= window.target {
                break;
            }
            let masked = mask_tool_payload(&mut current[index], &current_call_meta)
                || (index > 0 && crate::images::strip_images_in_place(&mut current[index]));
            if masked {
                self.anchor = None;
                dropped = true;
                now = self.prompt_tokens(fixed, &self.history, current);
            }
        }

        // 3. If still above target, mask large tool payloads in recent history turns
        //    and remaining steps before the newest unanswered tool result.
        for turn_idx in history_recent_cutoff..self.history.len() {
            let call_meta = collect_tool_call_meta(&self.history[turn_idx]);
            for msg_idx in 0..self.history[turn_idx].len() {
                if now <= window.target {
                    break;
                }
                let masked = mask_tool_payload(&mut self.history[turn_idx][msg_idx], &call_meta)
                    || crate::images::strip_images_in_place(&mut self.history[turn_idx][msg_idx]);
                if masked {
                    self.anchor = None;
                    dropped = true;
                    now = self.prompt_tokens(fixed, &self.history, current);
                }
            }
        }
        for index in step_cutoff..newest {
            if now <= window.target {
                break;
            }
            let masked = mask_tool_payload(&mut current[index], &current_call_meta)
                || (index > 0 && crate::images::strip_images_in_place(&mut current[index]));
            if masked {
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
        let mut kept = counted.unwrap_or_else(|| {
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
        let over = |session: &Self, now: usize, current: &[Value]| {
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
        let last_resort = !self.history.is_empty() && over(self, now, current);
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
                        summarized = true;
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
        // If a single long coding turn fills context on its own (no multi-turn history
        // left to reduce), compact its oldest steps while preserving the user goal
        // and the last 2-3 raw assistant+tool steps so <think> mode stays intact.
        // Past halfway to the limit, masking alone would come back every few
        // steps and free less each time, so the turn is summarized then too
        // when that brings it back to the target.
        let urgent = over(self, now, current);
        if urgent || now > (window.limit + window.target) / 2 {
            if let Some((split_idx, summary)) = self.reduce_current(
                selection,
                system,
                definitions,
                adapter,
                current,
                window,
                exact,
                !urgent,
                cancel,
                out,
            )? {
                self.history = vec![compaction::summary_turn(&summary)];
                current.drain(1..split_idx);
                self.anchor = None;
                summarized = true;
                let counted = if exact {
                    self.engine_count(selection, system, definitions, true, current, cancel, out)?
                } else {
                    None
                };
                now = counted.unwrap_or_else(|| self.prompt_tokens(fixed, &self.history, current));
                kept = if exact {
                    self.engine_count(selection, system, definitions, false, current, cancel, out)?
                        .unwrap_or(kept)
                } else {
                    self.estimate(None, UNREAD_RATIO, fixed, &[], current)
                };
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
        if over(self, now, current) {
            return Err(Failure::new("context_limit", "The current prompt, system message or tool data exceed the model context. Shorten the prompt, start over with /new, or raise context_tokens."));
        }
        if now >= before {
            return Ok(None);
        }
        let report = compaction::Report::new(before, now);
        let mut event = json!(report);
        if summarized {
            // Kept in the event log so a run can be checked for what a summary dropped.
            event["summary"] = self.history[0][0]["content"].clone();
        }
        out.event("context.compacted", event)?;
        Ok(Some(FitOutcome { report, summarized }))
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
        let reasoning_carry = selection.reasoning_carry();
        let history = if with_history { &self.history[..] } else { &[] };
        let messages = build_messages(system, history, current, reasoning_carry);
        self.provider
            .count_tokens(
                &selection.backend,
                &profile.model,
                Request {
                    messages: &messages,
                    tools: definitions,
                    adapter: None,
                    max_tokens: Some(selection.effective_max_output_tokens()),
                    temperature: selection.effective_temperature(),
                    presence_penalty: None,
                    dry_multiplier: None,
                    seed: profile.seed,
                    include_usage: false,
                    include_reasoning: false,
                    thinking: selection.thinking,
                    preserve_thinking: selection.effective_preserve_thinking(),
                    model_family: selection.model_family(),
                    reasoning_budget_tokens: None,
                    loop_guard: false,
                    escape_control_tags: selection.effective_escape_control_tags(),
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
        let covered = self.history[..plan.split].to_vec();
        let written = self.model_summary(
            selection,
            system,
            definitions,
            adapter,
            &covered,
            &[],
            plan.summary,
            window.context,
            cancel,
        )?;
        let summary = match written {
            Some(summary) => summary,
            None => compaction::digest(&covered, plan.summary)?,
        };
        if selection.profile.coding_tools && window.context >= 4_096 {
            if let Some(orig) = first_user_prompt(&covered) {
                self.memory.record_initial_context(&orig);
            }
            let clean = strip_session_indexes(&summary);
            self.memory.record_compaction_snapshot(clean);
            self.memory_nudged = false;
        }
        let summary = self.append_memory_index(summary);
        Ok(compaction::replace(&self.history, plan.split, &summary))
    }

    /// Summarize older tool steps of a single long active turn while preserving
    /// the original user prompt (`current[0]`) and the last 2-3 raw steps.
    #[allow(clippy::too_many_arguments)]
    fn reduce_current(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        adapter: Option<&AdapterSelection>,
        current: &[Value],
        window: Window,
        exact: bool,
        early: bool,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<(usize, String)>, Failure> {
        let starts = step_starts(current);
        if starts.len() < 3 {
            return Ok(None);
        }
        let fixed = fixed_cost(system, definitions);
        let overhead = self.estimated_tokens(compaction::summary_overhead());
        let mut chosen_split = None;
        let mut tail_kept = 0usize;
        let keeps: &[usize] = if early {
            &[KEEP_RECENT_STEPS]
        } else {
            &[KEEP_RECENT_STEPS, 2]
        };
        for &keep in keeps {
            if starts.len() <= keep {
                continue;
            }
            let split_idx = starts[starts.len() - keep];
            if split_idx <= 1 {
                continue;
            }
            let mut tail_preview = Vec::with_capacity(1 + current.len() - split_idx);
            tail_preview.push(current[0].clone());
            tail_preview.extend_from_slice(&current[split_idx..]);
            let kept_tokens = if exact {
                self.engine_count(
                    selection,
                    system,
                    definitions,
                    false,
                    &tail_preview,
                    cancel,
                    out,
                )?
            } else {
                None
            }
            .unwrap_or_else(|| self.estimate(None, UNREAD_RATIO, fixed, &[], &tail_preview));
            let fit_target = if early {
                window.target
            } else if keep == KEEP_RECENT_STEPS {
                (window.limit + window.target) / 2
            } else {
                window.limit
            };
            if kept_tokens + overhead <= fit_target {
                chosen_split = Some(split_idx);
                tail_kept = kept_tokens;
                break;
            }
        }
        let Some(split_idx) = chosen_split else {
            return Ok(None);
        };
        let room = self.byte_budget(window.limit.saturating_sub(tail_kept + overhead));
        let replaced_bytes: usize = self
            .history
            .iter()
            .flatten()
            .chain(&current[..split_idx])
            .map(context_cost)
            .sum();
        let summary_budget = self
            .byte_budget(window.summary)
            .min(room)
            .min(replaced_bytes / 2)
            .max(1);
        out.status("Compacting earlier steps")?;
        let covered_history = self.history.clone();
        let written = self.model_summary(
            selection,
            system,
            definitions,
            adapter,
            &covered_history,
            &current[..split_idx],
            summary_budget,
            window.context,
            cancel,
        )?;
        let summary = match written {
            Some(summary) => summary,
            None => {
                let mut combined = covered_history;
                combined.push(current[..split_idx].to_vec());
                compaction::digest(&combined, summary_budget)?
            }
        };
        if selection.profile.coding_tools && window.context >= 4_096 {
            if let Some(orig) =
                first_user_prompt(&self.history).or_else(|| first_user_prompt(&[current.to_vec()]))
            {
                self.memory.record_initial_context(&orig);
            }
            let clean = strip_session_indexes(&summary);
            self.memory.record_compaction_snapshot(clean);
            self.memory_nudged = false;
        }
        let mut summary = strip_session_indexes(&summary).to_owned();
        if selection.profile.coding_tools {
            if let Some(ledger) = build_compaction_state_ledger(&current[..split_idx]) {
                summary.push_str(&ledger);
            }
        }
        let summary = self.append_memory_index(summary);
        Ok(Some((split_idx, summary)))
    }

    /// Ask the model to summarize the turns or steps a compaction removes. `None`
    /// when it cannot be asked or returns nothing usable.
    #[allow(clippy::too_many_arguments)]
    fn model_summary(
        &mut self,
        selection: &Selection<'_>,
        system: Option<&Value>,
        definitions: &[Value],
        adapter: Option<&AdapterSelection>,
        covered_history: &[Vec<Value>],
        covered_current: &[Value],
        summary_budget: usize,
        context: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<String>, Failure> {
        let words = summary_budget / 8;
        if matches!(selection.backend, Backend::Demo) || words < MIN_SUMMARY_WORDS {
            return Ok(None);
        }
        let profile = selection.profile;
        let ask = compaction::request(words);
        let reply = self.estimated_tokens(summary_budget);
        let fixed = fixed_cost(system, definitions);
        let mut current_with_ask = Vec::with_capacity(covered_current.len() + 1);
        current_with_ask.extend_from_slice(covered_current);
        current_with_ask.push(ask);
        // The engine's count may reach past the turns this request carries, so
        // their bytes bound it too.
        let bytes = covered_history
            .iter()
            .flatten()
            .chain(current_with_ask.iter())
            .map(context_cost)
            .fold(fixed, usize::saturating_add);
        let prompt = self
            .prompt_tokens(fixed, covered_history, &current_with_ask)
            .min(self.estimated_tokens(bytes));
        if prompt + reply > context {
            return Ok(None);
        }
        // The request starts exactly as the turn's own requests do, so the
        // engine reads only the question.
        let reasoning_carry = selection.reasoning_carry();
        let messages = build_messages(system, covered_history, &current_with_ask, reasoning_carry);
        let thinking = selection.thinking.quiet();
        let max_tokens = if thinking == Thinking::Off {
            (reply as u32)
                .min(selection.effective_max_output_tokens())
                .max(1)
        } else {
            selection.effective_max_output_tokens()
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
                temperature: selection.effective_temperature(),
                presence_penalty: None,
                dry_multiplier: None,
                seed: profile.seed,
                include_usage: false,
                include_reasoning: false,
                thinking,
                preserve_thinking: selection.effective_preserve_thinking(),
                model_family: selection.model_family(),
                reasoning_budget_tokens: None,
                loop_guard: true,
                escape_control_tags: selection.effective_escape_control_tags(),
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
                Ok(Some(compaction::squeeze(text.trim(), summary_budget)))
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
        strip_reasoning(&mut current);
        self.history.push(current);
        self.rewind.finish_turn(&self.history);
        self.last_usage.total = None;
    }
}

fn first_user_prompt(turns: &[Vec<Value>]) -> Option<String> {
    for turn in turns {
        for msg in turn {
            if msg["role"] != "user" {
                continue;
            }
            let Some(text) = crate::images::message_text(&msg["content"]) else {
                continue;
            };
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.starts_with("Earlier conversation:\n") {
                continue;
            }
            return Some(trimmed.to_owned());
        }
    }
    None
}

fn strip_session_indexes(text: &str) -> &str {
    let mut trimmed = text.trim_end();
    for marker in [
        COMPACTION_STATE_HEADER,
        crate::todo::COMPACTION_HEADER,
        crate::bg_tasks::COMPACTION_HEADER,
        crate::memory::COMPACTION_HEADER,
    ] {
        if let Some(pos) = trimmed.find(marker) {
            trimmed = trimmed[..pos].trim_end();
        }
    }
    trimmed
}

struct Turn {
    usage: Option<Value>,
    tokens_per_second: Option<f64>,
    timings: Option<provider::Timings>,
    report: TurnReport,
}

/// The system message and tools a turn starts with, when they are known before
/// the prompt. LoRA routing picks the adapter and its tool from the prompt.
#[allow(clippy::too_many_arguments)]
fn opening(
    profile: &Profile,
    env_preamble: Option<&environment::EnvironmentPreamble>,
    project: Option<&instructions::ProjectInstructions>,
    adapter: Option<&AdapterSelection>,
    thinking: Thinking,
    preserve_thinking: Option<bool>,
    model_family: crate::hardware::ModelFamily,
    computer_control: bool,
    vision_enabled: bool,
    nav_policy: crate::code_nav::ReadPolicy,
    foundry_indexes: &[String],
    escape_control_tags: bool,
    mcp: &crate::mcp::Mcp,
    cancel: &AtomicBool,
) -> Option<provider::Opening> {
    if profile.lora_routing.is_some() {
        return None;
    }
    let tools: Vec<_> = tools::discover_with_options(
        profile,
        &profile.adapters,
        computer_control,
        vision_enabled,
        foundry_indexes,
        false,
        nav_policy,
        mcp,
        Some(cancel),
    )
    .ok()?
    .values()
    .map(|tool| tool.definition.clone())
    .collect();
    let system = system_message(
        profile,
        env_preamble,
        project,
        computer_control,
        foundry_indexes,
        false,
        false,
    );
    if system.is_none() && tools.is_empty() {
        return None;
    }
    Some(provider::Opening {
        messages: system
            .into_iter()
            .chain([json!({"role": "user", "content": "Hi"})])
            .collect(),
        tools,
        adapter: adapter.map(|adapter| (adapter.alias.clone(), adapter.scale)),
        thinking,
        preserve_thinking,
        model_family,
        escape_control_tags,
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

fn build_messages(
    system: Option<&Value>,
    history: &[Vec<Value>],
    current: &[Value],
    carry: ReasoningCarry,
) -> Vec<Value> {
    system
        .into_iter()
        .map(|message| outgoing(message, false))
        .chain(
            history
                .iter()
                .flatten()
                .map(|message| outgoing(message, carry.keeps_history())),
        )
        .chain(
            current
                .iter()
                .map(|message| outgoing(message, carry.keeps_current())),
        )
        .collect()
}

/// Ensure every proposed tool call has a non-empty, turn-unique ID so local
/// engines that reuse `call_0` across steps never abort an active turn.
fn normalize_tool_call_ids(calls: &mut [Value], used: &BTreeSet<String>) {
    let mut taken: BTreeSet<String> = used.clone();
    for call in calls.iter_mut() {
        let current = call["id"]
            .as_str()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
        let unique = match current {
            Some(id) if !taken.contains(&id) => id,
            Some(base) => {
                let mut suffix = 2usize;
                loop {
                    let candidate = format!("{base}_{suffix}");
                    if !taken.contains(&candidate) {
                        break candidate;
                    }
                    suffix += 1;
                }
            }
            None => {
                let mut n = taken.len() + 1;
                loop {
                    let candidate = format!("call_{n}");
                    if !taken.contains(&candidate) {
                        break candidate;
                    }
                    n += 1;
                }
            }
        };
        taken.insert(unique.clone());
        call["id"] = json!(unique);
    }
}

/// The call as later requests carry it. A server that renders the chat
/// template parses the arguments of every earlier call and fails the whole
/// request on one it cannot parse, so a call that came broken or cut off is
/// kept with empty arguments.
fn replayable(call: &Value) -> Value {
    let mut call = call.clone();
    if tools::arguments(&call).is_none() {
        call["function"]["arguments"] = json!("{}");
    }
    call
}

fn strip_reasoning_from(message: &mut Value) -> bool {
    let Some(fields) = message.as_object_mut() else {
        return false;
    };
    let removed_rc = fields.remove("reasoning_content").is_some();
    let removed_r = fields.remove("reasoning").is_some();
    removed_rc || removed_r
}

fn strip_reasoning(messages: &mut [Value]) -> bool {
    let mut changed = false;
    for message in messages {
        changed |= strip_reasoning_from(message);
    }
    changed
}

fn clip_single_line(text: &str, max_bytes: usize) -> String {
    let compact = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.len() <= max_bytes {
        return compact;
    }
    let mut end = max_bytes.saturating_sub(3);
    while end > 0 && !compact.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &compact[..end])
}

fn collect_tool_call_meta(
    messages: &[Value],
) -> std::collections::HashMap<String, (String, Option<String>)> {
    let mut map = std::collections::HashMap::new();
    for message in messages {
        let Some(calls) = message["tool_calls"].as_array() else {
            continue;
        };
        for call in calls {
            let Some(id) = call["id"].as_str() else {
                continue;
            };
            let name = call["function"]["name"].as_str().unwrap_or("").to_owned();
            let target = call["function"]["arguments"]
                .as_str()
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                .and_then(|args| {
                    args.get("path")
                        .or_else(|| args.get("command"))
                        .or_else(|| args.get("pattern"))
                        .or_else(|| args.get("query"))
                        .and_then(Value::as_str)
                        .map(|s| clip_single_line(s, 72))
                })
                .filter(|s| !s.is_empty());
            map.insert(id.to_owned(), (name, target));
        }
    }
    map
}

fn format_trimmed_tool_result(raw: &str, meta: Option<&(String, Option<String>)>) -> String {
    let bytes = raw.len();
    let parsed = serde_json::from_str::<Value>(raw).ok();
    let tool_name = meta.map(|(n, _)| n.as_str()).unwrap_or("");
    let target = meta.and_then(|(_, t)| t.as_deref());

    if let Some(obj) = parsed.as_ref().and_then(Value::as_object) {
        if let Some(err) = obj.get("error").and_then(Value::as_str) {
            let snippet = clip_single_line(err, 80);
            let label = match (tool_name.is_empty(), target) {
                (false, Some(t)) => format!("{tool_name} {t}"),
                (false, None) => tool_name.to_owned(),
                (true, _) => "tool".to_owned(),
            };
            return format!(
                "{DROPPED_RESULT_PREFIX} ({label}, error: {snippet}, {bytes}B). Fix the cause before retrying.]"
            );
        }
        if let Some(exit) = obj.get("exit_code").and_then(Value::as_i64) {
            let cmd = target.unwrap_or("command");
            let mut tail = String::new();
            if exit != 0 {
                let stderr = obj.get("stderr").and_then(Value::as_str).unwrap_or("");
                let stdout = obj.get("stdout").and_then(Value::as_str).unwrap_or("");
                let sample = if !stderr.trim().is_empty() {
                    stderr
                } else {
                    stdout
                };
                if let Some(line) = sample.lines().rev().map(str::trim).find(|l| !l.is_empty()) {
                    tail = format!(", last line: {}", clip_single_line(line, 72));
                }
            }
            return format!(
                "{DROPPED_RESULT_PREFIX} (run_command `{cmd}`, exit={exit}, {bytes}B{tail}). Do not re-run unchanged; edit code or change arguments first.]"
            );
        }
        if tool_name == "read_file"
            || obj.contains_key("returned_lines")
            || obj.get("kind").and_then(Value::as_str).is_some_and(|k| {
                matches!(k, "outline" | "source" | "ambiguous" | "symbol_not_found")
            })
        {
            let path = obj
                .get("path")
                .and_then(Value::as_str)
                .or(target)
                .unwrap_or("file");
            let kind = obj.get("kind").and_then(Value::as_str);
            let rev = obj
                .get("rev")
                .and_then(Value::as_str)
                .map(|r| format!(" rev={r}"))
                .unwrap_or_default();
            if kind == Some("outline") || kind == Some("symbol_not_found") {
                return format!(
                    "{DROPPED_RESULT_PREFIX} (outline {path}{rev}, {bytes}B). Call read_file(path, symbol=...) or offset/limit if needed.]"
                );
            }
            if let Some(symbol) = obj.get("symbol").and_then(Value::as_str) {
                let range = match (
                    obj.get("offset").and_then(Value::as_u64),
                    obj.get("end_line").and_then(Value::as_u64),
                ) {
                    (Some(a), Some(b)) => format!(" L{a}-{b}"),
                    _ => String::new(),
                };
                return format!(
                    "{DROPPED_RESULT_PREFIX} (read {path}#{symbol}{range}{rev}, {bytes}B). Re-read with symbol or offset/limit only if needed.]"
                );
            }
            let range = match (
                obj.get("offset").and_then(Value::as_u64),
                obj.get("returned_lines").and_then(Value::as_u64),
            ) {
                (Some(off), Some(n)) if n > 0 => format!(" L{off}-{}", off.saturating_add(n - 1)),
                _ => String::new(),
            };
            return format!(
                "{DROPPED_RESULT_PREFIX} (read {path}{range}{rev}, {bytes}B). Re-read only specific symbols or line ranges if needed.]"
            );
        }
    }

    match (tool_name.is_empty(), target) {
        (false, Some(t)) => format!(
            "{DROPPED_RESULT_PREFIX} ({tool_name} {t}, {bytes}B). Do not repeat identical calls without a new goal.]"
        ),
        (false, None) => format!(
            "{DROPPED_RESULT_PREFIX} ({tool_name}, {bytes}B). Do not repeat identical calls without a new goal.]"
        ),
        (true, _) => format!(
            "{DROPPED_RESULT_PREFIX} ({bytes}B). Do not repeat identical calls without a new goal.]"
        ),
    }
}

fn build_compaction_state_ledger(messages: &[Value]) -> Option<String> {
    let call_meta = collect_tool_call_meta(messages);
    let mut edited: Vec<String> = Vec::new();
    let mut read_files: Vec<String> = Vec::new();
    let mut last_command: Option<(String, Option<i64>)> = None;

    for message in messages {
        if let Some(calls) = message["tool_calls"].as_array() {
            for call in calls {
                let name = call["function"]["name"].as_str().unwrap_or("");
                let id = call["id"].as_str().unwrap_or("");
                let target = call_meta.get(id).and_then(|(_, t)| t.as_deref());
                match name {
                    "edit_file" | "write_file" => {
                        if let Some(path) = target {
                            if !edited.iter().any(|p| p == path) {
                                edited.push(path.to_owned());
                            }
                        }
                    }
                    "read_file" => {
                        if let Some(path) = target {
                            let symbol = call["function"]["arguments"]
                                .as_str()
                                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                                .and_then(|args| {
                                    args.get("symbol")
                                        .and_then(Value::as_str)
                                        .map(|s| clip_single_line(s, 48))
                                })
                                .filter(|s| !s.is_empty());
                            let entry = match symbol {
                                Some(sym) => format!("{path}#{sym}"),
                                None => path.to_owned(),
                            };
                            if !read_files.iter().any(|p| p == &entry) {
                                read_files.push(entry);
                            }
                        }
                    }
                    "run_command" => {
                        if let Some(cmd) = target {
                            last_command = Some((cmd.to_owned(), None));
                        }
                    }
                    _ => {}
                }
            }
        } else if message["role"] == "tool" {
            let id = message["tool_call_id"].as_str().unwrap_or("");
            if call_meta.get(id).is_some_and(|(n, _)| n == "run_command") {
                if let Some(raw) = message["content"].as_str() {
                    let parsed_exit = serde_json::from_str::<Value>(raw)
                        .ok()
                        .and_then(|v| v.get("exit_code").and_then(Value::as_i64))
                        .or_else(|| {
                            raw.split("exit=")
                                .nth(1)
                                .and_then(|rest| {
                                    rest.split(|c: char| !c.is_ascii_digit() && c != '-').next()
                                })
                                .and_then(|num| num.parse::<i64>().ok())
                        });
                    if let Some(exit) = parsed_exit {
                        if let Some((_, code)) = &mut last_command {
                            *code = Some(exit);
                        }
                    }
                }
            }
        }
    }

    if edited.is_empty() && read_files.is_empty() && last_command.is_none() {
        return None;
    }

    let mut out = String::from(COMPACTION_STATE_HEADER);
    if !edited.is_empty() {
        let shown: Vec<&str> = edited.iter().rev().take(8).map(String::as_str).collect();
        out.push_str(&format!("- Modified files: {}\n", shown.join(", ")));
    }
    if let Some((cmd, exit)) = last_command {
        match exit {
            Some(code) => out.push_str(&format!("- Last command: `{cmd}` (exit={code})\n")),
            None => out.push_str(&format!("- Last command: `{cmd}`\n")),
        }
    }
    if !read_files.is_empty() {
        let shown: Vec<&str> = read_files
            .iter()
            .rev()
            .take(8)
            .map(String::as_str)
            .collect();
        out.push_str(&format!("- Recently read: {}\n", shown.join(", ")));
    }
    out.push_str("- Continue from this state; do not re-read unchanged files or re-run the same failing command verbatim without editing code first.");
    Some(out)
}

fn mask_tool_payload(
    message: &mut Value,
    call_meta: &std::collections::HashMap<String, (String, Option<String>)>,
) -> bool {
    if message["role"] == "tool" {
        let Some(text) = message["content"].as_str() else {
            return false;
        };
        if text.starts_with(DROPPED_RESULT_PREFIX) {
            return false;
        }
        let meta = message["tool_call_id"]
            .as_str()
            .and_then(|id| call_meta.get(id));
        let replacement = format_trimmed_tool_result(text, meta);
        if text.len() > replacement.len() {
            message["content"] = json!(replacement);
            return true;
        }
        return false;
    }
    if message["role"] != "assistant" {
        return false;
    }
    let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for call in calls {
        let name = call["function"]["name"].as_str().unwrap_or("");
        if !matches!(name, "write_file" | "edit_file") {
            continue;
        }
        let Some(raw_args) = call["function"]["arguments"].as_str() else {
            continue;
        };
        if raw_args.len() <= LARGE_TOOL_ARGS_BYTES {
            continue;
        }
        let Ok(mut parsed) = serde_json::from_str::<Value>(raw_args) else {
            continue;
        };
        let Some(obj) = parsed.as_object_mut() else {
            continue;
        };
        let mut call_changed = false;
        if name == "write_file" {
            if obj
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|text| text.len() > DROPPED_WRITE_CONTENT.len())
            {
                obj.insert("content".into(), json!(DROPPED_WRITE_CONTENT));
                call_changed = true;
            }
        } else {
            for key in ["old_string", "new_string"] {
                if obj
                    .get(key)
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.len() > DROPPED_EDIT_TEXT.len())
                {
                    obj.insert(key.into(), json!(DROPPED_EDIT_TEXT));
                    call_changed = true;
                }
            }
        }
        if call_changed {
            call["function"]["arguments"] = json!(parsed.to_string());
            changed = true;
        }
    }
    changed
}

fn nth_last_assistant(messages: &[Value], n: usize) -> Option<usize> {
    if n == 0 {
        return None;
    }
    messages
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, m)| m["role"] == "assistant")
        .nth(n - 1)
        .map(|(idx, _)| idx)
}

fn step_starts(current: &[Value]) -> Vec<usize> {
    current
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(idx, msg)| (msg["role"] == "assistant").then_some(idx))
        .collect()
}

/// A message as the engine gets it.
fn outgoing(message: &Value, carries_reasoning: bool) -> Value {
    let mut message = message.clone();
    if let Some(fields) = message.as_object_mut() {
        fields.remove("turnq_tool_images");
    }
    if !carries_reasoning {
        strip_reasoning_from(&mut message);
    }
    message
}

const FOUNDRY_PACK_SYSTEM_GUARD: &str = "Reference API snippets below are background documentation only. Follow the workspace's actual files, tsconfig/import paths, and conventions, and use your coding tools to inspect and edit files directly.";

fn attach_foundry_pack_to_system(system: Option<Value>, pack: &str) -> Value {
    let block = format!("{FOUNDRY_PACK_SYSTEM_GUARD}\n\n{pack}");
    match system {
        Some(mut msg) => {
            if let Some(existing) = msg["content"].as_str() {
                if existing.trim().is_empty() {
                    msg["content"] = json!(block);
                } else {
                    msg["content"] = json!(format!("{existing}\n\n{block}"));
                }
            } else {
                msg["content"] = json!(block);
            }
            msg
        }
        None => json!({"role": "system", "content": block}),
    }
}

/// Inspects a completed `run_command` tool result and, when the command exited
/// non-zero, runs a fast BM25 lookup over active Foundry Doc Packs against
/// `stderr` (falling back to `stdout`) to inject at most one high-confidence
/// `_turnq_doc_hint` field directly into the tool result JSON.
fn maybe_inject_error_doc_hint(
    tool_message: &mut Value,
    active_doc_packs: &[String],
    hinted_cards: &mut BTreeSet<(String, String)>,
    out: &mut TurnOutput<'_>,
) -> Result<bool, Failure> {
    let Some(raw) = tool_message["content"].as_str() else {
        return Ok(false);
    };
    let Ok(mut parsed) = serde_json::from_str::<Value>(raw) else {
        return Ok(false);
    };
    let Some(obj) = parsed.as_object_mut() else {
        return Ok(false);
    };
    let timed_out = obj
        .get("timed_out")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let exit_code = obj.get("exit_code").and_then(Value::as_i64);
    if timed_out || matches!(exit_code, None | Some(0)) {
        return Ok(false);
    }
    let stderr = obj.get("stderr").and_then(Value::as_str).unwrap_or("");
    let stdout = obj.get("stdout").and_then(Value::as_str).unwrap_or("");
    let Some(doc_hint) =
        crate::foundry_packs::error_driven_doc_hint(stderr, stdout, active_doc_packs, hinted_cards)
    else {
        return Ok(false);
    };
    obj.insert("_turnq_doc_hint".to_owned(), json!(doc_hint.hint));
    tool_message["content"] = json!(parsed.to_string());
    out.event(
        "foundry.doc_hint",
        json!({
            "pack": doc_hint.pack,
            "symbol": doc_hint.symbol,
            "score": doc_hint.score,
            "matched_terms": doc_hint.matched_terms,
        }),
    )?;
    Ok(true)
}

fn system_message(
    profile: &Profile,
    env_preamble: Option<&environment::EnvironmentPreamble>,
    project: Option<&instructions::ProjectInstructions>,
    computer_control: bool,
    foundry_indexes: &[String],
    workspace_indexed: bool,
    goal_active: bool,
) -> Option<Value> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(base) = profile
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(base.to_owned());
    }
    if let Some(env) = env_preamble {
        parts.push(env.prompt_block.clone());
    }
    if let Some(project) = project {
        parts.push(project.prompt_block.clone());
    }
    if computer_control {
        parts.push(crate::computer_control::guidance());
    }
    if !foundry_indexes.is_empty() {
        parts.push(crate::foundry::guidance(foundry_indexes));
    }
    if workspace_indexed {
        parts.push(crate::workspace_index::guidance());
    }
    if goal_active {
        parts.push(crate::goal::system_guidance());
    }
    if parts.is_empty() {
        return None;
    }
    Some(json!({"role": "system", "content": parts.join("\n\n")}))
}

fn relative_to(workspace: Option<&Path>, path: &Path) -> String {
    let canonical = workspace.and_then(|root| root.canonical().ok());
    workspace
        .and_then(|root| path.strip_prefix(root).ok())
        .or_else(|| {
            canonical
                .as_ref()
                .and_then(|root| path.strip_prefix(root).ok())
        })
        .unwrap_or(path)
        .display()
        .to_string()
}

/// What the model is told once the repeats of a loop have left the turn.
fn rewind_note(
    steer: &str,
    steps: usize,
    restored: &crate::rewind::Restored,
    workspace: Option<&Path>,
) -> String {
    let list = |paths: &mut dyn Iterator<Item = &PathBuf>| {
        paths
            .map(|path| relative_to(workspace, path))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut note =
        format!("{steer} TurnQ removed the {steps} repeated step(s) from this conversation");
    if restored.changed() > 0 {
        note.push_str(&format!(
            " and undid their edits to: {}",
            list(&mut restored.written.iter().chain(&restored.removed))
        ));
    }
    note.push('.');
    if !restored.failed.is_empty() {
        note.push_str(&format!(
            " These files could not be put back and still hold those edits: {}.",
            list(&mut restored.failed.iter().map(|(path, _)| path))
        ));
    }
    note
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), Failure> {
    if cancel.load(Ordering::Relaxed) {
        return Err(Failure::cancelled());
    }
    Ok(())
}

pub(crate) fn effective_context_tokens(selection: &Selection<'_>) -> u32 {
    match &selection.backend {
        Backend::Strata {
            model_file,
            context_tokens,
            options,
            ..
        }
        | Backend::Llama {
            model_file,
            context_tokens,
            options,
            ..
        } => {
            let model_bytes = model_file.metadata().ok().map(|m| m.len());
            let family =
                crate::hardware::ModelFamily::from_hint(&selection.profile.model, model_bytes);
            provider::daemon::effective_context_tokens_for_model(
                *context_tokens,
                provider::daemon::context_memory_for_backend(selection.backend.is_strata(), family),
                model_bytes,
                &selection.profile.model,
                options,
            )
        }
        _ => selection.configured_context_tokens(),
    }
}

/// Bytes a message occupies in the request. Compared with a token budget through
/// the session's measured bytes-per-token ratio.
pub(crate) fn context_cost(value: &Value) -> usize {
    crate::images::content_context_cost(value)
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
            cartridge: None,
            adapter: None,
            manual_adapter: false,
            disabled_adapters: BTreeSet::new(),
            thinking: Thinking::Auto,
            context_tokens_override: None,
            computer_control_override: None,
            foundry_override: None,
            foundry_indexes_override: None,
            doc_packs_override: None,
            nav_policy_override: None,
            attempt_budget: None,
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
        assert_eq!(events[1]["summary"], session.history[0][0]["content"]);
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
                reasoning_effort: false,
                vision: None,
                allow_remote: false,
                adapters: Vec::new(),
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
        assert!(current[2]["content"]
            .as_str()
            .is_some_and(|s| s.starts_with(DROPPED_RESULT_PREFIX)));
        assert!(current[4]["content"]
            .as_str()
            .is_some_and(|s| s.starts_with(DROPPED_RESULT_PREFIX)));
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
    fn a_running_turn_that_masking_leaves_past_halfway_is_summarized() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=4000\nmax_output_tokens=1000",
        )
        .unwrap();
        let selection = selection(&profile);
        let window = Window::of(&selection);
        let mut session = Session::new();
        let mut current = vec![json!({"role":"user","content":"Fix the build."})];
        for n in 0..6 {
            let id = format!("s{n}");
            let [mut call, mut result] = step(&id, "ok");
            let plan = if n < 3 { 2000 } else { 20 };
            call["content"] = json!(format!("plan {n} {}", "p".repeat(plan)));
            if n == 0 {
                result["content"] = json!("r".repeat(3000));
            }
            current.extend([call, result]);
        }
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let mut out = TurnOutput::new(&mut log, OutputMode::Jsonl, 1);
        let steps = step_starts(&current).len();
        let report = session
            .fit(&selection, None, &[], None, &mut current, &cancel, &mut out)
            .unwrap();
        assert!(report.is_some());
        assert_eq!(session.history.len(), 1);
        assert!(session.history[0][0]["content"]
            .as_str()
            .unwrap()
            .starts_with("Earlier conversation:\n"));
        assert_eq!(current[0]["content"], "Fix the build.");
        assert_eq!(step_starts(&current).len(), KEEP_RECENT_STEPS);
        assert!(step_starts(&current).len() < steps);
        assert!(
            session.prompt_tokens(8, &session.history, &current)
                <= (window.limit + window.target) / 2
        );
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

    #[test]
    fn build_messages_strips_historical_reasoning_while_keeping_current_step_plans() {
        let history = vec![vec![
            json!({"role":"user","content":"Check Cargo.toml"}),
            json!({
                "role":"assistant",
                "reasoning_content":"stale thought from turn 1",
                "content":"Read it."
            }),
        ]];
        let current = vec![
            json!({"role":"user","content":"Now run tests"}),
            json!({
                "role":"assistant",
                "reasoning_content":"live step thought",
                "content":null,
                "tool_calls":[{"id":"t1","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"cargo test\"}"}}]
            }),
            json!({"role":"tool","tool_call_id":"t1","content":"ok"}),
        ];

        let messages = build_messages(None, &history, &current, ReasoningCarry::CurrentTurn);
        assert!(messages[1].get("reasoning_content").is_none());
        assert_eq!(messages[1]["content"], "Read it.");
        assert_eq!(messages[3]["reasoning_content"], "live step thought");

        let preserved = build_messages(None, &history, &current, ReasoningCarry::AllTurns);
        assert_eq!(
            preserved[1]["reasoning_content"],
            "stale thought from turn 1"
        );
        assert_eq!(preserved[3]["reasoning_content"], "live step thought");

        let stripped = build_messages(None, &history, &current, ReasoningCarry::None);
        assert!(stripped[1].get("reasoning_content").is_none());
        assert!(stripped[3].get("reasoning_content").is_none());

        // Goal mode suppresses soft_loop recovery even when soft_loop is enabled on the session.
        let mut goal_session = Session::new();
        goal_session.soft_loop = true;
        let state = crate::goal::GoalState::new(
            "test-soft-loop-goal".into(),
            "test objective".into(),
            std::path::Path::new("."),
            crate::goal::GoalConfig::default(),
        );
        goal_session.goal = Some(crate::goal::ActiveGoal::new(state, false));
        let mut recovery = tool_loop::Recovery::default();
        let mut guard = tool_loop::ToolLoopGuard::default();
        let mut cur = vec![json!({"role":"user","content":"go"})];
        let mut buf = Vec::new();
        let mut out = TurnOutput::new(&mut buf, OutputMode::Jsonl, 1);
        assert!(
            !goal_session
                .recover_loop(&mut recovery, &mut guard, "tool_loop", &mut cur, &mut out)
                .unwrap(),
            "active goal must suppress soft_loop recovery"
        );
        goal_session.goal = None;
        assert!(
            goal_session
                .recover_loop(&mut recovery, &mut guard, "tool_loop", &mut cur, &mut out)
                .unwrap(),
            "non-goal turn with soft_loop=true must recover"
        );
    }

    #[test]
    fn fit_masks_old_tool_and_write_payloads_by_tier_keeping_recent_prefix_stable() {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=3200\nmax_output_tokens=200",
        )
        .unwrap();
        let selection = selection(&profile);
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let mut out = TurnOutput::new(&mut log, OutputMode::Jsonl, 1);

        // Under window.limit (3000), nothing is mutated so KV prefixes remain untouched.
        let mut quiet = Session::new();
        quiet.history = vec![vec![
            json!({"role":"user","content":"Small question"}),
            json!({"role":"assistant","reasoning_content":"plan","content":"Small answer"}),
        ]];
        let mut quiet_current = vec![json!({"role":"user","content":"Follow up"})];
        assert!(quiet
            .fit(
                &selection,
                None,
                &[],
                None,
                &mut quiet_current,
                &cancel,
                &mut out
            )
            .unwrap()
            .is_none());
        assert_eq!(quiet.history[0][1]["reasoning_content"], "plan");

        // Over window.limit: old reasoning_content, older turns' write_file/tool payloads,
        // and older steps of current are masked while newest step stays intact.
        let mut session = Session::new();
        let big_write_args = json!({
            "path": "src/lib.rs",
            "content": "pub fn f() {}\n".repeat(120),
        })
        .to_string();
        let write_turn = vec![
            json!({"role":"user","content":"Write lib.rs"}),
            json!({
                "role":"assistant",
                "reasoning_content":"turn 0 thinking ".repeat(20),
                "content":null,
                "tool_calls":[{"id":"w0","type":"function","function":{"name":"write_file","arguments":big_write_args}}]
            }),
            json!({"role":"tool","tool_call_id":"w0","content":"wrote 1680 bytes"}),
            json!({"role":"assistant","content":"Done writing."}),
        ];
        let small_turn = |n: usize| {
            vec![
                json!({"role":"user","content":format!("turn {n}")}),
                json!({"role":"assistant","reasoning_content":"keep me unless needed","content":format!("ok {n}")}),
            ]
        };
        session.history = vec![write_turn, small_turn(1), small_turn(2)];

        let big_out = "x".repeat(2200);
        let step0_write = json!({
            "role":"assistant",
            "reasoning_content":"step 0 thinking ".repeat(20),
            "content":null,
            "tool_calls":[{"id":"s0","type":"function","function":{"name":"write_file","arguments":json!({"path":"src/main.rs","content":"fn main(){}\n".repeat(120)}).to_string()}}]
        });
        let mut current = vec![
            json!({"role":"user","content":"Continue editing"}),
            step0_write,
            json!({"role":"tool","tool_call_id":"s0","content":big_out}),
        ];
        current.extend(step("s1", &"y".repeat(600)));
        current.extend(step("s2", &"z".repeat(600)));
        current.extend(step("s3", &"latest-result".repeat(40)));

        let report = session
            .fit(&selection, None, &[], None, &mut current, &cancel, &mut out)
            .unwrap();
        assert!(report.is_some());
        assert!(session.history[0][1].get("reasoning_content").is_none());
        let masked_turn0_args: Value = serde_json::from_str(
            session.history[0][1]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(masked_turn0_args["path"], "src/lib.rs");
        assert_eq!(masked_turn0_args["content"], DROPPED_WRITE_CONTENT);

        assert!(current[1].get("reasoning_content").is_none());
        let masked_step0_args: Value = serde_json::from_str(
            current[1]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(masked_step0_args["path"], "src/main.rs");
        assert_eq!(masked_step0_args["content"], DROPPED_WRITE_CONTENT);
        assert!(current[2]["content"]
            .as_str()
            .is_some_and(|s| s.starts_with(DROPPED_RESULT_PREFIX)));
        assert!(current
            .last()
            .unwrap()
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("latest-result")));
    }

    #[test]
    fn reduce_current_compacts_earlier_steps_into_summary_while_preserving_last_steps_and_thinking()
    {
        let profile: Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=2500\nmax_output_tokens=500",
        )
        .unwrap();
        let selection = selection(&profile);
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let mut out = TurnOutput::new(&mut log, OutputMode::Jsonl, 1);

        let mut session = Session::new();
        let mut current =
            vec![json!({"role":"user","content":"Refactor the whole module carefully."})];
        for i in 0..6 {
            let id = format!("call_{i}");
            let content = if i < 3 {
                format!("early analysis {i}: {}", "details ".repeat(280))
            } else {
                format!("step {i}")
            };
            current.push(json!({
                "role":"assistant",
                "reasoning_content": format!("step {i} plan"),
                "content": content,
                "tool_calls":[{"id": id, "type":"function", "function":{"name":"read_file","arguments": format!("{{\"path\":\"f{i}.rs\"}}")}}]
            }));
            current.push(json!({"role":"tool","tool_call_id": id, "content": "ok"}));
        }

        let report = session
            .fit(&selection, None, &[], None, &mut current, &cancel, &mut out)
            .unwrap();
        assert!(report.is_some());
        assert_eq!(session.history.len(), 1);
        let summary = session.history[0][0]["content"].as_str().unwrap();
        assert!(summary.starts_with("Earlier conversation:\n"));
        assert_eq!(session.history[0][1]["content"], "Understood.");
        assert_eq!(
            current[0]["content"],
            "Refactor the whole module carefully."
        );
        // Last 3 raw steps remain intact with their reasoning_content preserved.
        let kept_assistants: Vec<&Value> = current
            .iter()
            .filter(|m| m["role"] == "assistant")
            .collect();
        assert_eq!(kept_assistants.len(), KEEP_RECENT_STEPS);
        assert_eq!(kept_assistants[0]["reasoning_content"], "step 3 plan");
        assert_eq!(kept_assistants[2]["reasoning_content"], "step 5 plan");
    }

    #[test]
    fn a_persistent_goal_turn_ends_at_its_step_cap_without_asking_the_model_again() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        // The model would go on reading files for as long as it is asked.
        let turn_over = std::sync::Arc::new(AtomicBool::new(false));
        let server_stop = std::sync::Arc::clone(&turn_over);
        let handle = std::thread::spawn(move || {
            let mut served = 0;
            listener.set_nonblocking(true).unwrap();
            while !server_stop.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.trim().split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                let chunk = json!({"choices":[{"index":0,"finish_reason":"tool_calls","delta":{"tool_calls":[{
                    "index":0,"id":format!("c{served}"),"type":"function",
                    "function":{"name":"read_file","arguments":json!({"path":format!("missing-{served}.txt")}).to_string()}
                }]}}]});
                let payload = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                served += 1;
            }
            served
        });

        let profile: Profile = toml::from_str(&format!(
            "provider='llama.cpp'\nmodel='kern-qwen4'\ncontext_tokens=32768\nmax_output_tokens=1024\ncoding_tools=true\nbase_url='http://{addr}/v1'"
        ))
        .unwrap();
        let selection = Selection {
            name: "kern-qwen4",
            backend: Backend::LocalEndpoint {
                base_url: format!("http://{addr}/v1"),
                api_key_env: None,
                reasoning_effort: false,
                vision: None,
                allow_remote: false,
                adapters: Vec::new(),
            },
            ..selection(&profile)
        };
        let mut session = Session::new();
        let config = crate::goal::GoalConfig {
            max_iteration_steps: 3,
            ..crate::goal::GoalConfig::persistent()
        };
        let state = crate::goal::GoalState::new(
            "cap".to_owned(),
            "Read everything".to_owned(),
            Path::new("."),
            config,
        );
        session.goal = Some(crate::goal::ActiveGoal::new(state, false));
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let report = session.generate(
            &selection,
            "Read everything.",
            &cancel,
            &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
        );
        turn_over.store(true, Ordering::Relaxed);
        let report = report.unwrap();

        assert!(report.truncated);
        assert_eq!(handle.join().unwrap(), 3);
        assert_eq!(session.last_attempt_stats.model_steps, 3);
        assert_eq!(
            session.last_attempt_stats.termination_reason.as_deref(),
            Some("goal_step_cap")
        );
        let goal = session.goal.as_ref().unwrap();
        assert!(goal.step_cap_hit);
        // The turn is where the next iteration picks up, and its start is marked.
        assert_eq!(session.history.len(), 1);
        assert_eq!(goal.state.marks.len(), 1);
    }

    #[test]
    fn loop_guard_steers_visible_rumination_over_http_and_caps_step_max_tokens() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let captured_srv = Arc::clone(&captured);

        let handle = std::thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                let req_json: Value = serde_json::from_slice(&body).unwrap();
                captured_srv.lock().unwrap().push(req_json);

                let sse_payload = if attempt == 0 {
                    let p1 = "Wait let me reconsider why the mock spy assertion fired twice after moving initialization into the shared helper.";
                    let p2 = "Actually maybe the singleton captured the original global fetch before the test replaced it in beforeEach.";
                    let p3 = "Let me check whether removing the internal spy assertion makes the test accurately assert observable queue behavior.";
                    let prefix = "Inspecting the queue download helper across modules before making changes. "
                        .repeat(12);
                    let loop_body = format!(
                        "{prefix}\n\n{p1}\n\n{p2}\n\n{p3}\n\n{p1}\n\n{p2}\n\n{p3}\n\n{p1}\n\n"
                    );
                    let chunk1 = serde_json::to_string(&json!({
                        "choices":[{"index":0,"delta":{"content": loop_body}}]
                    }))
                    .unwrap();
                    let chunk2 = serde_json::to_string(&json!({
                        "choices":[{"index":0,"delta":{"content": p2},"finish_reason":"stop"}]
                    }))
                    .unwrap();
                    format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n")
                } else {
                    let chunk = serde_json::to_string(&json!({
                        "choices":[{"index":0,"delta":{"content":"Fixed cleanly."},"finish_reason":"stop"}]
                    }))
                    .unwrap();
                    format!("data: {chunk}\n\ndata: [DONE]\n\n")
                };
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    sse_payload.len()
                );
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.write_all(sse_payload.as_bytes());
                let _ = stream.flush();
            }
        });

        let profile: Profile = toml::from_str(&format!(
            "provider='llama.cpp'\nmodel='kern-qwen4'\ncontext_tokens=32768\nmax_output_tokens=32768\ncoding_tools=true\nbase_url='http://{addr}/v1'"
        ))
        .unwrap();
        let selection = Selection {
            name: "kern-qwen4",
            profile: &profile,
            cartridge: None,
            backend: Backend::LocalEndpoint {
                base_url: format!("http://{addr}/v1"),
                api_key_env: None,
                reasoning_effort: false,
                vision: None,
                allow_remote: false,
                adapters: Vec::new(),
            },
            adapter: None,
            manual_adapter: false,
            disabled_adapters: BTreeSet::new(),
            thinking: Thinking::Auto,
            context_tokens_override: None,
            computer_control_override: None,
            foundry_override: None,
            foundry_indexes_override: None,
            doc_packs_override: None,
            nav_policy_override: None,
            attempt_budget: None,
        };
        let mut session = Session::new();
        let cancel = AtomicBool::new(false);
        let mut log = Vec::new();
        let report = session
            .generate(
                &selection,
                "Fix the failing test.",
                &cancel,
                &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
            )
            .unwrap();
        handle.join().unwrap();

        assert!(!report.truncated);
        assert_eq!(
            session.history[0].last().unwrap()["content"],
            "Fixed cleanly."
        );
        assert!(session.history[0]
            .iter()
            .all(|m| m.get("reasoning_content").is_none()));
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(
            reqs[0]["max_tokens"],
            crate::config::HARD_MAX_STEP_OUTPUT_TOKENS
        );
        assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-5);
        let msgs1 = reqs[1]["messages"].as_array().unwrap();
        assert!(msgs1
            .iter()
            .any(|m| m["content"] == "[Stopped repetitive output.]"));
        assert!(msgs1.iter().any(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .is_some_and(|s| s.contains("Stop thinking out loud"))
        }));
    }

    /// Serves one canned SSE reply per request and records the request bodies.
    fn serve_sse(
        replies: Vec<String>,
    ) -> (
        std::net::SocketAddr,
        std::sync::Arc<std::sync::Mutex<Vec<Value>>>,
    ) {
        use std::io::{BufRead, BufReader, Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = std::sync::Arc::clone(&captured);
        std::thread::spawn(move || {
            for payload in replies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((key, value)) = line.trim().split_once(':') {
                        if key.eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                recorded
                    .lock()
                    .unwrap()
                    .push(serde_json::from_slice(&body).unwrap());
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.write_all(payload.as_bytes());
                let _ = stream.flush();
            }
        });
        (addr, captured)
    }

    #[test]
    fn a_single_run_gets_two_more_tries_after_repeated_text_then_stops() {
        let chunk = |content: &str, finish: Value| {
            let delta = json!({
                "choices":[{"index":0,"delta":{"content": content},"finish_reason": finish}]
            });
            format!("data: {delta}\n\n")
        };
        let p1 = "Wait let me reconsider why the mock spy assertion fired twice after moving initialization into the shared helper.";
        let p2 = "Actually maybe the singleton captured the original global fetch before the test replaced it in beforeEach.";
        let p3 = "Let me check whether removing the internal spy assertion makes the test accurately assert observable queue behavior.";
        let prefix = "Inspecting the queue download helper across modules before making changes. "
            .repeat(12);
        let repeating = format!(
            "{}{}data: [DONE]\n\n",
            chunk(
                &format!("{prefix}\n\n{p1}\n\n{p2}\n\n{p3}\n\n{p1}\n\n{p2}\n\n{p3}\n\n{p1}\n\n"),
                Value::Null
            ),
            chunk(p2, json!("stop"))
        );
        let answer = format!("{}data: [DONE]\n\n", chunk("Fixed cleanly.", json!("stop")));

        let run = |replies: Vec<String>| {
            let (addr, captured) = serve_sse(replies);
            let profile: Profile = toml::from_str(&format!(
                "provider='llama.cpp'\nmodel='kern-qwen4'\ncontext_tokens=32768\nmax_output_tokens=32768\ncoding_tools=true\nbase_url='http://{addr}/v1'"
            ))
            .unwrap();
            let selection = Selection {
                backend: Backend::LocalEndpoint {
                    base_url: format!("http://{addr}/v1"),
                    api_key_env: None,
                    reasoning_effort: false,
                    vision: None,
                    allow_remote: false,
                    adapters: Vec::new(),
                },
                ..selection(&profile)
            };
            let mut session = Session::new();
            session.soft_loop = true;
            let cancel = AtomicBool::new(false);
            let mut log = Vec::new();
            let result = session
                .generate(
                    &selection,
                    "Fix the failing test.",
                    &cancel,
                    &mut TurnOutput::new(&mut log, OutputMode::Jsonl, 1),
                )
                .map(|_| ());
            let requests = captured.lock().unwrap().clone();
            (result, requests, String::from_utf8(log).unwrap())
        };
        let quiet = |request: &Value| request["chat_template_kwargs"]["enable_thinking"] == false;

        let (result, requests, log) = run(vec![repeating.clone(), answer]);
        assert!(result.is_ok());
        assert_eq!(requests.len(), 2);
        assert!(!quiet(&requests[0]));
        assert!(quiet(&requests[1]));
        let messages = requests[1]["messages"].as_array().unwrap();
        let last = messages.last().unwrap();
        assert_eq!(last["role"], "user");
        assert_eq!(last["content"], tool_loop::RECOVERY_STEER);
        assert!(messages
            .iter()
            .all(|m| m["content"] != "[Stopped repetitive output.]"));
        assert!(log.contains("run.recovered"));

        let (result, requests, _) = run(vec![repeating.clone(), repeating.clone(), repeating]);
        assert_eq!(result.unwrap_err().code, "loop_detected");
        assert_eq!(requests.len(), 3);
        assert!(quiet(&requests[2]));
    }

    #[test]
    fn startup_prefix_is_deterministic_and_compact_without_timestamps() {
        let mut profile: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='kern-qwen4'\ncoding_tools=true\ncontext_tokens=131072",
        )
        .unwrap();
        assert!(system_message(&profile, None, None, false, &[], false, false).is_none());

        let defs_a: Vec<Value> = tools::discover(
            &profile,
            false,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap()
        .into_values()
        .map(|t| t.definition)
        .collect();
        let defs_b: Vec<Value> = tools::discover(
            &profile,
            false,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap()
        .into_values()
        .map(|t| t.definition)
        .collect();
        let bytes_a = serde_json::to_vec(&defs_a).unwrap();
        let bytes_b = serde_json::to_vec(&defs_b).unwrap();
        assert_eq!(bytes_a, bytes_b);
        assert!(bytes_a.len() < 4096, "tool schema bytes: {}", bytes_a.len());
        let names: Vec<_> = defs_a
            .iter()
            .filter_map(|d| d["function"]["name"].as_str())
            .collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);

        profile.system_prompt = Some("Concise repository assistant.".into());
        assert_eq!(
            system_message(&profile, None, None, false, &[], false, false),
            Some(json!({"role":"system","content":"Concise repository assistant."}))
        );
        let project = instructions::ProjectInstructions {
            sources: vec!["AGENTS.md".into()],
            prompt_block: "# Project Instructions\n\n## AGENTS.md\nRun tests.".into(),
        };
        let combined =
            system_message(&profile, None, Some(&project), false, &[], false, false).unwrap();
        let text = combined["content"].as_str().unwrap();
        assert!(text.starts_with("Concise repository assistant.\n\n# Project Instructions"));
        assert!(text.ends_with("Run tests."));
        let env = environment::EnvironmentPreamble {
            prompt_block: "Environment: Linux (x86_64); the working directory is the workspace root, so give file paths relative to it.".into(),
        };
        let with_env = system_message(
            &profile,
            Some(&env),
            Some(&project),
            false,
            &[],
            false,
            false,
        )
        .unwrap();
        let env_text = with_env["content"].as_str().unwrap();
        assert!(env_text.contains("Environment: Linux (x86_64)"));
        assert!(
            env_text.find("Environment:").unwrap()
                < env_text.find("# Project Instructions").unwrap()
        );
    }

    #[test]
    fn xhigh_reaches_its_full_budget_under_an_8k_output_profile() {
        let profile: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='fixture'\ncontext_tokens=131072\nmax_output_tokens=8192\nbase_url='http://127.0.0.1:8080/v1'",
        )
        .unwrap();
        let mut sel = Selection {
            backend: Backend::Llama {
                engine: PathBuf::from("llama-server"),
                model_file: PathBuf::from("fixture.gguf"),
                model_digest: None,
                context_tokens: 131072,
                adapters: Vec::new(),
                options: provider::LlamaOptions::default(),
            },
            ..selection(&profile)
        };
        for (thinking, budget) in [
            (Thinking::Low, 1024),
            (Thinking::Medium, 2048),
            (Thinking::High, 4096),
            (Thinking::XHigh, 8192),
        ] {
            sel.thinking = thinking;
            let max_out = sel.effective_max_output_tokens();
            assert_eq!(
                thinking.reasoning_budget_tokens(Some(max_out), true),
                Some(budget),
                "{thinking:?}"
            );
        }
    }

    #[test]
    fn context_override_updates_limit_backend_and_clamps_output_tokens() {
        let profile: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='fixture'\ncontext_tokens=16384\nmax_output_tokens=4096\nbase_url='http://127.0.0.1:8080/v1'",
        )
        .unwrap();
        let mut sel = Selection {
            backend: Backend::Llama {
                engine: PathBuf::from("llama-server"),
                model_file: PathBuf::from("fixture.gguf"),
                model_digest: None,
                context_tokens: 16384,
                adapters: Vec::new(),
                options: provider::LlamaOptions::default(),
            },
            ..selection(&profile)
        };
        assert_eq!(effective_context_tokens(&sel), 16384);
        assert_eq!(sel.effective_max_output_tokens(), 4096);

        assert!(sel.set_context_tokens(64).is_err());

        sel.set_context_tokens(2048).unwrap();
        assert_eq!(effective_context_tokens(&sel), 2048);
        assert_eq!(sel.effective_max_output_tokens(), 1024);
        assert!(matches!(
            sel.backend,
            Backend::Llama {
                context_tokens: 2048,
                ..
            }
        ));
    }

    #[test]
    fn generate_input_sends_multimodal_user_message_and_records_images() {
        let profile: Profile =
            toml::from_str("provider='demo'\nmodel='fixture'\ncontext_tokens=4096").unwrap();
        let sel = selection(&profile);
        let mut session = Session::new();
        let cancel = AtomicBool::new(false);
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        let input = crate::images::PromptInput {
            text: "Sprawdz [Image#1] i [Image#2]".into(),
            images: vec![
                crate::images::AttachedImage {
                    id: 1,
                    range: 8..17,
                    data: crate::images::ImageAttachment::new("image/png", png.clone()).unwrap(),
                },
                crate::images::AttachedImage {
                    id: 2,
                    range: 20..29,
                    data: crate::images::ImageAttachment::new("image/png", png).unwrap(),
                },
            ],
        };
        let mut buf = Vec::new();
        let mut out = TurnOutput::new(&mut buf, OutputMode::Plain, 1);
        session
            .generate_input(&sel, &input, &cancel, &mut out)
            .unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("Sprawdz [Image#1] i [Image#2]"));
        assert!(text.contains("(2 images attached)"));
        assert_eq!(
            crate::images::count_images(&session.history()[0][0]["content"]),
            2
        );
    }

    fn read_file_image_turn(vision: bool) -> (Vec<Value>, Session) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let dir =
            std::env::temp_dir().join(format!("turnq-sess-img-{}-{vision}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        std::fs::write(dir.join("preview.png"), png).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let captured_srv = Arc::clone(&captured);

        let handle = std::thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                let req_json: Value = serde_json::from_slice(&body).unwrap();
                captured_srv.lock().unwrap().push(req_json);

                let sse_payload = if attempt == 0 {
                    let chunk = serde_json::to_string(&json!({
                        "choices":[{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_img_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "{\"path\":\"preview.png\"}"
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }]
                    }))
                    .unwrap();
                    format!("data: {chunk}\n\ndata: [DONE]\n\n")
                } else {
                    let chunk = serde_json::to_string(&json!({
                        "choices":[{
                            "index": 0,
                            "delta": {"content": "Looks aligned."},
                            "finish_reason": "stop"
                        }]
                    }))
                    .unwrap();
                    format!("data: {chunk}\n\ndata: [DONE]\n\n")
                };
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    sse_payload.len()
                );
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.write_all(sse_payload.as_bytes());
                let _ = stream.flush();
            }
        });

        let profile: Profile = toml::from_str(&format!(
            "provider='local-openai-compatible'\nmodel='kern-qwen4'\ncontext_tokens=16384\ncoding_tools=true\nbase_url='http://{addr}/v1'"
        ))
        .unwrap();
        let sel = Selection {
            name: "kern-qwen4",
            profile: &profile,
            cartridge: None,
            backend: Backend::LocalEndpoint {
                base_url: format!("http://{addr}/v1"),
                api_key_env: None,
                reasoning_effort: false,
                vision: Some(vision),
                allow_remote: false,
                adapters: Vec::new(),
            },
            adapter: None,
            manual_adapter: false,
            disabled_adapters: BTreeSet::new(),
            thinking: Thinking::Auto,
            context_tokens_override: None,
            computer_control_override: None,
            foundry_override: None,
            foundry_indexes_override: None,
            doc_packs_override: None,
            nav_policy_override: None,
            attempt_budget: None,
        };
        let mut session = Session::new();
        session.workspace_root = Some(dir.clone());
        let cancel = AtomicBool::new(false);
        let mut buf = Vec::new();
        let mut out = TurnOutput::new(&mut buf, OutputMode::Plain, 1);
        session
            .generate(&sel, "Inspect preview.png", &cancel, &mut out)
            .unwrap();
        handle.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let requests = captured.lock().unwrap().clone();
        (requests, session)
    }

    #[test]
    fn read_file_image_tool_call_attaches_multimodal_followup_over_http() {
        let (requests, session) = read_file_image_turn(true);
        assert_eq!(requests.len(), 2);
        let msgs = requests[1]["messages"].as_array().unwrap();
        // Sequence: [user, assistant(tool_calls), tool(metadata), user(multimodal image)]
        let tail = &msgs[msgs.len() - 4..];
        assert_eq!(tail[0]["role"], "user");
        assert_eq!(tail[1]["role"], "assistant");
        assert_eq!(tail[2]["role"], "tool");
        assert_eq!(tail[2]["tool_call_id"], "call_img_1");
        assert!(tail[2]["content"]
            .as_str()
            .unwrap()
            .contains("\"kind\":\"image\""));
        assert_eq!(tail[3]["role"], "user");
        assert!(
            tail[3].get("turnq_tool_images").is_none(),
            "internal marker must be stripped before HTTP send"
        );
        let parts = tail[3]["content"].as_array().unwrap();
        assert_eq!(parts[0]["type"], "text");
        assert!(parts[0]["text"].as_str().unwrap().contains("preview.png"));
        assert_eq!(parts[1]["type"], "image_url");
        assert!(parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));

        // Internal history keeps the marker so /resume skips synthetic user bubbles.
        assert!(session.history()[0]
            .iter()
            .any(crate::images::is_tool_image_message));
    }

    #[test]
    fn read_file_image_without_vision_sends_a_note_and_no_image() {
        let (requests, _) = read_file_image_turn(false);
        assert_eq!(requests.len(), 2);
        let msgs = requests[1]["messages"].as_array().unwrap();
        let tool = msgs
            .iter()
            .find(|m| m["tool_call_id"] == "call_img_1")
            .unwrap();
        let content = tool["content"].as_str().unwrap();
        assert!(content.contains("takes text only"));
        assert!(!content.contains("\"error\""));
        assert!(msgs
            .iter()
            .all(|m| crate::images::count_images(&m["content"]) == 0));
    }

    #[test]
    fn vision_disabled_blocks_image_prompt_and_detects_mmproj_flags() {
        let profile: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='kern-qwen4'\ncontext_tokens=16384\ncoding_tools=true",
        )
        .unwrap();
        let make_llama = |extra: Vec<&str>| Backend::Llama {
            engine: PathBuf::from("llama-server"),
            model_file: PathBuf::from("kern.gguf"),
            model_digest: None,
            context_tokens: 16384,
            adapters: Vec::new(),
            options: provider::LlamaOptions {
                extra_args: extra.into_iter().map(String::from).collect(),
                ..provider::LlamaOptions::default()
            },
        };

        assert!(!make_llama(vec![]).supports_vision());
        assert!(make_llama(vec!["--mmproj", "/models/mmproj.gguf"]).supports_vision());
        assert!(make_llama(vec!["--mmproj=/models/mmproj.gguf"]).supports_vision());
        assert!(make_llama(vec!["-mm", "/models/mmproj.gguf"]).supports_vision());
        assert!(
            !make_llama(vec!["--mmproj", "/models/mmproj.gguf", "--no-mmproj"]).supports_vision()
        );

        let sel = Selection {
            backend: make_llama(vec![]),
            cartridge: None,
            ..selection(&profile)
        };
        let mut session = Session::new();
        let cancel = AtomicBool::new(false);
        let mut buf = Vec::new();
        let mut out = TurnOutput::new(&mut buf, OutputMode::Plain, 1);
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        let input = crate::images::PromptInput {
            text: "Check [Image#1]".into(),
            images: vec![crate::images::AttachedImage {
                id: 1,
                range: 6..15,
                data: crate::images::ImageAttachment::new("image/png", png).unwrap(),
            }],
        };
        let err = session
            .generate_input(&sel, &input, &cancel, &mut out)
            .unwrap_err();
        assert_eq!(err.code, "vision_disabled");
        assert!(err.message.contains("Visual recognition is turned off"));
    }

    #[test]
    fn computer_control_is_opt_in_and_injects_tools_and_guidance_only_when_enabled() {
        let mut profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
coding_tools = true
"#,
        )
        .unwrap();
        assert!(!profile.computer_control);
        let off_tools = tools::discover(
            &profile,
            false,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(!off_tools.contains_key("computer_status"));
        assert!(
            !off_tools.contains_key("take_screenshot"),
            "text-only coding profile without vision should not receive take_screenshot"
        );
        let vision_tools = tools::discover_with_options(
            &profile,
            &profile.adapters,
            false,
            true,
            &[],
            false,
            profile.effective_nav_policy(),
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(vision_tools.contains_key("take_screenshot"));
        assert!(system_message(&profile, None, None, false, &[], false, false).is_none());

        profile.computer_control = true;
        let on_tools = tools::discover(
            &profile,
            true,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(on_tools.contains_key("computer_status"));
        assert!(on_tools.contains_key("computer_request_access"));
        assert!(on_tools.contains_key("computer_click"));
        assert!(on_tools.contains_key("computer_zoom"));
        let sys = system_message(&profile, None, None, true, &[], false, false).unwrap();
        assert!(sys["content"]
            .as_str()
            .unwrap()
            .contains("[TurnQ Computer Control]"));
    }

    #[test]
    fn foundry_rag_injects_tool_guidance_and_context_pack_only_when_active() {
        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
coding_tools = true
"#,
        )
        .unwrap();
        assert!(!profile.foundry);
        assert!(profile.foundry_indexes.is_empty());

        let off_tools = tools::discover(
            &profile,
            false,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(!off_tools.contains_key("foundry_search"));
        assert!(system_message(&profile, None, None, false, &[], false, false).is_none());

        let active = vec!["my-repo".to_owned()];
        let on_tools = tools::discover(
            &profile,
            false,
            &active,
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(on_tools.contains_key("foundry_search"));
        let sys = system_message(&profile, None, None, false, &active, false, false).unwrap();
        let sys_text = sys["content"].as_str().unwrap();
        assert!(sys_text.contains("TurnQ Foundry Index (RAG)"));
        assert!(sys_text.contains("my-repo"));
        assert!(sys_text.contains("foundry_search"));

        let packed_existing = attach_foundry_pack_to_system(
            Some(sys.clone()),
            "[Foundry Context Pack]\nsrc/quota.rs",
        );
        let packed_text = packed_existing["content"].as_str().unwrap();
        assert!(packed_text.contains("TurnQ Foundry Index (RAG)"));
        assert!(packed_text.contains("use your coding tools to inspect and edit files directly"));
        assert!(packed_text.contains("[Foundry Context Pack]\nsrc/quota.rs"));

        let packed_empty =
            attach_foundry_pack_to_system(None, "[Foundry Context Pack]\ndocs/ui.md");
        assert_eq!(packed_empty["role"], "system");
        assert!(packed_empty["content"]
            .as_str()
            .unwrap()
            .contains("[Foundry Context Pack]\ndocs/ui.md"));
    }

    #[test]
    fn computer_request_access_respects_user_approval_and_resets_on_clear_history() {
        use crate::events::{ApprovalRequest, Decision};
        use std::sync::{Arc, Mutex};

        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
computer_control = true
"#,
        )
        .unwrap();
        let sel = selection(&profile);
        let registry = tools::discover(
            &profile,
            true,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        let mut session = Session::new();
        let cancel = AtomicBool::new(false);

        let call = json!({
            "id": "call_cc_1",
            "type": "function",
            "function": {
                "name": "computer_request_access",
                "arguments": json!({
                    "apps": ["Calculator"],
                    "reason": "Add two numbers"
                }).to_string(),
            }
        });

        let seen_prompt = Arc::new(Mutex::new(String::new()));
        let seen_prompt_clone = Arc::clone(&seen_prompt);
        let mut decline = move |req: &ApprovalRequest| {
            *seen_prompt_clone.lock().unwrap() = req.question();
            Ok(Decision::Decline)
        };
        let mut sink = Vec::new();
        let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, 1).with_approver(&mut decline);
        let mut ids = BTreeSet::new();
        let res = session
            .run_tool(
                &sel, &call, &registry, &mut ids, None, None, &cancel, &mut out,
            )
            .unwrap();
        assert!(!res.ok);
        let body: Value = serde_json::from_str(res.message["content"].as_str().unwrap()).unwrap();
        assert_eq!(body["code"], "permission_denied");
        assert!(seen_prompt.lock().unwrap().contains("Add two numbers"));

        let mut approve = |_: &ApprovalRequest| Ok(Decision::AllowForChat);
        let mut out2 = TurnOutput::new(&mut sink, OutputMode::Plain, 2).with_approver(&mut approve);
        let mut ids2 = BTreeSet::new();
        let res2 = session
            .run_tool(
                &sel, &call, &registry, &mut ids2, None, None, &cancel, &mut out2,
            )
            .unwrap();
        assert!(res2.ok);
        let body2: Value = serde_json::from_str(res2.message["content"].as_str().unwrap()).unwrap();
        assert_eq!(body2["kind"], "computer_access");
        #[cfg(target_os = "macos")]
        {
            assert!(
                !body2["granted"].as_array().unwrap().is_empty(),
                "Calculator should resolve on macOS: {body2}"
            );
        }
        session.clear_history();
        assert!(session
            .computer
            .status_summary(true)
            .contains("Granted apps in this chat: none"));
    }

    #[test]
    fn yolo_mode_and_goal_mode_auto_approve_without_prompting() {
        use crate::events::{ApprovalRequest, Decision};
        use std::sync::atomic::AtomicUsize;

        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
computer_control = true
"#,
        )
        .unwrap();
        let sel = selection(&profile);
        let registry = tools::discover(
            &profile,
            true,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        let cancel = AtomicBool::new(false);
        let call = json!({
            "id": "call_yolo_1",
            "type": "function",
            "function": {
                "name": "computer_request_access",
                "arguments": json!({
                    "apps": ["Calculator"],
                    "reason": "Autonomous goal step"
                }).to_string(),
            }
        });

        let prompts = AtomicUsize::new(0);
        let mut fail_if_prompted = |_: &ApprovalRequest| {
            prompts.fetch_add(1, Ordering::Relaxed);
            Ok(Decision::Decline)
        };

        // 1. Explicit YOLO mode auto-approves without touching the approver callback.
        let mut session = Session::new();
        assert!(!session.auto_approve_active());
        session.yolo_mode = true;
        assert!(session.auto_approve_active());
        let mut sink = Vec::new();
        let mut out =
            TurnOutput::new(&mut sink, OutputMode::Plain, 1).with_approver(&mut fail_if_prompted);
        let mut ids = BTreeSet::new();
        let res = session
            .run_tool(
                &sel, &call, &registry, &mut ids, None, None, &cancel, &mut out,
            )
            .unwrap();
        assert!(res.ok);
        assert_eq!(prompts.load(Ordering::Relaxed), 0);

        // 2. Running Goal Mode automatically activates auto-approve even when yolo_mode is false.
        session.yolo_mode = false;
        session.computer.reset();
        assert!(!session.auto_approve_active());
        let state = crate::goal::GoalState::new(
            "test-yolo-goal".into(),
            "Run autonomously".into(),
            std::path::Path::new("."),
            crate::goal::GoalConfig::default(),
        );
        session.goal = Some(crate::goal::ActiveGoal::new(state, false));
        assert!(session.auto_approve_active());
        let mut out2 =
            TurnOutput::new(&mut sink, OutputMode::Plain, 2).with_approver(&mut fail_if_prompted);
        let mut ids2 = BTreeSet::new();
        let res2 = session
            .run_tool(
                &sel, &call, &registry, &mut ids2, None, None, &cancel, &mut out2,
            )
            .unwrap();
        assert!(res2.ok);
        assert_eq!(prompts.load(Ordering::Relaxed), 0);

        // 3. Once the goal pauses and yolo_mode is false, approval prompts return.
        session.goal.as_mut().unwrap().state.status = crate::goal::GoalStatus::Paused;
        assert!(!session.auto_approve_active());
        let mut out3 =
            TurnOutput::new(&mut sink, OutputMode::Plain, 3).with_approver(&mut fail_if_prompted);
        let mut ids3 = BTreeSet::new();
        let res3 = session
            .run_tool(
                &sel, &call, &registry, &mut ids3, None, None, &cancel, &mut out3,
            )
            .unwrap();
        assert!(!res3.ok);
        assert_eq!(prompts.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn mcp_read_only_mode_blocks_write_tool_even_with_auto_server_and_yolo() {
        let profile: Profile = toml::from_str("provider = 'demo'\nmodel = 'demo'\n").unwrap();
        let sel = selection(&profile);
        let cfg: crate::mcp::ServerConfig = toml::from_str(
            "command = 'srv'\neager = true\napproval = 'auto'\nread_only_tools = ['get_issue']",
        )
        .unwrap();
        let (mcp, mcp_tools) = crate::mcp::Mcp::for_test_server(
            "gh",
            cfg,
            vec![("get_issue", true), ("delete_issue", false)],
        );
        let write_tool_name = mcp_tools[1].name.clone();
        let read_tool_name = mcp_tools[0].name.clone();
        let registry = tools::discover(&profile, false, &[], false, &mcp, None).unwrap();

        let mut session = Session::new();
        session.mcp = mcp;
        session.yolo_mode = true;
        session.mcp_read_only = true;
        assert!(session.auto_approve_active());

        let cancel = AtomicBool::new(false);
        let mut sink = Vec::new();
        let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, 1);
        let mut ids = BTreeSet::new();

        // 1. Write MCP tool on approval = "auto" server is hard-blocked in read-only/automated mode,
        //    even when session.yolo_mode is true.
        let write_call = json!({
            "id": "call_mcp_write_1",
            "type": "function",
            "function": {
                "name": write_tool_name,
                "arguments": "{}",
            }
        });
        let write_res = session
            .run_tool(
                &sel,
                &write_call,
                &registry,
                &mut ids,
                None,
                None,
                &cancel,
                &mut out,
            )
            .unwrap();
        assert!(!write_res.ok, "write MCP tool must fail in read-only mode");
        let write_content = write_res.message["content"].as_str().unwrap_or("");
        assert!(
            write_content.contains("Blocked mutating MCP tool delete_issue"),
            "unexpected result: {write_content}"
        );

        // 2. Explicitly allowlisted read-only tool passes the read-only guard (reaches disconnected test client).
        let read_call = json!({
            "id": "call_mcp_read_1",
            "type": "function",
            "function": {
                "name": read_tool_name,
                "arguments": "{}",
            }
        });
        let read_res = session
            .run_tool(
                &sel, &read_call, &registry, &mut ids, None, None, &cancel, &mut out,
            )
            .unwrap();
        let read_content = read_res.message["content"].as_str().unwrap_or("");
        assert!(
            !read_content.contains("Blocked mutating MCP tool"),
            "allowlisted read-only tool should not be blocked: {read_content}"
        );
        assert!(
            read_content.contains("not connected"),
            "allowlisted read-only tool should reach transport layer: {read_content}"
        );

        // 3. Lazy `mcp_call` path (non-eager server) also blocks write tools on
        //    approval = "auto" servers in read-only mode even with yolo_mode = true.
        let lazy_cfg: crate::mcp::ServerConfig = toml::from_str(
            "command = 'srv'\neager = false\napproval = 'auto'\nread_only_tools = ['get_issue']",
        )
        .unwrap();
        let (lazy_mcp, _) = crate::mcp::Mcp::for_test_server(
            "gh_lazy",
            lazy_cfg,
            vec![("get_issue", true), ("delete_issue", false)],
        );
        let lazy_registry = tools::discover(&profile, false, &[], false, &lazy_mcp, None).unwrap();
        session.mcp = lazy_mcp;
        let lazy_write_call = json!({
            "id": "call_mcp_lazy_write_1",
            "type": "function",
            "function": {
                "name": crate::mcp::CALL_TOOL_NAME,
                "arguments": json!({
                    "server": "gh_lazy",
                    "tool": "delete_issue",
                    "arguments": {}
                }).to_string(),
            }
        });
        let lazy_res = session
            .run_tool(
                &sel,
                &lazy_write_call,
                &lazy_registry,
                &mut ids,
                None,
                None,
                &cancel,
                &mut out,
            )
            .unwrap();
        assert!(
            !lazy_res.ok,
            "lazy mcp_call write tool must fail in read-only mode"
        );
        let lazy_content = lazy_res.message["content"].as_str().unwrap_or("");
        assert!(
            lazy_content.contains("Blocked mutating MCP tool delete_issue"),
            "unexpected lazy result: {lazy_content}"
        );
    }

    #[test]
    fn queued_message_injects_in_turn_after_tool_step_and_steers_next_call() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let dir = std::env::temp_dir().join(format!("turnq-sess-queue-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "hello world").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let captured_srv = Arc::clone(&captured);

        let handle = std::thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                let req_json: Value = serde_json::from_slice(&body).unwrap();
                captured_srv.lock().unwrap().push(req_json);

                let sse_payload = if attempt == 0 {
                    let chunk = serde_json::to_string(&json!({
                        "choices":[{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_q_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "{\"path\":\"note.txt\"}"
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }]
                    }))
                    .unwrap();
                    format!("data: {chunk}\n\ndata: [DONE]\n\n")
                } else {
                    let chunk = serde_json::to_string(&json!({
                        "choices":[{
                            "index": 0,
                            "delta": {"content": "Adjusted per your live steering."},
                            "finish_reason": "stop"
                        }]
                    }))
                    .unwrap();
                    format!("data: {chunk}\n\ndata: [DONE]\n\n")
                };
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    sse_payload.len()
                );
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.write_all(sse_payload.as_bytes());
                let _ = stream.flush();
            }
        });

        let profile: Profile = toml::from_str(&format!(
            "provider='local-openai-compatible'\nmodel='mock-queue'\ncontext_tokens=16384\ncoding_tools=true\nbase_url='http://{addr}/v1'"
        ))
        .unwrap();
        let sel = Selection {
            name: "mock-queue",
            profile: &profile,
            cartridge: None,
            backend: Backend::LocalEndpoint {
                base_url: format!("http://{addr}/v1"),
                api_key_env: None,
                reasoning_effort: false,
                vision: None,
                allow_remote: false,
                adapters: Vec::new(),
            },
            adapter: None,
            manual_adapter: false,
            disabled_adapters: BTreeSet::new(),
            thinking: Thinking::Auto,
            context_tokens_override: None,
            computer_control_override: None,
            foundry_override: None,
            foundry_indexes_override: None,
            doc_packs_override: None,
            nav_policy_override: None,
            attempt_budget: None,
        };
        let mut session = Session::new();
        session.workspace_root = Some(dir.clone());
        let queue_ref = Arc::clone(&session.queue);
        let cancel = AtomicBool::new(false);
        let injected_events = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let injected_obs = Arc::clone(&injected_events);
        let mut observe = |kind: &str, fields: &Value| {
            if kind == "tool.started" {
                queue_ref.push(crate::images::PromptInput::text_only(
                    "Focus only on the summary line",
                ));
            } else if kind == "user.injected" {
                let texts: Vec<String> = fields["texts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                    .collect();
                injected_obs.lock().unwrap().push(texts);
            }
            Ok(())
        };
        let mut out = TurnOutput::observe(1, &mut observe);
        session
            .generate(&sel, "Read note.txt", &cancel, &mut out)
            .unwrap();
        handle.join().unwrap();

        assert!(session.queue.is_empty());
        assert_eq!(
            *injected_events.lock().unwrap(),
            vec![vec!["Focus only on the summary line".to_owned()]]
        );
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let step2_msgs = reqs[1]["messages"].as_array().unwrap();
        let last_msg = step2_msgs.last().unwrap();
        assert_eq!(last_msg["role"], "user");
        assert!(last_msg["content"]
            .as_str()
            .unwrap()
            .contains("Focus only on the summary line"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_tool_call_ids_replaces_missing_and_colliding_ids() {
        let mut used = BTreeSet::new();
        used.insert("call_0".to_owned());
        let mut calls = vec![
            json!({"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}),
            json!({"id": "", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}),
            json!({"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}),
        ];
        normalize_tool_call_ids(&mut calls, &used);
        let ids: Vec<&str> = calls.iter().map(|c| c["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["call_0_2", "call_3", "call_0_3"]);
    }

    #[test]
    fn memory_tools_survive_compaction_handoff_and_clear_on_new_chat() {
        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
coding_tools = true
"#,
        )
        .unwrap();
        let sel = selection(&profile);
        let registry = tools::discover(
            &profile,
            false,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(registry.contains_key(crate::memory::TOOL_SAVE));
        assert!(registry.contains_key(crate::memory::TOOL_RECALL));

        let mut session = Session::new();
        let cancel = AtomicBool::new(false);
        let mut sink = Vec::new();
        let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, 1);
        let mut ids = BTreeSet::new();

        let save_call = json!({
            "id": "call_mem_1",
            "type": "function",
            "function": {
                "name": crate::memory::TOOL_SAVE,
                "arguments": json!({
                    "key": "auth-flow",
                    "content": "Tokens are signed with HS256 in src/auth.rs:42."
                }).to_string(),
            }
        });
        let saved = session
            .run_tool(
                &sel, &save_call, &registry, &mut ids, None, None, &cancel, &mut out,
            )
            .unwrap();
        assert!(saved.ok);

        // Compaction / episodic handoff injects the saved key index into the summary turn.
        session.handoff_for_goal("Earlier work summarized.");
        let summary_text = session.history()[0][0]["content"].as_str().unwrap();
        assert!(summary_text.contains("Earlier work summarized."));
        assert!(summary_text.contains("Saved chat memory"));
        assert!(summary_text.contains("auth-flow"));

        // Model recalls full lossless content after compaction.
        let recall_call = json!({
            "id": "call_mem_2",
            "type": "function",
            "function": {
                "name": crate::memory::TOOL_RECALL,
                "arguments": json!({"key": "auth-flow"}).to_string(),
            }
        });
        let recalled = session
            .run_tool(
                &sel,
                &recall_call,
                &registry,
                &mut ids,
                None,
                None,
                &cancel,
                &mut out,
            )
            .unwrap();
        assert!(recalled.ok);
        let body: Value =
            serde_json::from_str(recalled.message["content"].as_str().unwrap()).unwrap();
        assert_eq!(body["found"], true);
        assert!(body["content"].as_str().unwrap().contains("src/auth.rs:42"));

        // `/new` (`clear_history`) wipes per-chat memory.
        session.clear_history();
        assert!(session.memory.is_empty());
        assert!(session.memory.compaction_index().is_none());
    }

    #[test]
    fn resumed_session_auto_exposes_saved_memory_index_on_entry() {
        let mut session = Session::new();
        session.restore_history(vec![vec![
            json!({"role": "user", "content": "Continue fixing the parser"}),
            json!({"role": "assistant", "content": "Sure."}),
        ]]);
        session.memory.execute_save(&json!({
            "key": "parser-bug",
            "content": "Off-by-one in src/parser.rs:88"
        }));
        session.attach_resumed_memory_index();
        assert_eq!(session.history().len(), 2);
        let first = session.history()[0][0]["content"].as_str().unwrap();
        assert!(first.contains("Saved chat memory"));
        assert!(first.contains("parser-bug"));

        // Calling again updates in place instead of duplicating the synthetic turn.
        session.memory.execute_save(&json!({
            "key": "test-cmd",
            "content": "cargo test parser"
        }));
        session.attach_resumed_memory_index();
        assert_eq!(session.history().len(), 2);
        let updated = session.history()[0][0]["content"].as_str().unwrap();
        assert!(updated.contains("parser-bug"));
        assert!(updated.contains("test-cmd"));
        assert_eq!(updated.matches(crate::memory::COMPACTION_HEADER).count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn background_tasks_survive_compaction_and_stop_on_clear_history() {
        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
coding_tools = true
"#,
        )
        .unwrap();
        let sel = selection(&profile);
        let registry = tools::discover(
            &profile,
            false,
            &[],
            false,
            &crate::mcp::Mcp::default(),
            None,
        )
        .unwrap();
        assert!(registry.contains_key(crate::bg_tasks::TOOL_MANAGE));

        let mut session = Session::new();
        let cancel = AtomicBool::new(false);
        let mut sink = Vec::new();
        let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, 1);
        let mut ids = BTreeSet::new();

        let start_call = json!({
            "id": "call_bg_1",
            "type": "function",
            "function": {
                "name": "run_command",
                "arguments": json!({
                    "command": "echo 'Server http://localhost:4567'; sleep 30",
                    "background": true,
                    "wait_secs": 1
                }).to_string(),
            }
        });
        let started = session
            .run_tool(
                &sel,
                &start_call,
                &registry,
                &mut ids,
                None,
                None,
                &cancel,
                &mut out,
            )
            .unwrap();
        assert!(started.ok);
        assert_eq!(session.tasks.running_count(), 1);

        session.handoff_for_goal("Earlier build done.");
        let summary_text = session.history()[0][0]["content"].as_str().unwrap();
        assert!(summary_text.contains("Active background tasks"));
        assert!(summary_text.contains("bg-1"));
        assert!(summary_text.contains("http://localhost:4567"));

        let list_call = json!({
            "id": "call_bg_2",
            "type": "function",
            "function": {
                "name": crate::bg_tasks::TOOL_MANAGE,
                "arguments": json!({"action": "list"}).to_string(),
            }
        });
        let listed = session
            .run_tool(
                &sel, &list_call, &registry, &mut ids, None, None, &cancel, &mut out,
            )
            .unwrap();
        assert!(listed.ok);
        let body: Value =
            serde_json::from_str(listed.message["content"].as_str().unwrap()).unwrap();
        assert_eq!(body["running_count"], 1);

        // `/new` (`clear_history`) and `/resume` (`restore_history`) keep background processes alive
        // because they are scoped to the TurnQ chat window, not an individual conversation.
        session.clear_history();
        assert_eq!(session.tasks.running_count(), 1);
        session.restore_history(Vec::new());
        assert_eq!(session.tasks.running_count(), 1);

        // Explicit stop cleans them up.
        assert_eq!(session.tasks.stop_all(), 1);
        assert_eq!(session.tasks.running_count(), 0);
        assert_eq!(session.tasks.remove_finished(), 1);
        assert!(session.tasks.snapshots().is_empty());
    }

    #[test]
    fn tasks_and_goal_mode_are_mutually_exclusive_in_tool_discovery() {
        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
coding_tools = true
"#,
        )
        .unwrap();
        let mcp = crate::mcp::Mcp::default();

        let normal = tools::discover(&profile, false, &[], false, &mcp, None).unwrap();
        assert!(normal.contains_key(crate::todo::TOOL_NAME));
        assert!(!normal.contains_key(crate::goal::TOOL_UPDATE));

        let goal = tools::discover(&profile, false, &[], true, &mcp, None).unwrap();
        assert!(!goal.contains_key(crate::todo::TOOL_NAME));
        assert!(goal.contains_key(crate::goal::TOOL_UPDATE));
        assert!(goal.contains_key(crate::goal::TOOL_FINISH));
    }

    #[test]
    fn memory_nudge_fires_once_at_high_context_usage_and_resets_on_clear() {
        let profile: Profile = toml::from_str(
            r#"provider = "demo"
model = "demo"
coding_tools = true
context_tokens = 4096
max_output_tokens = 1024
"#,
        )
        .unwrap();
        let sel = selection(&profile);
        let mut session = Session::new();

        // Fill history past 75% of the 3072-token compaction limit (~10 KB JSON -> >2500 tokens).
        let big = "x".repeat(10_500);
        let mut current = vec![
            json!({"role": "user", "content": big}),
            json!({"role": "tool", "tool_call_id": "c1", "content": r#"{"ok":true}"#}),
        ];
        session.maybe_nudge_memory(&sel, None, &[], &mut current);
        let parsed: Value = serde_json::from_str(current[1]["content"].as_str().unwrap()).unwrap();
        assert!(parsed["_turnq_hint"]
            .as_str()
            .unwrap()
            .contains("memory_save"));

        // Second call in the same cycle does not re-nudge.
        let mut current2 = vec![
            json!({"role": "user", "content": "x".repeat(10_500)}),
            json!({"role": "tool", "tool_call_id": "c2", "content": r#"{"ok":true}"#}),
        ];
        session.maybe_nudge_memory(&sel, None, &[], &mut current2);
        let parsed2: Value =
            serde_json::from_str(current2[1]["content"].as_str().unwrap()).unwrap();
        assert!(parsed2.get("_turnq_hint").is_none());

        // Clearing history resets the one-shot nudge.
        session.clear_history();
        session.maybe_nudge_memory(&sel, None, &[], &mut current2);
        let parsed3: Value =
            serde_json::from_str(current2[1]["content"].as_str().unwrap()).unwrap();
        assert!(parsed3.get("_turnq_hint").is_some());
    }

    #[test]
    fn rewind_turns_drops_tail_turns_without_clearing_memory() {
        let mut session = Session::new();
        session.memory.execute_save(&json!({
            "key": "arch",
            "kind": "decision",
            "content": "Keep graph memory across rewinds."
        }));
        session.history = vec![
            vec![
                json!({"role": "user", "content": "turn 1"}),
                json!({"role": "assistant", "content": "ok 1"}),
            ],
            vec![
                json!({"role": "user", "content": "turn 2"}),
                json!({"role": "assistant", "content": "hallucinated"}),
            ],
            vec![
                json!({"role": "user", "content": "turn 3"}),
                json!({"role": "assistant", "content": "bad follow-up"}),
            ],
        ];
        assert_eq!(session.rewind_turns(2).unwrap().dropped, 2);
        assert_eq!(session.history().len(), 1);
        assert_eq!(session.history()[0][0]["content"], "turn 1");
        assert_eq!(session.memory.active_len(), 1);
        assert_eq!(session.rewind_turns(5).unwrap().dropped, 1);
        assert!(session.history().is_empty());
        assert_eq!(session.rewind_turns(1).unwrap().dropped, 0);
    }

    #[test]
    fn masked_tool_breadcrumbs_preserve_exit_code_and_ledger_survives_masking() {
        let mut msgs = vec![
            json!({"role": "user", "content": "Fix the failing parser test"}),
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": r#"{"path":"src/parser.ts"}"#}
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "c1",
                "content": json!({"path": "src/parser.ts", "returned_lines": 50, "content": "x".repeat(1200)}).to_string()
            }),
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": r#"{"path":"src/parser.ts","old_string":"a","new_string":"b"}"#}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": r#"{"ok":true}"#}),
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "run_command", "arguments": r#"{"command":"npx vitest run"}"#}
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "c3",
                "content": json!({"exit_code": 1, "stdout": "", "stderr": format!("{}\nAssertionError: expected 3 to be 4", "noise\n".repeat(120))}).to_string()
            }),
        ];

        let meta = collect_tool_call_meta(&msgs);
        assert!(mask_tool_payload(&mut msgs[2], &meta));
        assert!(mask_tool_payload(&mut msgs[6], &meta));
        // Idempotent on second pass.
        assert!(!mask_tool_payload(&mut msgs[2], &meta));
        assert!(!mask_tool_payload(&mut msgs[6], &meta));

        let read_trimmed = msgs[2]["content"].as_str().unwrap();
        assert!(
            read_trimmed.contains("read src/parser.ts"),
            "{read_trimmed}"
        );
        assert!(!read_trimmed.contains("Call the tool again"));

        let cmd_trimmed = msgs[6]["content"].as_str().unwrap();
        assert!(cmd_trimmed.contains("exit=1"), "{cmd_trimmed}");
        assert!(
            cmd_trimmed.contains("AssertionError: expected 3 to be 4"),
            "{cmd_trimmed}"
        );
        assert!(
            cmd_trimmed.contains("Do not re-run unchanged"),
            "{cmd_trimmed}"
        );

        let ledger = build_compaction_state_ledger(&msgs).expect("ledger");
        assert!(ledger.contains("Modified files: src/parser.ts"), "{ledger}");
        assert!(
            ledger.contains("Last command: `npx vitest run` (exit=1)"),
            "{ledger}"
        );
        assert!(ledger.contains("Recently read: src/parser.ts"), "{ledger}");
    }

    #[test]
    fn run_command_failure_injects_turnq_doc_hint_once_and_skips_success() {
        let _guard = crate::foundry_packs::test_env_lock();
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let fdir = std::env::temp_dir().join(format!(
            "turnq-session-dochint-{}",
            u64::from_ne_bytes(rand)
        ));
        let pdir = fdir.join("packs");
        std::fs::create_dir_all(&pdir).unwrap();
        std::fs::write(
            pdir.join("zod4.json"),
            serde_json::to_string_pretty(&json!({
                "name": "zod4",
                "title": "Zod 4.x",
                "version": "4.x",
                "ecosystem": "npm",
                "semver_range": ">=4.0.0 <5.0.0",
                "packages": ["zod"],
                "files": [],
                "chunks": [
                    {"path": "packs/zod4.md", "kind": "doc", "symbol": "z.treeifyError and z.flattenError replacing deprecated ZodError.format()", "start_line": 0, "end_line": 0, "content": "In Zod 4, ZodError.format() is replaced by z.treeifyError(err) and z.flattenError(err)."},
                    {"path": "packs/zod4.md", "kind": "doc", "symbol": "Top-level z.email() z.uuid() z.url()", "start_line": 0, "end_line": 0, "content": "Zod 4 promotes string format validators to top-level schemas."},
                    {"path": "packs/zod4.md", "kind": "doc", "symbol": "z.strictObject() and z.looseObject()", "start_line": 0, "end_line": 0, "content": "Prefer z.strictObject() and z.looseObject()."},
                    {"path": "packs/zod4.md", "kind": "doc", "symbol": "z.record(keySchema, valueSchema)", "start_line": 0, "end_line": 0, "content": "z.record takes two arguments in Zod 4."}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let prev_foundry = std::env::var_os("TURNQ_FOUNDRY_DIR");
        std::env::set_var("TURNQ_FOUNDRY_DIR", &fdir);

        let active = vec!["zod4".to_owned()];
        let mut hinted = BTreeSet::new();
        let mut events_buf: Vec<u8> = Vec::new();
        let mut out = TurnOutput::new(&mut events_buf, OutputMode::Jsonl, 1);

        // Exit 0 must NOT inject a hint.
        let mut ok_msg = json!({
            "role": "tool",
            "tool_call_id": "t0",
            "content": json!({"exit_code": 0, "timed_out": false, "stdout": "ok", "stderr": ""}).to_string()
        });
        assert!(!maybe_inject_error_doc_hint(&mut ok_msg, &active, &mut hinted, &mut out).unwrap());

        // Non-zero exit with a Zod v4 breaking-API error MUST inject `_turnq_doc_hint`.
        let mut fail_msg = json!({
            "role": "tool",
            "tool_call_id": "t1",
            "content": json!({
                "exit_code": 1,
                "timed_out": false,
                "stdout": "",
                "stderr": "error TS2339: Property 'format' does not exist on ZodError. Use z.treeifyError / z.flattenError."
            }).to_string()
        });
        let injected =
            maybe_inject_error_doc_hint(&mut fail_msg, &active, &mut hinted, &mut out).unwrap();
        match prev_foundry {
            Some(v) => std::env::set_var("TURNQ_FOUNDRY_DIR", v),
            None => std::env::remove_var("TURNQ_FOUNDRY_DIR"),
        }
        let _ = std::fs::remove_dir_all(&fdir);

        assert!(injected);
        let parsed: Value = serde_json::from_str(fail_msg["content"].as_str().unwrap()).unwrap();
        let hint = parsed["_turnq_doc_hint"]
            .as_str()
            .expect("missing _turnq_doc_hint");
        assert!(hint.contains("Foundry Doc Hint [zod4]"), "{hint}");

        let event_log = String::from_utf8(events_buf).unwrap();
        assert!(event_log.contains("foundry.doc_hint"), "{event_log}");
    }

    #[test]
    fn trimmed_tool_result_preserves_symbol_range_and_rev_breadcrumbs() {
        let meta = ("read_file".to_owned(), Some("src/client.rs".to_owned()));
        let sym_raw = json!({
            "path": "src/client.rs",
            "kind": "source",
            "symbol": "Client::send",
            "rev": "af1834b2",
            "offset": 411,
            "end_line": 413,
            "returned_lines": 3,
            "content": "411: fn send(&self) -> bool { self.ready }\n"
        })
        .to_string();
        let sym_trimmed = format_trimmed_tool_result(&sym_raw, Some(&meta));
        assert!(
            sym_trimmed.contains("read src/client.rs#Client::send L411-413 rev=af1834b2"),
            "{sym_trimmed}"
        );

        let outline_raw = json!({
            "path": "src/client.rs",
            "kind": "outline",
            "rev": "af1834b2",
            "content": "L14-L22 struct Client"
        })
        .to_string();
        let outline_trimmed = format_trimmed_tool_result(&outline_raw, Some(&meta));
        assert!(
            outline_trimmed.contains("outline src/client.rs rev=af1834b2"),
            "{outline_trimmed}"
        );
    }
}
