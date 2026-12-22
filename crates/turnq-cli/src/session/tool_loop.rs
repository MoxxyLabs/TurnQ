//! Progress guard for tool-calling turns.
//!
//! Instead of cutting a turn off after a fixed number of steps, this tracks
//! recent tool steps in a bounded window and catches real doom loops:
//! - repeating the exact same step or short cycle with identical results,
//! - repeating the exact same step or short cycle even when results vary
//!   (for example timestamps),
//! - consecutive steps where every tool call fails without progress.
use crate::config::Thinking;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;

const MAX_RECENT_STEPS: usize = 32;
const EXACT_CYCLE_MAX_PERIOD: usize = 4;
const EXACT_CYCLE_REPEATS: usize = 4;
const POLLING_EXACT_CYCLE_REPEATS: usize = 8;
const CALL_ONLY_CYCLE_MAX_PERIOD: usize = 3;
const CALL_ONLY_CYCLE_REPEATS: usize = 8;
const INTENT_CYCLE_MAX_PERIOD: usize = 3;
const INTENT_CYCLE_REPEATS: usize = 5;
const SAME_SEARCH_OUTPUT_REPEATS: usize = 6;
const EMPTY_SEARCH_STREAK_LIMIT: usize = 10;
const MAX_CONSECUTIVE_SEARCH_STEPS: usize = 24;
const SAME_READ_CONTENT_REPEATS: usize = 6;
const SAME_OUTLINE_REPEATS: usize = 2;
const SAME_FILE_MISSING_SYMBOL_STREAK: usize = 2;
const MAX_STEERS: usize = 4;
const PRODUCTIVE_STEPS_TO_RESET_STEERS: usize = 3;
const MAX_CONSECUTIVE_HARD_ERROR_STEPS: usize = 10;
const MAX_CONSECUTIVE_FAILED_STEPS: usize = 16;
const MAX_COMPACTION_RESETS: usize = 6;

type Fingerprint = [u8; 32];

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Action {
    Run,
    Steer(&'static str),
    /// A steer after steps that only repeated an earlier one, calls and results
    /// alike: the newest `steps` completed steps can be dropped.
    Rewind {
        steps: usize,
        message: &'static str,
    },
    Stop(&'static str),
}

pub(super) struct ToolOutcome<'a> {
    pub(super) content: &'a str,
    pub(super) ok: bool,
    pub(super) hard_error: bool,
}

#[derive(Clone, Copy)]
struct StepRecord {
    calls: Fingerprint,
    intent: Fingerprint,
    has_normalized_intent: bool,
    results: Fingerprint,
}

#[derive(Default)]
pub(super) struct ToolLoopGuard {
    recent: VecDeque<StepRecord>,
    steered_hashes: Vec<Fingerprint>,
    steered_intents: Vec<Fingerprint>,
    steered_search_spin: bool,
    steered_read_path: Option<Fingerprint>,
    steers: usize,
    productive_steps_since_steer: usize,
    hard_error_streak: usize,
    failed_streak: usize,
    search_streak: usize,
    empty_search_streak: usize,
    last_search_output: Option<Fingerprint>,
    same_search_output_streak: usize,
    last_read_payload: Option<(Fingerprint, Fingerprint)>,
    same_read_payload_streak: usize,
    last_outline_path: Option<Fingerprint>,
    same_outline_streak: usize,
    steered_outline_path: Option<Fingerprint>,
    last_missing_symbol: Option<(Fingerprint, Fingerprint)>,
    steered_missing_symbol: Option<(Fingerprint, Fingerprint)>,
    last_missing_symbol_file: Option<Fingerprint>,
    same_file_missing_symbol_streak: usize,
    steered_missing_symbol_file: Option<Fingerprint>,
    compaction_resets: usize,
}

const MAX_RECOVERIES: usize = 2;
pub(super) const RECOVERY_STEER: &str = "Stop repeating the previous approach. \
    Use the evidence already gathered to take a different concrete action, or finish with a brief account of what you verified.";

/// Second chances after a guard would end the turn, shared by the tool loop
/// guard and the repeated text guard.
#[derive(Default)]
pub(super) struct Recovery {
    used: usize,
    quiet_next: bool,
}

impl Recovery {
    pub(super) fn take(&mut self, enabled: bool) -> Option<usize> {
        if !enabled || self.used >= MAX_RECOVERIES {
            return None;
        }
        self.used += 1;
        self.quiet_next = true;
        Some(self.used)
    }

    /// The request right after a recovery runs without thinking.
    pub(super) fn thinking(&mut self, normal: Thinking) -> Thinking {
        if std::mem::take(&mut self.quiet_next) {
            Thinking::Off
        } else {
            normal
        }
    }
}

impl ToolLoopGuard {
    /// Notify the guard that context compaction just masked or summarized older
    /// tool outputs. Clearing stale pre-compaction read/repeat streaks prevents
    /// false `tool_loop` aborts when the model legitimately recovers trimmed
    /// file contents or re-checks state after compaction, while keeping a hard
    /// reset cap so true post-compaction doom loops are still caught.
    pub(super) fn on_compaction(&mut self, summarized: bool) {
        if self.compaction_resets >= MAX_COMPACTION_RESETS {
            return;
        }
        self.compaction_resets += 1;
        self.steered_hashes.clear();
        self.steered_intents.clear();
        self.steered_search_spin = false;
        self.steered_read_path = None;
        self.last_read_payload = None;
        self.same_read_payload_streak = 0;
        self.last_outline_path = None;
        self.same_outline_streak = 0;
        self.steered_outline_path = None;
        self.last_missing_symbol = None;
        self.steered_missing_symbol = None;
        self.last_missing_symbol_file = None;
        self.same_file_missing_symbol_streak = 0;
        self.steered_missing_symbol_file = None;
        if summarized {
            self.recent.clear();
            self.search_streak = 0;
            self.empty_search_streak = 0;
            self.last_search_output = None;
            self.same_search_output_streak = 0;
            if self.hard_error_streak == 0 {
                self.steers = 0;
                self.productive_steps_since_steer = 0;
            } else {
                self.steers = self.steers.saturating_sub(1);
            }
        } else {
            // Keep only the newest unmasked step so masked calls can be recovered
            // once if needed while repeated post-masking loops still trigger.
            while self.recent.len() > 1 {
                self.recent.pop_front();
            }
            self.steers = self.steers.saturating_sub(1);
        }
    }

    /// The session dropped the newest `steps` completed steps after a `Rewind`.
    pub(super) fn rewound(&mut self, steps: usize) {
        let kept = self.recent.len().saturating_sub(steps);
        self.recent.truncate(kept);
    }

    /// Inspect the calls a model just proposed before running them.
    pub(super) fn before_step(&mut self, calls: &[Value]) -> Action {
        let next = hash_calls(calls);
        let (next_intent, has_normalized_intent) = hash_call_intent(calls);
        let is_search = is_search_step(calls);
        let read_path = single_read_path_hash(calls);
        let outline_read_path = single_outline_read_path_hash(calls);
        let symbol_read_key = single_symbol_read_key(calls);

        if !self.steered_hashes.is_empty()
            || !self.steered_intents.is_empty()
            || self.steered_search_spin
            || self.steered_read_path.is_some()
            || self.steered_outline_path.is_some()
            || self.steered_missing_symbol.is_some()
            || self.steered_missing_symbol_file.is_some()
        {
            if self.steered_hashes.contains(&next) {
                return Action::Stop(
                    "The model kept repeating the same tool calls without making progress.",
                );
            }
            if has_normalized_intent && self.steered_intents.contains(&next_intent) {
                return Action::Stop(
                    "The model kept repeating the same search calls with slightly changed options without making progress.",
                );
            }
            if self.steered_search_spin && is_search {
                return Action::Stop(
                    "The model kept running search calls without making progress.",
                );
            }
            if let (Some(steered), Some(proposed)) = (self.steered_read_path, read_path) {
                if steered == proposed {
                    return Action::Stop(
                        "The model kept re-reading the same file without making progress.",
                    );
                }
            }
            if let (Some(steered), Some(proposed)) = (self.steered_outline_path, outline_read_path)
            {
                if steered == proposed {
                    return Action::Stop(
                        "The model kept requesting the same file outline instead of reading a symbol or line range.",
                    );
                }
            }
            if let (Some(steered), Some(proposed)) = (self.steered_missing_symbol, symbol_read_key)
            {
                if steered == proposed {
                    return Action::Stop(
                        "The model kept requesting a missing symbol instead of using offset/limit or grep_files.",
                    );
                }
            }
            if let (Some(steered_file), Some((proposed_file, _))) =
                (self.steered_missing_symbol_file, symbol_read_key)
            {
                if steered_file == proposed_file {
                    return Action::Stop(
                        "The model kept guessing missing symbols in the same file instead of using offset/limit or grep_files.",
                    );
                }
            }
            self.steered_hashes.clear();
            self.steered_intents.clear();
            self.steered_search_spin = false;
            self.steered_read_path = None;
            self.steered_outline_path = None;
            self.steered_missing_symbol = None;
            self.steered_missing_symbol_file = None;
        }

        let is_polling = is_polling_step(calls);
        let exact_repeats = if is_polling {
            POLLING_EXACT_CYCLE_REPEATS
        } else {
            EXACT_CYCLE_REPEATS
        };
        if let Some(period) = detect_cycle(
            &self.recent,
            next,
            EXACT_CYCLE_MAX_PERIOD,
            exact_repeats,
            true,
        ) {
            // Every pass after the first repeated it exactly.
            return rewind(
                self.steer_cycle(period, false),
                period * (exact_repeats - 1),
            );
        }
        if let Some(period) = (!is_polling)
            .then(|| {
                detect_cycle(
                    &self.recent,
                    next,
                    CALL_ONLY_CYCLE_MAX_PERIOD,
                    CALL_ONLY_CYCLE_REPEATS,
                    false,
                )
            })
            .flatten()
        {
            return self.steer_cycle(period, false);
        }

        if let Some(period) = detect_intent_cycle(
            &self.recent,
            next_intent,
            has_normalized_intent,
            INTENT_CYCLE_MAX_PERIOD,
            INTENT_CYCLE_REPEATS,
        ) {
            return self.steer_cycle(period, true);
        }

        if is_search {
            if self.same_search_output_streak >= SAME_SEARCH_OUTPUT_REPEATS {
                return self.steer_search_spin(
                    "Skipped repeated search: your recent searches returned the exact same output. Stop searching with slightly changed options and open a relevant file with read_file, edit it, or give your final answer.",
                );
            }
            if self.empty_search_streak >= EMPTY_SEARCH_STREAK_LIMIT {
                return self.steer_search_spin(
                    "Skipped search: several consecutive searches returned no matches. Stop searching and inspect a relevant file with read_file or give your final answer.",
                );
            }
            if self.search_streak >= MAX_CONSECUTIVE_SEARCH_STEPS {
                return self.steer_search_spin(
                    "Skipped search: you ran many consecutive searches without reading or editing any file. Open the most relevant file with read_file, apply your change, or give your final answer.",
                );
            }
        }

        if let (Some(proposed), Some(last_missing)) = (symbol_read_key, self.last_missing_symbol) {
            if proposed == last_missing {
                if self.steers >= MAX_STEERS {
                    return Action::Stop(
                        "The model kept requesting a missing symbol instead of using offset/limit or grep_files.",
                    );
                }
                self.steers += 1;
                self.productive_steps_since_steer = 0;
                self.steered_missing_symbol = Some(proposed);
                self.last_missing_symbol = None;
                return Action::Steer(
                    "Skipped repeated missing symbol: this symbol is not in the file's AST outline. Use read_file with offset/limit or grep_files instead.",
                );
            }
        }

        if let (Some((proposed_file, _)), Some(last_file)) =
            (symbol_read_key, self.last_missing_symbol_file)
        {
            if proposed_file == last_file
                && self.same_file_missing_symbol_streak >= SAME_FILE_MISSING_SYMBOL_STREAK
            {
                if self.steers >= MAX_STEERS {
                    return Action::Stop(
                        "The model kept guessing missing symbols in the same file instead of using offset/limit or grep_files.",
                    );
                }
                self.steers += 1;
                self.productive_steps_since_steer = 0;
                self.steered_missing_symbol_file = Some(proposed_file);
                self.same_file_missing_symbol_streak = 0;
                return Action::Steer(
                    "Skipped symbol lookup: multiple symbols were not found in this file's AST outline. Stop guessing symbol names and use read_file with offset/limit or grep_files instead.",
                );
            }
        }

        if let (Some(proposed), Some(last_outline)) = (outline_read_path, self.last_outline_path) {
            if proposed == last_outline && self.same_outline_streak >= SAME_OUTLINE_REPEATS {
                if self.steers >= MAX_STEERS {
                    return Action::Stop(
                        "The model kept requesting the same file outline without reading a symbol or line range.",
                    );
                }
                self.steers += 1;
                self.productive_steps_since_steer = 0;
                self.steered_outline_path = Some(proposed);
                self.same_outline_streak = 0;
                return Action::Steer(
                    "Skipped repeated outline: you already viewed the outline of this file. Call read_file with a specific symbol or offset/limit, or edit the file.",
                );
            }
        }

        if let (Some(proposed), Some((last_path, _))) = (read_path, self.last_read_payload) {
            if proposed == last_path && self.same_read_payload_streak >= SAME_READ_CONTENT_REPEATS {
                if self.steers >= MAX_STEERS {
                    return Action::Stop(
                        "The model kept re-reading the same file without making progress.",
                    );
                }
                self.steers += 1;
                self.productive_steps_since_steer = 0;
                self.steered_read_path = Some(proposed);
                let repeats = self.same_read_payload_streak - 1;
                self.same_read_payload_streak = 0;
                return Action::Rewind {
                    steps: repeats,
                    message: "Skipped repeated read_file: your recent reads of this file returned the exact same content. Use the lines you already read to edit the file or give your final answer.",
                };
            }
        }

        Action::Run
    }

    fn steer_cycle(&mut self, period: usize, normalized_intent: bool) -> Action {
        if self.steers >= MAX_STEERS {
            return Action::Stop(if normalized_intent {
                "The model kept repeating the same search calls with slightly changed options without making progress."
            } else {
                "The model kept repeating the same tool calls without making progress."
            });
        }
        self.steers += 1;
        self.productive_steps_since_steer = 0;
        let start = self.recent.len() - period;
        self.steered_hashes = self.recent.range(start..).map(|step| step.calls).collect();
        self.steered_intents = self
            .recent
            .range(start..)
            .filter(|step| step.has_normalized_intent)
            .map(|step| step.intent)
            .collect();
        if normalized_intent {
            Action::Steer(
                "Skipped repeated search call: you already ran this search multiple times while only changing options or context. Open the matching file with read_file, edit it, or give your final answer.",
            )
        } else if period == 1 {
            Action::Steer(
                "Skipped repeated tool call: you already ran this exact call multiple times without progress. Try a different approach or give your final answer.",
            )
        } else {
            Action::Steer(
                "Skipped repeated tool call: you are repeating the same sequence of tool calls without progress. Try a different approach or give your final answer.",
            )
        }
    }

    fn steer_search_spin(&mut self, message: &'static str) -> Action {
        if self.steers >= MAX_STEERS {
            return Action::Stop(
                "The model kept running unproductive search calls without making progress.",
            );
        }
        self.steers += 1;
        self.productive_steps_since_steer = 0;
        self.steered_search_spin = true;
        self.search_streak = 0;
        self.empty_search_streak = 0;
        self.same_search_output_streak = 0;
        Action::Steer(message)
    }

    /// Record a completed tool step and check for an unbroken streak of failures.
    pub(super) fn after_step(
        &mut self,
        calls: &[Value],
        outcomes: &[ToolOutcome<'_>],
    ) -> Result<(), &'static str> {
        let calls_fp = hash_calls(calls);
        let repeated_prev = self
            .recent
            .back()
            .is_some_and(|prev| prev.calls == calls_fp);
        let (intent, has_normalized_intent) = hash_call_intent(calls);
        if self.recent.len() >= MAX_RECENT_STEPS {
            self.recent.pop_front();
        }
        self.recent.push_back(StepRecord {
            calls: calls_fp,
            intent,
            has_normalized_intent,
            results: hash_results(outcomes),
        });

        if is_search_step(calls) {
            self.search_streak += 1;
            let (output_fp, all_empty) = summarize_search_outcomes(calls, outcomes);
            if all_empty {
                self.empty_search_streak += 1;
                self.last_search_output = None;
                self.same_search_output_streak = 0;
            } else {
                self.empty_search_streak = 0;
                if self.last_search_output == Some(output_fp) {
                    self.same_search_output_streak += 1;
                } else {
                    self.last_search_output = Some(output_fp);
                    self.same_search_output_streak = 1;
                }
            }
        } else {
            self.search_streak = 0;
            self.empty_search_streak = 0;
            self.last_search_output = None;
            self.same_search_output_streak = 0;
        }

        if let Some(read_payload) = single_nonempty_read_payload(calls, outcomes) {
            if self.last_read_payload == Some(read_payload) {
                self.same_read_payload_streak += 1;
            } else {
                self.last_read_payload = Some(read_payload);
                self.same_read_payload_streak = 1;
            }
        } else {
            self.last_read_payload = None;
            self.same_read_payload_streak = 0;
        }

        if let Some(outline_path) = single_outline_result_path(calls, outcomes) {
            if self.last_outline_path == Some(outline_path) {
                self.same_outline_streak += 1;
            } else {
                self.last_outline_path = Some(outline_path);
                self.same_outline_streak = 1;
            }
        } else {
            self.last_outline_path = None;
            self.same_outline_streak = 0;
        }

        self.last_missing_symbol = single_missing_symbol_result_key(calls, outcomes);
        if let Some((path_hash, _)) = self.last_missing_symbol {
            if self.last_missing_symbol_file == Some(path_hash) {
                self.same_file_missing_symbol_streak += 1;
            } else {
                self.last_missing_symbol_file = Some(path_hash);
                self.same_file_missing_symbol_streak = 1;
            }
        } else {
            self.last_missing_symbol_file = None;
            self.same_file_missing_symbol_streak = 0;
        }

        let any_ok = outcomes.iter().any(|outcome| outcome.ok);
        let all_hard_error = !outcomes.is_empty() && outcomes.iter().all(|o| o.hard_error);
        if any_ok {
            self.hard_error_streak = 0;
            self.failed_streak = 0;
            // Decay/reset steer budget after real progress so long-running tasks
            // do not accumulate stale strikes from 20+ steps earlier.
            if self.steers > 0 && !repeated_prev {
                if is_mutating_step(calls) {
                    self.steers = 0;
                    self.productive_steps_since_steer = 0;
                } else {
                    self.productive_steps_since_steer += 1;
                    if self.productive_steps_since_steer >= PRODUCTIVE_STEPS_TO_RESET_STEERS {
                        self.steers = 0;
                        self.productive_steps_since_steer = 0;
                    }
                }
            }
        } else {
            self.failed_streak += 1;
            if all_hard_error {
                self.hard_error_streak += 1;
            } else {
                self.hard_error_streak = 0;
            }
        }
        if self.hard_error_streak >= MAX_CONSECUTIVE_HARD_ERROR_STEPS
            || self.failed_streak >= MAX_CONSECUTIVE_FAILED_STEPS
        {
            return Err("Tool calls failed repeatedly without making progress.");
        }
        Ok(())
    }
}

fn rewind(action: Action, steps: usize) -> Action {
    match action {
        Action::Steer(message) => Action::Rewind { steps, message },
        other => other,
    }
}

fn detect_intent_cycle(
    recent: &VecDeque<StepRecord>,
    next_intent: Fingerprint,
    next_has_normalized: bool,
    max_period: usize,
    repeats: usize,
) -> Option<usize> {
    let n = recent.len();
    for period in 1..=max_period {
        let needed = period * repeats;
        if n < needed {
            continue;
        }
        if recent[n - period].intent != next_intent {
            continue;
        }
        let mut any_normalized = next_has_normalized;
        let mut repeated = true;
        for offset in 0..(period * (repeats - 1)) {
            let later = recent[n - 1 - offset];
            let earlier = recent[n - 1 - offset - period];
            any_normalized |= later.has_normalized_intent || earlier.has_normalized_intent;
            if later.intent != earlier.intent {
                repeated = false;
                break;
            }
        }
        if repeated && any_normalized {
            return Some(period);
        }
    }
    None
}

fn detect_cycle(
    recent: &VecDeque<StepRecord>,
    next_calls: Fingerprint,
    max_period: usize,
    repeats: usize,
    match_results: bool,
) -> Option<usize> {
    let n = recent.len();
    for period in 1..=max_period {
        let needed = period * repeats;
        if n < needed {
            continue;
        }
        if recent[n - period].calls != next_calls {
            continue;
        }
        let mut repeated = true;
        for offset in 0..(period * (repeats - 1)) {
            let later = recent[n - 1 - offset];
            let earlier = recent[n - 1 - offset - period];
            let same = later.calls == earlier.calls
                && (!match_results || later.results == earlier.results);
            if !same {
                repeated = false;
                break;
            }
        }
        if repeated {
            return Some(period);
        }
    }
    None
}

fn hash_calls(calls: &[Value]) -> Fingerprint {
    let mut hasher = Sha256::new();
    hasher.update((calls.len() as u64).to_le_bytes());
    for call in calls {
        let name = call["function"]["name"].as_str().unwrap_or("");
        hash_str(&mut hasher, name);
        let raw_args = call["function"]["arguments"].as_str().unwrap_or("");
        match serde_json::from_str::<Value>(raw_args) {
            Ok(mut parsed) => {
                // The same scratch code saved under a new name is the same call.
                if name == crate::scratch::TOOL_NAME && parsed.get("code").is_some() {
                    if let Some(obj) = parsed.as_object_mut() {
                        obj.remove("name");
                    }
                }
                // serde_json::Value uses BTreeMap for objects, so keys are canonical.
                let canonical = parsed.to_string();
                hash_str(&mut hasher, &canonical);
            }
            Err(_) => hash_str(&mut hasher, raw_args.trim()),
        }
    }
    hasher.finalize().into()
}

fn hash_results(outcomes: &[ToolOutcome<'_>]) -> Fingerprint {
    let mut hasher = Sha256::new();
    hasher.update((outcomes.len() as u64).to_le_bytes());
    for outcome in outcomes {
        hasher.update([u8::from(outcome.ok), u8::from(outcome.hard_error)]);
        let normalized = normalize_result_for_hash(outcome.content);
        hash_str(&mut hasher, normalized.as_ref());
    }
    hasher.finalize().into()
}

/// Strip volatile script-identity fields (`name`, `path`, `evicted`, `note`) from
/// `scratch_script` JSON results so identical outputs produced by renamed scratch
/// scripts hash identically and trigger `EXACT_CYCLE_REPEATS`.
fn normalize_result_for_hash(content: &str) -> std::borrow::Cow<'_, str> {
    if !content.trim_start().starts_with('{') {
        return std::borrow::Cow::Borrowed(content);
    }
    let Ok(mut val) = serde_json::from_str::<Value>(content) else {
        return std::borrow::Cow::Borrowed(content);
    };
    let Some(obj) = val.as_object_mut() else {
        return std::borrow::Cow::Borrowed(content);
    };
    if obj.contains_key("runtime")
        && obj.contains_key("stdout")
        && (obj.contains_key("name") || obj.contains_key("path"))
    {
        obj.remove("name");
        obj.remove("path");
        obj.remove("evicted");
        obj.remove("note");
        return std::borrow::Cow::Owned(val.to_string());
    }
    std::borrow::Cow::Borrowed(content)
}

fn hash_str(hasher: &mut Sha256, text: &str) {
    hasher.update((text.len() as u64).to_le_bytes());
    hasher.update(text.as_bytes());
}

fn parse_args(call: &Value) -> Option<Value> {
    call["function"]["arguments"]
        .as_str()
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
}

/// Normalizes calls whose intent stays the same when only context/window/limit
/// options change (such as `grep_files` or shell `grep`/`rg`). Returns whether
/// any call in the step was normalized beyond its exact arguments.
fn hash_call_intent(calls: &[Value]) -> (Fingerprint, bool) {
    let mut hasher = Sha256::new();
    let mut normalized_any = false;
    hasher.update((calls.len() as u64).to_le_bytes());
    for call in calls {
        let name = call["function"]["name"].as_str().unwrap_or("");
        if let Some(intent) = normalized_search_intent(name, call) {
            normalized_any = true;
            hash_str(&mut hasher, "search-intent");
            hash_str(&mut hasher, &intent);
            continue;
        }
        if let Some(intent) = normalized_scratch_intent(name, call) {
            normalized_any = true;
            hash_str(&mut hasher, "scratch-intent");
            hash_str(&mut hasher, &intent);
            continue;
        }
        hash_str(&mut hasher, name);
        let raw_args = call["function"]["arguments"].as_str().unwrap_or("");
        match serde_json::from_str::<Value>(raw_args) {
            Ok(parsed) => hash_str(&mut hasher, &parsed.to_string()),
            Err(_) => hash_str(&mut hasher, raw_args.trim()),
        }
    }
    (hasher.finalize().into(), normalized_any)
}

fn normalized_search_intent(name: &str, call: &Value) -> Option<String> {
    let args = parse_args(call)?;
    let obj = args.as_object()?;
    match name {
        "grep_files" | "grep" => {
            let pattern = obj.get("pattern")?.as_str()?.trim().to_ascii_lowercase();
            let path = obj
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let glob = obj
                .get("glob")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            Some(format!("grep_files\0{pattern}\0{path}\0{glob}"))
        }
        "glob_files" | "glob" => {
            let pattern = obj.get("pattern")?.as_str()?.trim();
            let path = obj
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            Some(format!("glob_files\0{pattern}\0{path}"))
        }
        "run_command" => {
            let command = obj.get("command")?.as_str()?;
            normalize_shell_grep_command(command)
        }
        _ => None,
    }
}

fn is_search_step(calls: &[Value]) -> bool {
    !calls.is_empty() && calls.iter().all(is_search_call)
}

fn is_polling_step(calls: &[Value]) -> bool {
    !calls.is_empty()
        && calls.iter().all(|call| {
            if call["function"]["name"].as_str() != Some("task_manage") {
                return false;
            }
            parse_args(call)
                .and_then(|v| v.get("action").and_then(Value::as_str).map(str::to_owned))
                .is_some_and(|a| matches!(a.as_str(), "status" | "logs" | "list"))
        })
}

/// Normalize `scratch_script` calls carrying `code` by ignoring `name` and
/// stripping comment lines (`#`, `//`) plus whitespace variance so renaming a
/// probe (`pattern_hunt7` -> `pattern_hunt8`) with minor comment/whitespace
/// tweaks still counts as the same intent.
fn normalized_scratch_intent(name: &str, call: &Value) -> Option<String> {
    if name != crate::scratch::TOOL_NAME {
        return None;
    }
    let args = parse_args(call)?;
    let obj = args.as_object()?;
    let code = obj.get("code")?.as_str()?;
    let runtime = obj
        .get("runtime")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let script_args = obj.get("args").map(Value::to_string).unwrap_or_default();
    let mut norm_lines = Vec::new();
    for raw_line in code.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let collapsed: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        if !collapsed.is_empty() {
            norm_lines.push(collapsed);
        }
    }
    Some(format!(
        "{runtime}\0{script_args}\0{}",
        norm_lines.join("\n")
    ))
}

fn is_mutating_step(calls: &[Value]) -> bool {
    calls.iter().any(|call| {
        let name = call["function"]["name"].as_str().unwrap_or("");
        match name {
            "edit_file" | "write_file" | "apply_patch" | "goal_update" | "todo_write"
            | "memory_save" => true,
            "run_command" => !is_search_call(call),
            _ => false,
        }
    })
}

fn is_search_call(call: &Value) -> bool {
    let name = call["function"]["name"].as_str().unwrap_or("");
    match name {
        "grep_files" | "grep" | "glob_files" | "glob" => true,
        "run_command" => parse_args(call)
            .and_then(|v| v.get("command").and_then(Value::as_str).map(str::to_owned))
            .is_some_and(|cmd| is_shell_search_command(&cmd)),
        _ => false,
    }
}

fn is_shell_search_command(command: &str) -> bool {
    if normalize_shell_grep_command(command).is_some() {
        return true;
    }
    let Some(stages) = split_readonly_pipeline(command) else {
        return false;
    };
    let Some(first) = stages.first() else {
        return false;
    };
    let tokens = shell_words(first);
    let Some(cmd) = command_basename(&tokens) else {
        return false;
    };
    matches!(cmd, "find" | "fd") && !tokens.iter().any(|t| t == "-exec" || t == "-delete")
}

/// Normalizes a read-only shell grep/rg/git-grep command by dropping context,
/// count, and formatting flags (such as `-C 5`, `-A 3`, `-B 3`, `-m 50`) and
/// trailing display/pagination pipes (`| head`, `| tail`, `| sed -n`).
fn normalize_shell_grep_command(command: &str) -> Option<String> {
    let stages = split_readonly_pipeline(command)?;
    let first = stages.first()?;
    let tokens = shell_words(first);
    let (family, rest_idx) = match command_basename(&tokens)? {
        "grep" | "egrep" | "fgrep" => ("grep", 1),
        "rg" | "ripgrep" => ("rg", 1),
        "ag" | "ack" => ("ag", 1),
        "git" if tokens.get(1).map(String::as_str) == Some("grep") => ("grep", 2),
        _ => return None,
    };
    let mut kept = vec![family.to_owned()];
    let mut idx = rest_idx;
    let mut after_double_dash = false;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if after_double_dash {
            kept.push(tok.to_owned());
            idx += 1;
            continue;
        }
        if tok == "--" {
            after_double_dash = true;
            idx += 1;
            continue;
        }
        if is_context_or_limit_flag_with_arg(tok) {
            idx += 2;
            continue;
        }
        if is_context_or_limit_flag_inline(tok) || is_display_grep_flag(tok) {
            idx += 1;
            continue;
        }
        // Combined short flags like `-rnC` or `-rnC5`.
        if tok.starts_with('-') && !tok.starts_with("--") && tok.len() > 2 {
            let flags = &tok[1..];
            if let Some(skip_next) = classify_short_flag_cluster(flags) {
                idx += if skip_next { 2 } else { 1 };
                continue;
            }
        }
        kept.push(tok.to_owned());
        idx += 1;
    }
    (kept.len() > 1).then(|| kept.join("\0"))
}

fn split_readonly_pipeline(command: &str) -> Option<Vec<String>> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut stages = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if escape {
            current.push(ch);
            escape = false;
            i += 1;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            current.push(ch);
            escape = true;
            i += 1;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            current.push(ch);
            i += 1;
            continue;
        }
        match ch {
            '\'' | '"' => {
                quote = Some(ch);
                current.push(ch);
            }
            '>' | ';' | '&' => return None,
            '|' => {
                if chars.get(i + 1) == Some(&'|') {
                    return None;
                }
                stages.push(current.trim().to_owned());
                current.clear();
            }
            _ => current.push(ch),
        }
        i += 1;
    }
    if !current.trim().is_empty() {
        stages.push(current.trim().to_owned());
    }
    if stages.is_empty() {
        return None;
    }
    // Every trailing stage must be a read-only viewer/filter pipe.
    for stage in &stages[1..] {
        let words = shell_words(stage);
        let cmd = command_basename(&words)?;
        let readonly_pipe = match cmd {
            "head" | "tail" | "cut" | "sort" | "uniq" | "wc" | "cat" | "nl" | "grep" | "egrep"
            | "fgrep" | "rg" | "awk" => true,
            "sed" => !words
                .iter()
                .any(|w| w == "-i" || w.starts_with("-i") || w == "--in-place"),
            _ => false,
        };
        if !readonly_pipe {
            return None;
        }
    }
    Some(stages)
}

fn shell_words(stage: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    let mut has_token = false;
    for ch in stage.chars() {
        if escape {
            current.push(ch);
            has_token = true;
            escape = false;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escape = true;
            has_token = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
            has_token = true;
            continue;
        }
        match ch {
            '\'' | '"' => {
                quote = Some(ch);
                has_token = true;
            }
            c if c.is_whitespace() => {
                if has_token {
                    out.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            _ => {
                current.push(ch);
                has_token = true;
            }
        }
    }
    if has_token {
        out.push(current);
    }
    out
}

fn command_basename(tokens: &[String]) -> Option<&str> {
    let first = tokens.first()?.as_str();
    Some(first.rsplit('/').next().unwrap_or(first))
}

fn is_context_or_limit_flag_with_arg(tok: &str) -> bool {
    matches!(
        tok,
        "-C" | "-A"
            | "-B"
            | "-m"
            | "--context"
            | "--after-context"
            | "--before-context"
            | "--max-count"
            | "--max-columns"
            | "--color"
    )
}

fn is_context_or_limit_flag_inline(tok: &str) -> bool {
    if tok.starts_with('-') && tok.len() >= 2 && tok[1..].chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    for prefix in [
        "-C",
        "-A",
        "-B",
        "-m",
        "--context=",
        "--after-context=",
        "--before-context=",
        "--max-count=",
        "--max-columns=",
        "--color=",
    ] {
        if let Some(rest) = tok.strip_prefix(prefix) {
            if !rest.is_empty() {
                return true;
            }
        }
    }
    false
}

fn is_display_grep_flag(tok: &str) -> bool {
    matches!(
        tok,
        "-n" | "-H"
            | "-h"
            | "-I"
            | "-i"
            | "-r"
            | "-R"
            | "-E"
            | "-F"
            | "-P"
            | "-w"
            | "-o"
            | "-l"
            | "-L"
            | "-c"
            | "-s"
            | "-q"
            | "--line-number"
            | "--with-filename"
            | "--no-filename"
            | "--no-heading"
            | "--heading"
            | "--ignore-case"
            | "--smart-case"
            | "--fixed-strings"
            | "--extended-regexp"
            | "--files-with-matches"
            | "--count"
            | "--vimgrep"
    )
}

/// Returns `Some(true)` if a short flag cluster like `-rnC` consumes the next
/// token as its numeric argument, `Some(false)` if it is self-contained (like
/// `-rni` or `-rnC5`), or `None` if it contains an unknown/semantic flag.
fn classify_short_flag_cluster(flags: &str) -> Option<bool> {
    let chars: Vec<char> = flags.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if matches!(ch, 'C' | 'A' | 'B' | 'm') {
            let rest = &chars[i + 1..];
            if rest.is_empty() {
                return Some(true);
            }
            if rest.iter().all(|c| c.is_ascii_digit()) {
                return Some(false);
            }
            return None;
        }
        if !matches!(
            ch,
            'n' | 'H'
                | 'h'
                | 'I'
                | 'i'
                | 'r'
                | 'R'
                | 'E'
                | 'F'
                | 'P'
                | 'w'
                | 'o'
                | 'l'
                | 'L'
                | 'c'
                | 's'
                | 'q'
        ) {
            return None;
        }
    }
    Some(false)
}

/// Summarizes search outcomes while ignoring echoed input fields (`pattern`,
/// `path`, `glob`) so identical or empty results across varied search calls
/// hash identically.
fn summarize_search_outcomes(calls: &[Value], outcomes: &[ToolOutcome<'_>]) -> (Fingerprint, bool) {
    let mut hasher = Sha256::new();
    let mut all_empty = !outcomes.is_empty();
    hasher.update((outcomes.len() as u64).to_le_bytes());
    for (idx, outcome) in outcomes.iter().enumerate() {
        let name = calls
            .get(idx)
            .and_then(|c| c["function"]["name"].as_str())
            .unwrap_or("");
        hash_str(&mut hasher, name);
        let parsed = serde_json::from_str::<Value>(outcome.content).ok();
        match (name, parsed.as_ref()) {
            ("grep_files" | "grep", Some(val)) if val.get("error").is_none() => {
                let matches = val.get("matches").and_then(Value::as_u64).unwrap_or(0);
                let output = val.get("output").and_then(Value::as_str).unwrap_or("");
                if matches > 0 || !output.trim().is_empty() {
                    all_empty = false;
                }
                hasher.update(matches.to_le_bytes());
                hash_str(&mut hasher, output);
            }
            ("glob_files" | "glob", Some(val)) if val.get("error").is_none() => {
                let files = val
                    .get("files")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                if !files.is_empty() {
                    all_empty = false;
                }
                hash_str(&mut hasher, &files);
            }
            ("run_command", Some(val)) if val.get("error").is_none() => {
                let exit = val.get("exit_code").and_then(Value::as_i64).unwrap_or(-1);
                let stdout = val.get("stdout").and_then(Value::as_str).unwrap_or("");
                let stderr = val.get("stderr").and_then(Value::as_str).unwrap_or("");
                if !stdout.trim().is_empty() || !stderr.trim().is_empty() {
                    all_empty = false;
                }
                hasher.update(exit.to_le_bytes());
                hash_str(&mut hasher, stdout);
                hash_str(&mut hasher, stderr);
            }
            _ => {
                if !outcome.content.trim().is_empty() {
                    all_empty = false;
                }
                hash_str(&mut hasher, outcome.content);
            }
        }
    }
    (hasher.finalize().into(), all_empty)
}

fn single_read_path_hash(calls: &[Value]) -> Option<Fingerprint> {
    if calls.len() != 1 {
        return None;
    }
    if calls[0]["function"]["name"].as_str() != Some("read_file") {
        return None;
    }
    let args = parse_args(&calls[0])?;
    let path = args.get("path")?.as_str()?.trim();
    if path.is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    hash_str(&mut hasher, path);
    Some(hasher.finalize().into())
}

fn single_symbol_read_key(calls: &[Value]) -> Option<(Fingerprint, Fingerprint)> {
    let path_hash = single_read_path_hash(calls)?;
    let args = parse_args(&calls[0])?;
    let sym = args.get("symbol")?.as_str()?.trim();
    if sym.is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    hash_str(&mut hasher, sym);
    Some((path_hash, hasher.finalize().into()))
}

fn single_missing_symbol_result_key(
    calls: &[Value],
    outcomes: &[ToolOutcome<'_>],
) -> Option<(Fingerprint, Fingerprint)> {
    let key = single_symbol_read_key(calls)?;
    let outcome = outcomes.first()?;
    let parsed = serde_json::from_str::<Value>(outcome.content).ok()?;
    (parsed.get("kind").and_then(Value::as_str) == Some("symbol_not_found")).then_some(key)
}

fn single_outline_read_path_hash(calls: &[Value]) -> Option<Fingerprint> {
    if calls.len() != 1 || calls[0]["function"]["name"].as_str() != Some("read_file") {
        return None;
    }
    let args = parse_args(&calls[0])?;
    let has_symbol = args
        .get("symbol")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let has_range = args.get("offset").is_some() || args.get("limit").is_some();
    let mode = args.get("mode").and_then(Value::as_str);
    if has_symbol || has_range || mode == Some("lines") {
        return None;
    }
    single_read_path_hash(calls)
}

fn single_outline_result_path(
    calls: &[Value],
    outcomes: &[ToolOutcome<'_>],
) -> Option<Fingerprint> {
    let path_hash = single_outline_read_path_hash(calls)?;
    let outcome = outcomes.first()?;
    if !outcome.ok {
        return None;
    }
    let parsed = serde_json::from_str::<Value>(outcome.content).ok()?;
    (parsed.get("kind").and_then(Value::as_str) == Some("outline")).then_some(path_hash)
}

fn single_nonempty_read_payload(
    calls: &[Value],
    outcomes: &[ToolOutcome<'_>],
) -> Option<(Fingerprint, Fingerprint)> {
    let path_hash = single_read_path_hash(calls)?;
    let outcome = outcomes.first()?;
    if !outcome.ok {
        return None;
    }
    let parsed = serde_json::from_str::<Value>(outcome.content).ok()?;
    let content = parsed.get("content")?.as_str()?;
    if content.trim().is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    let kind = parsed.get("kind").and_then(Value::as_str).unwrap_or("");
    let symbol = parsed.get("symbol").and_then(Value::as_str).unwrap_or("");
    let offset = parsed.get("offset").and_then(Value::as_u64).unwrap_or(0);
    hash_str(&mut hasher, kind);
    hash_str(&mut hasher, symbol);
    hasher.update(offset.to_le_bytes());
    hash_str(&mut hasher, content);
    Some((path_hash, hasher.finalize().into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str, args: &str) -> Value {
        json!({
            "id": "call-1",
            "type": "function",
            "function": {"name": name, "arguments": args}
        })
    }

    fn ok_outcome(content: &str) -> ToolOutcome<'_> {
        ToolOutcome {
            content,
            ok: true,
            hard_error: false,
        }
    }

    #[test]
    fn recovery_is_granted_twice_and_quiets_only_the_next_request() {
        let mut recovery = Recovery::default();
        assert_eq!(recovery.take(false), None);
        for attempt in 1..=MAX_RECOVERIES {
            assert_eq!(recovery.take(true), Some(attempt));
            assert_eq!(recovery.thinking(Thinking::On), Thinking::Off);
            assert_eq!(recovery.thinking(Thinking::On), Thinking::On);
        }
        assert_eq!(recovery.take(true), None);
    }

    fn error_outcome(content: &str) -> ToolOutcome<'_> {
        ToolOutcome {
            content,
            ok: false,
            hard_error: true,
        }
    }

    fn exit_fail_outcome(content: &str) -> ToolOutcome<'_> {
        ToolOutcome {
            content,
            ok: false,
            hard_error: false,
        }
    }

    #[test]
    fn allows_long_productive_sequence_of_distinct_calls() {
        let mut guard = ToolLoopGuard::default();
        for step in 0..200 {
            let c = [call("read_file", &format!(r#"{{"path":"f{step}.rs"}}"#))];
            assert_eq!(guard.before_step(&c), Action::Run);
            guard
                .after_step(&c, &[ok_outcome("file content")])
                .expect("distinct steps should not trip the guard");
        }
    }

    #[test]
    fn steers_once_then_stops_on_identical_call_repeat_ignoring_json_key_order() {
        let mut guard = ToolLoopGuard::default();
        let a1 = [call("read_file", r#"{"path":"a.rs","offset":1}"#)];
        let a2 = [call("read_file", r#"{"offset": 1, "path": "a.rs"}"#)];

        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&a1), Action::Run);
            guard.after_step(&a1, &[ok_outcome("same")]).unwrap();
        }
        assert!(matches!(
            guard.before_step(&a2),
            Action::Rewind { steps: 3, .. }
        ));
        assert!(matches!(guard.before_step(&a1), Action::Stop(_)));
    }

    #[test]
    fn same_scratch_code_under_new_names_counts_as_a_repeat() {
        let mut guard = ToolLoopGuard::default();
        let code = r#""runtime":"python3","code":"print(sum(range(10)))""#;
        let named = |n: usize| {
            [call(
                "scratch_script",
                &format!(r#"{{"name":"hunt{n}",{code}}}"#),
            )]
        };
        for n in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&named(n)), Action::Run);
            guard.after_step(&named(n), &[ok_outcome("45")]).unwrap();
        }
        assert!(matches!(
            guard.before_step(&named(98)),
            Action::Rewind { .. }
        ));
        assert!(matches!(guard.before_step(&named(99)), Action::Stop(_)));

        // Realistic JSON scratch_script results containing distinct `name` and `path`
        // fields must still match at EXACT_CYCLE_REPEATS (not silently defeat result hashing).
        let mut real_guard = ToolLoopGuard::default();
        for n in 0..EXACT_CYCLE_REPEATS {
            let c = named(n);
            let res = json!({
                "ok": true,
                "name": format!("hunt{n}"),
                "path": format!("/tmp/session.scratch/hunt{n}"),
                "runtime": "python3",
                "wrote": true,
                "exit_code": 0,
                "timed_out": false,
                "truncated": false,
                "stdout": "45\n",
                "stderr": ""
            })
            .to_string();
            assert_eq!(real_guard.before_step(&c), Action::Run);
            real_guard.after_step(&c, &[ok_outcome(&res)]).unwrap();
        }
        assert!(matches!(
            real_guard.before_step(&named(98)),
            Action::Rewind { .. }
        ));
        assert!(matches!(
            real_guard.before_step(&named(99)),
            Action::Stop(_)
        ));

        // Comment/whitespace tweaks across renamed scratch scripts still match intent cycle.
        let mut tweak_guard = ToolLoopGuard::default();
        for n in 0..INTENT_CYCLE_REPEATS {
            let c = [call(
                "scratch_script",
                &json!({
                    "name": format!("pattern_hunt{n}.py"),
                    "runtime": "python3",
                    "code": format!("# attempt {n}\n  print( sum(range(10)) )\n")
                })
                .to_string(),
            )];
            let res = json!({
                "ok": true,
                "name": format!("pattern_hunt{n}.py"),
                "path": format!("/tmp/s.scratch/pattern_hunt{n}.py"),
                "runtime": "python3",
                "stdout": "45\n",
                "stderr": "",
                "exit_code": 0
            })
            .to_string();
            assert_eq!(tweak_guard.before_step(&c), Action::Run);
            tweak_guard.after_step(&c, &[ok_outcome(&res)]).unwrap();
        }
        let next_tweak = [call(
            "scratch_script",
            &json!({
                "name": "pattern_hunt99.py",
                "runtime": "python3",
                "code": "# final try\nprint(sum(range(10)))"
            })
            .to_string(),
        )];
        assert!(matches!(
            tweak_guard.before_step(&next_tweak),
            Action::Steer(_)
        ));
        assert!(matches!(
            tweak_guard.before_step(&next_tweak),
            Action::Stop(_)
        ));

        let mut rerun = ToolLoopGuard::default();
        for n in 0..EXACT_CYCLE_REPEATS + 2 {
            let c = [call(
                "scratch_script",
                &format!(r#"{{"name":"probe{n}","runtime":"python3"}}"#),
            )];
            assert_eq!(rerun.before_step(&c), Action::Run);
            rerun.after_step(&c, &[ok_outcome("45")]).unwrap();
        }
    }

    #[test]
    fn a_rewind_forgets_the_dropped_repeats_so_a_fresh_loop_counts_from_one() {
        let mut guard = ToolLoopGuard::default();
        let read_a = [call("read_file", r#"{"path":"a.rs"}"#)];
        let read_b = [call("read_file", r#"{"path":"b.rs"}"#)];
        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&read_a), Action::Run);
            guard.after_step(&read_a, &[ok_outcome("same")]).unwrap();
        }
        let Action::Rewind { steps, .. } = guard.before_step(&read_a) else {
            panic!("an exact repeat should ask for a rewind");
        };
        guard.rewound(steps);
        assert_eq!(guard.recent.len(), 1);

        // One pass is left, so it takes the full count again to be a loop.
        assert_eq!(guard.before_step(&read_b), Action::Run);
        guard.after_step(&read_b, &[ok_outcome("B")]).unwrap();
        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&read_a), Action::Run);
            guard.after_step(&read_a, &[ok_outcome("same")]).unwrap();
        }
        assert!(matches!(
            guard.before_step(&read_a),
            Action::Rewind { steps: 3, .. }
        ));
    }

    #[test]
    fn a_loop_whose_results_vary_is_steered_without_a_rewind() {
        let mut guard = ToolLoopGuard::default();
        let cmd = [call("run_command", r#"{"command":"npm test"}"#)];
        for n in 0..CALL_ONLY_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&cmd), Action::Run);
            guard
                .after_step(&cmd, &[ok_outcome(&format!("took {n} ms"))])
                .unwrap();
        }
        assert!(matches!(guard.before_step(&cmd), Action::Steer(_)));
    }

    #[test]
    fn model_can_recover_after_steer_by_calling_a_different_tool() {
        let mut guard = ToolLoopGuard::default();
        let read_a = [call("read_file", r#"{"path":"a.rs"}"#)];
        let edit_a = [call(
            "edit_file",
            r#"{"path":"a.rs","old_string":"x","new_string":"y"}"#,
        )];

        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&read_a), Action::Run);
            guard.after_step(&read_a, &[ok_outcome("same")]).unwrap();
        }
        assert!(matches!(guard.before_step(&read_a), Action::Rewind { .. }));

        // Taking the hint breaks out of the loop cleanly.
        assert_eq!(guard.before_step(&edit_a), Action::Run);
        guard.after_step(&edit_a, &[ok_outcome("edited")]).unwrap();
    }

    #[test]
    fn detects_two_step_ping_pong_cycle() {
        let mut guard = ToolLoopGuard::default();
        let a = [call("read_file", r#"{"path":"a.rs"}"#)];
        let b = [call("read_file", r#"{"path":"b.rs"}"#)];

        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&a), Action::Run);
            guard.after_step(&a, &[ok_outcome("A")]).unwrap();
            assert_eq!(guard.before_step(&b), Action::Run);
            guard.after_step(&b, &[ok_outcome("B")]).unwrap();
        }
        assert!(matches!(
            guard.before_step(&a),
            Action::Rewind { steps: 6, .. }
        ));
        // Continuing with the other half of the cycle stops immediately.
        assert!(matches!(guard.before_step(&b), Action::Stop(_)));
    }

    #[test]
    fn detects_same_call_even_when_results_vary_after_higher_threshold() {
        let mut guard = ToolLoopGuard::default();
        let cmd = [call("run_command", r#"{"command":"pytest"}"#)];

        for i in 0..CALL_ONLY_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&cmd), Action::Run);
            let output = format!("failed in 0.{i}s");
            guard
                .after_step(&cmd, &[exit_fail_outcome(&output)])
                .unwrap();
        }
        assert!(matches!(guard.before_step(&cmd), Action::Steer(_)));
        assert!(matches!(guard.before_step(&cmd), Action::Stop(_)));
    }

    #[test]
    fn stops_on_consecutive_hard_tool_errors_and_resets_on_success() {
        let mut guard = ToolLoopGuard::default();
        for i in 0..(MAX_CONSECUTIVE_HARD_ERROR_STEPS - 1) {
            let c = [call(
                "edit_file",
                &format!(r#"{{"path":"a.rs","old":"{i}"}}"#),
            )];
            assert_eq!(guard.before_step(&c), Action::Run);
            guard.after_step(&c, &[error_outcome("not found")]).unwrap();
        }
        // One successful read resets the error streak.
        let read = [call("read_file", r#"{"path":"a.rs"}"#)];
        guard.after_step(&read, &[ok_outcome("content")]).unwrap();

        for i in 0..(MAX_CONSECUTIVE_HARD_ERROR_STEPS - 1) {
            let c = [call(
                "edit_file",
                &format!(r#"{{"path":"b.rs","old":"{i}"}}"#),
            )];
            guard.after_step(&c, &[error_outcome("not found")]).unwrap();
        }
        let final_err = [call("edit_file", r#"{"path":"b.rs","old":"last"}"#)];
        assert!(guard
            .after_step(&final_err, &[error_outcome("not found")])
            .is_err());
    }

    #[test]
    fn allows_edit_and_retest_cycles_without_false_positives() {
        let mut guard = ToolLoopGuard::default();
        let test_cmd = [call("run_command", r#"{"command":"cargo test"}"#)];
        for i in 0..20 {
            let edit = [call(
                "edit_file",
                &format!(r#"{{"path":"lib.rs","old":"v{i}","new":"v{}"}}"#, i + 1),
            )];
            assert_eq!(guard.before_step(&edit), Action::Run);
            guard.after_step(&edit, &[ok_outcome("ok")]).unwrap();

            assert_eq!(guard.before_step(&test_cmd), Action::Run);
            guard
                .after_step(&test_cmd, &[exit_fail_outcome("test failed")])
                .unwrap();
        }
    }

    #[test]
    fn catches_shell_grep_loop_varying_only_context_flags() {
        let mut guard = ToolLoopGuard::default();
        let cmds = [
            r#"{"command":"grep -rn -C 2 '.card' styles.css"}"#,
            r#"{"command":"grep -rn -C 5 '.card' styles.css"}"#,
            r#"{"command":"grep -rn -A 5 -B 5 '.card' styles.css | head -n 40"}"#,
            r#"{"command":"grep -rn --context=10 '.card' styles.css"}"#,
            r#"{"command":"grep -rn -C15 '.card' styles.css"}"#,
            r#"{"command":"grep -rn -C20 '.card' styles.css"}"#,
            r#"{"command":"grep -rn -C30 '.card' styles.css"}"#,
        ];
        for (i, args) in cmds[..INTENT_CYCLE_REPEATS].iter().enumerate() {
            let c = [call("run_command", args)];
            assert_eq!(guard.before_step(&c), Action::Run);
            let out = json!({"exit_code": 0, "stdout": format!("context {i}"), "stderr": ""});
            guard
                .after_step(&c, &[ok_outcome(&out.to_string())])
                .unwrap();
        }
        let steer_call = [call("run_command", cmds[INTENT_CYCLE_REPEATS])];
        assert!(matches!(guard.before_step(&steer_call), Action::Steer(_)));
        let stop_call = [call("run_command", cmds[INTENT_CYCLE_REPEATS + 1])];
        assert!(matches!(guard.before_step(&stop_call), Action::Stop(_)));
    }

    #[test]
    fn catches_grep_files_loop_varying_only_options_and_allows_read_recovery() {
        let mut guard = ToolLoopGuard::default();
        let variants = [
            r#"{"pattern":".hero","glob":"*.css","max_results":20}"#,
            r#"{"pattern":".hero","glob":"*.css","max_results":50}"#,
            r#"{"pattern":".hero","glob":"*.css","case_insensitive":true,"max_results":100}"#,
            r#"{"pattern":".hero","glob":"*.css","max_results":150}"#,
            r#"{"pattern":".hero","glob":"*.css","max_results":200}"#,
            r#"{"pattern":".hero","glob":"*.css","max_results":250}"#,
        ];
        for (i, args) in variants[..INTENT_CYCLE_REPEATS].iter().enumerate() {
            let c = [call("grep_files", args)];
            assert_eq!(guard.before_step(&c), Action::Run);
            let out = json!({"pattern": ".hero", "matches": i + 1, "output": format!("a.css:{i}: .hero")});
            guard
                .after_step(&c, &[ok_outcome(&out.to_string())])
                .unwrap();
        }
        let next = [call("grep_files", variants[INTENT_CYCLE_REPEATS])];
        assert!(matches!(guard.before_step(&next), Action::Steer(_)));

        // Switching to read_file recovers cleanly.
        let read = [call(
            "read_file",
            r#"{"path":"a.css","offset":1,"limit":80}"#,
        )];
        assert_eq!(guard.before_step(&read), Action::Run);
    }

    #[test]
    fn catches_empty_search_spin_and_identical_search_outputs() {
        let mut guard = ToolLoopGuard::default();
        for i in 0..EMPTY_SEARCH_STREAK_LIMIT {
            let c = [call(
                "grep_files",
                &format!(r#"{{"pattern":"missing_{i}","glob":"*.css"}}"#),
            )];
            assert_eq!(guard.before_step(&c), Action::Run);
            let out = json!({"pattern": format!("missing_{i}"), "matches": 0, "output": ""});
            guard
                .after_step(&c, &[ok_outcome(&out.to_string())])
                .unwrap();
        }
        let steer_next = [call(
            "grep_files",
            r#"{"pattern":"missing_next","glob":"*.css"}"#,
        )];
        assert!(matches!(guard.before_step(&steer_next), Action::Steer(_)));
        let stop_next = [call(
            "grep_files",
            r#"{"pattern":"missing_stop","glob":"*.css"}"#,
        )];
        assert!(matches!(guard.before_step(&stop_next), Action::Stop(_)));

        let mut guard = ToolLoopGuard::default();
        for i in 0..SAME_SEARCH_OUTPUT_REPEATS {
            let c = [call(
                "grep_files",
                &format!(r#"{{"pattern":"query_{i}","glob":"*.css"}}"#),
            )];
            assert_eq!(guard.before_step(&c), Action::Run);
            let out = json!({"pattern": format!("query_{i}"), "matches": 1, "output": "app.css:10: .card {}"});
            guard
                .after_step(&c, &[ok_outcome(&out.to_string())])
                .unwrap();
        }
        let next = [call(
            "grep_files",
            r#"{"pattern":"query_next","glob":"*.css"}"#,
        )];
        assert!(matches!(guard.before_step(&next), Action::Steer(_)));
    }

    #[test]
    fn catches_prolonged_search_only_spin_even_with_varying_results() {
        let mut guard = ToolLoopGuard::default();
        for i in 0..MAX_CONSECUTIVE_SEARCH_STEPS {
            let c = [call(
                "grep_files",
                &format!(r#"{{"pattern":"prop_{i}","glob":"*.css"}}"#),
            )];
            assert_eq!(guard.before_step(&c), Action::Run);
            let out = json!({"pattern": format!("prop_{i}"), "matches": 1, "output": format!("app.css:{i}: prop_{i}")});
            guard
                .after_step(&c, &[ok_outcome(&out.to_string())])
                .unwrap();
        }
        let steer_next = [call(
            "grep_files",
            r#"{"pattern":"prop_next","glob":"*.css"}"#,
        )];
        assert!(matches!(guard.before_step(&steer_next), Action::Steer(_)));
        let stop_next = [call("run_command", r#"{"command":"rg prop_stop src/"}"#)];
        assert!(matches!(guard.before_step(&stop_next), Action::Stop(_)));
    }

    #[test]
    fn catches_repeated_same_file_read_with_identical_nonempty_content() {
        let mut guard = ToolLoopGuard::default();
        for i in 0..SAME_READ_CONTENT_REPEATS {
            let limit = 40 + i * 20;
            let c = [call(
                "read_file",
                &format!(r#"{{"path":"styles.css","offset":1,"limit":{limit}}}"#),
            )];
            assert_eq!(guard.before_step(&c), Action::Run);
            let out = json!({"path": "styles.css", "offset": 1, "returned_lines": 2, "content": "1: .a {}\n2: .b {}\n"});
            guard
                .after_step(&c, &[ok_outcome(&out.to_string())])
                .unwrap();
        }
        let steer_next = [call(
            "read_file",
            r#"{"path":"styles.css","offset":1,"limit":400}"#,
        )];
        assert!(matches!(
            guard.before_step(&steer_next),
            Action::Rewind { steps: 5, .. }
        ));
        let stop_next = [call(
            "read_file",
            r#"{"path":"styles.css","offset":1,"limit":500}"#,
        )];
        assert!(matches!(guard.before_step(&stop_next), Action::Stop(_)));
    }

    #[test]
    fn resets_steer_budget_after_productive_progress_and_allows_task_manage_polling() {
        let mut guard = ToolLoopGuard::default();
        // Polling task_manage(status) with changing build output never false-positives.
        let poll = [call(
            "task_manage",
            r#"{"action":"status","task_id":"bg-1"}"#,
        )];
        for i in 0..15 {
            assert_eq!(guard.before_step(&poll), Action::Run);
            guard
                .after_step(&poll, &[ok_outcome(&format!("compiling step {i}/15"))])
                .unwrap();
        }

        // Even after multiple steers separated by real edits, steer count resets instead of aborting.
        for round in 0..6 {
            let read = [call("read_file", &format!(r#"{{"path":"f{round}.rs"}}"#))];
            for _ in 0..EXACT_CYCLE_REPEATS {
                assert_eq!(guard.before_step(&read), Action::Run);
                guard.after_step(&read, &[ok_outcome("same")]).unwrap();
            }
            assert!(
                matches!(guard.before_step(&read), Action::Rewind { .. }),
                "round {round} should still steer cleanly instead of hard-stopping"
            );
            let edit = [call(
                "edit_file",
                &format!(r#"{{"path":"f{round}.rs","old":"a","new":"b"}}"#),
            )];
            assert_eq!(guard.before_step(&edit), Action::Run);
            guard.after_step(&edit, &[ok_outcome("edited")]).unwrap();
        }
    }

    #[test]
    fn mutating_redirections_are_not_classified_as_readonly_searches() {
        assert!(normalize_shell_grep_command("grep -rn -C 3 '.card' src/").is_some());
        assert!(normalize_shell_grep_command("grep '.card' src/ > out.txt").is_none());
        assert!(normalize_shell_grep_command("grep '.card' src/ | sed -i 's/a/b/'").is_none());
    }

    #[test]
    fn compaction_allows_legitimate_reread_while_catching_post_compaction_loops() {
        let mut guard = ToolLoopGuard::default();
        let read = [call(
            "read_file",
            r#"{"path":"src/app.ts","offset":1,"limit":100}"#,
        )];
        let payload =
            json!({"path": "src/app.ts", "offset": 1, "returned_lines": 2, "content": "1: a\n2: b\n"})
                .to_string();
        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&read), Action::Run);
            guard.after_step(&read, &[ok_outcome(&payload)]).unwrap();
        }
        // Without compaction, repeating the same read immediately steers.
        assert!(matches!(guard.before_step(&read), Action::Rewind { .. }));

        // Compaction removes the earlier output from context; re-reading once is allowed.
        guard.on_compaction(true);
        assert_eq!(guard.before_step(&read), Action::Run);
        guard.after_step(&read, &[ok_outcome(&payload)]).unwrap();

        // Repeating 4x *after* compaction is still caught as a real loop.
        for _ in 1..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&read), Action::Run);
            guard.after_step(&read, &[ok_outcome(&payload)]).unwrap();
        }
        assert!(matches!(guard.before_step(&read), Action::Rewind { .. }));
        assert!(matches!(guard.before_step(&read), Action::Stop(_)));
    }

    #[test]
    fn compaction_resets_are_bounded_against_infinite_loops() {
        let mut guard = ToolLoopGuard::default();
        let cmd = [call("run_command", r#"{"command":"npm test"}"#)];
        for _ in 0..MAX_COMPACTION_RESETS {
            guard.on_compaction(true);
        }
        for _ in 0..EXACT_CYCLE_REPEATS {
            assert_eq!(guard.before_step(&cmd), Action::Run);
            guard.after_step(&cmd, &[ok_outcome("FAIL")]).unwrap();
        }
        assert!(matches!(guard.before_step(&cmd), Action::Rewind { .. }));
        // Further compaction resets no longer clear the steer lock once the cap is hit.
        guard.on_compaction(true);
        assert!(matches!(guard.before_step(&cmd), Action::Stop(_)));
    }

    #[test]
    fn outline_to_symbol_is_productive_and_repeated_outline_steers() {
        let mut guard = ToolLoopGuard::default();
        let outline_call = [call("read_file", r#"{"path":"src/client.rs"}"#)];
        let outline_res = json!({
            "path": "src/client.rs",
            "kind": "outline",
            "content": "L1-L20 struct Client\nL22-L40 Client::send"
        })
        .to_string();
        let symbol_call = [call(
            "read_file",
            r#"{"path":"src/client.rs","symbol":"Client::send"}"#,
        )];
        let symbol_res = json!({
            "path": "src/client.rs",
            "kind": "source",
            "symbol": "Client::send",
            "offset": 22,
            "content": "22: fn send() {}\n"
        })
        .to_string();

        // Outline followed by symbol source is always allowed.
        assert_eq!(guard.before_step(&outline_call), Action::Run);
        guard
            .after_step(&outline_call, &[ok_outcome(&outline_res)])
            .unwrap();
        assert_eq!(guard.before_step(&symbol_call), Action::Run);
        guard
            .after_step(&symbol_call, &[ok_outcome(&symbol_res)])
            .unwrap();

        // Requesting the same outline repeatedly steers the model to pick a symbol.
        for _ in 0..SAME_OUTLINE_REPEATS {
            assert_eq!(guard.before_step(&outline_call), Action::Run);
            guard
                .after_step(&outline_call, &[ok_outcome(&outline_res)])
                .unwrap();
        }
        assert!(matches!(guard.before_step(&outline_call), Action::Steer(_)));
        // Switching to a symbol read after the outline steer is allowed!
        assert_eq!(guard.before_step(&symbol_call), Action::Run);

        // Retrying the exact same missing symbol steers immediately instead of looping 5+ times.
        let miss_call = [call(
            "read_file",
            r#"{"path":"src/currency.ts","symbol":"MISSING_SYM"}"#,
        )];
        let miss_res = json!({
            "path": "src/currency.ts",
            "kind": "symbol_not_found",
            "symbol": "MISSING_SYM",
            "content": "L1-L5 roundAmount"
        })
        .to_string();
        assert_eq!(guard.before_step(&miss_call), Action::Run);
        guard
            .after_step(&miss_call, &[ok_outcome(&miss_res)])
            .unwrap();
        assert!(matches!(guard.before_step(&miss_call), Action::Steer(_)));
        // Switching to offset/limit recovers cleanly.
        let range_call = [call(
            "read_file",
            r#"{"path":"src/currency.ts","offset":1,"limit":40}"#,
        )];
        assert_eq!(guard.before_step(&range_call), Action::Run);

        // Guessing DIFFERENT nonexistent symbols on the same file steers after 2 misses.
        let mut guard2 = ToolLoopGuard::default();
        for sym in ["getNextEnabledTab", "getPreviousEnabledTab"] {
            let c = [call(
                "read_file",
                &format!(r#"{{"path":"src/Tabs.js","symbol":"{sym}"}}"#),
            )];
            let r = json!({
                "path": "src/Tabs.js",
                "kind": "symbol_not_found",
                "symbol": sym,
                "content": "L1-L400 Tabs"
            })
            .to_string();
            assert_eq!(guard2.before_step(&c), Action::Run);
            guard2.after_step(&c, &[ok_outcome(&r)]).unwrap();
        }
        let third_guess = [call(
            "read_file",
            r#"{"path":"src/Tabs.js","symbol":"getFirstTabChild"}"#,
        )];
        assert!(matches!(guard2.before_step(&third_guess), Action::Steer(_)));
        // Switching to offset/limit on the same file recovers cleanly.
        let tabs_range = [call(
            "read_file",
            r#"{"path":"src/Tabs.js","offset":1,"limit":80}"#,
        )];
        assert_eq!(guard2.before_step(&tabs_range), Action::Run);
    }
}
