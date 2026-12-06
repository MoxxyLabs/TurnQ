//! Progress guard for tool-calling turns.
//!
//! Instead of cutting a turn off after a fixed number of steps, this tracks
//! recent tool steps in a bounded window and catches real doom loops:
//! - repeating the exact same step or short cycle with identical results,
//! - repeating the exact same step or short cycle even when results vary
//!   (for example timestamps),
//! - consecutive steps where every tool call fails without progress.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;

const MAX_RECENT_STEPS: usize = 24;
const EXACT_CYCLE_MAX_PERIOD: usize = 4;
const EXACT_CYCLE_REPEATS: usize = 3;
const CALL_ONLY_CYCLE_MAX_PERIOD: usize = 3;
const CALL_ONLY_CYCLE_REPEATS: usize = 5;
const MAX_STEERS: usize = 2;
const MAX_CONSECUTIVE_HARD_ERROR_STEPS: usize = 8;
const MAX_CONSECUTIVE_FAILED_STEPS: usize = 12;

type Fingerprint = [u8; 32];

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Action {
    Run,
    Steer(&'static str),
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
    results: Fingerprint,
}

#[derive(Default)]
pub(super) struct ToolLoopGuard {
    recent: VecDeque<StepRecord>,
    steered_hashes: Vec<Fingerprint>,
    steers: usize,
    hard_error_streak: usize,
    failed_streak: usize,
}

impl ToolLoopGuard {
    /// Inspect the calls a model just proposed before running them.
    pub(super) fn before_step(&mut self, calls: &[Value]) -> Action {
        let next = hash_calls(calls);
        if !self.steered_hashes.is_empty() {
            if self.steered_hashes.contains(&next) {
                return Action::Stop(
                    "The model kept repeating the same tool calls without making progress.",
                );
            }
            self.steered_hashes.clear();
        }
        let period = detect_cycle(
            &self.recent,
            next,
            EXACT_CYCLE_MAX_PERIOD,
            EXACT_CYCLE_REPEATS,
            true,
        )
        .or_else(|| {
            detect_cycle(
                &self.recent,
                next,
                CALL_ONLY_CYCLE_MAX_PERIOD,
                CALL_ONLY_CYCLE_REPEATS,
                false,
            )
        });
        let Some(period) = period else {
            return Action::Run;
        };
        if self.steers >= MAX_STEERS {
            return Action::Stop(
                "The model kept repeating the same tool calls without making progress.",
            );
        }
        self.steers += 1;
        let start = self.recent.len() - period;
        self.steered_hashes = self.recent.range(start..).map(|step| step.calls).collect();
        if period == 1 {
            Action::Steer(
                "Skipped repeated tool call: you already ran this exact call multiple times without progress. Try a different approach or give your final answer.",
            )
        } else {
            Action::Steer(
                "Skipped repeated tool call: you are repeating the same sequence of tool calls without progress. Try a different approach or give your final answer.",
            )
        }
    }

    /// Record a completed tool step and check for an unbroken streak of failures.
    pub(super) fn after_step(
        &mut self,
        calls: &[Value],
        outcomes: &[ToolOutcome<'_>],
    ) -> Result<(), &'static str> {
        if self.recent.len() >= MAX_RECENT_STEPS {
            self.recent.pop_front();
        }
        self.recent.push_back(StepRecord {
            calls: hash_calls(calls),
            results: hash_results(outcomes),
        });
        let any_ok = outcomes.iter().any(|outcome| outcome.ok);
        let all_hard_error = !outcomes.is_empty() && outcomes.iter().all(|o| o.hard_error);
        if any_ok {
            self.hard_error_streak = 0;
            self.failed_streak = 0;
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
            Ok(parsed) => {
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
        hash_str(&mut hasher, outcome.content);
    }
    hasher.finalize().into()
}

fn hash_str(hasher: &mut Sha256, text: &str) {
    hasher.update((text.len() as u64).to_le_bytes());
    hasher.update(text.as_bytes());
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

        for _ in 0..3 {
            assert_eq!(guard.before_step(&a1), Action::Run);
            guard.after_step(&a1, &[ok_outcome("same")]).unwrap();
        }
        assert!(matches!(guard.before_step(&a2), Action::Steer(_)));
        assert!(matches!(guard.before_step(&a1), Action::Stop(_)));
    }

    #[test]
    fn model_can_recover_after_steer_by_calling_a_different_tool() {
        let mut guard = ToolLoopGuard::default();
        let read_a = [call("read_file", r#"{"path":"a.rs"}"#)];
        let edit_a = [call(
            "edit_file",
            r#"{"path":"a.rs","old_string":"x","new_string":"y"}"#,
        )];

        for _ in 0..3 {
            assert_eq!(guard.before_step(&read_a), Action::Run);
            guard.after_step(&read_a, &[ok_outcome("same")]).unwrap();
        }
        assert!(matches!(guard.before_step(&read_a), Action::Steer(_)));

        // Taking the hint breaks out of the loop cleanly.
        assert_eq!(guard.before_step(&edit_a), Action::Run);
        guard.after_step(&edit_a, &[ok_outcome("edited")]).unwrap();
    }

    #[test]
    fn detects_two_step_ping_pong_cycle() {
        let mut guard = ToolLoopGuard::default();
        let a = [call("read_file", r#"{"path":"a.rs"}"#)];
        let b = [call("read_file", r#"{"path":"b.rs"}"#)];

        for _ in 0..3 {
            assert_eq!(guard.before_step(&a), Action::Run);
            guard.after_step(&a, &[ok_outcome("A")]).unwrap();
            assert_eq!(guard.before_step(&b), Action::Run);
            guard.after_step(&b, &[ok_outcome("B")]).unwrap();
        }
        assert!(matches!(guard.before_step(&a), Action::Steer(_)));
        // Continuing with the other half of the cycle stops immediately.
        assert!(matches!(guard.before_step(&b), Action::Stop(_)));
    }

    #[test]
    fn detects_same_call_even_when_results_vary_after_higher_threshold() {
        let mut guard = ToolLoopGuard::default();
        let cmd = [call("run_command", r#"{"command":"pytest"}"#)];

        for i in 0..5 {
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
        for i in 0..7 {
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

        for i in 0..7 {
            let c = [call(
                "edit_file",
                &format!(r#"{{"path":"b.rs","old":"{i}"}}"#),
            )];
            guard.after_step(&c, &[error_outcome("not found")]).unwrap();
        }
        let eighth = [call("edit_file", r#"{"path":"b.rs","old":"7"}"#)];
        assert!(guard
            .after_step(&eighth, &[error_outcome("not found")])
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
}
