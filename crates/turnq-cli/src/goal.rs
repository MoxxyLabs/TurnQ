//! Autonomous long-horizon Goal Mode (`/goal` and `turnq run --goal`).
//!
//! A goal wraps TurnQ's normal tool-calling loop with an externalized state
//! machine persisted alongside the session (`~/.turnq/sessions/<id>.goal.json`):
//! - Objective & structured checklist survive context compaction and restarts.
//! - Dedicated `goal_update` and `goal_finish` tools are exposed only while a
//!   goal is active (zero token overhead in regular chat).
//! - Deterministic verification gate (explicit `--verify` commands plus
//!   auto-detected project checks) runs before `goal_finish(status="done")` is
//!   accepted.
//! - Fresh-context self-review (critic pass) inspects `git diff` + objective +
//!   criteria + verification results without noisy tool-call history.
//! - Episodic context handoff resets bloated context between iterations so
//!   multi-hour autonomous runs keep fast prefill and sharp focus.
//! - Macro stall detector, iteration/time budgets, and clean `Ctrl+C` pause
//!   prevent runaway loops while supporting multi-hour unattended work.
//! - Persistent mode (`--persistent`) drops the budgets for runs of days: engine
//!   errors are retried, an iteration is cut after a number of model steps, and a
//!   stall is rewound (files and conversation, as `/rewind` does) before it ends
//!   the goal. The model can ask for that rewind itself with `goal_rewind`.

use crate::events::TurnOutput;
use crate::session_store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const TOOL_UPDATE: &str = "goal_update";
pub const TOOL_FINISH: &str = "goal_finish";
pub const TOOL_REWIND: &str = "goal_rewind";

pub const DEFAULT_MAX_ITERATIONS: usize = 100;
pub const DEFAULT_MAX_MINUTES: u64 = 240;
pub const DEFAULT_MAX_STALLED: usize = 4;
pub const DEFAULT_MAX_REVIEW_ROUNDS: usize = 2;
pub const DEFAULT_HANDOFF_PERCENT: usize = 68;
pub const DEFAULT_VERIFY_TIMEOUT_SECS: u64 = 300;
pub const MAX_ITERATIONS_FLAG: usize = 100_000;
/// 30 days.
pub const MAX_MINUTES_FLAG: u64 = 43_200;
pub const PERSISTENT_MAX_STALLED: usize = 12;
pub const PERSISTENT_ITERATION_STEPS: usize = 150;
const MAX_ENGINE_RETRIES: usize = 8;
const MAX_ENGINE_BACKOFF_MS: u64 = 300_000;
const MAX_MARKS: usize = 24;
const MAX_LESSONS: usize = 12;
const MAX_TOUCHED_FILES: usize = 128;
const MAX_RECENT_FAILURES: usize = 4;
const MAX_PROGRESS_LOG: usize = 40;
const MAX_VERIFY_OUTPUT_BYTES: usize = 8 * 1024;
const MAX_DIFF_CHARS_FOR_REVIEW: usize = 20_000;
const MAX_GIT_STATUS_CHARS: usize = 4_000;
const MAX_FINGERPRINT_FILE_BYTES: u64 = 1024 * 1024;
const MAX_NON_GIT_FINGERPRINT_FILES: usize = 512;
const MAX_NON_GIT_HASH_BYTES: u64 = 64 * 1024;
const MAX_REVIEW_WORKSPACE_ENTRIES: usize = 40;
const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalStatus {
    Running,
    Paused,
    Done,
    Blocked,
    Stalled,
    BudgetExceeded,
    Cancelled,
}

impl GoalStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Blocked => "blocked",
            Self::Stalled => "stalled",
            Self::BudgetExceeded => "budget_exceeded",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_resumable(self) -> bool {
        matches!(
            self,
            Self::Paused | Self::Blocked | Self::Stalled | Self::BudgetExceeded
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CriterionStatus {
    Pending,
    InProgress,
    Done,
    Blocked,
}

impl CriterionStatus {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pending" | "todo" | "open" => Some(Self::Pending),
            "in_progress" | "in-progress" | "active" | "working" => Some(Self::InProgress),
            "done" | "complete" | "completed" | "passed" => Some(Self::Done),
            "blocked" | "failed" | "skipped" => Some(Self::Blocked),
            _ => None,
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::Done => "✓",
            Self::InProgress => "▸",
            Self::Pending => "○",
            Self::Blocked => "✗",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Done => "done",
            Self::Blocked => "blocked",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalCriterion {
    pub id: String,
    pub title: String,
    pub status: CriterionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyResult {
    pub command: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub passed: bool,
    pub duration_ms: u64,
    pub output_excerpt: String,
    #[serde(default)]
    pub auto_detected: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgressEntry {
    pub iteration: usize,
    pub timestamp_ms: u64,
    pub summary: String,
    pub files_changed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_passed: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalConfig {
    #[serde(default)]
    pub verify_commands: Vec<String>,
    /// `0` disables the iteration cap.
    pub max_iterations: usize,
    /// Wall-clock limit in minutes; `0` disables the time cap.
    pub max_minutes: u64,
    pub max_stalled: usize,
    pub self_review: bool,
    /// When true (implies `self_review`), the independent review runs as a
    /// bounded tool-enabled adversarial QA pass (`read_file`, `glob_files`,
    /// `grep_files`, and non-destructive `run_command` checks; no file edits).
    #[serde(default)]
    pub qa_review: bool,
    pub max_review_rounds: usize,
    pub auto_detect_checks: bool,
    pub handoff_percent: usize,
    pub verify_timeout_secs: u64,
    #[serde(default)]
    pub persistent: bool,
    /// Model steps one iteration may take before TurnQ cuts it; `0` disables the cap.
    #[serde(default)]
    pub max_iteration_steps: usize,
}

impl GoalConfig {
    /// No budget, a longer patience for stalls and a cap on steps per iteration.
    pub fn persistent() -> Self {
        Self {
            persistent: true,
            max_iterations: 0,
            max_minutes: 0,
            max_stalled: PERSISTENT_MAX_STALLED,
            max_iteration_steps: PERSISTENT_ITERATION_STEPS,
            ..Self::default()
        }
    }
}

impl Default for GoalConfig {
    fn default() -> Self {
        Self {
            verify_commands: Vec::new(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_minutes: DEFAULT_MAX_MINUTES,
            max_stalled: DEFAULT_MAX_STALLED,
            self_review: false,
            qa_review: false,
            max_review_rounds: DEFAULT_MAX_REVIEW_ROUNDS,
            auto_detect_checks: true,
            handoff_percent: DEFAULT_HANDOFF_PERCENT,
            verify_timeout_secs: DEFAULT_VERIFY_TIMEOUT_SECS,
            persistent: false,
            max_iteration_steps: 0,
        }
    }
}

/// Where an iteration of a persistent goal began, so a rewind can return there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IterationMark {
    pub iteration: usize,
    /// Turns the session's rewind timeline held at that moment.
    pub turns: usize,
    pub criteria: Vec<GoalCriterion>,
    #[serde(default)]
    pub progressed: bool,
}

/// A rewind the driver still has to carry out on the session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewindPlan {
    mark: usize,
    /// Turns the rewind timeline is cut back to.
    pub turns: usize,
    from_iteration: usize,
    reason: String,
    requested: bool,
}

/// What `goal_rewind` asked for during the running turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewindRequest {
    pub iterations: usize,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalState {
    pub version: u32,
    pub session_id: String,
    pub objective: String,
    pub workspace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_git_head: Option<String>,
    pub status: GoalStatus,
    pub config: GoalConfig,
    #[serde(default)]
    pub criteria: Vec<GoalCriterion>,
    #[serde(default)]
    pub progress: Vec<ProgressEntry>,
    pub iteration: usize,
    pub elapsed_ms: u64,
    pub stalled_streak: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_stall_fingerprint: Option<String>,
    pub review_rounds: usize,
    pub handoffs: usize,
    #[serde(default)]
    pub last_verify: Vec<VerifyResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_evidence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    #[serde(default)]
    pub marks: Vec<IterationMark>,
    /// Why earlier approaches failed or were rewound. Shown so the model pivots instead of repeating them.
    #[serde(default)]
    pub lessons: Vec<String>,
    /// Workspace-relative paths written or edited during this goal (supports non-git workspaces).
    #[serde(default)]
    pub touched_files: Vec<String>,
    #[serde(default)]
    pub rewinds: usize,
    #[serde(default)]
    pub engine_retries: usize,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

/// Finish claim recorded by the `goal_finish` tool during an active turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishClaim {
    Done {
        summary: String,
        evidence: Option<String>,
    },
    Blocked {
        summary: String,
        evidence: Option<String>,
    },
}

/// Live goal runtime attached to a `Session` while executing goal turns.
pub struct ActiveGoal {
    pub state: GoalState,
    pub finish_claim: Option<FinishClaim>,
    pub updated_this_turn: bool,
    pub persist: bool,
    pub rewind_request: Option<RewindRequest>,
    /// The running turn was cut at the step cap of a persistent goal.
    pub step_cap_hit: bool,
    /// Brief summaries of recent failing commands/edits in the current iteration,
    /// captured into `state.lessons` if the iteration recovers from a loop.
    pub recent_failures: Vec<String>,
}

impl ActiveGoal {
    pub fn new(state: GoalState, persist: bool) -> Self {
        Self {
            state,
            finish_claim: None,
            updated_this_turn: false,
            persist,
            rewind_request: None,
            step_cap_hit: false,
            recent_failures: Vec::new(),
        }
    }

    pub fn record_failure_hint(&mut self, hint: impl Into<String>) {
        let trimmed = hint.into();
        let trimmed = trimmed.trim();
        if trimmed.is_empty() {
            return;
        }
        let clipped = clip_chars(trimmed, 140);
        if self
            .recent_failures
            .last()
            .is_some_and(|last| last == &clipped)
        {
            return;
        }
        self.recent_failures.push(clipped);
        if self.recent_failures.len() > MAX_RECENT_FAILURES {
            let drain = self.recent_failures.len() - MAX_RECENT_FAILURES;
            self.recent_failures.drain(..drain);
        }
    }

    /// Why the running turn of a persistent goal has to end before the model
    /// answers: it asked for a rewind, or took `steps` model steps already.
    pub fn iteration_cut(&mut self, steps: usize) -> Option<&'static str> {
        if self.state.status != GoalStatus::Running {
            return None;
        }
        if self.rewind_request.is_some() {
            return Some("goal_rewind");
        }
        let cap = self.state.config.max_iteration_steps;
        if cap > 0 && steps >= cap {
            self.step_cap_hit = true;
            return Some("goal_step_cap");
        }
        None
    }

    pub fn save_if_enabled(&self) {
        if self.persist {
            if let Err(err) = save(&self.state) {
                crate::logging::warn("goal", &format!("failed to persist goal state: {err}"));
            }
        }
    }
}

impl GoalState {
    pub fn new(
        session_id: String,
        objective: String,
        workspace: &Path,
        config: GoalConfig,
    ) -> Self {
        let now = session_store::now_ms();
        Self {
            version: SCHEMA_VERSION,
            session_id,
            objective,
            workspace: workspace.display().to_string(),
            start_git_head: git_head(workspace),
            status: GoalStatus::Running,
            config,
            criteria: Vec::new(),
            progress: Vec::new(),
            iteration: 0,
            elapsed_ms: 0,
            stalled_streak: 0,
            last_stall_fingerprint: None,
            review_rounds: 0,
            handoffs: 0,
            last_verify: Vec::new(),
            final_summary: None,
            final_evidence: None,
            blocked_reason: None,
            marks: Vec::new(),
            lessons: Vec::new(),
            touched_files: Vec::new(),
            rewinds: 0,
            engine_retries: 0,
            created_at_ms: now,
            updated_at_ms: now,
        }
    }

    /// Notes where the iteration about to run begins. `turns` is what the
    /// session's rewind timeline holds now.
    pub fn mark_iteration(&mut self, turns: usize) {
        if !self.config.persistent
            || self
                .marks
                .last()
                .is_some_and(|mark| mark.iteration == self.iteration)
        {
            return;
        }
        if self.marks.len() >= MAX_MARKS {
            self.marks.remove(0);
        }
        self.marks.push(IterationMark {
            iteration: self.iteration,
            turns,
            criteria: self.criteria.clone(),
            progressed: false,
        });
    }

    fn plan_rewind(&self, mark: usize, reason: String, requested: bool) -> Option<RewindPlan> {
        let target = self.marks.get(mark)?;
        Some(RewindPlan {
            mark,
            turns: target.turns,
            from_iteration: target.iteration,
            reason,
            requested,
        })
    }

    /// Every second stalled iteration in a row is answered with a rewind to where
    /// the stall began, and each further one in the same stall reaches one
    /// iteration deeper. Returns the plan and whether to hand off to a clean context.
    ///
    /// Not without git: the detector cannot see file changes there, so the
    /// iterations it calls idle may hold real work.
    fn plan_stall_rewind(&self, workspace: &Path, reason: String) -> Option<(RewindPlan, bool)> {
        if !self.config.persistent || self.stalled_streak == 0 || self.stalled_streak % 2 != 0 {
            return None;
        }
        git_status_short(workspace)?;
        let deeper = self.stalled_streak / 2 - 1;
        let stalled = self
            .marks
            .iter()
            .rev()
            .take_while(|mark| !mark.progressed)
            .count();
        let mark = self.marks.len().saturating_sub(stalled.max(1) + deeper);
        Some((self.plan_rewind(mark, reason, false)?, deeper > 0))
    }

    fn iteration_label(&self) -> String {
        match self.config.max_iterations {
            0 => self.iteration.to_string(),
            max => format!("{}/{max}", self.iteration),
        }
    }

    pub fn counts(&self) -> (usize, usize) {
        let done = self
            .criteria
            .iter()
            .filter(|c| c.status == CriterionStatus::Done)
            .count();
        (done, self.criteria.len())
    }

    pub fn open_criteria(&self) -> Vec<&GoalCriterion> {
        self.criteria
            .iter()
            .filter(|c| !matches!(c.status, CriterionStatus::Done))
            .collect()
    }

    pub fn current_step(&self) -> Option<String> {
        self.criteria
            .iter()
            .find(|c| c.status == CriterionStatus::InProgress)
            .or_else(|| {
                self.criteria
                    .iter()
                    .find(|c| c.status == CriterionStatus::Pending)
            })
            .map(|c| c.title.clone())
    }

    pub fn badge(&self) -> String {
        let (done, total) = self.counts();
        let mins = self.elapsed_ms / 60_000;
        let state_tag = match self.status {
            GoalStatus::Running => "",
            GoalStatus::Paused => " paused",
            GoalStatus::Done => " done",
            GoalStatus::Blocked => " blocked",
            GoalStatus::Stalled => " stalled",
            GoalStatus::BudgetExceeded => " budget",
            GoalStatus::Cancelled => " cancelled",
        };
        let mut parts = Vec::new();
        if total > 0 {
            parts.push(format!("{done}/{total}"));
        }
        if mins > 0 {
            parts.push(format!("{mins}m"));
        }
        if parts.is_empty() {
            if state_tag.is_empty() {
                "active".to_owned()
            } else {
                state_tag.trim().to_owned()
            }
        } else {
            format!("{}{state_tag}", parts.join(" · "))
        }
    }

    pub fn is_time_exceeded(&self) -> bool {
        self.config.max_minutes > 0
            && self.elapsed_ms >= self.config.max_minutes.saturating_mul(60_000)
    }

    pub fn is_iter_exceeded(&self) -> bool {
        self.config.max_iterations > 0 && self.iteration >= self.config.max_iterations
    }

    pub fn record_touched_file(&mut self, workspace: &Path, raw_path: &str) {
        let candidate = Path::new(raw_path);
        let rel = if candidate.is_absolute() {
            candidate
                .strip_prefix(workspace)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
        } else {
            Some(raw_path.trim_start_matches("./").replace('\\', "/"))
        };
        let Some(rel) = rel.filter(|s| !s.is_empty()) else {
            return;
        };
        if let Some(pos) = self.touched_files.iter().position(|p| p == &rel) {
            // Move most recently touched file to the end.
            let item = self.touched_files.remove(pos);
            self.touched_files.push(item);
        } else {
            self.touched_files.push(rel);
            if self.touched_files.len() > MAX_TOUCHED_FILES {
                let drain = self.touched_files.len() - MAX_TOUCHED_FILES;
                self.touched_files.drain(..drain);
            }
        }
        self.updated_at_ms = session_store::now_ms();
    }

    pub fn record_lesson(&mut self, lesson: String) {
        let trimmed = lesson.trim();
        if trimmed.is_empty() {
            return;
        }
        let clipped = clip_chars(trimmed, 300);
        if self.lessons.last().is_some_and(|last| last == &clipped) {
            return;
        }
        self.lessons.push(clipped);
        if self.lessons.len() > MAX_LESSONS {
            let drain = self.lessons.len() - MAX_LESSONS;
            self.lessons.drain(..drain);
        }
        self.updated_at_ms = session_store::now_ms();
    }

    pub fn record_progress(
        &mut self,
        summary: String,
        files_changed: usize,
        verify_passed: Option<bool>,
    ) {
        let trimmed = summary.trim();
        if trimmed.is_empty() {
            return;
        }
        self.progress.push(ProgressEntry {
            iteration: self.iteration,
            timestamp_ms: session_store::now_ms(),
            summary: clip_chars(trimmed, 240),
            files_changed,
            verify_passed,
        });
        if self.progress.len() > MAX_PROGRESS_LOG {
            let drain = self.progress.len() - MAX_PROGRESS_LOG;
            self.progress.drain(..drain);
        }
        self.updated_at_ms = session_store::now_ms();
    }

    pub fn format_status(&self) -> String {
        let (done, total) = self.counts();
        let mins = self.elapsed_ms / 60_000;
        let secs = (self.elapsed_ms / 1_000) % 60;
        let time_cap = if self.config.max_minutes == 0 {
            "unlimited".to_owned()
        } else {
            format!("{}m", self.config.max_minutes)
        };
        let mut out = format!(
            "Goal ({}{})\n  Objective  {}\n  Progress   iter {} · {}m {:02}s / {} · handoffs {}",
            self.status.label(),
            if self.config.persistent {
                ", persistent"
            } else {
                ""
            },
            clip_chars(&self.objective, 160),
            self.iteration_label(),
            mins,
            secs,
            time_cap,
            self.handoffs,
        );
        if self.rewinds > 0 {
            out.push_str(&format!(" · rewinds {}", self.rewinds));
        }
        if total > 0 {
            out.push_str(&format!("\n  Checklist  {done}/{total} done"));
            for item in &self.criteria {
                out.push_str(&format!(
                    "\n    {} [{}] {}",
                    item.status.icon(),
                    item.id,
                    item.title
                ));
                if let Some(note) = &item.note {
                    if !note.trim().is_empty() {
                        out.push_str(&format!(" — {}", clip_chars(note.trim(), 90)));
                    }
                }
            }
        }
        if !self.config.verify_commands.is_empty() {
            out.push_str(&format!(
                "\n  Verify     {}",
                self.config.verify_commands.join(" && ")
            ));
        }
        if !self.last_verify.is_empty() {
            out.push_str("\n  Last check");
            for v in &self.last_verify {
                let icon = if v.passed { "✓" } else { "✗" };
                let code = match (v.timed_out, v.exit_code) {
                    (true, _) => "timeout".to_owned(),
                    (false, Some(c)) => format!("exit {c}"),
                    (false, None) => "error".to_owned(),
                };
                out.push_str(&format!(
                    "\n    {icon} {} ({code}, {:.1}s)",
                    v.command,
                    v.duration_ms as f64 / 1000.0
                ));
            }
        }
        if let Some(summary) = &self.final_summary {
            out.push_str(&format!("\n  Summary    {}", clip_chars(summary, 280)));
        }
        if let Some(reason) = &self.blocked_reason {
            out.push_str(&format!("\n  Blocker    {}", clip_chars(reason, 280)));
        }
        out
    }

    /// Compact ledger injected at iteration boundaries or episodic handoffs.
    pub fn render_ledger(&self, workspace: &Path) -> String {
        let (done, total) = self.counts();
        let mut s = String::new();
        s.push_str("[GOAL STATE]\n");
        s.push_str(&format!("Objective: {}\n", self.objective));
        s.push_str(&format!(
            "Iteration: {} | Checklist: {done}/{total} done\n",
            self.iteration_label()
        ));
        if !self.criteria.is_empty() {
            s.push_str("Checklist:\n");
            for item in &self.criteria {
                s.push_str(&format!(
                    "- {} [{}] {} ({})",
                    item.status.icon(),
                    item.id,
                    item.title,
                    item.status.label()
                ));
                if let Some(note) = &item.note {
                    if !note.trim().is_empty() {
                        s.push_str(&format!(": {}", clip_chars(note.trim(), 120)));
                    }
                }
                s.push('\n');
            }
        }
        if !self.config.verify_commands.is_empty() {
            s.push_str(&format!(
                "Required verify commands: {}\n",
                self.config.verify_commands.join(" ; ")
            ));
        }
        if !self.progress.is_empty() {
            s.push_str("Recent progress:\n");
            for entry in self.progress.iter().rev().take(8).rev() {
                s.push_str(&format!("- iter {}: {}\n", entry.iteration, entry.summary));
            }
        }
        if !self.lessons.is_empty() {
            s.push_str("Failed or rewound approaches, do not repeat them:\n");
            for lesson in &self.lessons {
                s.push_str(&format!("- {lesson}\n"));
            }
        }
        if let Some(diff_stat) = git_diff_stat(workspace, self.start_git_head.as_deref()) {
            if !diff_stat.is_empty() {
                s.push_str("Workspace changes so far:\n");
                s.push_str(&diff_stat);
                s.push('\n');
            }
        } else if !self.touched_files.is_empty() {
            s.push_str(&format!(
                "Touched files: {}\n",
                self.touched_files.join(", ")
            ));
        }
        if !self.last_verify.is_empty() {
            let failing: Vec<_> = self.last_verify.iter().filter(|v| !v.passed).collect();
            if !failing.is_empty() {
                s.push_str("Last failing verification checks:\n");
                for v in failing {
                    s.push_str(&format!(
                        "- `{}` (exit {:?}): {}\n",
                        v.command,
                        v.exit_code,
                        clip_chars(&v.output_excerpt, 400)
                    ));
                }
            }
        }
        s
    }
}

/// Static system prompt block appended ONLY while Goal Mode is active.
/// Keeping this string constant preserves `llama.cpp` KV prefix caching across steps.
pub fn system_guidance() -> String {
    "\
GOAL MODE (Autonomous Long-Horizon Execution):
You are operating in autonomous Goal Mode. Work continuously until the entire objective is fully completed and verified, without stopping early to ask the user for confirmation or handing off remaining steps.
Rules:
1. On your first step, inspect the workspace as needed and call `goal_update` to establish a concrete, numbered checklist covering EVERY explicit and implicit requirement in the objective (output paths, formats, edge cases, error/crash recovery, and performance limits).
2. Execute the work methodically using your tools. Keep `goal_update` current as you finish items, discover new requirements, or pivot strategy.
3. Never leave TODOs, placeholder stubs, commented-out code, or unverified edits. Before finishing, actively test boundary and edge cases (empty/large inputs, error paths, exact CLI/output contract, and restart/idempotency where relevant), not just a single happy path.
4. If an approach stalls or after a context handoff, read the failed/rewound approaches listed in `[GOAL STATE]` and change strategy instead of repeating the same command.
5. Do NOT stop with a partial progress message. If you end a turn without calling `goal_finish`, TurnQ will automatically continue the loop.
6. Call `goal_finish(status=\"done\", summary=..., evidence=...)` ONLY after every checklist item is `done` and verified. TurnQ will automatically run deterministic verification checks and, when review is enabled, an independent fresh-context QA pass before accepting completion; if anything fails, fix it and call `goal_finish` again.
7. Call `goal_finish(status=\"blocked\", summary=...)` ONLY for genuine external blockers you cannot resolve (missing credentials, unreachable service, ambiguous destructive requirement, or tool approval denied)."
        .to_owned()
}

/// Appended to the Goal Mode block while a persistent goal runs.
pub fn persistent_guidance(config: &GoalConfig) -> String {
    format!(
        "\
PERSISTENT MODE:
This goal runs unattended, for days if it takes that. Keep working until it is done.
- TurnQ ends an iteration after {} model steps and starts the next one. Call `goal_update` whenever you finish something: the checklist is what carries over.
- When your recent changes made things worse, or you keep running into the same failure, call `goal_rewind` with the reason. TurnQ puts back the files that `edit_file` and `write_file` changed, drops that part of the conversation and continues from the earlier state. Changes made by `run_command` stay.
- After repeated iterations without progress TurnQ rewinds on its own. The goal state lists what was rewound and why. Do not take those approaches again.
- When one checklist item cannot be done, mark it `blocked` with `goal_update` and go on with the others.",
        config.max_iteration_steps
    )
}

pub fn rewind_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_REWIND,
            "description": "Give up the current approach and return to an earlier state of the goal. TurnQ ends this iteration, puts back the files that `edit_file` and `write_file` changed since then, drops that part of the conversation and continues from there. Changes made by `run_command` are not undone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "What went wrong and what to do differently. This is all that stays of the dropped work."
                    },
                    "iterations": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "How many iterations to take back, counting the current one. Default 1: only this iteration."
                    }
                },
                "required": ["reason"],
                "additionalProperties": false
            }
        }
    })
}

/// Record a `goal_rewind` call. The rewind itself runs when the turn has ended.
pub fn apply_rewind_tool(active: &mut ActiveGoal, arguments: &Value) -> Result<Value, String> {
    if !active.state.config.persistent {
        return Err("goal_rewind is only available in a persistent goal.".to_owned());
    }
    let reason = arguments["reason"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "goal_rewind requires a non-empty `reason`.".to_owned())?;
    let iterations = match arguments.get("iterations") {
        None | Some(Value::Null) => 1,
        Some(value) => value
            .as_u64()
            .filter(|&n| n >= 1)
            .ok_or_else(|| "`iterations` must be an integer of at least 1.".to_owned())?
            as usize,
    };
    let iterations = iterations.min(active.state.marks.len().max(1));
    active.rewind_request = Some(RewindRequest {
        iterations,
        reason: reason.to_owned(),
    });
    Ok(json!({
        "accepted": true,
        "iterations": iterations,
        "message": "TurnQ ends this iteration now and continues from the earlier state."
    }))
}

pub fn update_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_UPDATE,
            "description": "Record progress and update the persistent Goal Mode checklist. Call this on step 1 to create your checklist and after completing milestones so progress survives context handoffs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise summary of what you just completed or learned."
                    },
                    "criteria": {
                        "type": "array",
                        "description": "Checklist items to create or update (matched by id or title).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string", "description": "Short item identifier like '1', '2', 'tests'." },
                                "title": { "type": "string", "description": "Concrete acceptance criterion." },
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "done", "blocked"]
                                },
                                "note": { "type": "string", "description": "Optional brief evidence or note." }
                            },
                            "required": ["title", "status"],
                            "additionalProperties": false
                        }
                    },
                    "replace_criteria": {
                        "type": "boolean",
                        "description": "If true, replace the entire checklist with `criteria` instead of merging."
                    },
                    "next_step": {
                        "type": "string",
                        "description": "Brief description of the immediate next step."
                    }
                },
                "required": ["summary"],
                "additionalProperties": false
            }
        }
    })
}

pub fn finish_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_FINISH,
            "description": "Declare the autonomous goal finished (`done`) or genuinely blocked (`blocked`). When status is `done`, TurnQ runs deterministic verification checks and rejects completion if any check fails or any checklist item remains open.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["done", "blocked"],
                        "description": "Whether the goal is fully complete and verified (`done`) or blocked by an external obstacle (`blocked`)."
                    },
                    "summary": {
                        "type": "string",
                        "description": "Final summary of all work completed (or the exact blocker)."
                    },
                    "evidence": {
                        "type": "string",
                        "description": "Concrete verification commands, test results, or modified files proving completion."
                    }
                },
                "required": ["status", "summary"],
                "additionalProperties": false
            }
        }
    })
}

/// Apply a `goal_update` tool call to `ActiveGoal`.
pub fn apply_update_tool(
    active: &mut ActiveGoal,
    workspace: &Path,
    arguments: &Value,
    out: &mut TurnOutput<'_>,
) -> Result<(Value, bool), String> {
    let summary = arguments["summary"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "goal_update requires a non-empty `summary` string.".to_owned())?;

    let replace = arguments["replace_criteria"].as_bool().unwrap_or(false);
    if let Some(items) = arguments.get("criteria").and_then(Value::as_array) {
        let mut parsed = Vec::with_capacity(items.len());
        for (idx, item) in items.iter().enumerate() {
            let title = item["title"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Each criterion must have a non-empty `title`.".to_owned())?
                .to_owned();
            let status_raw = item["status"]
                .as_str()
                .ok_or_else(|| "Each criterion must have a `status`.".to_owned())?;
            let status = CriterionStatus::parse(status_raw).ok_or_else(|| {
                format!("Invalid criterion status {status_raw:?}. Use pending, in_progress, done, or blocked.")
            })?;
            let id = item["id"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| (idx + 1).to_string());
            let note = item["note"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            parsed.push(GoalCriterion {
                id,
                title,
                status,
                note,
            });
        }
        if replace || active.state.criteria.is_empty() {
            active.state.criteria = parsed;
        } else {
            for incoming in parsed {
                if let Some(existing) =
                    active.state.criteria.iter_mut().find(|c| {
                        c.id == incoming.id || c.title.eq_ignore_ascii_case(&incoming.title)
                    })
                {
                    existing.title = incoming.title;
                    existing.status = incoming.status;
                    if incoming.note.is_some() {
                        existing.note = incoming.note;
                    }
                } else {
                    active.state.criteria.push(incoming);
                }
            }
        }
    }

    let files_changed = git_changed_file_count(workspace);
    active
        .state
        .record_progress(summary.to_owned(), files_changed, None);
    active.updated_this_turn = true;
    active.save_if_enabled();

    let (done, total) = active.state.counts();
    let _ = out.event(
        "goal.updated",
        json!({
            "iteration": active.state.iteration,
            "done": done,
            "total": total,
            "summary": summary,
            "badge": active.state.badge(),
            "objective": active.state.objective,
            "status": active.state.status.label(),
            "current_step": active.state.current_step(),
        }),
    );

    Ok((
        json!({
            "ok": true,
            "done": done,
            "total": total,
            "iteration": active.state.iteration,
            "max_iterations": Some(active.state.config.max_iterations).filter(|&max| max > 0),
            "open_criteria": active
                .state
                .open_criteria()
                .iter()
                .map(|c| json!({"id": c.id, "title": c.title, "status": c.status.label()}))
                .collect::<Vec<_>>(),
        }),
        true,
    ))
}

/// Apply a `goal_finish` tool call, running deterministic verification on `done`.
pub fn apply_finish_tool(
    active: &mut ActiveGoal,
    workspace: &Path,
    arguments: &Value,
    cancel: &AtomicBool,
    out: &mut TurnOutput<'_>,
) -> Result<(Value, bool), String> {
    let status = arguments["status"]
        .as_str()
        .map(str::trim)
        .ok_or_else(|| "goal_finish requires `status` ('done' or 'blocked').".to_owned())?;
    let summary = arguments["summary"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "goal_finish requires a non-empty `summary`.".to_owned())?
        .to_owned();
    let evidence = arguments["evidence"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    match status {
        "blocked" => {
            active.finish_claim = Some(FinishClaim::Blocked {
                summary: summary.clone(),
                evidence,
            });
            active.state.blocked_reason = Some(summary.clone());
            active.updated_this_turn = true;
            active.save_if_enabled();
            Ok((
                json!({
                    "accepted": true,
                    "status": "blocked",
                    "message": "Blocker recorded. Provide a concise final report to the user explaining what was completed and what is blocked."
                }),
                true,
            ))
        }
        "done" => {
            // 1. Refuse completion while checklist items are still open.
            let open: Vec<String> = active
                .state
                .open_criteria()
                .iter()
                .map(|c| format!("[{}] {} ({})", c.id, c.title, c.status.label()))
                .collect();
            if !open.is_empty() {
                return Ok((
                    json!({
                        "accepted": false,
                        "reason": "open_criteria",
                        "open_criteria": open,
                        "message": "Cannot finish yet: some checklist items are not marked done. Finish them and update the checklist via goal_update before calling goal_finish."
                    }),
                    false,
                ));
            }

            // 2. Run deterministic verification gate (explicit --verify + auto-detected project checks).
            let _ = out.status("Verifying goal completion");
            let results = run_verification(workspace, &active.state, cancel, out)?;
            let all_passed = results.iter().all(|r| r.passed);
            let files_changed = git_changed_file_count(workspace);
            active.state.last_verify = results.clone();
            active.state.record_progress(
                if all_passed {
                    format!("Verification passed ({} check(s))", results.len())
                } else {
                    "Verification failed on goal_finish".to_owned()
                },
                files_changed,
                Some(all_passed),
            );
            active.updated_this_turn = true;

            if !all_passed {
                active.finish_claim = None;
                active.save_if_enabled();
                let failures: Vec<Value> = results
                    .iter()
                    .filter(|r| !r.passed)
                    .map(|r| {
                        json!({
                            "command": r.command,
                            "exit_code": r.exit_code,
                            "timed_out": r.timed_out,
                            "output": r.output_excerpt,
                        })
                    })
                    .collect();
                return Ok((
                    json!({
                        "accepted": false,
                        "reason": "verification_failed",
                        "failures": failures,
                        "message": "Verification failed. Fix every failing check above and call goal_finish again once everything passes."
                    }),
                    false,
                ));
            }

            active.finish_claim = Some(FinishClaim::Done { summary, evidence });
            active.save_if_enabled();
            let pending_review = active.state.config.self_review
                && active.state.review_rounds < active.state.config.max_review_rounds;
            Ok((
                json!({
                    "accepted": true,
                    "status": "done",
                    "checks_passed": results.len(),
                    "pending_independent_review": pending_review,
                    "message": "Deterministic verification passed. Write your concise final summary now."
                }),
                true,
            ))
        }
        other => Err(format!(
            "Invalid goal_finish status {other:?}. Expected 'done' or 'blocked'."
        )),
    }
}

/// Run explicit `--verify` commands and (when enabled & code changed) auto-detected project checks.
pub fn run_verification(
    workspace: &Path,
    state: &GoalState,
    cancel: &AtomicBool,
    out: &mut TurnOutput<'_>,
) -> Result<Vec<VerifyResult>, String> {
    let mut plan: Vec<(String, bool)> = state
        .config
        .verify_commands
        .iter()
        .map(|cmd| (cmd.clone(), false))
        .collect();

    if plan.is_empty() && state.config.auto_detect_checks {
        for cmd in detect_workspace_checks_with_touched(
            workspace,
            state.start_git_head.as_deref(),
            &state.touched_files,
        ) {
            plan.push((cmd, true));
        }
    }

    let timeout = Duration::from_secs(state.config.verify_timeout_secs.max(10));
    let mut results = Vec::with_capacity(plan.len());
    for (command, auto_detected) in plan {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled during verification.".to_owned());
        }
        let _ = out.status(&format!("Verifying: {}", clip_chars(&command, 48)));
        let _ = out.event(
            "goal.verify.started",
            json!({"command": command, "auto_detected": auto_detected}),
        );
        let result = run_shell_check(workspace, &command, timeout, auto_detected, cancel)?;
        let _ = out.event(
            "goal.verify.completed",
            json!({
                "command": result.command,
                "passed": result.passed,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "duration_ms": result.duration_ms,
                "auto_detected": result.auto_detected,
            }),
        );
        results.push(result);
    }
    Ok(results)
}

pub(crate) fn run_shell_check(
    workspace: &Path,
    command: &str,
    timeout: Duration,
    auto_detected: bool,
    cancel: &AtomicBool,
) -> Result<VerifyResult, String> {
    let started = Instant::now();
    let mut cmd = crate::coding_tools::shell_command(command, true);
    cmd.current_dir(workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start verification command `{command}`: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));

    let spawn_reader = |stream: Option<Box<dyn Read + Send>>, sink: Arc<Mutex<Vec<u8>>>| {
        thread::spawn(move || {
            let Some(mut reader) = stream else { return };
            let mut chunk = [0u8; 4096];
            loop {
                match reader.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if let Ok(mut guard) = sink.lock() {
                            if guard.len() < 512 * 1024 {
                                guard.extend_from_slice(&chunk[..n]);
                            }
                        }
                    }
                }
            }
        })
    };

    let t_out = spawn_reader(
        stdout.map(|s| Box::new(s) as Box<dyn Read + Send>),
        Arc::clone(&buf),
    );
    let t_err = spawn_reader(
        stderr.map(|s| Box::new(s) as Box<dyn Read + Send>),
        Arc::clone(&buf),
    );

    let mut exit_code = None;
    let mut timed_out = false;
    loop {
        if cancel.load(Ordering::Relaxed) {
            // The shell's children hold the output open, so they go with it.
            crate::coding_tools::kill_with_children(&mut child);
            let _ = t_out.join();
            let _ = t_err.join();
            return Err("Cancelled during verification.".to_owned());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                break;
            }
            Ok(None) => {
                if started.elapsed() >= timeout {
                    timed_out = true;
                    crate::coding_tools::kill_with_children(&mut child);
                    break;
                }
                thread::sleep(Duration::from_millis(80));
            }
            Err(_) => break,
        }
    }
    let _ = t_out.join();
    let _ = t_err.join();

    let raw = buf
        .lock()
        .map(|g| String::from_utf8_lossy(&g).into_owned())
        .unwrap_or_default();
    let excerpt = head_tail_truncate(&raw, MAX_VERIFY_OUTPUT_BYTES);
    let passed = !timed_out && exit_code == Some(0);
    Ok(VerifyResult {
        command: command.to_owned(),
        exit_code,
        timed_out,
        passed,
        duration_ms: started.elapsed().as_millis() as u64,
        output_excerpt: excerpt,
        auto_detected,
    })
}

/// Auto-detect sensible project verification commands only for languages touched by workspace edits.
pub(crate) fn detect_workspace_checks(workspace: &Path, start_head: Option<&str>) -> Vec<String> {
    detect_workspace_checks_with_touched(workspace, start_head, &[])
}

pub(crate) fn detect_workspace_checks_with_touched(
    workspace: &Path,
    start_head: Option<&str>,
    touched_files: &[String],
) -> Vec<String> {
    let mut changed = git_changed_files(workspace, start_head);
    for path in touched_files {
        if !changed.iter().any(|existing| existing == path) {
            changed.push(path.clone());
        }
    }
    if changed.is_empty() {
        return Vec::new();
    }
    let has_ext = |exts: &[&str]| {
        changed.iter().any(|path| {
            Path::new(path)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| exts.iter().any(|want| want.eq_ignore_ascii_case(e)))
        })
    };

    let mut checks = Vec::new();
    if workspace.join("Cargo.toml").is_file() && has_ext(&["rs", "toml"]) && binary_exists("cargo")
    {
        checks.push("cargo test".to_owned());
    }
    if workspace.join("package.json").is_file()
        && has_ext(&["ts", "tsx", "js", "jsx", "mjs", "cjs"])
    {
        if let Ok(raw) = fs::read_to_string(workspace.join("package.json")) {
            if let Ok(pkg) = serde_json::from_str::<Value>(&raw) {
                if let Some(scripts) = pkg.get("scripts").and_then(Value::as_object) {
                    let runner =
                        if workspace.join("pnpm-lock.yaml").is_file() && binary_exists("pnpm") {
                            "pnpm run"
                        } else if workspace.join("bun.lockb").is_file()
                            || workspace.join("bun.lock").is_file()
                        {
                            if binary_exists("bun") {
                                "bun run"
                            } else {
                                "npm run"
                            }
                        } else if workspace.join("yarn.lock").is_file() && binary_exists("yarn") {
                            "yarn"
                        } else {
                            "npm run"
                        };
                    if binary_exists(runner.split_whitespace().next().unwrap_or("npm")) {
                        for key in ["typecheck", "type-check", "check-types"] {
                            if scripts.contains_key(key) {
                                checks.push(format!("{runner} {key}"));
                                break;
                            }
                        }
                        if scripts.contains_key("test") {
                            let test_script = scripts["test"].as_str().unwrap_or("");
                            if !test_script.contains("no test specified") {
                                checks.push(format!("{runner} test"));
                            }
                        }
                    }
                }
            }
        }
    }
    if (workspace.join("pyproject.toml").is_file() || workspace.join("pytest.ini").is_file())
        && has_ext(&["py"])
        && binary_exists("pytest")
    {
        checks.push("pytest".to_owned());
    }
    if workspace.join("go.mod").is_file() && has_ext(&["go"]) && binary_exists("go") {
        checks.push("go test ./...".to_owned());
    }
    checks
}

fn binary_exists(name: &str) -> bool {
    Command::new(if cfg!(windows) { "where" } else { "which" })
        .arg(name)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Build the initial user prompt for iteration 1 of a goal.
pub fn initial_prompt(state: &GoalState) -> String {
    let verify_line = if state.config.verify_commands.is_empty() {
        String::new()
    } else {
        format!(
            "\nRequired verification commands that must exit 0 before completion:\n- {}\n",
            state.config.verify_commands.join("\n- ")
        )
    };
    format!(
        "AUTONOMOUS GOAL MODE ACTIVE.\n\nObjective:\n{}\n{verify_line}\n\
         Start immediately:\n\
         1. Inspect the workspace as needed and call `goal_update` with your concrete checklist.\n\
         2. Implement and verify every requirement end-to-end.\n\
         3. Call `goal_finish(status=\"done\", summary=..., evidence=...)` only when every criterion is complete and verified.",
        state.objective
    )
}

/// Build a focused continuation prompt when the model stops without calling `goal_finish`.
pub fn continuation_prompt(
    state: &GoalState,
    workspace: &Path,
    recovered_error: Option<&str>,
) -> String {
    let mut prompt = String::new();
    if let Some(err) = recovered_error {
        prompt.push_str(&format!(
            "The previous attempt hit an issue: {err}\nDo NOT repeat the same failing loop. Change your strategy, inspect the root cause, and continue toward the goal.\n\n"
        ));
    } else {
        prompt.push_str(
            "You ended the previous turn without calling `goal_finish`. Continue working autonomously on the remaining objective. Do not ask for confirmation.\n\n",
        );
    }
    push_state_and_next_step(&mut prompt, state, workspace);
    prompt
}

fn push_state_and_next_step(prompt: &mut String, state: &GoalState, workspace: &Path) {
    prompt.push_str(&state.render_ledger(workspace));
    if state.criteria.is_empty() {
        prompt.push_str("\nFirst call `goal_update` to establish your concrete checklist, then execute the next step.");
    } else {
        let open = state.open_criteria();
        if open.is_empty() {
            prompt.push_str("\nAll checklist items are marked done. Run any remaining verification and call `goal_finish(status=\"done\", ...)` with concrete evidence.");
        } else {
            prompt.push_str("\nFocus on completing the remaining unchecked items above, update progress with `goal_update`, and call `goal_finish` once everything is verified.");
        }
    }
}

/// The prompt after an iteration that TurnQ ended, with nothing wrong on the model's side.
fn resume_prompt(state: &GoalState, workspace: &Path, why: &str) -> String {
    let mut prompt = format!("{why} Continue from where you stopped.\n\n");
    push_state_and_next_step(&mut prompt, state, workspace);
    prompt
}

/// The prompt after a rewind. `files` are the ones it put back, by display name.
fn rewound_prompt(
    state: &GoalState,
    workspace: &Path,
    plan: &RewindPlan,
    files: &[String],
) -> String {
    let mut prompt = format!(
        "TurnQ rewound this goal to the start of iteration {}: the conversation since then is gone",
        plan.from_iteration
    );
    if files.is_empty() {
        prompt.push_str(" and no file needed to be put back.");
    } else {
        prompt.push_str(&format!(
            " and these files are as they were then: {}.",
            files.join(", ")
        ));
    }
    prompt.push_str(
        " Changes made by `run_command` were not undone, so check the workspace before you rely on it.\n",
    );
    prompt.push_str(&format!(
        "{}: {}\nTake a different approach. If this item cannot be done, mark it `blocked` with `goal_update` and go on with the others.\n\n",
        if plan.requested {
            "Your reason"
        } else {
            "Why"
        },
        plan.reason
    ));
    push_state_and_next_step(&mut prompt, state, workspace);
    prompt
}

/// Build the compact handoff summary when resetting a full context window between iterations.
pub fn handoff_summary(state: &GoalState, workspace: &Path) -> String {
    format!(
        "Autonomous Goal Mode episodic context handoff (completed {} iteration(s), handoff #{}).\n\n{}\n\
         Resume cleanly from the current files on disk. Inspect modified files with `read_file` if you need exact lines.",
        state.iteration,
        state.handoffs + 1,
        state.render_ledger(workspace)
    )
}

/// Independent, fresh-context critic prompt (Stage 2, no tools).
pub fn review_system_prompt() -> &'static str {
    "You are a strict, independent technical reviewer verifying whether an autonomous agent genuinely completed a user's goal. \
     Check for missing requirements, subtle bugs, stub/placeholder code, TODOs, skipped tests, or unverified claims. \
     Do NOT nitpick formatting or style if all requirements are met. \
     Start your reply with EXACTLY one line: either `VERDICT: PASS` or `VERDICT: NEEDS_WORK`. \
     If `VERDICT: NEEDS_WORK`, list only concrete, actionable gaps that must be fixed."
}

/// Independent, fresh-context adversarial QA prompt when inspection/command tools are exposed.
pub fn review_system_prompt_with_tools(can_run_commands: bool) -> &'static str {
    if can_run_commands {
        "You are an independent, fresh-context QA verifier checking whether an autonomous agent truly satisfied EVERY requirement of a user's goal. \
         You have read-only file tools plus `run_command` to run non-destructive verification checks. \
         Rules:\n\
         1. Do NOT modify or delete project files. Put any temporary test script under `/tmp` and remove it when done, or run inline checks (`python3 -c`, `sh -c`).\n\
         2. Inspect the modified/created files and run 2 to 6 targeted adversarial checks covering boundary inputs, error/edge cases, exact output paths/formats, exit codes, and any performance or persistence requirements in the Original Objective.\n\
         3. Never nitpick formatting, naming, or style. Report ONLY concrete, observed gaps or failing checks that violate the Original Objective.\n\
         4. End (or begin) your final reply with EXACTLY one verdict line: `VERDICT: PASS` if all requirements hold, or `VERDICT: NEEDS_WORK` followed by the exact failing check command, observed output, and concrete fix required."
    } else {
        "You are an independent, fresh-context technical reviewer verifying whether an autonomous agent genuinely completed a user's goal. \
         You may use read-only file tools (`read_file`, `glob_files`, `grep_files`) to inspect implementation and tests directly before judging. \
         Check for missing requirements, subtle edge-case bugs, stub/placeholder code, TODOs, or unverified claims. \
         Do NOT nitpick formatting or style if all requirements are met. \
         Begin or end your final reply with EXACTLY one line: `VERDICT: PASS` or `VERDICT: NEEDS_WORK`, listing only concrete, actionable gaps."
    }
}

pub fn review_user_prompt(
    state: &GoalState,
    summary: &str,
    evidence: Option<&str>,
    workspace: &Path,
) -> String {
    let mut s = String::new();
    s.push_str(&format!("Original Objective:\n{}\n\n", state.objective));
    if !state.criteria.is_empty() {
        s.push_str("Checklist:\n");
        for item in &state.criteria {
            s.push_str(&format!(
                "- {} [{}] {}",
                item.status.icon(),
                item.id,
                item.title
            ));
            if let Some(note) = &item.note {
                s.push_str(&format!(" ({note})"));
            }
            s.push('\n');
        }
        s.push('\n');
    }
    s.push_str(&format!("Agent's Final Summary:\n{summary}\n\n"));
    if let Some(ev) = evidence {
        s.push_str(&format!("Agent's Evidence:\n{ev}\n\n"));
    }
    if !state.last_verify.is_empty() {
        s.push_str("Deterministic Verification Results:\n");
        for v in &state.last_verify {
            s.push_str(&format!(
                "- `{}` -> passed={} exit={:?} ({:.1}s)\n",
                v.command,
                v.passed,
                v.exit_code,
                v.duration_ms as f64 / 1000.0
            ));
        }
        s.push('\n');
    }
    let has_git_status = if let Some(status) = git_status_short(workspace) {
        if !status.is_empty() {
            s.push_str(&format!(
                "Workspace `git status --short`:\n{}\n\n",
                head_tail_truncate(&status, MAX_GIT_STATUS_CHARS)
            ));
            true
        } else {
            false
        }
    } else {
        false
    };
    let has_git_diff = if let Some(diff) = git_diff_full(workspace, state.start_git_head.as_deref())
    {
        if !diff.is_empty() {
            s.push_str(&format!(
                "Workspace Diff:\n```diff\n{}\n```\n\n",
                head_tail_truncate(&diff, MAX_DIFF_CHARS_FOR_REVIEW)
            ));
            true
        } else {
            false
        }
    } else {
        false
    };
    if !has_git_status && !has_git_diff {
        if !state.touched_files.is_empty() {
            s.push_str(&format!(
                "Touched files during goal:\n- {}\n\n",
                state.touched_files.join("\n- ")
            ));
        }
        let listing = list_workspace_entries(workspace, MAX_REVIEW_WORKSPACE_ENTRIES);
        if !listing.is_empty() {
            s.push_str(&format!(
                "Workspace files (non-git snapshot):\n- {}\n\n",
                listing.join("\n- ")
            ));
        }
    }
    s.push_str("Evaluate strictly against the Original Objective and Checklist. Include `VERDICT: PASS` or `VERDICT: NEEDS_WORK`.");
    s
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewVerdict {
    Pass(String),
    NeedsWork(String),
}

pub fn parse_review_verdict(reply: &str) -> ReviewVerdict {
    let trimmed = reply.trim();
    let check_line = |line: &str| -> Option<ReviewVerdict> {
        let upper = line.trim().to_ascii_uppercase();
        if upper.contains("VERDICT: NEEDS_WORK") || upper.contains("VERDICT: FAIL") {
            return Some(ReviewVerdict::NeedsWork(trimmed.to_owned()));
        }
        if upper.contains("VERDICT: PASS") {
            return Some(ReviewVerdict::Pass(trimmed.to_owned()));
        }
        None
    };
    for line in trimmed.lines().take(5) {
        if let Some(verdict) = check_line(line) {
            return verdict;
        }
    }
    for line in trimmed.lines().rev().take(5) {
        if let Some(verdict) = check_line(line) {
            return verdict;
        }
    }
    // Fail-open on ambiguous review reply so a quirky phrasing never traps the loop.
    ReviewVerdict::Pass(trimmed.to_owned())
}

/// Compute a macro-stall fingerprint across git diff (or bounded non-git files), checklist, and verification failures.
pub fn compute_stall_fingerprint(state: &GoalState, workspace: &Path) -> String {
    let mut hasher = Sha256::new();
    let git_status = git_status_short(workspace);
    if let Some(status) = git_status {
        if let Some(diff) = git_diff_full(workspace, state.start_git_head.as_deref()) {
            hasher.update(diff.as_bytes());
        }
        hasher.update(b"\0");
        hasher.update(status.as_bytes());
        hash_untracked(workspace, &mut hasher);
    } else {
        hash_non_git_workspace(workspace, &state.touched_files, &mut hasher);
    }
    hasher.update(b"\0");
    if let Ok(criteria_json) = serde_json::to_string(&state.criteria) {
        hasher.update(criteria_json.as_bytes());
    }
    hasher.update(b"\0");
    for v in &state.last_verify {
        hasher.update(v.command.as_bytes());
        hasher.update([u8::from(v.passed)]);
        hasher.update(v.output_excerpt.as_bytes());
    }
    let digest: [u8; 32] = hasher.finalize().into();
    crate::hex::encode(&digest)
}

fn is_ignored_walk_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "node_modules" | "target" | "__pycache__" | ".venv" | "venv" | ".turnq" | ".next"
    )
}

fn turnq_state_root() -> Option<PathBuf> {
    let dir = session_store::sessions_dir()?.parent()?.to_path_buf();
    Some(fs::canonicalize(&dir).unwrap_or(dir))
}

fn is_turnq_internal_path(path: &Path, state_root: Option<&Path>) -> bool {
    if let Some(root) = state_root {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if canon.starts_with(root) {
            return true;
        }
    }
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            name.ends_with(".goal.json")
                || name.ends_with(".goal.json.tmp")
                || name.starts_with("sessions.db")
        })
}

fn hash_file_entry(workspace: &Path, path: &Path, max_hash_bytes: u64, hasher: &mut Sha256) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if !meta.is_file() {
        return;
    }
    let rel = path
        .strip_prefix(workspace)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    hasher.update(rel.as_bytes());
    hasher.update(b"\0");
    if meta.len() <= max_hash_bytes {
        if let Ok(bytes) = fs::read(path) {
            hasher.update(Sha256::digest(&bytes));
            return;
        }
    }
    let modified = meta
        .modified()
        .ok()
        .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok());
    hasher.update(meta.len().to_le_bytes());
    hasher.update(modified.map_or(0, |at| at.as_millis()).to_le_bytes());
}

fn hash_non_git_workspace(workspace: &Path, touched_files: &[String], hasher: &mut Sha256) {
    let mut seen = std::collections::BTreeSet::<PathBuf>::new();
    let state_root = turnq_state_root();
    let walker = ignore::WalkBuilder::new(workspace)
        .hidden(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .max_depth(Some(4))
        .sort_by_file_path(|a, b| a.cmp(b))
        .filter_entry(move |entry| {
            if entry.depth() == 0 {
                return true;
            }
            if is_turnq_internal_path(entry.path(), state_root.as_deref()) {
                return false;
            }
            entry
                .file_name()
                .to_str()
                .is_none_or(|name| !is_ignored_walk_dir(name))
        })
        .build();
    for entry in walker.flatten() {
        if seen.len() >= MAX_NON_GIT_FINGERPRINT_FILES {
            break;
        }
        if entry.file_type().is_some_and(|ft| ft.is_file()) {
            let p = entry.into_path();
            if seen.insert(p.clone()) {
                hash_file_entry(workspace, &p, MAX_NON_GIT_HASH_BYTES, hasher);
            }
        }
    }
    let state_root = turnq_state_root();
    for rel in touched_files {
        let p = workspace.join(rel);
        if !is_turnq_internal_path(&p, state_root.as_deref()) && seen.insert(p.clone()) {
            hash_file_entry(workspace, &p, MAX_NON_GIT_HASH_BYTES, hasher);
        }
    }
}

fn list_workspace_entries(workspace: &Path, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let state_root = turnq_state_root();
    let walker = ignore::WalkBuilder::new(workspace)
        .hidden(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .max_depth(Some(2))
        .sort_by_file_path(|a, b| a.cmp(b))
        .filter_entry(move |entry| {
            if entry.depth() == 0 {
                return true;
            }
            if is_turnq_internal_path(entry.path(), state_root.as_deref()) {
                return false;
            }
            entry
                .file_name()
                .to_str()
                .is_none_or(|name| !is_ignored_walk_dir(name))
        })
        .build();
    for entry in walker.flatten() {
        if out.len() >= limit {
            break;
        }
        if entry.depth() > 0 && entry.file_type().is_some_and(|ft| ft.is_file()) {
            let rel = entry
                .path()
                .strip_prefix(workspace)
                .unwrap_or(entry.path())
                .to_string_lossy()
                .replace('\\', "/");
            out.push(rel);
        }
    }
    out
}

/// `git diff` and `git status` name an untracked file without showing what is in
/// it, so an iteration that only edits files it created earlier would look idle.
fn hash_untracked(workspace: &Path, hasher: &mut Sha256) {
    let listing = run_git(
        workspace,
        &["ls-files", "--others", "--exclude-standard", "-z"],
    );
    for name in listing.iter().flat_map(|names| names.split('\0')) {
        let path = workspace.join(name);
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        hasher.update(name.as_bytes());
        if meta.len() <= MAX_FINGERPRINT_FILE_BYTES {
            if let Ok(bytes) = fs::read(&path) {
                hasher.update(Sha256::digest(&bytes));
            }
        } else {
            // Too large to read on every iteration: size and time stand in for it.
            let modified = meta
                .modified()
                .ok()
                .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok());
            hasher.update(meta.len().to_le_bytes());
            hasher.update(modified.map_or(0, |at| at.as_millis()).to_le_bytes());
        }
    }
}

/// Parsed `/goal ...` slash command invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalCommand {
    Help,
    Status,
    Pause,
    Resume,
    Stop,
    Start {
        objective: String,
        config: GoalConfig,
        plan_first: bool,
    },
}

/// Parse arguments after `/goal`. Supports shell-style quoted `--verify "cargo test"` flags.
pub fn parse_slash_command(raw_args: &str) -> Result<GoalCommand, String> {
    parse_command(raw_args, false)
}

/// Parse arguments after `/persistent`: those of `/goal`, for a persistent goal.
pub fn parse_persistent_command(raw_args: &str) -> Result<GoalCommand, String> {
    parse_command(raw_args, true)
}

fn parse_command(raw_args: &str, persistent: bool) -> Result<GoalCommand, String> {
    let command = if persistent { "persistent" } else { "goal" };
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return Ok(GoalCommand::Help);
    }
    let tokens = split_shell_words(trimmed)?;
    if tokens.is_empty() {
        return Ok(GoalCommand::Help);
    }
    if tokens.len() == 1 {
        match tokens[0].to_ascii_lowercase().as_str() {
            "status" => return Ok(GoalCommand::Status),
            "pause" => return Ok(GoalCommand::Pause),
            "resume" | "continue" => return Ok(GoalCommand::Resume),
            "stop" | "cancel" | "clear" => return Ok(GoalCommand::Stop),
            "help" | "-h" | "--help" => return Ok(GoalCommand::Help),
            _ => {}
        }
    }

    let mut config = GoalConfig::default();
    let (mut max_iterations, mut max_minutes, mut max_stalled) = (None, None, None);
    let mut plan_first = false;
    let mut objective_parts = Vec::new();
    let mut i = 0;
    let mut flags_open = true;
    while i < tokens.len() {
        let tok = &tokens[i];
        if flags_open && tok == "--" {
            flags_open = false;
            i += 1;
            continue;
        }
        if flags_open && tok.starts_with("--") {
            match tok.as_str() {
                "--verify" => {
                    i += 1;
                    let cmd = tokens.get(i).ok_or_else(|| {
                        "--verify requires a shell command (e.g. --verify \"cargo test\")."
                            .to_owned()
                    })?;
                    config.verify_commands.push(cmd.clone());
                    i += 1;
                    continue;
                }
                "--max-iters" | "--max-iterations" => {
                    i += 1;
                    let raw = tokens
                        .get(i)
                        .ok_or_else(|| "--max-iters requires a positive integer.".to_owned())?;
                    let val = raw
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n <= MAX_ITERATIONS_FLAG)
                        .ok_or_else(|| {
                            format!("--max-iters must be between 0 (unlimited) and {MAX_ITERATIONS_FLAG}.")
                        })?;
                    max_iterations = Some(val);
                    i += 1;
                    continue;
                }
                "--max-mins" | "--max-minutes" => {
                    i += 1;
                    let raw = tokens.get(i).ok_or_else(|| {
                        "--max-mins requires a non-negative integer (0 = unlimited).".to_owned()
                    })?;
                    let val = raw
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n <= MAX_MINUTES_FLAG)
                        .ok_or_else(|| {
                            format!(
                                "--max-mins must be between 0 (unlimited) and {MAX_MINUTES_FLAG}."
                            )
                        })?;
                    max_minutes = Some(val);
                    i += 1;
                    continue;
                }
                "--max-stalled" => {
                    i += 1;
                    let raw = tokens
                        .get(i)
                        .ok_or_else(|| "--max-stalled requires a positive integer.".to_owned())?;
                    let val = raw
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| (1..=20).contains(&n))
                        .ok_or_else(|| "--max-stalled must be between 1 and 20.".to_owned())?;
                    max_stalled = Some(val);
                    i += 1;
                    continue;
                }
                "--review" => {
                    config.self_review = true;
                    i += 1;
                    continue;
                }
                "--qa" => {
                    config.self_review = true;
                    config.qa_review = true;
                    i += 1;
                    continue;
                }
                "--no-review" => {
                    config.self_review = false;
                    config.qa_review = false;
                    i += 1;
                    continue;
                }
                "--no-auto-check" => {
                    config.auto_detect_checks = false;
                    i += 1;
                    continue;
                }
                "--plan" => {
                    plan_first = true;
                    i += 1;
                    continue;
                }
                other => {
                    return Err(format!(
                        "Unknown /{command} option {other:?}. Supported: --verify CMD, --max-iters N, --max-mins M, --plan, --review, --qa, --no-review."
                    ));
                }
            }
        }
        flags_open = false;
        objective_parts.push(tok.clone());
        i += 1;
    }

    let objective = objective_parts.join(" ").trim().to_owned();
    if objective.is_empty() {
        return Err(format!(
            "Provide a goal description, e.g. /{command} Implement feature X and add full tests."
        ));
    }
    // The budgets of a persistent goal are its own unless a flag names one.
    let budgets = if persistent {
        GoalConfig::persistent()
    } else {
        GoalConfig::default()
    };
    let config = GoalConfig {
        max_iterations: max_iterations.unwrap_or(budgets.max_iterations),
        max_minutes: max_minutes.unwrap_or(budgets.max_minutes),
        max_stalled: max_stalled.unwrap_or(budgets.max_stalled),
        persistent,
        max_iteration_steps: budgets.max_iteration_steps,
        ..config
    };
    Ok(GoalCommand::Start {
        objective,
        config,
        plan_first,
    })
}

pub fn help_text() -> &'static str {
    "Goal Mode — autonomous long-horizon execution\n\
     \n\
       /goal <objective>                  Start immediately and work autonomously until verified\n\
       /goal --verify \"CMD\" <objective>   Require CMD (repeatable) to exit 0 before finishing\n\
       /goal --plan <objective>           Draft and confirm checklist before autonomous execution\n\
       /goal --max-iters N --max-mins M   Override budgets (defaults: 100 iters, 240 mins; 0 = unlimited)\n\
       /persistent <objective>            The same without budgets, for runs of days: retries engine\n\
                                          errors and rewinds files and conversation when it stalls\n\
       /goal --review <objective>         Enable optional fresh-context diff review before finishing\n\
       /goal --qa <objective>             Enable fresh-context adversarial QA pass with read/test tools\n\
       /goal status                       Show checklist, progress, elapsed time, and last checks\n\
       /goal resume                       Continue a paused, stalled, or saved goal\n\
       /goal stop                         Cancel and clear the current goal\n\
     \n\
     Press Ctrl+C while a goal is running to pause safely without losing progress."
}

fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();
    let mut in_word = false;

    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else if ch == '\\' && q == '"' {
                    if let Some(&next) = chars.peek() {
                        if matches!(next, '"' | '\\') {
                            current.push(chars.next().unwrap());
                        } else {
                            current.push(ch);
                        }
                    } else {
                        current.push(ch);
                    }
                } else {
                    current.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    if in_word {
                        words.push(std::mem::take(&mut current));
                        in_word = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_word = true;
                } else if ch == '\\' {
                    in_word = true;
                    if let Some(next) = chars.next() {
                        current.push(next);
                    } else {
                        current.push('\\');
                    }
                } else {
                    in_word = true;
                    current.push(ch);
                }
            }
        }
    }
    if quote.is_some() {
        return Err("Unclosed quote in /goal command.".to_owned());
    }
    if in_word {
        words.push(current);
    }
    Ok(words)
}

// ---------- Persistence (~/.turnq/sessions/<id>.goal.json) ----------

fn goal_path(session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || !session_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
    {
        return None;
    }
    session_store::sessions_dir().map(|dir| dir.join(format!("{session_id}.goal.json")))
}

pub fn save(state: &GoalState) -> Result<(), String> {
    let path = goal_path(&state.session_id)
        .ok_or_else(|| "Could not resolve goal state path.".to_owned())?;
    save_to_path(&path, state)
}

fn save_to_path(path: &Path, state: &GoalState) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create goal directory {}: {e}", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|e| format!("Cannot serialize goal state: {e}"))?;
    let tmp = path.with_extension("goal.json.tmp");
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
    file.write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| format!("Cannot commit {}: {e}", path.display()))
}

pub fn load(session_id: &str) -> Option<GoalState> {
    let path = goal_path(session_id)?;
    load_from_path(&path)
}

fn load_from_path(path: &Path) -> Option<GoalState> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn delete(session_id: &str) {
    if let Some(path) = goal_path(session_id) {
        let _ = fs::remove_file(path);
    }
}

// ---------- Git Workspace Helpers ----------

fn run_git(workspace: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(workspace)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(
        String::from_utf8_lossy(&output.stdout)
            .trim_end()
            .to_owned(),
    )
}

pub fn git_head(workspace: &Path) -> Option<String> {
    run_git(workspace, &["rev-parse", "HEAD"]).filter(|s| !s.is_empty())
}

pub fn git_status_short(workspace: &Path) -> Option<String> {
    run_git(workspace, &["status", "--short"])
}

pub fn git_changed_file_count(workspace: &Path) -> usize {
    git_status_short(workspace)
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

fn git_changed_files(workspace: &Path, start_head: Option<&str>) -> Vec<String> {
    let mut files = Vec::new();
    if let Some(status) = git_status_short(workspace) {
        for line in status.lines() {
            let trimmed = line.get(3..).unwrap_or(line).trim();
            if !trimmed.is_empty() {
                let path = trimmed.split(" -> ").last().unwrap_or(trimmed).trim();
                files.push(path.to_owned());
            }
        }
    }
    if let Some(head) = start_head {
        if let Some(committed) = run_git(workspace, &["diff", "--name-only", head]) {
            for line in committed.lines() {
                let p = line.trim();
                if !p.is_empty() && !files.iter().any(|existing| existing == p) {
                    files.push(p.to_owned());
                }
            }
        }
    }
    files
}

pub fn git_diff_stat(workspace: &Path, start_head: Option<&str>) -> Option<String> {
    let diff = match start_head {
        Some(head) => run_git(workspace, &["diff", "--stat", head]),
        None => run_git(workspace, &["diff", "--stat"]),
    };
    let status = git_status_short(workspace).unwrap_or_default();
    let untracked: Vec<_> = status
        .lines()
        .filter(|l| l.starts_with("?? "))
        .map(|l| l.trim_start_matches("?? ").trim())
        .collect();
    let mut combined = diff.unwrap_or_default();
    if !untracked.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&format!("Untracked files: {}", untracked.join(", ")));
    }
    (!combined.is_empty()).then_some(combined)
}

pub fn git_diff_full(workspace: &Path, start_head: Option<&str>) -> Option<String> {
    match start_head {
        Some(head) => run_git(workspace, &["diff", head]),
        None => run_git(workspace, &["diff"]),
    }
}

fn head_tail_truncate(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let half = max_bytes / 2;
    let mut head_end = half;
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(half);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n... [{} bytes omitted] ...\n{}",
        &text[..head_end],
        omitted,
        &text[tail_start..]
    )
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = head.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", trimmed.trim_end())
    } else {
        head
    }
}

/// Decision before starting the next autonomous iteration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IterationPlan {
    Run {
        iteration: usize,
        prompt: String,
        handoff_summary: Option<String>,
        handoff_notice: Option<String>,
    },
    Stop {
        status: GoalStatus,
        notice: String,
    },
}

/// Decision immediately after one iteration completes (or errors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IterationOutcome {
    /// Continue with the next autonomous iteration using this follow-up prompt.
    Continue {
        next_prompt: String,
        notice: Option<String>,
        force_handoff: bool,
        /// Persistent goals: rewind the session first, with `Session::rewind_goal`.
        rewind: Option<RewindPlan>,
        /// Persistent goals: wait this long first, with `wait`.
        wait_ms: u64,
    },
    /// Deterministic verification passed; run the independent fresh-context review pass.
    RunReview {
        review_prompt: String,
        summary: String,
        evidence: Option<String>,
        round: usize,
    },
    /// Goal reached a stop state (done, paused, blocked, stalled, or budget exceeded).
    Finished { status: GoalStatus, notice: String },
}

/// Decision after the independent fresh-context review pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewOutcome {
    Accepted { notice: String },
    NeedsWork { next_prompt: String, notice: String },
}

/// Prepare the next iteration: enforce budgets, trigger episodic handoff if context is high,
/// increment the iteration counter, and persist state.
pub fn prepare_iteration(
    active: &mut ActiveGoal,
    workspace: &Path,
    pending_prompt: Option<String>,
    context_percent: usize,
    has_history: bool,
    force_handoff: bool,
) -> IterationPlan {
    if active.state.is_iter_exceeded() {
        active.state.status = GoalStatus::BudgetExceeded;
        active.save_if_enabled();
        return IterationPlan::Stop {
            status: GoalStatus::BudgetExceeded,
            notice: format!(
                "Goal paused at iteration limit ({}/{}). Use /goal resume to extend the budget and continue, or /goal status to inspect progress.",
                active.state.iteration, active.state.config.max_iterations
            ),
        };
    }
    if active.state.is_time_exceeded() {
        active.state.status = GoalStatus::BudgetExceeded;
        active.save_if_enabled();
        return IterationPlan::Stop {
            status: GoalStatus::BudgetExceeded,
            notice: format!(
                "Goal paused at time limit ({} min). Use /goal resume to extend the budget and continue.",
                active.state.config.max_minutes
            ),
        };
    }

    let should_handoff = has_history
        && (force_handoff
            || (active.state.iteration > 0
                && context_percent >= active.state.config.handoff_percent));
    let (handoff_text, handoff_notice) = if should_handoff {
        let text = handoff_summary(&active.state, workspace);
        active.state.handoffs += 1;
        let reason = if force_handoff {
            "recovering with fresh context".to_owned()
        } else {
            format!("context at {context_percent}%")
        };
        let notice = format!(
            "Goal handoff #{} ({reason}) — continuing with clean context and full checklist.",
            active.state.handoffs
        );
        (Some(text), Some(notice))
    } else {
        (None, None)
    };

    active.state.status = GoalStatus::Running;
    active.state.iteration += 1;
    active.state.updated_at_ms = session_store::now_ms();
    active.finish_claim = None;
    active.updated_this_turn = false;
    active.recent_failures.clear();
    active.save_if_enabled();

    let prompt = match pending_prompt {
        Some(p) => p,
        None if active.state.iteration == 1 => initial_prompt(&active.state),
        None => continuation_prompt(&active.state, workspace, None),
    };

    IterationPlan::Run {
        iteration: active.state.iteration,
        prompt,
        handoff_summary: handoff_text,
        handoff_notice,
    }
}

/// Evaluate the result of a single goal iteration and decide whether to continue,
/// run independent self-review, or stop.
pub fn evaluate_iteration(
    active: &mut ActiveGoal,
    workspace: &Path,
    turn_error: Option<(&str, &str)>,
    iter_elapsed_ms: u64,
) -> IterationOutcome {
    active.state.elapsed_ms = active.state.elapsed_ms.saturating_add(iter_elapsed_ms);
    active.state.updated_at_ms = session_store::now_ms();
    let step_cap_hit = std::mem::take(&mut active.step_cap_hit);
    let rewind_request = active.rewind_request.take();

    // 1. Check cancellation first so Ctrl+C always pauses cleanly without losing progress.
    if let Some((code, msg)) = turn_error {
        if code == "cancelled" {
            active.state.status = GoalStatus::Paused;
            active.save_if_enabled();
            return IterationOutcome::Finished {
                status: GoalStatus::Paused,
                notice: format!(
                    "Goal paused at iteration {} ({}). Progress saved — use /goal resume to continue.",
                    active.state.iteration,
                    active.state.badge()
                ),
            };
        }
        // Recoverable errors in long autonomous runs: steer/handoff and retry up to max_stalled.
        let recoverable = matches!(code, "tool_loop" | "loop_detected" | "context_limit")
            // Unattended, a call the model wrote badly is a stall to get out of too.
            || (active.state.config.persistent && matches!(code, "tool_call" | "tool_arguments"));
        // Nobody watches a persistent goal, so an engine that fell over is given
        // time to come back before the goal pauses.
        if !recoverable
            && active.state.config.persistent
            && is_engine_error(code)
            && active.state.engine_retries < MAX_ENGINE_RETRIES
        {
            active.state.engine_retries += 1;
            let wait_ms = engine_backoff_ms(active.state.engine_retries);
            active.save_if_enabled();
            return IterationOutcome::Continue {
                next_prompt: resume_prompt(
                    &active.state,
                    workspace,
                    "The previous iteration was interrupted by an error outside your work.",
                ),
                notice: Some(format!(
                    "Goal iteration {} failed ({code}): {msg} Retry {}/{MAX_ENGINE_RETRIES} in {}s.",
                    active.state.iteration,
                    active.state.engine_retries,
                    wait_ms / 1000
                )),
                force_handoff: false,
                rewind: None,
                wait_ms,
            };
        }
        if !recoverable {
            active.state.status = GoalStatus::Paused;
            active.state.blocked_reason = Some(format!("{msg} ({code})"));
            active.save_if_enabled();
            return IterationOutcome::Finished {
                status: GoalStatus::Paused,
                notice: format!(
                    "Goal paused on error ({code}): {msg}. Fix the issue and use /goal resume to continue."
                ),
            };
        }
        active.state.stalled_streak += 1;
        if active.state.stalled_streak >= active.state.config.max_stalled {
            active.state.status = GoalStatus::Stalled;
            active.state.blocked_reason = Some(format!("Repeated {code}: {msg}"));
            active.save_if_enabled();
            return IterationOutcome::Finished {
                status: GoalStatus::Stalled,
                notice: format!(
                    "Goal stopped after {} consecutive stalled iterations (last: {code} — {msg}). Use /goal status to inspect or /goal resume to retry.",
                    active.state.stalled_streak
                ),
            };
        }
        let recent_failures = std::mem::take(&mut active.recent_failures);
        active.state.record_progress(
            format!("Recovering from {code}: {}", clip_chars(msg, 120)),
            git_changed_file_count(workspace),
            None,
        );
        if let Some((plan, force_handoff)) =
            active.state.plan_stall_rewind(workspace, msg.to_owned())
        {
            active.save_if_enabled();
            let next_prompt = continuation_prompt(&active.state, workspace, Some(msg));
            return IterationOutcome::Continue {
                next_prompt,
                notice: Some(format!(
                    "Goal iteration {} hit {code} (attempt {}/{}), rewinding.",
                    active.state.iteration,
                    active.state.stalled_streak,
                    active.state.config.max_stalled
                )),
                force_handoff,
                rewind: Some(plan),
                wait_ms: 0,
            };
        }
        let lesson = if recent_failures.is_empty() {
            format!(
                "iter {} ({code}): {}",
                active.state.iteration,
                clip_chars(msg, 180)
            )
        } else {
            format!(
                "iter {} ({code}): {} | failed: {}",
                active.state.iteration,
                clip_chars(msg, 120),
                recent_failures.join("; ")
            )
        };
        active.state.record_lesson(lesson);
        active.save_if_enabled();
        let next_prompt = continuation_prompt(&active.state, workspace, Some(msg));
        return IterationOutcome::Continue {
            next_prompt,
            notice: Some(format!(
                "Goal iteration {} hit {code} (attempt {}/{}) — pivoting strategy and continuing.",
                active.state.iteration,
                active.state.stalled_streak,
                active.state.config.max_stalled
            )),
            force_handoff: matches!(code, "context_limit" | "tool_loop" | "loop_detected"),
            rewind: None,
            wait_ms: 0,
        };
    }
    active.state.engine_retries = 0;

    // The model gave up its approach. An iteration that ends this way made no
    // progress, so a goal that only ever rewinds still runs into the stall limit.
    if let Some(request) = rewind_request {
        active.finish_claim = None;
        active.state.stalled_streak += 1;
        if active.state.stalled_streak >= active.state.config.max_stalled {
            active.state.status = GoalStatus::Stalled;
            active.state.blocked_reason = Some(format!("Repeated rewinds: {}", request.reason));
            active.save_if_enabled();
            return IterationOutcome::Finished {
                status: GoalStatus::Stalled,
                notice: format!(
                    "Goal stopped after {} iterations in a row without progress (last: the model rewound, {}). Use /goal status to inspect or /goal resume to retry.",
                    active.state.stalled_streak,
                    clip_chars(&request.reason, 160)
                ),
            };
        }
        let mark = active.state.marks.len().saturating_sub(request.iterations);
        if let Some(plan) = active.state.plan_rewind(mark, request.reason, true) {
            active.save_if_enabled();
            return IterationOutcome::Continue {
                next_prompt: continuation_prompt(&active.state, workspace, None),
                notice: None,
                force_handoff: false,
                rewind: Some(plan),
                wait_ms: 0,
            };
        }
    }

    // 2. Check whether the model recorded a valid `goal_finish` claim during this iteration.
    match active.finish_claim.take() {
        Some(FinishClaim::Blocked { summary, evidence }) => {
            active.state.status = GoalStatus::Blocked;
            active.state.blocked_reason = Some(summary.clone());
            active.state.final_evidence = evidence;
            active.state.record_progress(
                format!("Blocked: {}", clip_chars(&summary, 160)),
                git_changed_file_count(workspace),
                None,
            );
            active.save_if_enabled();
            return IterationOutcome::Finished {
                status: GoalStatus::Blocked,
                notice: format!("Goal blocked: {summary}"),
            };
        }
        Some(FinishClaim::Done { summary, evidence }) => {
            active.state.stalled_streak = 0;
            if active.state.config.self_review
                && active.state.review_rounds < active.state.config.max_review_rounds
            {
                let round = active.state.review_rounds + 1;
                let review_prompt =
                    review_user_prompt(&active.state, &summary, evidence.as_deref(), workspace);
                active.save_if_enabled();
                return IterationOutcome::RunReview {
                    review_prompt,
                    summary,
                    evidence,
                    round,
                };
            }
            active.state.status = GoalStatus::Done;
            active.state.final_summary = Some(summary);
            active.state.final_evidence = evidence;
            active.save_if_enabled();
            return IterationOutcome::Finished {
                status: GoalStatus::Done,
                notice: format!("Goal completed! ({})", active.state.badge()),
            };
        }
        None => {}
    }

    // 3. Turn ended without `goal_finish`: update macro-stall detector and keep going.
    let fp = compute_stall_fingerprint(&active.state, workspace);
    let unchanged = active
        .state
        .last_stall_fingerprint
        .as_deref()
        .is_some_and(|prev| prev == fp);
    if unchanged && !active.updated_this_turn {
        active.state.stalled_streak += 1;
    } else {
        active.state.stalled_streak = 0;
        active.state.last_stall_fingerprint = Some(fp);
        if let Some(mark) = active.state.marks.last_mut() {
            mark.progressed = true;
        }
    }

    if active.state.stalled_streak >= active.state.config.max_stalled {
        active.state.status = GoalStatus::Stalled;
        active.state.blocked_reason = Some(
            "No workspace or checklist progress across multiple consecutive iterations.".to_owned(),
        );
        active.save_if_enabled();
        return IterationOutcome::Finished {
            status: GoalStatus::Stalled,
            notice: format!(
                "Goal stopped: no workspace or checklist progress for {} consecutive iterations. Use /goal status to review or /goal resume to continue.",
                active.state.stalled_streak
            ),
        };
    }

    active.save_if_enabled();
    let next_prompt = if step_cap_hit {
        resume_prompt(
            &active.state,
            workspace,
            &format!(
                "TurnQ ended the previous iteration after {} model steps, as it does in persistent mode.",
                active.state.config.max_iteration_steps
            ),
        )
    } else {
        continuation_prompt(&active.state, workspace, None)
    };
    let rewind = active
        .state
        .plan_stall_rewind(workspace, "No workspace or checklist progress.".to_owned());
    if let Some((plan, force_handoff)) = rewind {
        return IterationOutcome::Continue {
            next_prompt,
            notice: Some(format!(
                "Goal made no progress for {} iterations, rewinding.",
                active.state.stalled_streak
            )),
            force_handoff,
            rewind: Some(plan),
            wait_ms: 0,
        };
    }
    IterationOutcome::Continue {
        next_prompt,
        notice: None,
        force_handoff: false,
        rewind: None,
        wait_ms: 0,
    }
}

fn is_engine_error(code: &str) -> bool {
    matches!(
        code,
        "server_error"
            | "transport"
            | "stream_interrupted"
            | "provider_protocol"
            | "engine_start"
            | "engine_loading"
            | "engine_busy"
            | "engine_not_ready"
            | "rate_limited"
    )
}

fn engine_backoff_ms(retry: usize) -> u64 {
    5_000u64
        .saturating_mul(1 << retry.saturating_sub(1).min(16))
        .min(MAX_ENGINE_BACKOFF_MS)
}

/// Sleeps for `ms`. Returns `false` as soon as `cancel` is set.
pub fn wait(ms: u64, cancel: &AtomicBool) -> bool {
    let until = Instant::now() + Duration::from_millis(ms);
    while Instant::now() < until {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        thread::sleep(Duration::from_millis(100));
    }
    !cancel.load(Ordering::Relaxed)
}

/// The driver rewound the session by `plan`: bring the goal state back with it.
/// `files` are the ones the rewind put back. Returns a notice and the next prompt.
pub fn complete_rewind(
    active: &mut ActiveGoal,
    workspace: &Path,
    plan: &RewindPlan,
    dropped_turns: usize,
    files: &[String],
) -> (String, String) {
    let state = &mut active.state;
    if let Some(mark) = state.marks.get(plan.mark) {
        state.criteria = mark.criteria.clone();
    }
    state.marks.truncate(plan.mark);
    state.rewinds += 1;
    let span = if plan.from_iteration == state.iteration {
        format!("iteration {}", state.iteration)
    } else {
        format!("iterations {} to {}", plan.from_iteration, state.iteration)
    };
    state
        .lessons
        .push(format!("{span}: {}", clip_chars(&plan.reason, 300)));
    if state.lessons.len() > MAX_LESSONS {
        let drain = state.lessons.len() - MAX_LESSONS;
        state.lessons.drain(..drain);
    }
    state.record_progress(
        format!("Rewound to the start of iteration {}", plan.from_iteration),
        git_changed_file_count(workspace),
        None,
    );
    // The restored files must not read as progress on the next iteration.
    state.last_stall_fingerprint = Some(compute_stall_fingerprint(state, workspace));
    active.save_if_enabled();
    let state = &active.state;
    let notice = format!(
        "Goal rewound to the start of iteration {} ({dropped_turns} turn(s) dropped, {} file(s) put back): {}",
        plan.from_iteration,
        files.len(),
        clip_chars(&plan.reason, 200)
    );
    (notice, rewound_prompt(state, workspace, plan, files))
}

/// Process the verdict from the independent fresh-context review pass.
pub fn evaluate_review(
    active: &mut ActiveGoal,
    workspace: &Path,
    verdict: ReviewVerdict,
    summary: String,
    evidence: Option<String>,
) -> ReviewOutcome {
    match verdict {
        ReviewVerdict::Pass(_) => {
            active.state.status = GoalStatus::Done;
            active.state.final_summary = Some(summary);
            active.state.final_evidence = evidence;
            active.state.record_progress(
                "Independent diff review passed".to_owned(),
                git_changed_file_count(workspace),
                Some(true),
            );
            active.save_if_enabled();
            ReviewOutcome::Accepted {
                notice: format!(
                    "Goal completed and passed independent review! ({})",
                    active.state.badge()
                ),
            }
        }
        ReviewVerdict::NeedsWork(feedback) => {
            active.state.review_rounds += 1;
            active.state.record_progress(
                format!(
                    "Independent review round {} found gaps",
                    active.state.review_rounds
                ),
                git_changed_file_count(workspace),
                Some(false),
            );
            active.save_if_enabled();
            let next_prompt = format!(
                "An independent fresh-context review of your diff and verification results found gaps before completion can be accepted:\n\n\
                 {feedback}\n\n\
                 Fix every concrete issue listed above, update the checklist with `goal_update` if needed, re-verify, and call `goal_finish(status=\"done\", ...)` again."
            );
            ReviewOutcome::NeedsWork {
                next_prompt,
                notice: format!(
                    "Independent review (round {}/{}) found gaps — sending back for repair.",
                    active.state.review_rounds, active.state.config.max_review_rounds
                ),
            }
        }
    }
}

/// Extend budgets when resuming a goal that previously hit a budget or stall cap.
pub fn prepare_resume(state: &mut GoalState) {
    if state.is_iter_exceeded() {
        state.config.max_iterations = state.iteration.saturating_add(50);
    }
    if state.is_time_exceeded() && state.config.max_minutes > 0 {
        let elapsed_mins = state.elapsed_ms / 60_000;
        state.config.max_minutes = elapsed_mins.saturating_add(120);
    }
    state.stalled_streak = 0;
    state.engine_retries = 0;
    state.blocked_reason = None;
    state.status = GoalStatus::Running;
    state.updated_at_ms = session_store::now_ms();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_goal_slash_commands_and_flags() {
        assert_eq!(parse_slash_command("").unwrap(), GoalCommand::Help);
        assert_eq!(parse_slash_command("status").unwrap(), GoalCommand::Status);
        assert_eq!(parse_slash_command("pause").unwrap(), GoalCommand::Pause);
        assert_eq!(parse_slash_command("resume").unwrap(), GoalCommand::Resume);
        assert_eq!(parse_slash_command("stop").unwrap(), GoalCommand::Stop);

        let cmd = parse_slash_command(
            "--verify \"cargo test --bins\" --max-iters 50 --max-mins 180 --review Implement /goal mode cleanly",
        )
        .unwrap();
        match cmd {
            GoalCommand::Start {
                objective,
                config,
                plan_first,
            } => {
                assert_eq!(objective, "Implement /goal mode cleanly");
                assert_eq!(config.verify_commands, vec!["cargo test --bins"]);
                assert_eq!(config.max_iterations, 50);
                assert_eq!(config.max_minutes, 180);
                assert!(config.self_review);
                assert!(!plan_first);
            }
            other => panic!("unexpected {other:?}"),
        }

        let immediate = parse_slash_command("Refactor parser and add tests").unwrap();
        match immediate {
            GoalCommand::Start {
                objective,
                config,
                plan_first,
            } => {
                assert_eq!(objective, "Refactor parser and add tests");
                assert_eq!(config.max_iterations, DEFAULT_MAX_ITERATIONS);
                assert_eq!(config.max_minutes, DEFAULT_MAX_MINUTES);
                assert!(!config.self_review);
                assert!(!plan_first);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn persistent_flag_drops_the_budgets_unless_a_flag_names_one() {
        let GoalCommand::Start { config, .. } =
            parse_persistent_command("Port the parser").unwrap()
        else {
            panic!("expected a start");
        };
        assert!(config.persistent);
        assert_eq!((config.max_iterations, config.max_minutes), (0, 0));
        assert_eq!(config.max_stalled, PERSISTENT_MAX_STALLED);
        assert_eq!(config.max_iteration_steps, PERSISTENT_ITERATION_STEPS);

        let GoalCommand::Start { config, .. } =
            parse_persistent_command("--max-mins 6000 --max-stalled 6 Port it").unwrap()
        else {
            panic!("expected a start");
        };
        assert!(config.persistent);
        assert_eq!((config.max_iterations, config.max_minutes), (0, 6000));
        assert_eq!(config.max_stalled, 6);

        let GoalCommand::Start { config, .. } = parse_slash_command("Port it").unwrap() else {
            panic!("expected a start");
        };
        assert!(!config.persistent);
        assert_eq!(config.max_iteration_steps, 0);
        assert!(parse_slash_command("--max-mins 43201 Port it").is_err());
        assert_eq!(
            parse_persistent_command("status").unwrap(),
            GoalCommand::Status
        );
        let unknown = parse_persistent_command("--persistent Port it").unwrap_err();
        assert!(
            unknown.starts_with("Unknown /persistent option"),
            "{unknown}"
        );
    }

    fn persistent_goal(label: &str) -> (ActiveGoal, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "turnq-goal-{label}-{}-{}",
            std::process::id(),
            session_store::now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        assert!(Command::new("git")
            .args(["init", "--quiet"])
            .current_dir(&dir)
            .status()
            .unwrap()
            .success());
        let state = GoalState::new(
            "sess-p".to_owned(),
            "Port the parser".to_owned(),
            &dir,
            GoalConfig::persistent(),
        );
        (ActiveGoal::new(state, false), dir)
    }

    /// Starts the next iteration the way a driver and the session do together.
    fn begin(active: &mut ActiveGoal, dir: &Path, turns: usize) {
        prepare_iteration(active, dir, None, 0, false, false);
        active.state.mark_iteration(turns);
    }

    const LOOP: Option<(&str, &str)> = Some(("tool_loop", "The model kept repeating itself."));

    #[test]
    fn a_persistent_goal_has_no_iteration_limit_and_cuts_long_iterations() {
        let (mut active, dir) = persistent_goal("cut");
        active.state.iteration = 5_000;
        assert!(!active.state.is_iter_exceeded());
        assert!(matches!(
            prepare_iteration(&mut active, &dir, None, 0, false, false),
            IterationPlan::Run { .. }
        ));

        assert_eq!(active.iteration_cut(PERSISTENT_ITERATION_STEPS - 1), None);
        assert!(!active.step_cap_hit);
        assert_eq!(
            active.iteration_cut(PERSISTENT_ITERATION_STEPS),
            Some("goal_step_cap")
        );
        assert!(active.step_cap_hit);
        let IterationOutcome::Continue { next_prompt, .. } =
            evaluate_iteration(&mut active, &dir, None, 1)
        else {
            panic!("a cut iteration goes on");
        };
        assert!(
            next_prompt.contains("ended the previous iteration after 150 model steps"),
            "{next_prompt}"
        );
        assert!(!active.step_cap_hit);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_persistent_goal_waits_out_engine_errors_before_it_pauses() {
        let (mut active, dir) = persistent_goal("engine");
        begin(&mut active, &dir, 0);
        let error = Some(("server_error", "The local model engine failed."));
        let mut waits = Vec::new();
        for _ in 0..MAX_ENGINE_RETRIES {
            match evaluate_iteration(&mut active, &dir, error, 1) {
                IterationOutcome::Continue {
                    wait_ms, rewind, ..
                } => {
                    assert!(rewind.is_none());
                    waits.push(wait_ms);
                }
                other => panic!("expected a retry, got {other:?}"),
            }
        }
        assert_eq!(waits[..3], [5_000, 10_000, 20_000]);
        assert_eq!(waits.last(), Some(&MAX_ENGINE_BACKOFF_MS));
        assert_eq!(active.state.stalled_streak, 0);
        assert!(matches!(
            evaluate_iteration(&mut active, &dir, error, 1),
            IterationOutcome::Finished {
                status: GoalStatus::Paused,
                ..
            }
        ));

        // A turn that works again starts the count over.
        active.state.status = GoalStatus::Running;
        evaluate_iteration(&mut active, &dir, None, 1);
        assert_eq!(active.state.engine_retries, 0);

        // A configuration error is not waited out, and neither is any error outside persistent mode.
        let config_error = Some(("configuration", "Unknown profile."));
        assert!(matches!(
            evaluate_iteration(&mut active, &dir, config_error, 1),
            IterationOutcome::Finished { .. }
        ));
        let mut plain = ActiveGoal::new(
            GoalState::new("sess-q".into(), "x".into(), &dir, GoalConfig::default()),
            false,
        );
        assert!(matches!(
            evaluate_iteration(&mut plain, &dir, error, 1),
            IterationOutcome::Finished {
                status: GoalStatus::Paused,
                ..
            }
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stalled_persistent_goal_rewinds_to_where_the_stall_began_then_deeper() {
        let (mut active, dir) = persistent_goal("ladder");
        let criterion = |status| GoalCriterion {
            id: "1".to_owned(),
            title: "Port the lexer".to_owned(),
            status,
            note: None,
        };

        // Iteration 1 makes progress and leaves the item in progress.
        begin(&mut active, &dir, 0);
        active.state.criteria = vec![criterion(CriterionStatus::InProgress)];
        active.updated_this_turn = true;
        evaluate_iteration(&mut active, &dir, None, 1);
        assert!(active.state.marks[0].progressed);

        // Iteration 2 loops: the first answer is a new prompt in a clean context.
        begin(&mut active, &dir, 1);
        active.state.criteria = vec![criterion(CriterionStatus::Done)];
        let IterationOutcome::Continue {
            rewind,
            force_handoff,
            ..
        } = evaluate_iteration(&mut active, &dir, LOOP, 1)
        else {
            panic!("the first stall goes on");
        };
        assert!(rewind.is_none() && force_handoff);

        // Iteration 3 loops again: back to where iteration 2 began.
        begin(&mut active, &dir, 2);
        let IterationOutcome::Continue {
            rewind: Some(plan),
            force_handoff,
            ..
        } = evaluate_iteration(&mut active, &dir, LOOP, 1)
        else {
            panic!("the second stall is rewound");
        };
        assert_eq!(plan.turns, 1);
        assert!(!force_handoff);
        let (notice, prompt) =
            complete_rewind(&mut active, &dir, &plan, 2, &["src/lexer.rs".into()]);
        assert!(notice.contains("start of iteration 2 (2 turn(s) dropped, 1 file(s) put back)"));
        assert!(prompt.contains("these files are as they were then: src/lexer.rs."));
        assert!(prompt.contains("Why: The model kept repeating itself."));
        assert!(prompt.contains("- iterations 2 to 3: The model kept repeating itself."));
        // The checklist is the one iteration 2 started from, and its mark is gone.
        assert_eq!(active.state.criteria[0].status, CriterionStatus::InProgress);
        assert_eq!(active.state.marks.len(), 1);
        assert_eq!(active.state.rewinds, 1);

        // Two more stalls: the next rewind also takes back iteration 1 and clears the context.
        begin(&mut active, &dir, 1);
        assert!(matches!(
            evaluate_iteration(&mut active, &dir, LOOP, 1),
            IterationOutcome::Continue { rewind: None, .. }
        ));
        begin(&mut active, &dir, 2);
        let IterationOutcome::Continue {
            rewind: Some(plan),
            force_handoff,
            ..
        } = evaluate_iteration(&mut active, &dir, LOOP, 1)
        else {
            panic!("the fourth stall is rewound");
        };
        assert_eq!(plan.turns, 0);
        assert!(force_handoff);

        // Without git the detector is blind to files, so its word is not enough.
        let bare = dir.with_extension("bare");
        fs::create_dir_all(&bare).unwrap();
        assert!(git_status_short(&bare).is_none());
        active.state.stalled_streak = 1;
        begin(&mut active, &bare, 3);
        assert!(matches!(
            evaluate_iteration(&mut active, &bare, LOOP, 1),
            IterationOutcome::Continue { rewind: None, .. }
        ));
        let _ = fs::remove_dir_all(&bare);

        // Outside persistent mode a stall is never rewound.
        let mut plain = ActiveGoal::new(
            GoalState::new("sess-q".into(), "x".into(), &dir, GoalConfig::default()),
            false,
        );
        for _ in 0..2 {
            prepare_iteration(&mut plain, &dir, None, 0, false, false);
            plain.state.mark_iteration(0);
            assert!(matches!(
                evaluate_iteration(&mut plain, &dir, LOOP, 1),
                IterationOutcome::Continue { rewind: None, .. }
            ));
        }
        assert!(plain.state.marks.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn editing_an_untracked_file_counts_as_progress() {
        let (mut active, dir) = persistent_goal("untracked");
        let file = dir.join("notes.txt");
        fs::write(&file, "first").unwrap();
        let before = compute_stall_fingerprint(&active.state, &dir);
        assert_eq!(before, compute_stall_fingerprint(&active.state, &dir));
        // `git status` shows the same line for it before and after.
        fs::write(&file, "second").unwrap();
        assert_ne!(before, compute_stall_fingerprint(&active.state, &dir));

        begin(&mut active, &dir, 0);
        evaluate_iteration(&mut active, &dir, None, 1);
        begin(&mut active, &dir, 1);
        fs::write(&file, "third").unwrap();
        evaluate_iteration(&mut active, &dir, None, 1);
        assert_eq!(active.state.stalled_streak, 0);
        assert!(active.state.marks.iter().all(|mark| mark.progressed));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_model_can_ask_for_a_rewind_but_not_forever() {
        let (mut active, dir) = persistent_goal("request");
        begin(&mut active, &dir, 0);
        active.updated_this_turn = true;
        evaluate_iteration(&mut active, &dir, None, 1);
        begin(&mut active, &dir, 1);

        assert!(apply_rewind_tool(&mut active, &json!({"reason": " "})).is_err());
        assert!(apply_rewind_tool(&mut active, &json!({"reason": "x", "iterations": 0})).is_err());
        let accepted = apply_rewind_tool(
            &mut active,
            &json!({"reason": "The new lexer broke every test.", "iterations": 9}),
        )
        .unwrap();
        // No more than the goal has marks for.
        assert_eq!(accepted["iterations"], 2);
        assert_eq!(active.iteration_cut(1), Some("goal_rewind"));

        let IterationOutcome::Continue {
            rewind: Some(plan), ..
        } = evaluate_iteration(&mut active, &dir, None, 1)
        else {
            panic!("the request is carried out");
        };
        assert_eq!(plan.turns, 0);
        assert!(active.rewind_request.is_none());
        let (_, prompt) = complete_rewind(&mut active, &dir, &plan, 2, &[]);
        assert!(prompt.contains("no file needed to be put back"));
        assert!(prompt.contains("Your reason: The new lexer broke every test."));

        // A goal that does nothing but rewind runs into the stall limit.
        active.state.stalled_streak = PERSISTENT_MAX_STALLED - 1;
        begin(&mut active, &dir, 0);
        apply_rewind_tool(&mut active, &json!({"reason": "Again."})).unwrap();
        assert!(matches!(
            evaluate_iteration(&mut active, &dir, None, 1),
            IterationOutcome::Finished {
                status: GoalStatus::Stalled,
                ..
            }
        ));

        let mut plain = ActiveGoal::new(
            GoalState::new("sess-q".into(), "x".into(), &dir, GoalConfig::default()),
            false,
        );
        assert!(apply_rewind_tool(&mut plain, &json!({"reason": "x"})).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_review_verdicts() {
        assert!(matches!(
            parse_review_verdict("VERDICT: PASS\nEverything looks complete."),
            ReviewVerdict::Pass(_)
        ));
        assert!(matches!(
            parse_review_verdict("VERDICT: NEEDS_WORK\n- Missing test for edge case X"),
            ReviewVerdict::NeedsWork(_)
        ));
    }

    #[test]
    fn persists_and_reloads_goal_state_atomically() {
        let dir = std::env::temp_dir().join(format!("turnq-goal-test-{}", session_store::now_ms()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.goal.json");
        let mut state = GoalState::new(
            "sess-1".to_owned(),
            "Build feature X".to_owned(),
            &dir,
            GoalConfig::default(),
        );
        state.criteria.push(GoalCriterion {
            id: "1".to_owned(),
            title: "Write code".to_owned(),
            status: CriterionStatus::Done,
            note: Some("done".to_owned()),
        });
        save_to_path(&path, &state).unwrap();
        let loaded = load_from_path(&path).unwrap();
        assert_eq!(loaded.objective, "Build feature X");
        assert_eq!(loaded.criteria.len(), 1);
        assert_eq!(loaded.counts(), (1, 1));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn goal_finish_rejects_open_criteria_and_failed_verify() {
        let dir = std::env::temp_dir().join(format!("turnq-goal-gate-{}", session_store::now_ms()));
        let _ = fs::create_dir_all(&dir);
        let cfg = GoalConfig {
            verify_commands: vec!["exit 1".to_owned()],
            auto_detect_checks: false,
            ..Default::default()
        };
        let state = GoalState::new("sess-2".to_owned(), "Fix bug".to_owned(), &dir, cfg);
        let mut active = ActiveGoal::new(state, false);
        let cancel = AtomicBool::new(false);
        let mut sink = Vec::new();
        let mut out = TurnOutput::new(&mut sink, crate::events::OutputMode::Plain, 1);

        // Add one pending item via goal_update
        let (res, ok) = apply_update_tool(
            &mut active,
            &dir,
            &json!({
                "summary": "Planned fix",
                "criteria": [{"id": "1", "title": "Fix parser", "status": "pending"}]
            }),
            &mut out,
        )
        .unwrap();
        assert!(ok);
        assert_eq!(res["total"], 1);

        // Calling finish while criterion is pending must be rejected
        let (res, ok) = apply_finish_tool(
            &mut active,
            &dir,
            &json!({"status": "done", "summary": "All good"}),
            &cancel,
            &mut out,
        )
        .unwrap();
        assert!(!ok);
        assert_eq!(res["reason"], "open_criteria");

        // Mark criterion done
        let (_, ok) = apply_update_tool(
            &mut active,
            &dir,
            &json!({
                "summary": "Fixed parser",
                "criteria": [{"id": "1", "title": "Fix parser", "status": "done"}]
            }),
            &mut out,
        )
        .unwrap();
        assert!(ok);

        // Verify command `exit 1` must reject finish
        let (res, ok) = apply_finish_tool(
            &mut active,
            &dir,
            &json!({"status": "done", "summary": "All good"}),
            &cancel,
            &mut out,
        )
        .unwrap();
        assert!(!ok);
        assert_eq!(res["reason"], "verification_failed");
        assert!(active.finish_claim.is_none());

        // Passing verify command accepts finish
        active.state.config.verify_commands = vec!["echo ok".to_owned()];
        let (res, ok) = apply_finish_tool(
            &mut active,
            &dir,
            &json!({"status": "done", "summary": "All good", "evidence": "echo ok passed"}),
            &cancel,
            &mut out,
        )
        .unwrap();
        assert!(ok);
        assert_eq!(res["accepted"], true);
        assert!(matches!(
            active.finish_claim,
            Some(FinishClaim::Done { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_shell_check_preserves_quoted_arguments() {
        let dir = std::env::temp_dir().join(format!(
            "turnq-goal-shell-quote-{}-{}",
            std::process::id(),
            session_store::now_ms()
        ));
        let _ = fs::create_dir_all(&dir);
        fs::write(dir.join("sample.txt"), "return a + b;\n").unwrap();
        let cancel = AtomicBool::new(false);

        let cmd_shell = matches!(crate::shell::current(), crate::shell::Shell::Cmd);
        let pass_cmd = if cmd_shell {
            "findstr /C:\"return a + b;\" sample.txt"
        } else {
            "grep -q \"return a + b;\" sample.txt"
        };
        let fail_cmd = if cmd_shell {
            "findstr /C:\"return a * b;\" sample.txt"
        } else {
            "grep -q \"return a * b;\" sample.txt"
        };

        let pass =
            run_shell_check(&dir, pass_cmd, Duration::from_secs(10), false, &cancel).unwrap();
        assert!(pass.passed, "expected quoted match to pass: {pass:?}");

        let fail =
            run_shell_check(&dir, fail_cmd, Duration::from_secs(10), false, &cancel).unwrap();
        assert!(!fail.passed, "expected non-match to fail: {fail:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_git_workspace_progress_checks_and_review_snapshot_work() {
        let dir = std::env::temp_dir().join(format!(
            "turnq-goal-nongit-{}-{}",
            std::process::id(),
            session_store::now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        assert!(git_status_short(&dir).is_none());

        let mut state = GoalState::new(
            "sess-ng".to_owned(),
            "Implement parser without git".to_owned(),
            &dir,
            GoalConfig::default(),
        );
        let fp0 = compute_stall_fingerprint(&state, &dir);
        fs::write(dir.join("src/app.py"), "def f(x): return x\n").unwrap();
        state.record_touched_file(&dir, "src/app.py");
        let fp1 = compute_stall_fingerprint(&state, &dir);
        assert_ne!(
            fp0, fp1,
            "creating a file in non-git workspace must change fingerprint"
        );

        fs::write(dir.join("src/app.py"), "def f(x): return x + 1\n").unwrap();
        let fp2 = compute_stall_fingerprint(&state, &dir);
        assert_ne!(
            fp1, fp2,
            "editing a file in non-git workspace must change fingerprint"
        );

        // Auto-detected checks use touched_files when git is unavailable.
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname=\"x\"\nversion=\"0.1.0\"\n",
        )
        .unwrap();
        state.record_touched_file(&dir, "src/lib.rs");
        let checks = detect_workspace_checks_with_touched(&dir, None, &state.touched_files);
        if binary_exists("cargo") {
            assert!(checks.iter().any(|c| c == "cargo test"), "{checks:?}");
        }

        // Review prompt exposes non-git touched files and workspace snapshot.
        let prompt = review_user_prompt(&state, "Done", Some("ran smoke"), &dir);
        assert!(prompt.contains("Touched files during goal:"), "{prompt}");
        assert!(prompt.contains("src/app.py"), "{prompt}");
        assert!(
            prompt.contains("Workspace files (non-git snapshot):"),
            "{prompt}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tool_loop_recovery_records_failed_approach_lesson_for_handoff() {
        let dir = std::env::temp_dir().join(format!(
            "turnq-goal-lesson-{}-{}",
            std::process::id(),
            session_store::now_ms()
        ));
        let _ = fs::create_dir_all(&dir);
        let mut active = ActiveGoal::new(
            GoalState::new(
                "sess-loop".to_owned(),
                "Fix failing recovery test".to_owned(),
                &dir,
                GoalConfig::default(),
            ),
            false,
        );
        prepare_iteration(&mut active, &dir, None, 10, false, false);
        active.record_failure_hint("run_command `pytest tests/test_wal.py` (exit 1)");

        let IterationOutcome::Continue {
            next_prompt,
            force_handoff,
            ..
        } = evaluate_iteration(
            &mut active,
            &dir,
            Some(("tool_loop", "The model kept repeating the same tool calls.")),
            100,
        )
        else {
            panic!("expected recoverable continue");
        };
        assert!(force_handoff);
        assert_eq!(active.state.lessons.len(), 1);
        assert!(active.state.lessons[0].contains("pytest tests/test_wal.py"));
        assert!(next_prompt.contains("Failed or rewound approaches, do not repeat them:"));
        assert!(next_prompt.contains("pytest tests/test_wal.py"));

        let handoff = handoff_summary(&active.state, &dir);
        assert!(handoff.contains("pytest tests/test_wal.py"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qa_flag_and_tail_verdict_parsing_work() {
        let GoalCommand::Start { config, .. } =
            parse_slash_command("--qa Verify edge cases").unwrap()
        else {
            panic!("expected start");
        };
        assert!(config.self_review);
        assert!(config.qa_review);

        let GoalCommand::Start { config, .. } =
            parse_slash_command("--qa --no-review Verify edge cases").unwrap()
        else {
            panic!("expected start");
        };
        assert!(!config.self_review);
        assert!(!config.qa_review);

        let tail_needs_work = "Checked 4 boundary cases:\n1. empty input ok\n2. large input ok\n3. zero crashed with ZeroDivisionError\n4. permissions ok\n5. cleanup ok\n\nVERDICT: NEEDS_WORK\n- Handle input 0 without crashing.";
        assert!(matches!(
            parse_review_verdict(tail_needs_work),
            ReviewVerdict::NeedsWork(_)
        ));
    }
}
