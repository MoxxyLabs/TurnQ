//! Lightweight native benchmark evaluator (`turnq eval`).
//!
//! Runs a JSON or JSONL task suite against one or more local git repositories
//! using isolated detached `git worktree` sandboxes at `HEAD`. Each attempt
//! reuses the warm local model session, enforces optional per-attempt model-step
//! and generated-token budgets, applies deterministic `cand_gate` checks
//! (non-empty diff, optional test-file isolation, mandatory executable shell
//! checks for verification), supports single-arm and counterbalanced paired ABBA
//! evaluation on one warm server, computes exact Wilson 95% confidence intervals,
//! paired task-level bootstrap CIs, exact McNemar statistics, and exports full
//! multi-turn tool trajectories for adapter training and contrastive analysis.

use crate::code_nav::ReadPolicy;
use crate::coding_tools::truncate_output;
use crate::config::AdapterSelection;
use crate::events::{OutputMode, TurnOutput};
use crate::foundry_packs::DocPacksMode;
use crate::hex;
use crate::provider::Timings;
use crate::session::{AttemptBudget, Selection, Session};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MAX_TRACE_CHARS: usize = 48_000;
pub const DEFAULT_CHECK_TIMEOUT_SECS: u64 = 180;
const MAX_CHECK_READ_BYTES: u64 = 256 * 1024;
const MAX_CHECK_OUTPUT_BYTES: usize = 4096;
const BOOTSTRAP_RESAMPLES: usize = 2_000;
const BOOTSTRAP_SEED: u64 = 0x4B45_524E_4142_4241;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EvalTask {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub checks: Vec<String>,
    #[serde(default)]
    pub allow_test_edits: bool,
    #[serde(default)]
    pub repo: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairedOrder {
    #[default]
    Abba,
    Baab,
}

impl PairedOrder {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "abba" => Some(Self::Abba),
            "baab" => Some(Self::Baab),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Abba => "abba",
            Self::Baab => "baab",
        }
    }

    /// Order for replicate `rep` (0-indexed) on task `task_idx`. Counterbalances
    /// across tasks so half the tasks lead with arm A and half with arm B, and
    /// flips order across replicates inside each task (`ABBA` / `BAAB`).
    fn arm_b_first(self, task_idx: usize, rep: usize) -> bool {
        let base_b_first = matches!(self, Self::Baab);
        let task_flip = task_idx % 2 == 1;
        // ABBA pattern over replicate pairs: rep 0 -> A,B; rep 1 -> B,A; rep 2 -> B,A; rep 3 -> A,B
        let rep_flip = matches!(rep % 4, 1 | 2);
        base_b_first ^ task_flip ^ rep_flip
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedArms {
    pub arm_a: String,
    pub arm_b: String,
}

impl PairedArms {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let mut parts = raw.split(',');
        let Some(a) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            return Err("--paired requires ARM_A,ARM_B (for example off,mod-jsts-repro).".into());
        };
        let Some(b) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
            return Err("--paired requires ARM_A,ARM_B (for example off,mod-jsts-repro).".into());
        };
        if parts.next().is_some() {
            return Err("--paired accepts exactly two comma-separated arms: ARM_A,ARM_B.".into());
        }
        Ok(Self {
            arm_a: a.to_owned(),
            arm_b: b.to_owned(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct EvalOptions {
    pub suite_path: PathBuf,
    pub repo_path: Option<PathBuf>,
    pub k: usize,
    pub extra_checks: Vec<String>,
    pub allow_test_edits: bool,
    pub check_timeout_secs: u64,
    pub max_steps: Option<usize>,
    pub max_generated_tokens: Option<u64>,
    pub doc_packs: Option<DocPacksMode>,
    pub nav_policy: Option<ReadPolicy>,
    pub paired: Option<PairedArms>,
    pub order: PairedOrder,
    pub require_complete_pairs: bool,
    pub jsonl: bool,
    pub out_path: Option<PathBuf>,
    pub attempts_out_path: Option<PathBuf>,
    pub baseline_path: Option<PathBuf>,
    pub export_traces_path: Option<PathBuf>,
    pub export_trajectories_path: Option<PathBuf>,
    pub max_trace_chars: usize,
    pub min_net: Option<i64>,
    pub no_regressions: bool,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            suite_path: PathBuf::new(),
            repo_path: None,
            k: 1,
            extra_checks: Vec::new(),
            allow_test_edits: false,
            check_timeout_secs: DEFAULT_CHECK_TIMEOUT_SECS,
            max_steps: None,
            max_generated_tokens: None,
            doc_packs: None,
            nav_policy: None,
            paired: None,
            order: PairedOrder::Abba,
            require_complete_pairs: false,
            jsonl: false,
            out_path: None,
            attempts_out_path: None,
            baseline_path: None,
            export_traces_path: None,
            export_trajectories_path: None,
            max_trace_chars: DEFAULT_MAX_TRACE_CHARS,
            min_net: None,
            no_regressions: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptStatus {
    Verified,
    Unverified,
    #[default]
    Failed,
    InfraError,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub command: String,
    pub exit_code: Option<i32>,
    pub passed: bool,
    pub timed_out: bool,
    pub output: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttemptOutcome {
    pub id: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_commit: Option<String>,
    #[serde(default)]
    pub status: AttemptStatus,
    #[serde(default)]
    pub verified: bool,
    pub passed_gate: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination_reason: Option<String>,
    #[serde(default)]
    pub model_steps: usize,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub generated_tokens: u64,
    #[serde(default)]
    pub tool_calls: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub compaction_events: u32,
    #[serde(default)]
    pub mask_events: u32,
    #[serde(default)]
    pub summary_events: u32,
    #[serde(default)]
    pub overflow_retries: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fresh_prefill_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<f64>,
    #[serde(default)]
    pub outline_reads: u32,
    #[serde(default)]
    pub symbol_reads: u32,
    #[serde(default)]
    pub range_reads: u32,
    #[serde(default)]
    pub unresolved_symbols: u32,
    #[serde(default)]
    pub guard_steers: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed_files: Vec<String>,
    pub changed_lines: usize,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub diff_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicate_of: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<CheckOutcome>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub diff: String,
    #[serde(skip)]
    pub trajectory_messages: Vec<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalTaskOutcome {
    pub id: String,
    pub passed: bool,
    pub survivors: usize,
    pub unique_survivors: usize,
    #[serde(default)]
    pub mean_pass_rate: f64,
    pub winner_id: Option<usize>,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub winning_diff: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<AttemptOutcome>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct WilsonCi {
    pub lower_pct: f64,
    pub upper_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PairedComparison {
    pub shared_tasks: usize,
    #[serde(default)]
    pub missing_in_baseline: usize,
    #[serde(default)]
    pub missing_in_candidate: usize,
    #[serde(default)]
    pub exact_task_match: bool,
    pub baseline_passed: usize,
    pub candidate_passed: usize,
    pub wins: usize,
    pub losses: usize,
    pub net_delta: i64,
    pub mcnemar_p_two_sided: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PairedAbArmStats {
    pub arm: String,
    pub mean_pass_pct: f64,
    pub oracle_passed: usize,
    pub attempts_total: usize,
    pub attempts_passed: usize,
    pub infra_errors: usize,
    pub mean_steps: f64,
    pub mean_generated_tokens: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PairedAbSummary {
    pub order: PairedOrder,
    pub k: usize,
    pub tasks: usize,
    pub complete_pairs: bool,
    pub arm_a: PairedAbArmStats,
    pub arm_b: PairedAbArmStats,
    pub mean_diff_pp: f64,
    pub bootstrap_ci_95_pp: [f64; 2],
    pub oracle_wins: usize,
    pub oracle_losses: usize,
    pub oracle_net_delta: i64,
    pub oracle_mcnemar_p_two_sided: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalReport {
    pub schema_version: u32,
    pub timestamp_unix: u64,
    pub suite: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub profile: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    pub k: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_generated_tokens: Option<u64>,
    pub total: usize,
    pub passed: usize,
    pub pass_rate_pct: f64,
    pub wilson_ci_95: WilsonCi,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_vs_baseline: Option<PairedComparison>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_ab: Option<PairedAbSummary>,
    pub tasks: Vec<EvalTaskOutcome>,
}

/// Load tasks from either a JSONL file (one JSON object per non-empty line) or a JSON array.
pub fn load_suite(path: &Path) -> Result<Vec<EvalTask>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read eval suite {}: {e}.", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("Eval suite {} is empty.", path.display()));
    }
    let tasks: Vec<EvalTask> = if trimmed.starts_with('[') {
        serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid JSON array in {}: {e}.", path.display()))?
    } else {
        let mut out = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let ln = line.trim();
            if ln.is_empty() {
                continue;
            }
            let task: EvalTask = serde_json::from_str(ln).map_err(|e| {
                format!(
                    "Invalid JSONL task on line {} of {}: {e}.",
                    idx + 1,
                    path.display()
                )
            })?;
            out.push(task);
        }
        out
    };
    if tasks.is_empty() {
        return Err(format!(
            "Eval suite {} contains zero tasks.",
            path.display()
        ));
    }
    let mut seen = BTreeMap::new();
    for t in &tasks {
        if t.id.trim().is_empty() {
            return Err("Every eval task must have a non-empty `id`.".into());
        }
        if t.prompt.trim().is_empty() {
            return Err(format!("Eval task {:?} has an empty `prompt`.", t.id));
        }
        if seen.insert(t.id.clone(), true).is_some() {
            return Err(format!("Duplicate eval task id {:?} in suite.", t.id));
        }
    }
    Ok(tasks)
}

/// Exact Wilson score 95% confidence interval (`z = 1.959963984540054`) in percentages.
pub fn wilson_ci_95(passed: usize, total: usize) -> WilsonCi {
    if total == 0 {
        return WilsonCi {
            lower_pct: 0.0,
            upper_pct: 0.0,
        };
    }
    let n = total as f64;
    let p = passed as f64 / n;
    let z = 1.959_963_984_540_054_f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    WilsonCi {
        lower_pct: ((center - half).clamp(0.0, 1.0) * 1000.0).round() / 10.0,
        upper_pct: ((center + half).clamp(0.0, 1.0) * 1000.0).round() / 10.0,
    }
}

/// Exact two-sided McNemar binomial p-value for discordant pairs `(wins, losses)`.
pub fn exact_mcnemar_two_sided(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    if n == 0 {
        return 1.0;
    }
    let k = wins.min(losses);
    let mut one_sided = 0.0_f64;
    let log2_n = (n as f64) * std::f64::consts::LN_2;
    let mut log_binom = 0.0_f64;
    for i in 0..=k {
        if i > 0 {
            log_binom += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        one_sided += (log_binom - log2_n).exp();
    }
    (2.0 * one_sided).min(1.0)
}

/// Deterministic task-level paired percentile bootstrap 95% CI (in percentage points)
/// over per-task differences `d_i = mean_s(Y_{B,i,s} - Y_{A,i,s})`.
pub fn paired_bootstrap_ci_95_pp(task_diffs: &[f64]) -> [f64; 2] {
    let n = task_diffs.len();
    if n == 0 {
        return [0.0, 0.0];
    }
    if n == 1 {
        let v = round1(task_diffs[0] * 100.0);
        return [v, v];
    }
    let mut state = BOOTSTRAP_SEED;
    let mut means = Vec::with_capacity(BOOTSTRAP_RESAMPLES);
    for _ in 0..BOOTSTRAP_RESAMPLES {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            let idx = (splitmix64(&mut state) as usize) % n;
            sum += task_diffs[idx];
        }
        means.push((sum / n as f64) * 100.0);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo_idx =
        ((BOOTSTRAP_RESAMPLES as f64 * 0.025).floor() as usize).min(BOOTSTRAP_RESAMPLES - 1);
    let hi_idx =
        ((BOOTSTRAP_RESAMPLES as f64 * 0.975).ceil() as usize).min(BOOTSTRAP_RESAMPLES - 1);
    [round1(means[lo_idx]), round1(means[hi_idx])]
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// Compare candidate report against a baseline report, reporting task-set mismatch explicitly.
pub fn compare_reports(baseline: &EvalReport, candidate: &EvalReport) -> PairedComparison {
    let base_map: BTreeMap<&str, bool> = baseline
        .tasks
        .iter()
        .map(|t| (t.id.as_str(), t.passed))
        .collect();
    let cand_ids: BTreeSet<&str> = candidate.tasks.iter().map(|t| t.id.as_str()).collect();
    let mut shared = 0usize;
    let mut base_pass = 0usize;
    let mut cand_pass = 0usize;
    let mut wins = 0usize;
    let mut losses = 0usize;
    for t in &candidate.tasks {
        if let Some(&b_ok) = base_map.get(t.id.as_str()) {
            shared += 1;
            if b_ok {
                base_pass += 1;
            }
            if t.passed {
                cand_pass += 1;
            }
            match (b_ok, t.passed) {
                (false, true) => wins += 1,
                (true, false) => losses += 1,
                _ => {}
            }
        }
    }
    let missing_in_baseline = cand_ids
        .iter()
        .filter(|id| !base_map.contains_key(**id))
        .count();
    let missing_in_candidate = base_map
        .keys()
        .filter(|id| !cand_ids.contains(**id))
        .count();
    let exact_task_match =
        missing_in_baseline == 0 && missing_in_candidate == 0 && shared == baseline.tasks.len();
    PairedComparison {
        shared_tasks: shared,
        missing_in_baseline,
        missing_in_candidate,
        exact_task_match,
        baseline_passed: base_pass,
        candidate_passed: cand_pass,
        wins,
        losses,
        net_delta: wins as i64 - losses as i64,
        mcnemar_p_two_sided: (exact_mcnemar_two_sided(wins, losses) * 10_000.0).round() / 10_000.0,
    }
}

/// Enforce optional promotion / CI gate thresholds on a completed report.
#[cfg(test)]
pub fn check_gates(
    report: &EvalReport,
    min_net: Option<i64>,
    no_regressions: bool,
) -> Result<(), String> {
    check_gates_strict(report, min_net, no_regressions, false)
}

pub fn check_gates_strict(
    report: &EvalReport,
    min_net: Option<i64>,
    no_regressions: bool,
    require_complete_pairs: bool,
) -> Result<(), String> {
    if require_complete_pairs {
        if let Some(ab) = &report.paired_ab {
            if !ab.complete_pairs {
                return Err(format!(
                    "Eval gate failed: incomplete paired ABBA run (infra errors: arm_a={}, arm_b={}).",
                    ab.arm_a.infra_errors, ab.arm_b.infra_errors
                ));
            }
        } else if let Some(cmp) = &report.paired_vs_baseline {
            if !cmp.exact_task_match {
                return Err(format!(
                    "Eval gate failed: task sets differ (shared={}, missing_in_baseline={}, missing_in_candidate={}).",
                    cmp.shared_tasks, cmp.missing_in_baseline, cmp.missing_in_candidate
                ));
            }
        } else {
            return Err(
                "--require-complete-pairs requires either --paired ARM_A,ARM_B or --baseline FILE."
                    .into(),
            );
        }
    }
    if min_net.is_some() || no_regressions {
        if let Some(ab) = &report.paired_ab {
            if let Some(req_net) = min_net {
                if ab.oracle_net_delta < req_net {
                    return Err(format!(
                        "Eval gate failed: paired net delta {} (W={} L={}) is below required --min-net {}.",
                        ab.oracle_net_delta, ab.oracle_wins, ab.oracle_losses, req_net
                    ));
                }
            }
            if no_regressions && ab.oracle_losses > 0 {
                return Err(format!(
                    "Eval gate failed: {} regression(s) detected in paired run (W={} L={}).",
                    ab.oracle_losses, ab.oracle_wins, ab.oracle_losses
                ));
            }
            return Ok(());
        }
    }
    if let Some(req_net) = min_net {
        let Some(cmp) = &report.paired_vs_baseline else {
            return Err(
                "--min-net requires --baseline FILE or --paired ARM_A,ARM_B to compute paired delta."
                    .into(),
            );
        };
        if !cmp.exact_task_match {
            return Err(format!(
                "Eval gate failed: baseline and candidate task sets do not match exactly (shared={}, missing_in_baseline={}, missing_in_candidate={}).",
                cmp.shared_tasks, cmp.missing_in_baseline, cmp.missing_in_candidate
            ));
        }
        if cmp.net_delta < req_net {
            return Err(format!(
                "Eval gate failed: net delta {} (W={} L={}) is below required --min-net {}.",
                cmp.net_delta, cmp.wins, cmp.losses, req_net
            ));
        }
    }
    if no_regressions {
        let Some(cmp) = &report.paired_vs_baseline else {
            return Err(
                "--no-regressions requires --baseline FILE or --paired ARM_A,ARM_B.".into(),
            );
        };
        if !cmp.exact_task_match {
            return Err(format!(
                "Eval gate failed: baseline and candidate task sets do not match exactly (shared={}, missing_in_baseline={}, missing_in_candidate={}).",
                cmp.shared_tasks, cmp.missing_in_baseline, cmp.missing_in_candidate
            ));
        }
        if cmp.losses > 0 {
            return Err(format!(
                "Eval gate failed: {} regression(s) detected vs baseline (W={} L={}).",
                cmp.losses, cmp.wins, cmp.losses
            ));
        }
    }
    Ok(())
}

/// Export verified passing task outcomes into chat JSONL (`traces.jsonl`) for adapter training.
/// Prefers the real multi-turn conversation trajectory from the winning verified attempt;
/// falls back to prompt+diff only for legacy reports that carry no `attempts` records.
pub fn export_verified_traces(
    report: &EvalReport,
    out_path: &Path,
    max_trace_chars: usize,
) -> Result<usize, String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("Cannot create trace output dir {}: {e}.", parent.display())
            })?;
        }
    }
    let mut file = fs::File::create(out_path)
        .map_err(|e| format!("Cannot create trace export {}: {e}.", out_path.display()))?;
    let mut exported = 0usize;
    for t in &report.tasks {
        if !t.passed || t.winning_diff.trim().is_empty() {
            continue;
        }
        let winning_attempt = t
            .winner_id
            .and_then(|wid| t.attempts.iter().find(|a| a.id == wid));
        if let Some(att) = winning_attempt {
            if !att.verified {
                continue;
            }
        }
        let (messages, serialized_len) = if let Some(att) =
            winning_attempt.filter(|a| !a.trajectory_messages.is_empty())
        {
            let total_chars: usize = att
                .trajectory_messages
                .iter()
                .map(|m| m.to_string().len())
                .sum();
            (Value::Array(att.trajectory_messages.clone()), total_chars)
        } else {
            let user_prompt = t.prompt.as_deref().unwrap_or("").trim();
            if user_prompt.is_empty() {
                continue;
            }
            let assistant_reply = format!("```diff\n{}\n```", t.winning_diff.trim());
            let total_chars = user_prompt.len() + assistant_reply.len();
            let msgs = serde_json::json!([
                {"role": "system", "content": "You are KERN, an on-device software engineering agent. Produce minimal, test-verified patches."},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply}
            ]);
            (msgs, total_chars)
        };
        if serialized_len > max_trace_chars {
            continue;
        }
        let mut record = serde_json::json!({
            "id": t.id,
            "verified": true,
            "source": "turnq-eval",
            "model": report.model,
            "messages": messages,
            "diff": t.winning_diff,
        });
        if let Some(commit) = &t.repo_commit {
            record["repo_commit"] = serde_json::json!(commit);
        }
        if let Some(att) = winning_attempt {
            record["attempt_id"] = serde_json::json!(att.id);
            record["model_steps"] = serde_json::json!(att.model_steps);
            record["generated_tokens"] = serde_json::json!(att.generated_tokens);
            if let Some(seed) = att.seed {
                record["seed"] = serde_json::json!(seed);
            }
            if let Some(arm) = &att.arm {
                record["arm"] = serde_json::json!(arm);
            }
        }
        if let Some(adapter) = &report.adapter {
            record["adapter"] = serde_json::json!(adapter);
        }
        serde_json::to_writer(&mut file, &record)
            .map_err(|e| format!("Cannot serialize trace {}: {e}.", t.id))?;
        file.write_all(b"\n")
            .map_err(|e| format!("Cannot write trace {}: {e}.", t.id))?;
        exported += 1;
    }
    Ok(exported)
}

/// Export EVERY attempt (passing AND failing) with full multi-turn tool messages
/// and grader outcomes as JSONL for contrastive DPO / hindsight reproduction pipelines.
pub fn export_all_trajectories(
    report: &EvalReport,
    attempts: &[AttemptOutcome],
    out_path: &Path,
) -> Result<usize, String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Cannot create trajectory output dir {}: {e}.",
                    parent.display()
                )
            })?;
        }
    }
    let mut file = fs::File::create(out_path).map_err(|e| {
        format!(
            "Cannot create trajectory export {}: {e}.",
            out_path.display()
        )
    })?;
    let mut written = 0usize;
    for att in attempts {
        let record = serde_json::json!({
            "task_id": att.task_id,
            "repo_commit": att.repo_commit,
            "arm": att.arm,
            "attempt_id": att.id,
            "seed": att.seed,
            "model": report.model,
            "adapter": att.arm.as_deref().or(report.adapter.as_deref()),
            "status": att.status,
            "verified": att.verified,
            "passed_gate": att.passed_gate,
            "rejected_reason": att.rejected_reason,
            "termination_reason": att.termination_reason,
            "model_steps": att.model_steps,
            "prompt_tokens": att.prompt_tokens,
            "generated_tokens": att.generated_tokens,
            "tool_calls": att.tool_calls,
            "elapsed_ms": att.elapsed_ms,
            "changed_files": att.changed_files,
            "changed_lines": att.changed_lines,
            "diff_sha256": att.diff_sha256,
            "checks": att.checks,
            "diff": att.diff,
            "messages": att.trajectory_messages,
        });
        serde_json::to_writer(&mut file, &record)
            .map_err(|e| format!("Cannot serialize trajectory: {e}."))?;
        file.write_all(b"\n")
            .map_err(|e| format!("Cannot write trajectory: {e}."))?;
        written += 1;
    }
    Ok(written)
}

fn write_attempts_jsonl(attempts: &[AttemptOutcome], out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Cannot create attempts output dir {}: {e}.",
                    parent.display()
                )
            })?;
        }
    }
    let mut file = fs::File::create(out_path)
        .map_err(|e| format!("Cannot create attempts log {}: {e}.", out_path.display()))?;
    for att in attempts {
        serde_json::to_writer(&mut file, att)
            .map_err(|e| format!("Cannot serialize attempt row: {e}."))?;
        file.write_all(b"\n")
            .map_err(|e| format!("Cannot write attempt row: {e}."))?;
    }
    Ok(())
}

pub fn load_report(path: &Path) -> Result<EvalReport, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read eval report {}: {e}.", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid eval report JSON in {}: {e}.", path.display()))
}

pub fn touches_test_files(paths: &[String]) -> Vec<String> {
    paths
        .iter()
        .filter(|path| is_test_path(path))
        .cloned()
        .collect()
}

pub fn is_test_path(path: &str) -> bool {
    let lower = path.replace('\\', "/").to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('/').collect();
    if segments.iter().any(|seg| {
        matches!(
            *seg,
            "test" | "tests" | "__tests__" | "__mocks__" | "spec" | "specs" | "e2e"
        )
    }) {
        return true;
    }
    let file = segments.last().copied().unwrap_or("");
    file.starts_with("test_")
        || file.contains(".test.")
        || file.contains(".spec.")
        || file.ends_with("_test.go")
        || file.ends_with("_test.py")
        || file.ends_with("_test.rs")
        || file.ends_with("_spec.rb")
}

#[derive(Clone, Debug)]
struct ArmSpec {
    adapter: Option<AdapterSelection>,
    doc_packs: Option<DocPacksMode>,
    read_policy: Option<ReadPolicy>,
}

fn parse_arm_spec(
    arm: &str,
    default_scale: f64,
    session: &Session,
    selection: &Selection<'_>,
) -> Result<ArmSpec, String> {
    if arm == "off" {
        return Ok(ArmSpec {
            adapter: None,
            doc_packs: None,
            read_policy: None,
        });
    }
    if let Some(raw_packs) = arm.strip_prefix("docpacks:") {
        let normalized = raw_packs.replace('+', ",");
        let mode = DocPacksMode::parse_cli(&normalized)?;
        return Ok(ArmSpec {
            adapter: None,
            doc_packs: Some(mode),
            read_policy: None,
        });
    }
    if let Some(raw_nav) = arm.strip_prefix("nav:") {
        let policy = ReadPolicy::parse(raw_nav).ok_or_else(|| {
            format!("Invalid navigation arm {arm:?}. Expected nav:legacy or nav:smart.")
        })?;
        return Ok(ArmSpec {
            adapter: None,
            doc_packs: None,
            read_policy: Some(policy),
        });
    }
    session
        .provider
        .validate_adapter(&selection.backend, arm)
        .map_err(|err| err.message)?;
    Ok(ArmSpec {
        adapter: Some(AdapterSelection {
            alias: arm.to_owned(),
            scale: default_scale,
        }),
        doc_packs: None,
        read_policy: None,
    })
}

pub fn run(
    session: &mut Session,
    selection: &Selection<'_>,
    options: &EvalOptions,
    cancel: &AtomicBool,
) -> Result<EvalReport, String> {
    if !(1..=8).contains(&options.k) {
        return Err("--k must be between 1 and 8.".into());
    }
    let tasks = load_suite(&options.suite_path)?;
    let baseline = match &options.baseline_path {
        Some(path) => Some(load_report(path)?),
        None => None,
    };

    // Validate paired arm adapters / doc-pack specs up front before touching repositories or model.
    let paired_specs = if let Some(paired) = &options.paired {
        let scale = selection.adapter.as_ref().map_or(1.0, |a| a.scale);
        let sel_a = parse_arm_spec(&paired.arm_a, scale, session, selection)?;
        let sel_b = parse_arm_spec(&paired.arm_b, scale, session, selection)?;
        Some((paired.arm_a.clone(), sel_a, paired.arm_b.clone(), sel_b))
    } else {
        None
    };

    // Validate and resolve all target git repositories up front before calling the model.
    let suite_dir = options
        .suite_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty());
    let default_repo = options
        .repo_path
        .clone()
        .unwrap_or_else(|| PathBuf::from("."));
    let mut resolved_repos: BTreeMap<PathBuf, (PathBuf, String)> = BTreeMap::new();
    for task in &tasks {
        let target = resolve_task_repo(task.repo.as_deref(), suite_dir, &default_repo);
        if let std::collections::btree_map::Entry::Vacant(entry) = resolved_repos.entry(target) {
            let root = git_repo_root(entry.key())?;
            let head = git_stdout(&root, &["rev-parse", "HEAD"])?.trim().to_owned();
            entry.insert((root, head));
        }
    }

    let attempt_budget = if options.max_steps.is_some() || options.max_generated_tokens.is_some() {
        Some(AttemptBudget {
            max_steps: options.max_steps,
            max_generated_tokens: options.max_generated_tokens,
        })
    } else {
        selection.attempt_budget
    };

    let previous_workspace = session.workspace_root.clone();
    let mut outcomes = Vec::with_capacity(tasks.len());
    let mut all_attempts: Vec<AttemptOutcome> = Vec::new();
    let mut paired_arm_a_outcomes: Vec<EvalTaskOutcome> = Vec::new();
    let mut paired_task_diffs: Vec<f64> = Vec::new();

    let result = (|| -> Result<(), String> {
        for (task_idx, task) in tasks.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("Evaluation cancelled.".into());
            }
            let started = Instant::now();
            let target = resolve_task_repo(task.repo.as_deref(), suite_dir, &default_repo);
            let (repo_root, head) = resolved_repos
                .get(&target)
                .expect("repo validated up front")
                .clone();

            let mut checks = task.checks.clone();
            checks.extend(options.extra_checks.iter().cloned());
            let allow_test_edits = options.allow_test_edits || task.allow_test_edits;

            let default_doc_packs = options.doc_packs.clone().unwrap_or(DocPacksMode::Off);
            let default_nav_policy = options
                .nav_policy
                .unwrap_or_else(|| selection.effective_nav_policy());
            let outcome =
                if let Some((arm_a_name, arm_a_spec, arm_b_name, arm_b_spec)) = &paired_specs {
                    let (out_a, out_b, task_attempts) = run_paired_task(
                        session,
                        selection,
                        task,
                        task_idx,
                        &repo_root,
                        &head,
                        options.k,
                        options.order,
                        arm_a_name,
                        arm_a_spec,
                        arm_b_name,
                        arm_b_spec,
                        &default_doc_packs,
                        default_nav_policy,
                        attempt_budget,
                        &checks,
                        allow_test_edits,
                        options.check_timeout_secs,
                        started,
                        cancel,
                    )?;
                    paired_task_diffs.push(out_b.mean_pass_rate - out_a.mean_pass_rate);
                    paired_arm_a_outcomes.push(out_a);
                    all_attempts.extend(task_attempts);
                    out_b
                } else {
                    let arm_label = selection
                        .adapter
                        .as_ref()
                        .map_or("off", |a| a.alias.as_str());
                    let out = run_task(
                        session,
                        selection,
                        task,
                        &repo_root,
                        &head,
                        options.k,
                        arm_label,
                        &default_doc_packs,
                        default_nav_policy,
                        attempt_budget,
                        &checks,
                        allow_test_edits,
                        options.check_timeout_secs,
                        started,
                        cancel,
                    )?;
                    all_attempts.extend(out.attempts.clone());
                    out
                };

            if options.jsonl {
                let mut out = io::stdout().lock();
                let _ = serde_json::to_writer(&mut out, &outcome);
                let _ = out.write_all(b"\n");
                let _ = out.flush();
            }
            outcomes.push(outcome);
        }
        Ok(())
    })();

    session.workspace_root = previous_workspace;
    session.clear_history();
    session.clear_applied_adapter();
    result?;

    let total = outcomes.len();
    let passed = outcomes.iter().filter(|o| o.passed).count();
    let pass_rate_pct = if total == 0 {
        0.0
    } else {
        ((passed as f64 / total as f64) * 1000.0).round() / 10.0
    };
    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let report_repo = if resolved_repos.len() == 1 {
        resolved_repos
            .values()
            .next()
            .map(|(root, _)| root.display().to_string())
    } else {
        options.repo_path.as_ref().map(|p| p.display().to_string())
    };

    let paired_ab = paired_specs.as_ref().map(|(arm_a_name, _, arm_b_name, _)| {
        summarize_paired_ab(
            arm_a_name,
            arm_b_name,
            options.order,
            options.k,
            &paired_arm_a_outcomes,
            &outcomes,
            &paired_task_diffs,
        )
    });

    let report_adapter = match &paired_specs {
        Some((_, _, arm_b_name, _)) if arm_b_name != "off" => Some(arm_b_name.clone()),
        Some(_) => None,
        None => selection.adapter.as_ref().map(|a| a.alias.clone()),
    };

    let mut report = EvalReport {
        schema_version: 2,
        timestamp_unix,
        suite: options.suite_path.display().to_string(),
        repo: report_repo,
        profile: selection.name.to_owned(),
        model: selection.profile.model.clone(),
        adapter: report_adapter,
        k: options.k,
        max_steps: options.max_steps,
        max_generated_tokens: options.max_generated_tokens,
        total,
        passed,
        pass_rate_pct,
        wilson_ci_95: wilson_ci_95(passed, total),
        paired_vs_baseline: None,
        paired_ab,
        tasks: outcomes,
    };

    if let Some(base) = &baseline {
        report.paired_vs_baseline = Some(compare_reports(base, &report));
    }

    if let Some(out_path) = &options.out_path {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("Cannot create output directory {}: {e}.", parent.display())
                })?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Cannot serialize eval report: {e}."))?;
        fs::write(out_path, format!("{body}\n"))
            .map_err(|e| format!("Cannot write eval report {}: {e}.", out_path.display()))?;
    }

    if let Some(attempts_path) = &options.attempts_out_path {
        write_attempts_jsonl(&all_attempts, attempts_path)?;
    }

    if let Some(trace_path) = &options.export_traces_path {
        let _ = export_verified_traces(&report, trace_path, options.max_trace_chars)?;
    }

    if let Some(traj_path) = &options.export_trajectories_path {
        let _ = export_all_trajectories(&report, &all_attempts, traj_path)?;
    }

    Ok(report)
}

fn summarize_paired_ab(
    arm_a_name: &str,
    arm_b_name: &str,
    order: PairedOrder,
    k: usize,
    arm_a_tasks: &[EvalTaskOutcome],
    arm_b_tasks: &[EvalTaskOutcome],
    task_diffs: &[f64],
) -> PairedAbSummary {
    let arm_stats = |name: &str, tasks: &[EvalTaskOutcome]| -> PairedAbArmStats {
        let n_tasks = tasks.len();
        let mean_pass = if n_tasks == 0 {
            0.0
        } else {
            tasks.iter().map(|t| t.mean_pass_rate).sum::<f64>() / n_tasks as f64
        };
        let oracle_passed = tasks.iter().filter(|t| t.passed).count();
        let attempts_total: usize = tasks.iter().map(|t| t.attempts.len()).sum();
        let attempts_passed: usize = tasks
            .iter()
            .flat_map(|t| t.attempts.iter())
            .filter(|a| a.passed_gate)
            .count();
        let infra_errors: usize = tasks
            .iter()
            .flat_map(|t| t.attempts.iter())
            .filter(|a| a.status == AttemptStatus::InfraError)
            .count();
        let total_steps: usize = tasks
            .iter()
            .flat_map(|t| t.attempts.iter())
            .map(|a| a.model_steps)
            .sum();
        let total_gen_toks: u64 = tasks
            .iter()
            .flat_map(|t| t.attempts.iter())
            .map(|a| a.generated_tokens)
            .sum();
        PairedAbArmStats {
            arm: name.to_owned(),
            mean_pass_pct: round1(mean_pass * 100.0),
            oracle_passed,
            attempts_total,
            attempts_passed,
            infra_errors,
            mean_steps: round1(total_steps as f64 / attempts_total.max(1) as f64),
            mean_generated_tokens: round1(total_gen_toks as f64 / attempts_total.max(1) as f64),
        }
    };

    let stats_a = arm_stats(arm_a_name, arm_a_tasks);
    let stats_b = arm_stats(arm_b_name, arm_b_tasks);

    let mut oracle_wins = 0usize;
    let mut oracle_losses = 0usize;
    for (a, b) in arm_a_tasks.iter().zip(arm_b_tasks.iter()) {
        match (a.passed, b.passed) {
            (false, true) => oracle_wins += 1,
            (true, false) => oracle_losses += 1,
            _ => {}
        }
    }
    let mean_diff_pp = if task_diffs.is_empty() {
        0.0
    } else {
        round1((task_diffs.iter().sum::<f64>() / task_diffs.len() as f64) * 100.0)
    };
    let expected_attempts = arm_a_tasks.len() * k;
    let complete_pairs = stats_a.attempts_total == expected_attempts
        && stats_b.attempts_total == expected_attempts
        && stats_a.infra_errors == 0
        && stats_b.infra_errors == 0;

    PairedAbSummary {
        order,
        k,
        tasks: arm_a_tasks.len(),
        complete_pairs,
        arm_a: stats_a,
        arm_b: stats_b,
        mean_diff_pp,
        bootstrap_ci_95_pp: paired_bootstrap_ci_95_pp(task_diffs),
        oracle_wins,
        oracle_losses,
        oracle_net_delta: oracle_wins as i64 - oracle_losses as i64,
        oracle_mcnemar_p_two_sided: (exact_mcnemar_two_sided(oracle_wins, oracle_losses)
            * 10_000.0)
            .round()
            / 10_000.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_attempt(
    session: &mut Session,
    selection: &Selection<'_>,
    task: &EvalTask,
    repo_root: &Path,
    head: &str,
    attempt_id: usize,
    arm_label: &str,
    adapter_override: Option<Option<AdapterSelection>>,
    doc_packs: DocPacksMode,
    nav_policy: ReadPolicy,
    seed: Option<u64>,
    k_multi: bool,
    attempt_budget: Option<AttemptBudget>,
    checks: &[String],
    allow_test_edits: bool,
    check_timeout_secs: u64,
    cancel: &AtomicBool,
) -> Result<(AttemptOutcome, Option<Timings>), String> {
    let att_started = Instant::now();
    let worktree = match WorktreeGuard::create(repo_root, head, attempt_id) {
        Ok(wt) => wt,
        Err(err) => {
            return Ok((
                AttemptOutcome {
                    id: attempt_id,
                    task_id: Some(task.id.clone()),
                    arm: Some(arm_label.to_owned()),
                    seed,
                    repo_commit: Some(head.to_owned()),
                    status: AttemptStatus::InfraError,
                    verified: false,
                    passed_gate: false,
                    rejected_reason: Some(format!("worktree_failed: {err}")),
                    termination_reason: Some("infra_error".to_owned()),
                    model_steps: 0,
                    prompt_tokens: 0,
                    generated_tokens: 0,
                    tool_calls: 0,
                    elapsed_ms: att_started.elapsed().as_millis() as u64,
                    compaction_events: 0,
                    mask_events: 0,
                    summary_events: 0,
                    overflow_retries: 0,
                    fresh_prefill_tokens: None,
                    cached_tokens: None,
                    prefill_ms: None,
                    outline_reads: 0,
                    symbol_reads: 0,
                    range_reads: 0,
                    unresolved_symbols: 0,
                    guard_steers: 0,
                    changed_files: Vec::new(),
                    changed_lines: 0,
                    diff_sha256: String::new(),
                    duplicate_of: None,
                    checks: Vec::new(),
                    diff: String::new(),
                    trajectory_messages: Vec::new(),
                },
                None,
            ));
        }
    };

    let mut cand_profile = selection.profile.clone();
    cand_profile.coding_tools = true;
    cand_profile.tools = true;
    if let Some(s) = seed {
        cand_profile.seed = Some(s);
    }
    if k_multi && cand_profile.temperature.is_none() {
        cand_profile.temperature = Some(selection.effective_temperature().unwrap_or(0.4));
    }
    let (adapter, manual_adapter) = match adapter_override {
        Some(sel) => (sel, true),
        None => (selection.adapter.clone(), selection.manual_adapter),
    };
    let cand_selection = Selection {
        name: selection.name,
        profile: &cand_profile,
        backend: selection.backend.clone(),
        cartridge: selection.cartridge.clone(),
        adapter,
        manual_adapter,
        disabled_adapters: selection.disabled_adapters.clone(),
        thinking: selection.thinking,
        context_tokens_override: selection.context_tokens_override,
        computer_control_override: Some(false),
        foundry_override: Some(false),
        foundry_indexes_override: None,
        doc_packs_override: Some(doc_packs),
        nav_policy_override: Some(nav_policy),
        attempt_budget,
    };

    session.clear_history();
    session.clear_applied_adapter();
    session.workspace_root = Some(worktree.path().to_path_buf());

    let mut sink = io::sink();
    let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, session.next_turn());
    let gen_res = session.generate(&cand_selection, &task.prompt, cancel, &mut out);
    let timings = session.last_usage.timings;
    let stats = session.last_attempt_stats.clone();
    let messages = session.last_attempt_messages.clone();

    if let Err(err) = gen_res {
        if err.code == "cancelled" {
            return Err("Evaluation cancelled.".into());
        }
        // Behavioral terminations (tool_loop / loop_detected) are model failures,
        // not infrastructure errors, so paired evaluation counts them honestly.
        let status = if matches!(err.code, "tool_loop" | "loop_detected") {
            AttemptStatus::Failed
        } else {
            AttemptStatus::InfraError
        };
        return Ok((
            AttemptOutcome {
                id: attempt_id,
                task_id: Some(task.id.clone()),
                arm: Some(arm_label.to_owned()),
                seed,
                repo_commit: Some(head.to_owned()),
                status,
                verified: false,
                passed_gate: false,
                rejected_reason: Some(format!("generation_failed: {}", err.message)),
                termination_reason: stats
                    .termination_reason
                    .or_else(|| Some(err.code.to_owned())),
                model_steps: stats.model_steps,
                prompt_tokens: stats.prompt_tokens,
                generated_tokens: stats.generated_tokens,
                tool_calls: stats.tool_calls,
                elapsed_ms: att_started.elapsed().as_millis() as u64,
                compaction_events: stats.compaction_events,
                mask_events: stats.mask_events,
                summary_events: stats.summary_events,
                overflow_retries: stats.overflow_retries,
                fresh_prefill_tokens: stats.fresh_prefill_tokens,
                cached_tokens: stats.cached_tokens,
                prefill_ms: stats.prefill_ms,
                outline_reads: stats.outline_reads,
                symbol_reads: stats.symbol_reads,
                range_reads: stats.range_reads,
                unresolved_symbols: stats.unresolved_symbols,
                guard_steers: stats.guard_steers,
                changed_files: Vec::new(),
                changed_lines: 0,
                diff_sha256: String::new(),
                duplicate_of: None,
                checks: Vec::new(),
                diff: String::new(),
                trajectory_messages: messages,
            },
            timings,
        ));
    }

    let mut outcome = evaluate_worktree(
        attempt_id,
        worktree.path(),
        checks,
        allow_test_edits,
        check_timeout_secs,
        cancel,
    )?;
    outcome.task_id = Some(task.id.clone());
    outcome.arm = Some(arm_label.to_owned());
    outcome.seed = seed;
    outcome.repo_commit = Some(head.to_owned());
    outcome.termination_reason = stats.termination_reason;
    outcome.model_steps = stats.model_steps;
    outcome.prompt_tokens = stats.prompt_tokens;
    outcome.generated_tokens = stats.generated_tokens;
    outcome.tool_calls = stats.tool_calls;
    outcome.elapsed_ms = att_started.elapsed().as_millis() as u64;
    outcome.compaction_events = stats.compaction_events;
    outcome.mask_events = stats.mask_events;
    outcome.summary_events = stats.summary_events;
    outcome.overflow_retries = stats.overflow_retries;
    outcome.fresh_prefill_tokens = stats.fresh_prefill_tokens;
    outcome.cached_tokens = stats.cached_tokens;
    outcome.prefill_ms = stats.prefill_ms;
    outcome.outline_reads = stats.outline_reads;
    outcome.symbol_reads = stats.symbol_reads;
    outcome.range_reads = stats.range_reads;
    outcome.unresolved_symbols = stats.unresolved_symbols;
    outcome.guard_steers = stats.guard_steers;
    outcome.trajectory_messages = messages;
    Ok((outcome, timings))
}

fn finalize_task_outcome(
    task: &EvalTask,
    head: &str,
    mut attempts: Vec<AttemptOutcome>,
    last_timings: Option<Timings>,
    elapsed_ms: u64,
) -> EvalTaskOutcome {
    let mut seen_hashes: BTreeMap<String, usize> = BTreeMap::new();
    for att in &mut attempts {
        if att.passed_gate {
            if let Some(&first_id) = seen_hashes.get(&att.diff_sha256) {
                att.duplicate_of = Some(first_id);
            } else {
                seen_hashes.insert(att.diff_sha256.clone(), att.id);
            }
        }
    }
    let survivors: Vec<&AttemptOutcome> = attempts.iter().filter(|a| a.passed_gate).collect();
    let unique: Vec<&AttemptOutcome> = survivors
        .iter()
        .copied()
        .filter(|a| a.duplicate_of.is_none())
        .collect();
    let mean_pass_rate = if attempts.is_empty() {
        0.0
    } else {
        survivors.len() as f64 / attempts.len() as f64
    };

    // Deterministic winner selection among passing unique patches: prefer the smallest
    // surgical diff, breaking ties by the earliest attempt id.
    let winner = unique.iter().copied().min_by(|a, b| {
        a.changed_lines
            .cmp(&b.changed_lines)
            .then_with(|| a.id.cmp(&b.id))
    });

    let (passed, winner_id, winning_diff, changed_files, rejected_reason) = match winner {
        Some(win) => (
            true,
            Some(win.id),
            win.diff.clone(),
            win.changed_files.clone(),
            None,
        ),
        None => {
            let last = attempts.last();
            (
                false,
                None,
                String::new(),
                last.map(|a| a.changed_files.clone()).unwrap_or_default(),
                last.and_then(|a| a.rejected_reason.clone()),
            )
        }
    };

    EvalTaskOutcome {
        id: task.id.clone(),
        passed,
        survivors: survivors.len(),
        unique_survivors: unique.len(),
        mean_pass_rate,
        winner_id,
        elapsed_ms,
        repo_commit: Some(head.to_owned()),
        changed_files,
        rejected_reason,
        error: None,
        winning_diff,
        prompt: Some(task.prompt.clone()),
        timings: last_timings,
        attempts,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_task(
    session: &mut Session,
    selection: &Selection<'_>,
    task: &EvalTask,
    repo_root: &Path,
    head: &str,
    k: usize,
    arm_label: &str,
    doc_packs: &DocPacksMode,
    nav_policy: ReadPolicy,
    attempt_budget: Option<AttemptBudget>,
    checks: &[String],
    allow_test_edits: bool,
    check_timeout_secs: u64,
    started: Instant,
    cancel: &AtomicBool,
) -> Result<EvalTaskOutcome, String> {
    let mut attempts = Vec::with_capacity(k);
    let mut last_timings = None;

    for idx in 0..k {
        if cancel.load(Ordering::Relaxed) {
            return Err("Evaluation cancelled.".into());
        }
        let seed = if k > 1 {
            Some(selection.profile.seed.unwrap_or(1000) + idx as u64)
        } else {
            selection.profile.seed
        };
        let (outcome, timings) = run_single_attempt(
            session,
            selection,
            task,
            repo_root,
            head,
            idx + 1,
            arm_label,
            None,
            doc_packs.clone(),
            nav_policy,
            seed,
            k > 1,
            attempt_budget,
            checks,
            allow_test_edits,
            check_timeout_secs,
            cancel,
        )?;
        if timings.is_some() {
            last_timings = timings;
        }
        attempts.push(outcome);
    }

    Ok(finalize_task_outcome(
        task,
        head,
        attempts,
        last_timings,
        started.elapsed().as_millis() as u64,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_paired_task(
    session: &mut Session,
    selection: &Selection<'_>,
    task: &EvalTask,
    task_idx: usize,
    repo_root: &Path,
    head: &str,
    k: usize,
    order: PairedOrder,
    arm_a_name: &str,
    arm_a_spec: &ArmSpec,
    arm_b_name: &str,
    arm_b_spec: &ArmSpec,
    default_doc_packs: &DocPacksMode,
    default_nav_policy: ReadPolicy,
    attempt_budget: Option<AttemptBudget>,
    checks: &[String],
    allow_test_edits: bool,
    check_timeout_secs: u64,
    started: Instant,
    cancel: &AtomicBool,
) -> Result<(EvalTaskOutcome, EvalTaskOutcome, Vec<AttemptOutcome>), String> {
    let mut attempts_a = Vec::with_capacity(k);
    let mut attempts_b = Vec::with_capacity(k);
    let mut ordered_attempts = Vec::with_capacity(k * 2);
    let mut timings_a = None;
    let mut timings_b = None;
    let base_seed = selection.profile.seed.unwrap_or(1000);

    for rep in 0..k {
        if cancel.load(Ordering::Relaxed) {
            return Err("Evaluation cancelled.".into());
        }
        let seed = Some(base_seed + rep as u64);
        let b_first = order.arm_b_first(task_idx, rep);
        let schedule: [(bool, &str, &ArmSpec); 2] = if b_first {
            [
                (true, arm_b_name, arm_b_spec),
                (false, arm_a_name, arm_a_spec),
            ]
        } else {
            [
                (false, arm_a_name, arm_a_spec),
                (true, arm_b_name, arm_b_spec),
            ]
        };
        for (is_b, arm_name, arm_spec) in schedule {
            let arm_doc_packs = arm_spec
                .doc_packs
                .clone()
                .unwrap_or_else(|| default_doc_packs.clone());
            let arm_nav_policy = arm_spec.read_policy.unwrap_or(default_nav_policy);
            let (outcome, timings) = run_single_attempt(
                session,
                selection,
                task,
                repo_root,
                head,
                rep + 1,
                arm_name,
                Some(arm_spec.adapter.clone()),
                arm_doc_packs,
                arm_nav_policy,
                seed,
                k > 1,
                attempt_budget,
                checks,
                allow_test_edits,
                check_timeout_secs,
                cancel,
            )?;
            ordered_attempts.push(outcome.clone());
            if is_b {
                if timings.is_some() {
                    timings_b = timings;
                }
                attempts_b.push(outcome);
            } else {
                if timings.is_some() {
                    timings_a = timings;
                }
                attempts_a.push(outcome);
            }
        }
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let out_a = finalize_task_outcome(task, head, attempts_a, timings_a, elapsed_ms);
    let out_b = finalize_task_outcome(task, head, attempts_b, timings_b, elapsed_ms);
    Ok((out_a, out_b, ordered_attempts))
}

pub fn evaluate_worktree(
    id: usize,
    worktree: &Path,
    checks: &[String],
    allow_test_edits: bool,
    check_timeout_secs: u64,
    cancel: &AtomicBool,
) -> Result<AttemptOutcome, String> {
    // Stage untracked files with intent-to-add so `git diff HEAD` includes newly created files.
    let untracked = git_stdout(worktree, &["ls-files", "--others", "--exclude-standard"])?;
    for file in untracked.lines().filter(|l| !l.trim().is_empty()) {
        let _ = Command::new("git")
            .current_dir(worktree)
            .args(["add", "-N", "--", file])
            .status();
    }

    let diff = git_stdout(worktree, &["diff", "HEAD"])?;
    let changed_files: Vec<String> = git_stdout(worktree, &["diff", "--name-only", "HEAD"])?
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let changed_lines = count_changed_lines(&diff);
    let diff_sha256 = hex::encode(&Sha256::digest(diff.as_bytes()));

    let make_outcome = |status: AttemptStatus,
                        verified: bool,
                        passed_gate: bool,
                        rejected_reason: Option<String>,
                        check_outcomes: Vec<CheckOutcome>| AttemptOutcome {
        id,
        task_id: None,
        arm: None,
        seed: None,
        repo_commit: None,
        status,
        verified,
        passed_gate,
        rejected_reason,
        termination_reason: None,
        model_steps: 0,
        prompt_tokens: 0,
        generated_tokens: 0,
        tool_calls: 0,
        elapsed_ms: 0,
        compaction_events: 0,
        mask_events: 0,
        summary_events: 0,
        overflow_retries: 0,
        fresh_prefill_tokens: None,
        cached_tokens: None,
        prefill_ms: None,
        outline_reads: 0,
        symbol_reads: 0,
        range_reads: 0,
        unresolved_symbols: 0,
        guard_steers: 0,
        changed_files: changed_files.clone(),
        changed_lines,
        diff_sha256: diff_sha256.clone(),
        duplicate_of: None,
        checks: check_outcomes,
        diff: diff.clone(),
        trajectory_messages: Vec::new(),
    };

    if diff.trim().is_empty() || changed_files.is_empty() {
        return Ok(make_outcome(
            AttemptStatus::Failed,
            false,
            false,
            Some("empty_diff".into()),
            Vec::new(),
        ));
    }

    if !allow_test_edits {
        let edited_tests = touches_test_files(&changed_files);
        if !edited_tests.is_empty() {
            return Ok(make_outcome(
                AttemptStatus::Failed,
                false,
                false,
                Some(format!("test_files_modified: {}", edited_tests.join(", "))),
                Vec::new(),
            ));
        }
    }

    if checks.is_empty() {
        return Ok(make_outcome(
            AttemptStatus::Unverified,
            false,
            false,
            Some("no_checks_configured".into()),
            Vec::new(),
        ));
    }

    let mut check_outcomes = Vec::new();
    for cmd in checks {
        let outcome = run_gate_check(worktree, cmd, check_timeout_secs, cancel)?;
        let passed = outcome.passed;
        check_outcomes.push(outcome);
        if !passed {
            return Ok(make_outcome(
                AttemptStatus::Failed,
                false,
                false,
                Some(format!("check_failed: {cmd}")),
                check_outcomes,
            ));
        }
    }

    Ok(make_outcome(
        AttemptStatus::Verified,
        true,
        true,
        None,
        check_outcomes,
    ))
}

fn count_changed_lines(diff: &str) -> usize {
    diff.lines()
        .filter(|line| {
            (line.starts_with('+') && !line.starts_with("+++"))
                || (line.starts_with('-') && !line.starts_with("---"))
        })
        .count()
}

fn run_gate_check(
    worktree: &Path,
    command_text: &str,
    timeout_secs: u64,
    cancel: &AtomicBool,
) -> Result<CheckOutcome, String> {
    let mut cmd = crate::coding_tools::shell_command(command_text, false);
    let mut child = cmd
        .current_dir(worktree)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("Cannot run check {command_text:?}: {error}."))?;

    // Drain stdout/stderr concurrently so noisy checks cannot deadlock on full OS pipes.
    let stdout_reader = child.stdout.take().map(spawn_bounded_reader);
    let stderr_reader = child.stderr.take().map(spawn_bounded_reader);

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let mut timed_out = false;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            crate::coding_tools::kill_with_children(&mut child);
            return Err("Evaluation cancelled.".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    // The shell's children hold the output open, so they go with it.
                    crate::coding_tools::kill_with_children(&mut child);
                    break None;
                }
                std::thread::sleep(Duration::from_millis(30));
            }
            Err(error) => return Err(format!("Check wait failed: {error}.")),
        }
    };

    let stdout_bytes = stdout_reader
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_reader
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&stdout_bytes),
        String::from_utf8_lossy(&stderr_bytes)
    );
    let (bounded, _) = truncate_output(&combined, MAX_CHECK_OUTPUT_BYTES);
    let exit_code = status.and_then(|s| s.code());
    let passed = !timed_out && exit_code == Some(0);
    Ok(CheckOutcome {
        command: command_text.to_owned(),
        exit_code,
        passed,
        timed_out,
        output: bounded,
    })
}

fn spawn_bounded_reader<R: Read + Send + 'static>(reader: R) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = reader.take(MAX_CHECK_READ_BYTES).read_to_end(&mut buf);
        buf
    })
}

fn resolve_task_repo(
    task_repo: Option<&str>,
    suite_dir: Option<&Path>,
    default_repo: &Path,
) -> PathBuf {
    match task_repo {
        Some(raw) if !raw.trim().is_empty() => {
            let p = PathBuf::from(raw.trim());
            if p.is_absolute() {
                p
            } else if let Some(dir) = suite_dir {
                dir.join(p)
            } else {
                p
            }
        }
        _ => default_repo.to_path_buf(),
    }
}

fn git_repo_root(dir: &Path) -> Result<PathBuf, String> {
    if !dir.exists() {
        return Err(format!("Repository path {} does not exist.", dir.display()));
    }
    let out = git_stdout(dir, &["rev-parse", "--show-toplevel"])?;
    Ok(PathBuf::from(out.trim()))
}

fn git_stdout(dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .map_err(|error| format!("Cannot run git {:?} in {}: {error}.", args, dir.display()))?;
    if !output.status.success() {
        return Err(format!(
            "git {:?} in {} failed: {}",
            args,
            dir.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

struct WorktreeGuard {
    repo_root: PathBuf,
    path: PathBuf,
}

impl WorktreeGuard {
    fn create(repo_root: &Path, head: &str, id: usize) -> Result<Self, String> {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).map_err(|_| "Cannot generate worktree name.")?;
        let path =
            std::env::temp_dir().join(format!("turnq-wt-{id}-{:016x}", u64::from_ne_bytes(rand)));
        let output = Command::new("git")
            .current_dir(repo_root)
            .args(["worktree", "add", "--detach"])
            .arg(&path)
            .arg(head)
            .output()
            .map_err(|error| format!("Cannot create isolated git worktree: {error}."))?;
        if !output.status.success() {
            return Err(format!(
                "git worktree add failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Ok(Self {
            repo_root: repo_root.to_path_buf(),
            path,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        let _ = Command::new("git")
            .current_dir(&self.repo_root)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path)
            .status();
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn render_summary(report: &EvalReport) -> String {
    let mut out = String::new();
    let adapter_note = match &report.adapter {
        Some(alias) => format!(" · adapter={alias}"),
        None => String::new(),
    };
    out.push_str(&format!(
        "TurnQ eval: {}/{} passed ({:.1}%, 95% Wilson CI [{:.1}%, {:.1}%]) · k={} · model={}{}\n",
        report.passed,
        report.total,
        report.pass_rate_pct,
        report.wilson_ci_95.lower_pct,
        report.wilson_ci_95.upper_pct,
        report.k,
        report.model,
        adapter_note
    ));
    if let Some(ab) = &report.paired_ab {
        out.push_str(&format!(
            "Paired {} ({} vs {}, n={}, k={}): mean pass@1 {:.1}% -> {:.1}% ({:+.1} pp, 95% bootstrap CI [{:+.1}, {:+.1}] pp) · oracle {} -> {} (net {:+}, W={}, L={}, McNemar p={:.4})\n",
            ab.order.label().to_uppercase(),
            ab.arm_a.arm,
            ab.arm_b.arm,
            ab.tasks,
            ab.k,
            ab.arm_a.mean_pass_pct,
            ab.arm_b.mean_pass_pct,
            ab.mean_diff_pp,
            ab.bootstrap_ci_95_pp[0],
            ab.bootstrap_ci_95_pp[1],
            ab.arm_a.oracle_passed,
            ab.arm_b.oracle_passed,
            ab.oracle_net_delta,
            ab.oracle_wins,
            ab.oracle_losses,
            ab.oracle_mcnemar_p_two_sided
        ));
    }
    if let Some(cmp) = &report.paired_vs_baseline {
        out.push_str(&format!(
            "Paired vs baseline ({} shared): {} -> {} (net {:+}, W={}, L={}, McNemar p={:.4})\n",
            cmp.shared_tasks,
            cmp.baseline_passed,
            cmp.candidate_passed,
            cmp.net_delta,
            cmp.wins,
            cmp.losses,
            cmp.mcnemar_p_two_sided
        ));
    }
    for t in &report.tasks {
        let status = if t.passed {
            format!("PASS (survivors={}, {}ms)", t.survivors, t.elapsed_ms)
        } else if let Some(err) = &t.error {
            format!("ERROR ({err})")
        } else if let Some(reason) = &t.rejected_reason {
            format!("FAIL ({reason}, {}ms)", t.elapsed_ms)
        } else {
            format!("FAIL ({}ms)", t.elapsed_ms)
        };
        out.push_str(&format!("  [{}] {}\n", t.id, status));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_report(outcomes: &[(&str, bool, &str)]) -> EvalReport {
        let tasks: Vec<EvalTaskOutcome> = outcomes
            .iter()
            .map(|(id, ok, diff)| EvalTaskOutcome {
                id: (*id).to_owned(),
                passed: *ok,
                survivors: usize::from(*ok),
                unique_survivors: usize::from(*ok),
                mean_pass_rate: if *ok { 1.0 } else { 0.0 },
                winner_id: ok.then_some(1),
                elapsed_ms: 100,
                repo_commit: Some("deadbeef".into()),
                changed_files: Vec::new(),
                rejected_reason: (!ok).then(|| "check_failed: test".to_owned()),
                error: None,
                winning_diff: (*diff).to_owned(),
                prompt: Some(format!("Fix issue {id}")),
                timings: None,
                attempts: Vec::new(),
            })
            .collect();
        let passed = tasks.iter().filter(|t| t.passed).count();
        let total = tasks.len();
        EvalReport {
            schema_version: 2,
            timestamp_unix: 1,
            suite: "suite.jsonl".into(),
            repo: None,
            profile: "test".into(),
            model: "kern-qwen4".into(),
            adapter: Some("nextjs16".into()),
            k: 1,
            max_steps: None,
            max_generated_tokens: None,
            total,
            passed,
            pass_rate_pct: (passed as f64 / total.max(1) as f64) * 100.0,
            wilson_ci_95: wilson_ci_95(passed, total),
            paired_vs_baseline: None,
            paired_ab: None,
            tasks,
        }
    }

    #[test]
    fn wilson_ci_matches_known_kern_swe_ml_interval() {
        let ci = wilson_ci_95(29, 43);
        assert!((ci.lower_pct - 52.5).abs() <= 0.2, "got {ci:?}");
        assert!((ci.upper_pct - 79.5).abs() <= 0.2, "got {ci:?}");
    }

    #[test]
    fn paired_mcnemar_and_gates_detect_wins_regressions_and_mismatched_sets() {
        let base = fake_report(&[
            ("t1", true, "d1"),
            ("t2", false, ""),
            ("t3", false, ""),
            ("t4", false, ""),
        ]);
        let mut cand = fake_report(&[
            ("t1", true, "d1"),
            ("t2", true, "diff --git a/x.ts b/x.ts\n+ok"),
            ("t3", true, "diff --git a/y.ts b/y.ts\n+ok"),
            ("t4", false, ""),
        ]);
        let cmp = compare_reports(&base, &cand);
        assert_eq!(cmp.shared_tasks, 4);
        assert!(cmp.exact_task_match);
        assert_eq!(cmp.wins, 2);
        assert_eq!(cmp.losses, 0);
        assert_eq!(cmp.net_delta, 2);
        assert!((cmp.mcnemar_p_two_sided - 0.5).abs() < 0.01);
        cand.paired_vs_baseline = Some(cmp);
        assert!(check_gates(&cand, Some(2), true).is_ok());
        assert!(check_gates(&cand, Some(3), false).is_err());

        let mut reg = fake_report(&[
            ("t1", false, ""),
            ("t2", true, "d"),
            ("t3", true, "d"),
            ("t4", false, ""),
        ]);
        reg.paired_vs_baseline = Some(compare_reports(&base, &reg));
        assert!(check_gates(&reg, None, true).is_err());

        // Partial candidate missing task t4 must fail closed on exact-match gate.
        let mut partial =
            fake_report(&[("t1", true, "d1"), ("t2", true, "d2"), ("t3", true, "d3")]);
        let partial_cmp = compare_reports(&base, &partial);
        assert!(!partial_cmp.exact_task_match);
        assert_eq!(partial_cmp.missing_in_candidate, 1);
        partial.paired_vs_baseline = Some(partial_cmp);
        assert!(check_gates_strict(&partial, Some(1), false, true).is_err());
    }

    #[test]
    fn paired_bootstrap_ci_is_deterministic_and_positive_on_uniform_gains() {
        let diffs = vec![0.25, 0.5, 0.25, 0.75, 0.5, 0.25, 0.5, 0.5];
        let ci1 = paired_bootstrap_ci_95_pp(&diffs);
        let ci2 = paired_bootstrap_ci_95_pp(&diffs);
        assert_eq!(ci1, ci2);
        assert!(ci1[0] > 0.0, "expected positive lower CI, got {ci1:?}");
        assert!(ci1[1] >= ci1[0]);
    }

    #[test]
    fn exports_only_verified_passing_concise_traces() {
        let rep = fake_report(&[
            (
                "pass_short",
                true,
                "diff --git a/a.ts b/a.ts\n+const x = 1;",
            ),
            ("fail_case", false, ""),
            ("pass_too_long", true, &"x".repeat(500)),
        ]);
        let tmp =
            std::env::temp_dir().join(format!("turnq-eval-trace-{}.jsonl", std::process::id()));
        let n = export_verified_traces(&rep, &tmp, 300).expect("export");
        assert_eq!(n, 1);
        let body = fs::read_to_string(&tmp).expect("read");
        assert!(body.contains("pass_short"));
        assert!(body.contains("\"adapter\":\"nextjs16\""));
        assert!(!body.contains("fail_case"));
        assert!(!body.contains("pass_too_long"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn classifies_test_files_across_languages() {
        let files = vec![
            "src/router.ts".to_owned(),
            "src/router.test.ts".to_owned(),
            "tests/integration.rs".to_owned(),
            "pkg/handler_test.go".to_owned(),
            "app/__tests__/page.tsx".to_owned(),
            "app/page.tsx".to_owned(),
        ];
        assert_eq!(
            touches_test_files(&files),
            vec![
                "src/router.test.ts",
                "tests/integration.rs",
                "pkg/handler_test.go",
                "app/__tests__/page.tsx",
            ]
        );
    }

    #[test]
    fn loads_json_and_jsonl_suites_and_rejects_duplicate_ids() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir =
            std::env::temp_dir().join(format!("turnq-suite-{:016x}", u64::from_ne_bytes(rand)));
        fs::create_dir_all(&dir).unwrap();

        let jsonl = dir.join("tasks.jsonl");
        fs::write(
            &jsonl,
            "{\"id\":\"t1\",\"prompt\":\"Fix A\",\"checks\":[\"true\"]}\n\n{\"id\":\"t2\",\"prompt\":\"Fix B\"}\n",
        )
        .unwrap();
        let parsed = load_suite(&jsonl).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].id, "t1");
        assert_eq!(parsed[1].id, "t2");

        let dup = dir.join("dup.json");
        fs::write(
            &dup,
            "[{\"id\":\"t1\",\"prompt\":\"A\"},{\"id\":\"t1\",\"prompt\":\"B\"}]",
        )
        .unwrap();
        assert!(load_suite(&dup).unwrap_err().contains("Duplicate"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn worktree_gate_enforces_checks_test_isolation_empty_checks_and_cleanup() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let repo =
            std::env::temp_dir().join(format!("turnq-eval-wt-{:016x}", u64::from_ne_bytes(rand)));
        fs::create_dir_all(repo.join("src")).unwrap();
        fs::create_dir_all(repo.join("tests")).unwrap();
        fs::write(repo.join("src/lib.txt"), "value=1\n").unwrap();
        fs::write(repo.join("tests/check.txt"), "expect=2\n").unwrap();

        let git = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(&repo)
                .env("GIT_AUTHOR_NAME", "TurnQ Test")
                .env("GIT_AUTHOR_EMAIL", "test@moxxylabs.com")
                .env("GIT_COMMITTER_NAME", "TurnQ Test")
                .env("GIT_COMMITTER_EMAIL", "test@moxxylabs.com")
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };
        git(&["init", "-q"]);
        git(&["config", "core.autocrlf", "false"]);
        git(&["add", "."]);
        git(&["commit", "-q", "-m", "initial"]);
        let head = git_stdout(&repo, &["rev-parse", "HEAD"])
            .unwrap()
            .trim()
            .to_owned();
        let cancel = AtomicBool::new(false);

        let check_cmd = if matches!(crate::shell::current(), crate::shell::Shell::Cmd) {
            "findstr /L value=2 src\\lib.txt".to_owned()
        } else {
            "grep -q 'value=2' src/lib.txt".to_owned()
        };

        let wt1_path;
        {
            let wt1 = WorktreeGuard::create(&repo, &head, 1).unwrap();
            wt1_path = wt1.path().to_path_buf();
            fs::write(wt1.path().join("src/lib.txt"), "value=2\n").unwrap();
            let r1 = evaluate_worktree(
                1,
                wt1.path(),
                std::slice::from_ref(&check_cmd),
                false,
                30,
                &cancel,
            )
            .unwrap();
            assert!(
                r1.passed_gate && r1.verified && r1.status == AttemptStatus::Verified,
                "candidate 1 unexpectedly rejected: {:?} (checks: {:?})",
                r1.rejected_reason,
                r1.checks
            );
            assert_eq!(r1.changed_files, vec!["src/lib.txt"]);
        }
        assert!(
            !wt1_path.exists(),
            "worktree guard must remove temp worktree"
        );

        {
            let wt2 = WorktreeGuard::create(&repo, &head, 2).unwrap();
            fs::write(wt2.path().join("src/lib.txt"), "value=2\n").unwrap();
            fs::write(wt2.path().join("tests/check.txt"), "expect=1\n").unwrap();
            let r2 = evaluate_worktree(2, wt2.path(), &[], false, 30, &cancel).unwrap();
            assert!(!r2.passed_gate);
            assert!(r2
                .rejected_reason
                .as_deref()
                .unwrap()
                .starts_with("test_files_modified"));
        }

        {
            // Empty checks MUST be rejected as unverified, never accepted as passing.
            let wt_unverified = WorktreeGuard::create(&repo, &head, 4).unwrap();
            fs::write(wt_unverified.path().join("src/lib.txt"), "value=2\n").unwrap();
            let r_unv =
                evaluate_worktree(4, wt_unverified.path(), &[], false, 30, &cancel).unwrap();
            assert!(!r_unv.passed_gate);
            assert!(!r_unv.verified);
            assert_eq!(r_unv.status, AttemptStatus::Unverified);
            assert_eq!(
                r_unv.rejected_reason.as_deref(),
                Some("no_checks_configured")
            );
        }

        {
            let wt3 = WorktreeGuard::create(&repo, &head, 3).unwrap();
            fs::write(wt3.path().join("src/lib.txt"), "value=999\n").unwrap();
            let r3 = evaluate_worktree(3, wt3.path(), &[check_cmd], false, 30, &cancel).unwrap();
            assert!(!r3.passed_gate);
            assert!(!r3.verified);
            assert_eq!(r3.status, AttemptStatus::Failed);
            assert!(r3
                .rejected_reason
                .as_deref()
                .unwrap()
                .starts_with("check_failed"));
        }

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn paired_docpacks_arm_spec_parses_off_auto_and_explicit_lists() {
        let profile: crate::config::Profile = toml::from_str(
            "provider='demo'\nmodel='fixture'\ncontext_tokens=4096\nmax_output_tokens=256",
        )
        .unwrap();
        let selection = Selection {
            name: "fixture",
            profile: &profile,
            backend: crate::provider::Backend::Demo,
            cartridge: None,
            adapter: None,
            manual_adapter: false,
            disabled_adapters: BTreeSet::new(),
            thinking: crate::config::Thinking::Auto,
            context_tokens_override: None,
            computer_control_override: None,
            foundry_override: None,
            foundry_indexes_override: None,
            doc_packs_override: None,
            nav_policy_override: None,
            attempt_budget: None,
        };
        let session = Session::new();

        let off = parse_arm_spec("docpacks:off", 1.0, &session, &selection).unwrap();
        assert!(off.adapter.is_none());
        assert_eq!(off.doc_packs, Some(DocPacksMode::Off));
        assert!(off.read_policy.is_none());

        let auto = parse_arm_spec("docpacks:auto", 1.0, &session, &selection).unwrap();
        assert!(auto.adapter.is_none());
        assert_eq!(auto.doc_packs, Some(DocPacksMode::Auto));

        let explicit = parse_arm_spec("docpacks:vitest3+zod4", 1.0, &session, &selection).unwrap();
        assert!(explicit.adapter.is_none());
        assert_eq!(
            explicit.doc_packs,
            Some(DocPacksMode::Explicit(vec![
                "vitest3".into(),
                "zod4".into()
            ]))
        );

        let nav_legacy = parse_arm_spec("nav:legacy", 1.0, &session, &selection).unwrap();
        assert!(nav_legacy.adapter.is_none());
        assert_eq!(nav_legacy.read_policy, Some(ReadPolicy::Legacy));

        let nav_smart = parse_arm_spec("nav:smart", 1.0, &session, &selection).unwrap();
        assert!(nav_smart.adapter.is_none());
        assert_eq!(nav_smart.read_policy, Some(ReadPolicy::SmartV1));
        assert!(parse_arm_spec("nav:bogus", 1.0, &session, &selection).is_err());
    }
}
