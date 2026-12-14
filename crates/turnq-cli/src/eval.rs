//! Lightweight native benchmark evaluator (`turnq eval`).
//!
//! Runs a JSON or JSONL task suite against one or more local git repositories
//! using isolated detached `git worktree` sandboxes at `HEAD`. Each attempt
//! reuses the warm local model session, applies deterministic `cand_gate`
//! checks (non-empty diff, optional test-file isolation, user-supplied shell
//! checks), and computes exact Wilson 95% confidence intervals, paired McNemar
//! statistics against a baseline report, and optional verified trace exports
//! for adapter training.

use crate::coding_tools::truncate_output;
use crate::config::AdapterSelection;
use crate::events::{OutputMode, TurnOutput};
use crate::hex;
use crate::provider::Timings;
use crate::session::{Selection, Session};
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
pub const DEFAULT_BOOTSTRAP_SAMPLES: usize = 10_000;
const MAX_CHECK_READ_BYTES: u64 = 256 * 1024;
const MAX_CHECK_OUTPUT_BYTES: usize = 4096;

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

#[derive(Clone, Debug)]
pub struct EvalOptions {
    pub suite_path: PathBuf,
    pub repo_path: Option<PathBuf>,
    pub k: usize,
    pub extra_checks: Vec<String>,
    pub allow_test_edits: bool,
    pub check_timeout_secs: u64,
    pub max_steps: Option<usize>,
    pub max_gen_tokens: Option<u64>,
    pub abba: bool,
    pub arm_a_adapter: Option<String>,
    pub arm_a_scale: f64,
    pub arm_b_adapter: Option<String>,
    pub arm_b_scale: f64,
    pub bootstrap_samples: usize,
    pub min_ci_lower_pct: Option<f64>,
    pub jsonl: bool,
    pub out_path: Option<PathBuf>,
    pub baseline_path: Option<PathBuf>,
    pub export_traces_path: Option<PathBuf>,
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
            max_gen_tokens: None,
            abba: false,
            arm_a_adapter: None,
            arm_a_scale: 0.0,
            arm_b_adapter: None,
            arm_b_scale: 1.0,
            bootstrap_samples: DEFAULT_BOOTSTRAP_SAMPLES,
            min_ci_lower_pct: None,
            jsonl: false,
            out_path: None,
            baseline_path: None,
            export_traces_path: None,
            max_trace_chars: DEFAULT_MAX_TRACE_CHARS,
            min_net: None,
            no_regressions: false,
        }
    }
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
    pub arm: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub passed_gate: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub steps: usize,
    #[serde(default)]
    pub generated_tokens: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AbbaTaskOutcome {
    pub k: usize,
    pub arm_a_passed: usize,
    pub arm_b_passed: usize,
    pub arm_a_rate: f64,
    pub arm_b_rate: f64,
    pub delta_rate: f64,
    pub order: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arm_a_attempts: Vec<AttemptOutcome>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arm_b_attempts: Vec<AttemptOutcome>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalTaskOutcome {
    pub id: String,
    pub passed: bool,
    pub survivors: usize,
    pub unique_survivors: usize,
    pub winner_id: Option<usize>,
    pub elapsed_ms: u64,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abba: Option<AbbaTaskOutcome>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct WilsonCi {
    pub lower_pct: f64,
    pub upper_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BootstrapCi {
    pub samples: usize,
    pub mean_delta_pct: f64,
    pub lower_pct: f64,
    pub upper_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AbbaArmSummary {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    pub scale: f64,
    pub attempts: usize,
    pub passed_attempts: usize,
    pub pass_rate_pct: f64,
    pub total_steps: usize,
    pub median_steps: f64,
    pub total_generated_tokens: u64,
    pub median_generated_tokens: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AbbaReport {
    pub k: usize,
    pub tasks: usize,
    pub arm_a: AbbaArmSummary,
    pub arm_b: AbbaArmSummary,
    pub task_wins: usize,
    pub task_losses: usize,
    pub task_ties: usize,
    pub expected_net_tasks: f64,
    pub sign_test_p_two_sided: f64,
    pub paired_bootstrap_ci_95: BootstrapCi,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_token_ratio_b_vs_a: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PairedComparison {
    pub shared_tasks: usize,
    pub baseline_passed: usize,
    pub candidate_passed: usize,
    pub wins: usize,
    pub losses: usize,
    pub net_delta: i64,
    pub mcnemar_p_two_sided: f64,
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
    pub max_gen_tokens: Option<u64>,
    pub total: usize,
    pub passed: usize,
    pub pass_rate_pct: f64,
    pub wilson_ci_95: WilsonCi,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_vs_baseline: Option<PairedComparison>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abba: Option<AbbaReport>,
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

/// Compare candidate report against a baseline report, requiring strict task-set equality.
pub fn compare_reports(
    baseline: &EvalReport,
    candidate: &EvalReport,
) -> Result<PairedComparison, String> {
    let mut base_map: BTreeMap<&str, bool> = BTreeMap::new();
    for t in &baseline.tasks {
        if base_map.insert(t.id.as_str(), t.passed).is_some() {
            return Err(format!(
                "Baseline report contains duplicate task id {:?}.",
                t.id
            ));
        }
    }
    let mut cand_map: BTreeMap<&str, bool> = BTreeMap::new();
    for t in &candidate.tasks {
        if cand_map.insert(t.id.as_str(), t.passed).is_some() {
            return Err(format!(
                "Candidate report contains duplicate task id {:?}.",
                t.id
            ));
        }
    }
    if base_map.is_empty() || cand_map.is_empty() {
        return Err(
            "Paired comparison requires non-empty baseline and candidate task sets.".into(),
        );
    }
    let base_ids: BTreeSet<&str> = base_map.keys().copied().collect();
    let cand_ids: BTreeSet<&str> = cand_map.keys().copied().collect();
    if base_ids != cand_ids {
        let missing_in_cand: Vec<&str> = base_ids.difference(&cand_ids).copied().collect();
        let extra_in_cand: Vec<&str> = cand_ids.difference(&base_ids).copied().collect();
        let sample = |ids: &[&str]| {
            let head: Vec<&str> = ids.iter().take(5).copied().collect();
            if ids.len() > 5 {
                format!("{:?} (+{} more)", head, ids.len() - 5)
            } else {
                format!("{head:?}")
            }
        };
        return Err(format!(
            "Paired comparison requires identical task ID sets (baseline={}, candidate={}): {} missing in candidate ({}), {} extra in candidate ({}).",
            base_ids.len(),
            cand_ids.len(),
            missing_in_cand.len(),
            sample(&missing_in_cand),
            extra_in_cand.len(),
            sample(&extra_in_cand),
        ));
    }

    let mut shared = 0usize;
    let mut base_pass = 0usize;
    let mut cand_pass = 0usize;
    let mut wins = 0usize;
    let mut losses = 0usize;
    for (id, &c_ok) in &cand_map {
        let b_ok = base_map[id];
        shared += 1;
        if b_ok {
            base_pass += 1;
        }
        if c_ok {
            cand_pass += 1;
        }
        match (b_ok, c_ok) {
            (false, true) => wins += 1,
            (true, false) => losses += 1,
            _ => {}
        }
    }
    Ok(PairedComparison {
        shared_tasks: shared,
        baseline_passed: base_pass,
        candidate_passed: cand_pass,
        wins,
        losses,
        net_delta: wins as i64 - losses as i64,
        mcnemar_p_two_sided: (exact_mcnemar_two_sided(wins, losses) * 10_000.0).round() / 10_000.0,
    })
}

/// Deterministic paired cluster bootstrap 95% confidence interval over per-task paired rate deltas
/// (`delta_i = rate_B_i - rate_A_i`, expressed in percentage points).
pub fn paired_cluster_bootstrap_ci_95(task_deltas: &[f64], samples: usize) -> BootstrapCi {
    let n = task_deltas.len();
    let b = samples.max(1);
    if n == 0 {
        return BootstrapCi {
            samples: b,
            mean_delta_pct: 0.0,
            lower_pct: 0.0,
            upper_pct: 0.0,
        };
    }
    let observed = task_deltas.iter().sum::<f64>() / n as f64;
    let mut state: u64 = 0x5455_524E_5141_4242; // "TURNQABB"
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut means = Vec::with_capacity(b);
    for _ in 0..b {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            let idx = (next_u64() as usize) % n;
            sum += task_deltas[idx];
        }
        means.push(sum / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = ((b - 1) as f64 * 0.025).floor() as usize;
    let hi_idx = ((b - 1) as f64 * 0.975).ceil().min((b - 1) as f64) as usize;
    let round2 = |v: f64| (v * 100.0 * 100.0).round() / 100.0;
    BootstrapCi {
        samples: b,
        mean_delta_pct: round2(observed),
        lower_pct: round2(means[lo_idx]),
        upper_pct: round2(means[hi_idx]),
    }
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    let raw = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    };
    (raw * 100.0).round() / 100.0
}

fn summarize_abba_arm(
    label: &str,
    adapter: Option<String>,
    scale: f64,
    attempts: &[&AttemptOutcome],
) -> AbbaArmSummary {
    let total = attempts.len();
    let passed = attempts.iter().filter(|a| a.passed_gate).count();
    let pass_rate_pct = if total == 0 {
        0.0
    } else {
        ((passed as f64 / total as f64) * 1000.0).round() / 10.0
    };
    let total_steps: usize = attempts.iter().map(|a| a.steps).sum();
    let total_generated_tokens: u64 = attempts.iter().map(|a| a.generated_tokens).sum();
    let step_vals: Vec<f64> = attempts.iter().map(|a| a.steps as f64).collect();
    let tok_vals: Vec<f64> = attempts.iter().map(|a| a.generated_tokens as f64).collect();
    AbbaArmSummary {
        label: label.to_owned(),
        adapter,
        scale,
        attempts: total,
        passed_attempts: passed,
        pass_rate_pct,
        total_steps,
        median_steps: median_f64(&step_vals),
        total_generated_tokens,
        median_generated_tokens: median_f64(&tok_vals),
    }
}

/// Enforce optional promotion / CI gate thresholds on a completed report.
pub fn check_gates(
    report: &EvalReport,
    min_net: Option<i64>,
    no_regressions: bool,
    min_ci_lower_pct: Option<f64>,
) -> Result<(), String> {
    if let Some(req_net) = min_net {
        let Some(cmp) = &report.paired_vs_baseline else {
            return Err("--min-net requires --baseline FILE to compute paired delta.".into());
        };
        if cmp.net_delta < req_net {
            return Err(format!(
                "Eval gate failed: net delta {} (W={} L={}) is below required --min-net {}.",
                cmp.net_delta, cmp.wins, cmp.losses, req_net
            ));
        }
    }
    if no_regressions {
        let Some(cmp) = &report.paired_vs_baseline else {
            return Err("--no-regressions requires --baseline FILE.".into());
        };
        if cmp.losses > 0 {
            return Err(format!(
                "Eval gate failed: {} regression(s) detected vs baseline (W={} L={}).",
                cmp.losses, cmp.wins, cmp.losses
            ));
        }
    }
    if let Some(req_ci_lower) = min_ci_lower_pct {
        let Some(abba) = &report.abba else {
            return Err(
                "--min-ci-lower requires --abba to compute paired cluster bootstrap CI.".into(),
            );
        };
        if abba.paired_bootstrap_ci_95.lower_pct < req_ci_lower {
            return Err(format!(
                "ABBA eval gate failed: paired cluster bootstrap 95% CI lower bound {:.2}pp is below required --min-ci-lower {:.2}pp (mean {:+.2}pp, CI [{:.2}pp, {:.2}pp]).",
                abba.paired_bootstrap_ci_95.lower_pct,
                req_ci_lower,
                abba.paired_bootstrap_ci_95.mean_delta_pct,
                abba.paired_bootstrap_ci_95.lower_pct,
                abba.paired_bootstrap_ci_95.upper_pct,
            ));
        }
    }
    Ok(())
}

/// Export verified passing multi-turn trajectories into chat JSONL (`traces.jsonl`).
///
/// Only attempts that passed at least one deterministic check (`checks` non-empty and all passing)
/// and captured a real multi-turn message trajectory (`messages` containing at least one assistant
/// turn) are exported. Synthetic 1-turn diff reconstructions are never generated.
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

    let mut write_attempt = |task_id: &str,
                             attempt: &AttemptOutcome,
                             adapter_override: Option<&str>|
     -> Result<(), String> {
        if !attempt.passed_gate
            || attempt.duplicate_of.is_some()
            || attempt.diff.trim().is_empty()
            || attempt.checks.is_empty()
            || !attempt.checks.iter().all(|c| c.passed)
        {
            return Ok(());
        }
        let has_user = attempt.messages.iter().any(|m| m["role"] == "user");
        let has_assistant = attempt.messages.iter().any(|m| m["role"] == "assistant");
        if !has_user || !has_assistant {
            return Ok(());
        }
        let serialized_msgs = serde_json::to_string(&attempt.messages)
            .map_err(|e| format!("Cannot measure trace {task_id}: {e}."))?;
        if serialized_msgs.len() > max_trace_chars {
            return Ok(());
        }
        let mut record = serde_json::json!({
            "id": task_id,
            "attempt_id": attempt.id,
            "verified": true,
            "source": "turnq-eval",
            "format": "multi-turn-trajectory",
            "model": report.model,
            "steps": attempt.steps,
            "generated_tokens": attempt.generated_tokens,
            "diff": attempt.diff,
            "checks": attempt.checks,
            "messages": attempt.messages,
        });
        if let Some(arm) = &attempt.arm {
            record["arm"] = serde_json::json!(arm);
        }
        if let Some(pair_idx) = attempt.pair_index {
            record["pair_index"] = serde_json::json!(pair_idx);
        }
        if let Some(seed) = attempt.seed {
            record["seed"] = serde_json::json!(seed);
        }
        if let Some(adapter) = adapter_override {
            record["adapter"] = serde_json::json!(adapter);
        }
        if !attempt.tools.is_empty() {
            record["tools"] = serde_json::json!(attempt.tools);
        }
        serde_json::to_writer(&mut file, &record)
            .map_err(|e| format!("Cannot serialize trace {task_id}: {e}."))?;
        file.write_all(b"\n")
            .map_err(|e| format!("Cannot write trace {task_id}: {e}."))?;
        exported += 1;
        Ok(())
    };

    for t in &report.tasks {
        if let Some(abba) = &t.abba {
            let arm_a_adapter = report
                .abba
                .as_ref()
                .and_then(|a| a.arm_a.adapter.as_deref());
            let arm_b_adapter = report
                .abba
                .as_ref()
                .and_then(|a| a.arm_b.adapter.as_deref());
            for attempt in &abba.arm_a_attempts {
                write_attempt(&t.id, attempt, arm_a_adapter)?;
            }
            for attempt in &abba.arm_b_attempts {
                write_attempt(&t.id, attempt, arm_b_adapter)?;
            }
        } else if let Some(win_id) = t.winner_id {
            if let Some(win) = t.attempts.iter().find(|a| a.id == win_id) {
                write_attempt(&t.id, win, report.adapter.as_deref())?;
            }
        } else {
            for attempt in &t.attempts {
                write_attempt(&t.id, attempt, report.adapter.as_deref())?;
            }
        }
    }
    Ok(exported)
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

pub fn run(
    session: &mut Session,
    selection: &Selection<'_>,
    options: &EvalOptions,
    cancel: &AtomicBool,
) -> Result<EvalReport, String> {
    if !(1..=8).contains(&options.k) {
        return Err("--k must be between 1 and 8.".into());
    }
    if options.abba && options.k < 3 {
        return Err("--abba requires --k >= 3 (counterbalanced pairs per task).".into());
    }
    if options.abba {
        if let Some(alias) = &options.arm_a_adapter {
            session
                .provider
                .validate_adapter(&selection.backend, alias)
                .map_err(|e| e.message)?;
        }
        if let Some(alias) = &options.arm_b_adapter {
            session
                .provider
                .validate_adapter(&selection.backend, alias)
                .map_err(|e| e.message)?;
        }
    }
    let tasks = load_suite(&options.suite_path)?;
    let baseline = match &options.baseline_path {
        Some(path) => Some(load_report(path)?),
        None => None,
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

    let previous_workspace = session.workspace_root.clone();
    let mut outcomes = Vec::with_capacity(tasks.len());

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

            let outcome = if options.abba {
                run_abba_task(
                    session,
                    selection,
                    task,
                    task_idx,
                    &repo_root,
                    &head,
                    options,
                    &checks,
                    allow_test_edits,
                    started,
                    cancel,
                )?
            } else {
                run_task(
                    session,
                    selection,
                    task,
                    &repo_root,
                    &head,
                    options,
                    &checks,
                    allow_test_edits,
                    started,
                    cancel,
                )?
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

    let abba_report = if options.abba {
        let mut arm_a_all = Vec::new();
        let mut arm_b_all = Vec::new();
        let mut deltas = Vec::with_capacity(outcomes.len());
        let mut task_wins = 0usize;
        let mut task_losses = 0usize;
        let mut task_ties = 0usize;
        for t in &outcomes {
            if let Some(a) = &t.abba {
                for att in &a.arm_a_attempts {
                    arm_a_all.push(att);
                }
                for att in &a.arm_b_attempts {
                    arm_b_all.push(att);
                }
                deltas.push(a.delta_rate);
                if a.arm_b_passed > a.arm_a_passed {
                    task_wins += 1;
                } else if a.arm_b_passed < a.arm_a_passed {
                    task_losses += 1;
                } else {
                    task_ties += 1;
                }
            }
        }
        let arm_a_summary = summarize_abba_arm(
            "A",
            options.arm_a_adapter.clone(),
            if options.arm_a_adapter.is_some() {
                options.arm_a_scale
            } else {
                0.0
            },
            &arm_a_all,
        );
        let arm_b_summary = summarize_abba_arm(
            "B",
            options.arm_b_adapter.clone(),
            if options.arm_b_adapter.is_some() {
                options.arm_b_scale
            } else {
                0.0
            },
            &arm_b_all,
        );
        let expected_net_tasks = (deltas.iter().sum::<f64>() * 100.0).round() / 100.0;
        let sign_test_p_two_sided =
            (exact_mcnemar_two_sided(task_wins, task_losses) * 10_000.0).round() / 10_000.0;
        let paired_bootstrap_ci_95 =
            paired_cluster_bootstrap_ci_95(&deltas, options.bootstrap_samples);
        let median_token_ratio_b_vs_a = if arm_a_summary.median_generated_tokens > 0.0 {
            Some(
                ((arm_b_summary.median_generated_tokens / arm_a_summary.median_generated_tokens)
                    * 1000.0)
                    .round()
                    / 1000.0,
            )
        } else {
            None
        };
        Some(AbbaReport {
            k: options.k,
            tasks: outcomes.len(),
            arm_a: arm_a_summary,
            arm_b: arm_b_summary,
            task_wins,
            task_losses,
            task_ties,
            expected_net_tasks,
            sign_test_p_two_sided,
            paired_bootstrap_ci_95,
            median_token_ratio_b_vs_a,
        })
    } else {
        None
    };

    let mut report = EvalReport {
        schema_version: 2,
        timestamp_unix,
        suite: options.suite_path.display().to_string(),
        repo: report_repo,
        profile: selection.name.to_owned(),
        model: selection.profile.model.clone(),
        adapter: if options.abba {
            options.arm_b_adapter.clone()
        } else {
            selection.adapter.as_ref().map(|a| a.alias.clone())
        },
        k: options.k,
        max_steps: options.max_steps,
        max_gen_tokens: options.max_gen_tokens,
        total,
        passed,
        pass_rate_pct,
        wilson_ci_95: wilson_ci_95(passed, total),
        paired_vs_baseline: None,
        abba: abba_report,
        tasks: outcomes,
    };

    if let Some(base) = &baseline {
        report.paired_vs_baseline = Some(compare_reports(base, &report)?);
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

    if let Some(trace_path) = &options.export_traces_path {
        let _ = export_verified_traces(&report, trace_path, options.max_trace_chars)?;
    }

    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn run_single_attempt(
    session: &mut Session,
    selection: &Selection<'_>,
    task: &EvalTask,
    repo_root: &Path,
    head: &str,
    attempt_id: usize,
    arm: Option<&str>,
    pair_index: Option<usize>,
    seed: Option<u64>,
    adapter_override: Option<Option<AdapterSelection>>,
    explicit_zero_lora: bool,
    options: &EvalOptions,
    checks: &[String],
    allow_test_edits: bool,
    cancel: &AtomicBool,
) -> Result<AttemptOutcome, String> {
    let attempt_started = Instant::now();
    let worktree = WorktreeGuard::create(repo_root, head, attempt_id)?;

    let mut cand_profile = selection.profile.clone();
    cand_profile.coding_tools = true;
    cand_profile.tools = true;
    if let Some(s) = seed {
        cand_profile.seed = Some(s);
    }
    if (options.k > 1 || options.abba) && cand_profile.temperature.is_none() {
        cand_profile.temperature = Some(selection.effective_temperature().unwrap_or(0.4));
    }

    let (adapter, manual_adapter) = match adapter_override {
        Some(opt) => (opt, true),
        None => (selection.adapter.clone(), selection.manual_adapter),
    };

    let cand_selection = Selection {
        name: selection.name,
        profile: &cand_profile,
        backend: selection.backend.clone(),
        adapter,
        manual_adapter,
        explicit_zero_lora: explicit_zero_lora || selection.explicit_zero_lora,
        disabled_adapters: selection.disabled_adapters.clone(),
        thinking: selection.thinking,
        context_tokens_override: selection.context_tokens_override,
        max_steps_override: options.max_steps,
        max_generated_tokens_override: options.max_gen_tokens,
        computer_control_override: Some(false),
        foundry_override: Some(false),
        foundry_indexes_override: None,
    };

    session.clear_history();
    session.clear_applied_adapter();
    session.workspace_root = Some(worktree.path().to_path_buf());

    let mut sink = io::sink();
    let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, session.next_turn());
    let gen_res = session.generate(&cand_selection, &task.prompt, cancel, &mut out);
    let timings = session.last_usage.timings;
    let trajectory = session.last_turn_trajectory().to_vec();
    let tools = session.last_turn_tools().to_vec();

    let (steps, generated_tokens, stop_reason) = match gen_res {
        Ok(report) => (
            report.steps,
            report.generated_tokens,
            report.budget_stop.or_else(|| {
                Some(
                    if report.truncated {
                        "truncated"
                    } else {
                        "stop"
                    }
                    .into(),
                )
            }),
        ),
        Err(err) => {
            if err.code == "cancelled" {
                return Err("Evaluation cancelled.".into());
            }
            return Ok(AttemptOutcome {
                id: attempt_id,
                arm: arm.map(str::to_owned),
                pair_index,
                seed,
                passed_gate: false,
                rejected_reason: Some(format!("generation_failed: {}", err.message)),
                stop_reason: Some(format!("error:{}", err.code)),
                steps: 0,
                generated_tokens: 0,
                elapsed_ms: attempt_started.elapsed().as_millis() as u64,
                timings,
                changed_files: Vec::new(),
                changed_lines: 0,
                diff_sha256: String::new(),
                duplicate_of: None,
                checks: Vec::new(),
                diff: String::new(),
                messages: trajectory,
                tools,
            });
        }
    };

    let mut outcome = evaluate_worktree(
        attempt_id,
        worktree.path(),
        checks,
        allow_test_edits,
        options.check_timeout_secs,
        cancel,
    )?;
    outcome.arm = arm.map(str::to_owned);
    outcome.pair_index = pair_index;
    outcome.seed = seed;
    outcome.steps = steps;
    outcome.generated_tokens = generated_tokens;
    outcome.elapsed_ms = attempt_started.elapsed().as_millis() as u64;
    outcome.stop_reason = stop_reason;
    outcome.timings = timings;
    outcome.messages = trajectory;
    outcome.tools = tools;
    Ok(outcome)
}

#[allow(clippy::too_many_arguments)]
fn run_task(
    session: &mut Session,
    selection: &Selection<'_>,
    task: &EvalTask,
    repo_root: &Path,
    head: &str,
    options: &EvalOptions,
    checks: &[String],
    allow_test_edits: bool,
    started: Instant,
    cancel: &AtomicBool,
) -> Result<EvalTaskOutcome, String> {
    let k = options.k;
    let mut attempts = Vec::with_capacity(k);
    let mut seen_hashes: BTreeMap<String, usize> = BTreeMap::new();
    let mut last_timings = None;

    for idx in 0..k {
        if cancel.load(Ordering::Relaxed) {
            return Err("Evaluation cancelled.".into());
        }
        let attempt_id = idx + 1;
        let seed = if k > 1 {
            Some(selection.profile.seed.unwrap_or(1000) + idx as u64)
        } else {
            selection.profile.seed
        };

        let mut outcome = match run_single_attempt(
            session,
            selection,
            task,
            repo_root,
            head,
            attempt_id,
            None,
            None,
            seed,
            None,
            false,
            options,
            checks,
            allow_test_edits,
            cancel,
        ) {
            Ok(outcome) => outcome,
            Err(err) if err == "Evaluation cancelled." => return Err(err),
            Err(err) => {
                return Ok(EvalTaskOutcome {
                    id: task.id.clone(),
                    passed: false,
                    survivors: 0,
                    unique_survivors: 0,
                    winner_id: None,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    changed_files: Vec::new(),
                    rejected_reason: None,
                    error: Some(err),
                    winning_diff: String::new(),
                    prompt: Some(task.prompt.clone()),
                    timings: last_timings,
                    attempts,
                    abba: None,
                });
            }
        };

        if outcome.timings.is_some() {
            last_timings = outcome.timings;
        }
        if outcome.passed_gate {
            if let Some(&first_id) = seen_hashes.get(&outcome.diff_sha256) {
                outcome.duplicate_of = Some(first_id);
            } else {
                seen_hashes.insert(outcome.diff_sha256.clone(), attempt_id);
            }
        }
        attempts.push(outcome);
    }

    let survivors: Vec<&AttemptOutcome> = attempts.iter().filter(|a| a.passed_gate).collect();
    let unique: Vec<&AttemptOutcome> = survivors
        .iter()
        .copied()
        .filter(|a| a.duplicate_of.is_none())
        .collect();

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

    Ok(EvalTaskOutcome {
        id: task.id.clone(),
        passed,
        survivors: survivors.len(),
        unique_survivors: unique.len(),
        winner_id,
        elapsed_ms: started.elapsed().as_millis() as u64,
        changed_files,
        rejected_reason,
        error: None,
        winning_diff,
        prompt: Some(task.prompt.clone()),
        timings: last_timings,
        attempts,
        abba: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_abba_task(
    session: &mut Session,
    selection: &Selection<'_>,
    task: &EvalTask,
    task_idx: usize,
    repo_root: &Path,
    head: &str,
    options: &EvalOptions,
    checks: &[String],
    allow_test_edits: bool,
    started: Instant,
    cancel: &AtomicBool,
) -> Result<EvalTaskOutcome, String> {
    let k = options.k;
    let base_seed = selection.profile.seed.unwrap_or(42);
    let mut arm_a_attempts = Vec::with_capacity(k);
    let mut arm_b_attempts = Vec::with_capacity(k);
    let mut seen_a: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_b: BTreeMap<String, usize> = BTreeMap::new();
    let mut order = Vec::with_capacity(k * 2);
    let mut last_timings = None;

    let arm_a_sel = options
        .arm_a_adapter
        .as_ref()
        .map(|alias| AdapterSelection {
            alias: alias.clone(),
            scale: options.arm_a_scale,
        });
    let arm_b_sel = options
        .arm_b_adapter
        .as_ref()
        .map(|alias| AdapterSelection {
            alias: alias.clone(),
            scale: options.arm_b_scale,
        });

    for pair_idx in 0..k {
        if cancel.load(Ordering::Relaxed) {
            return Err("Evaluation cancelled.".into());
        }
        let pair_num = pair_idx + 1;
        let pair_seed = Some(base_seed + pair_idx as u64);
        let pair_arms: [&str; 2] = if (task_idx + pair_idx) % 2 == 0 {
            ["A", "B"]
        } else {
            ["B", "A"]
        };

        for &arm_label in &pair_arms {
            order.push(arm_label.to_owned());
            let (adapter_sel, explicit_zero, attempt_id) = if arm_label == "A" {
                (arm_a_sel.clone(), arm_a_sel.is_none(), pair_num)
            } else {
                (arm_b_sel.clone(), arm_b_sel.is_none(), pair_num)
            };
            let mut outcome = match run_single_attempt(
                session,
                selection,
                task,
                repo_root,
                head,
                attempt_id,
                Some(arm_label),
                Some(pair_num),
                pair_seed,
                Some(adapter_sel),
                explicit_zero,
                options,
                checks,
                allow_test_edits,
                cancel,
            ) {
                Ok(outcome) => outcome,
                Err(err) if err == "Evaluation cancelled." => return Err(err),
                Err(err) => {
                    return Ok(EvalTaskOutcome {
                        id: task.id.clone(),
                        passed: false,
                        survivors: 0,
                        unique_survivors: 0,
                        winner_id: None,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        changed_files: Vec::new(),
                        rejected_reason: None,
                        error: Some(err),
                        winning_diff: String::new(),
                        prompt: Some(task.prompt.clone()),
                        timings: last_timings,
                        attempts: Vec::new(),
                        abba: None,
                    });
                }
            };
            if outcome.timings.is_some() {
                last_timings = outcome.timings;
            }
            if arm_label == "A" {
                if outcome.passed_gate {
                    if let Some(&first_id) = seen_a.get(&outcome.diff_sha256) {
                        outcome.duplicate_of = Some(first_id);
                    } else {
                        seen_a.insert(outcome.diff_sha256.clone(), attempt_id);
                    }
                }
                arm_a_attempts.push(outcome);
            } else {
                if outcome.passed_gate {
                    if let Some(&first_id) = seen_b.get(&outcome.diff_sha256) {
                        outcome.duplicate_of = Some(first_id);
                    } else {
                        seen_b.insert(outcome.diff_sha256.clone(), attempt_id);
                    }
                }
                arm_b_attempts.push(outcome);
            }
        }
    }

    let arm_a_passed = arm_a_attempts.iter().filter(|a| a.passed_gate).count();
    let arm_b_passed = arm_b_attempts.iter().filter(|a| a.passed_gate).count();
    let arm_a_rate = arm_a_passed as f64 / k as f64;
    let arm_b_rate = arm_b_passed as f64 / k as f64;
    let delta_rate = arm_b_rate - arm_a_rate;

    let b_survivors: Vec<&AttemptOutcome> =
        arm_b_attempts.iter().filter(|a| a.passed_gate).collect();
    let b_unique: Vec<&AttemptOutcome> = b_survivors
        .iter()
        .copied()
        .filter(|a| a.duplicate_of.is_none())
        .collect();
    let winner = b_unique.iter().copied().min_by(|a, b| {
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
            let last = arm_b_attempts.last();
            (
                false,
                None,
                String::new(),
                last.map(|a| a.changed_files.clone()).unwrap_or_default(),
                last.and_then(|a| a.rejected_reason.clone()),
            )
        }
    };

    Ok(EvalTaskOutcome {
        id: task.id.clone(),
        passed,
        survivors: b_survivors.len(),
        unique_survivors: b_unique.len(),
        winner_id,
        elapsed_ms: started.elapsed().as_millis() as u64,
        changed_files,
        rejected_reason,
        error: None,
        winning_diff,
        prompt: Some(task.prompt.clone()),
        timings: last_timings,
        attempts: Vec::new(),
        abba: Some(AbbaTaskOutcome {
            k,
            arm_a_passed,
            arm_b_passed,
            arm_a_rate,
            arm_b_rate,
            delta_rate,
            order,
            arm_a_attempts,
            arm_b_attempts,
        }),
    })
}

fn empty_attempt_meta(
    id: usize,
    passed_gate: bool,
    rejected_reason: Option<String>,
    changed_files: Vec<String>,
    changed_lines: usize,
    diff_sha256: String,
    checks: Vec<CheckOutcome>,
    diff: String,
) -> AttemptOutcome {
    AttemptOutcome {
        id,
        arm: None,
        pair_index: None,
        seed: None,
        passed_gate,
        rejected_reason,
        stop_reason: None,
        steps: 0,
        generated_tokens: 0,
        elapsed_ms: 0,
        timings: None,
        changed_files,
        changed_lines,
        diff_sha256,
        duplicate_of: None,
        checks,
        diff,
        messages: Vec::new(),
        tools: Vec::new(),
    }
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

    if diff.trim().is_empty() || changed_files.is_empty() {
        return Ok(empty_attempt_meta(
            id,
            false,
            Some("empty_diff".into()),
            changed_files,
            changed_lines,
            diff_sha256,
            Vec::new(),
            diff,
        ));
    }

    if !allow_test_edits {
        let edited_tests = touches_test_files(&changed_files);
        if !edited_tests.is_empty() {
            return Ok(empty_attempt_meta(
                id,
                false,
                Some(format!("test_files_modified: {}", edited_tests.join(", "))),
                changed_files,
                changed_lines,
                diff_sha256,
                Vec::new(),
                diff,
            ));
        }
    }

    // Never accept an unchecked diff as verified.
    if checks.is_empty() {
        return Ok(empty_attempt_meta(
            id,
            false,
            Some("no_checks_configured".into()),
            changed_files,
            changed_lines,
            diff_sha256,
            Vec::new(),
            diff,
        ));
    }

    let mut check_outcomes = Vec::new();
    for cmd in checks {
        let outcome = run_gate_check(worktree, cmd, check_timeout_secs, cancel)?;
        let passed = outcome.passed;
        check_outcomes.push(outcome);
        if !passed {
            return Ok(empty_attempt_meta(
                id,
                false,
                Some(format!("check_failed: {cmd}")),
                changed_files,
                changed_lines,
                diff_sha256,
                check_outcomes,
                diff,
            ));
        }
    }

    Ok(empty_attempt_meta(
        id,
        true,
        None,
        changed_files,
        changed_lines,
        diff_sha256,
        check_outcomes,
        diff,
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
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", command_text]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", command_text]);
        c
    };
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
            let _ = child.kill();
            let _ = child.wait();
            return Err("Evaluation cancelled.".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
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
    if let Some(abba) = &report.abba {
        let a_name = abba.arm_a.adapter.as_deref().unwrap_or("off (base)");
        let b_name = abba.arm_b.adapter.as_deref().unwrap_or("off (base)");
        out.push_str(&format!(
            "ABBA paired (k={}, {} tasks): A[{}] {}/{} ({:.1}%, med {:.0} tok) vs B[{}] {}/{} ({:.1}%, med {:.0} tok) · delta {:+.2}pp (95% bootstrap CI [{:.2}pp, {:.2}pp], W={} L={} T={}, sign p={:.4})\n",
            abba.k,
            abba.tasks,
            a_name,
            abba.arm_a.passed_attempts,
            abba.arm_a.attempts,
            abba.arm_a.pass_rate_pct,
            abba.arm_a.median_generated_tokens,
            b_name,
            abba.arm_b.passed_attempts,
            abba.arm_b.attempts,
            abba.arm_b.pass_rate_pct,
            abba.arm_b.median_generated_tokens,
            abba.paired_bootstrap_ci_95.mean_delta_pct,
            abba.paired_bootstrap_ci_95.lower_pct,
            abba.paired_bootstrap_ci_95.upper_pct,
            abba.task_wins,
            abba.task_losses,
            abba.task_ties,
            abba.sign_test_p_two_sided,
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
        let status = if let Some(abba) = &t.abba {
            format!(
                "ABBA A={}/{} B={}/{} (delta {:+.0}%, {}ms)",
                abba.arm_a_passed,
                abba.k,
                abba.arm_b_passed,
                abba.k,
                abba.delta_rate * 100.0,
                t.elapsed_ms
            )
        } else if t.passed {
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
            .map(|(id, ok, diff)| {
                let mut attempt = empty_attempt_meta(
                    1,
                    *ok,
                    (!ok).then(|| "check_failed: test".to_owned()),
                    if *ok { vec!["a.ts".into()] } else { Vec::new() },
                    usize::from(*ok),
                    if *ok { format!("sha-{id}") } else { String::new() },
                    vec![CheckOutcome {
                        command: "npm test".into(),
                        exit_code: Some(if *ok { 0 } else { 1 }),
                        passed: *ok,
                        timed_out: false,
                        output: String::new(),
                    }],
                    (*diff).to_owned(),
                );
                attempt.steps = 2;
                attempt.generated_tokens = 42;
                attempt.messages = vec![
                    serde_json::json!({"role": "system", "content": "You are TurnQ."}),
                    serde_json::json!({"role": "user", "content": format!("Fix issue {id}")}),
                    serde_json::json!({
                        "role": "assistant",
                        "content": Value::Null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "edit_file", "arguments": format!("{{\"diff\":{diff:?}}}")}
                        }]
                    }),
                    serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
                    serde_json::json!({"role": "assistant", "content": "Fixed."}),
                ];
                EvalTaskOutcome {
                    id: (*id).to_owned(),
                    passed: *ok,
                    survivors: usize::from(*ok),
                    unique_survivors: usize::from(*ok),
                    winner_id: ok.then_some(1),
                    elapsed_ms: 100,
                    changed_files: Vec::new(),
                    rejected_reason: (!ok).then(|| "check_failed: test".to_owned()),
                    error: None,
                    winning_diff: (*diff).to_owned(),
                    prompt: Some(format!("Fix issue {id}")),
                    timings: None,
                    attempts: vec![attempt],
                    abba: None,
                }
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
            max_gen_tokens: None,
            total,
            passed,
            pass_rate_pct: (passed as f64 / total.max(1) as f64) * 100.0,
            wilson_ci_95: wilson_ci_95(passed, total),
            paired_vs_baseline: None,
            abba: None,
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
    fn paired_mcnemar_and_gates_detect_wins_and_regressions() {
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
        let cmp = compare_reports(&base, &cand).expect("equal task sets");
        assert_eq!(cmp.shared_tasks, 4);
        assert_eq!(cmp.wins, 2);
        assert_eq!(cmp.losses, 0);
        assert_eq!(cmp.net_delta, 2);
        assert!((cmp.mcnemar_p_two_sided - 0.5).abs() < 0.01);
        cand.paired_vs_baseline = Some(cmp);
        assert!(check_gates(&cand, Some(2), true, None).is_ok());
        assert!(check_gates(&cand, Some(3), false, None).is_err());

        let mut reg = fake_report(&[
            ("t1", false, ""),
            ("t2", true, "d"),
            ("t3", true, "d"),
            ("t4", false, ""),
        ]);
        reg.paired_vs_baseline = Some(compare_reports(&base, &reg).expect("equal task sets"));
        assert!(check_gates(&reg, None, true, None).is_err());

        // Strict task-set equality: mismatched task IDs must fail loudly.
        let mismatched = fake_report(&[("t1", true, "d1"), ("t2", true, "d2"), ("t99", true, "d")]);
        let err = compare_reports(&base, &mismatched).unwrap_err();
        assert!(
            err.contains("identical task ID sets"),
            "expected strict task-set equality error, got: {err}"
        );
    }

    #[test]
    fn exports_only_verified_passing_concise_traces() {
        let mut rep = fake_report(&[
            (
                "pass_short",
                true,
                "diff --git a/a.ts b/a.ts\n+const x = 1;",
            ),
            ("fail_case", false, ""),
            ("pass_too_long", true, &"x".repeat(600)),
        ]);
        // Also add a task whose checks list is empty: must NOT be exported as verified.
        let mut unchecked = rep.tasks[0].clone();
        unchecked.id = "unchecked_pass".into();
        unchecked.attempts[0].checks.clear();
        rep.tasks.push(unchecked);

        let tmp =
            std::env::temp_dir().join(format!("turnq-eval-trace-{}.jsonl", std::process::id()));
        let n = export_verified_traces(&rep, &tmp, 500).expect("export");
        assert_eq!(n, 1);
        let body = fs::read_to_string(&tmp).expect("read");
        assert!(body.contains("pass_short"));
        assert!(body.contains("\"adapter\":\"nextjs16\""));
        assert!(body.contains("\"format\":\"multi-turn-trajectory\""));
        assert!(body.contains("\"tool_calls\""));
        assert!(!body.contains("fail_case"));
        assert!(!body.contains("pass_too_long"));
        assert!(!body.contains("unchecked_pass"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn paired_bootstrap_ci_detects_positive_gain_and_null() {
        let positive = vec![0.5, 0.5, 0.25, 0.75, 0.5, 0.25, 0.5, 0.5, 0.25, 0.5];
        let ci = paired_cluster_bootstrap_ci_95(&positive, 2000);
        assert!(
            ci.lower_pct > 25.0,
            "expected strictly positive CI, got {ci:?}"
        );
        assert!(ci.mean_delta_pct >= ci.lower_pct && ci.mean_delta_pct <= ci.upper_pct);

        let null = vec![0.25, -0.25, 0.25, -0.25, 0.0, 0.0];
        let ci_null = paired_cluster_bootstrap_ci_95(&null, 2000);
        assert!(
            ci_null.lower_pct <= 0.0 && ci_null.upper_pct >= 0.0,
            "got {ci_null:?}"
        );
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
    fn worktree_gate_enforces_checks_test_isolation_and_cleanup() {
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

        let check_cmd = if cfg!(windows) {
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
                r1.passed_gate,
                "candidate 1 unexpectedly rejected: {:?} (checks: {:?})",
                r1.rejected_reason, r1.checks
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
            let wt3 = WorktreeGuard::create(&repo, &head, 3).unwrap();
            fs::write(wt3.path().join("src/lib.txt"), "value=999\n").unwrap();
            let r3 = evaluate_worktree(3, wt3.path(), &[check_cmd], false, 30, &cancel).unwrap();
            assert!(!r3.passed_gate);
            assert!(r3
                .rejected_reason
                .as_deref()
                .unwrap()
                .starts_with("check_failed"));
        }

        // Empty-check diffs must NEVER be accepted as verified.
        {
            let wt4 = WorktreeGuard::create(&repo, &head, 4).unwrap();
            fs::write(wt4.path().join("src/lib.txt"), "value=2\n").unwrap();
            let r4 = evaluate_worktree(4, wt4.path(), &[], false, 30, &cancel).unwrap();
            assert!(!r4.passed_gate);
            assert_eq!(r4.rejected_reason.as_deref(), Some("no_checks_configured"));
        }

        let _ = fs::remove_dir_all(&repo);
    }
}
