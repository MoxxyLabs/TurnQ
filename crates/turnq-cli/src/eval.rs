//! Native Rust benchmark evaluation framework (`turnq eval`).
//!
//! Runs a JSONL or JSON task suite through TurnQ's isolated git worktree +
//! `cand_gate` + symmetric `A/B + B/A` verifier (`verify::run`), computes exact
//! Wilson 95% confidence intervals, paired discordant win/loss counts, exact
//! two-sided McNemar p-values against a baseline report, and optionally exports
//! clean, verified passing trajectories (`<= max_trace_chars`) for `turnq foundry`.

use crate::config::Config;
use crate::session::Selection;
use crate::verify::{self, VerifyOptions, VerifyReport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_TRACE_CHARS: usize = 48_000;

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
    pub k: usize,
    pub extra_checks: Vec<String>,
    pub allow_test_edits: bool,
    pub jsonl: bool,
    pub skill: Option<String>,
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
            k: 1,
            extra_checks: Vec::new(),
            allow_test_edits: false,
            jsonl: false,
            skill: None,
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
pub struct EvalTaskOutcome {
    pub id: String,
    pub passed: bool,
    pub survivors: usize,
    pub unique_survivors: usize,
    pub winner_id: Option<usize>,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub winning_diff: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct WilsonCi {
    pub lower_pct: f64,
    pub upper_pct: f64,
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
    pub profile: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    pub k: usize,
    pub total: usize,
    pub passed: usize,
    pub pass_rate_pct: f64,
    pub wilson_ci_95: WilsonCi,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_vs_baseline: Option<PairedComparison>,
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
    // Compute sum_{i=0..=k} C(n, i) * 2^(-n) in log-space for numerical stability.
    let mut one_sided = 0.0_f64;
    let log2_n = (n as f64) * std::f64::consts::LN_2;
    let mut log_binom = 0.0_f64; // ln(C(n, 0)) = 0
    for i in 0..=k {
        if i > 0 {
            log_binom += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        one_sided += (log_binom - log2_n).exp();
    }
    (2.0 * one_sided).min(1.0)
}

/// Compare candidate report against a baseline report strictly on shared task IDs.
pub fn compare_reports(baseline: &EvalReport, candidate: &EvalReport) -> PairedComparison {
    let base_map: BTreeMap<&str, bool> = baseline
        .tasks
        .iter()
        .map(|t| (t.id.as_str(), t.passed))
        .collect();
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
    PairedComparison {
        shared_tasks: shared,
        baseline_passed: base_pass,
        candidate_passed: cand_pass,
        wins,
        losses,
        net_delta: wins as i64 - losses as i64,
        mcnemar_p_two_sided: (exact_mcnemar_two_sided(wins, losses) * 10_000.0).round() / 10_000.0,
    }
}

/// Enforce optional promotion / CI gate thresholds on a completed report.
pub fn check_gates(
    report: &EvalReport,
    min_net: Option<i64>,
    no_regressions: bool,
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
    Ok(())
}

/// Export verified passing task outcomes into MLX/TRL-ready chat JSONL (`traces.jsonl`).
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
        let user_prompt = t.prompt.as_deref().unwrap_or("").trim();
        if user_prompt.is_empty() {
            continue;
        }
        let assistant_reply = format!("```diff\n{}\n```", t.winning_diff.trim());
        if user_prompt.len() + assistant_reply.len() > max_trace_chars {
            continue;
        }
        let record = serde_json::json!({
            "id": t.id,
            "verified": true,
            "source": "turnq-eval",
            "model": report.model,
            "messages": [
                {"role": "system", "content": "You are KERN, an on-device software engineering agent. Produce minimal, test-verified patches."},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply}
            ]
        });
        serde_json::to_writer(&mut file, &record)
            .map_err(|e| format!("Cannot serialize trace {}: {e}.", t.id))?;
        file.write_all(b"\n")
            .map_err(|e| format!("Cannot write trace {}: {e}.", t.id))?;
        exported += 1;
    }
    Ok(exported)
}

pub fn load_report(path: &Path) -> Result<EvalReport, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Cannot read eval report {}: {e}.", path.display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid eval report JSON in {}: {e}.", path.display()))
}

pub fn run(
    config: Arc<Config>,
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

    let mut outcomes = Vec::with_capacity(tasks.len());
    for task in &tasks {
        if cancel.load(Ordering::Relaxed) {
            return Err("Evaluation cancelled.".into());
        }
        let started = Instant::now();
        let mut checks = task.checks.clone();
        checks.extend(options.extra_checks.iter().cloned());
        let vopts = VerifyOptions {
            k: options.k,
            checks,
            allow_test_edits: options.allow_test_edits || task.allow_test_edits,
            apply: false,
            jsonl: false,
            skill: options.skill.clone(),
        };
        let outcome = match verify::run(config.clone(), selection, &task.prompt, &vopts, cancel) {
            Ok(report) => outcome_from_verify(task, &report, started.elapsed().as_millis() as u64),
            Err(err) => EvalTaskOutcome {
                id: task.id.clone(),
                passed: false,
                survivors: 0,
                unique_survivors: 0,
                winner_id: None,
                elapsed_ms: started.elapsed().as_millis() as u64,
                error: Some(err),
                winning_diff: String::new(),
                prompt: Some(task.prompt.clone()),
            },
        };
        if options.jsonl {
            let mut out = std::io::stdout().lock();
            let _ = serde_json::to_writer(&mut out, &outcome);
            let _ = out.write_all(b"\n");
        }
        outcomes.push(outcome);
    }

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

    let mut report = EvalReport {
        schema_version: 1,
        timestamp_unix,
        suite: options.suite_path.display().to_string(),
        profile: selection.name.to_owned(),
        model: selection.profile.model.clone(),
        adapter: selection.adapter.as_ref().map(|a| a.alias.clone()),
        k: options.k,
        total,
        passed,
        pass_rate_pct,
        wilson_ci_95: wilson_ci_95(passed, total),
        paired_vs_baseline: None,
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

    if let Some(trace_path) = &options.export_traces_path {
        let _ = export_verified_traces(&report, trace_path, options.max_trace_chars)?;
    }

    Ok(report)
}

fn outcome_from_verify(task: &EvalTask, report: &VerifyReport, elapsed_ms: u64) -> EvalTaskOutcome {
    let winning_diff = report
        .winner_id
        .and_then(|wid| report.candidates.iter().find(|c| c.id == wid))
        .map(|c| c.diff.clone())
        .unwrap_or_default();
    EvalTaskOutcome {
        id: task.id.clone(),
        passed: report.winner_id.is_some(),
        survivors: report.survivors,
        unique_survivors: report.unique_survivors,
        winner_id: report.winner_id,
        elapsed_ms,
        error: None,
        winning_diff,
        prompt: Some(task.prompt.clone()),
    }
}

pub fn render_summary(report: &EvalReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "TurnQ eval: {}/{} passed ({:.1}%, 95% Wilson CI [{:.1}%, {:.1}%]) · k={} · model={}\n",
        report.passed,
        report.total,
        report.pass_rate_pct,
        report.wilson_ci_95.lower_pct,
        report.wilson_ci_95.upper_pct,
        report.k,
        report.model
    ));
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
                winner_id: ok.then_some(1),
                elapsed_ms: 100,
                error: None,
                winning_diff: (*diff).to_owned(),
                prompt: Some(format!("Fix issue {id}")),
            })
            .collect();
        let passed = tasks.iter().filter(|t| t.passed).count();
        let total = tasks.len();
        EvalReport {
            schema_version: 1,
            timestamp_unix: 1,
            suite: "suite.jsonl".into(),
            profile: "test".into(),
            model: "kern-27b".into(),
            adapter: None,
            k: 1,
            total,
            passed,
            pass_rate_pct: (passed as f64 / total.max(1) as f64) * 100.0,
            wilson_ci_95: wilson_ci_95(passed, total),
            paired_vs_baseline: None,
            tasks,
        }
    }

    #[test]
    fn wilson_ci_matches_known_kern_swe_ml_interval() {
        // 29/43 = 67.4%, 95% Wilson CI = [52.5%, 79.5%]
        let ci = wilson_ci_95(29, 43);
        assert!((ci.lower_pct - 52.5).abs() <= 0.2, "got {:?}", ci);
        assert!((ci.upper_pct - 79.5).abs() <= 0.2, "got {:?}", ci);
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
        let cmp = compare_reports(&base, &cand);
        assert_eq!(cmp.shared_tasks, 4);
        assert_eq!(cmp.wins, 2);
        assert_eq!(cmp.losses, 0);
        assert_eq!(cmp.net_delta, 2);
        assert!((cmp.mcnemar_p_two_sided - 0.5).abs() < 0.01);
        cand.paired_vs_baseline = Some(cmp);
        assert!(check_gates(&cand, Some(2), true).is_ok());
        assert!(check_gates(&cand, Some(3), false).is_err());

        // Regression fails --no-regressions
        let mut reg = fake_report(&[
            ("t1", false, ""),
            ("t2", true, "d"),
            ("t3", true, "d"),
            ("t4", false, ""),
        ]);
        reg.paired_vs_baseline = Some(compare_reports(&base, &reg));
        assert!(check_gates(&reg, None, true).is_err());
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
        assert!(!body.contains("fail_case"));
        assert!(!body.contains("pass_too_long"));
        let _ = fs::remove_file(&tmp);
    }
}
