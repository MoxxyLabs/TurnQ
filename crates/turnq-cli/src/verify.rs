//! Deterministic candidate gate (`cand_gate`) and symmetric `A/B + B/A` local
//! pairwise verifier for KERN / VELM workflows.
//!
//! Runs `k` isolated patch attempts inside temporary `git worktree` sandboxes,
//! rejects empty diffs, test-file modifications (unless explicitly allowed), and
//! failing toolchain checks, then ranks surviving unique patches in both `A/B`
//! and `B/A` presentation orders using the same local model weights to cancel
//! position bias.

use crate::coding_tools::truncate_output;
use crate::config::Config;
use crate::events::{OutputMode, TurnOutput};
use crate::provider::{Provider, Request, StreamDelta};
use crate::session::{Selection, Session, WorkMode};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CHECK_TIMEOUT_SECS: u64 = 180;
const MAX_PAIRWISE_DIFF_BYTES: usize = 12 * 1024;

#[derive(Clone, Debug)]
pub struct VerifyOptions {
    pub k: usize,
    pub checks: Vec<String>,
    pub allow_test_edits: bool,
    pub apply: bool,
    pub jsonl: bool,
    pub skill: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CheckOutcome {
    pub command: String,
    pub exit_code: Option<i32>,
    pub passed: bool,
    pub timed_out: bool,
    pub output: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CandidateReport {
    pub id: usize,
    pub passed_gate: bool,
    pub rejected_reason: Option<String>,
    pub changed_files: Vec<String>,
    pub changed_lines: usize,
    pub diff_sha256: String,
    pub duplicate_of: Option<usize>,
    pub checks: Vec<CheckOutcome>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub diff: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PairwiseMatch {
    pub left_id: usize,
    pub right_id: usize,
    pub forward: Option<Side>,
    pub reverse: Option<Side>,
    pub winner_id: Option<usize>,
    pub consistent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Side {
    A,
    B,
}

#[derive(Clone, Debug, Serialize)]
pub struct VerifyReport {
    pub k: usize,
    pub survivors: usize,
    pub unique_survivors: usize,
    pub winner_id: Option<usize>,
    pub applied: bool,
    pub scores: BTreeMap<usize, usize>,
    pub matches: Vec<PairwiseMatch>,
    pub candidates: Vec<CandidateReport>,
}

pub fn run(
    config: Arc<Config>,
    selection: &Selection<'_>,
    prompt: &str,
    options: &VerifyOptions,
    cancel: &AtomicBool,
) -> Result<VerifyReport, String> {
    if !(1..=8).contains(&options.k) {
        return Err("--k must be between 1 and 8.".into());
    }
    let repo_root = git_repo_root()?;
    let head = git_stdout(&repo_root, &["rev-parse", "HEAD"])?;
    let head = head.trim().to_owned();

    // Reuse one warm provider across all k attempts and pairwise judging passes.
    let mut judge_provider = Provider::for_backend(&selection.backend, &selection.profile.model);
    let mut candidates = Vec::with_capacity(options.k);
    let mut seen_hashes: BTreeMap<String, usize> = BTreeMap::new();

    for idx in 0..options.k {
        if cancel.load(Ordering::Relaxed) {
            return Err("Verification cancelled.".into());
        }
        let id = idx + 1;
        let worktree = WorktreeGuard::create(&repo_root, &head, id)?;

        // Prepare candidate profile with coding_tools enabled and per-candidate seed diversity.
        let mut cand_profile = selection.profile.clone();
        cand_profile.coding_tools = true;
        cand_profile.tools = true;
        if options.k > 1 {
            cand_profile.seed = Some(selection.profile.seed.unwrap_or(1000) + idx as u64);
            if cand_profile.temperature.is_none() {
                cand_profile.temperature = Some(0.4);
            }
        }
        let cand_selection = Selection {
            name: selection.name,
            profile: &cand_profile,
            backend: selection.backend.clone(),
            adapter: selection.adapter.clone(),
            manual_adapter: selection.manual_adapter,
        };

        let mut session = Session::worker(Provider::for_backend(
            &selection.backend,
            &selection.profile.model,
        ));
        session.agent_config = Some(Arc::clone(&config));
        session.workspace_root = Some(worktree.path().to_path_buf());
        session
            .enter_mode(WorkMode::Build, &cand_profile)
            .map_err(|e| format!("Cannot enter build mode for candidate {id}: {e}"))?;

        let mut sink = io::sink();
        let mut out = TurnOutput::new(&mut sink, OutputMode::Plain, id as u64);
        let gen_res = session.generate(
            &cand_selection,
            prompt,
            options.skill.as_deref(),
            cancel,
            &mut out,
        );
        if let Err(err) = gen_res {
            candidates.push(CandidateReport {
                id,
                passed_gate: false,
                rejected_reason: Some(format!("generation_failed: {}", err.message)),
                changed_files: Vec::new(),
                changed_lines: 0,
                diff_sha256: String::new(),
                duplicate_of: None,
                checks: Vec::new(),
                diff: String::new(),
            });
            continue;
        }

        let mut report = evaluate_worktree(
            id,
            worktree.path(),
            &options.checks,
            options.allow_test_edits,
            cancel,
        )?;
        if report.passed_gate {
            if let Some(&first_id) = seen_hashes.get(&report.diff_sha256) {
                report.duplicate_of = Some(first_id);
            } else {
                seen_hashes.insert(report.diff_sha256.clone(), id);
            }
        }
        candidates.push(report);
    }

    let survivors: Vec<&CandidateReport> = candidates.iter().filter(|c| c.passed_gate).collect();
    let unique: Vec<&CandidateReport> = survivors
        .iter()
        .copied()
        .filter(|c| c.duplicate_of.is_none())
        .collect();

    let (winner_id, scores, matches) = if unique.is_empty() {
        (None, BTreeMap::new(), Vec::new())
    } else if unique.len() == 1 {
        let mut scores = BTreeMap::new();
        scores.insert(unique[0].id, 0);
        (Some(unique[0].id), scores, Vec::new())
    } else {
        let mut pair_matches = Vec::new();
        for i in 0..unique.len() {
            for j in (i + 1)..unique.len() {
                let left = unique[i];
                let right = unique[j];
                let forward = judge_pair(
                    &mut judge_provider,
                    selection,
                    prompt,
                    &left.diff,
                    &right.diff,
                    cancel,
                )?;
                let reverse = judge_pair(
                    &mut judge_provider,
                    selection,
                    prompt,
                    &right.diff,
                    &left.diff,
                    cancel,
                )?;
                let (winner, consistent) =
                    resolve_symmetric_pair(left.id, right.id, forward, reverse);
                pair_matches.push(PairwiseMatch {
                    left_id: left.id,
                    right_id: right.id,
                    forward,
                    reverse,
                    winner_id: winner,
                    consistent,
                });
            }
        }
        let ids_and_sizes: Vec<(usize, usize)> =
            unique.iter().map(|c| (c.id, c.changed_lines)).collect();
        let (winner, scores) = score_pairwise_matrix(&ids_and_sizes, &pair_matches);
        (winner, scores, pair_matches)
    };

    let mut applied = false;
    if options.apply {
        if let Some(win_id) = winner_id {
            if let Some(winner) = candidates.iter().find(|c| c.id == win_id) {
                apply_diff_to_repo(&repo_root, &winner.diff)?;
                applied = true;
            }
        }
    }

    Ok(VerifyReport {
        k: options.k,
        survivors: survivors.len(),
        unique_survivors: unique.len(),
        winner_id,
        applied,
        scores,
        matches,
        candidates,
    })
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

pub fn evaluate_worktree(
    id: usize,
    worktree: &Path,
    checks: &[String],
    allow_test_edits: bool,
    cancel: &AtomicBool,
) -> Result<CandidateReport, String> {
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
    let diff_sha256 = format!("{:x}", Sha256::digest(diff.as_bytes()));

    if diff.trim().is_empty() || changed_files.is_empty() {
        return Ok(CandidateReport {
            id,
            passed_gate: false,
            rejected_reason: Some("empty_diff".into()),
            changed_files,
            changed_lines,
            diff_sha256,
            duplicate_of: None,
            checks: Vec::new(),
            diff,
        });
    }

    if !allow_test_edits {
        let edited_tests = touches_test_files(&changed_files);
        if !edited_tests.is_empty() {
            return Ok(CandidateReport {
                id,
                passed_gate: false,
                rejected_reason: Some(format!("test_files_modified: {}", edited_tests.join(", "))),
                changed_files,
                changed_lines,
                diff_sha256,
                duplicate_of: None,
                checks: Vec::new(),
                diff,
            });
        }
    }

    let mut check_outcomes = Vec::new();
    for cmd in checks {
        let outcome = run_gate_check(worktree, cmd, cancel)?;
        let passed = outcome.passed;
        check_outcomes.push(outcome);
        if !passed {
            return Ok(CandidateReport {
                id,
                passed_gate: false,
                rejected_reason: Some(format!("check_failed: {cmd}")),
                changed_files,
                changed_lines,
                diff_sha256,
                duplicate_of: None,
                checks: check_outcomes,
                diff,
            });
        }
    }

    Ok(CandidateReport {
        id,
        passed_gate: true,
        rejected_reason: None,
        changed_files,
        changed_lines,
        diff_sha256,
        duplicate_of: None,
        checks: check_outcomes,
        diff,
    })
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

    let deadline = Instant::now() + Duration::from_secs(CHECK_TIMEOUT_SECS);
    let mut timed_out = false;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Verification check cancelled.".into());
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
    let output = child.wait_with_output().ok();
    let combined = output
        .map(|o| {
            format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            )
        })
        .unwrap_or_default();
    let (bounded, _) = truncate_output(&combined, 4096);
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

fn judge_pair(
    provider: &mut Provider,
    selection: &Selection<'_>,
    task_prompt: &str,
    patch_a: &str,
    patch_b: &str,
    cancel: &AtomicBool,
) -> Result<Option<Side>, String> {
    let (a_view, _) = truncate_output(patch_a, MAX_PAIRWISE_DIFF_BYTES);
    let (b_view, _) = truncate_output(patch_b, MAX_PAIRWISE_DIFF_BYTES);
    let messages = vec![
        json!({
            "role": "system",
            "content": "You are a strict local software engineering patch verifier. Compare Patch A and Patch B solely on correctness, completeness, edge-case safety, and minimal surgical scope for the user's task. End your response with exactly one line: VERDICT: A or VERDICT: B."
        }),
        json!({
            "role": "user",
            "content": format!(
                "TASK:\n{task_prompt}\n\n=== PATCH A ===\n{a_view}\n\n=== PATCH B ===\n{b_view}\n\nCompare Patch A and Patch B briefly, then finish with either:\nVERDICT: A\nor\nVERDICT: B"
            )
        }),
    ];
    let mut reply = String::new();
    provider
        .generate(
            &selection.backend,
            &selection.profile.model,
            Request {
                turn_id: "verify-pairwise",
                messages: &messages,
                tools: &[],
                adapter: selection
                    .adapter
                    .as_ref()
                    .map(|a| (a.alias.as_str(), a.scale)),
                max_tokens: Some(256),
                temperature: Some(0.0),
                seed: Some(0),
                include_usage: false,
                include_reasoning: false,
            },
            cancel,
            |delta| {
                if let StreamDelta::Text(chunk) = delta {
                    reply.push_str(chunk);
                }
                Ok(())
            },
        )
        .map_err(|error| format!("Pairwise verifier failed: {}", error.message))?;
    Ok(parse_pairwise_verdict(&reply))
}

pub fn parse_pairwise_verdict(text: &str) -> Option<Side> {
    for line in text.lines().rev() {
        let trimmed = line.trim().trim_matches('*').trim_matches('`').trim();
        let upper = trimmed.to_ascii_uppercase();
        if let Some(rest) = upper.strip_prefix("VERDICT:") {
            let token = rest.trim().trim_end_matches('.');
            if token == "A" || token == "PATCH A" {
                return Some(Side::A);
            }
            if token == "B" || token == "PATCH B" {
                return Some(Side::B);
            }
        }
    }
    None
}

pub fn resolve_symmetric_pair(
    left_id: usize,
    right_id: usize,
    forward: Option<Side>,
    reverse: Option<Side>,
) -> (Option<usize>, bool) {
    match (forward, reverse) {
        (Some(Side::A), Some(Side::B)) => (Some(left_id), true),
        (Some(Side::B), Some(Side::A)) => (Some(right_id), true),
        _ => (None, false),
    }
}

pub fn score_pairwise_matrix(
    candidates: &[(usize, usize)],
    matches: &[PairwiseMatch],
) -> (Option<usize>, BTreeMap<usize, usize>) {
    let mut scores: BTreeMap<usize, usize> = candidates.iter().map(|&(id, _)| (id, 0)).collect();
    for m in matches {
        if let Some(winner) = m.winner_id {
            *scores.entry(winner).or_insert(0) += 2;
        } else {
            // Position-bias flip or unparsed output -> cancel bias with symmetric tie.
            *scores.entry(m.left_id).or_insert(0) += 1;
            *scores.entry(m.right_id).or_insert(0) += 1;
        }
    }
    let sizes: BTreeMap<usize, usize> = candidates.iter().copied().collect();
    let winner = scores
        .iter()
        .max_by(|(id_a, score_a), (id_b, score_b)| {
            score_a
                .cmp(score_b)
                .then_with(|| {
                    let size_a = sizes.get(id_a).copied().unwrap_or(usize::MAX);
                    let size_b = sizes.get(id_b).copied().unwrap_or(usize::MAX);
                    // Prefer smaller surgical diff on score ties.
                    size_b.cmp(&size_a)
                })
                .then_with(|| id_b.cmp(id_a))
        })
        .map(|(&id, _)| id);
    (winner, scores)
}

pub fn render_summary(report: &VerifyReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "TurnQ verify: k={} · cand_gate survivors={}/{} ({} unique)\n",
        report.k, report.survivors, report.k, report.unique_survivors
    ));
    for cand in &report.candidates {
        let status = if !cand.passed_gate {
            format!(
                "REJECTED ({})",
                cand.rejected_reason.as_deref().unwrap_or("gate")
            )
        } else if let Some(dup) = cand.duplicate_of {
            format!("PASS (duplicate of #{dup})")
        } else if let Some(score) = report.scores.get(&cand.id) {
            format!(
                "PASS (pairwise score={score}, {} lines)",
                cand.changed_lines
            )
        } else {
            format!("PASS ({} lines)", cand.changed_lines)
        };
        out.push_str(&format!("  candidate #{}: {status}\n", cand.id));
    }
    if !report.matches.is_empty() {
        let consistent = report.matches.iter().filter(|m| m.consistent).count();
        out.push_str(&format!(
            "Pairwise A/B + B/A consistency: {consistent}/{}\n",
            report.matches.len()
        ));
    }
    match report.winner_id {
        Some(id) => {
            out.push_str(&format!(
                "Selected winner: candidate #{id}{}\n",
                if report.applied {
                    " (applied to working tree)"
                } else {
                    " (dry run; pass --apply to apply)"
                }
            ));
            if let Some(winner) = report.candidates.iter().find(|c| c.id == id) {
                out.push_str("\n");
                out.push_str(&winner.diff);
                if !winner.diff.ends_with('\n') {
                    out.push('\n');
                }
            }
        }
        None => {
            out.push_str("No candidate passed cand_gate.\n");
        }
    }
    out
}

fn git_repo_root() -> Result<PathBuf, String> {
    let out = git_stdout(Path::new("."), &["rev-parse", "--show-toplevel"])?;
    Ok(PathBuf::from(out.trim()))
}

fn git_stdout(dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .map_err(|error| format!("Cannot run git {:?}: {error}.", args))?;
    if !output.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn apply_diff_to_repo(repo_root: &Path, diff: &str) -> Result<(), String> {
    let mut rand = [0u8; 8];
    getrandom::fill(&mut rand).map_err(|_| "Cannot generate patch temp filename.")?;
    let patch_path = std::env::temp_dir().join(format!(
        "turnq-verify-winner-{:016x}.patch",
        u64::from_ne_bytes(rand)
    ));
    fs::write(&patch_path, diff.as_bytes())
        .map_err(|error| format!("Cannot write temporary winner patch: {error}."))?;
    let check = Command::new("git")
        .current_dir(repo_root)
        .args(["apply", "--check"])
        .arg(&patch_path)
        .output()
        .map_err(|error| format!("Cannot check winner patch: {error}."))?;
    if !check.status.success() {
        let _ = fs::remove_file(&patch_path);
        return Err(format!(
            "Winner patch does not apply cleanly to current working tree: {}",
            String::from_utf8_lossy(&check.stderr).trim()
        ));
    }
    let apply = Command::new("git")
        .current_dir(repo_root)
        .arg("apply")
        .arg(&patch_path)
        .output()
        .map_err(|error| format!("Cannot apply winner patch: {error}."))?;
    let _ = fs::remove_file(&patch_path);
    if !apply.status.success() {
        return Err(format!(
            "git apply failed: {}",
            String::from_utf8_lossy(&apply.stderr).trim()
        ));
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_test_files_across_languages() {
        let files = vec![
            "src/router.ts".to_owned(),
            "src/router.test.ts".to_owned(),
            "tests/integration.rs".to_owned(),
            "pkg/auth_test.go".to_owned(),
            "app/__tests__/page.tsx".to_owned(),
            "lib/test_parser.py".to_owned(),
            "lib/parser.py".to_owned(),
        ];
        let touched = touches_test_files(&files);
        assert_eq!(
            touched,
            vec![
                "src/router.test.ts",
                "tests/integration.rs",
                "pkg/auth_test.go",
                "app/__tests__/page.tsx",
                "lib/test_parser.py",
            ]
        );
    }

    #[test]
    fn parses_verdicts_and_cancels_position_bias() {
        assert_eq!(
            parse_pairwise_verdict("Patch A fixes the root cause.\nVERDICT: A"),
            Some(Side::A)
        );
        assert_eq!(
            parse_pairwise_verdict("Reasoning...\n`VERDICT: B`"),
            Some(Side::B)
        );
        assert_eq!(parse_pairwise_verdict("Unclear"), None);

        // Unanimous win for candidate 1 (A in 1v2, B in 2v1)
        assert_eq!(
            resolve_symmetric_pair(1, 2, Some(Side::A), Some(Side::B)),
            (Some(1), true)
        );
        // Position bias (always picks A) -> tie!
        assert_eq!(
            resolve_symmetric_pair(1, 2, Some(Side::A), Some(Side::A)),
            (None, false)
        );

        let matches = vec![
            PairwiseMatch {
                left_id: 1,
                right_id: 2,
                forward: Some(Side::A),
                reverse: Some(Side::B),
                winner_id: Some(1),
                consistent: true,
            },
            PairwiseMatch {
                left_id: 1,
                right_id: 3,
                forward: Some(Side::A),
                reverse: Some(Side::A),
                winner_id: None,
                consistent: false,
            },
            PairwiseMatch {
                left_id: 2,
                right_id: 3,
                forward: Some(Side::B),
                reverse: Some(Side::A),
                winner_id: Some(3),
                consistent: true,
            },
        ];
        // Both #1 and #3 have score 3 (one unanimous win + one bias-cancelled tie);
        // #3 has a smaller surgical diff (4 lines vs 12 lines), so #3 wins tiebreak.
        let (winner, scores) = score_pairwise_matrix(&[(1, 12), (2, 8), (3, 4)], &matches);
        assert_eq!(scores[&1], 3);
        assert_eq!(scores[&2], 0);
        assert_eq!(scores[&3], 3);
        assert_eq!(winner, Some(3));
    }

    #[test]
    fn cand_gate_evaluates_worktree_and_rejects_test_edits_and_failing_checks() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let repo = std::env::temp_dir().join(format!(
            "turnq-verify-repo-{:016x}",
            u64::from_ne_bytes(rand)
        ));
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

        // Candidate 1: clean source fix passes check
        let wt1_path;
        {
            let wt1 = WorktreeGuard::create(&repo, &head, 1).unwrap();
            wt1_path = wt1.path().to_path_buf();
            fs::write(wt1.path().join("src/lib.txt"), "value=2\n").unwrap();
            let r1 =
                evaluate_worktree(1, wt1.path(), &[check_cmd.clone()], false, &cancel).unwrap();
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

        // Candidate 2: edits test file -> deterministically rejected
        {
            let wt2 = WorktreeGuard::create(&repo, &head, 2).unwrap();
            fs::write(wt2.path().join("src/lib.txt"), "value=2\n").unwrap();
            fs::write(wt2.path().join("tests/check.txt"), "expect=1\n").unwrap();
            let r2 = evaluate_worktree(2, wt2.path(), &[], false, &cancel).unwrap();
            assert!(!r2.passed_gate);
            assert!(r2
                .rejected_reason
                .as_deref()
                .unwrap()
                .starts_with("test_files_modified"));
        }

        // Candidate 3: fails toolchain check -> rejected
        {
            let wt3 = WorktreeGuard::create(&repo, &head, 3).unwrap();
            fs::write(wt3.path().join("src/lib.txt"), "value=999\n").unwrap();
            let r3 = evaluate_worktree(3, wt3.path(), &[check_cmd], false, &cancel).unwrap();
            assert!(!r3.passed_gate);
            assert!(r3
                .rejected_reason
                .as_deref()
                .unwrap()
                .starts_with("check_failed"));
        }

        let _ = fs::remove_dir_all(&repo);
    }
}
