//! Multi-candidate execution (`turnq run --candidates N` / `turnq goal --candidates N`)
//! with isolated `git worktree` sandboxes and Zero-Leak Verifier v2 selection.
//!
//! Pipeline (matches `P1.M21` Verifier v2, 29/41 = 70.7% offline SWE-ML 41):
//!   Stage 1: Split unified diff into (src, repo_test, scratch/artifact).
//!            Hard-reject zero-src candidates unless all candidates have zero src edits.
//!            Render sanitized src-first diffs (strips scratch/repro/lockfiles/build artifacts).
//!   Stage 2: Existing-test / verify-command gate filter (keep passing candidates if >= 1 passes).
//!   Stage 3: Normalized src-only consensus clustering; short-circuit with 0 judge calls on a
//!            single surviving cluster or strict-majority cluster (count >= 2 and > runner-up).
//!   Stage 4: Swap-symmetric pairwise LLM tournament on surviving distinct src clusters
//!            at 4,096 max output tokens / 256 reasoning budget, temperature 0.0, seed 42,
//!            with deterministic tie-break (score, consensus, clean_stop, has_test, -src_chars, -idx).

use crate::config::Profile;
use crate::events::{terminal_text, OutputMode, TurnOutput};
use crate::goal::{self, GoalConfig, GoalStatus};
use crate::provider::Backend;
use crate::session::{Selection, Session};
use crate::CliError;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub(crate) const MIN_CANDIDATES: usize = 1;
pub(crate) const MAX_CANDIDATES: usize = 8;
pub(crate) const JUDGE_OUTPUT_TOKENS: u32 = 4_096;
pub(crate) const JUDGE_REASONING_TOKENS: i64 = 256;
pub(crate) const DEFAULT_MAX_PATCH_CHARS: usize = 6_500;
pub(crate) const DEFAULT_SRC_MIN_RESERVE_CHARS: usize = 4_500;
const CANDIDATE_DIVERSE_TEMPERATURE: f64 = 0.6;
const DEFAULT_BASE_SEED: u64 = 1_001;
const DEFAULT_GATE_CHECK_TIMEOUT_SECS: u64 = 180;

pub(crate) struct CandidatesConfig {
    pub count: usize,
    pub goal_cfg: Option<GoalConfig>,
    pub verify_commands: Vec<String>,
    pub no_auto_check: bool,
    pub max_minutes: Option<u64>,
    pub yolo: bool,
    pub jsonl: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedDiff {
    pub src_files: Vec<(String, String)>,
    pub test_files: Vec<(String, String)>,
    pub scratch_files: Vec<(String, String)>,
    pub src_sig: Vec<String>,
    pub src_chars: usize,
    pub test_chars: usize,
    pub scratch_chars: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JudgeWinner {
    A,
    B,
    Tie,
}

impl JudgeWinner {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::Tie => "TIE",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CandidateInput {
    pub index: usize,
    pub raw_patch: String,
    pub clean_stop: bool,
    pub gate_ok: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct JudgeCallLog {
    pub pair: (usize, usize),
    pub order: &'static str,
    pub winner: JudgeWinner,
    pub finish_reason: String,
    pub answered: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct SelectionOutcome {
    pub winner_index: usize,
    pub mode: &'static str,
    pub judge_calls: usize,
    pub potential_judge_calls: usize,
    pub judge_missing_winners: usize,
    pub judge_finish_reasons: BTreeMap<String, usize>,
    pub judge_logs: Vec<JudgeCallLog>,
    pub distinct_src_clusters: usize,
    pub gated_src_clusters: usize,
    pub zero_src_dropped: usize,
    pub cluster_sizes: Vec<usize>,
    pub chosen_clean_stop: bool,
    pub chosen_has_test: bool,
    pub chosen_consensus_votes: usize,
}

#[derive(Clone, Debug)]
struct CandidateEval {
    index: usize,
    raw_patch: String,
    parsed: ParsedDiff,
    has_src: bool,
    has_test: bool,
    clean_stop: bool,
    gate_ok: bool,
    src_chars: usize,
    sanitized_diff: String,
}

#[derive(Clone, Debug)]
struct CandidateCluster {
    rep: CandidateEval,
    count: usize,
    clean_stop: bool,
    has_test: bool,
    gate_ok: bool,
    min_src_chars: usize,
    min_index: usize,
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn is_scratch_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('/').collect();
    if let Some(last) = segments.last().copied() {
        if matches!(
            last,
            "package-lock.json"
                | "yarn.lock"
                | "pnpm-lock.yaml"
                | "bun.lock"
                | "bun.lockb"
                | "karma.conf.nosandbox.js"
                | "karma.conf.nosandbox.cjs"
        ) {
            return true;
        }
    }
    for (idx, seg) in segments.iter().enumerate() {
        let is_dir = idx + 1 < segments.len();
        if is_dir
            && matches!(
                *seg,
                "dist" | "build" | ".next" | "coverage" | "node_modules"
            )
        {
            return true;
        }
        let stem = seg.split('.').next().unwrap_or(seg);
        if matches!(stem, "scratch" | "tmp_repro")
            || *seg == ".tmprepro"
            || seg.starts_with(".tmprepro.")
            || stem.starts_with("repro")
            || stem.starts_with("debug")
            || stem.starts_with("check_")
            || stem.starts_with("verify_")
            || stem.starts_with("test_repro")
        {
            return true;
        }
    }
    false
}

fn is_repo_test_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('/').collect();
    for (idx, seg) in segments.iter().enumerate() {
        let is_dir = idx + 1 < segments.len();
        if is_dir
            && matches!(
                *seg,
                "__tests__" | "test" | "tests" | "spec" | "specs" | "e2e" | "fixture" | "fixtures"
            )
        {
            return true;
        }
    }
    if lower.ends_with(".snap") {
        return true;
    }
    if let Some(file_name) = segments.last().copied() {
        let parts: Vec<&str> = file_name.split('.').collect();
        if parts.len() >= 3 {
            let ext = parts[parts.len() - 1];
            let marker = parts[parts.len() - 2];
            if matches!(marker, "test" | "spec")
                && !ext.is_empty()
                && ext.bytes().all(|b| b.is_ascii_alphanumeric())
            {
                return true;
            }
        }
    }
    false
}

fn parse_diff_git_path(line: &str) -> String {
    let rest = line.strip_prefix("diff --git ").unwrap_or(line);
    if let Some((_, right)) = rest.split_once(" b/") {
        return right.trim().trim_matches('"').to_owned();
    }
    line.to_owned()
}

pub(crate) fn split_unified_diff(patch: &str) -> ParsedDiff {
    let mut files: Vec<(String, String)> = Vec::new();
    let mut cur_path: Option<String> = None;
    let mut cur_lines: Vec<&str> = Vec::new();

    for ln in patch.lines() {
        if ln.starts_with("diff --git ") {
            if let Some(prev_path) = cur_path.take() {
                files.push((prev_path, cur_lines.join("\n")));
            }
            cur_path = Some(parse_diff_git_path(ln));
            cur_lines.clear();
            cur_lines.push(ln);
        } else if cur_path.is_some() {
            cur_lines.push(ln);
        }
    }
    if let Some(prev_path) = cur_path {
        files.push((prev_path, cur_lines.join("\n")));
    }

    let mut src_files = Vec::new();
    let mut test_files = Vec::new();
    let mut scratch_files = Vec::new();

    for (path, text) in files {
        if is_scratch_path(&path) {
            scratch_files.push((path, text));
        } else if is_repo_test_path(&path) {
            test_files.push((path, text));
        } else {
            src_files.push((path, text));
        }
    }

    let src_sig = normalize_src_signature(&src_files);
    let src_chars = src_files.iter().map(|(_, t)| t.len()).sum();
    let test_chars = test_files.iter().map(|(_, t)| t.len()).sum();
    let scratch_chars = scratch_files.iter().map(|(_, t)| t.len()).sum();

    ParsedDiff {
        src_files,
        test_files,
        scratch_files,
        src_sig,
        src_chars,
        test_chars,
        scratch_chars,
    }
}

pub(crate) fn normalize_src_signature(src_files: &[(String, String)]) -> Vec<String> {
    let mut sorted: Vec<(&str, &str)> = src_files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));

    let mut sig = Vec::new();
    for (path, text) in sorted {
        let mut file_lines = Vec::new();
        for ln in text.lines() {
            if ln.starts_with("diff --git")
                || ln.starts_with("index ")
                || ln.starts_with("+++")
                || ln.starts_with("---")
                || ln.starts_with("@@")
                || ln.starts_with("new file")
                || ln.starts_with("deleted file")
                || ln.starts_with("similarity")
                || ln.starts_with("rename ")
                || ln.starts_with("Binary files")
            {
                continue;
            }
            if let Some(first) = ln.chars().next() {
                if first == '+' || first == '-' {
                    let body = ln[1..].trim();
                    if body.is_empty()
                        || body.starts_with("//")
                        || body.starts_with("/*")
                        || body.starts_with('*')
                    {
                        continue;
                    }
                    let collapsed: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
                    let mut entry = String::with_capacity(1 + collapsed.len());
                    entry.push(first);
                    entry.push_str(&collapsed);
                    file_lines.push(entry);
                }
            }
        }
        if !file_lines.is_empty() {
            sig.push(format!("FILE:{path}"));
            sig.extend(file_lines);
        }
    }
    sig
}

pub(crate) fn render_sanitized_diff(
    parsed: &ParsedDiff,
    max_chars: usize,
    src_min_reserve: usize,
) -> String {
    let src_block = parsed
        .src_files
        .iter()
        .map(|(_, t)| t.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let src_block = src_block.trim();
    let test_block = parsed
        .test_files
        .iter()
        .map(|(_, t)| t.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let test_block = test_block.trim();

    if src_block.is_empty() && test_block.is_empty() {
        return "(no production or repo-test diff; scratch/empty only)".to_owned();
    }

    let mut parts: Vec<String> = Vec::new();
    let mut remaining = max_chars;

    if !src_block.is_empty() {
        let src_budget = if test_block.is_empty() {
            remaining
        } else {
            let reserve = src_min_reserve.min(remaining);
            let test_want = test_block
                .len()
                .saturating_add(40)
                .min(remaining.saturating_sub(reserve));
            reserve.max(remaining.saturating_sub(test_want))
        };
        if src_block.len() <= src_budget {
            parts.push(src_block.to_owned());
            remaining = remaining.saturating_sub(src_block.len());
        } else {
            let end = floor_char_boundary(src_block, src_budget);
            let truncated = format!("{}\n... [src diff truncated]", &src_block[..end]);
            let len = truncated.len();
            parts.push(truncated);
            remaining = max_chars.saturating_sub(len);
        }
    }

    if !test_block.is_empty() && remaining > 120 {
        let header = "\n# --- Repo Test Changes ---\n";
        let test_budget = remaining.saturating_sub(header.len());
        if test_block.len() <= test_budget {
            parts.push(format!("{header}{test_block}"));
        } else {
            let end = floor_char_boundary(test_block, test_budget);
            parts.push(format!(
                "{header}{}\n... [test diff truncated]",
                &test_block[..end]
            ));
        }
    } else if !test_block.is_empty() {
        let names = parsed
            .test_files
            .iter()
            .take(6)
            .map(|(p, _)| p.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!("\n# [Repo tests also updated: {names}]"));
    }

    if !parsed.scratch_files.is_empty() {
        let names = parsed
            .scratch_files
            .iter()
            .take(6)
            .map(|(p, _)| p.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!(
            "\n# [Sanitizer stripped {} scratch/artifact file(s): {names}]",
            parsed.scratch_files.len()
        ));
    }

    parts.join("\n")
}

pub(crate) fn parse_judge_winner(text: &str) -> JudgeWinner {
    let upper = text.to_ascii_uppercase();
    let bytes = upper.as_bytes();
    let needle = b"WINNER";
    let mut last = JudgeWinner::Tie;
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if prev_ok {
                let mut j = i + needle.len();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() {
                        let ch = bytes[j];
                        let next_ok = j + 1 >= bytes.len() || !bytes[j + 1].is_ascii_alphanumeric();
                        if next_ok {
                            if ch == b'A' {
                                last = JudgeWinner::A;
                            } else if ch == b'B' {
                                last = JudgeWinner::B;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
    last
}

fn build_judge_messages(
    problem: &str,
    cand_a: &CandidateCluster,
    cand_b: &CandidateCluster,
) -> (String, String) {
    let sys_msg = concat!(
        "You are a principal software engineer comparing two candidate git patches (A and B) ",
        "for the same task. Prefer the patch that cleanly fixes the exact root cause in ",
        "production source code, handles edge cases, preserves existing behavior, and includes ",
        "clean targeted tests. Scratch/debug artifacts have already been stripped from the diff view. ",
        "Use execution telemetry (consensus votes, clean completion vs mid-run abort/timeout, ",
        "existing-test gate status) as tie-breaking context, while prioritizing actual code correctness. ",
        "End your final line with exactly WINNER: A or WINNER: B."
    )
    .to_owned();

    let fmt_meta = |c: &CandidateCluster| {
        format!(
            "consensus_votes={}, clean_finish_stop={}, repo_tests_updated={}, cand_gate_pass={}, src_files={}, scratch_stripped={}",
            c.count,
            c.clean_stop,
            c.has_test,
            c.gate_ok,
            c.rep.parsed.src_files.len(),
            c.rep.parsed.scratch_files.len(),
        )
    };

    let prob_end = floor_char_boundary(problem, 3_500);
    let user_msg = format!(
        "## Task\n{}\n\n## Candidate A ({})\n```diff\n{}\n```\n\n## Candidate B ({})\n```diff\n{}\n```\n\nCompare A and B concisely on root-cause correctness and edge cases, then end with WINNER: A or WINNER: B.",
        &problem[..prob_end],
        fmt_meta(cand_a),
        cand_a.rep.sanitized_diff,
        fmt_meta(cand_b),
        cand_b.rep.sanitized_diff,
    );
    (sys_msg, user_msg)
}

/// Pure, zero-leak 4-stage Verifier v2 candidate selection.
pub(crate) fn select_candidate<F>(
    inputs: &[CandidateInput],
    problem: &str,
    max_patch_chars: usize,
    mut judge_fn: Option<F>,
) -> SelectionOutcome
where
    F: FnMut(&str, &str) -> (JudgeWinner, String),
{
    assert!(
        !inputs.is_empty(),
        "select_candidate requires >= 1 candidate"
    );

    let cands: Vec<CandidateEval> = inputs
        .iter()
        .map(|inp| {
            let trimmed = inp.raw_patch.trim().to_owned();
            let parsed = split_unified_diff(&trimmed);
            let has_src = !parsed.src_sig.is_empty();
            let has_test = !parsed.test_files.is_empty();
            let src_chars = parsed.src_chars;
            let sanitized_diff =
                render_sanitized_diff(&parsed, max_patch_chars, DEFAULT_SRC_MIN_RESERVE_CHARS);
            CandidateEval {
                index: inp.index,
                raw_patch: trimmed,
                parsed,
                has_src,
                has_test,
                clean_stop: inp.clean_stop,
                gate_ok: inp.gate_ok,
                src_chars,
                sanitized_diff,
            }
        })
        .collect();

    // Stage 1: Hard-reject zero-src candidates unless all candidates have zero src edits.
    let src_pool: Vec<CandidateEval> = cands.iter().filter(|c| c.has_src).cloned().collect();
    let zero_src_dropped = cands.len().saturating_sub(src_pool.len());
    if src_pool.is_empty() {
        let chosen = cands
            .iter()
            .find(|c| !c.raw_patch.is_empty())
            .unwrap_or(&cands[0]);
        return SelectionOutcome {
            winner_index: chosen.index,
            mode: "all_zero_src",
            judge_calls: 0,
            potential_judge_calls: 0,
            judge_missing_winners: 0,
            judge_finish_reasons: BTreeMap::new(),
            judge_logs: Vec::new(),
            distinct_src_clusters: 0,
            gated_src_clusters: 0,
            zero_src_dropped,
            cluster_sizes: Vec::new(),
            chosen_clean_stop: chosen.clean_stop,
            chosen_has_test: chosen.has_test,
            chosen_consensus_votes: 0,
        };
    }

    // Stage 2: Gate filter (keep passing candidates if >= 1 passes).
    let gated_pool: Vec<CandidateEval> = src_pool.iter().filter(|c| c.gate_ok).cloned().collect();
    let used_gate = !gated_pool.is_empty();
    let active_cands = if used_gate { gated_pool } else { src_pool };

    // Stage 3: Normalized src-only consensus clustering.
    let mut grouped: BTreeMap<Vec<String>, Vec<CandidateEval>> = BTreeMap::new();
    for cand in active_cands {
        grouped
            .entry(cand.parsed.src_sig.clone())
            .or_default()
            .push(cand);
    }

    let rep_rank = |c: &CandidateEval| {
        (
            usize::from(c.clean_stop),
            usize::from(c.has_test),
            std::cmp::Reverse(c.src_chars),
            std::cmp::Reverse(c.index),
        )
    };

    let mut clusters: Vec<CandidateCluster> = grouped
        .into_values()
        .map(|members| {
            let rep = members
                .iter()
                .max_by_key(|m| rep_rank(m))
                .expect("non-empty cluster")
                .clone();
            let count = members.len();
            let clean_stop = members.iter().any(|m| m.clean_stop);
            let has_test = members.iter().any(|m| m.has_test);
            let gate_ok = members.iter().any(|m| m.gate_ok);
            let min_src_chars = members.iter().map(|m| m.src_chars).min().unwrap_or(0);
            let min_index = members.iter().map(|m| m.index).min().unwrap_or(0);
            CandidateCluster {
                rep,
                count,
                clean_stop,
                has_test,
                gate_ok,
                min_src_chars,
                min_index,
            }
        })
        .collect();

    clusters.sort_by(|a, b| {
        let ka = (
            a.count,
            usize::from(a.clean_stop),
            usize::from(a.has_test),
            std::cmp::Reverse(a.min_src_chars),
            std::cmp::Reverse(a.min_index),
        );
        let kb = (
            b.count,
            usize::from(b.clean_stop),
            usize::from(b.has_test),
            std::cmp::Reverse(b.min_src_chars),
            std::cmp::Reverse(b.min_index),
        );
        kb.cmp(&ka)
    });

    let cluster_sizes: Vec<usize> = clusters.iter().map(|c| c.count).collect();
    let gated_src_clusters = clusters.iter().filter(|c| c.gate_ok).count();
    let strict_majority =
        clusters.len() >= 2 && clusters[0].count >= 2 && clusters[0].count > clusters[1].count;

    let mut finish_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut judge_logs = Vec::new();
    let mut missing_winners = 0usize;
    let mut judge_calls = 0usize;
    let mut potential_judge_calls = 0usize;

    let (chosen_cluster, mode) = if clusters.len() == 1 {
        (
            &clusters[0],
            if used_gate {
                "single_cluster_gated"
            } else {
                "single_cluster_ungated"
            },
        )
    } else if strict_majority {
        (
            &clusters[0],
            if used_gate {
                "consensus_majority_gated"
            } else {
                "consensus_majority_ungated"
            },
        )
    } else {
        let n = clusters.len();
        potential_judge_calls = n * (n - 1);
        if let Some(ref mut judge) = judge_fn {
            // Stage 4: Swap-symmetric pairwise round-robin tournament.
            let mut scores = vec![0usize; n];
            for i in 0..n {
                for j in (i + 1)..n {
                    let (sys_ab, user_ab) =
                        build_judge_messages(problem, &clusters[i], &clusters[j]);
                    let (w1, f1) = judge(&sys_ab, &user_ab);
                    *finish_reasons.entry(f1.clone()).or_insert(0) += 1;
                    if w1 == JudgeWinner::Tie {
                        missing_winners += 1;
                    }
                    judge_calls += 1;
                    judge_logs.push(JudgeCallLog {
                        pair: (clusters[i].rep.index, clusters[j].rep.index),
                        order: "AB",
                        winner: w1,
                        finish_reason: f1,
                        answered: w1 != JudgeWinner::Tie,
                    });
                    match w1 {
                        JudgeWinner::A => scores[i] += 1,
                        JudgeWinner::B => scores[j] += 1,
                        JudgeWinner::Tie => {}
                    }

                    let (sys_ba, user_ba) =
                        build_judge_messages(problem, &clusters[j], &clusters[i]);
                    let (w2, f2) = judge(&sys_ba, &user_ba);
                    *finish_reasons.entry(f2.clone()).or_insert(0) += 1;
                    if w2 == JudgeWinner::Tie {
                        missing_winners += 1;
                    }
                    judge_calls += 1;
                    judge_logs.push(JudgeCallLog {
                        pair: (clusters[i].rep.index, clusters[j].rep.index),
                        order: "BA",
                        winner: w2,
                        finish_reason: f2,
                        answered: w2 != JudgeWinner::Tie,
                    });
                    match w2 {
                        JudgeWinner::A => scores[j] += 1,
                        JudgeWinner::B => scores[i] += 1,
                        JudgeWinner::Tie => {}
                    }
                }
            }
            let best_idx = (0..n)
                .max_by_key(|&i| {
                    (
                        scores[i],
                        clusters[i].count,
                        usize::from(clusters[i].clean_stop),
                        usize::from(clusters[i].has_test),
                        std::cmp::Reverse(clusters[i].min_src_chars),
                        std::cmp::Reverse(clusters[i].min_index),
                    )
                })
                .unwrap_or(0);
            (
                &clusters[best_idx],
                if used_gate {
                    "pairwise_v2_gated"
                } else {
                    "pairwise_v2_ungated"
                },
            )
        } else {
            (
                &clusters[0],
                if used_gate {
                    "deterministic_gated"
                } else {
                    "deterministic_ungated"
                },
            )
        }
    };

    SelectionOutcome {
        winner_index: chosen_cluster.rep.index,
        mode,
        judge_calls,
        potential_judge_calls,
        judge_missing_winners: missing_winners,
        judge_finish_reasons: finish_reasons,
        judge_logs,
        distinct_src_clusters: clusters.len(),
        gated_src_clusters,
        zero_src_dropped,
        cluster_sizes,
        chosen_clean_stop: chosen_cluster.rep.clean_stop,
        chosen_has_test: chosen_cluster.rep.has_test,
        chosen_consensus_votes: chosen_cluster.count,
    }
}

struct CandidateWorktree {
    repo_root: PathBuf,
    path: PathBuf,
}

impl CandidateWorktree {
    fn create(repo_root: &Path, head: &str, idx: usize) -> Result<Self, String> {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).map_err(|_| "Cannot generate candidate worktree name.")?;
        let path = std::env::temp_dir().join(format!(
            "turnq-cand-{idx}-{:016x}",
            u64::from_ne_bytes(rand)
        ));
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

impl Drop for CandidateWorktree {
    fn drop(&mut self) {
        let _ = Command::new("git")
            .current_dir(&self.repo_root)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path)
            .status();
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn git_stdout(dir: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .map_err(|e| format!("Cannot run git {:?}: {e}.", args))?;
    if !output.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn apply_patch_bytes(dir: &Path, patch: &[u8], three_way: bool) -> Result<(), String> {
    let mut cmd = Command::new("git");
    cmd.current_dir(dir).arg("apply").arg("--whitespace=nowarn");
    if three_way {
        cmd.arg("--3way");
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Cannot spawn git apply: {e}."))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(patch)
            .map_err(|e| format!("Cannot write patch to git apply: {e}."))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("Cannot wait for git apply: {e}."))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
    }
    Ok(())
}

struct BaselineSnapshot {
    repo_root: PathBuf,
    head_sha: String,
    tracked_diff: Vec<u8>,
    untracked_files: Vec<String>,
}

impl BaselineSnapshot {
    fn capture(workspace: &Path) -> Result<Self, String> {
        let root_raw = git_stdout(workspace, &["rev-parse", "--show-toplevel"]).map_err(|_| {
            "--candidates requires a git repository with at least one commit.".to_owned()
        })?;
        let repo_root = PathBuf::from(root_raw.trim());
        let head_sha = git_stdout(&repo_root, &["rev-parse", "HEAD"])
            .map_err(|_| {
                "--candidates requires a git repository with at least one commit.".to_owned()
            })?
            .trim()
            .to_owned();
        let diff_out = Command::new("git")
            .current_dir(&repo_root)
            .args(["diff", "--binary", "HEAD"])
            .output()
            .map_err(|e| format!("Cannot inspect working tree diff: {e}."))?;
        let tracked_diff = if diff_out.status.success() {
            diff_out.stdout
        } else {
            Vec::new()
        };
        let untracked_raw = git_stdout(&repo_root, &["ls-files", "--others", "--exclude-standard"])
            .unwrap_or_default();
        let untracked_files: Vec<String> = untracked_raw
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        Ok(Self {
            repo_root,
            head_sha,
            tracked_diff,
            untracked_files,
        })
    }

    fn seed_worktree(&self, wt: &Path) -> Result<String, String> {
        let mut seeded = false;
        if !self.tracked_diff.is_empty() {
            apply_patch_bytes(wt, &self.tracked_diff, false)?;
            seeded = true;
        }
        for rel in &self.untracked_files {
            let src = self.repo_root.join(rel);
            let dst = wt.join(rel);
            if src.is_file() {
                if let Some(parent) = dst.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if fs::copy(&src, &dst).is_ok() {
                    seeded = true;
                }
            }
        }
        if !seeded {
            return Ok(self.head_sha.clone());
        }
        let _ = git_stdout(wt, &["add", "-A"]);
        let status = Command::new("git")
            .current_dir(wt)
            .args(["diff", "--cached", "--quiet"])
            .status();
        if status.is_ok_and(|s| s.success()) {
            return Ok(self.head_sha.clone());
        }
        git_stdout(
            wt,
            &[
                "-c",
                "user.name=TurnQ",
                "-c",
                "user.email=turnq@local",
                "commit",
                "-q",
                "-m",
                "turnq candidate baseline",
            ],
        )?;
        Ok(git_stdout(wt, &["rev-parse", "HEAD"])?.trim().to_owned())
    }
}

struct ExecutedCandidate {
    index: usize,
    raw_patch: String,
    binary_patch: Vec<u8>,
    commit_sha: Option<String>,
    clean_stop: bool,
    gate_ok: bool,
    reply_text: String,
    duration_ms: u64,
}

fn capture_candidate_commit(
    wt: &Path,
    base_sha: &str,
    idx: usize,
) -> Result<(String, Vec<u8>, Option<String>), String> {
    let _ = git_stdout(wt, &["add", "-A"]);
    let quiet = Command::new("git")
        .current_dir(wt)
        .args(["diff", "--cached", "--quiet", base_sha])
        .status();
    if quiet.is_ok_and(|s| s.success()) {
        return Ok((String::new(), Vec::new(), None));
    }
    git_stdout(
        wt,
        &[
            "-c",
            "user.name=TurnQ",
            "-c",
            "user.email=turnq@local",
            "commit",
            "-q",
            "-m",
            &format!("turnq candidate {idx}"),
        ],
    )?;
    let commit_sha = git_stdout(wt, &["rev-parse", "HEAD"])?.trim().to_owned();
    let text_diff = git_stdout(wt, &["diff", base_sha, &commit_sha])?;
    let bin_out = Command::new("git")
        .current_dir(wt)
        .args(["diff", "--binary", base_sha, &commit_sha])
        .output()
        .map_err(|e| format!("Cannot read candidate binary diff: {e}."))?;
    let binary_patch = if bin_out.status.success() {
        bin_out.stdout
    } else {
        text_diff.as_bytes().to_vec()
    };
    Ok((text_diff, binary_patch, Some(commit_sha)))
}

fn run_candidate_gate(
    wt: &Path,
    base_sha: &str,
    verify_commands: &[String],
    no_auto_check: bool,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let commands: Vec<String> = if !verify_commands.is_empty() {
        verify_commands.to_vec()
    } else if !no_auto_check {
        goal::detect_workspace_checks(wt, Some(base_sha))
    } else {
        Vec::new()
    };
    if commands.is_empty() {
        return Ok(true);
    }
    let timeout = Duration::from_secs(DEFAULT_GATE_CHECK_TIMEOUT_SECS);
    for cmd in &commands {
        let res = goal::run_shell_check(wt, cmd, timeout, verify_commands.is_empty(), cancel)?;
        if !res.passed {
            return Ok(false);
        }
    }
    Ok(true)
}

fn run_candidate_goal_loop(
    session: &mut Session,
    selection: &Selection<'_>,
    workspace: &Path,
    objective: &str,
    goal_cfg: GoalConfig,
    cancel: &AtomicBool,
) -> (bool, String) {
    let session_id = crate::session_store::generate_id();
    let state = goal::GoalState::new(session_id, objective.to_owned(), workspace, goal_cfg);
    let active = goal::ActiveGoal::new(state, false);
    session.todo.clear();
    session.goal = Some(active);

    let mut pending_prompt: Option<String> = None;
    let mut next_force_handoff = false;
    let mut last_reply = String::new();
    let final_status: GoalStatus;

    loop {
        if cancel.load(Ordering::Relaxed) {
            final_status = GoalStatus::Paused;
            break;
        }
        let ctx_percent = session.context_usage(selection, None).percent();
        let has_history = !session.history().is_empty();
        let plan = {
            let active = session.goal.as_mut().expect("goal active");
            goal::prepare_iteration(
                active,
                workspace,
                pending_prompt.take(),
                ctx_percent,
                has_history,
                next_force_handoff,
            )
        };
        next_force_handoff = false;
        match plan {
            goal::IterationPlan::Stop { status, .. } => {
                final_status = status;
                break;
            }
            goal::IterationPlan::Run {
                prompt,
                handoff_summary,
                ..
            } => {
                if let Some(summary) = handoff_summary {
                    session.handoff_for_goal(&summary);
                }
                let started = Instant::now();
                let mut buf = Vec::new();
                let turn_num = session.next_turn();
                let res = {
                    let mut events = TurnOutput::new(&mut buf, OutputMode::Plain, turn_num);
                    session.generate(selection, &prompt, cancel, &mut events)
                };
                if !buf.is_empty() {
                    last_reply = String::from_utf8_lossy(&buf).into_owned();
                }
                let elapsed_ms = started.elapsed().as_millis() as u64;
                let err_pair = res.as_ref().err().map(|e| (e.code, e.message.as_str()));
                let outcome = {
                    let active = session.goal.as_mut().expect("goal active");
                    goal::evaluate_iteration(active, workspace, err_pair, elapsed_ms)
                };
                match outcome {
                    goal::IterationOutcome::Continue {
                        next_prompt,
                        force_handoff,
                        ..
                    } => {
                        pending_prompt = Some(next_prompt);
                        next_force_handoff = force_handoff;
                    }
                    goal::IterationOutcome::RunReview {
                        review_prompt,
                        summary,
                        evidence,
                        ..
                    } => {
                        let mut sink = io::sink();
                        let mut rev_events =
                            TurnOutput::new(&mut sink, OutputMode::Plain, session.next_turn());
                        match session.run_goal_review(
                            selection,
                            &review_prompt,
                            cancel,
                            &mut rev_events,
                        ) {
                            Ok(verdict) => {
                                let decision = {
                                    let active = session.goal.as_mut().expect("goal active");
                                    goal::evaluate_review(
                                        active, workspace, verdict, summary, evidence,
                                    )
                                };
                                match decision {
                                    goal::ReviewOutcome::Accepted { .. } => {
                                        final_status = GoalStatus::Done;
                                        break;
                                    }
                                    goal::ReviewOutcome::NeedsWork { next_prompt, .. } => {
                                        pending_prompt = Some(next_prompt);
                                    }
                                }
                            }
                            Err(err) if err.code == "cancelled" => {
                                final_status = GoalStatus::Paused;
                                break;
                            }
                            Err(_) => {
                                final_status = GoalStatus::Done;
                                break;
                            }
                        }
                    }
                    goal::IterationOutcome::Finished { status, .. } => {
                        final_status = status;
                        break;
                    }
                }
            }
        }
    }

    (final_status == GoalStatus::Done, last_reply)
}

fn candidate_sampling(selection: &Selection<'_>, idx: usize) -> (Option<f64>, u64) {
    let base_seed = selection.profile.seed.unwrap_or(DEFAULT_BASE_SEED);
    let seed = base_seed.wrapping_add(idx as u64);
    let temp = if idx == 0 {
        selection.effective_temperature()
    } else {
        Some(CANDIDATE_DIVERSE_TEMPERATURE)
    };
    (temp, seed)
}

fn candidate_selection<'a>(base: &Selection<'_>, profile: &'a Profile) -> Selection<'a> {
    Selection {
        name: "",
        profile,
        backend: base.backend.clone(),
        cartridge: base.cartridge.clone(),
        adapter: base.adapter.clone(),
        manual_adapter: base.manual_adapter,
        disabled_adapters: base.disabled_adapters.clone(),
        thinking: base.thinking,
        context_tokens_override: base.context_tokens_override,
        computer_control_override: base.computer_control_override,
        foundry_override: base.foundry_override,
        foundry_indexes_override: base.foundry_indexes_override.clone(),
        doc_packs_override: base.doc_packs_override.clone(),
        nav_policy_override: base.nav_policy_override,
        attempt_budget: base.attempt_budget.clone(),
    }
}

pub(crate) fn run_candidates(
    session: &mut Session,
    selection: &Selection<'_>,
    prompt: &str,
    cfg: CandidatesConfig,
    cancel: &AtomicBool,
) -> Result<(), CliError> {
    let workspace = session
        .workspace_dir()
        .unwrap_or_else(|_| PathBuf::from("."));
    let snapshot = BaselineSnapshot::capture(&workspace).map_err(CliError::usage)?;

    let outer_deadline = cfg
        .max_minutes
        .filter(|&m| m > 0)
        .map(|m| Instant::now() + Duration::from_secs(m.saturating_mul(60)));

    let stdout = io::stdout();
    let mode = if cfg.jsonl {
        OutputMode::Jsonl
    } else if stdout.is_terminal() {
        OutputMode::Terminal
    } else {
        OutputMode::Plain
    };
    let mut out = stdout.lock();

    if cfg.jsonl {
        let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, 0);
        let _ = ev.event(
            "candidates.started",
            json!({
                "count": cfg.count,
                "goal_mode": cfg.goal_cfg.is_some(),
                "base_head": snapshot.head_sha,
            }),
        );
    } else {
        eprintln!(
            "[candidates] running {} isolated candidate(s) from {}",
            cfg.count,
            &snapshot.head_sha[..snapshot.head_sha.len().min(8)]
        );
    }

    let mut executed: Vec<ExecutedCandidate> = Vec::with_capacity(cfg.count);
    let prev_workspace_root = session.workspace_root.clone();
    let prev_mcp_read_only = session.mcp_read_only;

    for idx in 0..cfg.count {
        if cancel.load(Ordering::Relaxed) {
            session.workspace_root = prev_workspace_root;
            session.mcp_read_only = prev_mcp_read_only;
            return Err(CliError::runtime("Candidate run cancelled."));
        }
        if let Some(deadline) = outer_deadline {
            if Instant::now() >= deadline && !executed.is_empty() {
                if !cfg.jsonl {
                    eprintln!(
                        "[candidates] outer --max-mins wall budget reached after {}/{} candidates",
                        executed.len(),
                        cfg.count
                    );
                }
                break;
            }
        }

        let cand_num = idx + 1;
        let (temp, seed) = candidate_sampling(selection, idx);
        let mut cand_profile = selection.profile.clone();
        cand_profile.temperature = temp;
        cand_profile.seed = Some(seed);
        let mut cand_sel = candidate_selection(selection, &cand_profile);
        cand_sel.name = selection.name;

        let wt = CandidateWorktree::create(&snapshot.repo_root, &snapshot.head_sha, cand_num)
            .map_err(CliError::runtime)?;
        let base_sha = snapshot
            .seed_worktree(wt.path())
            .map_err(CliError::runtime)?;

        if cfg.jsonl {
            let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, cand_num as u64);
            let _ = ev.event(
                "candidate.started",
                json!({
                    "candidate": cand_num,
                    "of": cfg.count,
                    "temperature": temp,
                    "seed": seed,
                }),
            );
        } else {
            eprintln!(
                "[candidates] starting {cand_num}/{} (temp={}, seed={seed})",
                cfg.count,
                temp.map(|t| format!("{t:.2}"))
                    .unwrap_or_else(|| "default".into())
            );
        }

        session.clear_history();
        session.clear_applied_adapter();
        session.todo.clear();
        session.goal = None;
        session.workspace_root = Some(wt.path().to_path_buf());
        session.yolo_mode = cfg.yolo || cfg.goal_cfg.is_some();
        // Speculative batch candidates run in isolated worktrees on disk, but MCP
        // servers are live external systems: enforce read-only MCP regardless of
        // `approval = "auto"` or YOLO/Goal mode.
        session.mcp_read_only = true;

        let started = Instant::now();
        let (clean_stop, reply_text) = if let Some(ref goal_cfg) = cfg.goal_cfg {
            let mut per_cand_goal = goal_cfg.clone();
            if let Some(deadline) = outer_deadline {
                let rem_secs = deadline.saturating_duration_since(Instant::now()).as_secs();
                per_cand_goal.max_minutes = (rem_secs / 60).max(1);
            }
            run_candidate_goal_loop(session, &cand_sel, wt.path(), prompt, per_cand_goal, cancel)
        } else {
            let mut buf = Vec::new();
            let turn_num = session.next_turn();
            let gen_res = {
                let mut cand_out = TurnOutput::new(&mut buf, OutputMode::Plain, turn_num);
                session.generate(&cand_sel, prompt, cancel, &mut cand_out)
            };
            let reply = String::from_utf8_lossy(&buf).into_owned();
            let clean = match gen_res {
                Ok(report) => {
                    !report.truncated && session.last_attempt_stats.termination_reason.is_none()
                }
                Err(err) if err.code == "cancelled" => {
                    session.workspace_root = prev_workspace_root;
                    session.mcp_read_only = prev_mcp_read_only;
                    return Err(CliError::runtime("Candidate run cancelled."));
                }
                Err(_) => false,
            };
            (clean, reply)
        };
        let duration_ms = started.elapsed().as_millis() as u64;

        for failure in session.mcp.take_failures() {
            eprintln!("turnq: {}", terminal_text(&failure));
        }

        let gate_ok = if cfg.goal_cfg.is_some() {
            // Goal mode already ran its verification commands; clean_stop reflects acceptance.
            // Still run explicit verify commands if not accepted so Stage 2 can prefer passing patches.
            if clean_stop {
                true
            } else {
                run_candidate_gate(
                    wt.path(),
                    &base_sha,
                    &cfg.verify_commands,
                    cfg.no_auto_check,
                    cancel,
                )
                .unwrap_or(false)
            }
        } else {
            run_candidate_gate(
                wt.path(),
                &base_sha,
                &cfg.verify_commands,
                cfg.no_auto_check,
                cancel,
            )
            .map_err(CliError::runtime)?
        };

        let (raw_patch, binary_patch, commit_sha) =
            capture_candidate_commit(wt.path(), &base_sha, cand_num).map_err(CliError::runtime)?;
        let parsed_preview = split_unified_diff(&raw_patch);

        if cfg.jsonl {
            let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, cand_num as u64);
            let _ = ev.event(
                "candidate.completed",
                json!({
                    "candidate": cand_num,
                    "clean_stop": clean_stop,
                    "gate_ok": gate_ok,
                    "has_src": !parsed_preview.src_sig.is_empty(),
                    "has_test": !parsed_preview.test_files.is_empty(),
                    "src_files": parsed_preview.src_files.len(),
                    "scratch_stripped": parsed_preview.scratch_files.len(),
                    "duration_ms": duration_ms,
                }),
            );
        } else {
            eprintln!(
                "[candidates] finished {cand_num}/{} in {:.1}s (clean_stop={clean_stop}, gate={}, src_files={}, tests={})",
                cfg.count,
                duration_ms as f64 / 1000.0,
                if gate_ok { "pass" } else { "fail" },
                parsed_preview.src_files.len(),
                parsed_preview.test_files.len(),
            );
        }

        executed.push(ExecutedCandidate {
            index: idx,
            raw_patch,
            binary_patch,
            commit_sha,
            clean_stop,
            gate_ok,
            reply_text,
            duration_ms,
        });
    }

    session.workspace_root = prev_workspace_root;
    session.mcp_read_only = prev_mcp_read_only;
    session.goal = None;

    let inputs: Vec<CandidateInput> = executed
        .iter()
        .map(|e| CandidateInput {
            index: e.index,
            raw_patch: e.raw_patch.clone(),
            clean_stop: e.clean_stop,
            gate_ok: e.gate_ok,
        })
        .collect();

    let use_llm_judge = !matches!(selection.backend, Backend::Demo);
    let outcome = if use_llm_judge {
        let mut judge = |sys_msg: &str, user_msg: &str| -> (JudgeWinner, String) {
            match session.run_pairwise_judge(
                selection,
                sys_msg,
                user_msg,
                JUDGE_OUTPUT_TOKENS,
                JUDGE_REASONING_TOKENS,
                cancel,
            ) {
                Ok((text, finish_reason)) => (parse_judge_winner(&text), finish_reason),
                Err(_) => (JudgeWinner::Tie, "request_error".to_owned()),
            }
        };
        select_candidate(&inputs, prompt, DEFAULT_MAX_PATCH_CHARS, Some(&mut judge))
    } else {
        select_candidate::<fn(&str, &str) -> (JudgeWinner, String)>(
            &inputs,
            prompt,
            DEFAULT_MAX_PATCH_CHARS,
            None,
        )
    };

    if cfg.jsonl {
        for log in &outcome.judge_logs {
            let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, 0);
            let _ = ev.event(
                "candidates.judge",
                json!({
                    "pair": [log.pair.0 + 1, log.pair.1 + 1],
                    "order": log.order,
                    "winner": log.winner.label(),
                    "finish_reason": log.finish_reason,
                    "answered": log.answered,
                }),
            );
        }
    }

    let winner = &executed[outcome.winner_index];
    let mut kept_branches = Vec::new();
    for cand in &executed {
        if cand.index != winner.index {
            if let Some(ref sha) = cand.commit_sha {
                let branch = format!("turnq/candidate-{}", cand.index + 1);
                let ref_name = format!("refs/heads/{branch}");
                if git_stdout(&snapshot.repo_root, &["update-ref", &ref_name, sha]).is_ok() {
                    kept_branches.push(branch);
                }
            }
        }
    }

    let mut applied_patch = false;
    let mut apply_warning: Option<String> = None;
    if !winner.binary_patch.is_empty() {
        if apply_patch_bytes(&snapshot.repo_root, &winner.binary_patch, false).is_ok()
            || apply_patch_bytes(&snapshot.repo_root, &winner.binary_patch, true).is_ok()
        {
            applied_patch = true;
        } else if let Some(ref sha) = winner.commit_sha {
            let branch = format!("turnq/candidate-{}", winner.index + 1);
            let ref_name = format!("refs/heads/{branch}");
            let _ = git_stdout(&snapshot.repo_root, &["update-ref", &ref_name, sha]);
            kept_branches.push(branch.clone());
            apply_warning = Some(format!(
                "Winning patch did not apply cleanly to the current working tree; saved on branch {branch}."
            ));
        }
    }

    if cfg.jsonl {
        let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, 0);
        let _ = ev.event(
            "candidates.selected",
            json!({
                "winner": winner.index + 1,
                "count": executed.len(),
                "mode": outcome.mode,
                "judge_calls": outcome.judge_calls,
                "potential_judge_calls": outcome.potential_judge_calls,
                "judge_missing_winners": outcome.judge_missing_winners,
                "judge_finish_reasons": outcome.judge_finish_reasons,
                "distinct_src_clusters": outcome.distinct_src_clusters,
                "gated_src_clusters": outcome.gated_src_clusters,
                "zero_src_dropped": outcome.zero_src_dropped,
                "cluster_sizes": outcome.cluster_sizes,
                "chosen_clean_stop": outcome.chosen_clean_stop,
                "chosen_has_test": outcome.chosen_has_test,
                "chosen_consensus_votes": outcome.chosen_consensus_votes,
                "applied_patch": applied_patch,
                "kept_branches": kept_branches,
                "winner_duration_ms": winner.duration_ms,
            }),
        );
    } else {
        if !winner.reply_text.is_empty() {
            match mode {
                OutputMode::Plain | OutputMode::Terminal => {
                    let _ = out.write_all(winner.reply_text.as_bytes());
                    if !winner.reply_text.ends_with('\n') {
                        let _ = out.write_all(b"\n");
                    }
                    let _ = out.flush();
                }
                OutputMode::Jsonl => {}
            }
        }
        let branch_note = if kept_branches.is_empty() {
            String::new()
        } else {
            format!("; other candidates saved on {}", kept_branches.join(", "))
        };
        eprintln!(
            "[candidates] selected #{}/{} via {} (judge_calls={}, consensus={}, clean_stop={}, gate={}){}",
            winner.index + 1,
            executed.len(),
            outcome.mode,
            outcome.judge_calls,
            outcome.chosen_consensus_votes,
            outcome.chosen_clean_stop,
            if winner.gate_ok { "pass" } else { "fail" },
            branch_note,
        );
        if let Some(warn) = apply_warning {
            eprintln!("turnq: {warn}");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PATCH_SRC_A: &str = "\
diff --git a/src/math.ts b/src/math.ts
index 1111111..2222222 100644
--- a/src/math.ts
+++ b/src/math.ts
@@ -1,3 +1,3 @@
 export function add(a: number, b: number) {
-  return a - b;
+  return a + b;
 }
";

    const PATCH_SRC_A_WITH_COMMENTS_AND_SCRATCH: &str = "\
diff --git a/repro_check.js b/repro_check.js
new file mode 100644
--- /dev/null
+++ b/repro_check.js
@@ -0,0 +1,2 @@
+console.log('debug');
diff --git a/src/math.ts b/src/math.ts
index 1111111..3333333 100644
--- a/src/math.ts
+++ b/src/math.ts
@@ -1,3 +1,4 @@
 export function add(a: number, b: number) {
+  // fix subtraction bug
-  return a - b;
+  return   a + b;
 }
diff --git a/src/math.test.ts b/src/math.test.ts
index 4444444..5555555 100644
--- a/src/math.test.ts
+++ b/src/math.test.ts
@@ -1,2 +1,3 @@
 test('add', () => {
+  expect(add(2, 3)).toBe(5);
 });
";

    const PATCH_SRC_B: &str = "\
diff --git a/src/math.ts b/src/math.ts
index 1111111..6666666 100644
--- a/src/math.ts
+++ b/src/math.ts
@@ -1,3 +1,3 @@
 export function add(a: number, b: number) {
-  return a - b;
+  return Number(a) + Number(b);
 }
";

    const PATCH_SCRATCH_ONLY: &str = "\
diff --git a/scratch/repro.mjs b/scratch/repro.mjs
new file mode 100644
--- /dev/null
+++ b/scratch/repro.mjs
@@ -0,0 +1,2 @@
+console.log(123);
";

    #[test]
    fn splits_and_normalizes_src_tests_and_scratch_files() {
        let parsed_a = split_unified_diff(PATCH_SRC_A);
        let parsed_b = split_unified_diff(PATCH_SRC_A_WITH_COMMENTS_AND_SCRATCH);
        assert_eq!(parsed_a.src_files.len(), 1);
        assert_eq!(parsed_b.src_files.len(), 1);
        assert_eq!(parsed_b.test_files.len(), 1);
        assert_eq!(parsed_b.scratch_files.len(), 1);
        // Comment, whitespace, test, and scratch differences collapse to identical src_sig.
        assert_eq!(parsed_a.src_sig, parsed_b.src_sig);

        let sanitized = render_sanitized_diff(&parsed_b, 6500, 4500);
        assert!(sanitized.contains("src/math.ts"));
        assert!(sanitized.contains("# --- Repo Test Changes ---"));
        assert!(sanitized.contains("Sanitizer stripped 1 scratch/artifact file(s): repro_check.js"));
        assert!(!sanitized.contains("console.log('debug')"));
    }

    #[test]
    fn parses_last_winner_token_case_insensitively() {
        assert_eq!(parse_judge_winner("Analysis...\nWINNER: A"), JudgeWinner::A);
        assert_eq!(
            parse_judge_winner("First thought WINNER: A, actually winner : b."),
            JudgeWinner::B
        );
        assert_eq!(parse_judge_winner("No clear choice"), JudgeWinner::Tie);
        assert_eq!(parse_judge_winner("WINNER: ABC"), JudgeWinner::Tie);
    }

    #[test]
    fn stage1_drops_zero_src_and_stage3_shortcircuits_strict_majority() {
        let inputs = vec![
            CandidateInput {
                index: 0,
                raw_patch: PATCH_SCRATCH_ONLY.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
            CandidateInput {
                index: 1,
                raw_patch: PATCH_SRC_A.to_owned(),
                clean_stop: false,
                gate_ok: true,
            },
            CandidateInput {
                index: 2,
                raw_patch: PATCH_SRC_A_WITH_COMMENTS_AND_SCRATCH.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
            CandidateInput {
                index: 3,
                raw_patch: PATCH_SRC_B.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
        ];
        let mut called = 0usize;
        let outcome = select_candidate(
            &inputs,
            "Fix add()",
            DEFAULT_MAX_PATCH_CHARS,
            Some(|_: &str, _: &str| {
                called += 1;
                (JudgeWinner::B, "stop".to_owned())
            }),
        );
        assert_eq!(
            called, 0,
            "strict majority 2 vs 1 must short-circuit with 0 judge calls"
        );
        assert_eq!(outcome.zero_src_dropped, 1);
        assert_eq!(outcome.mode, "consensus_majority_gated");
        // Within cluster A (indices 1 and 2), index 2 wins as rep because clean_stop=true & has_test=true.
        assert_eq!(outcome.winner_index, 2);
        assert_eq!(outcome.chosen_consensus_votes, 2);
        assert_eq!(outcome.cluster_sizes, vec![2, 1]);
    }

    #[test]
    fn stage2_gate_filters_failing_candidates_before_judging() {
        let inputs = vec![
            CandidateInput {
                index: 0,
                raw_patch: PATCH_SRC_A.to_owned(),
                clean_stop: true,
                gate_ok: false,
            },
            CandidateInput {
                index: 1,
                raw_patch: PATCH_SRC_B.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
        ];
        let mut called = 0usize;
        let outcome = select_candidate(
            &inputs,
            "Fix add()",
            DEFAULT_MAX_PATCH_CHARS,
            Some(|_: &str, _: &str| {
                called += 1;
                (JudgeWinner::A, "stop".to_owned())
            }),
        );
        assert_eq!(called, 0);
        assert_eq!(outcome.mode, "single_cluster_gated");
        assert_eq!(outcome.winner_index, 1);
    }

    #[test]
    fn stage4_runs_swap_symmetric_pairwise_tournament_and_picks_winner() {
        let inputs = vec![
            CandidateInput {
                index: 0,
                raw_patch: PATCH_SRC_A.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
            CandidateInput {
                index: 1,
                raw_patch: PATCH_SRC_B.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
        ];
        let mut prompts = Vec::new();
        let outcome = select_candidate(
            &inputs,
            "Coerce numeric inputs cleanly in add()",
            DEFAULT_MAX_PATCH_CHARS,
            Some(|_sys: &str, user: &str| {
                prompts.push(user.to_owned());
                // Pick whichever candidate contains `Number(a)`.
                let pos_a = user.find("## Candidate A").unwrap();
                let pos_b = user.find("## Candidate B").unwrap();
                let a_slice = &user[pos_a..pos_b];
                if a_slice.contains("Number(a)") {
                    (JudgeWinner::A, "stop".to_owned())
                } else {
                    (JudgeWinner::B, "stop".to_owned())
                }
            }),
        );
        assert_eq!(prompts.len(), 2, "must call judge in both AB and BA orders");
        assert_eq!(outcome.judge_calls, 2);
        assert_eq!(outcome.judge_missing_winners, 0);
        assert_eq!(outcome.mode, "pairwise_v2_gated");
        assert_eq!(outcome.winner_index, 1);
    }

    #[test]
    fn all_zero_src_falls_back_deterministically() {
        let inputs = vec![
            CandidateInput {
                index: 0,
                raw_patch: String::new(),
                clean_stop: false,
                gate_ok: true,
            },
            CandidateInput {
                index: 1,
                raw_patch: PATCH_SCRATCH_ONLY.to_owned(),
                clean_stop: true,
                gate_ok: true,
            },
        ];
        let outcome = select_candidate::<fn(&str, &str) -> (JudgeWinner, String)>(
            &inputs,
            "Task",
            DEFAULT_MAX_PATCH_CHARS,
            None,
        );
        assert_eq!(outcome.mode, "all_zero_src");
        assert_eq!(outcome.winner_index, 1);
        assert_eq!(outcome.zero_src_dropped, 2);
    }
}
