//! Workspace project instruction discovery (`AGENTS.md`, `AGENTS.override.md`,
//! `TURNQ.md`, and fallback `CLAUDE.md`).
//!
//! Walks from the git repository root (or the current workspace directory when
//! outside a git repository) down to the workspace directory so repo-wide rules
//! load first and subdirectory rules refine them. The rendered text uses
//! relative paths and no timestamps so llama.cpp KV-cache prefix reuse remains
//! intact across every step and turn.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_PROJECT_INSTRUCTIONS_BYTES: usize = 32 * 1024;
const TRUNCATION_NOTE: &str = "\n... [project instructions truncated at size limit]";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProjectInstructions {
    pub(crate) sources: Vec<String>,
    pub(crate) prompt_block: String,
}

impl ProjectInstructions {
    pub(crate) fn summary(&self) -> String {
        self.sources.join(", ")
    }
}

/// Discovers and loads project instruction files for `workspace`.
pub(crate) fn load(workspace: &Path) -> Option<ProjectInstructions> {
    let canonical_ws = crate::paths::canonical(workspace).ok()?;
    let root = find_git_root(&canonical_ws).unwrap_or_else(|| canonical_ws.clone());
    let dirs = directory_chain(&root, &canonical_ws);

    let mut seen = BTreeSet::new();
    let mut entries: Vec<(String, String)> = Vec::new();
    for dir in dirs {
        for candidate in candidates_in(&dir) {
            let Ok(canonical) = crate::paths::canonical(&candidate) else {
                continue;
            };
            if !canonical.is_file() || !seen.insert(canonical.clone()) {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&canonical) else {
                continue;
            };
            let cleaned = raw.replace('\0', "").replace("\r\n", "\n");
            let trimmed = cleaned.trim();
            if trimmed.is_empty() {
                continue;
            }
            let label = candidate
                .strip_prefix(&root)
                .unwrap_or(&candidate)
                .to_string_lossy()
                .replace('\\', "/");
            entries.push((label, trimmed.to_owned()));
        }
    }

    if entries.is_empty() {
        return None;
    }

    let mut sources = Vec::new();
    let mut prompt_block = String::from(
        "# Project Instructions\n\nFollow these project instructions from the workspace:",
    );
    let mut remaining = MAX_PROJECT_INSTRUCTIONS_BYTES.saturating_sub(prompt_block.len());

    for (label, content) in entries {
        let header = format!("\n\n## {label}\n");
        if remaining <= header.len() + TRUNCATION_NOTE.len() {
            prompt_block.push_str(TRUNCATION_NOTE);
            break;
        }
        sources.push(label);
        prompt_block.push_str(&header);
        remaining = remaining.saturating_sub(header.len());

        if content.len() <= remaining {
            prompt_block.push_str(&content);
            remaining = remaining.saturating_sub(content.len());
        } else {
            let budget = remaining.saturating_sub(TRUNCATION_NOTE.len());
            let mut end = budget.min(content.len());
            while end > 0 && !content.is_char_boundary(end) {
                end -= 1;
            }
            prompt_block.push_str(content[..end].trim_end());
            prompt_block.push_str(TRUNCATION_NOTE);
            break;
        }
    }

    (!sources.is_empty()).then_some(ProjectInstructions {
        sources,
        prompt_block,
    })
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    for dir in start.ancestors() {
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
    }
    None
}

fn directory_chain(root: &Path, workspace: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for dir in workspace.ancestors() {
        dirs.push(dir.to_path_buf());
        if dir == root {
            break;
        }
    }
    dirs.reverse();
    dirs
}

/// Returns candidate instruction files in `dir` in precedence order.
/// Uses `CLAUDE.md` only as a fallback when `AGENTS.md` is absent in `dir`,
/// and always checks `AGENTS.override.md` and `TURNQ.md` when present.
fn candidates_in(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let primary = ["AGENTS.md", "agents.md", "CLAUDE.md"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file());
    if let Some(path) = primary {
        out.push(path);
    }
    for extra in ["AGENTS.override.md", "TURNQ.md"] {
        let path = dir.join(extra);
        if path.is_file() {
            out.push(path);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("turnq-instructions-{}-{id}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn loads_root_to_subdir_agents_md_and_turnq_md_stopping_at_git_root() {
        let outer = TempDir::new();
        // Outside git root -> must NOT be loaded.
        fs::write(outer.0.join("AGENTS.md"), "OUTER UNRELATED").unwrap();

        let repo = outer.0.join("repo");
        let sub = repo.join("packages/web");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&sub).unwrap();
        fs::write(repo.join("AGENTS.md"), "Always run cargo test.").unwrap();
        fs::write(repo.join("CLAUDE.md"), "Should not duplicate AGENTS.md.").unwrap();
        fs::write(sub.join("AGENTS.md"), "Use CSS modules in web.").unwrap();
        fs::write(sub.join("TURNQ.md"), "Prefer small diffs.").unwrap();

        let loaded = load(&sub).expect("instructions loaded");
        assert_eq!(
            loaded.sources,
            vec![
                "AGENTS.md",
                "packages/web/AGENTS.md",
                "packages/web/TURNQ.md"
            ]
        );
        assert!(loaded.prompt_block.contains("Always run cargo test."));
        assert!(loaded.prompt_block.contains("Use CSS modules in web."));
        assert!(loaded.prompt_block.contains("Prefer small diffs."));
        assert!(!loaded.prompt_block.contains("OUTER UNRELATED"));
        assert!(!loaded.prompt_block.contains("Should not duplicate"));
        let root_pos = loaded.prompt_block.find("Always run cargo test.").unwrap();
        let sub_pos = loaded.prompt_block.find("Use CSS modules in web.").unwrap();
        assert!(root_pos < sub_pos);
    }

    #[test]
    fn falls_back_to_claude_md_when_agents_md_is_absent_and_truncates_large_files() {
        let dir = TempDir::new();
        fs::write(dir.0.join("CLAUDE.md"), "Follow lint rules.").unwrap();
        let loaded = load(&dir.0).expect("fallback loaded");
        assert_eq!(loaded.sources, vec!["CLAUDE.md"]);
        assert!(loaded.prompt_block.contains("Follow lint rules."));

        fs::write(
            dir.0.join("AGENTS.md"),
            "x".repeat(MAX_PROJECT_INSTRUCTIONS_BYTES + 2048),
        )
        .unwrap();
        let big = load(&dir.0).expect("truncated loaded");
        assert_eq!(big.sources, vec!["AGENTS.md"]);
        assert!(big.prompt_block.len() <= MAX_PROJECT_INSTRUCTIONS_BYTES + 64);
        assert!(big.prompt_block.contains("truncated"));
    }

    #[test]
    fn returns_none_for_empty_workspace_or_whitespace_only_agents_md() {
        let dir = TempDir::new();
        assert!(load(&dir.0).is_none());
        fs::write(dir.0.join("AGENTS.md"), "   \n\t\n").unwrap();
        assert!(load(&dir.0).is_none());
    }
}
