//! Session-start environment preamble auto-detection.
//!
//! Probes the host OS/architecture and tools/package managers on `PATH` using
//! pure filesystem checks (no subprocesses, no timestamps, and no absolute
//! filesystem paths) so startup stays sub-millisecond, no login/temp paths leak
//! into prompts or trajectories, and `llama.cpp` KV-cache prefix reuse remains
//! identical across worktrees, `--candidates`, and turns.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

const OTHER_TOOLS: &[&str] = &[
    "node", "bun", "deno", "go", "cargo", "rustc", "ruby", "java", "php",
];

const PACKAGE_MANAGERS: &[&str] = &[
    "npm", "pnpm", "yarn", "uv", "pip3", "pip", "poetry", "bundle",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EnvironmentPreamble {
    pub(crate) prompt_block: String,
}

/// Detects the current session environment from the live process `PATH` and OS.
pub(crate) fn detect() -> EnvironmentPreamble {
    let path_env = std::env::var_os("PATH");
    detect_with(
        path_env.as_deref(),
        std::env::consts::OS,
        std::env::consts::ARCH,
        crate::shell::current().note(),
    )
}

/// Deterministic detection entry point used by both production code and unit tests.
pub(crate) fn detect_with(
    path_env: Option<&OsStr>,
    os: &str,
    arch: &str,
    shell_note: Option<&str>,
) -> EnvironmentPreamble {
    let dirs: Vec<PathBuf> = path_env
        .map(|raw| std::env::split_paths(raw).collect())
        .unwrap_or_default();

    let has_python3 = command_exists("python3", &dirs);
    let has_python = command_exists("python", &dirs);

    let tools: Vec<&str> = OTHER_TOOLS
        .iter()
        .copied()
        .filter(|name| command_exists(name, &dirs))
        .collect();
    let pkg_managers: Vec<&str> = PACKAGE_MANAGERS
        .iter()
        .copied()
        .filter(|name| command_exists(name, &dirs))
        .collect();

    let os_label = match os {
        "macos" => "macOS",
        "linux" => "Linux",
        "windows" => "Windows",
        other => other,
    };

    let mut sentences = Vec::with_capacity(5);
    sentences.push(format!(
        "Environment: {os_label} ({arch}); the working directory is the workspace root, so give file paths relative to it."
    ));
    if let Some(note) = shell_note {
        sentences.push(note.to_owned());
    }

    match (has_python3, has_python) {
        (true, false) => sentences
            .push("Python on PATH: `python3` (`python` was not on PATH at session start).".into()),
        (true, true) => sentences.push("Python on PATH: `python3`, `python`.".into()),
        (false, true) => sentences.push("Python on PATH: `python`.".into()),
        (false, false) => {}
    }

    if !tools.is_empty() {
        sentences.push(format!("Tools on PATH: {}.", tools.join(", ")));
    }

    if !pkg_managers.is_empty() {
        sentences.push(format!(
            "Package managers on PATH: {}.",
            pkg_managers.join(", ")
        ));
    }

    EnvironmentPreamble {
        prompt_block: sentences.join(" "),
    }
}

fn command_exists(name: &str, dirs: &[PathBuf]) -> bool {
    for dir in dirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        #[cfg(windows)]
        {
            for ext in [".exe", ".cmd", ".bat", ".com"] {
                if is_executable(&dir.join(format!("{name}{ext}"))) {
                    return true;
                }
            }
        }
        #[cfg(not(windows))]
        {
            if is_executable(&dir.join(name)) {
                return true;
            }
        }
    }
    false
}

fn is_executable(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    // The Microsoft Store placeholders for `python` and `python3` are empty
    // files that only open the Store.
    #[cfg(not(unix))]
    {
        meta.len() > 0
    }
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
                .join(format!("turnq-env-preamble-{}-{id}", std::process::id()));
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

    fn make_exec(dir: &Path, name: &str) {
        #[cfg(windows)]
        let p = dir.join(format!("{name}.exe"));
        #[cfg(not(windows))]
        let p = dir.join(name);
        fs::write(&p, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&p, perms).unwrap();
        }
    }

    #[test]
    fn detects_python3_without_python_and_other_tools_without_leaking_paths() {
        let tmp = TempDir::new();
        let bin = tmp.0.join("bin");
        fs::create_dir_all(&bin).unwrap();

        make_exec(&bin, "python3");
        make_exec(&bin, "node");
        make_exec(&bin, "java");
        make_exec(&bin, "pnpm");
        make_exec(&bin, "uv");
        // Non-executable file named `python` must NOT be reported on PATH.
        fs::write(bin.join("python"), "not executable").unwrap();

        let path_val = std::env::join_paths([&bin]).unwrap();
        let env = detect_with(Some(path_val.as_os_str()), "macos", "aarch64", None);
        assert!(env.prompt_block.contains("macOS (aarch64)"));
        assert!(env
            .prompt_block
            .contains("working directory is the workspace root"));
        assert!(env
            .prompt_block
            .contains("Python on PATH: `python3` (`python` was not on PATH at session start)."));
        assert!(env.prompt_block.contains("Tools on PATH: node, java."));
        assert!(env
            .prompt_block
            .contains("Package managers on PATH: pnpm, uv."));
        // Never leak absolute paths or temp directory names, and never claim "available".
        assert!(!env.prompt_block.contains(&tmp.0.display().to_string()));
        assert!(!env.prompt_block.contains("available"));
        assert!(!env.prompt_block.contains("src/app.py"));
    }

    #[test]
    fn detects_both_python_and_python3_and_empty_path() {
        let tmp = TempDir::new();
        let bin = tmp.0.join("bin");
        fs::create_dir_all(&bin).unwrap();
        make_exec(&bin, "python3");
        make_exec(&bin, "python");
        make_exec(&bin, "cargo");
        make_exec(&bin, "npm");

        let path_val = std::env::join_paths([&bin]).unwrap();
        let both = detect_with(Some(path_val.as_os_str()), "linux", "x86_64", None);
        assert!(both.prompt_block.contains("Linux (x86_64)"));
        assert!(both
            .prompt_block
            .contains("Python on PATH: `python3`, `python`."));
        assert!(both.prompt_block.contains("Tools on PATH: cargo."));
        assert!(both.prompt_block.contains("Package managers on PATH: npm."));

        let empty = detect_with(None, "linux", "x86_64", None);

        let windows = detect_with(None, "windows", "x86_64", crate::shell::Shell::Cmd.note());
        assert!(windows.prompt_block.starts_with(
            "Environment: Windows (x86_64); the working directory is the workspace root, so give file paths relative to it. Commands run in cmd.exe"
        ));
        assert!(!empty.prompt_block.contains("Python on PATH"));
        assert!(!empty.prompt_block.contains("Tools on PATH:"));
        assert!(!empty.prompt_block.contains("Package managers on PATH:"));
        assert!(empty
            .prompt_block
            .contains("working directory is the workspace root"));
    }
}
