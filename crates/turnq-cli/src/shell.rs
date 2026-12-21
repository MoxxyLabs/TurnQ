//! The shell that runs the model's commands.
//!
//! Models write POSIX commands. On Windows those run in Git Bash when Git for
//! Windows is installed, and in cmd.exe otherwise. `TURNQ_SHELL=cmd` forces cmd.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Shell {
    Sh,
    GitBash(PathBuf),
    Cmd,
}

pub(crate) fn current() -> &'static Shell {
    static SHELL: OnceLock<Shell> = OnceLock::new();
    SHELL.get_or_init(detect)
}

fn detect() -> Shell {
    if !cfg!(windows) {
        return Shell::Sh;
    }
    let forced_cmd =
        std::env::var("TURNQ_SHELL").is_ok_and(|name| name.eq_ignore_ascii_case("cmd"));
    if forced_cmd {
        return Shell::Cmd;
    }
    let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|raw| std::env::split_paths(&raw).collect())
        .unwrap_or_default();
    match find_git_bash(&path_dirs, |name| std::env::var_os(name), Path::is_file) {
        Some(bash) => Shell::GitBash(bash),
        None => Shell::Cmd,
    }
}

/// `bin\bash.exe` of Git for Windows: next to a `git.exe` on PATH, or in one of
/// the places its installers use. A bare `bash` is never looked up, because on
/// PATH it is usually the WSL launcher in System32.
fn find_git_bash(
    path_dirs: &[PathBuf],
    env: impl Fn(&str) -> Option<OsString>,
    is_file: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let bash_under = |root: &Path| {
        let bash = root.join("bin").join("bash.exe");
        is_file(&bash).then_some(bash)
    };
    // git.exe sits in `cmd`, `bin` or `mingw64\bin` of the install root.
    let from_path = path_dirs
        .iter()
        .filter(|dir| is_file(&dir.join("git.exe")))
        .find_map(|dir| dir.ancestors().skip(1).take(2).find_map(bash_under));
    from_path.or_else(|| {
        [
            ("ProgramFiles", "Git"),
            ("ProgramFiles(x86)", "Git"),
            ("LOCALAPPDATA", r"Programs\Git"),
            ("USERPROFILE", r"scoop\apps\git\current"),
        ]
        .into_iter()
        .find_map(|(variable, relative)| bash_under(&PathBuf::from(env(variable)?).join(relative)))
    })
}

impl Shell {
    /// A process that runs `command` in this shell.
    pub(crate) fn command(&self, command: &str, login_shell: bool) -> Command {
        let mut process = self.bare_command(command, login_shell);
        // Python writes to a pipe in the Windows code page and stops with an
        // error at the first character outside it. Output is read as UTF-8.
        if cfg!(windows) && std::env::var_os("PYTHONIOENCODING").is_none() {
            process.env("PYTHONIOENCODING", "utf-8");
        }
        process
    }

    fn bare_command(&self, command: &str, login_shell: bool) -> Command {
        match self {
            Self::Sh => {
                let mut process = Command::new("sh");
                process.args([if login_shell { "-lc" } else { "-c" }, command]);
                process
            }
            Self::GitBash(bash) => {
                let mut process = Command::new(bash);
                process.args(["-c", command]);
                process
            }
            Self::Cmd => cmd(command),
        }
    }

    /// What the model has to know about this shell. Nothing for `sh`, which it
    /// assumes.
    pub(crate) fn note(&self) -> Option<&'static str> {
        match self {
            Self::Sh => None,
            Self::GitBash(_) => Some(
                "Commands run in Git Bash (bash on Windows): use POSIX commands and forward slashes. Windows programs such as `git`, `node`, `npm` and `python` work as usual.",
            ),
            Self::Cmd => Some(
                "Commands run in cmd.exe, not bash or PowerShell: use `dir`, `type`, `findstr` and double quotes, and chain commands with `&&` on one line.",
            ),
        }
    }

    /// The Git Bash executable, for tools that run a bash script.
    pub(crate) fn git_bash(&self) -> Option<&Path> {
        match self {
            Self::GitBash(bash) => Some(bash),
            Self::Sh | Self::Cmd => None,
        }
    }
}

/// `cmd /S /C "<command>"`. `Command::arg` would escape embedded double quotes
/// as `\"`, which cmd.exe passes on verbatim to programs such as `findstr`.
/// `raw_arg` with `/S /C` forwards the line intact and has cmd.exe strip only
/// the outer pair of quotes.
#[cfg(windows)]
fn cmd(command: &str) -> Command {
    use std::os::windows::process::CommandExt;
    let mut process = Command::new("cmd");
    process
        .arg("/S")
        .arg("/C")
        .raw_arg(format!("\"{command}\""));
    process
}

#[cfg(not(windows))]
fn cmd(command: &str) -> Command {
    let mut process = Command::new("cmd");
    process.args(["/S", "/C", command]);
    process
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn find(files: &[&str], path: &[&str], env: &[(&str, &str)]) -> Option<PathBuf> {
        let files: HashSet<PathBuf> = files.iter().map(PathBuf::from).collect();
        let path: Vec<PathBuf> = path.iter().map(PathBuf::from).collect();
        find_git_bash(
            &path,
            |name| {
                env.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(value))
            },
            |file| files.contains(file),
        )
    }

    #[test]
    fn finds_git_bash_next_to_git_on_path_or_where_installers_put_it() {
        // Built with `join` so the test reads the same on every host.
        let root = Path::new("apps").join("Git");
        let bash = root.join("bin").join("bash.exe");
        let bash_text = bash.to_str().unwrap();
        for git_dir in [
            root.join("cmd"),
            root.join("bin"),
            root.join("mingw64").join("bin"),
        ] {
            let git = git_dir.join("git.exe");
            assert_eq!(
                find(
                    &[git.to_str().unwrap(), bash_text],
                    &["tools", git_dir.to_str().unwrap()],
                    &[]
                ),
                Some(bash.clone()),
                "{}",
                git_dir.display()
            );
        }

        let program_files = Path::new("pf");
        let installed = program_files.join("Git").join("bin").join("bash.exe");
        assert_eq!(
            find(
                &[installed.to_str().unwrap()],
                &["tools"],
                &[("ProgramFiles", "pf")]
            ),
            Some(installed)
        );

        // The WSL launcher on PATH is not Git Bash.
        let system32 = Path::new("System32");
        assert_eq!(
            find(
                &[system32.join("bash.exe").to_str().unwrap()],
                &["System32"],
                &[]
            ),
            None
        );
    }

    #[cfg(windows)]
    fn output_in(shell: &Shell, dir: &Path, command: &str) -> String {
        let output = shell
            .command(command, false)
            .current_dir(dir)
            .output()
            .unwrap();
        String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr)
    }

    #[cfg(windows)]
    #[test]
    fn both_windows_shells_run_in_the_given_directory() {
        use crate::paths::PathExt;
        let dir = std::env::temp_dir().join(format!("turnq-shell-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("only here.txt"), "kept \"quoted\"\n").unwrap();
        let dir = dir.canonical().unwrap();

        let listed = output_in(
            &Shell::Cmd,
            &dir,
            "dir /b && findstr /C:\"kept\" \"only here.txt\"",
        );
        assert!(listed.contains("only here.txt"), "{listed}");
        assert!(listed.contains("kept \"quoted\""), "{listed}");

        // CI images ship Git for Windows. A machine without it runs cmd only.
        if let Shell::GitBash(bash) = detect() {
            let shell = Shell::GitBash(bash);
            let listed = output_in(
                &shell,
                &dir,
                "ls && grep -c 'kept \"quoted\"' 'only here.txt'",
            );
            assert!(listed.contains("only here.txt"), "{listed}");
            assert!(listed.trim_end().ends_with('1'), "{listed}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_shells_the_model_does_not_assume_come_with_a_note() {
        assert_eq!(Shell::Sh.note(), None);
        assert!(Shell::GitBash("bash.exe".into())
            .note()
            .unwrap()
            .contains("Git Bash"));
        assert!(Shell::Cmd.note().unwrap().contains("cmd.exe"));
    }
}
