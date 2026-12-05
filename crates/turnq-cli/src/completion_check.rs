//! Completion check. Before a final answer that follows an edit in a TypeScript
//! project, TurnQ itself runs the project's type check, lint and tests. What the
//! edits broke goes back to the model for a bounded number of repair rounds, and
//! the answer ends with each check's result taken from its real exit code.
use crate::coding_tools;
use crate::config::Profile;
use crate::events::TurnOutput;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_REPAIR_ROUNDS: usize = 2;
const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_LISTED: usize = 20;
const TAIL_BYTES: usize = 2_000;
const DOC_EXTENSIONS: &[&str] = &["md", "markdown", "txt", "rst", "adoc"];
const TYPECHECK_SCRIPTS: &[&str] = &[
    "typecheck",
    "type-check",
    "check-types",
    "types:check",
    "type:check",
    "check:types",
    "tsc",
    "lint:types",
    "lint:tsc",
    "test:types",
    "test:typescript",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Typecheck,
    Lint,
    Test,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::Typecheck, Kind::Lint, Kind::Test];

    fn name(self) -> &'static str {
        match self {
            Kind::Typecheck => "typecheck",
            Kind::Lint => "lint",
            Kind::Test => "test",
        }
    }

    fn timeout(self) -> Duration {
        Duration::from_secs(match self {
            Kind::Typecheck => 180,
            Kind::Lint => 120,
            Kind::Test => 300,
        })
    }
}

/// `completion_check` in a profile: `true`, `false` or the checks to run.
#[derive(Clone, Debug, PartialEq)]
pub enum Setting {
    Enabled(bool),
    Only(Vec<Kind>),
}

impl<'de> Deserialize<'de> for Setting {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Written {
            Enabled(bool),
            Only(Vec<String>),
        }
        let wrong = || {
            serde::de::Error::custom(
                "completion_check takes true, false or a list of \"typecheck\", \"lint\" and \"test\"",
            )
        };
        match Written::deserialize(deserializer).map_err(|_| wrong())? {
            Written::Enabled(enabled) => Ok(Setting::Enabled(enabled)),
            Written::Only(names) => names
                .iter()
                .map(|name| {
                    Kind::ALL
                        .into_iter()
                        .find(|kind| kind.name() == name)
                        .ok_or_else(wrong)
                })
                .collect::<Result<_, _>>()
                .map(Setting::Only),
        }
    }
}

/// The checks a profile asks for. Without the option, a coding profile runs all of them.
pub(crate) fn kinds(profile: &Profile) -> Vec<Kind> {
    match &profile.completion_check {
        None if profile.coding_tools => Kind::ALL.to_vec(),
        None | Some(Setting::Enabled(false)) => Vec::new(),
        Some(Setting::Enabled(true)) => Kind::ALL.to_vec(),
        Some(Setting::Only(kinds)) => kinds.clone(),
    }
}

#[derive(Debug)]
pub(crate) struct Cancelled;

#[derive(Clone, PartialEq)]
struct Check {
    kind: Kind,
    command: String,
    dir: PathBuf,
}

#[derive(Clone)]
struct Run {
    exit: Option<i32>,
    timed_out: bool,
    truncated: bool,
    output: String,
    millis: u64,
}

struct Diagnostic {
    file: String,
    position: String,
    code: String,
    message: String,
}

impl Diagnostic {
    // Edits move lines, so a diagnostic is the same one when file, code and message match.
    fn identity(&self) -> (String, String, String) {
        (self.file.clone(), self.code.clone(), self.message.clone())
    }

    fn shown(&self) -> String {
        let Self {
            file,
            position,
            code,
            message,
        } = self;
        if file.is_empty() {
            format!("error {code}: {message}")
        } else {
            format!("{file}({position}): error {code}: {message}")
        }
    }
}

enum Verdict {
    Passed,
    NewErrors {
        new: Vec<Diagnostic>,
        total: usize,
    },
    Regressed {
        exit: Option<i32>,
        tail: String,
    },
    StillFailing {
        errors: Option<usize>,
        exit: Option<i32>,
    },
    TimedOut(u64),
    NotStarted(String),
}

impl Verdict {
    fn broken_by_the_turn(&self) -> bool {
        matches!(self, Verdict::NewErrors { .. } | Verdict::Regressed { .. })
    }
}

struct Turn {
    checks: Vec<Check>,
    skipped: Vec<(Kind, String)>,
    before: Vec<Run>,
    after: Vec<Run>,
    dirty: bool,
    rounds: usize,
}

struct Carried {
    fingerprint: String,
    checks: Vec<Check>,
    runs: Vec<Run>,
}

#[derive(Default)]
pub(crate) struct Tracker {
    turn: Option<Turn>,
    // The last results and the workspace they were measured on. An unchanged
    // workspace makes them the next turn's "before" without running anything.
    carried: Option<Carried>,
    // Checks that ran out of time. They are not started again in this session.
    slow: Vec<Check>,
}

impl Tracker {
    pub(crate) fn begin_turn(&mut self) {
        self.turn = None;
    }

    /// The first edit of a turn fixes what "before" means, so the checks run
    /// here, while the edit has not touched the file yet.
    pub(crate) fn before_tool(
        &mut self,
        kinds: &[Kind],
        workspace: &Path,
        call: &Value,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Cancelled> {
        if kinds.is_empty() || self.turn.is_some() {
            return Ok(());
        }
        let Some(edited) = edit_target(call)
            .and_then(|path| coding_tools::resolve_workspace_path(workspace, &path, false).ok())
        else {
            return Ok(());
        };
        let Some((mut checks, mut skipped)) = plan(workspace, &edited, kinds) else {
            return Ok(());
        };
        checks.retain(|check| {
            let slow = self.slow.contains(check);
            if slow {
                skipped.push((
                    check.kind,
                    format!(
                        "it did not finish in {} s earlier in this session",
                        check.kind.timeout().as_secs()
                    ),
                ));
            }
            !slow
        });
        let reused = self.carried.as_ref().and_then(|carried| {
            (carried.checks == checks
                && fingerprint(workspace).as_ref() == Some(&carried.fingerprint))
            .then(|| carried.runs.clone())
        });
        let mut before = match reused {
            Some(runs) => runs,
            None => {
                let mut runs = Vec::with_capacity(checks.len());
                for check in &checks {
                    runs.push(run_shown(check, "before the edit", cancel, out)?);
                }
                runs
            }
        };
        // A check that cannot finish on the untouched workspace has no "before" to compare with.
        let mut index = 0;
        while index < checks.len() {
            let reason = match &before[index] {
                run if run.timed_out => Some(format!(
                    "it did not finish in {} s before the edit",
                    checks[index].kind.timeout().as_secs()
                )),
                run if run.exit.is_none() => {
                    Some(format!("it could not start: {}", tail(&run.output, 200)))
                }
                _ => None,
            };
            match reason {
                Some(reason) => {
                    let check = checks.remove(index);
                    skipped.push((check.kind, reason));
                    if before.remove(index).timed_out {
                        self.slow.push(check);
                    }
                }
                None => index += 1,
            }
        }
        self.turn = Some(Turn {
            checks,
            skipped,
            before,
            after: Vec::new(),
            dirty: false,
            rounds: 0,
        });
        Ok(())
    }

    pub(crate) fn after_tool(&mut self, call: &Value, message: &Value) {
        let Some(turn) = self.turn.as_mut() else {
            return;
        };
        let failed = message["content"]
            .as_str()
            .and_then(|content| serde_json::from_str::<Value>(content).ok())
            .is_some_and(|result| result.get("error").is_some());
        // A repair may also be a command: an install, a codemod, a formatter.
        let repair_command =
            turn.rounds > 0 && call["function"]["name"].as_str() == Some("run_command");
        if repair_command || (edit_target(call).is_some() && !failed) {
            turn.dirty = true;
        }
    }

    /// At a final answer. `Some` is a message that sends the model back to
    /// repair what its edits broke. `None` ends the turn, with the report written.
    pub(crate) fn at_final_answer(
        &mut self,
        workspace: &Path,
        can_repair: bool,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<String>, Cancelled> {
        let Some(turn) = self.turn.as_mut() else {
            return Ok(None);
        };
        if !turn.dirty && turn.after.is_empty() {
            return Ok(None);
        }
        let fresh = turn.dirty;
        if fresh {
            let mut runs = Vec::with_capacity(turn.checks.len());
            for check in &turn.checks {
                runs.push(run_shown(check, "after the last edit", cancel, out)?);
            }
            for (check, run) in turn.checks.iter().zip(&runs) {
                if run.timed_out && !self.slow.contains(check) {
                    self.slow.push(check.clone());
                }
            }
            turn.after = runs;
            turn.dirty = false;
            self.carried = fingerprint(workspace).map(|fingerprint| Carried {
                fingerprint,
                checks: turn.checks.clone(),
                runs: turn.after.clone(),
            });
        }
        let verdicts: Vec<Verdict> = turn
            .checks
            .iter()
            .zip(turn.before.iter().zip(&turn.after))
            .map(|(check, (before, after))| compare(check.kind, before, after))
            .collect();
        let broken = verdicts.iter().any(Verdict::broken_by_the_turn);
        if broken && fresh && can_repair && turn.rounds < MAX_REPAIR_ROUNDS {
            turn.rounds += 1;
            let _ = out.status("Checks failed, sent back to the model");
            let _ = out.event(
                "checks.failed",
                json!({
                    "repair_round": turn.rounds,
                    "checks": report_json(&turn.checks, &verdicts, &turn.after, &[]),
                }),
            );
            // The answer is already on the screen, so say there that it did not stand.
            let failed: Vec<String> = turn
                .checks
                .iter()
                .zip(&verdicts)
                .filter(|(_, verdict)| verdict.broken_by_the_turn())
                .map(|(check, verdict)| format!("{}: {}", check.kind.name(), outcome(verdict).1))
                .collect();
            let _ = out.text(&format!(
                "\n\nTurnQ did not accept this answer. {}. Sent back to the model, repair round {} of {MAX_REPAIR_ROUNDS}.\n\n",
                failed.join("; "),
                turn.rounds
            ));
            return Ok(Some(feedback(&turn.checks, &verdicts, turn.rounds)));
        }
        let _ = out.event(
            "checks.completed",
            json!({
                "repair_rounds": turn.rounds,
                "checks": report_json(&turn.checks, &verdicts, &turn.after, &turn.skipped),
            }),
        );
        let _ = out.text(&report(&turn.checks, &verdicts, &turn.after, &turn.skipped));
        Ok(None)
    }
}

/// The path a call edits, unless the file is documentation, which no check reads.
fn edit_target(call: &Value) -> Option<String> {
    if !matches!(
        call["function"]["name"].as_str(),
        Some("edit_file" | "write_file")
    ) {
        return None;
    }
    let arguments: Value = serde_json::from_str(call["function"]["arguments"].as_str()?).ok()?;
    let path = arguments["path"].as_str()?;
    let documentation = Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            DOC_EXTENSIONS
                .iter()
                .any(|doc| doc.eq_ignore_ascii_case(extension))
        });
    (!documentation).then(|| path.to_owned())
}

fn scripts(dir: &Path) -> BTreeMap<String, String> {
    fs::read_to_string(dir.join("package.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|package| package["scripts"].as_object().cloned())
        .map(|scripts| {
            scripts
                .into_iter()
                .filter_map(|(name, command)| Some((name, command.as_str()?.to_owned())))
                .collect()
        })
        .unwrap_or_default()
}

fn typecheck_script(scripts: &BTreeMap<String, String>) -> Option<&'static str> {
    TYPECHECK_SCRIPTS
        .iter()
        .copied()
        .find(|name| scripts.contains_key(*name))
}

/// The checks for the TypeScript project that holds `edited`: the nearest
/// directory, up to the workspace root, with a tsconfig.json or a type check
/// script. `None` when the file is in no such project.
fn plan(
    workspace: &Path,
    edited: &Path,
    kinds: &[Kind],
) -> Option<(Vec<Check>, Vec<(Kind, String)>)> {
    let root = workspace.canonicalize().ok()?;
    let mut dir = edited.parent()?;
    let project = loop {
        if !dir.starts_with(&root) {
            return None;
        }
        if dir.join("tsconfig.json").is_file() || typecheck_script(&scripts(dir)).is_some() {
            break dir.to_path_buf();
        }
        if dir == root {
            return None;
        }
        dir = dir.parent()?;
    };
    let scripts = scripts(&project);
    let above = || project.ancestors().take_while(|dir| dir.starts_with(&root));
    let manager = above()
        .find_map(|dir| {
            [
                ("pnpm-lock.yaml", "pnpm"),
                ("yarn.lock", "yarn"),
                ("bun.lockb", "bun"),
                ("bun.lock", "bun"),
            ]
            .into_iter()
            .find_map(|(lock, manager)| dir.join(lock).is_file().then_some(manager))
        })
        .unwrap_or("npm");
    let script = |name: &str| match manager {
        "npm" => format!("npm run --silent {name}"),
        manager => format!("{manager} run {name}"),
    };
    let mut checks = Vec::new();
    let mut skipped = Vec::new();
    for kind in kinds {
        let command = match kind {
            Kind::Typecheck => match typecheck_script(&scripts) {
                Some(name) => Ok(script(name)),
                None => {
                    let (tsc, slash) = if cfg!(windows) {
                        ("tsc.cmd", "\\")
                    } else {
                        ("tsc", "/")
                    };
                    above()
                        .position(|dir| dir.join("node_modules").join(".bin").join(tsc).is_file())
                        .map(|depth| {
                            format!(
                                "{}node_modules{slash}.bin{slash}tsc --noEmit --pretty false -p tsconfig.json",
                                format!("..{slash}").repeat(depth)
                            )
                        })
                        .ok_or("TypeScript is not installed here: no node_modules/.bin/tsc")
                }
            },
            Kind::Lint => match scripts.get("lint") {
                Some(lint) if lint.contains("--fix") || lint.contains("--write") => {
                    Err("the lint script rewrites files")
                }
                Some(_) => Ok(script("lint")),
                None => Err("no lint script in package.json"),
            },
            Kind::Test => match scripts.get("test") {
                Some(test) if !test.contains("no test specified") => Ok(script("test")),
                _ => Err("no test script in package.json"),
            },
        };
        match command {
            Ok(command) => checks.push(Check {
                kind: *kind,
                command,
                dir: project.clone(),
            }),
            Err(reason) => skipped.push((*kind, reason.to_owned())),
        }
    }
    Some((checks, skipped))
}

fn run_shown(
    check: &Check,
    when: &str,
    cancel: &AtomicBool,
    out: &mut TurnOutput<'_>,
) -> Result<Run, Cancelled> {
    let name = check.kind.name();
    let detail = format!("{} · {when}", check.command);
    let _ = out.status(&format!("Running {name} {when}"));
    let _ = out.event(
        "tool.started",
        json!({"name": name, "detail": detail, "harness": true}),
    );
    let run = run(check, cancel)?;
    let summary = match run.exit {
        _ if run.timed_out => "timed out".to_owned(),
        Some(0) => "passed".to_owned(),
        Some(code) => format!("exit {code}"),
        None => "did not start".to_owned(),
    };
    let _ = out.event(
        "tool.completed",
        json!({
            "name": name,
            "detail": detail,
            "ok": run.exit == Some(0),
            "duration_ms": run.millis,
            "summary": summary,
            "harness": true,
        }),
    );
    Ok(run)
}

fn run(check: &Check, cancel: &AtomicBool) -> Result<Run, Cancelled> {
    run_for(check, check.kind.timeout(), cancel)
}

fn run_for(check: &Check, timeout: Duration, cancel: &AtomicBool) -> Result<Run, Cancelled> {
    let started = Instant::now();
    let line = format!("{} 2>&1", check.command);
    let mut command = if cfg!(windows) {
        let mut command = Command::new("cmd");
        command.args(["/C", &line]);
        command
    } else {
        let mut command = Command::new("sh");
        command.args(["-c", &line]);
        command
    };
    command
        .current_dir(&check.dir)
        // Test runners and linters leave watch mode and prompts when CI is set.
        .env("CI", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return Ok(Run {
                exit: None,
                timed_out: false,
                truncated: false,
                output: error.to_string(),
                millis: 0,
            })
        }
    };
    let mut pipe = child.stdout.take();
    let kept = Arc::new(Mutex::new((Vec::new(), false)));
    let (ended, end) = mpsc::channel::<()>();
    let sink = Arc::clone(&kept);
    std::thread::spawn(move || {
        let mut chunk = [0_u8; 64 * 1024];
        // Keep draining past the cap so the command never blocks on a full pipe.
        while let Some(Ok(read)) = pipe.as_mut().map(|pipe| pipe.read(&mut chunk)) {
            if read == 0 {
                break;
            }
            let mut kept = sink.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let room = MAX_OUTPUT_BYTES.saturating_sub(kept.0.len()).min(read);
            kept.0.extend_from_slice(&chunk[..room]);
            kept.1 |= room < read;
        }
        drop(ended);
    });
    let deadline = started + timeout;
    let (exit, timed_out) = loop {
        if cancel.load(Ordering::Relaxed) {
            kill(&mut child);
            return Err(Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break (status.code(), false),
            Ok(None) if Instant::now() >= deadline => {
                kill(&mut child);
                break (None, true);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(_) => {
                kill(&mut child);
                break (None, false);
            }
        }
    };
    // A process the command left behind can hold the pipe open: do not wait for it.
    let _ = end.recv_timeout(Duration::from_secs(5));
    let (bytes, truncated) =
        std::mem::take(&mut *kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
    Ok(Run {
        exit,
        timed_out,
        truncated,
        output: strip_ansi(&String::from_utf8_lossy(&bytes)),
        millis: started.elapsed().as_millis() as u64,
    })
}

// The command is a shell that started a package manager that started the tool.
// Killing only the shell leaves the rest running and the pipe open.
fn kill(child: &mut Child) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", "--", &format!("-{}", child.id())])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\u{1b}' {
            out.push(ch);
            continue;
        }
        if chars.next() == Some('[') {
            for ch in chars.by_ref() {
                if ch.is_ascii_alphabetic() {
                    break;
                }
            }
        }
    }
    out
}

/// One compiler diagnostic from a line of `tsc` output, in either format:
/// `src/a.ts(3,5): error TS2322: ...` or `src/a.ts:3:5 - error TS2322: ...`.
/// A task runner may put its own prefix in front of the file. An error that
/// belongs to no file (`error TS5083: ...`) has an empty file and position.
fn diagnostic(line: &str) -> Option<Diagnostic> {
    let line = line.trim();
    let at = line.find("error TS")?;
    let (code, message) = line[at + "error ".len()..].split_once(": ")?;
    if code.len() < 3 || !code[2..].bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if line[..at].trim().is_empty() {
        return Some(Diagnostic {
            file: String::new(),
            position: String::new(),
            code: code.to_owned(),
            message: message.trim().to_owned(),
        });
    }
    let location = line[..at]
        .split_whitespace()
        .rev()
        .find(|part| *part != "-")?;
    let (file, position) = match location.strip_suffix("):") {
        Some(plain) => {
            let (file, position) = plain.rsplit_once('(')?;
            (file, position.to_owned())
        }
        None => {
            let (rest, column) = location.rsplit_once(':')?;
            let (file, row) = rest.rsplit_once(':')?;
            (file, format!("{row},{column}"))
        }
    };
    if file.is_empty()
        || !position
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b',')
    {
        return None;
    }
    Some(Diagnostic {
        file: file.trim_start_matches("./").to_owned(),
        position,
        code: code.to_owned(),
        message: message.trim().to_owned(),
    })
}

fn diagnostics(output: &str) -> Vec<Diagnostic> {
    output.lines().filter_map(diagnostic).collect()
}

fn compare(kind: Kind, before: &Run, after: &Run) -> Verdict {
    if after.timed_out {
        return Verdict::TimedOut(kind.timeout().as_secs());
    }
    match after.exit {
        Some(0) => return Verdict::Passed,
        None => return Verdict::NotStarted(tail(&after.output, 200)),
        Some(_) => {}
    }
    if kind == Kind::Typecheck && !before.truncated && !after.truncated {
        let now = diagnostics(&after.output);
        if !now.is_empty() {
            let mut known: BTreeMap<(String, String, String), usize> = BTreeMap::new();
            for old in diagnostics(&before.output) {
                *known.entry(old.identity()).or_default() += 1;
            }
            let total = now.len();
            let new: Vec<Diagnostic> = now
                .into_iter()
                .filter(|diagnostic| match known.get_mut(&diagnostic.identity()) {
                    Some(left) if *left > 0 => {
                        *left -= 1;
                        false
                    }
                    _ => true,
                })
                .collect();
            return if new.is_empty() {
                Verdict::StillFailing {
                    errors: Some(total),
                    exit: after.exit,
                }
            } else {
                Verdict::NewErrors { new, total }
            };
        }
    }
    if before.exit == Some(0) {
        Verdict::Regressed {
            exit: after.exit,
            tail: tail(&after.output, TAIL_BYTES),
        }
    } else {
        Verdict::StillFailing {
            errors: None,
            exit: after.exit,
        }
    }
}

fn tail(text: &str, bytes: usize) -> String {
    let text = text.trim();
    let mut start = text.len().saturating_sub(bytes);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_owned()
}

fn count(errors: usize) -> String {
    format!("{errors} error{}", if errors == 1 { "" } else { "s" })
}

fn exit_text(exit: Option<i32>) -> String {
    exit.map_or_else(|| "no exit code".to_owned(), |code| format!("exit {code}"))
}

fn feedback(checks: &[Check], verdicts: &[Verdict], round: usize) -> String {
    let mut text = String::from(
        "[TurnQ completion check] TurnQ ran this project's checks after your last edit. \
         The results below come from the real exit codes.\n",
    );
    for (check, verdict) in checks.iter().zip(verdicts) {
        let name = check.kind.name();
        let command = &check.command;
        match verdict {
            Verdict::NewErrors { new, total } => {
                text.push_str(&format!(
                    "\n{name} (`{command}`): FAILED. Not there before your edits ({} of {}):\n",
                    new.len(),
                    count(*total)
                ));
                for diagnostic in new.iter().take(MAX_LISTED) {
                    text.push_str(&format!("  {}\n", diagnostic.shown()));
                }
                if new.len() > MAX_LISTED {
                    text.push_str(&format!("  ... and {} more\n", new.len() - MAX_LISTED));
                }
            }
            Verdict::Regressed { exit, tail } => {
                text.push_str(&format!(
                    "\n{name} (`{command}`): FAILED ({}). It passed before your edits. The end of its output:\n{tail}\n",
                    exit_text(*exit)
                ));
            }
            Verdict::Passed => text.push_str(&format!("\n{name} (`{command}`): passed\n")),
            Verdict::StillFailing { .. } => text.push_str(&format!(
                "\n{name} (`{command}`): failing, but the same way as before your edits. Leave it.\n"
            )),
            Verdict::TimedOut(_) | Verdict::NotStarted(_) => {
                text.push_str(&format!("\n{name} (`{command}`): did not finish\n"))
            }
        }
    }
    text.push_str(&format!(
        "\nFix what your edits broke, then answer again. Do not delete or weaken tests, and do not hide errors \
         with `any`, `@ts-ignore` or lint disables. Report these checks only as they really ended. \
         (repair round {round} of {MAX_REPAIR_ROUNDS})"
    ));
    text
}

fn outcome(verdict: &Verdict) -> (&'static str, String) {
    match verdict {
        Verdict::Passed => ("passed", "passed".to_owned()),
        Verdict::NewErrors { new, total } => (
            "failed",
            format!("FAILED, {} new of {}", new.len(), count(*total)),
        ),
        Verdict::Regressed { exit, .. } => (
            "failed",
            format!(
                "FAILED, {}. It passed before this turn's edits",
                exit_text(*exit)
            ),
        ),
        Verdict::StillFailing {
            errors: Some(errors),
            ..
        } => (
            "failed",
            format!("failing, {}, none new in this turn", count(*errors)),
        ),
        Verdict::StillFailing { errors: None, exit } => (
            "failed",
            format!("failing, {}, as before this turn's edits", exit_text(*exit)),
        ),
        Verdict::TimedOut(seconds) => (
            "not_run",
            format!("not run to the end: timed out after {seconds} s"),
        ),
        Verdict::NotStarted(why) => ("not_run", format!("not run: {why}")),
    }
}

fn report(
    checks: &[Check],
    verdicts: &[Verdict],
    runs: &[Run],
    skipped: &[(Kind, String)],
) -> String {
    let mut text = String::from("\n\nChecks run by TurnQ after the last edit:\n");
    for ((check, verdict), run) in checks.iter().zip(verdicts).zip(runs) {
        text.push_str(&format!(
            "- {}: {} (`{}`, {:.1} s)\n",
            check.kind.name(),
            outcome(verdict).1,
            check.command,
            run.millis as f64 / 1000.0
        ));
    }
    for (kind, reason) in skipped {
        text.push_str(&format!("- {}: not run ({reason})\n", kind.name()));
    }
    text
}

fn report_json(
    checks: &[Check],
    verdicts: &[Verdict],
    runs: &[Run],
    skipped: &[(Kind, String)],
) -> Vec<Value> {
    let mut rows: Vec<Value> = checks
        .iter()
        .zip(verdicts)
        .zip(runs)
        .map(|((check, verdict), run)| {
            let (status, summary) = outcome(verdict);
            json!({
                "kind": check.kind.name(),
                "status": status,
                "summary": summary,
                "command": check.command,
                "exit_code": run.exit,
                "duration_ms": run.millis,
                "broken_by_the_turn": verdict.broken_by_the_turn(),
            })
        })
        .collect();
    rows.extend(skipped.iter().map(|(kind, reason)| {
        json!({"kind": kind.name(), "status": "not_run", "summary": format!("not run ({reason})")})
    }));
    rows
}

/// What the workspace looks like to git: the commit, the changed and untracked
/// files, and their sizes and times. `None` outside a git repository.
fn fingerprint(workspace: &Path) -> Option<String> {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .arg("-C")
            .arg(workspace)
            .args(args)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let top = PathBuf::from(git(&["rev-parse", "--show-toplevel"])?.trim());
    let mut print = git(&["rev-parse", "HEAD"])?;
    for entry in git(&["status", "--porcelain=v1", "-z", "--untracked-files=all"])?.split('\0') {
        print.push_str(entry);
        if let Some(meta) = entry
            .get(3..)
            .and_then(|path| fs::metadata(top.join(path)).ok())
        {
            let modified = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_nanos());
            print.push_str(&format!(" {} {modified}", meta.len()));
        }
        print.push('\n');
    }
    Some(print)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::events::OutputMode;
    #[cfg(unix)]
    use std::sync::atomic::AtomicU64;

    #[cfg(unix)]
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // Reports a type error for every marker it finds, the way tsc prints them.
    #[cfg(unix)]
    const FAKE_TSC: &str = r#"#!/bin/sh
[ -d .git ] && echo run >> .git/tsc-runs
status=0
for file in src/*.ts; do
  if grep -q TYPE_ERROR "$file"; then echo "$file(1,1): error TS2322: Type 'string' is not assignable to type 'number'."; status=2; fi
  if grep -q OLD_ERROR "$file"; then echo "$file(9,9): error TS2304: Cannot find name 'legacy'."; status=2; fi
done
exit $status
"#;

    #[cfg(unix)]
    struct Fixture {
        root: PathBuf,
    }

    #[cfg(unix)]
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "turnq-checks-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&root).unwrap();
            Self {
                root: root.canonicalize().unwrap(),
            }
        }

        /// A project with one clean file, one file with an old type error and a fake `tsc`.
        fn typescript() -> Self {
            use std::os::unix::fs::PermissionsExt;
            let fixture = Self::new();
            fixture.write("tsconfig.json", "{}");
            fixture.write("src/a.ts", "export const a = 1;\n");
            fixture.write("src/legacy.ts", "OLD_ERROR\n");
            fixture.write("node_modules/.bin/tsc", FAKE_TSC);
            let tsc = fixture.path("node_modules/.bin/tsc");
            fs::set_permissions(&tsc, fs::Permissions::from_mode(0o755)).unwrap();
            fixture
        }

        fn path(&self, relative: &str) -> PathBuf {
            self.root.join(relative)
        }

        fn write(&self, relative: &str, contents: &str) {
            let path = self.path(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }
    }

    #[cfg(unix)]
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn ended(exit: i32, output: &str) -> Run {
        Run {
            exit: Some(exit),
            timed_out: false,
            truncated: false,
            output: output.to_owned(),
            millis: 0,
        }
    }

    fn write_call(path: &str) -> Value {
        json!({"id": "w1", "function": {"name": "write_file", "arguments": json!({"path": path, "content": ""}).to_string()}})
    }

    /// One model edit as the session sees it: the check before the tool, the write, the result.
    #[cfg(unix)]
    fn edit(tracker: &mut Tracker, fixture: &Fixture, out: &mut TurnOutput<'_>, contents: &str) {
        let call = write_call("src/a.ts");
        tracker
            .before_tool(
                &Kind::ALL,
                &fixture.root,
                &call,
                &AtomicBool::new(false),
                out,
            )
            .unwrap();
        fixture.write("src/a.ts", contents);
        tracker.after_tool(
            &call,
            &json!({"role": "tool", "content": "{\"bytes_written\":1}"}),
        );
    }

    #[cfg(unix)]
    fn answer(
        tracker: &mut Tracker,
        fixture: &Fixture,
        out: &mut TurnOutput<'_>,
    ) -> Option<String> {
        tracker
            .at_final_answer(&fixture.root, true, &AtomicBool::new(false), out)
            .unwrap()
    }

    #[test]
    fn reads_both_tsc_formats_and_a_task_runner_prefix() {
        let plain = diagnostic(
            "src/a.ts(3,5): error TS2322: Type 'string' is not assignable to type 'number'.",
        )
        .unwrap();
        assert_eq!(
            (
                plain.file.as_str(),
                plain.position.as_str(),
                plain.code.as_str()
            ),
            ("src/a.ts", "3,5", "TS2322")
        );
        let pretty = diagnostic("./src/b.ts:10:2 - error TS2304: Cannot find name 'x'.").unwrap();
        assert_eq!(
            (
                pretty.file.as_str(),
                pretty.position.as_str(),
                pretty.message.as_str()
            ),
            ("src/b.ts", "10,2", "Cannot find name 'x'.")
        );
        let prefixed = diagnostic("@app/web:typecheck: src/c.tsx(1,1): error TS7006: Parameter 'a' implicitly has an 'any' type.").unwrap();
        assert_eq!(prefixed.file, "src/c.tsx");
        let global = diagnostic("error TS5083: Cannot read file 'tsconfig.json'.").unwrap();
        assert_eq!(
            global.shown(),
            "error TS5083: Cannot read file 'tsconfig.json'."
        );
        assert!(diagnostic("Found 2 errors in 1 file.").is_none());
        assert_eq!(
            strip_ansi("\u{1b}[96msrc/a.ts\u{1b}[0m:1:2"),
            "src/a.ts:1:2"
        );
    }

    #[test]
    fn only_errors_that_were_not_there_before_count_as_new() {
        let before = ended(2, "src/a.ts(3,5): error TS2322: bad\n");
        let moved = ended(2, "src/a.ts(9,5): error TS2322: bad\n");
        assert!(matches!(
            compare(Kind::Typecheck, &before, &moved),
            Verdict::StillFailing {
                errors: Some(1),
                ..
            }
        ));
        let more = ended(
            2,
            "src/a.ts(9,5): error TS2322: bad\nsrc/a.ts(12,1): error TS2304: new\nsrc/a.ts(14,1): error TS2322: bad\n",
        );
        match compare(Kind::Typecheck, &before, &more) {
            Verdict::NewErrors { new, total } => {
                assert_eq!(total, 3);
                let new: Vec<_> = new
                    .iter()
                    .map(|d| (d.position.as_str(), d.code.as_str()))
                    .collect();
                assert_eq!(new, [("12,1", "TS2304"), ("14,1", "TS2322")]);
            }
            _ => panic!("the second TS2322 and the TS2304 are new"),
        }
        assert!(matches!(
            compare(Kind::Typecheck, &before, &ended(0, "")),
            Verdict::Passed
        ));
    }

    #[test]
    fn lint_and_tests_compare_exit_codes() {
        let (pass, fail) = (ended(0, ""), ended(1, "1 failing"));
        assert!(matches!(
            compare(Kind::Test, &pass, &fail),
            Verdict::Regressed { exit: Some(1), .. }
        ));
        assert!(matches!(
            compare(Kind::Lint, &fail, &fail),
            Verdict::StillFailing { errors: None, .. }
        ));
        assert!(matches!(compare(Kind::Lint, &fail, &pass), Verdict::Passed));
        let hung = Run {
            exit: None,
            timed_out: true,
            ..ended(0, "")
        };
        assert!(matches!(
            compare(Kind::Test, &pass, &hung),
            Verdict::TimedOut(300)
        ));
        // A type check that fails without a diagnostic it can read is judged by its exit code.
        let unreadable = ended(127, "sh: tsc: command not found");
        assert!(matches!(
            compare(Kind::Typecheck, &pass, &unreadable),
            Verdict::Regressed {
                exit: Some(127),
                ..
            }
        ));
        let config = ended(1, "error TS5083: Cannot read file 'tsconfig.json'.");
        assert!(matches!(
            compare(Kind::Typecheck, &fail, &config),
            Verdict::NewErrors { total: 1, .. }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn plans_the_scripts_of_the_nearest_typescript_project() {
        let fixture = Fixture::new();
        fixture.write("pnpm-lock.yaml", "");
        fixture.write("packages/app/tsconfig.json", "{}");
        fixture.write(
            "packages/app/package.json",
            r#"{"scripts":{"typecheck":"tsc --noEmit","lint":"eslint .","test":"vitest"}}"#,
        );
        let (checks, skipped) = plan(
            &fixture.root,
            &fixture.path("packages/app/src/a.ts"),
            &Kind::ALL,
        )
        .unwrap();
        let commands: Vec<_> = checks.iter().map(|check| check.command.as_str()).collect();
        assert_eq!(
            commands,
            ["pnpm run typecheck", "pnpm run lint", "pnpm run test"]
        );
        assert!(checks
            .iter()
            .all(|check| check.dir == fixture.path("packages/app")));
        assert!(skipped.is_empty());
        assert!(plan(&fixture.root, &fixture.path("docs/guide.md"), &Kind::ALL).is_none());
        let only = plan(
            &fixture.root,
            &fixture.path("packages/app/a.ts"),
            &[Kind::Lint],
        )
        .unwrap();
        assert_eq!(only.0.len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn falls_back_to_the_installed_tsc_and_says_what_it_cannot_run() {
        let fixture = Fixture::new();
        fixture.write("tsconfig.json", "{}");
        fixture.write(
            "package.json",
            r#"{"scripts":{"lint":"eslint . --fix","test":"echo \"Error: no test specified\" && exit 1"}}"#,
        );
        let (checks, skipped) = plan(&fixture.root, &fixture.path("src/a.ts"), &Kind::ALL).unwrap();
        assert!(checks.is_empty());
        let reasons: Vec<_> = skipped.iter().map(|(_, reason)| reason.as_str()).collect();
        assert_eq!(
            reasons,
            [
                "TypeScript is not installed here: no node_modules/.bin/tsc",
                "the lint script rewrites files",
                "no test script in package.json",
            ]
        );
        fixture.write("node_modules/.bin/tsc", "");
        fixture.write("packages/x/tsconfig.json", "{}");
        let (checks, _) = plan(
            &fixture.root,
            &fixture.path("packages/x/src/a.ts"),
            &[Kind::Typecheck],
        )
        .unwrap();
        assert_eq!(
            checks[0].command,
            "../../node_modules/.bin/tsc --noEmit --pretty false -p tsconfig.json"
        );
        let (checks, _) =
            plan(&fixture.root, &fixture.path("src/a.ts"), &[Kind::Typecheck]).unwrap();
        assert_eq!(
            checks[0].command,
            "node_modules/.bin/tsc --noEmit --pretty false -p tsconfig.json"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_turn_that_breaks_the_type_check_is_sent_back_and_the_old_error_is_not_blamed() {
        let fixture = Fixture::typescript();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn();
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        let repair =
            answer(&mut tracker, &fixture, &mut out).expect("the new error goes back to the model");
        assert!(repair.contains(
            "src/a.ts(1,1): error TS2322: Type 'string' is not assignable to type 'number'."
        ));
        assert!(repair.contains("FAILED. Not there before your edits (1 of 2 errors):"));
        assert!(!repair.contains("TS2304"), "{repair}");
        assert!(repair.contains("repair round 1 of 2"));

        edit(&mut tracker, &fixture, &mut out, "export const a = 2;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains("Checks run by TurnQ after the last edit:"),
            "{report}"
        );
        assert!(
            report.contains(
                "- typecheck: failing, 1 error, none new in this turn (`node_modules/.bin/tsc"
            ),
            "{report}"
        );
        assert!(
            report.contains("- lint: not run (no lint script in package.json)"),
            "{report}"
        );
        assert!(
            report.contains("- test: not run (no test script in package.json)"),
            "{report}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn repair_rounds_are_bounded_and_the_failure_is_reported() {
        let fixture = Fixture::typescript();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn();
        for round in 1..=MAX_REPAIR_ROUNDS {
            edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
            let repair = answer(&mut tracker, &fixture, &mut out).expect("sent back");
            assert!(repair.contains(&format!("repair round {round} of {MAX_REPAIR_ROUNDS}")));
        }
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains("- typecheck: FAILED, 1 new of 2 errors"),
            "{report}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_answer_that_changes_nothing_ends_the_turn_and_a_turn_without_edits_reports_nothing() {
        let fixture = Fixture::typescript();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn();
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_some());
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert_eq!(report.matches("Checks run by TurnQ").count(), 1);
        assert!(
            report.contains("- typecheck: FAILED, 1 new of 2 errors"),
            "{report}"
        );

        // With no step left the failure is reported at once.
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 2);
        tracker.begin_turn();
        fixture.write("src/a.ts", "export const a = 1;\n");
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        let ended = tracker
            .at_final_answer(&fixture.root, false, &AtomicBool::new(false), &mut out)
            .unwrap();
        assert!(ended.is_none());
        drop(out);
        assert!(String::from_utf8(written)
            .unwrap()
            .contains("- typecheck: FAILED"));
    }

    #[cfg(unix)]
    #[test]
    fn an_unchanged_git_workspace_reuses_the_last_results_as_the_next_before() {
        let fixture = Fixture::typescript();
        fixture.write(".gitignore", "node_modules\n");
        let git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(&fixture.root)
                .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
                .args(args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?}");
        };
        git(&["init", "-q"]);
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "fixture"]);
        let runs = || {
            fs::read_to_string(fixture.path(".git/tsc-runs")).map_or(0, |log| log.lines().count())
        };
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();

        tracker.begin_turn();
        edit(&mut tracker, &fixture, &mut out, "export const a = 2;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(runs(), 2, "before the edit and after it");

        tracker.begin_turn();
        edit(&mut tracker, &fixture, &mut out, "export const a = 3;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(runs(), 3, "the last results stand in for before");

        // Someone else broke a file between the turns: that is not this turn's error.
        fixture.write("src/other.ts", "TYPE_ERROR\n");
        tracker.begin_turn();
        edit(&mut tracker, &fixture, &mut out, "export const a = 4;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(runs(), 5, "a changed workspace is measured again");
    }

    #[test]
    fn an_edit_of_documentation_is_not_an_edit_to_check() {
        assert_eq!(
            edit_target(&write_call("src/a.ts")).as_deref(),
            Some("src/a.ts")
        );
        assert_eq!(
            edit_target(&write_call("package.json")).as_deref(),
            Some("package.json")
        );
        assert!(edit_target(&write_call("README.md")).is_none());
        assert!(edit_target(&write_call("docs/NOTES.TXT")).is_none());
        let read =
            json!({"function": {"name": "read_file", "arguments": "{\"path\":\"src/a.ts\"}"}});
        assert!(edit_target(&read).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn a_check_that_hangs_is_stopped_with_everything_it_started() {
        let fixture = Fixture::new();
        let check = Check {
            kind: Kind::Test,
            // The background shell keeps the output pipe open after its parent is gone.
            command: "(sleep 30; echo late) & echo started; sleep 30".to_owned(),
            dir: fixture.root.clone(),
        };
        let started = Instant::now();
        let run = run_for(&check, Duration::from_millis(300), &AtomicBool::new(false))
            .unwrap_or_else(|Cancelled| panic!("not cancelled"));
        assert!(run.timed_out && run.exit.is_none());
        assert_eq!(run.output.trim(), "started");
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "the pipe closed because the whole process group was killed"
        );
        assert!(matches!(
            compare(Kind::Test, &ended(0, ""), &run),
            Verdict::TimedOut(300)
        ));

        let cancelled = run_for(&check, Duration::from_secs(30), &AtomicBool::new(true));
        assert!(cancelled.is_err());
        assert!(started.elapsed() < Duration::from_secs(8));
    }

    #[cfg(unix)]
    #[test]
    fn a_check_that_ran_out_of_time_is_not_started_again() {
        let fixture = Fixture::typescript();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        let (checks, _) = plan(&fixture.root, &fixture.path("src/a.ts"), &Kind::ALL).unwrap();
        tracker.slow.push(checks[0].clone());
        tracker.begin_turn();
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains(
                "- typecheck: not run (it did not finish in 180 s earlier in this session)"
            ),
            "{report}"
        );
    }
}
