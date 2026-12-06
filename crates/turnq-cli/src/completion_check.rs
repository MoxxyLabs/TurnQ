//! Completion check. When a turn changes files in a TypeScript project, TurnQ
//! itself runs the project's type check, lint and tests before it accepts the
//! answer. What the turn broke goes back to the model for a bounded number of
//! repair rounds, and the answer ends with each check's result taken from its
//! real exit code.
use crate::coding_tools;
use crate::config::Profile;
use crate::events::TurnOutput;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_REPAIR_ROUNDS: usize = 2;
const MAX_PROJECTS: usize = 8;
const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_LISTED: usize = 20;
const TAIL_BYTES: usize = 2_000;
const SLOW_SNAPSHOT: Duration = Duration::from_secs(3);
// What a turn may spend, before it changes anything, on learning which checks already fail.
const BEFORE_BUDGET: Duration = Duration::from_secs(30);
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

    fn limit(self) -> Duration {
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

/// What a profile asks for: the checks to run, how long one of them may take,
/// and how long a turn may run them before it changes anything.
#[derive(Clone, Default)]
pub(crate) struct Settings {
    kinds: Vec<Kind>,
    limit: Option<Duration>,
    before: Duration,
}

impl Settings {
    /// Without the option, a coding profile runs every check.
    pub(crate) fn of(profile: &Profile) -> Self {
        let kinds = match &profile.completion_check {
            None if profile.coding_tools => Kind::ALL.to_vec(),
            None | Some(Setting::Enabled(false)) => Vec::new(),
            Some(Setting::Enabled(true)) => Kind::ALL.to_vec(),
            Some(Setting::Only(kinds)) => kinds.clone(),
        };
        Self {
            kinds,
            limit: profile
                .completion_check_timeout_secs
                .map(Duration::from_secs),
            before: profile
                .completion_check_before_secs
                .map_or(BEFORE_BUDGET, Duration::from_secs),
        }
    }

    fn limit(&self, kind: Kind) -> Duration {
        self.limit.unwrap_or_else(|| kind.limit())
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
    // It finished before the turn and runs out of time after it.
    Hangs {
        seconds: u64,
        before_millis: u64,
    },
    // Failing, with no result from before the turn to compare with. `told` once
    // the model has seen it and left it.
    Unknown {
        exit: Option<i32>,
        errors: Vec<Diagnostic>,
        tail: String,
        told: bool,
    },
    StillFailing {
        errors: Option<usize>,
        exit: Option<i32>,
    },
    TimedOut(u64),
    NotStarted(String),
}

impl Verdict {
    /// `None` when the check fails and nothing says whether the turn caused it.
    fn broken_by_the_turn(&self) -> Option<bool> {
        match self {
            Verdict::NewErrors { .. } | Verdict::Regressed { .. } | Verdict::Hangs { .. } => {
                Some(true)
            }
            Verdict::Unknown { .. } => None,
            _ => Some(false),
        }
    }

    fn goes_back(&self) -> bool {
        match self {
            Verdict::Unknown { told, .. } => !told,
            verdict => verdict.broken_by_the_turn() == Some(true),
        }
    }
}

/// What a tool call can do to the files.
enum Effect {
    None,
    Edit(String),
    Command(String),
    // An MCP tool: what it changed shows only afterwards.
    Other,
}

impl Effect {
    fn of(call: &Value) -> Self {
        let argument = |name: &str| {
            let arguments: Value =
                serde_json::from_str(call["function"]["arguments"].as_str()?).ok()?;
            arguments[name].as_str().map(str::to_owned)
        };
        match call["function"]["name"].as_str() {
            None | Some("read_file" | "glob" | "grep") => Effect::None,
            Some("edit_file" | "write_file") => match argument("path") {
                Some(path) if !is_documentation(Path::new(&path)) => Effect::Edit(path),
                _ => Effect::None,
            },
            Some("run_command") => argument("command").map_or(Effect::Other, Effect::Command),
            Some(_) => Effect::Other,
        }
    }
}

/// No check reads documentation, so a change there starts none.
fn is_documentation(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            DOC_EXTENSIONS
                .iter()
                .any(|doc| doc.eq_ignore_ascii_case(extension))
        })
}

/// What a check gave before the turn changed its project.
#[derive(Clone)]
enum Before {
    // The change was seen only after it happened, or the check did not fit
    // the time a turn has before it changes anything.
    Missing,
    Measured(Run),
    // The turn's own first check, taken after a change.
    Late(Run),
}

struct Project {
    dir: PathBuf,
    checks: Vec<Check>,
    skipped: Vec<(Kind, String)>,
    // One per check.
    before: Vec<Before>,
    after: Vec<Run>,
    dirty: bool,
    ran: bool,
}

struct Turn {
    settings: Settings,
    projects: Vec<Project>,
    // Projects past MAX_PROJECTS: named in the report, not checked.
    left_out: Vec<PathBuf>,
    // The workspace as the last tool call left it.
    seen: Option<Snapshot>,
    rounds: usize,
    // Time still allowed for checks before a change.
    left: Duration,
}

impl Turn {
    /// The turn's entry for a project, made on first use, and whether it is new.
    fn project(
        &mut self,
        root: &Path,
        dir: &Path,
        slow: &[(Check, Duration)],
    ) -> Option<(&mut Project, bool)> {
        if let Some(index) = self.projects.iter().position(|project| project.dir == dir) {
            return Some((&mut self.projects[index], false));
        }
        if self.projects.len() == MAX_PROJECTS {
            if !self.left_out.iter().any(|left| left == dir) {
                self.left_out.push(dir.to_path_buf());
            }
            return None;
        }
        let (mut checks, mut skipped) = plan(root, dir, &self.settings.kinds);
        checks.retain(|check| {
            let limit = self.settings.limit(check.kind);
            let slow = slow
                .iter()
                .any(|(tried, had)| tried == check && *had >= limit);
            if slow {
                skipped.push((
                    check.kind,
                    format!(
                        "it did not finish in {} s earlier in this session",
                        limit.as_secs()
                    ),
                ));
            }
            !slow
        });
        self.projects.push(Project {
            dir: dir.to_path_buf(),
            before: vec![Before::Missing; checks.len()],
            checks,
            skipped,
            after: Vec::new(),
            dirty: false,
            ran: false,
        });
        self.projects.last_mut().map(|project| (project, true))
    }
}

struct Carried {
    dir: PathBuf,
    snapshot: Snapshot,
    runs: Vec<(Check, Run)>,
}

#[derive(Default)]
pub(crate) struct Tracker {
    turn: Option<Turn>,
    // The last results of each project and the workspace they were measured on.
    // An unchanged workspace makes them a later "before" without running anything.
    carried: Vec<Carried>,
    // Checks that ran out of time, with the limit they had. They are not started
    // again in this session unless the limit is raised.
    slow: Vec<(Check, Duration)>,
    // Checks stopped before a change, with the time they had. They are started
    // before a change again only when a turn has more time than that left.
    unmeasured: Vec<(Check, Duration)>,
    // `git status` was slow here once, so commands are judged by their text.
    blind: bool,
}

impl Tracker {
    pub(crate) fn begin_turn(&mut self, settings: Settings) {
        self.turn = (!settings.kinds.is_empty()).then(|| Turn {
            left: settings.before,
            settings,
            projects: Vec::new(),
            left_out: Vec::new(),
            seen: None,
            rounds: 0,
        });
    }

    /// Before a tool call. What "before" means has to be measured while the
    /// files are still untouched: always ahead of a file edit, and ahead of a
    /// command that reads like one that changes files.
    pub(crate) fn before_tool(
        &mut self,
        workspace: &Path,
        call: &Value,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Cancelled> {
        let Some(mut turn) = self.turn.take() else {
            return Ok(());
        };
        let result = self.prepare(&mut turn, workspace, call, cancel, out);
        self.turn = Some(turn);
        result
    }

    fn prepare(
        &mut self,
        turn: &mut Turn,
        workspace: &Path,
        call: &Value,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Cancelled> {
        let Ok(root) = workspace.canonicalize() else {
            return Ok(());
        };
        let effect = Effect::of(call);
        let ahead = match &effect {
            Effect::None => return Ok(()),
            Effect::Edit(path) => edited_project(&root, path).into_iter().collect(),
            Effect::Command(command) if may_change_files(command) => {
                mentioned_projects(&root, command)
            }
            Effect::Command(_) | Effect::Other => Vec::new(),
        };
        let settings = turn.settings.clone();
        let mut left = turn.left;
        for dir in ahead {
            let Some((project, new)) = turn.project(&root, &dir, &self.slow) else {
                continue;
            };
            if new {
                self.measure(workspace, &settings, project, &mut left, cancel, out)?;
                // The checks may have written files of their own.
                turn.seen = None;
            }
        }
        turn.left = left;
        if !matches!(effect, Effect::Edit(_)) && turn.seen.is_none() {
            turn.seen = self.snapshot(workspace);
        }
        Ok(())
    }

    fn measure(
        &mut self,
        workspace: &Path,
        settings: &Settings,
        project: &mut Project,
        left: &mut Duration,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<(), Cancelled> {
        let known = self.snapshot(workspace).map_or_else(Vec::new, |now| {
            self.carried
                .iter()
                .find(|carried| carried.dir == project.dir && carried.snapshot == now)
                .map_or_else(Vec::new, |carried| carried.runs.clone())
        });
        let mut ran = false;
        let mut index = 0;
        while index < project.checks.len() {
            let check = &project.checks[index];
            if let Some((_, run)) = known.iter().find(|(carried, _)| carried == check) {
                project.before[index] = Before::Measured(run.clone());
                index += 1;
                continue;
            }
            // The model waits while this runs, so it gets what is left of the turn's
            // time and is not started when that has already proved too short for it.
            let allowed = settings.limit(check.kind).min(*left);
            let hopeless = self
                .unmeasured
                .iter()
                .any(|(tried, had)| tried == check && *had >= allowed);
            if allowed < Duration::from_secs(1) || hopeless {
                index += 1;
                continue;
            }
            let run = run_shown(check, allowed, "before the edit", cancel, out)?;
            ran = true;
            *left = left.saturating_sub(Duration::from_millis(run.millis));
            if run.timed_out {
                self.unmeasured.push((check.clone(), allowed));
                index += 1;
            } else if run.exit.is_none() {
                let check = project.checks.remove(index);
                project.before.remove(index);
                project.skipped.push((
                    check.kind,
                    format!("it could not start: {}", tail(&run.output, 200)),
                ));
            } else {
                project.before[index] = Before::Measured(run);
                index += 1;
            }
        }
        if ran {
            if let Some(snapshot) = self.snapshot(workspace) {
                let runs = project.checks.iter().zip(&project.before);
                let runs = runs.filter_map(|(check, before)| match before {
                    Before::Measured(run) => Some((check.clone(), run.clone())),
                    _ => None,
                });
                self.carry(&snapshot, &project.dir, runs.collect());
            }
        }
        Ok(())
    }

    fn carry(&mut self, snapshot: &Snapshot, dir: &Path, runs: Vec<(Check, Run)>) {
        self.carried.retain(|carried| carried.dir != dir);
        self.carried.push(Carried {
            dir: dir.to_path_buf(),
            snapshot: snapshot.clone(),
            runs,
        });
    }

    fn snapshot(&mut self, workspace: &Path) -> Option<Snapshot> {
        if self.blind {
            return None;
        }
        let started = Instant::now();
        let snapshot = Snapshot::take(workspace);
        self.blind = started.elapsed() > SLOW_SNAPSHOT;
        snapshot
    }

    /// After a tool call: which projects it changed.
    pub(crate) fn after_tool(&mut self, workspace: &Path, call: &Value, message: &Value) {
        let Some(mut turn) = self.turn.take() else {
            return;
        };
        self.note(&mut turn, workspace, call, message);
        self.turn = Some(turn);
    }

    fn note(&mut self, turn: &mut Turn, workspace: &Path, call: &Value, message: &Value) {
        let Ok(root) = workspace.canonicalize() else {
            return;
        };
        let touched: Vec<PathBuf> = match Effect::of(call) {
            Effect::None => return,
            Effect::Edit(path) => {
                let failed = message["content"]
                    .as_str()
                    .and_then(|content| serde_json::from_str::<Value>(content).ok())
                    .is_some_and(|result| result.get("error").is_some());
                if failed {
                    return;
                }
                edited_project(&root, &path).into_iter().collect()
            }
            effect => {
                let earlier = turn.seen.take();
                turn.seen = self.snapshot(workspace);
                match (&earlier, &turn.seen) {
                    (Some(earlier), Some(now)) => {
                        let mut dirs = Vec::new();
                        for path in now.changed_since(earlier, workspace) {
                            if is_documentation(&path) {
                                continue;
                            }
                            if let Some(dir) = project_dir(&root, &path) {
                                if !dirs.contains(&dir) {
                                    dirs.push(dir);
                                }
                            }
                        }
                        dirs
                    }
                    // Outside git nothing shows what changed, so the command is judged
                    // by its text. In a repair round any command may be the repair.
                    _ => match effect {
                        Effect::Command(_) if turn.rounds > 0 => turn
                            .projects
                            .iter()
                            .map(|project| project.dir.clone())
                            .collect(),
                        Effect::Command(command) if may_change_files(&command) => {
                            mentioned_projects(&root, &command)
                        }
                        _ => Vec::new(),
                    },
                }
            }
        };
        for dir in touched {
            if let Some((project, _)) = turn.project(&root, &dir, &self.slow) {
                project.dirty = true;
            }
        }
    }

    /// The command that runs the tests of the project in `workspace`, when it has
    /// any: the test check this turn already planned for a changed project, else
    /// what the workspace root holds. Nothing runs here.
    pub(crate) fn test_command(&self, workspace: &Path) -> Option<String> {
        let planned = self
            .turn
            .iter()
            .flat_map(|turn| &turn.projects)
            .find_map(|project| {
                project
                    .checks
                    .iter()
                    .find(|check| check.kind == Kind::Test)
                    .map(|check| check.command.clone())
            });
        planned.or_else(|| ready_test(workspace))
    }

    /// At a final answer. `Some` is a message that sends the model back to
    /// repair what the turn broke. `None` ends the turn, with the report written.
    pub(crate) fn at_final_answer(
        &mut self,
        workspace: &Path,
        can_repair: bool,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<String>, Cancelled> {
        let Some(mut turn) = self.turn.take() else {
            return Ok(None);
        };
        let result = self.conclude(&mut turn, workspace, can_repair, cancel, out);
        self.turn = Some(turn);
        result
    }

    fn conclude(
        &mut self,
        turn: &mut Turn,
        workspace: &Path,
        can_repair: bool,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Option<String>, Cancelled> {
        let fresh = turn.projects.iter().any(|project| project.dirty);
        if !fresh && !turn.projects.iter().any(|project| project.ran) {
            return Ok(None);
        }
        let Ok(root) = workspace.canonicalize() else {
            return Ok(None);
        };
        let settings = turn.settings.clone();
        if fresh {
            for project in turn.projects.iter_mut().filter(|project| project.dirty) {
                let mut runs = Vec::with_capacity(project.checks.len());
                for (index, check) in project.checks.iter().enumerate() {
                    let limit = settings.limit(check.kind);
                    // With a "before" that finished, running out of time is the turn's doing.
                    // Without one the check is just too slow here, and is not started again.
                    let unmeasured = matches!(project.before[index], Before::Missing);
                    let stuck = project.after.get(index);
                    let run = match stuck.filter(|run| run.timed_out && unmeasured) {
                        Some(run) => run.clone(),
                        None => {
                            let run = run_shown(check, limit, "after the last edit", cancel, out)?;
                            if run.timed_out && unmeasured {
                                self.slow.push((check.clone(), limit));
                            }
                            run
                        }
                    };
                    runs.push(run);
                }
                project.after = runs;
                project.dirty = false;
                project.ran = true;
            }
            turn.seen = None;
            if let Some(snapshot) = self.snapshot(workspace) {
                for project in turn.projects.iter().filter(|project| project.ran) {
                    let runs = project.checks.iter().zip(&project.after);
                    let runs = runs.filter(|(_, run)| !run.timed_out && run.exit.is_some());
                    let runs = runs.map(|(check, run)| (check.clone(), run.clone()));
                    self.carry(&snapshot, &project.dir, runs.collect());
                }
            }
        }
        let judged: Vec<(&Project, Vec<Verdict>)> = turn
            .projects
            .iter()
            .filter(|project| project.ran)
            .map(|project| {
                let verdicts = project
                    .checks
                    .iter()
                    .zip(&project.after)
                    .enumerate()
                    .map(|(index, (check, after))| {
                        let (before, late) = match &project.before[index] {
                            Before::Missing => (None, false),
                            Before::Measured(run) => (Some(run), false),
                            Before::Late(run) => (Some(run), true),
                        };
                        let limit = settings.limit(check.kind);
                        compare(check.kind, before, late, after, limit)
                    })
                    .collect();
                (project, verdicts)
            })
            .collect();
        let goes_back = judged
            .iter()
            .any(|(_, verdicts)| verdicts.iter().any(Verdict::goes_back));
        if goes_back && fresh && can_repair && turn.rounds < MAX_REPAIR_ROUNDS {
            let round = turn.rounds + 1;
            let failed: Vec<String> = judged
                .iter()
                .flat_map(|(project, verdicts)| {
                    project
                        .checks
                        .iter()
                        .zip(verdicts)
                        .filter(|(_, verdict)| verdict.goes_back())
                        .map(|(check, verdict)| {
                            format!(
                                "{}: {}",
                                label(&root, project, check.kind),
                                outcome(verdict).1
                            )
                        })
                })
                .collect();
            let rows = report_json(&root, &judged, &[]);
            let message = feedback(&root, &judged, round);
            turn.rounds = round;
            // A failure with no "before" goes back once. From here on this check is
            // compared with what the model was just shown, so only what is new returns.
            for project in turn.projects.iter_mut().filter(|project| project.ran) {
                for (before, after) in project.before.iter_mut().zip(&project.after) {
                    let ended = !after.timed_out && after.exit.is_some();
                    if matches!(before, Before::Missing) && ended {
                        *before = Before::Late(after.clone());
                    }
                }
            }
            let _ = out.status("Checks failed, sent back to the model");
            let _ = out.event(
                "checks.failed",
                json!({"repair_round": round, "checks": rows}),
            );
            // The answer is already on the screen, so say there that it did not stand.
            let _ = out.text(&format!(
                "\n\nTurnQ did not accept this answer. {}. Sent back to the model, repair round {round} of {MAX_REPAIR_ROUNDS}.\n\n",
                failed.join("; ")
            ));
            return Ok(Some(message));
        }
        let _ = out.event(
            "checks.completed",
            json!({
                "repair_rounds": turn.rounds,
                "checks": report_json(&root, &judged, &turn.left_out),
            }),
        );
        let _ = out.text(&report(&root, &judged, &turn.left_out));
        Ok(None)
    }
}

fn edited_project(root: &Path, path: &str) -> Option<PathBuf> {
    let path = coding_tools::resolve_workspace_path(root, path, false).ok()?;
    project_dir(root, &path)
}

/// The TypeScript project a path belongs to: the nearest directory, up to the
/// workspace root, with a tsconfig.json or a type check script.
fn project_dir(root: &Path, path: &Path) -> Option<PathBuf> {
    let mut dir = if path.is_dir() { path } else { path.parent()? };
    loop {
        if !dir.starts_with(root) {
            return None;
        }
        if dir.join("tsconfig.json").is_file() || typecheck_script(&scripts(dir)).is_some() {
            return Some(dir.to_path_buf());
        }
        if dir == root {
            return None;
        }
        dir = dir.parent()?;
    }
}

/// The projects of the paths a shell command names, or the project of the
/// workspace root when it names none.
fn mentioned_projects(root: &Path, command: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for word in command.split(|ch: char| ch.is_whitespace() || "\"'`;|&()<>=,".contains(ch)) {
        if word.is_empty() || word.starts_with('-') {
            continue;
        }
        let named = root.join(word);
        // A file the command is about to create has only its directory so far.
        let Some(path) = [Some(named.as_path()), named.parent()]
            .into_iter()
            .flatten()
            .find_map(|path| path.canonicalize().ok())
        else {
            continue;
        };
        if let Some(dir) = project_dir(root, &path) {
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    if dirs.is_empty() {
        dirs.extend(project_dir(root, root));
    }
    dirs
}

/// Whether a shell command reads like one that changes files. This only decides
/// whether "before" is measured ahead of the command. What a command really
/// changed is read from git afterwards.
fn may_change_files(command: &str) -> bool {
    for (at, _) in command.match_indices('>') {
        let arrow = command[..at].ends_with(['=', '-', '>']);
        let target = command[at + 1..].trim_start_matches('>').trim_start();
        if !arrow
            && !target.is_empty()
            && !target.starts_with('&')
            && !target.starts_with("/dev/null")
        {
            return true;
        }
    }
    let words: Vec<&str> = command
        .split(|ch: char| ch.is_whitespace() || "\"'`;|&()".contains(ch))
        .filter(|word| !word.is_empty())
        .collect();
    words.iter().enumerate().any(|(at, word)| {
        let rest = &words[at + 1..];
        let next = rest
            .iter()
            .find(|word| !word.starts_with('-'))
            .copied()
            .unwrap_or_default();
        match word.rsplit('/').next().unwrap_or(word) {
            "mv" | "cp" | "rm" | "touch" | "tee" | "patch" | "truncate" | "ln" | "rmdir"
            | "codemod" | "jscodeshift" | "--fix" | "--write" | "--apply" => true,
            "sed" | "gsed" | "perl" | "ruby" => rest.iter().any(|flag| {
                flag.starts_with("-i") || flag.starts_with("-pi") || *flag == "--in-place"
            }),
            "git" => matches!(
                next,
                "apply"
                    | "am"
                    | "checkout"
                    | "restore"
                    | "reset"
                    | "stash"
                    | "merge"
                    | "rebase"
                    | "revert"
                    | "cherry-pick"
                    | "pull"
                    | "switch"
                    | "clean"
                    | "mv"
                    | "rm"
            ),
            "npm" | "pnpm" | "yarn" | "bun" => matches!(
                next,
                "install"
                    | "i"
                    | "add"
                    | "remove"
                    | "rm"
                    | "uninstall"
                    | "un"
                    | "update"
                    | "up"
                    | "upgrade"
                    | "ci"
                    | "dedupe"
                    | "link"
                    | "unlink"
            ),
            name => name.starts_with("--fix="),
        }
    })
}

/// The workspace as git sees it: the commit, and every changed or untracked
/// file with its state, size and time. `None` outside a git repository.
#[derive(Clone, PartialEq)]
struct Snapshot {
    top: PathBuf,
    head: String,
    files: BTreeMap<String, (String, String)>,
}

fn git(workspace: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(args)
        // Reading the state must not rewrite the index of the user's repository.
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

fn stamp(path: &Path) -> String {
    fs::metadata(path).map_or_else(
        |_| String::new(),
        |meta| {
            let modified = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_nanos());
            format!("{} {modified}", meta.len())
        },
    )
}

impl Snapshot {
    fn take(workspace: &Path) -> Option<Self> {
        let top = PathBuf::from(git(workspace, &["rev-parse", "--show-toplevel"])?.trim_end());
        let top = top.canonicalize().unwrap_or(top);
        // A repository without a commit has no HEAD yet.
        let head =
            git(workspace, &["rev-parse", "--verify", "--quiet", "HEAD"]).unwrap_or_default();
        let status = git(
            workspace,
            &["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        )?;
        let mut files = BTreeMap::new();
        let mut entries = status.split('\0');
        while let Some(entry) = entries.next() {
            let (Some(state), Some(path)) = (entry.get(..2), entry.get(3..)) else {
                continue;
            };
            if state.contains(['R', 'C']) {
                // The next field is the path it was renamed or copied from.
                entries.next();
            }
            files.insert(path.to_owned(), (state.to_owned(), stamp(&top.join(path))));
        }
        Some(Self {
            top,
            head: head.trim().to_owned(),
            files,
        })
    }

    /// The files whose content differs from an earlier snapshot.
    fn changed_since(&self, earlier: &Snapshot, workspace: &Path) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for (path, (_, now)) in &self.files {
            if earlier.files.get(path).map(|(_, then)| then) != Some(now) {
                paths.push(self.top.join(path));
            }
        }
        // A file that left the list was committed, with the same content, or put
        // back to the committed content, which rewrote it.
        for (path, (_, then)) in &earlier.files {
            if !self.files.contains_key(path) && stamp(&self.top.join(path)) != *then {
                paths.push(self.top.join(path));
            }
        }
        if self.head != earlier.head && !self.head.is_empty() && !earlier.head.is_empty() {
            let moved = git(
                workspace,
                &["diff", "--name-only", "-z", &earlier.head, &self.head],
            )
            .unwrap_or_default();
            for path in moved.split('\0').filter(|path| !path.is_empty()) {
                let path_buf = self.top.join(path);
                if !earlier.files.contains_key(path) && !paths.contains(&path_buf) {
                    paths.push(path_buf);
                }
            }
        }
        paths
    }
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

/// The command that runs the tests found at `root`: its package.json test script,
/// cargo or go tests, or Python test files a few directories down.
fn ready_test(root: &Path) -> Option<String> {
    if let Some(check) = plan(root, root, &[Kind::Test]).0.pop() {
        return Some(check.command);
    }
    if root.join("Cargo.toml").is_file() {
        return Some("cargo test".to_owned());
    }
    if root.join("go.mod").is_file() {
        return Some("go test ./...".to_owned());
    }
    python_tests(root, 3).then(|| "python -m pytest -q".to_owned())
}

fn python_tests(dir: &Path, depth: usize) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if path.is_dir() {
            let skipped = name.starts_with('.')
                || matches!(
                    name.as_str(),
                    "node_modules" | "venv" | "__pycache__" | "site-packages"
                );
            return depth > 0 && !skipped && python_tests(&path, depth - 1);
        }
        matches!(name.as_str(), "conftest.py" | "pytest.ini")
            || (name.ends_with(".py") && (name.starts_with("test_") || name.ends_with("_test.py")))
    })
}

/// The checks of a project and, for each check that cannot run, the reason.
fn plan(root: &Path, project: &Path, kinds: &[Kind]) -> (Vec<Check>, Vec<(Kind, String)>) {
    let scripts = scripts(project);
    let above = || project.ancestors().take_while(|dir| dir.starts_with(root));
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
                dir: project.to_path_buf(),
            }),
            Err(reason) => skipped.push((*kind, reason.to_owned())),
        }
    }
    (checks, skipped)
}

fn run_shown(
    check: &Check,
    limit: Duration,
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
    let run = run_for(check, limit, cancel)?;
    let summary = match run.exit {
        _ if run.timed_out => format!("timed out after {} s", limit.as_secs()),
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
            coding_tools::kill_with_children(&mut child);
            return Err(Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break (status.code(), false),
            Ok(None) if Instant::now() >= deadline => {
                coding_tools::kill_with_children(&mut child);
                break (None, true);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(_) => {
                coding_tools::kill_with_children(&mut child);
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

fn compare(kind: Kind, before: Option<&Run>, late: bool, after: &Run, limit: Duration) -> Verdict {
    match compare_runs(kind, before, after, limit) {
        // Unchanged since the model saw it, and still nothing says whose it is.
        Verdict::StillFailing { exit, .. } if late => Verdict::Unknown {
            exit,
            errors: if kind == Kind::Typecheck && !after.truncated {
                diagnostics(&after.output)
            } else {
                Vec::new()
            },
            tail: tail(&after.output, TAIL_BYTES),
            told: true,
        },
        verdict => verdict,
    }
}

fn compare_runs(kind: Kind, before: Option<&Run>, after: &Run, limit: Duration) -> Verdict {
    if after.timed_out {
        return match before {
            Some(before) => Verdict::Hangs {
                seconds: limit.as_secs(),
                before_millis: before.millis,
            },
            None => Verdict::TimedOut(limit.as_secs()),
        };
    }
    match after.exit {
        Some(0) => return Verdict::Passed,
        None => return Verdict::NotStarted(tail(&after.output, 200)),
        Some(_) => {}
    }
    let readable =
        kind == Kind::Typecheck && !after.truncated && before.is_none_or(|run| !run.truncated);
    let now = if readable {
        diagnostics(&after.output)
    } else {
        Vec::new()
    };
    let Some(before) = before else {
        return Verdict::Unknown {
            exit: after.exit,
            errors: now,
            tail: tail(&after.output, TAIL_BYTES),
            told: false,
        };
    };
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

/// The check's name, with its project when that is not the workspace root.
fn label(root: &Path, project: &Project, kind: Kind) -> String {
    match project.dir.strip_prefix(root) {
        Ok(inside) if !inside.as_os_str().is_empty() => {
            format!("{} in {}", kind.name(), inside.display())
        }
        _ => kind.name().to_owned(),
    }
}

fn listed(text: &mut String, errors: &[Diagnostic]) {
    for diagnostic in errors.iter().take(MAX_LISTED) {
        text.push_str(&format!("  {}\n", diagnostic.shown()));
    }
    if errors.len() > MAX_LISTED {
        text.push_str(&format!("  ... and {} more\n", errors.len() - MAX_LISTED));
    }
}

fn feedback(root: &Path, judged: &[(&Project, Vec<Verdict>)], round: usize) -> String {
    let mut text = String::from(
        "[TurnQ completion check] TurnQ ran this project's checks after your last edit. \
         The results below come from the real exit codes.\n",
    );
    for (project, verdicts) in judged {
        for (check, verdict) in project.checks.iter().zip(verdicts) {
            let name = label(root, project, check.kind);
            let command = &check.command;
            match verdict {
                Verdict::NewErrors { new, total } => {
                    text.push_str(&format!(
                        "\n{name} (`{command}`): FAILED. Not there before your edits ({} of {}):\n",
                        new.len(),
                        count(*total)
                    ));
                    listed(&mut text, new);
                }
                Verdict::Regressed { exit, tail } => {
                    text.push_str(&format!(
                        "\n{name} (`{command}`): FAILED ({}). It passed before your edits. The end of its output:\n{tail}\n",
                        exit_text(*exit)
                    ));
                }
                Verdict::Hangs {
                    seconds,
                    before_millis,
                } => {
                    text.push_str(&format!(
                        "\n{name} (`{command}`): FAILED. It did not finish in {seconds} s. Before your edits it finished in {:.1} s.\n",
                        *before_millis as f64 / 1000.0
                    ));
                }
                Verdict::Unknown { told: true, .. } => text.push_str(&format!(
                    "\n{name} (`{command}`): failing as when TurnQ last showed it to you. Leave it if it is not yours.\n"
                )),
                Verdict::Unknown {
                    exit, errors, tail, ..
                } => {
                    text.push_str(&format!(
                        "\n{name} (`{command}`): FAILED ({}). TurnQ has no result from before your changes for this check, so part of this may be older:\n",
                        exit_text(*exit)
                    ));
                    if errors.is_empty() {
                        text.push_str(&format!("{tail}\n"));
                    } else {
                        listed(&mut text, errors);
                    }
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
    }
    text.push_str(&format!(
        "\nFix what your changes broke, then answer again. Leave a failure that was there before them and say so. \
         Do not delete or weaken tests, and do not hide errors with `any`, `@ts-ignore` or lint disables. \
         Report these checks only as they really ended. (repair round {round} of {MAX_REPAIR_ROUNDS})"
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
        Verdict::Hangs {
            seconds,
            before_millis,
        } => (
            "failed",
            format!(
                "FAILED, it did not finish in {seconds} s. Before this turn's edits it finished in {:.1} s",
                *before_millis as f64 / 1000.0
            ),
        ),
        Verdict::Unknown { exit, errors, .. } => (
            "failed",
            format!(
                "FAILED, {} (no result from before this turn to compare with)",
                if errors.is_empty() {
                    exit_text(*exit)
                } else {
                    count(errors.len())
                }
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

fn report(root: &Path, judged: &[(&Project, Vec<Verdict>)], left_out: &[PathBuf]) -> String {
    let mut text = String::from("\n\nChecks run by TurnQ after the last edit:\n");
    for (project, verdicts) in judged {
        for ((check, verdict), run) in project.checks.iter().zip(verdicts).zip(&project.after) {
            text.push_str(&format!(
                "- {}: {} (`{}`, {:.1} s)\n",
                label(root, project, check.kind),
                outcome(verdict).1,
                check.command,
                run.millis as f64 / 1000.0
            ));
        }
        for (kind, reason) in &project.skipped {
            text.push_str(&format!(
                "- {}: not run ({reason})\n",
                label(root, project, *kind)
            ));
        }
    }
    for dir in left_out {
        text.push_str(&format!(
            "- {}: not checked (more than {MAX_PROJECTS} projects changed in this turn)\n",
            dir.strip_prefix(root).unwrap_or(dir).display()
        ));
    }
    text
}

fn report_json(
    root: &Path,
    judged: &[(&Project, Vec<Verdict>)],
    left_out: &[PathBuf],
) -> Vec<Value> {
    let inside = |dir: &Path| match dir.strip_prefix(root) {
        Ok(inside) if !inside.as_os_str().is_empty() => inside.display().to_string(),
        _ => ".".to_owned(),
    };
    let mut rows = Vec::new();
    for (project, verdicts) in judged {
        for ((check, verdict), run) in project.checks.iter().zip(verdicts).zip(&project.after) {
            let (status, summary) = outcome(verdict);
            rows.push(json!({
                "project": inside(&project.dir),
                "kind": check.kind.name(),
                "status": status,
                "summary": summary,
                "command": check.command,
                "exit_code": run.exit,
                "duration_ms": run.millis,
                "broken_by_the_turn": verdict.broken_by_the_turn(),
            }));
        }
        for (kind, reason) in &project.skipped {
            rows.push(json!({
                "project": inside(&project.dir),
                "kind": kind.name(),
                "status": "not_run",
                "summary": format!("not run ({reason})"),
            }));
        }
    }
    for dir in left_out {
        rows.push(json!({
            "project": inside(dir),
            "status": "not_run",
            "summary": format!("not checked (more than {MAX_PROJECTS} projects changed in this turn)"),
        }));
    }
    rows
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
top=$(git rev-parse --show-toplevel 2>/dev/null) && echo run >> "$top/.git/tsc-runs"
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
            let fixture = Self::new();
            fixture.write("tsconfig.json", "{}");
            fixture.write("src/a.ts", "export const a = 1;\n");
            fixture.write("src/legacy.ts", "OLD_ERROR\n");
            fixture.executable("node_modules/.bin/tsc", FAKE_TSC);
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

        fn executable(&self, relative: &str, contents: &str) {
            use std::os::unix::fs::PermissionsExt;
            self.write(relative, contents);
            fs::set_permissions(self.path(relative), fs::Permissions::from_mode(0o755)).unwrap();
        }

        fn git(&self, args: &[&str]) {
            let status = Command::new("git")
                .arg("-C")
                .arg(&self.root)
                .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
                .args(args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?}");
        }

        fn committed(self) -> Self {
            self.write(".gitignore", "node_modules\n");
            self.git(&["init", "-q"]);
            self.git(&["add", "-A"]);
            self.git(&["commit", "-q", "-m", "fixture"]);
            self
        }

        fn tsc_runs(&self) -> usize {
            fs::read_to_string(self.path(".git/tsc-runs")).map_or(0, |log| log.lines().count())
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

    fn every_check() -> Settings {
        Settings {
            kinds: Kind::ALL.to_vec(),
            limit: None,
            before: Duration::from_secs(600),
        }
    }

    fn call(name: &str, arguments: Value) -> Value {
        json!({"id": "c1", "function": {"name": name, "arguments": arguments.to_string()}})
    }

    fn judge(kind: Kind, before: Option<&Run>, after: &Run) -> Verdict {
        compare(kind, before, false, after, kind.limit())
    }

    /// One tool call as the session sees it: the hook before it, what the tool
    /// does to the files, and the hook after it.
    #[cfg(unix)]
    fn tool(
        tracker: &mut Tracker,
        fixture: &Fixture,
        out: &mut TurnOutput<'_>,
        call: &Value,
        effect: impl FnOnce(),
    ) {
        tracker
            .before_tool(&fixture.root, call, &AtomicBool::new(false), out)
            .unwrap();
        effect();
        tracker.after_tool(
            &fixture.root,
            call,
            &json!({"role": "tool", "content": "{\"ok\":true}"}),
        );
    }

    #[cfg(unix)]
    fn edit(tracker: &mut Tracker, fixture: &Fixture, out: &mut TurnOutput<'_>, contents: &str) {
        write(tracker, fixture, out, "src/a.ts", contents);
    }

    #[cfg(unix)]
    fn write(
        tracker: &mut Tracker,
        fixture: &Fixture,
        out: &mut TurnOutput<'_>,
        path: &str,
        contents: &str,
    ) {
        let call = call("write_file", json!({"path": path, "content": contents}));
        tool(tracker, fixture, out, &call, || {
            fixture.write(path, contents)
        });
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
        let prefixed = diagnostic(
            "@app/web:typecheck: src/c.tsx(1,1): error TS7006: Parameter 'a' implicitly has an 'any' type.",
        )
        .unwrap();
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
            judge(Kind::Typecheck, Some(&before), &moved),
            Verdict::StillFailing {
                errors: Some(1),
                ..
            }
        ));
        let more = ended(
            2,
            "src/a.ts(9,5): error TS2322: bad\nsrc/a.ts(12,1): error TS2304: new\nsrc/a.ts(14,1): error TS2322: bad\n",
        );
        match judge(Kind::Typecheck, Some(&before), &more) {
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
            judge(Kind::Typecheck, Some(&before), &ended(0, "")),
            Verdict::Passed
        ));
    }

    #[test]
    fn lint_and_tests_compare_exit_codes() {
        let (pass, fail) = (ended(0, ""), ended(1, "1 failing"));
        assert!(matches!(
            judge(Kind::Test, Some(&pass), &fail),
            Verdict::Regressed { exit: Some(1), .. }
        ));
        assert!(matches!(
            judge(Kind::Lint, Some(&fail), &fail),
            Verdict::StillFailing { errors: None, .. }
        ));
        assert!(matches!(
            judge(Kind::Lint, Some(&fail), &pass),
            Verdict::Passed
        ));
        // A type check that fails without a diagnostic it can read is judged by its exit code.
        let unreadable = ended(127, "sh: tsc: command not found");
        assert!(matches!(
            judge(Kind::Typecheck, Some(&pass), &unreadable),
            Verdict::Regressed {
                exit: Some(127),
                ..
            }
        ));
        let config = ended(1, "error TS5083: Cannot read file 'tsconfig.json'.");
        assert!(matches!(
            judge(Kind::Typecheck, Some(&fail), &config),
            Verdict::NewErrors { total: 1, .. }
        ));
    }

    #[test]
    fn without_a_before_a_failure_goes_back_as_possibly_older() {
        let fail = ended(2, "src/a.ts(1,1): error TS2322: bad\n");
        let verdict = judge(Kind::Typecheck, None, &fail);
        assert!(matches!(&verdict, Verdict::Unknown { errors, .. } if errors.len() == 1));
        assert!(verdict.goes_back() && verdict.broken_by_the_turn().is_none());
        assert_eq!(
            outcome(&verdict).1,
            "FAILED, 1 error (no result from before this turn to compare with)"
        );
        assert!(matches!(
            judge(Kind::Lint, None, &ended(0, "")),
            Verdict::Passed
        ));
        assert!(!judge(Kind::Lint, Some(&fail), &fail).goes_back());

        // Once shown, the same failure does not go back again. A new one does.
        let shown = compare(
            Kind::Typecheck,
            Some(&fail),
            true,
            &fail,
            Kind::Typecheck.limit(),
        );
        assert!(matches!(shown, Verdict::Unknown { told: true, .. }) && !shown.goes_back());
        assert!(shown.broken_by_the_turn().is_none());
        let more = ended(
            2,
            "src/a.ts(1,1): error TS2322: bad\nsrc/b.ts(1,1): error TS2304: new\n",
        );
        let grown = compare(
            Kind::Typecheck,
            Some(&fail),
            true,
            &more,
            Kind::Typecheck.limit(),
        );
        assert!(matches!(grown, Verdict::NewErrors { total: 2, .. }) && grown.goes_back());
    }

    #[test]
    fn running_out_of_time_is_the_turns_doing_only_when_it_finished_before() {
        let hung = Run {
            exit: None,
            timed_out: true,
            ..ended(0, "")
        };
        let before = Run {
            millis: 2_500,
            ..ended(0, "")
        };
        let verdict = judge(Kind::Test, Some(&before), &hung);
        assert!(verdict.goes_back());
        assert_eq!(
            outcome(&verdict).1,
            "FAILED, it did not finish in 300 s. Before this turn's edits it finished in 2.5 s"
        );
        let unknown = judge(Kind::Test, None, &hung);
        assert!(matches!(unknown, Verdict::TimedOut(300)) && !unknown.goes_back());
    }

    #[test]
    fn tells_what_a_tool_call_can_do_to_the_files() {
        let edits = |path: &str| {
            matches!(
                Effect::of(&call("write_file", json!({"path": path, "content": ""}))),
                Effect::Edit(_)
            )
        };
        assert!(edits("src/a.ts") && edits("package.json"));
        assert!(!edits("README.md") && !edits("docs/NOTES.TXT"));
        assert!(matches!(
            Effect::of(&call("read_file", json!({"path": "src/a.ts"}))),
            Effect::None
        ));
        assert!(matches!(
            Effect::of(&call("run_command", json!({"command": "ls"}))),
            Effect::Command(command) if command == "ls"
        ));
        assert!(matches!(
            Effect::of(&call("mcp__files__write", json!({"path": "src/a.ts"}))),
            Effect::Other
        ));
    }

    #[test]
    fn reads_a_command_that_changes_files_from_its_text() {
        for command in [
            "sed -i 's/a/b/' src/a.ts",
            "perl -pi -e 's/a/b/' src/a.ts",
            "printf 'x' > src/a.ts",
            "cat >> src/a.ts <<'EOF'\nx\nEOF",
            "git checkout -- src/a.ts",
            "cd packages/app && pnpm add zod",
            "npx prettier --write src",
            "npx eslint . --fix",
            "git apply fix.patch",
            "mv src/a.ts src/b.ts",
            "/bin/rm -rf dist",
        ] {
            assert!(may_change_files(command), "{command}");
        }
        for command in [
            "ls -la src",
            "git status --short",
            "git diff HEAD~1",
            "npm test 2>&1",
            "npm run lint > /dev/null",
            "npx tsc --noEmit 2>&1 | head -20",
            "grep -rn 'a => b' src",
            "sed -n 1,20p src/a.ts",
            "pnpm run typecheck",
            "cat src/a.ts",
        ] {
            assert!(!may_change_files(command), "{command}");
        }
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
        fixture.write("packages/app/src/a.ts", "");
        let project = project_dir(&fixture.root, &fixture.path("packages/app/src/a.ts")).unwrap();
        assert_eq!(project, fixture.path("packages/app"));
        // A file that is not there yet belongs to the project of its directory.
        assert_eq!(
            project_dir(&fixture.root, &fixture.path("packages/app/src/new.ts")),
            Some(project.clone())
        );
        assert!(project_dir(&fixture.root, &fixture.path("docs/guide.ts")).is_none());
        let (checks, skipped) = plan(&fixture.root, &project, &Kind::ALL);
        let commands: Vec<_> = checks.iter().map(|check| check.command.as_str()).collect();
        assert_eq!(
            commands,
            ["pnpm run typecheck", "pnpm run lint", "pnpm run test"]
        );
        assert!(checks.iter().all(|check| check.dir == project) && skipped.is_empty());
        assert_eq!(plan(&fixture.root, &project, &[Kind::Lint]).0.len(), 1);

        assert_eq!(
            mentioned_projects(&fixture.root, "sed -i 's/a/b/' packages/app/src/a.ts"),
            [project.clone()]
        );
        assert_eq!(
            mentioned_projects(&fixture.root, "printf x > packages/app/src/new.ts"),
            [project.clone()]
        );
        assert_eq!(
            mentioned_projects(&fixture.root, "cd packages/app && pnpm add zod"),
            [project]
        );
        assert!(mentioned_projects(&fixture.root, "rm -rf dist").is_empty());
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
        let (checks, skipped) = plan(&fixture.root, &fixture.root, &Kind::ALL);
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
            &fixture.path("packages/x"),
            &[Kind::Typecheck],
        );
        assert_eq!(
            checks[0].command,
            "../../node_modules/.bin/tsc --noEmit --pretty false -p tsconfig.json"
        );
        let (checks, _) = plan(&fixture.root, &fixture.root, &[Kind::Typecheck]);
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
        tracker.begin_turn(every_check());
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
        tracker.begin_turn(every_check());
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
        tracker.begin_turn(every_check());
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        write(&mut tracker, &fixture, &mut out, "README.md", "notes\n");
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
        tracker.begin_turn(every_check());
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

        // Switched off, nothing runs.
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 3);
        tracker.begin_turn(Settings::default());
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        assert!(written.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn an_unchanged_git_workspace_reuses_the_last_results_as_the_next_before() {
        let fixture = Fixture::typescript().committed();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();

        tracker.begin_turn(every_check());
        edit(&mut tracker, &fixture, &mut out, "export const a = 2;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(fixture.tsc_runs(), 2, "before the edit and after it");

        tracker.begin_turn(every_check());
        edit(&mut tracker, &fixture, &mut out, "export const a = 3;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(
            fixture.tsc_runs(),
            3,
            "the last results stand in for before"
        );

        // Someone else broke a file between the turns: that is not this turn's error.
        fixture.write("src/other.ts", "TYPE_ERROR\n");
        tracker.begin_turn(every_check());
        edit(&mut tracker, &fixture, &mut out, "export const a = 4;\n");
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(
            fixture.tsc_runs(),
            5,
            "a changed workspace is measured again"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_command_that_changed_files_is_checked_even_when_nothing_announced_it() {
        let fixture = Fixture::typescript().committed();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn(every_check());

        // A command that reads files changes nothing, so nothing runs.
        let reads = call("run_command", json!({"command": "ls src"}));
        tool(&mut tracker, &fixture, &mut out, &reads, || {});
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!(fixture.tsc_runs(), 0);

        // Nothing in this command's text says that it writes a file.
        let script = call("run_command", json!({"command": "node tools/fix.js"}));
        tool(&mut tracker, &fixture, &mut out, &script, || {
            fixture.write("src/a.ts", "TYPE_ERROR\n")
        });
        let repair = answer(&mut tracker, &fixture, &mut out).expect("git showed the change");
        assert_eq!(fixture.tsc_runs(), 1, "only after the change");
        assert!(
            repair.contains("TurnQ has no result from before your changes for this check"),
            "{repair}"
        );
        assert!(repair.contains("src/a.ts(1,1): error TS2322"), "{repair}");

        // The repair is a command too.
        let repairs = call("run_command", json!({"command": "node tools/fix.js"}));
        tool(&mut tracker, &fixture, &mut out, &repairs, || {
            fixture.write("src/a.ts", "export const a = 5;\n")
        });
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains(
                "- typecheck: FAILED, 1 error (no result from before this turn to compare with)"
            ),
            "{report}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_command_that_reads_like_an_edit_gets_a_before_so_old_errors_are_not_blamed() {
        // No git here: the command's text is all there is to go by.
        let fixture = Fixture::typescript();
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn(every_check());
        let sed = call(
            "run_command",
            json!({"command": "sed -i 's/1/\"x\"/' src/a.ts"}),
        );
        tool(&mut tracker, &fixture, &mut out, &sed, || {
            fixture.write("src/a.ts", "TYPE_ERROR\n")
        });
        let repair = answer(&mut tracker, &fixture, &mut out).expect("sent back");
        assert!(
            repair.contains("FAILED. Not there before your edits (1 of 2 errors):"),
            "{repair}"
        );
        assert!(!repair.contains("TS2304"), "{repair}");
    }

    #[cfg(unix)]
    #[test]
    fn every_project_changed_in_a_turn_gets_its_own_checks() {
        let fixture = Fixture::new();
        fixture.executable("node_modules/.bin/tsc", FAKE_TSC);
        for package in ["packages/api", "packages/web"] {
            fixture.write(&format!("{package}/tsconfig.json"), "{}");
            fixture.write(&format!("{package}/src/a.ts"), "export const a = 1;\n");
        }
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn(Settings {
            kinds: vec![Kind::Typecheck],
            ..every_check()
        });
        write(
            &mut tracker,
            &fixture,
            &mut out,
            "packages/api/src/a.ts",
            "export const a = 2;\n",
        );
        write(
            &mut tracker,
            &fixture,
            &mut out,
            "packages/web/src/a.ts",
            "TYPE_ERROR\n",
        );
        let repair = answer(&mut tracker, &fixture, &mut out).expect("web is broken");
        assert!(
            repair.contains("typecheck in packages/api (`../../node_modules/.bin/tsc"),
            "{repair}"
        );
        assert!(
            repair.contains("typecheck in packages/web (`../../node_modules/.bin/tsc --noEmit --pretty false -p tsconfig.json`): FAILED."),
            "{repair}"
        );
        write(
            &mut tracker,
            &fixture,
            &mut out,
            "packages/web/src/a.ts",
            "export const a = 3;\n",
        );
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains("- typecheck in packages/api: passed"),
            "{report}"
        );
        assert!(
            report.contains("- typecheck in packages/web: passed"),
            "{report}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn git_tells_a_commit_from_a_change_of_content() {
        let fixture = Fixture::typescript().committed();
        let changed = |earlier: &Snapshot| {
            let now = Snapshot::take(&fixture.root).unwrap();
            let mut names: Vec<String> = now
                .changed_since(earlier, &fixture.root)
                .iter()
                .map(|path| {
                    path.strip_prefix(&fixture.root)
                        .unwrap()
                        .display()
                        .to_string()
                })
                .collect();
            names.sort();
            (now, names)
        };
        let clean = Snapshot::take(&fixture.root).unwrap();
        fixture.write("src/a.ts", "export const a = 22;\n");
        fixture.write("src/new.ts", "export const b = 1;\n");
        let (edited, names) = changed(&clean);
        assert_eq!(names, ["src/a.ts", "src/new.ts"]);

        // Committing the same content changes no file.
        fixture.git(&["add", "-A"]);
        fixture.git(&["commit", "-q", "-m", "edit"]);
        let (committed, names) = changed(&edited);
        assert!(names.is_empty(), "{names:?}");

        // Going back one commit rewrites the files that commit touched.
        fixture.git(&["reset", "-q", "--hard", "HEAD~1"]);
        let (_, names) = changed(&committed);
        assert_eq!(names, ["src/a.ts", "src/new.ts"]);

        // Putting an edited file back rewrites it.
        fixture.write("src/legacy.ts", "export const legacy = 1;\n");
        let dirty = Snapshot::take(&fixture.root).unwrap();
        fixture.git(&["checkout", "--", "src/legacy.ts"]);
        assert_eq!(changed(&dirty).1, ["src/legacy.ts"]);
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

        let cancelled = run_for(&check, Duration::from_secs(30), &AtomicBool::new(true));
        assert!(cancelled.is_err());
        assert!(started.elapsed() < Duration::from_secs(8));
    }

    // Does not end while a file named `hold` is in the project.
    #[cfg(unix)]
    fn held_tsc() -> String {
        FAKE_TSC.replacen(
            "top=",
            "echo run >> tsc-runs; while [ -e hold ]; do sleep 0.05; done\ntop=",
            1,
        )
    }

    #[cfg(unix)]
    #[test]
    fn a_check_too_slow_for_the_time_before_an_edit_is_stopped_and_still_runs_at_the_end() {
        let fixture = Fixture::typescript();
        fixture.executable("node_modules/.bin/tsc", &held_tsc());
        let runs =
            || fs::read_to_string(fixture.path("tsc-runs")).map_or(0, |log| log.lines().count());
        let settings = || Settings {
            before: Duration::from_secs(2),
            ..every_check()
        };
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();

        tracker.begin_turn(settings());
        fixture.write("hold", "");
        edit(&mut tracker, &fixture, &mut out, "TYPE_ERROR\n");
        fs::remove_file(fixture.path("hold")).unwrap();
        let repair = answer(&mut tracker, &fixture, &mut out).expect("the failure goes back");
        assert!(
            repair.contains("TurnQ has no result from before your changes for this check"),
            "{repair}"
        );
        assert_eq!(
            runs(),
            2,
            "stopped before the edit, run to the end after it"
        );
        edit(&mut tracker, &fixture, &mut out, "export const a = 2;\n");
        assert!(
            answer(&mut tracker, &fixture, &mut out).is_none(),
            "the error that is left was shown once already"
        );
        assert_eq!(runs(), 3);

        // Stopped once with two seconds, it is not started before an edit with two again.
        tracker.begin_turn(settings());
        edit(&mut tracker, &fixture, &mut out, "export const a = 3;\n");
        assert_eq!(runs(), 3);
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains(
                "- typecheck: FAILED, 1 error (no result from before this turn to compare with)"
            ),
            "{report}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn every_check_of_a_turn_shares_the_time_before_its_edits() {
        let fixture = Fixture::new();
        fixture.executable("node_modules/.bin/tsc", &held_tsc());
        for package in ["packages/api", "packages/web"] {
            fixture.write(&format!("{package}/tsconfig.json"), "{}");
            fixture.write(&format!("{package}/src/a.ts"), "export const a = 1;\n");
        }
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn(Settings {
            kinds: vec![Kind::Typecheck],
            limit: None,
            before: Duration::from_secs(1),
        });
        fixture.write("packages/api/hold", "");
        let path = "packages/api/src/a.ts";
        write(
            &mut tracker,
            &fixture,
            &mut out,
            path,
            "export const a = 2;\n",
        );
        fs::remove_file(fixture.path("packages/api/hold")).unwrap();
        let path = "packages/web/src/a.ts";
        write(
            &mut tracker,
            &fixture,
            &mut out,
            path,
            "export const a = 2;\n",
        );
        assert!(
            !fixture.path("packages/web/tsc-runs").exists(),
            "the first project used up the time, so nothing is started for the second"
        );
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        drop(out);
        let report = String::from_utf8(written).unwrap();
        for package in ["api", "web"] {
            assert!(
                report.contains(&format!("- typecheck in packages/{package}: passed")),
                "{report}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_check_with_no_before_that_runs_out_of_time_is_not_run_again_or_blamed_on_the_turn() {
        let fixture = Fixture::new();
        fixture.executable("node_modules/.bin/tsc", &held_tsc());
        for package in ["packages/api", "packages/web"] {
            fixture.write(&format!("{package}/tsconfig.json"), "{}");
            fixture.write(&format!("{package}/src/a.ts"), "export const a = 1;\n");
        }
        fixture.write("packages/api/hold", "");
        let runs = |package: &str| {
            fs::read_to_string(fixture.path(&format!("packages/{package}/tsc-runs")))
                .map_or(0, |log| log.lines().count())
        };
        let mut written = Vec::new();
        let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
        let mut tracker = Tracker::default();
        tracker.begin_turn(Settings {
            kinds: vec![Kind::Typecheck],
            limit: Some(Duration::from_secs(1)),
            before: Duration::ZERO,
        });
        for package in ["api", "web"] {
            let path = format!("packages/{package}/src/a.ts");
            write(&mut tracker, &fixture, &mut out, &path, "TYPE_ERROR\n");
        }
        let repair = answer(&mut tracker, &fixture, &mut out).expect("web is broken");
        assert!(
            repair.contains("typecheck in packages/api (`../../node_modules/.bin/tsc --noEmit --pretty false -p tsconfig.json`): did not finish"),
            "{repair}"
        );
        let stopped = runs("api");
        assert_eq!(runs("web"), 1, "nothing ran before the edits");
        for package in ["api", "web"] {
            let path = format!("packages/{package}/src/a.ts");
            write(
                &mut tracker,
                &fixture,
                &mut out,
                &path,
                "export const a = 2;\n",
            );
        }
        assert!(answer(&mut tracker, &fixture, &mut out).is_none());
        assert_eq!((runs("api"), runs("web")), (stopped, 2));
        drop(out);
        let report = String::from_utf8(written).unwrap();
        assert!(
            report.contains("- typecheck in packages/api: not run to the end: timed out after 1 s"),
            "{report}"
        );
        assert!(
            report.contains("- typecheck in packages/web: passed"),
            "{report}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_check_that_ran_out_of_time_waits_for_a_higher_limit() {
        let fixture = Fixture::typescript();
        let (checks, _) = plan(&fixture.root, &fixture.root, &Kind::ALL);
        let mut tracker = Tracker::default();
        tracker
            .slow
            .push((checks[0].clone(), Duration::from_secs(180)));
        let mut turn = |settings: Settings| {
            let mut written = Vec::new();
            let mut out = TurnOutput::new(&mut written, OutputMode::Plain, 1);
            tracker.begin_turn(settings);
            fixture.write("src/a.ts", "export const a = 1;\n");
            edit(&mut tracker, &fixture, &mut out, "export const a = 2;\n");
            assert!(answer(&mut tracker, &fixture, &mut out).is_none());
            drop(out);
            String::from_utf8(written).unwrap()
        };
        let report = turn(every_check());
        assert!(
            report.contains(
                "- typecheck: not run (it did not finish in 180 s earlier in this session)"
            ),
            "{report}"
        );
        let report = turn(Settings {
            limit: Some(Duration::from_secs(600)),
            ..every_check()
        });
        assert!(
            report.contains("- typecheck: failing, 1 error, none new in this turn"),
            "{report}"
        );
    }
}
