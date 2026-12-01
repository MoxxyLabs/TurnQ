//! Isolated child conversations using the target profile's bounded tool loop.
use crate::agent_plugin::{Candidate, Intent, Operation};
use crate::config::{AdapterSelection, Config};
use crate::events::TurnOutput;
use crate::managed_policy::Policy;
use crate::provider::{Backend, Provider};
use crate::session::{Selection, Session, WorkMode};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const ACTIVE_LIMIT: usize = 4;
const RETAINED_LIMIT: usize = 32;
const ACTIVITY_LIMIT: usize = 12;
const OUTPUT_LIMIT: usize = 64 * 1024;
const PREVIEW_LIMIT: usize = 512;

#[derive(Default)]
pub(crate) struct AgentJobs {
    next_id: u64,
    jobs: VecDeque<Job>,
    retired_notices: VecDeque<String>,
    omitted_notices: usize,
}

struct Job {
    id: String,
    name: String,
    task: String,
    profile: String,
    model: String,
    provider: &'static str,
    backend: Backend,
    adapter: Option<AdapterSelection>,
    manual_adapter: bool,
    mode: WorkMode,
    start: Instant,
    progress: Arc<Mutex<Progress>>,
    stop: Arc<AtomicBool>,
    worker: JoinHandle<()>,
    announced: bool,
}

#[derive(Default)]
struct Progress {
    phase: Phase,
    output: String,
    error: Option<Value>,
    elapsed: Option<Duration>,
    activity: VecDeque<Value>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Running,
    Cancelling,
    Completed,
    Cancelled,
    Failed,
}

impl Phase {
    fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Cancelling => "cancelling",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }

    fn finished(self) -> bool {
        !matches!(self, Self::Running | Self::Cancelling)
    }
}

fn lock(progress: &Mutex<Progress>) -> MutexGuard<'_, Progress> {
    progress
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn short(text: &str, limit: usize) -> String {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut line: String = text[..end].split_whitespace().collect::<Vec<_>>().join(" ");
    line.retain(|c| !c.is_control());
    if end < text.len() {
        line.push('…');
    }
    line
}

fn task_title(task: &str) -> String {
    let line = task.trim().lines().next().unwrap_or_default();
    let words = line
        .split_whitespace()
        .take(6)
        .collect::<Vec<_>>()
        .join(" ");
    short(&words, 48)
}

impl Progress {
    fn observe(&mut self, kind: &str, fields: &Value, start: Instant) -> io::Result<()> {
        if kind == "text.delta" {
            let text = fields["text"].as_str().unwrap_or_default();
            if self.output.len().saturating_add(text.len()) > OUTPUT_LIMIT {
                return Err(io::Error::other("Subagent output exceeds 64 KiB."));
            }
            self.output.push_str(text);
        } else if matches!(
            kind,
            "turn.started"
                | "turn.completed"
                | "turn.failed"
                | "turn.cancelled"
                | "tool.started"
                | "tool.completed"
        ) {
            let mut item = json!({"type":kind, "elapsed_ms":start.elapsed().as_millis()});
            if let Some(name) = fields["name"].as_str() {
                item["name"] = json!(short(name, 128));
            }
            if self.activity.len() == ACTIVITY_LIMIT {
                self.activity.pop_front();
            }
            self.activity.push_back(item);
        }
        Ok(())
    }
}

impl Job {
    fn status(&self, detail: bool) -> Value {
        let p = lock(&self.progress);
        let mut result = json!({
            "id":self.id, "name":self.name, "task":if detail { self.task.clone() } else { short(&self.task, 256) },
            "profile":self.profile, "model":self.model, "provider":self.provider, "mode":self.mode,
            "state":p.phase.label(), "elapsed_ms":p.elapsed.unwrap_or_else(||self.start.elapsed()).as_millis(),
            "output_bytes":p.output.len(), "preview":short(&p.output, PREVIEW_LIMIT), "activity":p.activity,
        });
        if detail && (p.phase == Phase::Completed || !p.output.is_empty()) {
            result["output"] = json!(p.output);
        }
        if let Some(error) = &p.error {
            result["error"] = error.clone();
        }
        result
    }

    fn cancel(&self) {
        let mut progress = lock(&self.progress);
        if !progress.phase.finished() {
            self.stop.store(true, Ordering::Release);
            progress.phase = Phase::Cancelling;
        }
    }

    fn notice(&mut self) -> Option<String> {
        if self.announced {
            return None;
        }
        let p = lock(&self.progress);
        if !p.phase.finished() {
            return None;
        }
        self.announced = true;
        let message = p
            .error
            .as_ref()
            .and_then(|e| e["message"].as_str())
            .unwrap_or(&p.output);
        Some(format!(
            "{} ({}) {} · {}",
            self.name,
            self.id,
            p.phase.label(),
            short(message, 160)
        ))
    }
}

// Assessment and launch use the same permission and configuration checks. Resolving
// a selection validates its configuration without creating a provider or worker.
fn resolve_target<'a>(
    current: &Selection<'_>,
    config: &'a Config,
    alias: &'a str,
    mode: WorkMode,
    policy: Option<&Policy>,
) -> Result<Selection<'a>, String> {
    if mode == WorkMode::Managed && !policy.is_some_and(|p| p.permits_profile(alias, current.name))
    {
        return Err(format!(
            "The managed policy does not permit target profile {alias:?}."
        ));
    }
    if alias != current.name
        && !current
            .profile
            .subagent_profiles
            .iter()
            .any(|allowed| allowed == alias)
    {
        return Err(format!(
            "Profile {alias:?} is not allowed for subagents from {:?}.",
            current.name
        ));
    }
    let mut target = Selection::new(config, alias)?;
    if alias == current.name {
        if target.profile.model != current.profile.model || target.backend != current.backend {
            return Err("Subagent configuration changed. Select the profile again.".into());
        }
        target.adapter.clone_from(&current.adapter);
        target.manual_adapter = current.manual_adapter;
    }
    Ok(target)
}

impl AgentJobs {
    pub fn execute(
        &mut self,
        current: &Selection<'_>,
        targets: Option<&Arc<Config>>,
        request: Operation,
        mode: WorkMode,
        policy: Option<&Arc<Policy>>,
        cancel: &AtomicBool,
    ) -> Result<Value, String> {
        if cancel.load(Ordering::Acquire) {
            return Err("Subagent operation cancelled.".into());
        }
        if !current.profile.subagents {
            return Err("Enable subagents in the current profile to use this operation.".into());
        }
        if mode == WorkMode::Managed && !policy.is_some_and(|p| p.permits_tool("subagent")) {
            return Err("The managed policy does not permit subagents.".into());
        }
        request.validate()?;
        match request {
            Operation::Spawn {
                task,
                name,
                profile,
            } => {
                let targets = targets.ok_or("Subagent target configuration is unavailable.")?;
                let target = resolve_target(
                    current,
                    targets,
                    profile.as_deref().unwrap_or(current.name),
                    mode,
                    policy.map(Arc::as_ref),
                )?;
                self.spawn(
                    &target,
                    Arc::clone(targets),
                    task,
                    name,
                    mode,
                    policy.cloned(),
                )
            }
            Operation::Assess { intent, tasks } => Ok(self.assess(
                current,
                targets,
                mode,
                policy.map(Arc::as_ref),
                intent,
                &tasks,
            )),
            Operation::List => {
                Ok(json!({"jobs": self.jobs.iter().map(|j|j.status(false)).collect::<Vec<_>>() }))
            }
            Operation::Status { id } => Ok(self.job(&id)?.status(true)),
            Operation::Cancel { id } => {
                let job = self.job(&id)?;
                job.cancel();
                Ok(job.status(true))
            }
            Operation::Wait { id } => {
                let job = self.job(&id)?;
                while !lock(&job.progress).phase.finished() {
                    if cancel.load(Ordering::Acquire) {
                        return Err(format!(
                            "Stopped waiting for {id}. Use status or cancel to manage the job."
                        ));
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                Ok(job.status(true))
            }
        }
    }

    fn assess(
        &self,
        current: &Selection<'_>,
        config: Option<&Arc<Config>>,
        mode: WorkMode,
        policy: Option<&Policy>,
        intent: Intent,
        tasks: &[Candidate],
    ) -> Value {
        // Read each phase once. A cancelling worker still occupies a slot.
        let active: Vec<_> = self
            .jobs
            .iter()
            .filter_map(|job| {
                let phase = lock(&job.progress).phase;
                (!phase.finished()).then_some((job, phase))
            })
            .collect();
        let available = ACTIVE_LIMIT.saturating_sub(active.len());
        let mut decisions = Vec::with_capacity(tasks.len());

        // Only independent candidates need a target: local work runs on the parent.
        let targets: Vec<_> = tasks
            .iter()
            .map(|candidate| {
                let alias = candidate.profile.as_deref().unwrap_or(current.name);
                let resolved = (intent != Intent::Solo && candidate.independent).then(|| {
                    let config = config.ok_or("Subagent target configuration is unavailable.")?;
                    resolve_target(current, config, alias, mode, policy)
                });
                (alias, resolved)
            })
            .collect();
        let eligible: HashSet<_> = tasks
            .iter()
            .zip(&targets)
            .filter(|(_, (_, target))| matches!(target, Some(Ok(_))))
            .map(|(candidate, (alias, _))| (candidate.task.as_str(), *alias))
            .collect();
        let mut slots = available;
        let mut proposed = HashMap::new();
        for (index, (candidate, (alias, target))) in tasks.iter().zip(targets).enumerate() {
            let mut decision = match target {
                None if intent == Intent::Solo => {
                    json!({"action":"local","reason":"The user requested solo work."})
                }
                None => {
                    json!({"action":"local","reason":"This task depends on other work or parent context."})
                }
                Some(Err(reason)) => json!({"action":"blocked","reason":reason}),
                Some(Ok(target)) => {
                    let running = active.iter().find(|(job, phase)| {
                        *phase == Phase::Running
                            && job.mode == mode
                            && job.profile == alias
                            && job.task == candidate.task
                            && job.model == target.profile.model
                            && job.backend == target.backend
                            && job.adapter == target.adapter
                            && job.manual_adapter == target.manual_adapter
                    });
                    if let Some((job, _)) = running {
                        json!({"action":"reuse","id":job.id,"reason":"The same task is already running on this target."})
                    } else if intent == Intent::Auto && eligible.len() < 2 {
                        json!({"action":"local","reason":"There is no second independent task to run in parallel."})
                    } else if let Some(first) = proposed.get(&(candidate.task.as_str(), alias)) {
                        json!({"action":"wait","duplicate_of":first,"reason":"This candidate duplicates an earlier assignment."})
                    } else {
                        proposed.insert((candidate.task.as_str(), alias), index);
                        if slots == 0 {
                            json!({"action":"wait","reason":"All worker slots are occupied or assigned to earlier candidates."})
                        } else {
                            slots -= 1;
                            json!({"action":"spawn","reason":if intent == Intent::Requested {
                                "The user requested delegation and this assignment is self-contained."
                            } else {
                                "Independent work can run in parallel within the current capacity."
                            }})
                        }
                    }
                }
            };
            decision["index"] = json!(index);
            decision["profile"] = json!(alias);
            decisions.push(decision);
        }
        json!({"intent":intent,"active":active.len(),"limit":ACTIVE_LIMIT,"available":available,"decisions":decisions})
    }

    fn job(&self, id: &str) -> Result<&Job, String> {
        self.jobs
            .iter()
            .find(|job| job.id == id)
            .ok_or_else(|| format!("Unknown subagent ID {id:?}."))
    }

    fn spawn(
        &mut self,
        selected: &Selection<'_>,
        config: Arc<Config>,
        task: String,
        name: Option<String>,
        mode: WorkMode,
        policy: Option<Arc<Policy>>,
    ) -> Result<Value, String> {
        let profile = selected.profile;
        let active = self
            .jobs
            .iter()
            .filter(|j| !lock(&j.progress).phase.finished())
            .count();
        if active >= ACTIVE_LIMIT {
            return Err(format!(
                "Up to {ACTIVE_LIMIT} subagents can run at once. Wait for a job or cancel one."
            ));
        }
        if self.jobs.len() >= RETAINED_LIMIT {
            let index = self
                .jobs
                .iter()
                .position(|j| lock(&j.progress).phase.finished())
                .expect("at most four jobs can be active");
            let mut old = self.jobs.remove(index).expect("known job");
            if let Some(notice) = old.notice() {
                if self.retired_notices.len() == RETAINED_LIMIT {
                    self.retired_notices.pop_front();
                    self.omitted_notices = self.omitted_notices.saturating_add(1);
                }
                self.retired_notices.push_back(notice);
            }
            let _ = old.worker.join();
        }
        let sequence = self
            .next_id
            .checked_add(1)
            .ok_or("Subagent ID space exhausted.")?;
        let id = format!("agent-{sequence}");
        let start = Instant::now();
        let progress = Arc::new(Mutex::new(Progress::default()));
        let stop = Arc::new(AtomicBool::new(false));

        // Acquire the managed worker lease before the background thread starts.
        let provider = Provider::for_backend(&selected.backend, &profile.model);
        let backend = selected.backend.clone();
        let adapter = selected.adapter.clone();
        let manual_adapter = selected.manual_adapter;
        let target = selected.name.to_owned();
        let assigned_name = name.unwrap_or_else(|| task_title(&task));
        let child_task = task.clone();
        let job_progress = Arc::clone(&progress);
        let job_stop = Arc::clone(&stop);
        let worker = thread::Builder::new()
            .name(format!("turnq-{id}"))
            .spawn(move || {
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let child = Selection {
                        name: &target,
                        profile: &config.profiles[&target],
                        backend,
                        adapter,
                        manual_adapter,
                    };
                    let mut session = Session::worker(provider);
                    session.mode = mode;
                    session.policy = policy;
                    let mut exceeded = false;
                    let mut observe = |kind: &str, fields: &Value| {
                        let outcome = lock(&job_progress).observe(kind, fields, start);
                        exceeded |= outcome.is_err();
                        outcome
                    };
                    let outcome = session.generate(
                        &child,
                        &child_task,
                        None,
                        &job_stop,
                        &mut TurnOutput::observe(sequence, &mut observe),
                    );
                    if exceeded {
                        return Err(("output_limit", "Subagent output exceeds 64 KiB.".to_owned()));
                    }
                    outcome.map_err(|e| (e.code, e.message))
                }));
                let result = run.unwrap_or_else(|_| {
                    Err((
                        "worker_error",
                        "The subagent worker stopped unexpectedly.".into(),
                    ))
                });
                let mut p = lock(&job_progress);
                p.elapsed = Some(start.elapsed());
                p.phase = if job_stop.load(Ordering::Acquire) {
                    Phase::Cancelled
                } else if let Err(("cancelled", _)) = &result {
                    Phase::Cancelled
                } else if let Err((code, message)) = result {
                    p.error = Some(json!({"code":code,"message":short(&message, 1024)}));
                    Phase::Failed
                } else {
                    Phase::Completed
                };
            })
            .map_err(|e| format!("Cannot start subagent worker: {e}"))?;
        self.next_id = sequence;
        self.jobs.push_back(Job {
            name: assigned_name,
            id,
            task,
            profile: selected.name.to_owned(),
            model: profile.model.clone(),
            provider: profile.provider.config_id(),
            backend: selected.backend.clone(),
            adapter: selected.adapter.clone(),
            manual_adapter: selected.manual_adapter,
            mode,
            start,
            progress,
            stop,
            worker,
            announced: false,
        });
        Ok(self.jobs.back().expect("job just inserted").status(false))
    }

    pub fn has_pending_notices(&self) -> bool {
        !self.retired_notices.is_empty() || self.jobs.iter().any(|job| !job.announced)
    }

    pub fn take_notices(&mut self) -> Vec<String> {
        let mut notices = Vec::new();
        if self.omitted_notices != 0 {
            notices.push(format!(
                "{} earlier subagents finished.",
                std::mem::take(&mut self.omitted_notices)
            ));
        }
        notices.extend(self.retired_notices.drain(..));
        notices.extend(self.jobs.iter_mut().filter_map(Job::notice));
        notices
    }

    pub fn clear(&mut self) {
        for job in &self.jobs {
            job.cancel();
        }
        for job in self.jobs.drain(..) {
            let _ = job.worker.join();
        }
        self.retired_notices.clear();
        self.omitted_notices = 0;
    }
}

impl Drop for AgentJobs {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Arc<Config> {
        Arc::new(
            Config::from_toml(
                "settings.toml".into(),
                "schema=1\n[profiles.demo]\nprovider='demo'\nmodel='offline'\nsubagents=true",
            )
            .unwrap(),
        )
    }

    #[test]
    fn child_returns_independent_output_and_announces_completion_once() {
        let config = config();
        let selected = Selection::new(&config, "demo").unwrap();
        let mut jobs = AgentJobs::default();
        let cancel = AtomicBool::new(false);
        let run = jobs
            .execute(
                &selected,
                Some(&config),
                Operation::Spawn {
                    task: "inspect the example".into(),
                    name: Some("Review".into()),
                    profile: None,
                },
                WorkMode::Plan,
                None,
                &cancel,
            )
            .unwrap();
        assert_eq!(run["id"], "agent-1");
        assert!(jobs.has_pending_notices());
        let done = jobs
            .execute(
                &selected,
                Some(&config),
                Operation::Wait {
                    id: "agent-1".into(),
                },
                WorkMode::Plan,
                None,
                &cancel,
            )
            .unwrap();
        assert_eq!(done["state"], "completed");
        assert!(done["output"]
            .as_str()
            .unwrap()
            .contains("You’ve sent 1 prompt in this session."));
        assert_eq!(done["name"], "Review");
        assert_eq!(done["activity"][0]["type"], "turn.started");
        assert_eq!(done["activity"][1]["type"], "turn.completed");
        assert_eq!(jobs.take_notices().len(), 1);
        assert!(jobs.take_notices().is_empty());
        assert!(!jobs.has_pending_notices());
        jobs.clear();
        assert!(jobs.job("agent-1").is_err());
    }

    fn test_job(id: &str, task: &str, phase: Phase) -> Job {
        Job {
            id: id.into(),
            name: "Review".into(),
            task: task.into(),
            profile: "demo".into(),
            model: "offline".into(),
            provider: "demo",
            backend: Backend::Demo,
            adapter: None,
            manual_adapter: false,
            mode: WorkMode::Plan,
            start: Instant::now(),
            progress: Arc::new(Mutex::new(Progress {
                phase,
                ..Progress::default()
            })),
            stop: Arc::default(),
            worker: thread::spawn(|| {}),
            announced: false,
        }
    }

    #[test]
    fn detailed_status_includes_partial_output_beyond_list_preview() {
        let job = test_job("agent-1", "review", Phase::Running);
        assert!(job.status(true).get("output").is_none());
        let partial = format!("{} late finding", "x".repeat(PREVIEW_LIMIT));
        lock(&job.progress).output = partial.clone();
        for phase in [
            Phase::Running,
            Phase::Cancelling,
            Phase::Cancelled,
            Phase::Failed,
        ] {
            lock(&job.progress).phase = phase;
            assert_eq!(job.status(true)["output"], partial);
            let summary = job.status(false);
            assert!(summary.get("output").is_none());
            assert!(!summary["preview"]
                .as_str()
                .unwrap()
                .contains("late finding"));
        }
        job.worker.join().unwrap();
    }

    #[test]
    fn activity_keeps_recent_tool_names_without_arguments_or_reasoning() {
        let start = Instant::now();
        let mut p = Progress::default();
        p.observe("reasoning.delta", &json!({"text":"hidden"}), start)
            .unwrap();
        for n in 0..ACTIVITY_LIMIT + 2 {
            p.observe(
                "tool.started",
                &json!({"name":format!("tool{n}"),"arguments":{"private":true}}),
                start,
            )
            .unwrap();
        }
        assert_eq!(p.activity.len(), ACTIVITY_LIMIT);
        assert_eq!(p.activity[0]["name"], "tool2");
        assert!(p.activity[0].get("arguments").is_none());
        p.observe(
            "text.delta",
            &json!({"text":"x".repeat(OUTPUT_LIMIT)}),
            start,
        )
        .unwrap();
        assert!(p
            .observe("text.delta", &json!({"text":"!"}), start)
            .is_err());
        assert_eq!(p.output.len(), OUTPUT_LIMIT);
    }

    #[test]
    fn derives_utf8_safe_titles_from_the_task_without_an_extra_turn() {
        assert_eq!(
            task_title("  Inspect the logs\nMore detail here."),
            "Inspect the logs"
        );
        let title = task_title(&"ż".repeat(50));
        assert_eq!(title, format!("{}…", "ż".repeat(24)));
    }

    fn assess(
        jobs: &mut AgentJobs,
        config: &Arc<Config>,
        intent: Intent,
        candidates: &[(&str, Option<&str>, bool)],
    ) -> Value {
        let selected = Selection::new(config, "demo").unwrap();
        let tasks = candidates
            .iter()
            .map(|(task, profile, independent)| Candidate {
                task: task.to_string(),
                profile: profile.map(str::to_owned),
                independent: *independent,
            })
            .collect();
        jobs.execute(
            &selected,
            Some(config),
            Operation::Assess { intent, tasks },
            WorkMode::Plan,
            None,
            &AtomicBool::new(false),
        )
        .unwrap()
    }

    fn actions(result: &Value) -> Vec<&str> {
        result["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["action"].as_str().unwrap())
            .collect()
    }

    #[test]
    fn assessment_respects_intent_and_counts_only_distinct_eligible_parallel_tasks() {
        let config = config();
        let mut jobs = AgentJobs::default();
        let research = ("research", None, true);
        let same_target = ("research", Some("demo"), true);
        let dependent = ("synthesize", None, false);
        let denied = ("remote work", Some("unlisted"), true);
        let candidates = [research, same_target, dependent, denied];
        let automatic = assess(&mut jobs, &config, Intent::Auto, &candidates);
        assert_eq!(actions(&automatic), ["local", "local", "local", "blocked"]);
        let requested = assess(&mut jobs, &config, Intent::Requested, &candidates);
        assert_eq!(actions(&requested), ["spawn", "wait", "local", "blocked"]);
        assert_eq!(requested["decisions"][1]["duplicate_of"], 0);
        let solo = assess(&mut jobs, &config, Intent::Solo, &candidates);
        assert_eq!(actions(&solo), ["local"; 4]);
        let parallel = assess(
            &mut jobs,
            &config,
            Intent::Auto,
            &[research, ("compare", None, true)],
        );
        assert_eq!(actions(&parallel), ["spawn", "spawn"]);
        assert_eq!(parallel["active"], 0);
        assert_eq!(parallel["available"], ACTIVE_LIMIT);
        assert!(jobs.jobs.is_empty());
        assert_eq!(jobs.next_id, 0);
        assert!(!jobs.has_pending_notices());
    }

    #[test]
    fn assessment_reuses_only_equivalent_running_work_and_does_not_overbook() {
        let config = config();
        let mut jobs = AgentJobs::default();
        let other_mode = test_job("agent-3", "third", Phase::Running);
        jobs.jobs.extend([
            test_job("agent-1", "first", Phase::Running),
            test_job("agent-2", "second", Phase::Cancelling),
            Job {
                mode: WorkMode::Build,
                ..other_mode
            },
            test_job("agent-4", "private old task", Phase::Completed),
        ]);
        lock(&jobs.jobs[0].progress).output = "private worker output".into();
        let result = assess(
            &mut jobs,
            &config,
            Intent::Requested,
            &[
                ("first", None, true),
                ("second", None, true),
                ("third", None, true),
                ("fourth", None, true),
                ("fourth", None, true),
            ],
        );
        assert_eq!(actions(&result), ["reuse", "spawn", "wait", "wait", "wait"]);
        assert_eq!(result["decisions"][0]["id"], "agent-1");
        assert!(result["decisions"][2].get("id").is_none());
        assert_eq!(result["decisions"][4]["duplicate_of"], 3);
        assert_eq!(result["active"], 3);
        assert_eq!(result["available"], 1);
        assert!(!result.to_string().contains("private"));
        assert!(jobs.jobs.iter().all(|job| !job.announced));
        assert_eq!(jobs.jobs.len(), 4);
    }

    #[test]
    fn assessment_and_spawn_require_identical_managed_target_permissions() {
        let mut config = Config::from_toml("settings.toml".into(), "schema=1\n[profiles.demo]\nprovider='demo'\nmodel='offline'\nsubagents=true\nsubagent_profiles=['review']\n[profiles.review]\nprovider='demo'\nmodel='offline'").unwrap();
        let path =
            std::env::temp_dir().join(format!("turnq-assessment-policy-{}", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        std::io::Write::write_all(&mut file, b"schema=1\ntools=['subagent']\n").unwrap();
        drop(file);
        config.profiles.get_mut("demo").unwrap().managed_policy = Some(path.clone());
        let policy = Arc::new(Policy::load(&config.profiles["demo"]).unwrap());
        std::fs::remove_file(path).unwrap();
        let config = Arc::new(config);
        let selected = Selection::new(&config, "demo").unwrap();
        let op = || Operation::Assess {
            intent: Intent::Requested,
            tasks: vec![Candidate {
                task: "evaluate".into(),
                profile: Some("review".into()),
                independent: true,
            }],
        };
        let mut jobs = AgentJobs::default();
        let stop = AtomicBool::new(false);
        let plan = jobs
            .execute(&selected, Some(&config), op(), WorkMode::Plan, None, &stop)
            .unwrap();
        assert_eq!(actions(&plan), ["spawn"]);
        let managed = jobs
            .execute(
                &selected,
                Some(&config),
                op(),
                WorkMode::Managed,
                Some(&policy),
                &stop,
            )
            .unwrap();
        assert_eq!(actions(&managed), ["blocked"]);
        let denied = jobs
            .execute(
                &selected,
                Some(&config),
                Operation::Spawn {
                    task: "evaluate".into(),
                    name: None,
                    profile: Some("review".into()),
                },
                WorkMode::Managed,
                Some(&policy),
                &stop,
            )
            .unwrap_err();
        assert_eq!(managed["decisions"][0]["reason"], denied);
        assert!(jobs
            .execute(
                &selected,
                Some(&config),
                op(),
                WorkMode::Managed,
                None,
                &stop
            )
            .is_err());
        assert!(jobs.jobs.is_empty());
    }

    #[test]
    fn rejects_unlisted_target_before_provider_is_contacted() {
        let config = config();
        let selected = Selection::new(&config, "demo").unwrap();
        let mut jobs = AgentJobs::default();
        let denied = jobs
            .execute(
                &selected,
                Some(&config),
                Operation::Spawn {
                    task: "hello".into(),
                    name: None,
                    profile: Some("unknown".into()),
                },
                WorkMode::Plan,
                None,
                &AtomicBool::new(false),
            )
            .unwrap_err();
        assert!(denied.contains("is not allowed"));
        assert!(!jobs.has_pending_notices());
    }
}
