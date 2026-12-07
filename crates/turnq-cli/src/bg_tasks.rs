//! Per-window background process manager (`run_command(background=true)` + `task_manage`).
//!
//! Lets the agent start long-running processes (dev servers, watchers, databases,
//! test runners), inspect bounded rolling logs, detect listening URLs, send stdin
//! input, and cleanly stop entire process groups.
//!
//! Lifecycle:
//! - Scoped to the TurnQ chat window (survives `/new` and `/resume` session switches).
//! - Stopped explicitly via `/processes stop ID|all` / `task_manage(action="stop")`
//!   or automatically when TurnQ exits (`Drop`).
//! - Active task index is injected only on compaction/handoff summaries so normal turns
//!   keep their `llama.cpp` KV prefix cache 100% intact.

use crate::coding_tools::{kill_with_children, truncate_output};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const TOOL_MANAGE: &str = "task_manage";
pub const COMPACTION_HEADER: &str =
    "Active background tasks (call `task_manage` to check logs, send input, or stop):";

const MAX_RUNNING_TASKS: usize = 8;
const MAX_TRACKED_TASKS: usize = 24;
const RING_CAPACITY_BYTES: usize = 64 * 1024;
const DEFAULT_START_WAIT_SECS: u64 = 2;
const MAX_START_WAIT_SECS: u64 = 15;
const DEFAULT_TAIL_LINES: usize = 40;
const MAX_TAIL_LINES: usize = 200;
const MAX_URLS_PER_TASK: usize = 8;

#[derive(Debug, Clone)]
pub struct TaskSnapshot {
    pub id: String,
    pub command: String,
    pub pid: u32,
    pub running: bool,
    pub exit_code: Option<i32>,
    pub stopped_by_user: bool,
    pub uptime_secs: u64,
    pub urls: Vec<String>,
    pub last_line: Option<String>,
}

impl TaskSnapshot {
    pub fn status_label(&self) -> String {
        if self.running {
            "running".to_owned()
        } else if self.stopped_by_user {
            "stopped".to_owned()
        } else if let Some(code) = self.exit_code {
            format!("exited ({code})")
        } else {
            "exited".to_owned()
        }
    }
}

#[derive(Default)]
struct OutputRing {
    bytes: VecDeque<u8>,
    total_bytes: usize,
    truncated: bool,
    urls: Vec<String>,
}

impl OutputRing {
    fn push(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        if chunk.len() >= RING_CAPACITY_BYTES {
            self.bytes.clear();
            let start = chunk.len() - RING_CAPACITY_BYTES;
            self.bytes.extend(&chunk[start..]);
            self.truncated = true;
        } else {
            let overflow = (self.bytes.len() + chunk.len()).saturating_sub(RING_CAPACITY_BYTES);
            if overflow > 0 {
                self.bytes.drain(..overflow);
                self.truncated = true;
            }
            self.bytes.extend(chunk);
        }
        if self.urls.len() < MAX_URLS_PER_TASK {
            let text = String::from_utf8_lossy(chunk);
            for url in extract_urls(&text) {
                if self.urls.len() >= MAX_URLS_PER_TASK {
                    break;
                }
                if !self.urls.contains(&url) {
                    self.urls.push(url);
                }
            }
        }
    }

    fn text(&self) -> String {
        let (a, b) = self.bytes.as_slices();
        let mut buf = Vec::with_capacity(a.len() + b.len());
        buf.extend_from_slice(a);
        buf.extend_from_slice(b);
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn tail(&self, max_lines: usize, max_bytes: usize) -> (String, bool) {
        let full = self.text();
        if full.is_empty() {
            return (String::new(), false);
        }
        let lines: Vec<&str> = full.lines().collect();
        let skipped_lines = lines.len().saturating_sub(max_lines);
        let slice = if skipped_lines > 0 {
            lines[skipped_lines..].join("\n")
        } else {
            full
        };
        let (clipped, byte_trunc) = truncate_output(&slice, max_bytes);
        (clipped, self.truncated || skipped_lines > 0 || byte_trunc)
    }

    fn last_nonempty_line(&self) -> Option<String> {
        let full = self.text();
        full.lines()
            .rev()
            .map(|l| strip_ansi(l).trim().to_owned())
            .find(|l| !l.is_empty())
            .map(|l| clip_chars(&l, 100))
    }
}

struct BgTask {
    id: String,
    command: String,
    #[allow(dead_code)]
    cwd: PathBuf,
    pid: u32,
    started_at: Instant,
    ended_at: Option<Instant>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    exit_code: Option<i32>,
    stopped_by_user: bool,
    output: Arc<Mutex<OutputRing>>,
}

impl BgTask {
    fn refresh(&mut self) {
        let Some(child) = self.child.as_mut() else {
            return;
        };
        match child.try_wait() {
            Ok(Some(status)) => {
                self.exit_code = status.code();
                self.ended_at = Some(Instant::now());
                self.stdin = None;
                self.child = None;
            }
            Ok(None) => {}
            Err(_) => {
                self.ended_at = Some(Instant::now());
                self.stdin = None;
                self.child = None;
            }
        }
    }

    fn is_running(&self) -> bool {
        self.child.is_some()
    }

    fn uptime_secs(&self) -> u64 {
        let end = self.ended_at.unwrap_or_else(Instant::now);
        end.saturating_duration_since(self.started_at).as_secs()
    }

    fn stop(&mut self) -> bool {
        self.refresh();
        self.stdin = None;
        if let Some(mut child) = self.child.take() {
            kill_with_children(&mut child);
            self.stopped_by_user = true;
            self.ended_at = Some(Instant::now());
            true
        } else {
            false
        }
    }

    fn snapshot(&self) -> TaskSnapshot {
        let ring = self
            .output
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        TaskSnapshot {
            id: self.id.clone(),
            command: self.command.clone(),
            pid: self.pid,
            running: self.is_running(),
            exit_code: self.exit_code,
            stopped_by_user: self.stopped_by_user,
            uptime_secs: self.uptime_secs(),
            urls: ring.urls.clone(),
            last_line: ring.last_nonempty_line(),
        }
    }
}

#[derive(Default)]
struct TaskState {
    next_id: usize,
    tasks: Vec<BgTask>,
}

impl TaskState {
    fn refresh_all(&mut self) {
        for task in &mut self.tasks {
            task.refresh();
        }
    }

    fn running_count(&mut self) -> usize {
        self.refresh_all();
        self.tasks.iter().filter(|t| t.is_running()).count()
    }

    fn prune_finished(&mut self) {
        while self.tasks.len() > MAX_TRACKED_TASKS {
            if let Some(pos) = self.tasks.iter().position(|t| !t.is_running()) {
                self.tasks.remove(pos);
            } else {
                break;
            }
        }
    }

    fn find_index(&self, raw_id: Option<&str>) -> Result<usize, String> {
        match raw_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) => self
                .tasks
                .iter()
                .position(|t| t.id.eq_ignore_ascii_case(id))
                .ok_or_else(|| {
                    let known: Vec<&str> = self.tasks.iter().map(|t| t.id.as_str()).collect();
                    if known.is_empty() {
                        format!(
                            "No background task {id:?}. No tasks have been started in this chat."
                        )
                    } else {
                        format!(
                            "No background task {id:?}. Known tasks: {}.",
                            known.join(", ")
                        )
                    }
                }),
            None if self.tasks.len() == 1 => Ok(0),
            None => {
                let running: Vec<usize> = self
                    .tasks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| t.is_running().then_some(i))
                    .collect();
                if running.len() == 1 {
                    Ok(running[0])
                } else {
                    Err(
                        "Specify `task_id` (use action \"list\" to see available tasks)."
                            .to_owned(),
                    )
                }
            }
        }
    }
}

#[derive(Default)]
pub struct TaskManager {
    state: Mutex<TaskState>,
}

impl Drop for TaskManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}

impl TaskManager {
    /// Start a shell command in the background, waiting briefly for initial startup logs
    /// or an immediate failure/exit.
    pub fn start(
        &self,
        workspace: &Path,
        command_text: &str,
        wait_secs: Option<u64>,
        max_output_bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<Value, String> {
        let command_text = command_text.trim();
        if command_text.is_empty() {
            return Err("run_command requires a nonempty command string.".to_owned());
        }
        let root = workspace
            .canonicalize()
            .map_err(|error| format!("Cannot resolve workspace root: {error}."))?;

        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let running = state.running_count();
            if running >= MAX_RUNNING_TASKS {
                return Err(format!(
                    "Background task limit reached ({MAX_RUNNING_TASKS} running). Stop an existing task with task_manage before starting another."
                ));
            }
        }

        let mut cmd = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", command_text]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", command_text]);
            c
        };
        cmd.current_dir(&root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd
            .spawn()
            .map_err(|error| format!("Cannot launch background command: {error}."))?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let output = Arc::new(Mutex::new(OutputRing::default()));
        spawn_pipe_reader(child.stdout.take(), Arc::clone(&output));
        spawn_pipe_reader(child.stderr.take(), Arc::clone(&output));

        let wait_for = Duration::from_secs(
            wait_secs
                .unwrap_or(DEFAULT_START_WAIT_SECS)
                .min(MAX_START_WAIT_SECS),
        );
        let started_at = Instant::now();
        let mut ended_at = None;
        let mut exit_code = None;
        let mut exited = false;
        let deadline = started_at + wait_for;
        while Instant::now() < deadline {
            if cancel.load(Ordering::Relaxed) {
                drop(stdin);
                kill_with_children(&mut child);
                return Err("cancelled: background command interrupted during startup.".to_owned());
            }
            match child.try_wait() {
                Ok(Some(status)) => {
                    exit_code = status.code();
                    ended_at = Some(Instant::now());
                    exited = true;
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(_) => break,
            }
        }
        if !exited {
            if let Ok(Some(status)) = child.try_wait() {
                exit_code = status.code();
                ended_at = Some(Instant::now());
                exited = true;
            }
        }
        // Give pipe readers a brief beat to flush final bytes if the process just exited.
        if exited {
            std::thread::sleep(Duration::from_millis(40));
        }

        let (task_id, snap, startup_output, truncated) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.next_id += 1;
            let id = format!("bg-{}", state.next_id);
            let task = BgTask {
                id: id.clone(),
                command: command_text.to_owned(),
                cwd: root,
                pid,
                started_at,
                ended_at,
                child: (!exited).then_some(child),
                stdin: (!exited).then_some(stdin).flatten(),
                exit_code,
                stopped_by_user: false,
                output: Arc::clone(&output),
            };
            let snap = task.snapshot();
            let (out_text, trunc) = task
                .output
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .tail(DEFAULT_TAIL_LINES, max_output_bytes.min(8 * 1024));
            state.tasks.push(task);
            state.prune_finished();
            (id, snap, out_text, trunc)
        };

        Ok(json!({
            "task_id": task_id,
            "background": true,
            "status": snap.status_label(),
            "running": snap.running,
            "pid": snap.pid,
            "exit_code": snap.exit_code,
            "command": snap.command,
            "urls": snap.urls,
            "output": startup_output,
            "truncated": truncated,
        }))
    }

    /// Execute `task_manage(action, task_id?, input?, tail_lines?)`.
    pub fn execute_manage(&self, args: &Value, max_output_bytes: usize) -> Value {
        let Some(action) = args
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return json!({"error": "task_manage requires `action`: list, status, input, or stop."});
        };
        let tail_lines = args
            .get("tail_lines")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_TAIL_LINES)
            .clamp(1, MAX_TAIL_LINES);
        let task_id = args.get("task_id").and_then(Value::as_str);

        match action {
            "list" => {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.refresh_all();
                let running_count = state.tasks.iter().filter(|t| t.is_running()).count();
                let items: Vec<Value> = state
                    .tasks
                    .iter()
                    .map(|t| {
                        let s = t.snapshot();
                        json!({
                            "task_id": s.id,
                            "status": s.status_label(),
                            "running": s.running,
                            "pid": s.pid,
                            "uptime_secs": s.uptime_secs,
                            "exit_code": s.exit_code,
                            "urls": s.urls,
                            "command": s.command,
                            "last_line": s.last_line,
                        })
                    })
                    .collect();
                json!({
                    "tasks": items,
                    "running_count": running_count,
                    "total_count": items.len(),
                })
            }
            "status" | "logs" => {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.refresh_all();
                let idx = match state.find_index(task_id) {
                    Ok(idx) => idx,
                    Err(err) => return json!({"error": err}),
                };
                let task = &state.tasks[idx];
                let snap = task.snapshot();
                let (out_text, truncated) = task
                    .output
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .tail(tail_lines, max_output_bytes.min(12 * 1024));
                json!({
                    "task_id": snap.id,
                    "status": snap.status_label(),
                    "running": snap.running,
                    "pid": snap.pid,
                    "uptime_secs": snap.uptime_secs,
                    "exit_code": snap.exit_code,
                    "urls": snap.urls,
                    "command": snap.command,
                    "output": out_text,
                    "truncated": truncated,
                })
            }
            "input" => {
                let Some(input) = args.get("input").and_then(Value::as_str) else {
                    return json!({"error": "task_manage action \"input\" requires a string `input`."});
                };
                let output_ref = {
                    let mut state = self
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    state.refresh_all();
                    let idx = match state.find_index(task_id) {
                        Ok(idx) => idx,
                        Err(err) => return json!({"error": err}),
                    };
                    let task = &mut state.tasks[idx];
                    if !task.is_running() {
                        return json!({
                            "error": format!("Task {} is not running ({}).", task.id, task.snapshot().status_label())
                        });
                    }
                    let Some(stdin) = task.stdin.as_mut() else {
                        return json!({"error": format!("Task {} stdin is closed.", task.id)});
                    };
                    if let Err(err) = stdin
                        .write_all(input.as_bytes())
                        .and_then(|()| stdin.flush())
                    {
                        return json!({"error": format!("Failed writing to task {} stdin: {err}.", task.id)});
                    }
                    (task.id.clone(), Arc::clone(&task.output))
                };
                // Give the process a short moment to react to the input.
                std::thread::sleep(Duration::from_millis(250));
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.refresh_all();
                let snap = state
                    .tasks
                    .iter()
                    .find(|t| t.id == output_ref.0)
                    .map(BgTask::snapshot);
                let (out_text, truncated) = output_ref
                    .1
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .tail(tail_lines, max_output_bytes.min(8 * 1024));
                json!({
                    "ok": true,
                    "task_id": output_ref.0,
                    "status": snap.as_ref().map(TaskSnapshot::status_label).unwrap_or_else(|| "running".into()),
                    "running": snap.as_ref().is_some_and(|s| s.running),
                    "bytes_written": input.len(),
                    "output": out_text,
                    "truncated": truncated,
                })
            }
            "stop" | "kill" => {
                if task_id.is_some_and(|id| id.trim().eq_ignore_ascii_case("all")) {
                    let stopped = self.stop_all();
                    return json!({
                        "ok": true,
                        "action": "stopped_all",
                        "stopped_count": stopped,
                    });
                }
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.refresh_all();
                let idx = match state.find_index(task_id) {
                    Ok(idx) => idx,
                    Err(err) => return json!({"error": err}),
                };
                let task = &mut state.tasks[idx];
                let was_running = task.stop();
                let snap = task.snapshot();
                let (out_text, truncated) = task
                    .output
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .tail(20, max_output_bytes.min(4 * 1024));
                json!({
                    "ok": true,
                    "task_id": snap.id,
                    "status": snap.status_label(),
                    "was_running": was_running,
                    "output": out_text,
                    "truncated": truncated,
                })
            }
            other => json!({
                "error": format!("Unknown task_manage action {other:?}. Use list, status, input, or stop.")
            }),
        }
    }

    pub fn running_count(&self) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.running_count()
    }

    pub fn snapshots(&self) -> Vec<TaskSnapshot> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.refresh_all();
        state.tasks.iter().map(BgTask::snapshot).collect()
    }

    pub fn tail_logs(
        &self,
        id: &str,
        max_lines: usize,
    ) -> Result<(TaskSnapshot, String, bool), String> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.refresh_all();
        let idx = state.find_index(Some(id))?;
        let task = &state.tasks[idx];
        let snap = task.snapshot();
        let (text, trunc) = task
            .output
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .tail(max_lines, 12 * 1024);
        Ok((snap, text, trunc))
    }

    pub fn stop_one(&self, id: &str) -> Result<(TaskSnapshot, bool), String> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.refresh_all();
        let idx = state.find_index(Some(id))?;
        let task = &mut state.tasks[idx];
        let was_running = task.stop();
        Ok((task.snapshot(), was_running))
    }

    /// Stop (if still running) and remove a single process from the tracked list.
    pub fn remove_one(&self, id: &str) -> Result<(TaskSnapshot, bool), String> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.refresh_all();
        let idx = state.find_index(Some(id))?;
        let mut task = state.tasks.remove(idx);
        let was_running = task.stop();
        Ok((task.snapshot(), was_running))
    }

    /// Remove all exited/stopped processes from the list while keeping running ones alive.
    pub fn remove_finished(&self) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.refresh_all();
        let before = state.tasks.len();
        state.tasks.retain(BgTask::is_running);
        before.saturating_sub(state.tasks.len())
    }

    /// Stop all running tasks (keeping exited snapshots for inspection until cleared).
    pub fn stop_all(&self) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut stopped = 0usize;
        for task in &mut state.tasks {
            if task.stop() {
                stopped += 1;
            }
        }
        stopped
    }

    /// Stop all running tasks and wipe all tracked task history (used on `/processes clear`).
    pub fn clear_all(&self) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut stopped = 0usize;
        for task in &mut state.tasks {
            if task.stop() {
                stopped += 1;
            }
        }
        state.tasks.clear();
        state.next_id = 0;
        stopped
    }

    /// Compact summary of running background tasks for compaction & Goal Mode handoffs.
    pub fn compaction_index(&self) -> Option<String> {
        let snaps: Vec<TaskSnapshot> = self.snapshots().into_iter().filter(|s| s.running).collect();
        if snaps.is_empty() {
            return None;
        }
        let mut out = format!("{COMPACTION_HEADER}\n");
        for s in snaps {
            let urls = if s.urls.is_empty() {
                String::new()
            } else {
                format!(" ({})", s.urls.join(", "))
            };
            out.push_str(&format!(
                "- {} [running, pid {}]: {}{}\n",
                s.id,
                s.pid,
                clip_chars(&s.command, 80),
                urls
            ));
        }
        Some(out.trim_end().to_owned())
    }

    /// Human-readable summary for `/processes` in plain mode, live modals, or notices.
    pub fn format_summary(&self) -> String {
        let snaps = self.snapshots();
        if snaps.is_empty() {
            return "No background processes in this window. The model can start one with run_command(background=true)."
                .to_owned();
        }
        let running = snaps.iter().filter(|s| s.running).count();
        let mut out = format!(
            "Background processes ({} total, {} running; stay alive across /new, stopped on /exit):",
            snaps.len(),
            running
        );
        for s in &snaps {
            let dot = if s.running { "●" } else { "○" };
            let urls = if s.urls.is_empty() {
                String::new()
            } else {
                format!(" · {}", s.urls.join(", "))
            };
            out.push_str(&format!(
                "\n  {dot} {}  {} · pid {} · {}{urls}\n    $ {}",
                s.id,
                s.status_label(),
                s.pid,
                format_uptime(s.uptime_secs),
                clip_chars(&s.command, 90)
            ));
            if let Some(last) = &s.last_line {
                out.push_str(&format!("\n    last: {last}"));
            }
        }
        out.push_str("\n\nUse /processes logs ID, /processes stop ID, or /processes stop all.");
        out
    }

    pub fn status_line(&self) -> Option<String> {
        let snaps = self.snapshots();
        let running: Vec<&TaskSnapshot> = snaps.iter().filter(|s| s.running).collect();
        if running.is_empty() {
            return None;
        }
        let preview: Vec<String> = running
            .iter()
            .take(3)
            .map(|s| {
                if let Some(url) = s.urls.first() {
                    format!("{}: {url}", s.id)
                } else {
                    format!("{}: {}", s.id, clip_chars(&s.command, 32))
                }
            })
            .collect();
        Some(format!(
            "{} running ({}) · /processes",
            running.len(),
            preview.join(", ")
        ))
    }
}

pub fn manage_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_MANAGE,
            "description": "Manage background tasks: list, status/logs, stdin input, or stop.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "status", "input", "stop"] },
                    "task_id": { "type": "string" },
                    "input": { "type": "string" },
                    "tail_lines": { "type": "integer", "minimum": 1, "maximum": 200 }
                },
                "required": ["action"]
            }
        }
    })
}

pub fn format_uptime(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m{}s", secs / 60, secs % 60)
    } else {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    }
}

fn spawn_pipe_reader(pipe: Option<impl Read + Send + 'static>, output: Arc<Mutex<OutputRing>>) {
    let Some(mut pipe) = pipe else {
        return;
    };
    std::thread::spawn(move || {
        let mut buf = [0_u8; 8 * 1024];
        while let Ok(read) = pipe.read(&mut buf) {
            if read == 0 {
                break;
            }
            output
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(&buf[..read]);
        }
    });
}

fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn extract_urls(text: &str) -> Vec<String> {
    let clean = strip_ansi(text);
    let mut urls = Vec::new();
    for token in clean.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | '<' | '>' | '"' | '\'' | ',' | ';'
            )
        });
        let Some(pos) = trimmed.find("http://").or_else(|| trimmed.find("https://")) else {
            continue;
        };
        let candidate = trimmed[pos..].trim_end_matches(['.', ',', ';', ')', ']', '>', '"', '\'']);
        let after_scheme = candidate
            .strip_prefix("http://")
            .or_else(|| candidate.strip_prefix("https://"))
            .unwrap_or("");
        if after_scheme.is_empty() || after_scheme.contains(char::is_whitespace) {
            continue;
        }
        let url = candidate.to_owned();
        if !urls.contains(&url) {
            urls.push(url);
        }
    }
    urls
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = head.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", trimmed.trim_end())
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_urls_ignoring_ansi_codes() {
        let log = "\x1b[32m  ➜  Local:   http://localhost:5173/\x1b[0m\n  Network: http://192.168.1.5:5173/\n";
        let urls = extract_urls(log);
        assert_eq!(
            urls,
            vec!["http://localhost:5173/", "http://192.168.1.5:5173/"]
        );
    }

    #[test]
    fn ring_buffer_caps_bytes_and_returns_tail_lines() {
        let mut ring = OutputRing::default();
        for i in 0..100 {
            ring.push(format!("line-{i:03}\n").as_bytes());
        }
        let (tail, trunc) = ring.tail(3, 4096);
        assert!(trunc);
        assert_eq!(tail, "line-097\nline-098\nline-099");
    }

    #[cfg(unix)]
    #[test]
    fn starts_detects_url_accepts_stdin_and_stops_cleanly() {
        let mgr = TaskManager::default();
        let cancel = AtomicBool::new(false);
        let dir = std::env::temp_dir();
        let started = mgr
            .start(
                &dir,
                "echo 'Ready at http://127.0.0.1:4321'; read line; echo \"GOT:$line\"; sleep 30",
                Some(1),
                4096,
                &cancel,
            )
            .unwrap();
        assert_eq!(started["running"], true);
        assert_eq!(started["task_id"], "bg-1");
        assert_eq!(started["urls"], json!(["http://127.0.0.1:4321"]));
        assert_eq!(mgr.running_count(), 1);

        let idx = mgr.compaction_index().unwrap();
        assert!(idx.contains("bg-1"));
        assert!(idx.contains("http://127.0.0.1:4321"));

        let sent = mgr.execute_manage(
            &json!({"action": "input", "task_id": "bg-1", "input": "hello\n"}),
            4096,
        );
        assert_eq!(sent["ok"], true);
        assert!(sent["output"].as_str().unwrap().contains("GOT:hello"));

        let stopped = mgr.execute_manage(&json!({"action": "stop", "task_id": "bg-1"}), 4096);
        assert_eq!(stopped["ok"], true);
        assert_eq!(stopped["was_running"], true);
        assert_eq!(mgr.running_count(), 0);
        assert!(mgr.compaction_index().is_none());
    }
}
