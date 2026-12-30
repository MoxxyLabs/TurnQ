use crate::config::{Config, Thinking};
use crate::events::{terminal_text, OutputMode, TurnOutput};
use crate::images::PromptInput;
use crate::paths::PathExt;
use crate::provider::Backend;
use crate::session::{Selection, Session};
use crate::setup;
use crate::terminal::{self, Chat, Choice, Header};
use crate::{adapter_scale, cancel_token, select_adapter, CliError};
use std::io::{self, BufRead, IsTerminal, StderrLock, StdinLock, StdoutLock, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const COMMANDS: &[(&str, &str)] = &[
    ("/help", "Show commands and keys"),
    ("/status", "Show the model, engine and context"),
    (
        "/goal",
        "Autonomous Goal Mode: /goal <objective>, status, resume, stop",
    ),
    (
        "/queue",
        "View, edit, or clear queued steering messages (/queue, rm N, clear, send)",
    ),
    (
        "/tasks",
        "View or clear the model's current task checklist (/tasks, clear)",
    ),
    (
        "/processes",
        "Inspect logs or stop background processes (/processes, logs ID, stop ID|all)",
    ),
    (
        "/think",
        "Choose reasoning mode: off, low, medium, high, xhigh, on, auto (xhigh thinks up to 8,192 tokens, about 4 minutes on an M1 Max)",
    ),
    (
        "/persistent",
        "Goal Mode without budgets, for work that takes days: /persistent <objective>",
    ),
    ("/reasoning", "View or hide the reasoning behind a reply"),
    ("/activity", "Expand or inspect tool calls in a reply"),
    ("/model", "Switch to another installed model"),
    (
        "/adapters",
        "Show active LoRA adapters and enable, disable, or pin them",
    ),
    ("/engine", "Show or stop the local llama-server"),
    ("/logs", "Show TurnQ or engine log tail"),
    ("/tools", "List tools available to the model"),
    (
        "/computer",
        "Enable, disable, or inspect desktop computer control: on, off, status",
    ),
    (
        "/yolo",
        "Toggle YOLO mode (auto-approve all tool & app prompts): on, off, status",
    ),
    (
        "/index",
        "Local workspace RAG index in background (/index, on, off, refresh, clear)",
    ),
    (
        "/foundry",
        "Enable, disable, index, or inspect TurnQ Foundry RAG: on, off, index, use, list, status",
    ),
    (
        "/packs",
        "Inspect, pin, search, pull, or sync Foundry Doc Packs: status, list, auto, off, use, search, pull, sync",
    ),
    (
        "/mcp",
        "Show MCP servers, /mcp load|unload NAME, /mcp login NAME, or /mcp reload",
    ),
    ("/compact", "Summarize earlier turns to free context"),
    (
        "/rewind",
        "Undo the last N turns, their file edits, or both (/rewind, /rewind N [both|chat|code])",
    ),
    (
        "/memory",
        "View, traverse, invalidate, or clear chat memory graph (/memory, clear, rm KEY, invalidate KEY)",
    ),
    (
        "/scratch",
        "Inspect or clear this chat's temporary scratchpad scripts (/scratch, view NAME, clear)",
    ),
    (
        "/file",
        "Attach a local text file to your next message (/file PATH, list, rm N, clear)",
    ),
    ("/context", "View or change the context window size"),
    ("/resume", "Resume a saved conversation session"),
    ("/new", "Start an empty conversation"),
    ("/clear", "Clear the view and keep the model context"),
    ("/update", "Check for a newer TurnQ release"),
    ("/exit", "Close TurnQ"),
];

const ADD_MODEL: &str = "Add a model…";

pub(crate) enum StartupResume {
    None,
    Pick,
    Loaded(crate::session_store::SessionSummary),
}

struct SessionMeta {
    id: String,
    title: Option<String>,
    created_at_ms: u64,
    cwd: PathBuf,
    total_turns: usize,
    total_messages: usize,
}

impl SessionMeta {
    fn fresh() -> Self {
        Self {
            id: crate::session_store::generate_id(),
            title: None,
            created_at_ms: crate::session_store::now_ms(),
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            total_turns: 0,
            total_messages: 0,
        }
    }
}

pub(crate) fn run(
    config: Config,
    explicit_profile: Option<&str>,
    initial_context: Option<u32>,
    initial_yolo: bool,
    startup_resume: StartupResume,
) -> Result<(), CliError> {
    let mut config = config;
    let name = config
        .initial_profile(explicit_profile)
        .map_err(CliError::usage)?;
    let mut current = Selection::new(&config, name).map_err(CliError::usage)?;
    if let Some(context) = initial_context {
        current
            .set_context_tokens(context)
            .map_err(CliError::usage)?;
    }
    let mut session = Session::new();
    session.soft_loop = std::env::var_os("TURNQ_SOFT_LOOP").is_some_and(|value| value == "1");
    session.yolo_mode = initial_yolo;
    let mut meta = SessionMeta::fresh();
    let mut resumed_ui: Option<(Vec<Vec<serde_json::Value>>, Option<terminal::HistoryPager>)> =
        None;
    let mut resumed_notice: Option<String> = None;
    let mut open_picker_on_start = false;
    match startup_resume {
        StartupResume::None => {
            session.memory.bind_session(meta.id.clone());
            session.scratch.bind_session(meta.id.clone());
            session.todo.bind_session(meta.id.clone());
            session.rewind.bind_session(&meta.id);
        }
        StartupResume::Pick => {
            session.memory.bind_session(meta.id.clone());
            session.scratch.bind_session(meta.id.clone());
            session.todo.bind_session(meta.id.clone());
            session.rewind.bind_session(&meta.id);
            open_picker_on_start = true;
        }
        StartupResume::Loaded(summary) => {
            let budget = resume_byte_budget(&current);
            let resumed =
                crate::session_store::load_for_resume(summary, budget).map_err(CliError::usage)?;
            let (notice, ui_turns, pager) = install_resumed(&mut meta, &mut session, resumed);
            resumed_notice = Some(notice);
            resumed_ui = Some((ui_turns, pager));
        }
    }
    session.project_instructions();
    session.mcp = crate::mcp::Mcp::start(&config.mcp_servers, Some(config.path()));
    let mut console = Console::open(&current, &session)?;
    let cancel = cancel_token()?;
    if let Some((ui_turns, pager)) = resumed_ui {
        console.restore_history(&ui_turns, pager);
        console.update(&current, &session);
    }
    console.palette(&config, &current);
    console.set_prewarm(session.warm_up(&current));
    crate::logging::info(
        "session",
        &format!(
            "opened id={} profile={} model={} provider={} ctx={}",
            meta.id,
            current.name,
            current.profile.model,
            current.profile.provider.label(),
            crate::session::effective_context_tokens(&current)
        ),
    );
    if let Some(notice) = resumed_notice {
        console.notice(&notice)?;
    }
    if let Some(notice) = crate::update::startup_update_notice() {
        console.notice(&notice)?;
    }
    if current.computer_control_enabled() {
        console.notice(
            "Computer control is enabled for this profile (use /computer off to disable or /computer status to check permissions).",
        )?;
    }
    if current.foundry_enabled() {
        let workspace = session.workspace_dir().ok();
        let active = current.active_foundry_indexes(workspace.as_deref());
        console.notice(&format!(
            "TurnQ Foundry RAG: {}",
            crate::foundry::session_status_line(true, &active)
        ))?;
    }
    if open_picker_on_start {
        resume_picker(&mut meta, &current, &mut session, &mut console)?;
    }
    maybe_init_workspace_index(&current, &mut session, &mut console)?;
    let mut attached_files: Vec<crate::attachments::AttachedFile> = Vec::new();
    loop {
        cancel.store(false, Ordering::Relaxed);
        let Some(input) = console.read()? else {
            return Ok(());
        };
        if input.is_empty() {
            continue;
        }
        cancel.store(false, Ordering::Relaxed);
        let command = (!input.has_images())
            .then(|| input.text.strip_prefix('/'))
            .flatten();
        let Some(command) = command else {
            let effective_input = if attached_files.is_empty() {
                input
            } else {
                let text = crate::attachments::format_prompt_with_attachments(
                    &attached_files,
                    &input.text,
                );
                let prefix_len = text.len().saturating_sub(input.text.len());
                let images = input
                    .images
                    .into_iter()
                    .map(|mut img| {
                        img.range = (img.range.start + prefix_len)..(img.range.end + prefix_len);
                        img
                    })
                    .collect();
                attached_files.clear();
                PromptInput { text, images }
            };
            let before_turns = session.history().len();
            console.generate(&mut session, &current, &meta.id, &effective_input, &cancel)?;
            persist_after_turn(&mut meta, &current, &session, before_turns);
            for failure in session.mcp.take_failures() {
                crate::logging::warn("mcp", &failure);
                console.notice(&failure)?;
            }
            continue;
        };
        let (updated, target) = match handle_command(
            command,
            &config,
            &mut current,
            &mut session,
            &mut meta,
            &mut console,
            &cancel,
            &mut attached_files,
        )? {
            CommandResult::Exit => return Ok(()),
            CommandResult::Continue => continue,
            CommandResult::ProfileChanged => {
                console.palette(&config, &current);
                console.set_prewarm(session.warm_up(&current));
                continue;
            }
            CommandResult::Reload(updated) => (*updated, current.name.to_owned()),
            CommandResult::Setup => {
                let Some(added) = console.add_model(config.path().to_path_buf())? else {
                    continue;
                };
                added
            }
        };
        // The configuration file changed. Swap it in and select the profile again.
        let previous = current.name.to_owned();
        let previous_backend = current.backend.clone();
        let adapter = current.adapter.take();
        let manual = current.manual_adapter;
        let disabled = std::mem::take(&mut current.disabled_adapters);
        let context_override = current.context_tokens_override;
        drop(current);
        config = updated;
        let usable = Selection::new(&config, &target).map(|_| ());
        let (target, changed) = match usable {
            Ok(()) => {
                let changed = target != previous;
                (target, changed)
            }
            Err(error) => {
                console.notice(&format!("Cannot use {target}. {error}"))?;
                (previous, false)
            }
        };
        let key = config
            .profiles
            .get_key_value(&target)
            .map(|(key, _)| key.as_str())
            .ok_or_else(|| {
                CliError::usage(format!(
                    "Profile {target:?} is missing from the updated configuration."
                ))
            })?;
        current = Selection::new(&config, key).map_err(CliError::usage)?;
        if changed {
            session.model_changed();
        } else {
            current.adapter = adapter;
            current.manual_adapter = manual;
            current.disabled_adapters = disabled
                .into_iter()
                .filter(|name| current.profile.adapters.contains(name))
                .collect();
            if let Some(ctx) = context_override {
                let _ = current.set_context_tokens(ctx);
            }
        }
        let backend_changed = current.backend != previous_backend;
        if backend_changed {
            session.provider.stop();
        }
        console.update(&current, &session);
        console.palette(&config, &current);
        if changed {
            console.notice(&status(&current, &mut session))?;
        }
        if changed || backend_changed {
            console.set_prewarm(session.warm_up(&current));
        }
    }
}

enum CommandResult {
    Continue,
    ProfileChanged,
    Reload(Box<Config>),
    Setup,
    Exit,
}

fn handle_command<'a>(
    command: &str,
    config: &'a Config,
    current: &mut Selection<'a>,
    session: &mut Session,
    meta: &mut SessionMeta,
    console: &mut Console,
    cancel: &AtomicBool,
    attached_files: &mut Vec<crate::attachments::AttachedFile>,
) -> io::Result<CommandResult> {
    let (name, arguments) = split_argument(command);
    let words: Vec<_> = arguments.split_whitespace().collect();
    match (name, words.as_slice()) {
        ("exit" | "quit", []) => return Ok(CommandResult::Exit),
        ("help", []) => {
            console.notice(&help_text())?;
        }
        ("status", []) => console.notice(&status(current, session))?,
        ("file", [] | ["list"]) => {
            console.notice(&crate::attachments::format_attachment_list(attached_files))?;
        }
        ("file", ["clear"]) => {
            attached_files.clear();
            console.notice("Cleared attached files.")?;
        }
        ("file", ["rm" | "remove", raw_idx]) => match raw_idx.parse::<usize>() {
            Ok(idx) if idx >= 1 && idx <= attached_files.len() => {
                let removed = attached_files.remove(idx - 1);
                console.notice(&format!("Removed attachment: {}", removed.display_path()))?;
            }
            _ => {
                console.notice("Use /file rm <N> with a 1-based index from /file list.")?;
            }
        },
        ("file", _) => {
            let existing: usize = attached_files.iter().map(|f| f.bytes).sum();
            match crate::attachments::load_attached_file(arguments, existing) {
                Ok(file) => {
                    let path = file.display_path();
                    let bytes = file.bytes;
                    attached_files.push(file);
                    console.notice(&format!(
                        "Attached {path} ({bytes} bytes). It will be included in your next message ({} attached; /file list to view).",
                        attached_files.len()
                    ))?;
                }
                Err(err) => {
                    console.notice(&err)?;
                }
            }
        }
        ("goal" | "persistent", _) => {
            let persistent = name == "persistent";
            handle_goal(
                arguments, persistent, current, session, meta, console, cancel,
            )?;
            return Ok(CommandResult::Continue);
        }
        ("update", []) => console.notice(&crate::update::check_for_repl())?,
        ("think", []) => return select_or_toggle_thinking(config, current, session, console),
        ("think", [choice]) if Thinking::parse(choice).is_some() => {
            return set_thinking(config, current, session, console, Thinking::parse(choice))
        }
        ("think", _) => console.notice(&format!(
            "Use /think to switch, or /think with {}.",
            Thinking::CHOICES
        ))?,
        ("reasoning", []) => console.reasoning()?,
        ("activity", []) => console.activity()?,
        ("engine", []) if console.is_screen() => {
            select_engine(session, console)?;
        }
        ("engine", [] | ["status"]) => {
            let st = crate::provider::daemon::status();
            console.notice(crate::provider::daemon::render_status(&st).trim_end())?;
        }
        ("engine", ["stop"]) => {
            engine_stop(session, console)?;
        }
        ("engine", _) => console.notice("Use /engine, /engine status or /engine stop.")?,
        ("logs", []) if console.is_screen() => {
            select_logs(console)?;
        }
        ("logs", []) => show_logs(console, false)?,
        ("logs", ["engine"]) => show_logs(console, true)?,
        ("logs", ["clear"]) => clear_logs_cmd(console)?,
        ("logs", _) => console.notice("Use /logs, /logs engine or /logs clear.")?,
        ("new", []) => {
            session.clear_history();
            attached_files.clear();
            session.project_instructions();
            session.clear_applied_adapter();
            *meta = SessionMeta::fresh();
            session.memory.bind_session(meta.id.clone());
            session.scratch.bind_session(meta.id.clone());
            session.todo.bind_session(meta.id.clone());
            session.rewind.bind_session(&meta.id);
            console.clear()?;
            console.update(current, session);
            let running_procs = session.tasks.running_count();
            if running_procs > 0 {
                let noun = if running_procs == 1 {
                    "process"
                } else {
                    "processes"
                };
                console.notice(&format!(
                    "New conversation started ({running_procs} background {noun} still running · /processes to manage)."
                ))?;
            } else {
                console.notice("New conversation started.")?;
            }
        }
        ("resume" | "sessions", []) => {
            resume_picker(meta, current, session, console)?;
        }
        ("resume" | "sessions", ["last"]) => {
            match crate::session_store::resolve_latest(Some(&meta.cwd), Some(&meta.id)) {
                Some(summary) => apply_resumed_session(meta, current, session, console, summary)?,
                None => console.notice("No other saved sessions found.")?,
            }
        }
        ("resume" | "sessions", ["rm" | "delete", query]) => {
            match crate::session_store::delete(query) {
                Ok(id) => console.notice(&format!("Deleted session {id}."))?,
                Err(error) => console.notice(&error)?,
            }
        }
        ("resume" | "sessions", [query]) => match crate::session_store::resolve_by_query(query) {
            Ok(summary) => apply_resumed_session(meta, current, session, console, summary)?,
            Err(error) => console.notice(&error)?,
        },
        ("resume" | "sessions", _) => console.notice(
            "Use /resume to choose a saved session, /resume last, /resume ID, or /resume rm ID.",
        )?,
        ("clear", []) => {
            console.clear_view()?;
            console.notice(
                "View cleared. The model still has the conversation. Use /new for an empty one.",
            )?;
        }
        ("compact", []) => {
            console.sync_live_commands(current, session, &meta.id);
            let result = console.task(cancel, || session.compact(current, cancel))?;
            console.update(current, session);
            match result {
                Ok(notice) => {
                    persist_rewrite(meta, current, session);
                    console.notice(&notice)?;
                }
                Err(error) => console.notice(&failure_text(&error, !console.is_screen()))?,
            }
        }
        ("rewind" | "undo", _) => {
            handle_rewind(arguments, current, session, meta, console)?;
        }
        ("index", _) => {
            handle_index(arguments, current, session, &meta.id, console)?;
        }
        ("memory", []) if console.is_screen() => {
            select_memory(current, session, &meta.id, console)?;
        }
        ("memory", [] | ["list"]) => {
            if console.is_screen() {
                console.sync_live_commands(current, session, &meta.id);
                console.modal(
                    "Chat Memory Graph",
                    session.memory.format_summary(),
                    Some("/memory".to_owned()),
                )?;
            } else {
                console.notice(&session.memory.format_summary())?;
            }
        }
        ("memory", ["view" | "show", key]) => match session.memory.format_node_detail(key) {
            Some(detail) => {
                if console.is_screen() {
                    console.modal(&format!("Memory: {key}"), detail, None)?;
                } else {
                    console.notice(&detail)?;
                }
            }
            None => console.notice(&format!(
                "No memory node matching {key:?}. Use /memory to list saved nodes."
            ))?,
        },
        ("memory", ["invalidate", key]) => {
            if session.memory.invalidate(key) {
                console.notice(&format!("Invalidated memory node {key:?}."))?;
            } else {
                console.notice(&format!(
                    "No active memory node matching {key:?}. Use /memory to list saved nodes."
                ))?;
            }
        }
        ("memory", ["clear"]) => {
            session.memory.clear();
            console.notice("Chat memory cleared.")?;
        }
        ("memory", ["rm" | "delete", key]) => {
            if session.memory.remove(key) {
                console.notice(&format!("Removed memory key {key:?}."))?;
            } else {
                console.notice(&format!(
                    "No memory key matching {key:?}. Use /memory to list saved keys."
                ))?;
            }
        }
        ("memory", _) => {
            console.notice(
                "Use /memory to inspect the memory graph, /memory view KEY, /memory invalidate KEY, /memory rm KEY, or /memory clear.",
            )?;
        }
        ("processes" | "bg", []) => {
            handle_tasks_interactive(current, session, &meta.id, console)?;
        }
        ("processes" | "bg", ["list"]) => {
            if console.is_screen() {
                console.sync_live_commands(current, session, &meta.id);
                console.modal(
                    "Background Processes",
                    session.tasks.format_summary(),
                    Some("/processes".to_owned()),
                )?;
            } else {
                console.notice(&session.tasks.format_summary())?;
            }
        }
        ("processes" | "bg", ["logs" | "status", id]) => {
            show_task_logs(current, session, &meta.id, console, id)?;
        }
        ("processes" | "bg", ["stop" | "kill", "all"]) => {
            let stopped = session.tasks.stop_all();
            console.update(current, session);
            if stopped == 0 {
                console.notice("No running background processes to stop.")?;
            } else {
                let noun = if stopped == 1 { "process" } else { "processes" };
                console.notice(&format!("Stopped {stopped} background {noun}."))?;
            }
        }
        ("processes" | "bg", ["stop" | "kill", id]) => match session.tasks.stop_one(id) {
            Ok((snap, was_running)) => {
                console.update(current, session);
                if was_running {
                    console.notice(&format!(
                        "Stopped background process {} ({}).",
                        snap.id, snap.command
                    ))?;
                } else {
                    console.notice(&format!(
                        "Background process {} was already {}.",
                        snap.id,
                        snap.status_label()
                    ))?;
                }
            }
            Err(err) => console.notice(&err)?,
        },
        ("processes" | "bg", ["clear"]) => {
            let stopped = session.tasks.clear_all();
            console.update(current, session);
            if stopped > 0 {
                let noun = if stopped == 1 { "process" } else { "processes" };
                console.notice(&format!(
                    "Cleared background processes (stopped {stopped} running {noun})."
                ))?;
            } else {
                console.notice("Cleared background process history.")?;
            }
        }
        ("processes" | "bg", _) => {
            console.notice(
                "Use /processes to manage processes, /processes list, /processes logs ID, /processes stop ID|all, or /processes clear.",
            )?;
        }
        ("tasks" | "plan" | "todo", _) if session.has_active_goal() => {
            console.notice(
                "Goal Mode is active — /tasks cannot run alongside a goal. Use /goal status to view progress or /goal stop to switch back to tasks.",
            )?;
        }
        ("tasks" | "plan" | "todo", []) if console.is_screen() => {
            select_plan(session, console)?;
        }
        ("tasks" | "plan" | "todo", [] | ["list" | "status"]) => {
            console.notice(&session.todo.format_summary())?;
        }
        ("tasks" | "plan" | "todo", ["clear"]) => {
            let (_, total) = session.todo.counts();
            session.todo.clear();
            if total == 0 {
                console.notice("No tasks to clear.")?;
            } else {
                console.notice("Task checklist cleared.")?;
            }
        }
        ("tasks" | "plan" | "todo", _) => {
            console.notice("Use /tasks to inspect the checklist or /tasks clear to dismiss it.")?;
        }
        ("scratch", []) if console.is_screen() => {
            select_scratch(session, console)?;
        }
        ("scratch", [] | ["list"]) => {
            console.notice(&session.scratch.format_summary())?;
        }
        ("scratch", ["view" | "cat" | "show", name]) => show_scratch_script(session, console, name)?,
        ("scratch", ["clear"]) => clear_scratch_cmd(session, console)?,
        ("scratch", _) => {
            console.notice(
                "Use /scratch to list scripts, /scratch view NAME to inspect one, or /scratch clear to remove them.",
            )?;
        }
        ("context" | "ctx", []) => return select_context(config, current, session, console),
        ("context" | "ctx", [size]) => {
            return apply_context_arg(config, current, session, console, size, false);
        }
        ("context" | "ctx", [size, "--session"] | ["--session", size]) => {
            return apply_context_arg(config, current, session, console, size, true);
        }
        ("context" | "ctx", _) => console.notice(
            "Use /context to choose a size, /context auto to size it for this machine, or /context SIZE (for example /context 32k or /context 16384). Add --session to change only this chat.",
        )?,
        ("model", []) => {
            let mut choices: Vec<_> = config
                .profiles
                .iter()
                .map(|(name, profile)| {
                    Choice::new(
                        name,
                        format!("{} · {}", profile.model, profile.destination()),
                    )
                })
                .collect();
            choices.push(Choice::new(ADD_MODEL, "Install KERN or use a local GGUF"));
            let initial = config
                .profiles
                .keys()
                .position(|name| name == current.name)
                .unwrap_or(0);
            if let Some(index) = console.select("Model", &choices, initial)? {
                let Some(name) = config.profiles.keys().nth(index) else {
                    return Ok(CommandResult::Setup);
                };
                if switch_profile(config, name, current, session, console)? {
                    return Ok(CommandResult::ProfileChanged);
                }
            }
        }
        ("model", ["add"]) => {
            if console.tty() {
                return Ok(CommandResult::Setup);
            }
            console.notice("Adding a model needs an interactive terminal. Run turnq setup.")?;
        }
        ("model", [requested]) => {
            let by_model = || {
                let mut matches = config
                    .profiles
                    .iter()
                    .filter(|(_, profile)| profile.model == *requested);
                match (matches.next(), matches.next()) {
                    (Some((name, _)), None) => Some(name),
                    _ => None,
                }
            };
            let target = config
                .profiles
                .get_key_value(*requested)
                .map(|(name, _)| name)
                .or_else(by_model);
            match target {
                Some(name) => {
                    if switch_profile(config, name, current, session, console)? {
                        return Ok(CommandResult::ProfileChanged);
                    }
                }
                None => console.notice(&format!(
                    "No model named {requested:?}. Use /model to list the installed ones."
                ))?,
            }
        }
        ("adapter" | "adapters", []) => {
            return manage_adapters(config, current, session, console);
        }
        ("adapter" | "adapters", ["enable" | "on", name]) => {
            return enable_adapter(config, current, session, name, console);
        }
        ("adapter" | "adapters", ["disable" | "off", name]) => {
            disable_adapter(current, session, name, console)?;
        }
        ("adapter" | "adapters", [name] | [name, _]) => {
            set_adapter(current, session, name, words.get(1).copied(), console)?
        }
        ("tools", []) => {
            let tools = session.tool_names(current);
            if tools.is_empty() {
                console.notice("This profile gives the model no tools. Set coding_tools = true in the profile to let it read and edit files, run /computer on for desktop control, or add an MCP server with turnq mcp add.")?;
            } else {
                console.notice(&format!(
                    "Tools available to the model\n{}",
                    tools.join("\n")
                ))?;
            }
        }
        ("computer", []) if console.is_screen() => {
            select_computer(current, session, console)?;
        }
        ("computer", [] | ["status"]) => {
            console.notice(&session.computer.status_summary(current.computer_control_enabled()))?;
        }
        ("computer", ["on" | "enable"]) => {
            computer_enable(current, session, console)?;
        }
        ("computer", ["off" | "disable"]) => {
            computer_disable(current, session, console)?;
        }
        ("computer", _) => {
            console.notice("Use /computer on, /computer off, or /computer status.")?;
        }
        ("yolo" | "auto-approve", []) if console.is_screen() => {
            select_yolo(current, session, console)?;
        }
        ("yolo" | "auto-approve", [] | ["status"]) => {
            console.notice(&yolo_status_text(session))?;
        }
        ("yolo" | "auto-approve", ["on" | "enable"]) => {
            yolo_enable(current, session, console)?;
        }
        ("yolo" | "auto-approve", ["off" | "disable"]) => {
            yolo_disable(current, session, console)?;
        }
        ("yolo" | "auto-approve", _) => {
            console.notice("Use /yolo on, /yolo off, or /yolo status.")?;
        }
        ("queue", []) if console.is_screen() => {
            select_queue(session, console)?;
        }
        ("queue", [] | ["list" | "status"]) => {
            let paused = console.is_queue_paused();
            console.notice(&session.queue.format_summary(paused))?;
        }
        ("queue", ["clear"]) => {
            let n = session.queue.clear();
            console.set_queue_paused(false);
            if n == 0 {
                console.notice("Message queue is already empty.")?;
            } else {
                let noun = if n == 1 { "message" } else { "messages" };
                console.notice(&format!("Cleared {n} queued {noun}."))?;
            }
        }
        ("queue", ["send" | "run" | "resume"]) => {
            if session.queue.is_empty() {
                console.notice("Message queue is empty.")?;
            } else {
                console.set_queue_paused(false);
            }
        }
        ("queue", ["rm" | "remove" | "drop" | "delete", raw]) => match raw.parse::<usize>() {
            Ok(idx) if idx >= 1 => match session.queue.remove_one_based(idx) {
                Some(item) => {
                    if session.queue.is_empty() {
                        console.set_queue_paused(false);
                    }
                    console.notice(&format!("Removed queued #{idx}: {}", item.preview()))?;
                }
                None => {
                    console.notice(&format!(
                        "No queued message #{idx} ({} in queue).",
                        session.queue.len()
                    ))?;
                }
            },
            _ => console.notice("Use /queue rm N (1-based index from /queue).")?,
        },
        ("queue", ["add", ..]) => {
            let text = arguments
                .trim_start()
                .strip_prefix("add")
                .unwrap_or("")
                .trim();
            if text.is_empty() {
                console.notice("Use /queue add <message>.")?;
            } else {
                session.queue.push(PromptInput::text_only(text));
                console.set_queue_paused(true);
                console.notice(&format!(
                    "Queued ({} total). Use /queue send to run now or /queue to edit.",
                    session.queue.len()
                ))?;
            }
        }
        ("queue", _) => {
            console.notice("Use /queue, /queue rm N, /queue clear, /queue send, or /queue add <message>.")?;
        }
        ("foundry", []) if console.is_screen() => {
            select_foundry(current, session, console)?;
        }
        ("foundry", [] | ["status"]) => {
            foundry_status(current, session, console)?;
        }
        ("foundry", ["on" | "enable"]) => {
            foundry_enable(current, session, console)?;
        }
        ("foundry", ["off" | "disable"]) => {
            foundry_disable(current, session, console)?;
        }
        ("foundry", ["list"]) => {
            foundry_list(console)?;
        }
        ("foundry", ["index", rest @ ..]) => {
            foundry_index(current, session, console, rest)?;
        }
        ("foundry", ["use", name]) => {
            foundry_use(current, session, console, name)?;
        }
        ("foundry", _) => {
            console.notice(
                "Use /foundry on, /foundry off, /foundry index [PATH], /foundry use NAME, /foundry list, or /foundry status.",
            )?;
        }
        ("packs", []) if console.is_screen() => {
            select_packs(current, session, console, cancel)?;
        }
        ("packs", [] | ["status"]) => {
            packs_status(current, session, console)?;
        }
        ("packs", ["list"]) => {
            packs_list(console)?;
        }
        ("packs", ["auto" | "on" | "enable"]) => {
            packs_set_auto(current, session, console)?;
        }
        ("packs", ["off" | "none" | "disable"]) => {
            packs_set_off(current, session, console)?;
        }
        ("packs", ["use", names @ ..]) if !names.is_empty() => {
            packs_use(current, session, console, names)?;
        }
        ("packs", ["search", query @ ..]) if !query.is_empty() => {
            packs_search(current, session, console, query)?;
        }
        ("packs", ["pull", spec, rest @ ..]) => {
            let with_lora = rest.contains(&"--with-lora");
            packs_pull(current, session, console, spec, with_lora, cancel)?;
        }
        ("packs", ["sync", rest @ ..]) => {
            let with_lora = rest.contains(&"--with-lora");
            packs_sync(current, session, console, with_lora, cancel)?;
        }
        ("packs", _) => {
            console.notice(
                "Use /packs [status], /packs list, /packs auto, /packs off, /packs use NAME[,NAME], /packs search QUERY, /packs pull SLUG[@VER] [--with-lora], or /packs sync [--with-lora].",
            )?;
        }
        ("mcp", []) if console.is_screen() && !config.mcp_servers.is_empty() => {
            return select_mcp(config, session, console, cancel);
        }
        ("mcp", []) => {
            session.mcp.take_failures();
            console.notice(&session.mcp.summary())?
        }
        ("mcp", ["load", name]) => mcp_load_cmd(session, console, name, cancel)?,
        ("mcp", ["unload", name]) => mcp_unload_cmd(session, console, name)?,
        ("mcp", ["login", name]) => mcp_login(config, session, console, name, cancel)?,
        ("mcp", ["reload"]) => return mcp_reload_cmd(config, session, console),
        ("mcp", _) => console.notice(
            "Use /mcp to see the servers, /mcp load NAME or /mcp unload NAME to connect/disconnect, /mcp login NAME to sign in, or /mcp reload after editing the config.",
        )?,
        _ if COMMANDS.iter().any(|(known, _)| known[1..] == *name) => console.notice(&format!(
            "/{name} does not take \"{arguments}\". /help lists the commands."
        ))?,
        _ => console.notice(&format!(
            "Unknown command /{name}. Type / to see the commands."
        ))?,
    }
    Ok(CommandResult::Continue)
}

fn select_engine(session: &mut Session, console: &mut Console) -> io::Result<()> {
    let st = crate::provider::daemon::status();
    let status_detail = if st.running {
        "● running · Show model, PID, and memory"
    } else {
        "○ stopped · Show engine status"
    };
    let choices = vec![
        Choice::new("status", status_detail),
        Choice::new("stop", "Unload the model and stop llama-server"),
    ];
    match console.select("Local engine", &choices, 0)? {
        Some(0) => console.notice(crate::provider::daemon::render_status(&st).trim_end()),
        Some(1) => engine_stop(session, console),
        _ => Ok(()),
    }
}

fn engine_stop(session: &mut Session, console: &mut Console) -> io::Result<()> {
    session.provider.stop();
    match crate::provider::daemon::stop() {
        Ok(res) => console.notice(&res.message),
        Err(err) => console.notice(&err),
    }
}

fn select_logs(console: &mut Console) -> io::Result<()> {
    let choices = vec![
        Choice::new("turnq", "Show recent TurnQ application logs"),
        Choice::new("engine", "Show recent llama-server engine logs"),
        Choice::new("clear", "Clear TurnQ and engine log files"),
    ];
    match console.select("Logs", &choices, 0)? {
        Some(0) => show_logs(console, false),
        Some(1) => show_logs(console, true),
        Some(2) => clear_logs_cmd(console),
        _ => Ok(()),
    }
}

fn clear_logs_cmd(console: &mut Console) -> io::Result<()> {
    match crate::logging::clear_logs() {
        Ok(msg) => console.notice(&msg),
        Err(err) => console.notice(&err),
    }
}

fn maybe_init_workspace_index(
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    if !current.profile.coding_tools {
        return Ok(());
    }
    let Ok(workspace) = session.workspace_dir() else {
        return Ok(());
    };
    match crate::workspace_index::get_preference(&workspace) {
        Some(crate::workspace_index::WorkspacePref::Enabled) => {
            session.workspace_index.start_background(workspace);
            return Ok(());
        }
        Some(crate::workspace_index::WorkspacePref::Never) => return Ok(()),
        None => {}
    }
    if !console.is_screen() || !crate::workspace_index::should_prompt_for_workspace(&workspace) {
        return Ok(());
    }
    let folder = workspace
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace");
    let choices = vec![
        Choice::new(
            "Yes — index in background",
            "Build local BM25 code/doc/git RAG index (0 GPU) for workspace_search",
        ),
        Choice::new("Not now", "Skip workspace indexing for this session"),
        Choice::new(
            "Never for this folder",
            "Do not ask again when starting TurnQ here",
        ),
    ];
    match console.select(&format!("Index {folder} for fast search?"), &choices, 0)? {
        Some(0) => {
            let _ = crate::workspace_index::set_preference(
                &workspace,
                Some(crate::workspace_index::WorkspacePref::Enabled),
            );
            session.workspace_index.start_background(workspace);
            console.notice(
                "Workspace indexing started in the background (0 GPU · /index to check status).",
            )?;
        }
        Some(2) => {
            let _ = crate::workspace_index::set_preference(
                &workspace,
                Some(crate::workspace_index::WorkspacePref::Never),
            );
        }
        _ => {}
    }
    Ok(())
}

fn handle_index(
    arguments: &str,
    current: &Selection<'_>,
    session: &mut Session,
    session_id: &str,
    console: &mut Console,
) -> io::Result<()> {
    let words: Vec<_> = arguments.split_whitespace().collect();
    let workspace = match session.workspace_dir() {
        Ok(dir) => dir,
        Err(err) => return console.notice(&format!("Workspace unavailable: {err}.")),
    };
    match words.as_slice() {
        [] if console.is_screen() => {
            let snap = session.workspace_index.snapshot();
            let mut choices = vec![Choice::new(
                "status",
                "View indexed files, chunks, and commit counts",
            )];
            if snap.enabled || snap.chunks_count > 0 {
                choices.push(Choice::new(
                    "refresh",
                    "Incrementally refresh index in the background",
                ));
                choices.push(Choice::new(
                    "off",
                    "Disable workspace index for this folder",
                ));
                choices.push(Choice::new(
                    "clear",
                    "Disable and delete cached index from disk",
                ));
            } else {
                choices.push(Choice::new(
                    "on",
                    "Enable and index this workspace in the background",
                ));
            }
            let Some(idx) = console.select("Workspace index", &choices, 0)? else {
                return Ok(());
            };
            let selected = choices[idx].label().to_owned();
            handle_index(&selected, current, session, session_id, console)
        }
        [] | ["status"] => {
            if console.is_screen() {
                console.sync_live_commands(current, session, session_id);
                console.modal(
                    "Workspace Index",
                    session.workspace_index.format_summary(),
                    Some("/index".to_owned()),
                )
            } else {
                console.notice(&session.workspace_index.format_summary())
            }
        }
        ["on" | "enable" | "refresh" | "rebuild"] => {
            let _ = crate::workspace_index::set_preference(
                &workspace,
                Some(crate::workspace_index::WorkspacePref::Enabled),
            );
            session.workspace_index.start_background(workspace);
            console.notice("Workspace index refresh running in the background (/index to inspect).")
        }
        ["off" | "disable"] => {
            let _ = crate::workspace_index::set_preference(
                &workspace,
                Some(crate::workspace_index::WorkspacePref::Never),
            );
            session.workspace_index.disable(false);
            console.notice("Workspace indexing disabled for this folder.")
        }
        ["clear" | "purge"] => {
            let _ = crate::workspace_index::set_preference(&workspace, None);
            session.workspace_index.disable(true);
            console.notice("Cleared cached workspace index and reset folder preference.")
        }
        _ => console.notice("Use /index, /index on, /index off, /index refresh, or /index clear."),
    }
}

fn turn_preview_line(turn: &[serde_json::Value]) -> String {
    let raw = turn
        .first()
        .and_then(|msg| crate::images::message_text(&msg["content"]))
        .unwrap_or_default();
    let single: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.is_empty() {
        "(empty message)".to_owned()
    } else if single.chars().count() > 64 {
        let head: String = single.chars().take(63).collect();
        format!("{head}…")
    } else {
        single
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RewindScope {
    Both,
    Conversation,
    Code,
}

const REWIND_USAGE: &str =
    "Use /rewind, /rewind N, or /rewind N both|chat|code (for example /rewind 2 code).";

fn handle_rewind(
    arguments: &str,
    current: &Selection<'_>,
    session: &mut Session,
    meta: &mut SessionMeta,
    console: &mut Console,
) -> io::Result<()> {
    let total = session.rewind_turn_count();
    if total == 0 {
        return console.notice("Nothing to rewind — this conversation has no completed turns yet.");
    }
    let words: Vec<_> = arguments.split_whitespace().collect();
    let (count_word, scope_word) = match words.as_slice() {
        [] => (None, None),
        [count] => (Some(*count), None),
        [count, scope] => (Some(*count), Some(*scope)),
        _ => return console.notice(REWIND_USAGE),
    };
    let scope = match scope_word {
        None => None,
        Some("both") => Some(RewindScope::Both),
        Some("chat" | "conversation") => Some(RewindScope::Conversation),
        Some("code") => Some(RewindScope::Code),
        Some(_) => return console.notice(REWIND_USAGE),
    };
    let count = match count_word {
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => return console.notice(REWIND_USAGE),
        },
        None if console.is_screen() => {
            let mut choices = Vec::new();
            for drop_n in 1..=total.min(50) {
                let turn = session.rewind.turn(total - drop_n).unwrap_or_default();
                let preview = turn_preview_line(&turn);
                let label = if drop_n == 1 {
                    "Rewind 1 turn".to_owned()
                } else {
                    format!("Rewind {drop_n} turns")
                };
                let detail = match session.files_changed_in_last(drop_n).len() {
                    0 => format!("Drop from: {preview}"),
                    files => format!("Drop from: {preview} · {}", file_count(files)),
                };
                choices.push(Choice::new(label, detail));
            }
            let Some(idx) = console.select("Rewind conversation context", &choices, 0)? else {
                return Ok(());
            };
            idx + 1
        }
        None => 1,
    };

    let files = session.files_changed_in_last(count);
    let scope = match scope {
        Some(scope) => scope,
        None if files.is_empty() => RewindScope::Conversation,
        None if console.is_screen() => {
            let changed = file_count(files.len());
            let choices = [
                Choice::new(
                    "Restore code and conversation",
                    format!("Drop the turns and put back {changed}"),
                ),
                Choice::new(
                    "Restore conversation",
                    "Drop the turns, leave the files as they are",
                ),
                Choice::new(
                    "Restore code",
                    format!("Put back {changed}, keep the conversation"),
                ),
            ];
            let title = if count == 1 {
                "Rewind 1 turn".to_owned()
            } else {
                format!("Rewind {count} turns")
            };
            match console.select(&title, &choices, 0)? {
                Some(0) => RewindScope::Both,
                Some(1) => RewindScope::Conversation,
                Some(2) => RewindScope::Code,
                _ => return Ok(()),
            }
        }
        None => {
            return console.notice(&format!(
                "Those turns changed {}. Use /rewind {count} both, /rewind {count} chat or /rewind {count} code.",
                file_count(files.len())
            ));
        }
    };
    if scope == RewindScope::Code && files.is_empty() {
        return console.notice("Those turns changed no files with edit_file or write_file.");
    }

    let root = session
        .workspace_dir()
        .ok()
        .and_then(|dir| dir.canonical().ok());
    let mut parts = Vec::new();
    if scope != RewindScope::Conversation && !files.is_empty() {
        let restored = session.rewind_files(count);
        parts.push(match restored.changed() {
            0 if restored.failed.is_empty() => {
                "The files already match the state before those turns.".to_owned()
            }
            0 => "No file was restored.".to_owned(),
            changed => format!("Restored {}.", file_count(changed)),
        });
        for (path, reason) in &restored.failed {
            parts.push(format!(
                "Not restored: {} ({reason}).",
                shown_path(root.as_deref(), path)
            ));
        }
    }
    if scope == RewindScope::Code {
        parts.push("The conversation is unchanged.".to_owned());
    } else {
        let rewound = match session.rewind_turns(count) {
            Ok(rewound) => rewound,
            Err(error) => {
                parts.push(error);
                return console.notice(&parts.join(" "));
            }
        };
        let dropped = rewound.dropped;
        persist_rewrite(meta, current, session);
        console.restore_history(&rewound.shown, None);
        if let Some(prompt) = rewound
            .first_dropped
            .as_ref()
            .and_then(|turn| turn.first())
            .and_then(|message| crate::images::message_text(&message["content"]))
        {
            let (prompt, _) = crate::queue::strip_steer_prefix(&prompt);
            console.set_draft(PromptInput::text_only(prompt));
        }
        let noun = if dropped == 1 { "turn" } else { "turns" };
        parts.insert(
            0,
            format!(
                "Rewound {dropped} {noun} ({} remaining).",
                rewound.shown.len()
            ),
        );
        if scope == RewindScope::Conversation && !files.is_empty() {
            parts.push(format!(
                "{} stay as they are.",
                capitalized(&file_count(files.len()))
            ));
        }
        parts.push("Memory graph and background processes kept intact.".to_owned());
    }
    console.update(current, session);
    console.notice(&parts.join(" "))
}

fn file_count(files: usize) -> String {
    if files == 1 {
        "1 file".to_owned()
    } else {
        format!("{files} files")
    }
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

fn shown_path(root: Option<&Path>, path: &Path) -> String {
    root.and_then(|root| path.strip_prefix(root).ok())
        .unwrap_or(path)
        .display()
        .to_string()
}

fn select_memory(
    current: &Selection<'_>,
    session: &mut Session,
    session_id: &str,
    console: &mut Console,
) -> io::Result<()> {
    let entries = session.memory.entries();
    if entries.is_empty() {
        return console.notice(&session.memory.format_summary());
    }
    let count = entries.len();
    let active = session.memory.active_len();
    let noun = if count == 1 { "node" } else { "nodes" };
    let mut choices = vec![Choice::new(
        "View graph overview",
        format!("Show all {count} memory {noun} ({active} active) and links"),
    )];
    for entry in &entries {
        let icon = if entry.active {
            entry.source.icon()
        } else {
            "✗"
        };
        let one_line: String = entry
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let preview = if one_line.chars().count() > 46 {
            let head: String = one_line.chars().take(45).collect();
            format!("{head}…")
        } else {
            one_line
        };
        let link_tag = if entry.edges.is_empty() {
            String::new()
        } else {
            format!(" · {} link(s)", entry.edges.len())
        };
        choices.push(Choice::new(
            format!("{icon} {}", entry.key),
            format!("[{}{link_tag}] {preview}", entry.kind.label()),
        ));
    }
    let clear_index = choices.len();
    choices.push(Choice::new(
        "Clear all memory",
        format!("Delete all {count} saved {noun} in this chat"),
    ));
    let Some(selected) = console.select("Chat memory graph", &choices, 0)? else {
        return Ok(());
    };
    if selected == 0 {
        console.sync_live_commands(current, session, session_id);
        return console.modal(
            "Chat Memory Graph",
            session.memory.format_summary(),
            Some("/memory".to_owned()),
        );
    }
    if selected == clear_index {
        session.memory.clear();
        return console.notice("Chat memory cleared.");
    }
    let entry = &entries[selected - 1];
    let mut actions = vec![Choice::new(
        "View node & links",
        format!("Show full content, links, and backlinks of {:?}", entry.key),
    )];
    let invalidate_idx = if entry.active {
        actions.push(Choice::new(
            "Invalidate node",
            format!("Mark {:?} inactive so recalls ignore it", entry.key),
        ));
        Some(1)
    } else {
        None
    };
    let delete_idx = actions.len();
    actions.push(Choice::new(
        "Delete node",
        format!("Permanently remove {:?} from the memory graph", entry.key),
    ));
    match console.select(&format!("Memory: {}", entry.key), &actions, 0)? {
        Some(0) => {
            let detail = session
                .memory
                .format_node_detail(&entry.key)
                .unwrap_or_else(|| entry.content.clone());
            console.modal(&format!("Memory: {}", entry.key), detail, None)
        }
        choice if choice == invalidate_idx => {
            let key = entry.key.clone();
            session.memory.invalidate(&key);
            console.notice(&format!("Invalidated memory node {key:?}."))
        }
        choice if choice == Some(delete_idx) => {
            let key = entry.key.clone();
            session.memory.remove(&key);
            console.notice(&format!("Removed memory node {key:?}."))
        }
        _ => Ok(()),
    }
}

fn select_plan(session: &Session, console: &mut Console) -> io::Result<()> {
    let (done, total) = session.todo.counts();
    if total == 0 {
        return console.notice(&session.todo.format_summary());
    }
    let choices = vec![
        Choice::new(
            "view",
            format!("Show all {total} steps ({done}/{total} done)"),
        ),
        Choice::new("clear", "Dismiss the current task checklist"),
    ];
    match console.select("Task plan", &choices, 0)? {
        Some(0) => console.notice(&session.todo.format_summary()),
        Some(1) => {
            session.todo.clear();
            console.notice("Task checklist cleared.")
        }
        _ => Ok(()),
    }
}

fn select_scratch(session: &mut Session, console: &mut Console) -> io::Result<()> {
    let entries = session.scratch.list();
    if entries.is_empty() {
        return console.notice(&session.scratch.format_summary());
    }
    let count = entries.len();
    let noun = if count == 1 { "script" } else { "scripts" };
    let mut choices: Vec<Choice> = entries
        .iter()
        .map(|entry| {
            Choice::new(
                entry.name.clone(),
                format!("{} B · Enter to view script", entry.bytes),
            )
        })
        .collect();
    let clear_index = choices.len();
    choices.push(Choice::new(
        "Clear all scripts",
        format!("Remove all {count} scratchpad {noun}"),
    ));
    let Some(selected) = console.select("Scratchpad", &choices, 0)? else {
        return Ok(());
    };
    if selected == clear_index {
        clear_scratch_cmd(session, console)
    } else {
        show_scratch_script(session, console, &entries[selected].name)
    }
}

fn show_scratch_script(session: &Session, console: &mut Console, name: &str) -> io::Result<()> {
    match session.scratch.read_script(name) {
        Ok((entry, content)) => console.notice(&format!(
            "{} ({} B · {})\n\n{}",
            entry.name,
            entry.bytes,
            entry.path.display(),
            content.trim_end()
        )),
        Err(err) => console.notice(&err),
    }
}

fn clear_scratch_cmd(session: &mut Session, console: &mut Console) -> io::Result<()> {
    let count = session.scratch.count();
    session.scratch.clear();
    if count == 0 {
        console.notice("No scratchpad scripts to clear.")
    } else {
        let noun = if count == 1 { "script" } else { "scripts" };
        console.notice(&format!("Cleared {count} scratchpad {noun}."))
    }
}

fn select_computer(
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let enabled = current.computer_control_enabled();
    let choices = vec![
        Choice::new(
            "on",
            if enabled {
                "● active · Desktop computer control enabled"
            } else {
                "Enable desktop computer control (computer_* tools)"
            },
        ),
        Choice::new(
            "off",
            if !enabled {
                "● active · Desktop computer control disabled"
            } else {
                "Disable desktop computer control and clear app grants"
            },
        ),
        Choice::new("status", "Check permissions and granted apps"),
    ];
    let initial = if enabled { 0 } else { 1 };
    match console.select("Computer control", &choices, initial)? {
        Some(0) => computer_enable(current, session, console),
        Some(1) => computer_disable(current, session, console),
        Some(2) => console.notice(&session.computer.status_summary(enabled)),
        _ => Ok(()),
    }
}

fn computer_enable(
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let already_on = current.computer_control_enabled();
    current.computer_control_override = Some(true);
    let (prompted_ax, prompted_sr) = session.computer.request_permissions();
    console.update(current, session);
    let mut summary = if already_on {
        format!(
            "Computer control is already on.\n{}",
            session.computer.status_summary(true)
        )
    } else {
        session.computer.status_summary(true)
    };
    match (prompted_ax, prompted_sr) {
        (true, true) => summary.push_str(
            "\nRequested macOS Accessibility and Screen Recording permissions. Approve them in System Settings if prompted.",
        ),
        (true, false) => summary.push_str(
            "\nRequested macOS Accessibility permission. Approve it in System Settings if prompted.",
        ),
        (false, true) => summary.push_str(
            "\nRequested macOS Screen Recording permission. Approve it in System Settings if prompted.",
        ),
        (false, false) => {}
    }
    summary.push_str("\nThe model now has computer_* tools for this chat (each app still requires your approval via computer_request_access).");
    console.notice(&summary)
}

fn computer_disable(
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let was_on = current.computer_control_enabled();
    current.computer_control_override = Some(false);
    session.computer.reset();
    console.update(current, session);
    if was_on {
        console.notice("Computer control disabled for this chat and active app grants cleared.")
    } else {
        console.notice("Computer control is already off. Use /computer on to enable.")
    }
}

fn yolo_status_line(yolo_mode: bool, goal_running: bool) -> &'static str {
    if yolo_mode {
        "on (/yolo off to disable)"
    } else if goal_running {
        "on (automatic in Goal Mode; /yolo on to keep after)"
    } else {
        "off (/yolo on to enable; always on in Goal Mode)"
    }
}

fn yolo_status_text(session: &Session) -> String {
    if session.yolo_mode {
        "YOLO mode is on. All MCP tool and computer-control app prompts are auto-approved for this chat. Use /yolo off to disable.".to_owned()
    } else if session.is_goal_running() {
        "YOLO mode is active automatically while Goal Mode is running. Use /yolo on to keep auto-approve enabled after the goal finishes.".to_owned()
    } else {
        "YOLO mode is off. MCP tool and computer-control app prompts ask for approval (auto-approve is always on in Goal Mode). Use /yolo on to enable.".to_owned()
    }
}

fn select_yolo(
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let enabled = session.yolo_mode;
    let choices = vec![
        Choice::new(
            "on",
            if enabled {
                "● active · Auto-approve all tool and app prompts"
            } else {
                "Auto-approve all MCP tool and app access prompts in this chat"
            },
        ),
        Choice::new(
            "off",
            if !enabled {
                "● active · Ask before non-read-only tools (auto in Goal Mode)"
            } else {
                "Restore interactive approval prompts (Goal Mode still auto-approves)"
            },
        ),
        Choice::new("status", "Show current YOLO mode state"),
    ];
    let initial = if enabled { 0 } else { 1 };
    match console.select("YOLO mode (auto-approve)", &choices, initial)? {
        Some(0) => yolo_enable(current, session, console),
        Some(1) => yolo_disable(current, session, console),
        Some(2) => console.notice(&yolo_status_text(session)),
        _ => Ok(()),
    }
}

fn yolo_enable(
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let already_on = session.yolo_mode;
    session.yolo_mode = true;
    console.update(current, session);
    if already_on {
        console
            .notice("YOLO mode is already on. All tool and app access prompts are auto-approved.")
    } else {
        console.notice(
            "YOLO mode enabled for this chat: MCP tool calls and computer-control app requests will be auto-approved. Use /yolo off to disable.",
        )
    }
}

fn yolo_disable(
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let was_on = session.yolo_mode;
    session.yolo_mode = false;
    console.update(current, session);
    if was_on {
        if session.is_goal_running() {
            console.notice(
                "YOLO mode disabled for normal chat (auto-approve remains active while Goal Mode is running).",
            )
        } else {
            console.notice("YOLO mode disabled. Tool and app access prompts will ask for approval.")
        }
    } else {
        console.notice("YOLO mode is already off. Use /yolo on to enable.")
    }
}

fn select_queue(session: &mut Session, console: &mut Console) -> io::Result<()> {
    let items = session.queue.snapshot();
    let paused = console.is_queue_paused();
    if items.is_empty() {
        return console.notice(&session.queue.format_summary(paused));
    }
    let count = items.len();
    let noun = if count == 1 { "message" } else { "messages" };
    let mut choices = Vec::new();
    let send_index = if paused {
        choices.push(Choice::new(
            "Send queued messages now",
            format!("Resume and run {count} queued {noun} in order"),
        ));
        Some(0usize)
    } else {
        None
    };
    let first_item_index = choices.len();
    for (idx, item) in items.iter().enumerate() {
        let preview = item.preview();
        let short = if preview.chars().count() > 64 {
            let head: String = preview.chars().take(63).collect();
            format!("{head}…")
        } else {
            preview
        };
        let img_note = match item.input.images.len() {
            0 => String::new(),
            1 => " · 1 image".to_owned(),
            k => format!(" · {k} images"),
        };
        choices.push(Choice::new(
            format!("#{}  {short}", idx + 1),
            format!("Edit, send, or remove{img_note}"),
        ));
    }
    let clear_index = choices.len();
    choices.push(Choice::new(
        "Clear queue",
        format!("Drop all {count} queued {noun}"),
    ));
    let title = if paused {
        format!("Message queue ({count} · paused)")
    } else {
        format!("Message queue ({count})")
    };
    let Some(picked) = console.select(&title, &choices, 0)? else {
        return Ok(());
    };
    if send_index == Some(picked) {
        console.set_queue_paused(false);
        return Ok(());
    }
    if picked == clear_index {
        let n = session.queue.clear();
        console.set_queue_paused(false);
        let word = if n == 1 { "message" } else { "messages" };
        return console.notice(&format!("Cleared {n} queued {word}."));
    }
    let one_based = picked - first_item_index + 1;
    let actions = vec![
        Choice::new(
            "Edit in input",
            "Remove from queue and load into the message box",
        ),
        Choice::new(
            "Remove from queue",
            format!("Drop queued message #{one_based}"),
        ),
    ];
    match console.select(&format!("Queued #{one_based}"), &actions, 0)? {
        Some(0) => {
            if let Some(removed) = session.queue.remove_one_based(one_based) {
                console.set_draft(removed.input);
                if session.queue.is_empty() {
                    console.set_queue_paused(false);
                }
            }
            Ok(())
        }
        Some(1) => {
            if let Some(removed) = session.queue.remove_one_based(one_based) {
                if session.queue.is_empty() {
                    console.set_queue_paused(false);
                }
                console.notice(&format!(
                    "Removed queued #{one_based}: {}",
                    removed.preview()
                ))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn select_foundry(
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let enabled = current.foundry_enabled();
    let local_indexes = crate::foundry::list_indexes().unwrap_or_default();
    let mut choices = vec![
        Choice::new(
            "on",
            if enabled {
                "● active · Foundry RAG enabled for this chat"
            } else {
                "Enable TurnQ Foundry RAG for this chat"
            },
        ),
        Choice::new(
            "off",
            if !enabled {
                "● active · Foundry RAG disabled"
            } else {
                "Disable TurnQ Foundry RAG for this chat"
            },
        ),
        Choice::new("index", "Index the current workspace"),
        Choice::new("list", "List local Foundry indexes"),
        Choice::new("status", "Show Foundry entitlement and active indexes"),
    ];
    for idx in &local_indexes {
        choices.push(Choice::new(
            format!("use {}", idx.name),
            format!("{} files, {} chunks", idx.files_count, idx.chunks_count),
        ));
    }
    let initial = if enabled { 0 } else { 1 };
    let Some(selected) = console.select("TurnQ Foundry RAG", &choices, initial)? else {
        return Ok(());
    };
    match selected {
        0 => foundry_enable(current, session, console),
        1 => foundry_disable(current, session, console),
        2 => foundry_index(current, session, console, &[]),
        3 => foundry_list(console),
        4 => foundry_status(current, session, console),
        i => {
            if let Some(idx) = local_indexes.get(i - 5) {
                foundry_use(current, session, console, &idx.name)?;
            }
            Ok(())
        }
    }
}

fn foundry_status(
    current: &Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<()> {
    let st = crate::foundry::status();
    let workspace = session.workspace_dir().ok();
    let active = current.active_foundry_indexes(workspace.as_deref());
    let session_line = crate::foundry::session_status_line(current.foundry_enabled(), &active);
    console.notice(&format!(
        "{}\nSession:    {session_line}",
        crate::foundry::render_status(&st).trim_end()
    ))
}

fn foundry_enable(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<()> {
    match crate::foundry::session_entitlement_check() {
        Ok(()) => {
            current.foundry_override = Some(true);
            let workspace = session.workspace_dir().ok();
            let active = current.active_foundry_indexes(workspace.as_deref());
            console.update(current, session);
            let msg = if active.is_empty() {
                "TurnQ Foundry RAG enabled for this chat, but no index matches this workspace yet.\nRun /foundry index (or /foundry use NAME) to attach one.".to_owned()
            } else {
                format!(
                    "TurnQ Foundry RAG enabled for this chat (indexes: {}).\nRelevant context will be prefetched automatically and `foundry_search` is available to the model.",
                    active.join(", ")
                )
            };
            console.notice(&msg)
        }
        Err(reason) => console.notice(&format!("Cannot enable TurnQ Foundry: {reason}")),
    }
}

fn foundry_disable(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<()> {
    let was_on = current.foundry_enabled();
    current.foundry_override = Some(false);
    console.update(current, session);
    if was_on {
        console.notice("TurnQ Foundry RAG disabled for this chat.")
    } else {
        console.notice("TurnQ Foundry RAG is already off. Use /foundry on to enable.")
    }
}

fn foundry_list(console: &mut Console) -> io::Result<()> {
    match crate::foundry::list_indexes() {
        Ok(list) if list.is_empty() => console
            .notice("No local Foundry indexes yet. Run /foundry index to index this workspace."),
        Ok(list) => {
            let lines: Vec<String> = list
                .iter()
                .map(|idx| {
                    format!(
                        "  {}  ({} files, {} chunks, source: {})",
                        idx.name, idx.files_count, idx.chunks_count, idx.source_path
                    )
                })
                .collect();
            console.notice(&format!("Local Foundry indexes:\n{}", lines.join("\n")))
        }
        Err(err) => console.notice(&format!("Cannot list Foundry indexes: {err}")),
    }
}

fn foundry_index(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
    rest: &[&str],
) -> io::Result<()> {
    if let Err(reason) = crate::foundry::session_entitlement_check() {
        return console.notice(&format!("Cannot index with TurnQ Foundry: {reason}"));
    }
    let target = match rest {
        [] => session
            .workspace_dir()
            .unwrap_or_else(|_| PathBuf::from(".")),
        [path] => PathBuf::from(path),
        _ => return console.notice("Use /foundry index [PATH]."),
    };
    match crate::foundry::build_index(&target, None, true) {
        Ok(summary) => {
            current.foundry_override = Some(true);
            current.foundry_indexes_override = Some(vec![summary.name.clone()]);
            console.update(current, session);
            console.notice(&format!(
                "Indexed {} -> Foundry index {:?} ({} files, {} chunks, {} commits, {:.1} KB).\nFoundry RAG is now active for this chat.",
                summary.source_path,
                summary.name,
                summary.files_count,
                summary.chunks_count,
                summary.commits_count,
                summary.size_bytes as f64 / 1024.0
            ))
        }
        Err(err) => console.notice(&format!("Foundry indexing failed: {err}")),
    }
}

fn foundry_use(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
    name: &str,
) -> io::Result<()> {
    if let Err(reason) = crate::foundry::session_entitlement_check() {
        return console.notice(&format!("Cannot enable TurnQ Foundry: {reason}"));
    }
    match crate::foundry::load_index(name) {
        Ok(idx) => {
            current.foundry_override = Some(true);
            current.foundry_indexes_override = Some(vec![idx.name.clone()]);
            console.update(current, session);
            console.notice(&format!(
                "Attached Foundry index {:?} ({} files, {} chunks). Foundry RAG is now active for this chat.",
                idx.name,
                idx.files_count,
                idx.chunks.len()
            ))
        }
        Err(err) => console.notice(&format!("Cannot load Foundry index {name:?}: {err}")),
    }
}

fn effective_packs_mode(current: &Selection<'_>) -> crate::foundry_packs::DocPacksMode {
    current
        .doc_packs_override
        .clone()
        .unwrap_or_else(|| current.profile.effective_doc_packs())
}

fn packs_status_line(current: &Selection<'_>, workspace: Option<&Path>) -> String {
    let mode = effective_packs_mode(current);
    match mode {
        crate::foundry_packs::DocPacksMode::Off => "off (/packs auto to enable)".to_owned(),
        crate::foundry_packs::DocPacksMode::Auto => {
            let dir = workspace.unwrap_or_else(|| Path::new("."));
            let active = crate::foundry_packs::resolve_active_packs(dir, &mode);
            if active.is_empty() {
                "auto (no workspace dependencies matched)".to_owned()
            } else {
                format!("auto ({})", active.join(", "))
            }
        }
        crate::foundry_packs::DocPacksMode::Explicit(ref names) => {
            format!("pinned ({})", names.join(", "))
        }
    }
}

fn select_packs(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let packs = crate::foundry_packs::list_pack_summaries();
    let mut choices = vec![
        Choice::new(
            "auto",
            "Auto-match packs from workspace dependencies (semver-aware)",
        ),
        Choice::new("off", "Disable Foundry Doc Packs for this chat"),
        Choice::new(
            "list",
            "List available built-in, signed registry, and local packs",
        ),
        Choice::new("sync", "Sync matching signed packs from MoxxyLabs Registry"),
        Choice::new(
            "status",
            "Show active packs, match reasons, and paired LoRAs",
        ),
    ];
    for p in &packs {
        let eco = if p.ecosystem.is_empty() {
            "any"
        } else {
            p.ecosystem.as_str()
        };
        choices.push(Choice::new(
            format!("use {}", p.name),
            format!(
                "{} ({} cards · {}/{})",
                p.title, p.cards_count, p.source, eco
            ),
        ));
    }
    let Some(picked) = console.select("Foundry Doc Packs", &choices, 0)? else {
        return Ok(());
    };
    match picked {
        0 => packs_set_auto(current, session, console),
        1 => packs_set_off(current, session, console),
        2 => packs_list(console),
        3 => packs_sync(current, session, console, false, cancel),
        4 => packs_status(current, session, console),
        n => {
            if let Some(p) = packs.get(n - 5) {
                packs_use(current, session, console, &[p.name.as_str()])?;
            }
            Ok(())
        }
    }
}

fn packs_status(
    current: &Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<()> {
    let workspace = session.workspace_dir().ok();
    let dir = workspace.as_deref().unwrap_or_else(|| Path::new("."));
    let mode = effective_packs_mode(current);
    let matches = crate::foundry_packs::resolve_active_pack_matches(dir, &mode);
    let active_names: Vec<String> = matches.iter().map(|m| m.name.clone()).collect();
    let recs = crate::foundry_packs::pack_recommendations(&active_names);
    let mut out = format!(
        "Foundry Doc Packs\n  Mode:   {}\n",
        packs_status_line(current, workspace.as_deref())
    );
    if matches.is_empty() {
        out.push_str("  Active: none\n");
    } else {
        out.push_str(&format!("  Active ({}):\n", matches.len()));
        for m in &matches {
            out.push_str(&format!("    - {:<14} ({})\n", m.name, m.reason));
        }
    }
    if !recs.loras.is_empty() {
        let lora_list: Vec<String> = recs
            .loras
            .iter()
            .map(|(pack, lora)| format!("{pack} -> {}", lora.spec()))
            .collect();
        out.push_str(&format!("  Paired LoRAs:  {}\n", lora_list.join(", ")));
    }
    if !recs.checks.is_empty() {
        out.push_str(&format!("  Pack checks:   {}\n", recs.checks.join(", ")));
    }
    console.notice(out.trim_end())
}

fn packs_list(console: &mut Console) -> io::Result<()> {
    let packs = crate::foundry_packs::list_pack_summaries();
    let mut lines = vec![format!(
        "Foundry Doc Packs ({} available, 0 GPU):",
        packs.len()
    )];
    for p in &packs {
        let eco = if p.ecosystem.is_empty() {
            "any"
        } else {
            p.ecosystem.as_str()
        };
        let range = p
            .semver_range
            .as_deref()
            .map(|r| format!(" ({r})"))
            .unwrap_or_default();
        let lora = p
            .recommended_lora
            .as_ref()
            .map(|l| format!(" · lora: {}", l.spec()))
            .unwrap_or_default();
        lines.push(format!(
            "  - {:<14} {:<28} {:>2} cards [{}/{}]{}{}",
            p.name, p.title, p.cards_count, p.source, eco, range, lora
        ));
    }
    console.notice(&lines.join("\n"))
}

fn packs_set_auto(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<()> {
    current.doc_packs_override = Some(crate::foundry_packs::DocPacksMode::Auto);
    console.update(current, session);
    let workspace = session.workspace_dir().ok();
    let active = current.active_doc_packs(workspace.as_deref());
    if active.is_empty() {
        console.notice("Foundry Doc Packs set to auto (no dependencies matched in this workspace).")
    } else {
        console.notice(&format!(
            "Foundry Doc Packs set to auto (active: {}).",
            active.join(", ")
        ))
    }
}

fn packs_set_off(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<()> {
    current.doc_packs_override = Some(crate::foundry_packs::DocPacksMode::Off);
    console.update(current, session);
    console.notice("Foundry Doc Packs disabled for this chat. Use /packs auto to re-enable.")
}

fn packs_use(
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
    raw_names: &[&str],
) -> io::Result<()> {
    let joined = raw_names.join(",");
    let parsed = match crate::foundry_packs::DocPacksMode::parse_cli(&joined) {
        Ok(crate::foundry_packs::DocPacksMode::Explicit(names)) => names,
        Ok(crate::foundry_packs::DocPacksMode::Auto) => {
            return packs_set_auto(current, session, console);
        }
        Ok(crate::foundry_packs::DocPacksMode::Off) => {
            return packs_set_off(current, session, console);
        }
        Err(err) => return console.notice(&format!("Invalid pack name: {err}")),
    };
    let available: std::collections::BTreeSet<String> = crate::foundry_packs::all_packs()
        .into_iter()
        .map(|p| p.name)
        .collect();
    let missing: Vec<&String> = parsed.iter().filter(|n| !available.contains(*n)).collect();
    if !missing.is_empty() {
        let missing_list: Vec<&str> = missing.iter().map(|s| s.as_str()).collect();
        return console.notice(&format!(
            "Unknown pack(s): {}. Run /packs list to see installed packs, or /packs pull SLUG to download one.",
            missing_list.join(", ")
        ));
    }
    current.doc_packs_override = Some(crate::foundry_packs::DocPacksMode::Explicit(parsed.clone()));
    console.update(current, session);
    console.notice(&format!(
        "Pinned Foundry Doc Packs for this chat: {}.",
        parsed.join(", ")
    ))
}

fn packs_search(
    current: &Selection<'_>,
    session: &Session,
    console: &mut Console,
    query_parts: &[&str],
) -> io::Result<()> {
    let query = query_parts.join(" ");
    let workspace = session.workspace_dir().ok();
    let active = current.active_doc_packs(workspace.as_deref());
    let hits = crate::foundry_packs::search_packs(&active, &query, 3);
    if hits.is_empty() {
        return console.notice(&format!("No Doc Pack matches found for {query:?}."));
    }
    console.notice(&crate::foundry::format_context_pack(&hits, 4_000))
}

fn packs_pull(
    current: &Selection<'_>,
    session: &Session,
    console: &mut Console,
    spec: &str,
    with_lora: bool,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let opts = crate::portal::PackPullOptions {
        spec: spec.to_owned(),
        portal_override: None,
        with_lora,
        json: false,
    };
    match crate::portal::pack_pull(&opts, cancel) {
        Ok(res) => {
            console.update(current, session);
            console.notice(crate::portal::render_pack_pull_summary(&res).trim_end())
        }
        Err(err) => console.notice(&format!("Failed pulling pack {spec:?}: {err}")),
    }
}

fn packs_sync(
    current: &Selection<'_>,
    session: &Session,
    console: &mut Console,
    with_lora: bool,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let workspace = session
        .workspace_dir()
        .unwrap_or_else(|_| PathBuf::from("."));
    match crate::portal::pack_sync(&workspace, None, with_lora, false, cancel) {
        Ok(res) => {
            console.update(current, session);
            console.notice(crate::portal::render_pack_sync_summary(&res).trim_end())
        }
        Err(err) => console.notice(&format!("Failed syncing packs: {err}")),
    }
}

fn select_mcp(
    config: &Config,
    session: &mut Session,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<CommandResult> {
    let server_names: Vec<String> = config.mcp_servers.keys().cloned().collect();
    let mut choices = vec![Choice::new("status", "Show MCP server connection summary")];
    for name in &server_names {
        let server = &config.mcp_servers[name];
        let kind = if let Some(url) = &server.url {
            format!("remote · {url}")
        } else {
            "local stdio".to_owned()
        };
        let state = if session.mcp.is_server_idle(name) {
            "○ idle"
        } else {
            "● connected"
        };
        choices.push(Choice::new(name.clone(), format!("{state} · {kind}")));
    }
    let reload_index = choices.len();
    choices.push(Choice::new("reload", "Reload MCP servers from config.toml"));
    let Some(selected) = console.select("MCP servers", &choices, 0)? else {
        return Ok(CommandResult::Continue);
    };
    if selected == 0 {
        session.mcp.take_failures();
        console.notice(&session.mcp.summary())?;
        return Ok(CommandResult::Continue);
    }
    if selected == reload_index {
        return mcp_reload_cmd(config, session, console);
    }
    let name = &server_names[selected - 1];
    let server = &config.mcp_servers[name];
    let mut actions = vec![
        Choice::new("load", format!("Connect to {name} and list its tools")),
        Choice::new("unload", format!("Disconnect {name} (return to idle)")),
    ];
    let has_login = server.url.is_some() && server.bearer_token_env_var.is_none();
    if has_login {
        actions.push(Choice::new(
            "login",
            format!("Sign in to {name} in browser"),
        ));
    }
    match console.select(&format!("MCP: {name}"), &actions, 0)? {
        Some(0) => mcp_load_cmd(session, console, name, cancel)?,
        Some(1) => mcp_unload_cmd(session, console, name)?,
        Some(2) if has_login => mcp_login(config, session, console, name, cancel)?,
        _ => {}
    }
    Ok(CommandResult::Continue)
}

fn mcp_reload_cmd(
    config: &Config,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<CommandResult> {
    let updated = match Config::load(Some(config.path().to_path_buf())) {
        Ok(updated) => updated,
        Err(error) => {
            console.notice(&format!("Cannot reload the MCP servers. {error}"))?;
            return Ok(CommandResult::Continue);
        }
    };
    session.mcp = crate::mcp::Mcp::start(&updated.mcp_servers, Some(updated.path()));
    console.notice(&match updated.mcp_servers.len() {
        0 => format!(
            "No MCP servers are configured in {}.",
            updated.path().display()
        ),
        count => format!(
            "Reloaded {count} MCP server{} from {}. /mcp shows their status.",
            if count == 1 { "" } else { "s" },
            updated.path().display()
        ),
    })?;
    Ok(CommandResult::Reload(Box::new(updated)))
}

/// Connect one MCP server immediately and display its tools.
fn mcp_load_cmd(
    session: &Session,
    console: &mut Console,
    name: &str,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let outcome = match console.task(cancel, || session.mcp.load_server(name, cancel))? {
        Ok(outcome) => outcome,
        Err(crate::mcp::Cancelled) => return console.notice(&format!("Cancelled loading {name}.")),
    };
    let notice = match outcome {
        crate::mcp::LoadOutcome::Unknown { available } => {
            if available.is_empty() {
                format!("No MCP server named {name:?}. No MCP servers are enabled.")
            } else {
                format!(
                    "No MCP server named {name:?}. Configured servers: {}.",
                    available.join(", ")
                )
            }
        }
        crate::mcp::LoadOutcome::Disabled => {
            format!("MCP server {name} is disabled in config.toml.")
        }
        crate::mcp::LoadOutcome::NeedsLogin => {
            format!("MCP server {name} needs a sign-in: /mcp login {name}")
        }
        crate::mcp::LoadOutcome::Failed(message) => {
            format!("Could not connect to MCP server {name}: {message}")
        }
        crate::mcp::LoadOutcome::Ready { tools, hidden, .. } => {
            let names: Vec<_> = tools
                .iter()
                .map(|tool| {
                    tool.definition["function"]["name"]
                        .as_str()
                        .unwrap_or(tool.name.as_str())
                        .strip_prefix(&format!("mcp__{name}__"))
                        .unwrap_or(tool.name.as_str())
                })
                .collect();
            let mut text = format!(
                "Loaded MCP server {name} ({}).",
                crate::mcp::tool_count(tools.len(), hidden)
            );
            if !names.is_empty() {
                text.push_str(&format!("\n  {}", names.join(", ")));
            }
            text
        }
    };
    console.notice(&notice)
}

/// Disconnect one MCP server and return it to idle state.
fn mcp_unload_cmd(session: &Session, console: &mut Console, name: &str) -> io::Result<()> {
    let notice = match session.mcp.unload_server(name) {
        crate::mcp::UnloadOutcome::Unknown => {
            format!("No MCP server named {name:?}. /mcp shows them.")
        }
        crate::mcp::UnloadOutcome::Disabled => {
            format!("MCP server {name} is disabled in config.toml.")
        }
        crate::mcp::UnloadOutcome::Unloaded { was_active: true } => {
            format!("Disconnected MCP server {name}. It will reconnect on demand when needed.")
        }
        crate::mcp::UnloadOutcome::Unloaded { was_active: false } => {
            format!("MCP server {name} is already idle.")
        }
    };
    console.notice(&notice)
}

/// Sign in to a remote MCP server in the browser, then connect to it again.
fn mcp_login(
    config: &Config,
    session: &mut Session,
    console: &mut Console,
    name: &str,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let Some(server) = config.mcp_servers.get(name) else {
        return console.notice(&format!("No MCP server named {name:?}. /mcp shows them."));
    };
    if server.url.is_none() {
        return console.notice(&format!(
            "{name} runs on this machine. Only servers added with --url sign in."
        ));
    }
    if server.bearer_token_env_var.is_some() {
        return console.notice(&format!(
            "{name} takes its token from an environment variable, so it needs no sign-in."
        ));
    }
    let pending = match console.task(cancel, || crate::mcp::oauth::begin(name, server, cancel))? {
        Ok(pending) => pending,
        Err(error) => return console.notice(&format!("Cannot sign in to {name}: {error}")),
    };
    console.notice(&format!(
        "Sign in to {name} in your browser. If it does not open, use this link:\n{}",
        pending.url()
    ))?;
    if !crate::portal::no_browser_env() {
        let _ = crate::portal::open_browser(pending.url());
    }
    match console.task(cancel, || pending.finish(cancel))? {
        Ok(()) => {
            session.mcp.reconnect(name);
            console.notice(&format!(
                "Signed in to {name}. Its tools reach the model once it connects. /mcp shows the progress."
            ))
        }
        Err(error) => console.notice(&format!("Cannot sign in to {name}: {error}")),
    }
}

const THINKING_MODES: &[(Thinking, &str)] = &[
    (Thinking::Off, "Answer directly without reasoning (0 tok)"),
    (
        Thinking::Low,
        "Brief reasoning before answering (up to 1024 tok)",
    ),
    (Thinking::Medium, "Balanced reasoning (up to 2048 tok)"),
    (
        Thinking::High,
        "Deep reasoning for hard tasks (up to 4096 tok)",
    ),
    (
        Thinking::XHigh,
        "Extra-deep reasoning for very hard tasks (up to 8192 tok)",
    ),
    (Thinking::On, "Unrestricted reasoning (no token cap)"),
    (Thinking::Auto, "Let the server and model template decide"),
];

fn select_or_toggle_thinking(
    config: &Config,
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<CommandResult> {
    if !console.is_screen() {
        return set_thinking(config, current, session, console, None);
    }
    let choices: Vec<_> = THINKING_MODES
        .iter()
        .map(|(mode, desc)| {
            let detail = if current.thinking == *mode {
                format!("● active · {desc}")
            } else {
                (*desc).to_owned()
            };
            Choice::new(mode.label(), detail)
        })
        .collect();
    let initial = THINKING_MODES
        .iter()
        .position(|(mode, _)| *mode == current.thinking)
        .unwrap_or(0);
    let Some(index) = console.select("Thinking", &choices, initial)? else {
        return Ok(CommandResult::Continue);
    };
    set_thinking(
        config,
        current,
        session,
        console,
        Some(THINKING_MODES[index].0),
    )
}

/// Switch thinking for the next turns and keep the choice in the profile.
/// The engine keeps running: the switch travels with each request.
fn set_thinking(
    config: &Config,
    current: &mut Selection<'_>,
    session: &Session,
    console: &mut Console,
    choice: Option<Thinking>,
) -> io::Result<CommandResult> {
    // KERN's chat template gives off and medium the same prompt head, so the
    // engine keeps what it has read. Every other level rewrites the head.
    let next = choice.unwrap_or(if current.thinking == Thinking::Off {
        Thinking::Medium
    } else {
        Thinking::Off
    });
    current.thinking = next;
    console.update(current, session);
    let label = next.label();
    let effect = match next {
        Thinking::Off => "The model answers directly.",
        Thinking::Auto => "The model's chat template decides.",
        Thinking::Low => "The model reasons briefly before it answers.",
        Thinking::Medium => "The model reasons before it answers.",
        Thinking::On | Thinking::High | Thinking::XHigh => {
            "The model reasons before it answers. Slower, better on hard tasks."
        }
    };
    let profile = current.name.to_owned();
    let saved = crate::config_store::update(config.path(), Some(&profile), |doc| {
        let table = doc
            .get_mut("profiles")
            .and_then(|profiles| profiles.get_mut(&profile))
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| format!("Profile {profile:?} is missing from the configuration."))?;
        table.insert("reasoning", toml_edit::value(label));
        Ok(())
    });
    match saved {
        Ok(((), updated)) => {
            console.notice(&format!("Thinking {label}. {effect}"))?;
            Ok(CommandResult::Reload(Box::new(updated)))
        }
        Err(error) => {
            console.notice(&format!(
                "Thinking {label} for this session. {effect}\nCould not save it to the profile: {error}"
            ))?;
            Ok(CommandResult::Continue)
        }
    }
}

fn split_argument(text: &str) -> (&str, &str) {
    text.split_once(char::is_whitespace)
        .map_or((text, ""), |(word, tail)| (word, tail.trim_start()))
}

fn handle_goal(
    arguments: &str,
    persistent: bool,
    current: &Selection<'_>,
    session: &mut Session,
    meta: &mut SessionMeta,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let parsed = if persistent {
        crate::goal::parse_persistent_command(arguments)
    } else {
        crate::goal::parse_slash_command(arguments)
    };
    let parsed = match parsed {
        Ok(cmd) => cmd,
        Err(err) => return console.notice(&err),
    };
    let parsed = if arguments.trim().is_empty() && console.is_screen() && session.goal.is_some() {
        let resumable = session
            .goal
            .as_ref()
            .is_some_and(|g| g.state.status.is_resumable());
        let mut choices = vec![Choice::new(
            "status",
            "Show checklist, progress, and last checks",
        )];
        let mut actions = vec![crate::goal::GoalCommand::Status];
        if resumable {
            choices.push(Choice::new("resume", "Continue autonomous execution"));
            actions.push(crate::goal::GoalCommand::Resume);
        }
        choices.push(Choice::new("stop", "Cancel and clear the current goal"));
        actions.push(crate::goal::GoalCommand::Stop);
        choices.push(Choice::new("help", "Show /goal options and examples"));
        actions.push(crate::goal::GoalCommand::Help);
        let Some(idx) = console.select("Goal Mode", &choices, 0)? else {
            return Ok(());
        };
        actions.swap_remove(idx)
    } else {
        parsed
    };
    match parsed {
        crate::goal::GoalCommand::Help => {
            if let Some(active) = &session.goal {
                console.notice(&format!(
                    "{}\n\nUse /goal resume, /goal pause, or /goal stop.",
                    active.state.format_status()
                ))
            } else {
                console.notice(crate::goal::help_text())
            }
        }
        crate::goal::GoalCommand::Status => match &session.goal {
            Some(active) => console.notice(&active.state.format_status()),
            None => {
                console.notice("No active goal in this session. Start one with /goal <objective>.")
            }
        },
        crate::goal::GoalCommand::Pause => {
            let badge = if let Some(active) = session.goal.as_mut() {
                active.state.status = crate::goal::GoalStatus::Paused;
                active.save_if_enabled();
                Some(active.state.badge())
            } else {
                None
            };
            match badge {
                Some(badge) => {
                    console.update(current, session);
                    console.notice(&format!(
                        "Goal paused ({badge}). Use /goal resume to continue."
                    ))
                }
                None => console.notice("No active goal to pause."),
            }
        }
        crate::goal::GoalCommand::Stop => {
            if let Some(mut active) = session.goal.take() {
                active.state.status = crate::goal::GoalStatus::Cancelled;
                crate::goal::delete(&meta.id);
                console.update(current, session);
                console.notice("Goal stopped and cleared.")
            } else {
                console.notice("No active goal to stop.")
            }
        }
        crate::goal::GoalCommand::Resume => {
            let badge = {
                let Some(active) = session.goal.as_mut() else {
                    return console.notice(
                        "No saved or paused goal to resume. Start one with /goal <objective>.",
                    );
                };
                if active.state.status == crate::goal::GoalStatus::Done {
                    return console.notice(
                        "This goal is already completed. Start a new one with /goal <objective>.",
                    );
                }
                crate::goal::prepare_resume(&mut active.state);
                active.save_if_enabled();
                active.state.badge()
            };
            session.todo.clear();
            console.update(current, session);
            console.notice(&format!(
                "Resuming goal ({badge} · YOLO auto-approve) — press Ctrl+C anytime to pause."
            ))?;
            run_goal_loop_repl(current, session, meta, console, cancel)
        }
        crate::goal::GoalCommand::Start {
            objective,
            config,
            plan_first,
        } => {
            let workspace = session
                .workspace_dir()
                .unwrap_or_else(|_| PathBuf::from("."));
            let state = crate::goal::GoalState::new(meta.id.clone(), objective, &workspace, config);
            let active = crate::goal::ActiveGoal::new(state, true);
            active.save_if_enabled();
            session.todo.clear();
            session.goal = Some(active);
            console.update(current, session);

            if plan_first {
                let plan_prompt = format!(
                    "PLANNING STEP ONLY (do NOT edit files yet):\n\
                     Inspect the workspace read-only as needed, call `goal_update` with a concrete numbered checklist of acceptance criteria for the objective below, and reply with your brief execution plan.\n\nObjective:\n{}",
                    session.goal.as_ref().unwrap().state.objective
                );
                let before_turns = session.history().len();
                let res = console.generate_inner(
                    session,
                    current,
                    &meta.id,
                    &PromptInput::text_only(plan_prompt),
                    cancel,
                    true,
                )?;
                persist_after_turn(meta, current, session, before_turns);
                if res.is_err() {
                    if let Some(active) = session.goal.as_mut() {
                        active.state.status = crate::goal::GoalStatus::Paused;
                        active.save_if_enabled();
                    }
                    console.update(current, session);
                    return console.notice("Goal planning interrupted. Use /goal resume to continue or /goal stop to cancel.");
                }
                if let Some(active) = &session.goal {
                    console.notice(&active.state.format_status())?;
                }
                if console.is_screen() {
                    let choices = vec![
                        Choice::new(
                            "Start autonomous execution",
                            "Run until verified completion",
                        ),
                        Choice::new("Cancel goal", "Discard this goal and return to chat"),
                    ];
                    match console.select("Start Goal Mode?", &choices, 0)? {
                        Some(0) => {}
                        _ => {
                            session.goal = None;
                            crate::goal::delete(&meta.id);
                            console.update(current, session);
                            return console.notice("Goal cancelled.");
                        }
                    }
                }
            }

            let time_desc = match session.goal.as_ref().map(|g| g.state.config.max_minutes) {
                Some(0) => "unlimited time".to_owned(),
                Some(m) => format!("{m}m limit"),
                None => String::new(),
            };
            let max_iters = session
                .goal
                .as_ref()
                .map_or(crate::goal::DEFAULT_MAX_ITERATIONS, |g| {
                    g.state.config.max_iterations
                });
            let iters_desc = match max_iters {
                0 => "unlimited iters".to_owned(),
                max => format!("max {max} iters"),
            };
            let mode = if session.is_persistent_goal_running() {
                "Persistent Goal Mode"
            } else {
                "Goal Mode"
            };
            console.notice(&format!(
                "{mode} started ({iters_desc} · {time_desc} · YOLO auto-approve) — press Ctrl+C anytime to pause."
            ))?;
            run_goal_loop_repl(current, session, meta, console, cancel)
        }
    }
}

fn run_goal_loop_repl(
    current: &Selection<'_>,
    session: &mut Session,
    meta: &mut SessionMeta,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let workspace = session
        .workspace_dir()
        .unwrap_or_else(|_| PathBuf::from("."));
    let mut pending_prompt: Option<String> = None;
    let mut next_force_handoff = false;

    loop {
        cancel.store(false, Ordering::Relaxed);
        let queued = session.queue.drain_all();
        if !queued.is_empty() {
            let mut steer_parts = Vec::with_capacity(queued.len());
            for item in &queued {
                let text = if item.input.text.trim().is_empty() {
                    item.preview()
                } else {
                    item.input.text.trim().to_owned()
                };
                console.injected_user(&text)?;
                steer_parts.push(text);
            }
            let steer_block = format!("{}{}", crate::queue::STEER_PREFIX, steer_parts.join("\n\n"));
            pending_prompt = Some(match pending_prompt.take() {
                Some(existing) if !existing.trim().is_empty() => {
                    format!("{steer_block}\n\n{existing}")
                }
                _ => steer_block,
            });
        }
        let ctx_percent = session.context_usage(current, None).percent();
        let has_history = !session.history().is_empty();
        let plan = {
            let Some(active) = session.goal.as_mut() else {
                break;
            };
            crate::goal::prepare_iteration(
                active,
                &workspace,
                pending_prompt.take(),
                ctx_percent,
                has_history,
                next_force_handoff,
            )
        };
        next_force_handoff = false;

        match plan {
            crate::goal::IterationPlan::Stop { notice, .. } => {
                console.update(current, session);
                console.notice(&notice)?;
                if let Some(active) = &session.goal {
                    console.notice(&active.state.format_status())?;
                }
                break;
            }
            crate::goal::IterationPlan::Run {
                iteration,
                prompt,
                handoff_summary,
                handoff_notice,
            } => {
                if let Some(summary) = handoff_summary {
                    if let Some(notice) = handoff_notice {
                        console.notice(&notice)?;
                    }
                    session.handoff_for_goal(&summary);
                }
                console.update(current, session);
                if iteration > 1 {
                    let badge = session.goal_badge().unwrap_or_default();
                    console.notice(&format!("Goal · continuing ({badge})"))?;
                }
                let started = std::time::Instant::now();
                let before_turns = session.history().len();
                let turn_res = console.generate_inner(
                    session,
                    current,
                    &meta.id,
                    &PromptInput::text_only(prompt),
                    cancel,
                    true,
                )?;
                let iter_elapsed_ms = started.elapsed().as_millis() as u64;
                persist_after_turn(meta, current, session, before_turns);
                for failure in session.mcp.take_failures() {
                    crate::logging::warn("mcp", &failure);
                    console.notice(&failure)?;
                }

                let err_pair = turn_res
                    .as_ref()
                    .err()
                    .map(|(code, msg)| (code.as_str(), msg.as_str()));
                let outcome = {
                    let Some(active) = session.goal.as_mut() else {
                        break;
                    };
                    crate::goal::evaluate_iteration(active, &workspace, err_pair, iter_elapsed_ms)
                };
                console.update(current, session);

                match outcome {
                    crate::goal::IterationOutcome::Continue {
                        next_prompt,
                        notice,
                        force_handoff,
                        rewind,
                        wait_ms,
                    } => {
                        if let Some(note) = notice {
                            console.notice(&note)?;
                        }
                        pending_prompt = Some(next_prompt);
                        next_force_handoff = force_handoff;
                        if let Some(rewound) =
                            rewind.and_then(|plan| session.rewind_goal(&plan, &workspace))
                        {
                            if let Some(shown) = &rewound.shown {
                                persist_rewrite(meta, current, session);
                                console.restore_history(shown, None);
                            }
                            console.update(current, session);
                            console.notice(&rewound.notice)?;
                            pending_prompt = Some(rewound.prompt);
                        }
                        if wait_ms > 0
                            && !console.task(cancel, || crate::goal::wait(wait_ms, cancel))?
                        {
                            if let Some(active) = session.goal.as_mut() {
                                active.state.status = crate::goal::GoalStatus::Paused;
                                active.save_if_enabled();
                            }
                            console.update(current, session);
                            console.notice(
                                "Goal paused while waiting to retry. Use /goal resume to continue.",
                            )?;
                            break;
                        }
                    }
                    crate::goal::IterationOutcome::RunReview {
                        review_prompt,
                        summary,
                        evidence,
                        round,
                    } => {
                        console.notice(&format!(
                            "Verification passed. Running optional independent diff review (round {round}) — press Ctrl+C to skip…"
                        ))?;
                        let review_turn = session.next_turn();
                        console.sync_live_commands(current, session, &meta.id);
                        let review_res = console.task(cancel, || {
                            let mut sink = Vec::new();
                            let mut out =
                                TurnOutput::new(&mut sink, OutputMode::Plain, review_turn);
                            session.run_goal_review(current, &review_prompt, cancel, &mut out)
                        })?;
                        match review_res {
                            Ok(verdict) => {
                                let decision = {
                                    let Some(active) = session.goal.as_mut() else {
                                        break;
                                    };
                                    crate::goal::evaluate_review(
                                        active, &workspace, verdict, summary, evidence,
                                    )
                                };
                                console.update(current, session);
                                match decision {
                                    crate::goal::ReviewOutcome::Accepted { notice } => {
                                        console.notice(&notice)?;
                                        if let Some(active) = &session.goal {
                                            console.notice(&active.state.format_status())?;
                                        }
                                        break;
                                    }
                                    crate::goal::ReviewOutcome::NeedsWork {
                                        next_prompt,
                                        notice,
                                    } => {
                                        console.notice(&notice)?;
                                        pending_prompt = Some(next_prompt);
                                    }
                                }
                            }
                            Err(err) if err.code == "cancelled" => {
                                if let Some(active) = session.goal.as_mut() {
                                    active.state.status = crate::goal::GoalStatus::Paused;
                                    active.save_if_enabled();
                                }
                                console.update(current, session);
                                console.notice("Goal paused during independent review. Use /goal resume to continue.")?;
                                break;
                            }
                            Err(err) => {
                                if let Some(active) = session.goal.as_mut() {
                                    active.state.status = crate::goal::GoalStatus::Done;
                                    active.state.final_summary = Some(summary);
                                    active.state.final_evidence = evidence;
                                    active.save_if_enabled();
                                }
                                console.update(current, session);
                                console.notice(&format!(
                                    "Goal completed (independent review skipped: {}).",
                                    err.message
                                ))?;
                                break;
                            }
                        }
                    }
                    crate::goal::IterationOutcome::Finished { notice, .. } => {
                        console.notice(&notice)?;
                        if let Some(active) = &session.goal {
                            console.notice(&active.state.format_status())?;
                        }
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}

fn show_logs(console: &mut Console, engine: bool) -> io::Result<()> {
    let path = if engine {
        crate::provider::daemon::engine_log_path()
    } else {
        crate::logging::log_path()
    };
    let Some(path) = path else {
        return console.notice("Could not resolve the log file path.");
    };
    match crate::logging::read_tail(&path, 25) {
        Ok(Some(tail)) => console.notice(&format!("{}\n{tail}", path.display())),
        Ok(None) => console.notice(&format!("No log entries yet at {}", path.display())),
        Err(err) => console.notice(&err),
    }
}

fn format_task_logs(tasks: &crate::bg_tasks::TaskManager, id: &str) -> String {
    match tasks.tail_logs(id, 40) {
        Ok((snap, output, truncated)) => {
            let urls = if snap.urls.is_empty() {
                String::new()
            } else {
                format!(" · {}", snap.urls.join(", "))
            };
            let trunc = if truncated {
                " (showing latest lines)"
            } else {
                ""
            };
            let body = if output.trim().is_empty() {
                "(no output yet)".to_owned()
            } else {
                output
            };
            format!(
                "{} · {} · pid {} · {}{urls}{trunc}\n$ {}\n\n{body}",
                snap.id,
                snap.status_label(),
                snap.pid,
                crate::bg_tasks::format_uptime(snap.uptime_secs),
                snap.command
            )
        }
        Err(err) => err,
    }
}

fn show_task_logs(
    current: &Selection<'_>,
    session: &mut Session,
    session_id: &str,
    console: &mut Console,
    id: &str,
) -> io::Result<()> {
    let body = format_task_logs(&session.tasks, id);
    if console.is_screen() {
        console.sync_live_commands(current, session, session_id);
        console.modal(
            &format!("Process Logs: {id}"),
            body,
            Some(format!("/processes logs {id}")),
        )
    } else {
        console.notice(&body)
    }
}

fn handle_tasks_interactive(
    current: &Selection<'_>,
    session: &mut Session,
    session_id: &str,
    console: &mut Console,
) -> io::Result<()> {
    let snaps = session.tasks.snapshots();
    if snaps.is_empty() || !console.is_screen() {
        return console.notice(&session.tasks.format_summary());
    }
    let running = snaps.iter().filter(|s| s.running).count();
    let finished = snaps.len().saturating_sub(running);
    let mut choices: Vec<Choice> = snaps
        .iter()
        .map(|s| {
            let dot = if s.running { "●" } else { "○" };
            let url = s
                .urls
                .first()
                .map(|u| format!(" · {u}"))
                .unwrap_or_default();
            Choice::new(
                format!("{dot} {}", s.id),
                format!(
                    "{} · pid {} · {}{url} · {}",
                    s.status_label(),
                    s.pid,
                    crate::bg_tasks::format_uptime(s.uptime_secs),
                    s.command
                ),
            )
        })
        .collect();
    let stop_all_index = if running > 0 {
        let idx = choices.len();
        choices.push(Choice::new(
            "Stop all running processes",
            format!("Kill {running} active process group(s)"),
        ));
        Some(idx)
    } else {
        None
    };
    let clear_finished_index = if finished > 0 {
        let idx = choices.len();
        choices.push(Choice::new(
            "Clear finished processes",
            format!("Remove {finished} exited/stopped entry(ies) from the list"),
        ));
        Some(idx)
    } else {
        None
    };
    let Some(index) = console.select("Background processes", &choices, 0)? else {
        return Ok(());
    };
    if stop_all_index == Some(index) {
        let stopped = session.tasks.stop_all();
        console.update(current, session);
        let noun = if stopped == 1 { "process" } else { "processes" };
        return console.notice(&format!("Stopped {stopped} background {noun}."));
    }
    if clear_finished_index == Some(index) {
        let removed = session.tasks.remove_finished();
        console.update(current, session);
        let noun = if removed == 1 { "process" } else { "processes" };
        return console.notice(&format!("Removed {removed} finished background {noun}."));
    }
    let chosen = &snaps[index];
    if !chosen.running {
        let actions = vec![
            Choice::new("View logs", "Open latest logs in a scrollable modal"),
            Choice::new(
                "Remove from list",
                format!("Delete {} from background process history", chosen.id),
            ),
        ];
        let Some(action) = console.select(&format!("Process {}", chosen.id), &actions, 0)? else {
            return Ok(());
        };
        if action == 0 {
            return show_task_logs(current, session, session_id, console, &chosen.id);
        }
        return match session.tasks.remove_one(&chosen.id) {
            Ok((snap, _)) => {
                console.update(current, session);
                console.notice(&format!("Removed background process {}.", snap.id))
            }
            Err(err) => console.notice(&err),
        };
    }
    let actions = vec![
        Choice::new("View logs", "Open live stdout/stderr tail (r refreshes)"),
        Choice::new(
            "Kill process",
            format!(
                "Terminate {} (pid {}) and child processes",
                chosen.id, chosen.pid
            ),
        ),
        Choice::new(
            "Kill & remove",
            format!("Terminate {} and remove it from the list", chosen.id),
        ),
    ];
    let Some(action) = console.select(&format!("Process {}", chosen.id), &actions, 0)? else {
        return Ok(());
    };
    match action {
        0 => show_task_logs(current, session, session_id, console, &chosen.id),
        1 => match session.tasks.stop_one(&chosen.id) {
            Ok((snap, was_running)) => {
                console.update(current, session);
                if was_running {
                    console.notice(&format!(
                        "Stopped background process {} ({}).",
                        snap.id, snap.command
                    ))
                } else {
                    console.notice(&format!(
                        "Background process {} was already {}.",
                        snap.id,
                        snap.status_label()
                    ))
                }
            }
            Err(err) => console.notice(&err),
        },
        _ => match session.tasks.remove_one(&chosen.id) {
            Ok((snap, _)) => {
                console.update(current, session);
                console.notice(&format!(
                    "Stopped and removed background process {} ({}).",
                    snap.id, snap.command
                ))
            }
            Err(err) => console.notice(&err),
        },
    }
}

fn resume_byte_budget(current: &Selection<'_>) -> usize {
    (crate::session::effective_context_tokens(current) as usize).saturating_mul(5)
}

fn install_resumed(
    meta: &mut SessionMeta,
    session: &mut Session,
    resumed: crate::session_store::ResumedSession,
) -> (
    String,
    Vec<Vec<serde_json::Value>>,
    Option<terminal::HistoryPager>,
) {
    let summary = resumed.summary;
    let turns = summary.turns;
    let title = summary.title.clone();
    let id = summary.id.clone();
    meta.id = summary.id.clone();
    meta.title = Some(summary.title.clone());
    meta.created_at_ms = summary.created_at_ms;
    meta.cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from(&summary.cwd));
    meta.total_turns = summary.turns;
    meta.total_messages = summary.messages;

    session.restore_history(resumed.model_turns);
    let mem_count = session.memory.load_for_session(meta.id.clone());
    session.scratch.bind_session(meta.id.clone());
    session.todo.load_for_session(meta.id.clone());
    session.attach_resumed_memory_index();
    session.load_rewind(&meta.id);
    let mem_hint = if mem_count > 0 {
        let noun = if mem_count == 1 { "note" } else { "notes" };
        format!(" · {mem_count} memory {noun}")
    } else {
        String::new()
    };
    let goal_hint = if let Some(mut goal_state) = crate::goal::load(&meta.id) {
        if goal_state.status == crate::goal::GoalStatus::Running {
            goal_state.status = crate::goal::GoalStatus::Paused;
            let _ = crate::goal::save(&goal_state);
        }
        let hint = if goal_state.status.is_resumable() {
            format!(
                "\nSaved goal ({}) — run /goal resume to continue.",
                goal_state.badge()
            )
        } else {
            format!("\nSaved goal ({}).", goal_state.badge())
        };
        if goal_state.status != crate::goal::GoalStatus::Cancelled {
            session.todo.clear();
        }
        session.goal = Some(crate::goal::ActiveGoal::new(goal_state, true));
        hint
    } else {
        session.goal = None;
        String::new()
    };
    let pager = resumed.ui_has_more.then(|| terminal::HistoryPager {
        session_id: summary.id,
        next_end_offset: resumed.ui_older_offset,
        loaded_turns: resumed.ui_turns.len(),
        total_turns: summary.turns,
        banner_present: false,
    });
    let turn_word = if turns == 1 { "turn" } else { "turns" };
    let notice =
        format!("Resumed session {id} ({turns} {turn_word}{mem_hint}) · {title}{goal_hint}");
    (notice, resumed.ui_turns, pager)
}

fn persist_after_turn(
    meta: &mut SessionMeta,
    current: &Selection<'_>,
    session: &Session,
    before_turns: usize,
) {
    let history = session.history();
    if history.is_empty() {
        return;
    }
    if history.len() == before_turns + 1 {
        let Some(latest_turn) = history.last() else {
            return;
        };
        meta.total_turns = meta.total_turns.saturating_add(1);
        meta.total_messages = meta.total_messages.saturating_add(latest_turn.len());
        let title = meta
            .title
            .get_or_insert_with(|| crate::session_store::derive_title(history))
            .clone();
        let summary = crate::session_store::build_summary(
            &meta.id,
            title,
            meta.created_at_ms,
            &meta.cwd,
            current.name,
            &current.profile.model,
            meta.total_turns,
            meta.total_messages,
        );
        if let Err(err) = crate::session_store::append_turn(&summary, latest_turn) {
            crate::logging::warn("session", &format!("append failed id={} {err}", meta.id));
        }
    } else if history.len() != before_turns {
        persist_rewrite(meta, current, session);
    }
}

fn persist_rewrite(meta: &mut SessionMeta, current: &Selection<'_>, session: &Session) {
    let history = session.history();
    if history.is_empty() {
        return;
    }
    meta.total_turns = history.len();
    meta.total_messages = session.history_count();
    let title = meta
        .title
        .get_or_insert_with(|| crate::session_store::derive_title(history))
        .clone();
    let summary = crate::session_store::build_summary(
        &meta.id,
        title,
        meta.created_at_ms,
        &meta.cwd,
        current.name,
        &current.profile.model,
        meta.total_turns,
        meta.total_messages,
    );
    if let Err(err) = crate::session_store::rewrite_history(&summary, history) {
        crate::logging::warn("session", &format!("rewrite failed id={} {err}", meta.id));
    }
}

fn resume_picker(
    meta: &mut SessionMeta,
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<()> {
    let cwd_norm = crate::session_store::normalize_cwd(&meta.cwd);
    let mut entries = crate::session_store::list(None);
    if entries.is_empty() {
        return console.notice("No saved sessions yet.");
    }
    // Put sessions from the current directory first, preserving recency inside each bucket.
    entries.sort_by(|a, b| {
        let a_here = a.cwd == cwd_norm;
        let b_here = b.cwd == cwd_norm;
        b_here
            .cmp(&a_here)
            .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
    });
    let initial = entries.iter().position(|s| s.id == meta.id).unwrap_or(0);
    let choices: Vec<_> = entries
        .iter()
        .map(|s| {
            let age = crate::session_store::format_relative_age(s.updated_at_ms);
            let turn_word = if s.turns == 1 { "turn" } else { "turns" };
            let where_tag = if s.cwd == cwd_norm {
                "this dir".to_owned()
            } else {
                std::path::Path::new(&s.cwd)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| s.cwd.clone())
            };
            let active = if s.id == meta.id {
                "● current · "
            } else {
                ""
            };
            Choice::new(
                s.title.clone(),
                format!(
                    "{active}{} {turn_word} · {age} · {where_tag} · {}",
                    s.turns, s.id
                ),
            )
        })
        .collect();
    let Some(index) = console.select("Sessions", &choices, initial)? else {
        return Ok(());
    };
    let chosen = entries[index].clone();
    if chosen.id == meta.id {
        return console.notice("Already in this session.");
    }
    apply_resumed_session(meta, current, session, console, chosen)
}

fn apply_resumed_session(
    meta: &mut SessionMeta,
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    summary: crate::session_store::SessionSummary,
) -> io::Result<()> {
    let budget = resume_byte_budget(current);
    let resumed = match crate::session_store::load_for_resume(summary, budget) {
        Ok(resumed) => resumed,
        Err(error) => return console.notice(&error),
    };
    let id = resumed.summary.id.clone();
    let turns = resumed.summary.turns;
    let (notice, ui_turns, pager) = install_resumed(meta, session, resumed);
    console.restore_history(&ui_turns, pager);
    console.update(current, session);
    crate::logging::info("session", &format!("resumed id={id} turns={turns}"));
    console.notice(&notice)
}

const CONTEXT_PRESETS: &[u32] = &[4_096, 8_192, 16_384, 32_768, 65_536, 131_072];

struct ContextBounds {
    recommended: Option<u32>,
    native_max: Option<u32>,
    effective_cap: Option<u32>,
    model_bytes: Option<u64>,
    managed_llama: bool,
}

fn context_bounds(current: &Selection<'_>) -> ContextBounds {
    match &current.backend {
        Backend::Strata {
            model_file,
            options,
            ..
        }
        | Backend::Llama {
            model_file,
            options,
            ..
        } => {
            let model_bytes = model_file.metadata().ok().map(|m| m.len());
            let family =
                crate::hardware::ModelFamily::from_hint(&current.profile.model, model_bytes);
            let is_strata = current.backend.is_strata();
            let ram = crate::provider::daemon::context_memory_for_backend(is_strata, family);
            let native_max = family.native_max_context();
            let recommended = crate::provider::daemon::auto_context_tokens_for_backend(
                is_strata,
                model_file,
                &current.profile.model,
                options,
            );
            let effective_cap = crate::hardware::effective_context_tokens(
                native_max,
                ram,
                model_bytes,
                family,
                options.kv_cache_type.as_deref(),
                options.parallel_sessions,
            );
            ContextBounds {
                recommended: Some(recommended),
                native_max: Some(native_max),
                effective_cap: Some(effective_cap),
                model_bytes,
                managed_llama: true,
            }
        }
        _ => ContextBounds {
            recommended: None,
            native_max: None,
            effective_cap: None,
            model_bytes: None,
            managed_llama: false,
        },
    }
}

fn context_presets(current: &Selection<'_>, bounds: &ContextBounds) -> Vec<u32> {
    let active = crate::session::effective_context_tokens(current);
    let mut presets: Vec<u32> = CONTEXT_PRESETS
        .iter()
        .copied()
        .filter(|&n| bounds.effective_cap.is_none_or(|cap| n <= cap))
        .collect();
    if let Some(cap) = bounds.effective_cap {
        if cap >= crate::config::MIN_CONTEXT_TOKENS {
            presets.push(cap);
        }
    }
    presets.push(active);
    presets.sort_unstable();
    presets.dedup();
    presets
}

fn select_context(
    config: &Config,
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<CommandResult> {
    let bounds = context_bounds(current);
    let active = crate::session::effective_context_tokens(current);
    let presets = context_presets(current, &bounds);
    let auto_active =
        current.profile.context_is_auto() && current.context_tokens_override.is_none();
    let mut choices = Vec::new();
    if let Some(auto) = bounds.recommended {
        let detail = format!(
            "{} on this machine",
            crate::config::format_context_tokens(auto)
        );
        choices.push(Choice::new(
            "Auto",
            if auto_active {
                format!("● active · {detail}")
            } else {
                detail
            },
        ));
    }
    let offset = choices.len();
    choices.extend(presets.iter().map(|&tokens| {
        let label = crate::config::format_context_tokens(tokens);
        let mut parts = Vec::new();
        if tokens == active && !(auto_active && offset > 0) {
            parts.push("● active".to_owned());
        }
        parts.push(format!("{tokens} tokens"));
        if bounds.recommended == Some(tokens) {
            parts.push("recommended".to_owned());
        }
        Choice::new(label, parts.join(" · "))
    }));
    let initial = if auto_active && offset > 0 {
        0
    } else {
        presets
            .iter()
            .position(|&tokens| tokens == active)
            .map_or(0, |index| index + offset)
    };
    let Some(index) = console.select("Context", &choices, initial)? else {
        return Ok(CommandResult::Continue);
    };
    if index < offset {
        return set_context_auto(config, current, session, console, false);
    }
    set_context(
        config,
        current,
        session,
        console,
        presets[index - offset],
        false,
    )
}

fn apply_context_arg(
    config: &Config,
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    raw: &str,
    session_only: bool,
) -> io::Result<CommandResult> {
    if raw.trim().eq_ignore_ascii_case("auto") {
        return set_context_auto(config, current, session, console, session_only);
    }
    let requested = match crate::config::parse_context_tokens(raw) {
        Ok(tokens) => tokens,
        Err(error) => {
            console.notice(&error)?;
            return Ok(CommandResult::Continue);
        }
    };
    set_context(config, current, session, console, requested, session_only)
}

fn set_context(
    config: &Config,
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    requested: u32,
    session_only: bool,
) -> io::Result<CommandResult> {
    let bounds = context_bounds(current);
    let current_effective = crate::session::effective_context_tokens(current);
    let effective_requested = match &current.backend {
        Backend::Strata { options, .. } | Backend::Llama { options, .. } => {
            let family =
                crate::hardware::ModelFamily::from_hint(&current.profile.model, bounds.model_bytes);
            crate::provider::daemon::effective_context_tokens_for_model(
                requested,
                crate::provider::daemon::context_memory_for_backend(
                    current.backend.is_strata(),
                    family,
                ),
                bounds.model_bytes,
                &current.profile.model,
                options,
            )
        }
        _ => requested,
    };
    let req_label = crate::config::format_context_tokens(requested);
    let target = effective_requested;
    let target_label = crate::config::format_context_tokens(target);

    let clamp_reason = if target < requested {
        if bounds
            .native_max
            .is_some_and(|max| requested > max && target == max)
        {
            Some(format!("model's {target_label} native limit"))
        } else {
            Some(format!(
                "{target_label} limit for this machine's RAM (set TURNQ_ALLOW_UNSAFE_CTX=1 to allow larger contexts)"
            ))
        }
    } else {
        None
    };

    if target == current_effective {
        if let Some(reason) = clamp_reason {
            console.notice(&format!(
                "Context stays at {target_label} ({target} tokens): {req_label} exceeds the {reason}."
            ))?;
            return Ok(CommandResult::Continue);
        }
        if session_only
            || (current.profile.context_tokens() == target
                && current.context_tokens_override.is_none())
        {
            console.notice(&format!(
                "Context is already {target_label} ({target} tokens)."
            ))?;
            return Ok(CommandResult::Continue);
        }
    }

    let clamp_note = clamp_reason.map_or_else(String::new, |reason| {
        format!(" Capped from {req_label} due to the {reason}.")
    });
    let engine_will_restart = bounds.managed_llama && target != current_effective;
    let engine_note = if engine_will_restart && session.provider.is_ready() {
        " Restarting llama-server."
    } else {
        ""
    };

    if session_only {
        let _ = current.set_context_tokens(target);
        if engine_will_restart {
            session.provider.stop();
        }
        console.update(current, session);
        console.notice(&format!(
            "Context set to {target_label} ({target} tokens) for this session.{engine_note}{clamp_note}"
        ))?;
        return Ok(if engine_will_restart {
            CommandResult::ProfileChanged
        } else {
            CommandResult::Continue
        });
    }

    let profile = current.name.to_owned();
    let mut adjusted_output: Option<u32> = None;
    let saved = crate::config_store::update(config.path(), Some(&profile), |doc| {
        let table = doc
            .get_mut("profiles")
            .and_then(|profiles| profiles.get_mut(&profile))
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| format!("Profile {profile:?} is missing from the configuration."))?;
        table.insert("context_tokens", toml_edit::value(i64::from(target)));
        if let Some(existing_max_out) = table
            .get("max_output_tokens")
            .and_then(toml_edit::Item::as_integer)
        {
            if existing_max_out >= i64::from(target) {
                let next_out = (target / 2).max(1);
                table.insert("max_output_tokens", toml_edit::value(i64::from(next_out)));
                adjusted_output = Some(next_out);
            }
        }
        Ok(())
    });
    match saved {
        Ok(((), updated)) => {
            current.context_tokens_override = None;
            let out_note = adjusted_output.map_or_else(String::new, |n| {
                format!(" Adjusted max_output_tokens to {n}.")
            });
            console.notice(&format!(
                "Context set to {target_label} ({target} tokens).{out_note}{engine_note}{clamp_note}"
            ))?;
            Ok(CommandResult::Reload(Box::new(updated)))
        }
        Err(error) => {
            let _ = current.set_context_tokens(target);
            if engine_will_restart {
                session.provider.stop();
            }
            console.update(current, session);
            console.notice(&format!(
                "Context set to {target_label} ({target} tokens) for this session.{engine_note}{clamp_note}\nCould not save it to the profile: {error}"
            ))?;
            Ok(if engine_will_restart {
                CommandResult::ProfileChanged
            } else {
                CommandResult::Continue
            })
        }
    }
}

fn set_context_auto(
    config: &Config,
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    session_only: bool,
) -> io::Result<CommandResult> {
    let (Backend::Strata {
        model_file,
        options,
        ..
    }
    | Backend::Llama {
        model_file,
        options,
        ..
    }) = &current.backend
    else {
        console.notice(
            "Automatic context sizing needs a managed local profile. Use /context SIZE here.",
        )?;
        return Ok(CommandResult::Continue);
    };
    let auto = crate::provider::daemon::auto_context_tokens_for_model(
        model_file,
        &current.profile.model,
        options,
    );
    let label = crate::config::format_context_tokens(auto);
    let engine_will_restart = auto != crate::session::effective_context_tokens(current);
    let engine_note = if engine_will_restart && session.provider.is_ready() {
        " Restarting llama-server."
    } else {
        ""
    };
    let restart_result = || {
        if engine_will_restart {
            CommandResult::ProfileChanged
        } else {
            CommandResult::Continue
        }
    };

    if session_only {
        let _ = current.set_context_tokens(auto);
        if engine_will_restart {
            session.provider.stop();
        }
        console.update(current, session);
        console.notice(&format!(
            "Context set to auto, {label} ({auto} tokens) on this machine, for this session.{engine_note}"
        ))?;
        return Ok(restart_result());
    }
    if current.profile.context_is_auto() && current.context_tokens_override.is_none() {
        console.notice(&format!(
            "Context is already auto: {label} ({auto} tokens) on this machine."
        ))?;
        return Ok(CommandResult::Continue);
    }

    let profile = current.name.to_owned();
    let saved = crate::config_store::update(config.path(), Some(&profile), |doc| {
        let table = doc
            .get_mut("profiles")
            .and_then(|profiles| profiles.get_mut(&profile))
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| format!("Profile {profile:?} is missing from the configuration."))?;
        table.insert("context_tokens", toml_edit::value("auto"));
        Ok(())
    });
    match saved {
        Ok(((), updated)) => {
            current.context_tokens_override = None;
            console.notice(&format!(
                "Context set to auto: {label} ({auto} tokens) on this machine.{engine_note}"
            ))?;
            Ok(CommandResult::Reload(Box::new(updated)))
        }
        Err(error) => {
            let _ = current.set_context_tokens(auto);
            if engine_will_restart {
                session.provider.stop();
            }
            console.update(current, session);
            console.notice(&format!(
                "Context set to auto, {label} ({auto} tokens), for this session.{engine_note}\nCould not save it to the profile: {error}"
            ))?;
            Ok(restart_result())
        }
    }
}

fn set_adapter(
    current: &mut Selection<'_>,
    session: &mut Session,
    name: &str,
    scale: Option<&str>,
    console: &mut Console,
) -> io::Result<()> {
    if name == "auto" && scale.is_none() {
        if current.profile.lora_routing.is_none() {
            return console.notice(
                "Automatic LoRA routing is available on managed profiles that configure it.",
            );
        }
        current.adapter = None;
        current.manual_adapter = false;
        session.clear_applied_adapter();
        console.update(current, session);
        return console.notice("Automatic LoRA routing is active for the next turn.");
    }
    if name == "off" && scale.is_none() {
        current.adapter = None;
        current.manual_adapter = true;
        session.clear_applied_adapter();
        console.update(current, session);
        return console.notice("Adapter off. Base model pinned.");
    }
    let result = scale
        .map_or(Ok(1.0), adapter_scale)
        .and_then(|scale| select_adapter(current, session, name, scale).map(|()| scale));
    match result {
        Ok(scale) => {
            current.disabled_adapters.remove(name);
            current.manual_adapter = true;
            session.clear_applied_adapter();
            console.update(current, session);
            console.notice(&format!("Selected adapter {name} at scale {scale}."))?;
            let workspace = session.workspace_dir().ok();
            let fits = current
                .profile
                .lora_routing
                .as_ref()
                .and_then(|routing| routing.fits_workspace(name, workspace.as_deref()));
            if fits == Some(false) {
                console.notice(&format!(
                    "{name} is meant for a different kind of project than this workspace and can make other work worse. /adapter auto turns it on only where it fits."
                ))?;
            }
            Ok(())
        }
        Err(error) => console.notice(&error),
    }
}

enum AdapterMenuEntry {
    Auto,
    Off,
    Loaded(String),
    Unattached(String),
}

fn manage_adapters(
    config: &Config,
    current: &mut Selection<'_>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<CommandResult> {
    let unattached: Vec<String> = if current.backend.is_managed() {
        config
            .registered_adapters_with_base()
            .into_iter()
            .filter(|(alias, base, _)| {
                base == &current.profile.model && !current.profile.adapters.contains(alias)
            })
            .map(|(alias, _, _)| alias)
            .collect()
    } else {
        Vec::new()
    };

    if current.profile.adapters.is_empty() && unattached.is_empty() {
        console.notice(&format!(
            "No LoRA adapters are configured for profile {}.",
            current.name
        ))?;
        return Ok(CommandResult::Continue);
    }

    let has_routing = current.profile.lora_routing.is_some();
    let applied_auto = (!current.manual_adapter)
        .then(|| session.applied_adapter().and_then(|d| d.adapter.as_ref()))
        .flatten();
    let enabled_count = current.enabled_adapters().len();
    let total_loaded = current.profile.adapters.len();

    let mut entries = Vec::new();
    let mut choices = Vec::new();
    let mut initial = 0;

    if has_routing {
        let active = !current.manual_adapter;
        if active {
            initial = choices.len();
        }
        let detail = if active {
            match applied_auto {
                Some(sel) => format!(
                    "● active ({} @ {}, {enabled_count}/{total_loaded} enabled)",
                    sel.alias, sel.scale
                ),
                None => format!("● active ({enabled_count}/{total_loaded} enabled)"),
            }
        } else {
            format!("○ Automatic routing ({enabled_count}/{total_loaded} enabled)")
        };
        entries.push(AdapterMenuEntry::Auto);
        choices.push(Choice::new("auto", detail));
    }

    let off_active = if has_routing {
        current.manual_adapter && current.adapter.is_none()
    } else {
        current.adapter.is_none()
    };
    if off_active {
        initial = choices.len();
    }
    let off_detail = if off_active {
        "● active · All LoRA adapters off (base model)"
    } else {
        "○ Disable all LoRA adapters (pin base model)"
    };
    entries.push(AdapterMenuEntry::Off);
    choices.push(Choice::new("off", off_detail));

    for name in &current.profile.adapters {
        let is_disabled = current.disabled_adapters.contains(name);
        let pinned = current
            .adapter
            .as_ref()
            .filter(|sel| (!has_routing || current.manual_adapter) && sel.alias == *name);
        let auto_hit = applied_auto.filter(|sel| sel.alias == *name);
        if pinned.is_some() {
            initial = choices.len();
        }
        let detail = if is_disabled {
            "○ disabled · Enter to enable".to_owned()
        } else if let Some(sel) = pinned {
            format!("● active (pinned @ {}) · Enter to turn off", sel.scale)
        } else if let Some(sel) = auto_hit {
            format!("● active (auto @ {}) · Enter to pin or disable", sel.scale)
        } else if has_routing {
            "● enabled (auto) · Enter to pin or disable".to_owned()
        } else {
            "○ off · Enter to enable".to_owned()
        };
        entries.push(AdapterMenuEntry::Loaded(name.clone()));
        choices.push(Choice::new(name, detail));
    }

    for name in unattached {
        entries.push(AdapterMenuEntry::Unattached(name.clone()));
        choices.push(Choice::new(
            name,
            "○ installed (not in profile) · Enter to enable",
        ));
    }

    let Some(selected) = console.select("LoRA adapters", &choices, initial)? else {
        return Ok(CommandResult::Continue);
    };

    match &entries[selected] {
        AdapterMenuEntry::Auto => {
            set_adapter(current, session, "auto", None, console)?;
            Ok(CommandResult::Continue)
        }
        AdapterMenuEntry::Off => {
            set_adapter(current, session, "off", None, console)?;
            Ok(CommandResult::Continue)
        }
        AdapterMenuEntry::Loaded(name) => {
            let name = name.clone();
            if current.disabled_adapters.contains(&name) {
                return enable_adapter(config, current, session, &name, console);
            }
            let is_pinned = current
                .adapter
                .as_ref()
                .is_some_and(|sel| (!has_routing || current.manual_adapter) && sel.alias == name);
            if !has_routing {
                if is_pinned {
                    set_adapter(current, session, "off", None, console)?;
                } else {
                    set_adapter(current, session, &name, None, console)?;
                }
                return Ok(CommandResult::Continue);
            }
            // Routing profile: let the user choose between pinning, disabling, or returning to auto.
            let actions = if is_pinned {
                vec![
                    Choice::new("Turn off (base model)", "Pin base model weights"),
                    Choice::new("Disable adapter", "Exclude from automatic routing"),
                    Choice::new("Return to auto", "Let routing choose enabled adapters"),
                ]
            } else {
                vec![
                    Choice::new(format!("Pin {name}"), "Use this adapter on every turn"),
                    Choice::new(
                        format!("Disable {name}"),
                        "Exclude from automatic routing for this session",
                    ),
                ]
            };
            let Some(action) = console.select(&format!("Adapter {name}"), &actions, 0)? else {
                return Ok(CommandResult::Continue);
            };
            if is_pinned {
                match action {
                    0 => set_adapter(current, session, "off", None, console)?,
                    1 => disable_adapter(current, session, &name, console)?,
                    _ => set_adapter(current, session, "auto", None, console)?,
                }
            } else if action == 0 {
                set_adapter(current, session, &name, None, console)?;
            } else {
                disable_adapter(current, session, &name, console)?;
            }
            Ok(CommandResult::Continue)
        }
        AdapterMenuEntry::Unattached(name) => {
            let name = name.clone();
            enable_adapter(config, current, session, &name, console)
        }
    }
}

fn enable_adapter(
    config: &Config,
    current: &mut Selection<'_>,
    session: &mut Session,
    name: &str,
    console: &mut Console,
) -> io::Result<CommandResult> {
    if current.profile.adapters.iter().any(|alias| alias == name) {
        let was_disabled = current.disabled_adapters.remove(name);
        if current.profile.lora_routing.is_none() {
            set_adapter(current, session, name, None, console)?;
        } else {
            console.update(current, session);
            if was_disabled {
                console.notice(&format!("Enabled adapter {name}."))?;
            } else {
                console.notice(&format!(
                    "Adapter {name} is already enabled. Use /adapters {name} to pin it."
                ))?;
            }
        }
        return Ok(CommandResult::Continue);
    }

    if !current.backend.is_managed() {
        console.notice("LoRA adapters require a managed local profile.")?;
        return Ok(CommandResult::Continue);
    }

    let registered = config.registered_adapters_with_base();
    let Some((_, base, _)) = registered.iter().find(|(alias, _, _)| alias == name) else {
        console.notice(&format!(
            "No adapter named {name:?}. Use /adapters to list available adapters."
        ))?;
        return Ok(CommandResult::Continue);
    };
    if base != &current.profile.model {
        console.notice(&format!(
            "Adapter {name:?} targets {base:?}, but this profile uses {:?}.",
            current.profile.model
        ))?;
        return Ok(CommandResult::Continue);
    }

    let profile = current.name.to_owned();
    let adapter_name = name.to_owned();
    let saved = crate::config_store::update(config.path(), Some(&profile), |doc| {
        let table = doc
            .get_mut("profiles")
            .and_then(|profiles| profiles.get_mut(&profile))
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| format!("Profile {profile:?} is missing from the configuration."))?;
        let mut array = table
            .get("adapters")
            .and_then(toml_edit::Item::as_array)
            .cloned()
            .unwrap_or_default();
        if !array.iter().any(|v| v.as_str() == Some(&adapter_name)) {
            array.push(adapter_name.as_str());
        }
        table.insert(
            "adapters",
            toml_edit::Item::Value(toml_edit::Value::Array(array)),
        );
        Ok(())
    });
    match saved {
        Ok(((), updated)) => {
            console.notice(&format!(
                "Enabled adapter {name} in profile {profile}. Reloading engine."
            ))?;
            Ok(CommandResult::Reload(Box::new(updated)))
        }
        Err(error) => {
            console.notice(&format!("Cannot enable adapter {name}: {error}"))?;
            Ok(CommandResult::Continue)
        }
    }
}

fn disable_adapter(
    current: &mut Selection<'_>,
    session: &mut Session,
    name: &str,
    console: &mut Console,
) -> io::Result<()> {
    if !current.profile.adapters.iter().any(|alias| alias == name) {
        return console.notice(&format!(
            "Adapter {name:?} is not enabled on profile {}.",
            current.name
        ));
    }
    current.disabled_adapters.insert(name.to_owned());
    let unpinned = current
        .adapter
        .as_ref()
        .is_some_and(|sel| sel.alias == name);
    if unpinned {
        current.adapter = None;
        if current.profile.lora_routing.is_some() {
            current.manual_adapter = false;
        }
    }
    if session
        .applied_adapter()
        .and_then(|d| d.adapter.as_ref())
        .is_some_and(|sel| sel.alias == name)
    {
        session.clear_applied_adapter();
    }
    console.update(current, session);
    console.notice(&format!("Disabled adapter {name} for this session."))
}

fn switch_profile<'a>(
    config: &'a Config,
    name: &'a str,
    current: &mut Selection<'a>,
    session: &mut Session,
    console: &mut Console,
) -> io::Result<bool> {
    if name == current.name {
        console.notice(&format!("{name} is already active."))?;
        return Ok(false);
    }
    let next = match Selection::new(config, name) {
        Ok(next) => next,
        Err(error) => {
            console.notice(&format!("Cannot switch to {name}. {error}"))?;
            return Ok(false);
        }
    };
    if next.backend != current.backend {
        session.provider.stop();
    }
    session.model_changed();
    *current = next;
    console.update(current, session);
    console.notice(&status(current, session))?;
    Ok(true)
}

const HELP_GROUPS: &[(&str, &[&str])] = &[
    (
        "Essentials",
        &[
            "/model",
            "/think",
            "/reasoning",
            "/activity",
            "/context",
            "/compact",
            "/rewind",
            "/resume",
            "/new",
            "/clear",
            "/status",
            "/exit",
        ],
    ),
    (
        "Coding & Docs",
        &[
            "/packs",
            "/index",
            "/mcp",
            "/tools",
            "/file",
            "/yolo",
            "/goal",
            "/adapters",
        ],
    ),
    (
        "More",
        &[
            "/engine",
            "/tasks",
            "/processes",
            "/memory",
            "/scratch",
            "/queue",
            "/computer",
            "/foundry",
            "/persistent",
            "/logs",
            "/update",
            "/help",
        ],
    ),
];

fn help_text() -> String {
    let mut sections = Vec::with_capacity(HELP_GROUPS.len());
    for (title, names) in HELP_GROUPS {
        let mut lines = vec![format!("{title}:")];
        for name in *names {
            if let Some((cmd, desc)) = COMMANDS.iter().find(|(c, _)| c == name) {
                lines.push(format!("  {cmd:<12} {desc}"));
            }
        }
        sections.push(lines.join("\n"));
    }
    let commands = sections.join("\n\n");
    // Windows terminals take Alt+Enter for full screen and Ctrl+V for their own paste.
    let keys = if cfg!(windows) {
        "Shift+Enter adds a line. Alt+V pastes an image from the clipboard."
    } else {
        "Alt+Enter adds a line. Cmd+V or Ctrl+V pastes images and text at the cursor."
    };
    format!(
        "{commands}\n\nEnter sends. {keys}\n/ opens commands, Tab completes. Ctrl+C cancels. Ctrl+T switches thinking. Ctrl+R shows reasoning. Ctrl+O toggles tool calls.\nPage Up, Page Down and the mouse wheel scroll. Drag over text to copy. Click tool rows to expand. Up in an empty input recalls a message.\nWhile a turn is running: type and press Enter to queue a steering message; /status, /goal status, /queue, /tasks, /processes, /memory, /scratch, /logs, /tools, /help open in a live modal (r refreshes, Esc closes)."
    )
}

struct LiveContext {
    session_id: String,
    profile_name: String,
    provider_label: String,
    model: String,
    destination: String,
    engine_suffix: String,
    thinking_label: String,
    vision_label: String,
    computer_label: String,
    yolo_label: String,
    foundry_label: String,
    adapter_label: String,
    context_used: usize,
    context_limit: usize,
    context_estimate: bool,
    history_messages: usize,
    project_instructions: Option<String>,
    speed: Option<f64>,
    tools: Vec<String>,
    tasks: Arc<crate::bg_tasks::TaskManager>,
    todo: Arc<crate::todo::TodoStore>,
    queue: Arc<crate::queue::MessageQueue>,
    workspace_index: Arc<crate::workspace_index::WorkspaceIndexHandle>,
    workspace_dir: Option<PathBuf>,
}

impl LiveContext {
    fn capture(current: &Selection<'_>, session: &mut Session, session_id: &str) -> Self {
        let profile = current.profile;
        let engine_suffix = match &current.backend {
            Backend::Strata { .. } | Backend::Llama { .. } if session.provider.is_ready() => {
                " · running".to_owned()
            }
            Backend::Strata { .. } | Backend::Llama { .. } => " · starting / running".to_owned(),
            _ => String::new(),
        };
        let context = session.context_usage(current, None);
        let vision_label = match &current.backend {
            Backend::Strata { .. } => "off (text/coding engine)",
            Backend::Llama { .. } if current.supports_vision() => "on",
            Backend::Llama { .. } => "off (add --mmproj to extra_args to enable)",
            Backend::LocalEndpoint { .. } => "server-managed",
            Backend::Demo => "on",
        }
        .to_owned();
        let computer_label = if current.computer_control_enabled() {
            "on (/computer off to disable)"
        } else {
            "off (/computer on to enable)"
        }
        .to_owned();
        let yolo_label = yolo_status_line(session.yolo_mode, session.is_goal_running()).to_owned();
        let workspace = session.workspace_dir().ok();
        let foundry_indexes = current.active_foundry_indexes(workspace.as_deref());
        let foundry_label =
            crate::foundry::session_status_line(current.foundry_enabled(), &foundry_indexes);
        Self {
            session_id: session_id.to_owned(),
            profile_name: current.name.to_owned(),
            provider_label: profile.provider.label().to_owned(),
            model: current.model_label(),
            destination: profile.destination().to_owned(),
            engine_suffix,
            thinking_label: current.thinking.label().to_owned(),
            vision_label,
            computer_label,
            yolo_label,
            foundry_label,
            adapter_label: adapter(current, session),
            context_used: context.used,
            context_limit: context.limit,
            context_estimate: context.is_estimate,
            history_messages: session.history_count(),
            project_instructions: session.cached_project_instructions_summary(),
            speed: session.last_usage.tokens_per_second,
            tools: session.tool_names(current),
            tasks: Arc::clone(&session.tasks),
            todo: Arc::clone(&session.todo),
            queue: Arc::clone(&session.queue),
            workspace_index: Arc::clone(&session.workspace_index),
            workspace_dir: workspace,
        }
    }

    fn format_live_status(&self) -> String {
        let estimate = if self.context_estimate {
            " (estimated)"
        } else {
            ""
        };
        let goal_line = crate::goal::load(&self.session_id)
            .filter(|g| g.status != crate::goal::GoalStatus::Cancelled)
            .map_or_else(String::new, |g| format!("\n  Goal     {}", g.badge()));
        let memory_count = crate::memory::count_for_session(&self.session_id);
        let memory_line = if memory_count == 0 {
            String::new()
        } else {
            let noun = if memory_count == 1 {
                "entry"
            } else {
                "entries"
            };
            format!("\n  Memory   {memory_count} {noun} (/memory to view)")
        };
        let processes_line = self
            .tasks
            .status_line()
            .map_or_else(String::new, |line| format!("\n  Procs    {line}"));
        let tasks_line = if goal_line.is_empty() {
            self.todo
                .status_line()
                .map_or_else(String::new, |line| format!("\n  Tasks    {line}"))
        } else {
            String::new()
        };
        let index_line = self
            .workspace_index
            .status_line()
            .map_or_else(String::new, |line| format!("\n  Index    {line}"));
        let queue_line = self
            .queue
            .status_line()
            .map_or_else(String::new, |line| format!("\n  Queue    {line}"));
        let scratch_count = crate::scratch::list_for_session(&self.session_id).len();
        let scratch_line = if scratch_count == 0 {
            String::new()
        } else {
            let noun = if scratch_count == 1 {
                "script"
            } else {
                "scripts"
            };
            format!("\n  Scratch  {scratch_count} {noun} (/scratch to view)")
        };
        let project = self
            .project_instructions
            .as_deref()
            .map_or_else(String::new, |files| format!("\n  Project  {files}"));
        let speed = self.speed.map_or_else(String::new, |speed| {
            format!("\n  Speed    {speed:.1} tokens/s")
        });
        format!(
            "{} ({}) · turn running\n  Model    {}\n  Engine   {}{}\n  Thinking {}\n  Vision   {}\n  Computer {}\n  YOLO     {}\n  Foundry  {}\n  LoRA     {}\n  Context  {}/{} tokens{estimate} · {} messages{goal_line}{queue_line}{tasks_line}{memory_line}{index_line}{processes_line}{scratch_line}{project}{speed}",
            self.profile_name,
            self.provider_label,
            self.model,
            self.destination,
            self.engine_suffix,
            self.thinking_label,
            self.vision_label,
            self.computer_label,
            self.yolo_label,
            self.foundry_label,
            self.adapter_label,
            self.context_used,
            self.context_limit,
            self.history_messages,
        )
    }

    fn handle(&self, raw_command: &str) -> Option<terminal::LiveModal> {
        let stripped = raw_command.trim().strip_prefix('/')?;
        let (name, arguments) = split_argument(stripped);
        let words: Vec<_> = arguments.split_whitespace().collect();
        let modal = match (name, words.as_slice()) {
            ("status", []) => terminal::LiveModal {
                title: "Status (live)".to_owned(),
                body: self.format_live_status(),
                refresh_command: Some("/status".to_owned()),
                refresh_bg_tasks: Some(self.tasks.running_count()),
            },
            ("goal", [] | ["status"]) => {
                let body = match crate::goal::load(&self.session_id) {
                    Some(state) => state.format_status(),
                    None => {
                        "No active goal in this session. Start one with /goal <objective>."
                            .to_owned()
                    }
                };
                terminal::LiveModal {
                    title: "Goal Status (live)".to_owned(),
                    body,
                    refresh_command: Some("/goal status".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("yolo" | "auto-approve", [] | ["status"]) => terminal::LiveModal {
                title: "YOLO Mode (live)".to_owned(),
                body: format!("YOLO mode: {}", self.yolo_label),
                refresh_command: None,
                refresh_bg_tasks: None,
            },
            ("queue", [] | ["list" | "status"]) => terminal::LiveModal {
                title: "Message Queue (live)".to_owned(),
                body: self.queue.format_summary(false),
                refresh_command: Some("/queue".to_owned()),
                refresh_bg_tasks: None,
            },
            ("queue", ["clear"]) => {
                let n = self.queue.clear();
                let msg = if n == 0 {
                    "Message queue is already empty.".to_owned()
                } else {
                    let noun = if n == 1 { "message" } else { "messages" };
                    format!("Cleared {n} queued {noun}.")
                };
                terminal::LiveModal {
                    title: "Message Queue".to_owned(),
                    body: format!("{msg}\n\n{}", self.queue.format_summary(false)),
                    refresh_command: Some("/queue".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("queue", ["rm" | "remove" | "drop" | "delete", raw]) => {
                let msg = match raw.parse::<usize>() {
                    Ok(idx) if idx >= 1 => match self.queue.remove_one_based(idx) {
                        Some(item) => format!("Removed queued #{idx}: {}", item.preview()),
                        None => format!(
                            "No queued message #{idx} ({} in queue).",
                            self.queue.len()
                        ),
                    },
                    _ => "Use /queue rm N (1-based index).".to_owned(),
                };
                terminal::LiveModal {
                    title: "Message Queue (live)".to_owned(),
                    body: format!("{msg}\n\n{}", self.queue.format_summary(false)),
                    refresh_command: Some("/queue".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("queue", ["add", ..]) => {
                let text = arguments
                    .trim_start()
                    .strip_prefix("add")
                    .unwrap_or("")
                    .trim();
                let msg = if text.is_empty() {
                    "Use /queue add <message>.".to_owned()
                } else {
                    self.queue.push(PromptInput::text_only(text));
                    format!("Added to queue ({} total).", self.queue.len())
                };
                terminal::LiveModal {
                    title: "Message Queue (live)".to_owned(),
                    body: format!("{msg}\n\n{}", self.queue.format_summary(false)),
                    refresh_command: Some("/queue".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("processes" | "bg", [] | ["list"]) => terminal::LiveModal {
                title: "Background Processes (live)".to_owned(),
                body: self.tasks.format_summary(),
                refresh_command: Some("/processes".to_owned()),
                refresh_bg_tasks: Some(self.tasks.running_count()),
            },
            ("processes" | "bg", ["logs" | "status", id]) => terminal::LiveModal {
                title: format!("Process Logs: {id} (live)"),
                body: format_task_logs(&self.tasks, id),
                refresh_command: Some(format!("/processes logs {id}")),
                refresh_bg_tasks: Some(self.tasks.running_count()),
            },
            ("processes" | "bg", ["stop" | "kill", "all"]) => {
                let stopped = self.tasks.stop_all();
                let msg = if stopped == 0 {
                    "No running background processes to stop.".to_owned()
                } else {
                    let noun = if stopped == 1 { "process" } else { "processes" };
                    format!("Stopped {stopped} background {noun}.")
                };
                terminal::LiveModal {
                    title: "Background Processes".to_owned(),
                    body: format!("{msg}\n\n{}", self.tasks.format_summary()),
                    refresh_command: Some("/processes".to_owned()),
                    refresh_bg_tasks: Some(self.tasks.running_count()),
                }
            }
            ("processes" | "bg", ["stop" | "kill", id]) => {
                let msg = match self.tasks.stop_one(id) {
                    Ok((snap, true)) => {
                        format!("Stopped background process {} ({}).", snap.id, snap.command)
                    }
                    Ok((snap, false)) => format!(
                        "Background process {} was already {}.",
                        snap.id,
                        snap.status_label()
                    ),
                    Err(err) => err,
                };
                terminal::LiveModal {
                    title: "Background Processes".to_owned(),
                    body: format!("{msg}\n\n{}", self.tasks.format_summary()),
                    refresh_command: Some("/processes".to_owned()),
                    refresh_bg_tasks: Some(self.tasks.running_count()),
                }
            }
            ("processes" | "bg", ["clear"]) => {
                let stopped = self.tasks.clear_all();
                let msg = if stopped > 0 {
                    let noun = if stopped == 1 { "process" } else { "processes" };
                    format!("Cleared background processes (stopped {stopped} running {noun}).")
                } else {
                    "Cleared background process history.".to_owned()
                };
                terminal::LiveModal {
                    title: "Background Processes".to_owned(),
                    body: format!("{msg}\n\n{}", self.tasks.format_summary()),
                    refresh_command: Some("/processes".to_owned()),
                    refresh_bg_tasks: Some(self.tasks.running_count()),
                }
            }
            ("index", [] | ["status"]) => terminal::LiveModal {
                title: "Workspace Index (live)".to_owned(),
                body: self.workspace_index.format_summary(),
                refresh_command: Some("/index".to_owned()),
                refresh_bg_tasks: None,
            },
            ("index", ["refresh" | "on"]) => {
                if let Some(dir) = self.workspace_dir.clone() {
                    self.workspace_index.start_background(dir);
                }
                terminal::LiveModal {
                    title: "Workspace Index (live)".to_owned(),
                    body: self.workspace_index.format_summary(),
                    refresh_command: Some("/index".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("memory", [] | ["list"]) => terminal::LiveModal {
                title: "Chat Memory (live)".to_owned(),
                body: crate::memory::format_summary_for_session(&self.session_id),
                refresh_command: Some("/memory".to_owned()),
                refresh_bg_tasks: None,
            },
            ("tasks" | "plan" | "todo", [] | ["list" | "status"]) => {
                let active_goal = crate::goal::load(&self.session_id).is_some_and(|g| {
                    !matches!(
                        g.status,
                        crate::goal::GoalStatus::Done | crate::goal::GoalStatus::Cancelled
                    )
                });
                let body = if active_goal {
                    "Goal Mode is active — /tasks is disabled while a goal is open.\nUse /goal status to view progress or /goal stop to switch back to tasks."
                        .to_owned()
                } else {
                    self.todo.format_summary()
                };
                terminal::LiveModal {
                    title: "Tasks (live)".to_owned(),
                    body,
                    refresh_command: Some("/tasks".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("tasks" | "plan" | "todo", ["clear"]) => {
                self.todo.clear();
                terminal::LiveModal {
                    title: "Tasks".to_owned(),
                    body: "Task checklist cleared.".to_owned(),
                    refresh_command: Some("/tasks".to_owned()),
                    refresh_bg_tasks: None,
                }
            }
            ("scratch", [] | ["list"]) => terminal::LiveModal {
                title: "Scratchpad (live)".to_owned(),
                body: crate::scratch::format_summary_for_session(&self.session_id),
                refresh_command: Some("/scratch".to_owned()),
                refresh_bg_tasks: None,
            },
            ("scratch", ["view" | "cat" | "show", script_name]) => {
                let body =
                    match crate::scratch::read_script_for_session(&self.session_id, script_name) {
                        Ok((entry, content)) => format!(
                            "{} ({} B · {})\n\n{}",
                            entry.name,
                            entry.bytes,
                            entry.path.display(),
                            content.trim_end()
                        ),
                        Err(err) => err,
                    };
                terminal::LiveModal {
                    title: format!("Scratch: {script_name} (live)"),
                    body,
                    refresh_command: Some(format!("/scratch view {script_name}")),
                    refresh_bg_tasks: None,
                }
            }
            ("logs", []) | ("logs", ["engine"]) => {
                let engine = words.first().copied() == Some("engine");
                let path = if engine {
                    crate::provider::daemon::engine_log_path()
                } else {
                    crate::logging::log_path()
                };
                let body = match path {
                    None => "Could not resolve the log file path.".to_owned(),
                    Some(path) => match crate::logging::read_tail(&path, 40) {
                        Ok(Some(tail)) => format!("{}\n\n{tail}", path.display()),
                        Ok(None) => format!("No log entries yet at {}", path.display()),
                        Err(err) => err,
                    },
                };
                terminal::LiveModal {
                    title: if engine {
                        "Engine Logs (live)".to_owned()
                    } else {
                        "TurnQ Logs (live)".to_owned()
                    },
                    body,
                    refresh_command: Some(if engine {
                        "/logs engine".to_owned()
                    } else {
                        "/logs".to_owned()
                    }),
                    refresh_bg_tasks: None,
                }
            }
            ("tools", []) => {
                let body = if self.tools.is_empty() {
                    "This profile gives the model no tools.".to_owned()
                } else {
                    format!(
                        "Tools available to the model ({}):\n{}",
                        self.tools.len(),
                        self.tools.join("\n")
                    )
                };
                terminal::LiveModal {
                    title: "Tools".to_owned(),
                    body,
                    refresh_command: None,
                    refresh_bg_tasks: None,
                }
            }
            ("help", []) => terminal::LiveModal {
                title: "Commands & Keys".to_owned(),
                body: help_text(),
                refresh_command: None,
                refresh_bg_tasks: None,
            },
            _ => terminal::LiveModal {
                title: "Turn in progress".to_owned(),
                body: format!(
                    "Cannot run /{name} while a turn is running.\nWait for the reply to finish or press Ctrl+C to cancel first.\n\nCommands available live right now:\n  /status          Model, engine, context, goal, memory, tasks & scratchpad\n  /goal status     Live Goal Mode checklist and verification progress\n  /tasks           Current model task checklist (/tasks clear)\n  /processes       Background processes (/processes logs ID, /processes stop ID|all)\n  /memory          Saved per-chat working memory notes\n  /scratch         Temporary scratchpad scripts (/scratch view NAME)\n  /logs            TurnQ or /logs engine tail\n  /tools           Available model tools\n  /activity        Toggle live tool calls (or Ctrl+O)\n  /reasoning       Toggle live reasoning (or Ctrl+R)\n  /help            Full command and key reference"
                ),
                refresh_command: None,
                refresh_bg_tasks: None,
            },
        };
        Some(modal)
    }

    fn into_handler(self) -> terminal::LiveCommandHandler {
        Box::new(move |cmd| self.handle(cmd))
    }
}

fn status(current: &Selection<'_>, session: &mut Session) -> String {
    let profile = current.profile;
    let engine = match &current.backend {
        Backend::Strata { .. } | Backend::Llama { .. } if session.provider.is_ready() => {
            " · running"
        }
        Backend::Strata { .. } | Backend::Llama { .. } => " · starts with the first message",
        _ => "",
    };
    let context = session.context_usage(current, None);
    let estimate = if context.is_estimate {
        " (estimated)"
    } else {
        ""
    };
    let speed = session
        .last_usage
        .tokens_per_second
        .map_or_else(String::new, |speed| {
            format!("\n  Speed    {speed:.1} tokens/s")
        });
    let prefill = session
        .last_usage
        .timings
        .and_then(|t| {
            let summary = t.format_compact()?;
            let counts = match (t.cache_n, t.prompt_n) {
                (Some(c), Some(p)) => format!(" · {c} cached, {p} new tok"),
                (None, Some(p)) => format!(" · {p} tok"),
                _ => String::new(),
            };
            Some(format!("\n  Prefill  {summary}{counts}"))
        })
        .unwrap_or_default();
    let project = session
        .project_instructions_summary()
        .map_or_else(String::new, |files| format!("\n  Project  {files}"));
    let vision = match &current.backend {
        Backend::Strata { .. } => "off (text/coding engine)",
        Backend::Llama { .. } if current.supports_vision() => "on",
        Backend::Llama { .. } => "off (add --mmproj to extra_args to enable)",
        Backend::LocalEndpoint { .. } => "server-managed",
        Backend::Demo => "on",
    };
    let computer = if current.computer_control_enabled() {
        "on (/computer off to disable)"
    } else {
        "off (/computer on to enable)"
    };
    let yolo = yolo_status_line(session.yolo_mode, session.is_goal_running());
    let workspace = session.workspace_dir().ok();
    let foundry_indexes = current.active_foundry_indexes(workspace.as_deref());
    let foundry = crate::foundry::session_status_line(current.foundry_enabled(), &foundry_indexes);
    let packs = packs_status_line(current, workspace.as_deref());
    let goal_line = session
        .goal_badge()
        .map_or_else(String::new, |badge| format!("\n  Goal     {badge}"));
    let memory_line = if session.memory.is_empty() {
        String::new()
    } else {
        let n = session.memory.len();
        let noun = if n == 1 { "entry" } else { "entries" };
        format!("\n  Memory   {n} {noun} (/memory to view)")
    };
    let processes_line = session
        .tasks
        .status_line()
        .map_or_else(String::new, |line| format!("\n  Procs    {line}"));
    let tasks_line = if goal_line.is_empty() {
        session
            .todo
            .status_line()
            .map_or_else(String::new, |line| format!("\n  Tasks    {line}"))
    } else {
        String::new()
    };
    let index_line = session
        .workspace_index
        .status_line()
        .map_or_else(String::new, |line| format!("\n  Index    {line}"));
    let queue_line = session
        .queue
        .status_line()
        .map_or_else(String::new, |line| format!("\n  Queue    {line}"));
    let scratch_line = {
        let n = session.scratch.count();
        if n == 0 {
            String::new()
        } else {
            let noun = if n == 1 { "script" } else { "scripts" };
            format!("\n  Scratch  {n} {noun} (/scratch to view)")
        }
    };
    format!(
        "{} ({})\n  Model    {}\n  Engine   {}{engine}\n  Thinking {}\n  Vision   {vision}\n  Computer {computer}\n  YOLO     {yolo}\n  Foundry  {foundry}\n  Packs    {packs}\n  LoRA     {}\n  Context  {}/{} tokens{estimate} · {} messages{goal_line}{queue_line}{tasks_line}{memory_line}{index_line}{processes_line}{scratch_line}{project}{speed}{prefill}",
        current.name,
        profile.provider.label(),
        current.model_label(),
        profile.destination(),
        current.thinking.label(),
        adapter(current, session),
        context.used,
        context.limit,
        session.history_count()
    )
}

fn adapter(current: &Selection<'_>, session: &Session) -> String {
    let label = |selection: Option<&crate::config::AdapterSelection>| {
        selection.map_or_else(
            || "off".to_owned(),
            |active| format!("{} @ {}", active.alias, active.scale),
        )
    };
    if current.manual_adapter {
        format!("manual · {}", label(current.adapter.as_ref()))
    } else if current.profile.lora_routing.is_some() {
        let disabled = current.disabled_adapters.len();
        let base = session.applied_adapter().map_or_else(
            || "auto".to_owned(),
            |decision| format!("auto · {}", label(decision.adapter.as_ref())),
        );
        if disabled > 0 {
            format!("{base} ({disabled} off)")
        } else {
            base
        }
    } else {
        label(current.adapter.as_ref())
    }
}

fn header(current: &Selection<'_>, session: &Session, draft: Option<&PromptInput>) -> Header {
    Header {
        model: current.profile.model.clone(),
        provider: current.profile.provider.label().to_owned(),
        adapter: adapter(current, session),
        context: session.context_usage_input(current, draft),
        thinking: current.thinking,
        vision: current.supports_vision(),
        computer_control: current.computer_control_enabled(),
        yolo: session.auto_approve_active(),
        bg_tasks: session.tasks.running_count(),
        goal: session.goal_banner(),
        speed: session.last_usage.tokens_per_second,
        instructions: session.cached_project_instructions_summary(),
    }
}

fn failure_text(error: &crate::session::Failure, include_code: bool) -> String {
    let next_step = match error.code {
        "context_limit" => " Use /compact to shorten the history or /new to start over.",
        "engine_start" | "engine_exit" | "engine_timeout" => {
            " Run turnq doctor to check the engine and the model file."
        }
        "connection" | "transport" => " Check that the local server is running, then send again.",
        "server_error" => " Run /logs engine to inspect the engine log, or try sending again.",
        _ => "",
    };
    if include_code {
        format!("{} ({}){next_step}", error.message, error.code)
    } else {
        format!("{}{next_step}", error.message)
    }
}

enum Console {
    Screen(Box<Chat>),
    Plain {
        tty: bool,
        input: StdinLock<'static>,
        out: StdoutLock<'static>,
        ui: StderrLock<'static>,
        failed_input: Option<PromptInput>,
    },
}

impl Console {
    fn task<T: Send>(
        &mut self,
        cancel: &AtomicBool,
        work: impl FnOnce() -> T + Send,
    ) -> io::Result<T> {
        match self {
            Self::Screen(chat) => chat.task(cancel, work),
            Self::Plain { .. } => Ok(work()),
        }
    }

    fn open(current: &Selection<'_>, session: &Session) -> io::Result<Self> {
        if terminal::enabled() {
            let mut chat = Chat::open(header(current, session, None))?;
            chat.set_tasks(Arc::clone(&session.tasks));
            chat.set_todo(Arc::clone(&session.todo));
            chat.set_queue(Arc::clone(&session.queue));
            return Ok(Self::Screen(Box::new(chat)));
        }
        let tty = io::stdin().is_terminal() && io::stdout().is_terminal();
        let mut ui = io::stderr().lock();
        if tty {
            writeln!(ui, "TurnQ · /help for commands")?;
        }
        Ok(Self::Plain {
            tty,
            input: io::stdin().lock(),
            out: io::stdout().lock(),
            ui,
            failed_input: None,
        })
    }

    fn is_screen(&self) -> bool {
        matches!(self, Self::Screen(_))
    }

    fn tty(&self) -> bool {
        match self {
            Self::Screen(_) => true,
            Self::Plain { tty, .. } => *tty,
        }
    }

    fn read(&mut self) -> io::Result<Option<PromptInput>> {
        match self {
            Self::Screen(chat) => chat.read(),
            Self::Plain {
                tty,
                input,
                ui,
                failed_input,
                ..
            } => {
                if let Some(failed) = failed_input.as_ref() {
                    if *tty && linear_key_input() {
                        return terminal::recovery_line::read(&failed.text, ui)
                            .map(|opt| opt.map(PromptInput::text_only));
                    }
                }
                if *tty {
                    write!(ui, "\nturnq > ")?;
                    ui.flush()?;
                }
                let Some(line) = read_line(input)? else {
                    return Ok(None);
                };
                if line == "/send" {
                    if let Some(failed) = failed_input.as_ref() {
                        return Ok(Some(failed.clone()));
                    }
                }
                Ok(Some(PromptInput::text_only(line)))
            }
        }
    }

    fn update(&mut self, current: &Selection<'_>, session: &Session) {
        if let Self::Screen(chat) = self {
            chat.header(header(current, session, None));
        }
    }

    fn failed_input(&mut self) -> &mut Option<PromptInput> {
        match self {
            Self::Screen(chat) => &mut chat.failed_input,
            Self::Plain { failed_input, .. } => failed_input,
        }
    }

    fn clear(&mut self) -> io::Result<()> {
        *self.failed_input() = None;
        if let Self::Screen(chat) = self {
            chat.clear();
            Ok(())
        } else {
            self.clear_view()
        }
    }

    fn clear_view(&mut self) -> io::Result<()> {
        match self {
            Self::Screen(chat) => chat.clear_view(),
            Self::Plain { tty: true, ui, .. }
                if ui.is_terminal()
                    && std::env::var_os("TERM").is_none_or(|term| term != "dumb") =>
            {
                crossterm::execute!(
                    ui,
                    crossterm::terminal::Clear(crossterm::terminal::ClearType::All),
                    crossterm::cursor::MoveTo(0, 0)
                )?;
            }
            Self::Plain { .. } => {}
        }
        Ok(())
    }

    fn reasoning(&mut self) -> io::Result<()> {
        match self {
            Self::Screen(chat) => chat.toggle_reasoning(),
            _ => self.notice(
                "Reasoning is printed as it arrives here. Use --jsonl to capture it in a script.",
            ),
        }
    }

    fn activity(&mut self) -> io::Result<()> {
        match self {
            Self::Screen(chat) => chat.toggle_activity(),
            _ => self.notice(
                "Tool calls are printed as they run here. Use --jsonl to capture them in a script.",
            ),
        }
    }

    fn add_model(&mut self, path: PathBuf) -> io::Result<Option<(Config, String)>> {
        if let Self::Screen(chat) = self {
            chat.suspend();
        }
        let setup = setup::run_add(path);
        if let Self::Screen(chat) = self {
            chat.resume()?;
        }
        match setup {
            Ok(config) => Ok(config),
            Err(error) => {
                self.notice(&error.message)?;
                Ok(None)
            }
        }
    }

    fn modal(
        &mut self,
        title: &str,
        body: String,
        refresh_command: Option<String>,
    ) -> io::Result<()> {
        match self {
            Self::Screen(chat) => {
                chat.open_modal(title, body, refresh_command);
                Ok(())
            }
            Self::Plain { .. } => self.notice(&body),
        }
    }

    fn notice(&mut self, notice: &str) -> io::Result<()> {
        match self {
            Self::Screen(chat) => {
                chat.notice(notice);
                Ok(())
            }
            Self::Plain { ui, .. } => writeln!(ui, "{}", terminal_text(notice)),
        }
    }

    fn injected_user(&mut self, text: &str) -> io::Result<()> {
        match self {
            Self::Screen(chat) => {
                chat.injected_user(text);
                Ok(())
            }
            Self::Plain { ui, .. } => writeln!(ui, "[queued] {}", terminal_text(text)),
        }
    }

    fn set_queue_paused(&mut self, paused: bool) {
        if let Self::Screen(chat) = self {
            chat.set_queue_paused(paused);
        }
    }

    fn is_queue_paused(&self) -> bool {
        match self {
            Self::Screen(chat) => chat.is_queue_paused(),
            Self::Plain { .. } => false,
        }
    }

    fn set_draft(&mut self, prompt: PromptInput) {
        if let Self::Screen(chat) = self {
            chat.set_draft(prompt);
        }
    }

    fn restore_history(
        &mut self,
        history: &[Vec<serde_json::Value>],
        pager: Option<terminal::HistoryPager>,
    ) {
        if let Self::Screen(chat) = self {
            chat.restore_history(history, pager);
        }
    }

    fn select(
        &mut self,
        title: &str,
        choices: &[Choice],
        initial: usize,
    ) -> io::Result<Option<usize>> {
        match self {
            Self::Screen(chat) => chat.select(title, choices, initial),
            Self::Plain { ui, .. } => {
                writeln!(ui, "{title}")?;
                for (index, choice) in choices.iter().enumerate() {
                    writeln!(
                        ui,
                        " {} {}  [{}]",
                        if index == initial { '*' } else { ' ' },
                        choice.label(),
                        choice.detail()
                    )?;
                }
                Ok(None)
            }
        }
    }

    fn palette(&mut self, config: &Config, current: &Selection<'_>) {
        let Self::Screen(chat) = self else {
            return;
        };
        let mut choices: Vec<_> = COMMANDS
            .iter()
            .map(|(command, hint)| Choice::new(*command, *hint))
            .collect();
        choices.push(Choice::new(
            "/goal status",
            "Show Goal Mode checklist and progress",
        ));
        choices.push(Choice::new("/goal resume", "Resume a paused or saved goal"));
        choices.push(Choice::new(
            "/goal stop",
            "Cancel and clear the active goal",
        ));
        choices.push(Choice::new(
            "/goal --plan ",
            "Draft and confirm checklist before autonomous execution",
        ));
        choices.push(Choice::new(
            "/goal --verify \"\" ",
            "Start Goal Mode with an explicit verification command",
        ));
        for (mode, desc) in THINKING_MODES {
            let detail = if current.thinking == *mode {
                format!("● active · {desc}")
            } else {
                (*desc).to_owned()
            };
            choices.push(Choice::new(format!("/think {}", mode.label()), detail));
        }
        let bounds = context_bounds(current);
        if let Some(auto) = bounds.recommended {
            choices.push(Choice::new(
                "/context auto",
                format!(
                    "{} on this machine",
                    crate::config::format_context_tokens(auto)
                ),
            ));
        }
        for tokens in context_presets(current, &bounds) {
            let label = crate::config::format_context_tokens(tokens).to_ascii_lowercase();
            let detail = if bounds.recommended == Some(tokens) {
                format!("{tokens} tokens · recommended")
            } else {
                format!("{tokens} tokens")
            };
            choices.push(Choice::new(format!("/context {label}"), detail));
        }
        for (name, profile) in &config.profiles {
            if valid_alias(name) {
                choices.push(Choice::new(format!("/model {name}"), &profile.model));
            }
        }
        choices.push(Choice::new(
            "/model add",
            "Install KERN or use a local GGUF",
        ));
        choices.push(Choice::new("/engine stop", "Unload the model from memory"));
        choices.push(Choice::new(
            "/computer on",
            "Enable desktop computer control for this chat",
        ));
        choices.push(Choice::new(
            "/computer off",
            "Disable desktop computer control and clear app grants",
        ));
        choices.push(Choice::new(
            "/computer status",
            "Check computer control permissions and granted apps",
        ));
        choices.push(Choice::new(
            "/yolo on",
            "Auto-approve all MCP tool and app access prompts in this chat",
        ));
        choices.push(Choice::new(
            "/yolo off",
            "Restore interactive approval prompts outside Goal Mode",
        ));
        choices.push(Choice::new(
            "/queue clear",
            "Clear all queued steering messages",
        ));
        choices.push(Choice::new("/queue send", "Resume sending queued messages"));
        choices.push(Choice::new(
            "/foundry on",
            "Enable TurnQ Foundry RAG for this chat",
        ));
        choices.push(Choice::new(
            "/foundry off",
            "Disable TurnQ Foundry RAG for this chat",
        ));
        choices.push(Choice::new(
            "/foundry index",
            "Index the current workspace for Foundry RAG",
        ));
        choices.push(Choice::new(
            "/foundry status",
            "Show Foundry RAG status and active indexes",
        ));
        choices.push(Choice::new(
            "/packs status",
            "Show active Foundry Doc Packs, match reasons, and paired LoRAs",
        ));
        choices.push(Choice::new(
            "/packs list",
            "List available built-in, signed registry, and local Foundry Doc Packs",
        ));
        choices.push(Choice::new(
            "/packs auto",
            "Auto-match Foundry Doc Packs from workspace dependencies",
        ));
        choices.push(Choice::new(
            "/packs off",
            "Disable Foundry Doc Packs for this chat",
        ));
        choices.push(Choice::new(
            "/packs sync",
            "Pull matching Ed25519-signed Foundry Doc Packs from the registry",
        ));
        choices.push(Choice::new(
            "/index on",
            "Index this workspace in the background for workspace_search",
        ));
        choices.push(Choice::new(
            "/index refresh",
            "Incrementally refresh the local workspace RAG index",
        ));
        choices.push(Choice::new(
            "/index off",
            "Disable workspace indexing for this folder",
        ));
        choices.push(Choice::new(
            "/index status",
            "Show local workspace index status and chunk counts",
        ));
        choices.push(Choice::new(
            "/rewind 1",
            "Undo the last turn to drop bad context without resetting",
        ));
        choices.push(Choice::new(
            "/memory clear",
            "Clear all saved nodes in this chat's memory graph",
        ));
        choices.push(Choice::new(
            "/tasks clear",
            "Dismiss the model's current task checklist",
        ));
        choices.push(Choice::new(
            "/processes stop all",
            "Stop all running background processes in this chat",
        ));
        choices.push(Choice::new(
            "/scratch clear",
            "Remove all temporary scratchpad scripts in this chat",
        ));
        choices.push(Choice::new(
            "/resume last",
            "Resume the most recent saved session",
        ));
        choices.push(Choice::new(
            "/logs engine",
            "Show recent llama-server log lines",
        ));
        choices.push(Choice::new("/logs clear", "Clear TurnQ and engine logs"));
        if current.profile.lora_routing.is_some() {
            choices.push(Choice::new(
                "/adapters auto",
                "Follow this profile's LoRA routing rules",
            ));
        }
        if !current.profile.adapters.is_empty() {
            choices.push(Choice::new("/adapters off", "Pin base model weights"));
        }
        for name in &current.profile.adapters {
            choices.push(Choice::new(format!("/adapters {name}"), "GGUF LoRA"));
        }
        chat.set_palette(choices);
    }

    fn set_prewarm(&mut self, handle: Option<Arc<std::sync::Mutex<Option<String>>>>) {
        if let Self::Screen(chat) = self {
            chat.set_prewarm(handle);
        }
    }

    fn sync_live_commands(
        &mut self,
        current: &Selection<'_>,
        session: &mut Session,
        session_id: &str,
    ) {
        if let Self::Screen(chat) = self {
            let live = LiveContext::capture(current, session, session_id);
            chat.set_live_commands(Some(live.into_handler()));
        }
    }

    fn generate(
        &mut self,
        session: &mut Session,
        current: &Selection<'_>,
        session_id: &str,
        prompt: &PromptInput,
        cancel: &AtomicBool,
    ) -> io::Result<()> {
        let _ = self.generate_inner(session, current, session_id, prompt, cancel, false)?;
        Ok(())
    }

    fn generate_inner(
        &mut self,
        session: &mut Session,
        current: &Selection<'_>,
        session_id: &str,
        prompt: &PromptInput,
        cancel: &AtomicBool,
        in_goal_mode: bool,
    ) -> io::Result<Result<(), (String, String)>> {
        let number = session.next_turn();
        let (result, tools_started) = match self {
            Self::Screen(chat) => {
                if !in_goal_mode {
                    chat.user(&prompt.text);
                }
                let live = LiveContext::capture(current, session, session_id);
                chat.set_live_commands(Some(live.into_handler()));
                chat.header(header(current, session, Some(prompt)));
                let (elapsed, (result, started)) = chat.stream(number, cancel, |out| {
                    let result = session.generate_input(current, prompt, cancel, out);
                    (result, out.tools_started)
                })?;
                chat.finish_response(result.is_ok().then_some(elapsed));
                (result, started)
            }
            Self::Plain { out, tty, .. } => {
                let mode = if io::stdout().is_terminal() {
                    OutputMode::Terminal
                } else {
                    OutputMode::Plain
                };
                let mut writer = TurnOutput::new(out, mode, number);
                let is_tty = *tty;
                let mut thinking_shown = false;
                let mut observe = |kind: &str, data: &serde_json::Value| {
                    let text = data["text"].as_str().unwrap_or_default();
                    match kind {
                        "text.delta" => {
                            if std::mem::take(&mut thinking_shown) {
                                eprintln!();
                            }
                            return writer.text(text);
                        }
                        "status.updated" => return Ok(()),
                        "reasoning.delta" if is_tty && !text.is_empty() => {
                            if !std::mem::replace(&mut thinking_shown, true) {
                                eprint!("[thinking] ");
                            }
                            eprint!("{}", terminal_text(text));
                            let _ = io::stderr().flush();
                        }
                        "tool.started" if is_tty => {
                            if std::mem::take(&mut thinking_shown) {
                                eprintln!();
                            }
                            let name = data["name"].as_str().unwrap_or_default();
                            match data["detail"].as_str() {
                                Some(detail) => eprintln!("[tool] ▸ {name} {detail} …"),
                                None => eprintln!("[tool] ▸ {name} …"),
                            }
                        }
                        "tool.completed" if is_tty => {
                            let name = data["name"].as_str().unwrap_or_default();
                            let icon = if data["ok"].as_bool().unwrap_or(true) {
                                "✓"
                            } else {
                                "✗"
                            };
                            let meta =
                                match (data["summary"].as_str(), data["duration_ms"].as_u64()) {
                                    (Some(s), Some(ms)) => format!(" ({s} · {ms} ms)"),
                                    (Some(s), None) => format!(" ({s})"),
                                    (None, Some(ms)) => format!(" ({ms} ms)"),
                                    (None, None) => String::new(),
                                };
                            match data["detail"].as_str() {
                                Some(detail) => eprintln!("[tool] {icon} {name} {detail}{meta}"),
                                None => eprintln!("[tool] {icon} {name}{meta}"),
                            }
                        }
                        "user.injected" if is_tty => {
                            if let Some(texts) = data["texts"].as_array() {
                                for text in texts.iter().filter_map(|v| v.as_str()) {
                                    eprintln!("[queued -> model] {}", terminal_text(text));
                                }
                            }
                        }
                        _ => {}
                    }
                    writer.event(kind, data.clone())
                };
                let mut turn = TurnOutput::observe(number, &mut observe);
                let result = session.generate_input(current, prompt, cancel, &mut turn);
                let started = writer.tools_started;
                out.write_all(b"\n")?;
                out.flush()?;
                (result, started)
            }
        };
        if !in_goal_mode {
            *self.failed_input() = result.as_ref().err().map(|_| prompt.clone());
        }
        self.update(current, session);
        match result {
            Ok(report) => {
                if let Some(compaction) = &report.compaction {
                    self.notice(&compaction.notice(true))?;
                }
                if report.truncated && !in_goal_mode {
                    self.notice(&format!(
                        "The reply stopped at the output limit ({} tokens). Send \"continue\" to get the rest, or raise max_output_tokens in the profile.",
                        current.effective_max_output_tokens()
                    ))?;
                }
                Ok(Ok(()))
            }
            Err(error) => {
                let outcome = (error.code.to_owned(), error.message.clone());
                if !in_goal_mode {
                    if error.code == "cancelled" {
                        self.notice("Generation cancelled.")?;
                    } else {
                        crate::logging::error(
                            "turn",
                            &format!("code={} {}", error.code, error.message),
                        );
                        self.notice(&failure_text(&error, !self.is_screen()))?;
                    }
                    if let Some(compaction) = session.take_compaction() {
                        self.notice(&compaction.notice(true))?;
                    }
                    if tools_started {
                        self.notice("Progress kept: A tool already ran during this turn, so its results are saved in the conversation and the model can continue from here.")?;
                    }
                    let hint = match self {
                        Self::Plain { tty, .. } if !*tty || !linear_key_input() => {
                            "Enter a revised message, or /send to retry the failed message."
                        }
                        _ => "Press Up in an empty input to bring the message back.",
                    };
                    self.notice(hint)?;
                } else {
                    crate::logging::warn(
                        "goal",
                        &format!("iteration error code={} {}", error.code, error.message),
                    );
                    let _ = session.take_compaction();
                }
                Ok(Err(outcome))
            }
        }
    }
}

fn valid_alias(value: &str) -> bool {
    !value.is_empty()
        && !value
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
}

fn linear_key_input() -> bool {
    io::stderr().is_terminal() && std::env::var_os("TERM").is_none_or(|term| term != "dumb")
}

fn read_line(input: &mut dyn BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    loop {
        match input.read_line(&mut line) {
            Ok(0) if line.is_empty() => return Ok(None),
            Ok(_) => {
                line.truncate(line.trim_end_matches(['\r', '\n']).len());
                return Ok(Some(line));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn help_groups_cover_every_command_exactly_once() {
        let defined: BTreeSet<&str> = COMMANDS.iter().map(|(cmd, _)| *cmd).collect();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, names) in HELP_GROUPS {
            for name in *names {
                assert!(
                    defined.contains(name),
                    "HELP_GROUPS references unknown command {name}"
                );
                *counts.entry(name).or_default() += 1;
            }
        }
        for cmd in &defined {
            assert_eq!(
                counts.get(cmd).copied().unwrap_or(0),
                1,
                "command {cmd} must appear in HELP_GROUPS exactly once"
            );
        }
        let rendered = help_text();
        for cmd in &defined {
            assert!(rendered.contains(cmd), "help_text() missing command {cmd}");
        }
        assert!(rendered.contains("Essentials:"));
        assert!(rendered.contains("Coding & Docs:"));
        assert!(rendered.contains("More:"));
        assert!(rendered.contains("live modal"));
    }
}
