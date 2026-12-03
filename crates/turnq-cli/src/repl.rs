mod agents;
mod checkpoints;
mod controls;
use crate::config::{Config, ConnectionGroup, Profile, ProviderKind, StatuslineConfig};
use crate::events::{terminal_text, OutputMode, TurnOutput};
use crate::extensions::{self, Actions, Presentation};
use crate::provider::Backend;
use crate::session::{Selection, Session, WorkMode};
use crate::setup;
use crate::skills::{self, Skill};
use crate::terminal::{self, Chat, ChatInput, Choice, Header, Role, SavedMessage};
use crate::{adapter_scale, cancel_token, select_adapter, CliError};
use std::collections::BTreeMap;
use std::io::{self, BufRead, IsTerminal, StderrLock, StdinLock, StdoutLock, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const COMMANDS: &[(&str, &str)] = &[
    (
        "/mode",
        "Show the work mode or switch with /mode plan|build|managed [PROMPT]",
    ),
    ("/tasks", "View or edit the conversation checklist"),
    (
        "/vault",
        "Manage private references for the current profile",
    ),
    ("/agent", "Launch subagents and inspect their work"),
    ("/compact", "Compact earlier conversation into a summary"),
    ("/help", "Show commands and keyboard shortcuts"),
    ("/status", "Show the current connection and context"),
    ("/update", "Check if a newer TurnQ CLI release is available"),
    (
        "/statusline",
        "Choose the footer mode and statusline fields",
    ),
    (
        "/reasoning",
        "View or hide provider reasoning for a response",
    ),
    ("/model", "Choose a model at the current destination"),
    ("/provider", "Choose a local or cloud profile"),
    (
        "/engine",
        "Show or stop the persistent local llama-server daemon",
    ),
    (
        "/adapter",
        "Choose automatic routing, a specific LoRA, or base weights",
    ),
    ("/tools", "List tools available to the model"),
    ("/mcp", "Show MCP servers and their allowed tools"),
    ("/skills", "List skills enabled for this profile"),
    ("/skill", "Use a skill for the next turn"),
    (
        "/save",
        "Save the current session in this working directory",
    ),
    (
        "/resume",
        "Restore a session saved in this working directory",
    ),
    ("/new", "Start an empty conversation on the current profile"),
    (
        "/clear",
        "Clear the transcript view and keep the model context",
    ),
    ("/exit", "Close this session"),
];

pub(crate) fn is_builtin_command(name: &str) -> bool {
    COMMANDS
        .iter()
        .any(|(command, _)| command.strip_prefix('/') == Some(name))
}

pub(crate) enum Start<'a> {
    Chat(WorkMode),
    Resume(Option<&'a str>),
}

pub(crate) fn run(
    config: Config,
    explicit_profile: Option<&str>,
    start: Start<'_>,
) -> Result<(), CliError> {
    let mut config = Arc::new(config);
    let name = config
        .initial_profile(explicit_profile)
        .map_err(CliError::usage)?;
    let mut current = Selection::new(&config, name).map_err(CliError::usage)?;
    let mut session = Session::chat(config.path());
    session.agent_config = Some(Arc::clone(&config));
    let mut console = Console::open(&current, &session, config.statusline.clone())?;
    match start {
        Start::Chat(mode) => {
            session
                .enter_mode(mode, current.profile)
                .map_err(CliError::usage)?;
            console.update(&current, &session);
            if current.profile.remote()
                && explicit_profile.is_none()
                && !confirm_start(&current, &mut console)?
            {
                return Ok(());
            }
        }
        Start::Resume(name) => {
            match checkpoints::resume(
                &config,
                &mut current,
                &mut session,
                &mut console,
                name,
                explicit_profile.is_none(),
            )? {
                checkpoints::ResumeOutcome::Resumed => {}
                checkpoints::ResumeOutcome::Cancelled => return Ok(()),
                checkpoints::ResumeOutcome::Unavailable(message) => {
                    return Err(CliError::usage(message))
                }
            }
        }
    }
    let cancel = cancel_token()?;
    let mut catalog = Catalog::load(&current, &session, &mut console, &cancel)?;
    console.palette(&config, &current, &catalog);
    console.set_prewarm(
        session
            .provider
            .prewarm_async(&current.backend, &current.profile.model),
    );
    if let Some(notice) = crate::update::startup_update_notice() {
        console.notice(&notice)?;
    }
    loop {
        cancel.store(false, Ordering::Relaxed);
        let Some(input) = console.read(&mut session.agent_jobs)? else {
            return Ok(());
        };
        let line = input.text.as_str();
        if line.trim().is_empty() {
            continue;
        }
        cancel.store(false, Ordering::Relaxed);
        if let Some(command) = line.strip_prefix('/') {
            match handle_command(
                command,
                &input,
                &config,
                &mut current,
                &mut session,
                &mut console,
                &catalog,
                &cancel,
            )? {
                CommandResult::Exit => return Ok(()),
                CommandResult::ProfileChanged => {
                    catalog = Catalog::load(&current, &session, &mut console, &cancel)?;
                    console.palette(&config, &current, &catalog);
                    console.set_prewarm(
                        session
                            .provider
                            .prewarm_async(&current.backend, &current.profile.model),
                    );
                }
                CommandResult::Setup(group) => {
                    let Some((updated, added)) =
                        console.add_provider(config.path().to_path_buf(), group)?
                    else {
                        continue;
                    };
                    let candidate = prepare_profile(&updated, &added, session.mode);
                    let (name, adapter, manual) = match candidate {
                        Ok((next, policy)) => {
                            let transfer = if next.profile.remote()
                                && !next.profile.same_destination(current.profile)
                            {
                                confirm_switch(&next, &session, &mut console)?
                            } else {
                                Some(false)
                            };
                            if let Some(new_session) = transfer {
                                apply_profile_policy(
                                    &mut session,
                                    &mut console,
                                    new_session,
                                    policy,
                                )?;
                                console.clear_panels();
                                session.clear_applied_adapter();
                                session.provider.stop();
                                (added, None, false)
                            } else {
                                (
                                    current.name.to_owned(),
                                    current.adapter.take(),
                                    current.manual_adapter,
                                )
                            }
                        }
                        Err(error) => {
                            console.notice(&error)?;
                            (
                                current.name.to_owned(),
                                current.adapter.take(),
                                current.manual_adapter,
                            )
                        }
                    };
                    let changed = name != current.name;
                    drop(current);
                    config = Arc::new(updated);
                    session.agent_config = Some(Arc::clone(&config));
                    let profile = config
                        .profiles
                        .get_key_value(&name)
                        .map(|(name, _)| name.as_str())
                        .ok_or_else(|| {
                            CliError::usage(format!(
                                "Profile {name:?} is missing from the updated configuration."
                            ))
                        })?;
                    current = Selection::new(&config, profile).map_err(CliError::usage)?;
                    current.adapter = adapter;
                    current.manual_adapter = manual;
                    console.set_statusline(config.statusline.clone());
                    console.update(&current, &session);
                    if changed {
                        console.notice(&status(&current, &mut session))?;
                        catalog = Catalog::load(&current, &session, &mut console, &cancel)?;
                    }
                    console.palette(&config, &current, &catalog);
                }
                CommandResult::Continue => {}
            }
        } else {
            console.generate(&mut session, &current, line, &input, None, &cancel)?;
        }
    }
}

struct Catalog {
    skills: BTreeMap<String, Skill>,
    actions: Actions,
}

impl Catalog {
    fn load(
        current: &Selection<'_>,
        session: &Session,
        console: &mut Console,
        cancel: &AtomicBool,
    ) -> io::Result<Self> {
        let profile = session
            .project(current.profile)
            .map_err(|e| io::Error::other(e.message))?;
        let mut skills = match skills::inventory(&profile) {
            Ok(skills) => skills,
            Err(error) => {
                console.notice(&error)?;
                BTreeMap::new()
            }
        };
        if let Some(policy) = &session.policy {
            skills.retain(|name, _| policy.permits_skill(name));
        }
        let actions = if profile.extensions.iter().any(|extension| extension.actions) {
            match console.task(cancel, || extensions::actions(&profile, Some(cancel)))? {
                Ok(actions) => actions,
                Err(error) => {
                    console.notice(&error)?;
                    Actions::default()
                }
            }
        } else {
            Actions::default()
        };
        Ok(Self { skills, actions })
    }
}

#[derive(Clone, Copy)]
enum CommandResult {
    Continue,
    ProfileChanged,
    Setup(ConnectionGroup),
    Exit,
}

#[allow(clippy::too_many_arguments)]
fn handle_command<'a>(
    command: &str,
    input: &ChatInput,
    config: &'a Config,
    current: &mut Selection<'a>,
    session: &mut Session,
    console: &mut Console,
    catalog: &Catalog,
    cancel: &AtomicBool,
) -> io::Result<CommandResult> {
    let (name, arguments) = split_argument(command);
    let words: Vec<_> = arguments.split_whitespace().collect();
    if !input.images.is_empty() && !matches!(name, "skill" | "mode") {
        console.notice("Paste images into a chat message, /skill prompt or /mode prompt.")?;
        return Ok(CommandResult::Continue);
    }
    match (name, words.as_slice()) {
        ("mode", []) => console.notice(&format!(
            "Mode: {}\nUse /mode plan|build|managed [PROMPT].",
            session.mode.label()
        ))?,
        ("mode", _) => {
            let (target, prompt) = split_argument(arguments);
            let result =
                WorkMode::parse(target).and_then(|mode| session.enter_mode(mode, current.profile));
            if let Err(error) = result {
                if !console.tty() {
                    return Err(io::Error::other(error));
                }
                console.notice(&format!("{error} Current mode: {}.", session.mode.label()))?;
                return Ok(CommandResult::Continue);
            }
            console.update(current, session);
            console.notice(&format!("Mode: {}", session.mode.label()))?;
            if !prompt.is_empty() {
                console.generate(session, current, prompt, input, None, cancel)?;
            }
            return Ok(CommandResult::ProfileChanged);
        }
        ("tasks", _) => controls::tasks(arguments, current, session, console, cancel)?,
        ("vault", _) => controls::vault(&words, current, session, console, cancel)?,
        ("agent", _) => agents::command(arguments, current, session, console, cancel)?,
        ("engine", []) | ("engine", ["status"]) => {
            let st = crate::provider::daemon::status();
            console.notice(crate::provider::daemon::render_status(&st).trim_end())?;
        }
        ("engine", ["stop"]) => {
            session.provider.stop();
            match crate::provider::daemon::stop() {
                Ok(res) => console.notice(&res.message)?,
                Err(err) => console.notice(&err)?,
            }
        }
        ("engine", _) => {
            console.notice("Use /engine [status|stop].")?;
        }
        ("exit", []) => return Ok(CommandResult::Exit),
        ("save", [] | [_]) => checkpoints::save(
            current,
            session,
            console,
            words.first().copied().unwrap_or("latest"),
        )?,
        ("resume", [] | [_]) => {
            match checkpoints::resume(
                config,
                current,
                session,
                console,
                words.first().copied(),
                false,
            )? {
                checkpoints::ResumeOutcome::Resumed => return Ok(CommandResult::ProfileChanged),
                checkpoints::ResumeOutcome::Cancelled => console.notice("Resume cancelled.")?,
                checkpoints::ResumeOutcome::Unavailable(message) => console.notice(&message)?,
            }
        }
        ("new", []) => {
            let policy = session.policy.clone();
            session.clear_history();
            if let Some(policy) = policy {
                session.mode = WorkMode::Managed;
                session.policy = Some(policy);
            }
            session.clear_applied_adapter();
            console.clear()?;
            console.update(current, session);
            console.notice("New conversation started on the current profile.")?;
        }
        ("clear", []) => {
            console.clear_view()?;
            console.notice("Conversation context kept. Use /new for an empty conversation.")?;
        }
        ("compact", []) => {
            let result = console.task(cancel, || session.compact(current, cancel))?;
            console.update(current, session);
            match result {
                Ok(notice) => console.notice(&notice)?,
                Err(error) => console.notice(&format!("{} ({})", error.message, error.code))?,
            }
        }
        ("help", []) => {
            let commands = COMMANDS
                .iter()
                .map(|(command, description)| format!("{command}  {description}"))
                .collect::<Vec<_>>()
                .join("\n");
            console.notice(&format!("{commands}\n\n/ or Ctrl+P opens the palette. Tab completes a command.\nAlt+Enter inserts a newline. Ctrl+C cancels generation.\nCtrl+R opens provider reasoning. Ctrl+F focuses a plugin panel.\nPage Up and Page Down scroll.\nThe context meter estimates use against the profile's token budget."))?;
        }
        ("status", []) => console.notice(&status(current, session))?,
        ("update", []) => console.notice(&crate::update::check_for_repl())?,
        ("statusline", args) => set_statusline(config, console, args, split_argument(arguments).1)?,
        ("reasoning", []) => console.reasoning()?,
        ("model", []) => {
            let profiles: Vec<_> = config
                .profiles
                .iter()
                .filter(|(_, profile)| current.profile.same_destination(profile))
                .collect();
            let choices: Vec<_> = profiles
                .iter()
                .map(|(name, profile)| Choice::new(&profile.model, name.as_str()))
                .collect();
            let initial = current_index(current, &profiles);
            if let Some(index) = console.select("Model", &choices, initial)? {
                if switch_profile(config, profiles[index].0, current, session, console, false)? {
                    return Ok(CommandResult::ProfileChanged);
                }
            }
        }
        ("model", [model]) => {
            if *model == current.profile.model {
                console.notice(&format!("Model {model} is already active."))?;
            } else {
                let mut candidates = config.profiles.iter().filter(|(_, profile)| {
                    profile.model == *model && current.profile.same_destination(profile)
                });
                match (candidates.next(), candidates.next()) {
                    (Some((name, _)), None) => {
                        if switch_profile(config, name, current, session, console, false)? { return Ok(CommandResult::ProfileChanged); }
                    }
                    (Some(_), Some(_)) => console.notice("Several profiles use that model. Select the profile with /provider.")?,
                    _ => console.notice("No matching model at this destination. Use /model to list available models.")?,
                }
            }
        }
        ("provider", []) => {
            let (choices, targets) = provider_choices(config);
            let initial = targets.iter().position(|target| matches!(target, ProviderTarget::Existing(name) if *name == current.name)).unwrap_or(0);
            if let Some(index) = console.select("Provider profile", &choices, initial)? {
                match targets[index] {
                    ProviderTarget::Existing(name) => {
                        if switch_profile(config, name, current, session, console, false)? {
                            return Ok(CommandResult::ProfileChanged);
                        }
                    }
                    ProviderTarget::Add(group) => return Ok(CommandResult::Setup(group)),
                }
            }
        }
        ("provider", ["add", group @ ("local" | "cloud")]) => {
            if console.tty() {
                return Ok(CommandResult::Setup(if *group == "local" {
                    ConnectionGroup::Local
                } else {
                    ConnectionGroup::Cloud
                }));
            }
            console.notice("Adding a provider requires an interactive terminal. Use turnq setup or edit the configuration file.")?;
        }
        ("provider", [requested] | [requested, "new"]) => {
            if let Some((profile, _)) = config.profiles.get_key_value(*requested) {
                if switch_profile(config, profile, current, session, console, words.len() == 2)? {
                    return Ok(CommandResult::ProfileChanged);
                }
            } else {
                console.notice(&format!(
                    "Unknown profile {requested:?}. Use /provider to list profiles."
                ))?;
            }
        }
        ("adapter", []) => {
            let mut choices = Vec::new();
            if current.profile.lora_routing.is_some() {
                choices.push(Choice::new("auto", "Follow this profile's routing rules"));
            }
            choices.push(Choice::new("off", "Pin base model weights"));
            choices.extend(
                current
                    .profile
                    .adapters
                    .iter()
                    .map(|name| Choice::new(name, "Pin this GGUF LoRA")),
            );
            let active = if current.profile.lora_routing.is_some() && !current.manual_adapter {
                "auto"
            } else {
                current
                    .adapter
                    .as_ref()
                    .map_or("off", |adapter| &adapter.alias)
            };
            let selected = choices
                .iter()
                .position(|choice| choice.label() == active)
                .unwrap_or(0);
            if let Some(index) = console.select("LoRA adapter", &choices, selected)? {
                if index != selected {
                    set_adapter(current, session, choices[index].label(), None, console)?;
                }
            }
        }
        ("adapter", [name] | [name, _]) => {
            set_adapter(current, session, name, words.get(1).copied(), console)?
        }
        ("tools", []) => {
            let can_prompt = console.can_prompt();
            match console.task(cancel, || {
                session
                    .discover_tools(current.profile, can_prompt, Some(cancel))
                    .map(|tools| {
                        tools
                            .into_iter()
                            .map(|(name, tool)| (name, tool.plugin_id().to_owned()))
                            .collect::<BTreeMap<_, _>>()
                    })
            })? {
                Ok(tools) if tools.is_empty() => {
                    console.notice("No tools are available to the model in this profile.")?
                }
                Ok(tools) => {
                    let tools = tools
                        .iter()
                        .map(|(name, plugin)| format!("{name}  {plugin}"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    console.notice(&format!("Tools available to the model\n{tools}"))?;
                }
                Err(error) => console.notice(&format!("{} ({})", error.message, error.code))?,
            }
        }
        ("mcp", []) => {
            let profile = match session.project(current.profile) {
                Ok(profile) => profile,
                Err(error) => {
                    console.notice(&error.message)?;
                    return Ok(CommandResult::Continue);
                }
            };
            if session.mode == WorkMode::Plan {
                console.notice("MCP tools are disabled in Plan mode.")?;
            } else if profile.mcp.is_empty() {
                console.notice("No MCP servers are configured for this profile.")?;
            } else {
                let mut lines = vec!["MCP servers in this profile".to_owned()];
                if !profile.tools {
                    lines.push(
                        "Set tools = true in the profile to offer these tools to the model.".into(),
                    );
                }
                for (name, server) in &profile.mcp {
                    lines.push(name.to_owned());
                    for (tool, original) in server.allowed_tools() {
                        lines.push(format!("  {tool} → {original}"));
                    }
                }
                console.notice(&lines.join("\n"))?;
            }
        }
        ("skills", []) => {
            if catalog.skills.is_empty() {
                console.notice("No skills are enabled for this profile.")?;
            } else {
                let skills = catalog
                    .skills
                    .iter()
                    .map(|(name, skill)| format!("{name}  {}", skill.description))
                    .collect::<Vec<_>>()
                    .join("\n");
                console.notice(&format!(
                    "Skills in this profile\n{skills}\nUse /skill NAME PROMPT to apply one."
                ))?;
            }
        }
        ("skill", _) => {
            let (skill, prompt) = split_argument(arguments);
            if skill.is_empty() {
                console
                    .notice("Use /skill NAME PROMPT. /skills lists the skills in this profile.")?;
            } else if prompt.trim().is_empty() {
                console.prefill(&format!("/skill {skill} "));
                console.notice(&format!("Enter a message for skill {skill:?}."))?;
            } else {
                console.generate(session, current, prompt, input, Some(skill), cancel)?;
            }
        }
        _ if catalog.actions.iter().any(|(action, _)| action == name) => {
            match console.task(cancel, || catalog.actions.invoke(name, arguments, cancel))? {
                Ok(Some(mut presentation)) => {
                    presentation.refresh(&header(current, session, None));
                    console.present(presentation)?;
                }
                Ok(None) => console.notice(
                    "Unrecognized command or arguments. Open the palette with / or use /help.",
                )?,
                Err(error) => console.notice(&error)?,
            }
        }
        _ => console
            .notice("Unrecognized command or arguments. Open the palette with / or use /help.")?,
    }
    Ok(CommandResult::Continue)
}

#[derive(Clone, Copy)]
enum ProviderTarget<'a> {
    Existing(&'a str),
    Add(ConnectionGroup),
}

fn provider_choices(config: &Config) -> (Vec<Choice>, Vec<ProviderTarget<'_>>) {
    let mut choices = Vec::new();
    let mut targets = Vec::new();
    for group in [
        ConnectionGroup::Local,
        ConnectionGroup::Cloud,
        ConnectionGroup::Other,
    ] {
        for (name, profile) in &config.profiles {
            if profile.connection_group() == group {
                choices.push(
                    Choice::new(
                        name,
                        format!("{} · {}", profile.provider.label(), profile.destination()),
                    )
                    .grouped(group.label()),
                );
                targets.push(ProviderTarget::Existing(name));
            }
        }
        let add = match group {
            ConnectionGroup::Local => {
                Some(("Add local provider…", "Managed GGUF, Ollama or LM Studio"))
            }
            ConnectionGroup::Cloud => Some((
                "Add cloud provider…",
                "Claude Code, Codex, OpenAI or Claude API",
            )),
            ConnectionGroup::Other => None,
        };
        if let Some((label, detail)) = add {
            choices.push(Choice::new(label, detail).grouped(group.label()));
            targets.push(ProviderTarget::Add(group));
        }
    }
    (choices, targets)
}

const STATUS_FIELDS: &[(&str, &str, fn(&mut StatuslineConfig) -> &mut bool)] = &[
    ("model", "Model", |settings| &mut settings.model),
    ("provider", "Provider", |settings| &mut settings.provider),
    ("adapter", "Adapter", |settings| &mut settings.adapter),
    ("context", "Context", |settings| &mut settings.context),
    ("duration", "Duration", |settings| &mut settings.duration),
];

enum FooterChange {
    Mode(bool),
    Field(usize, Option<bool>),
    Custom(crate::statusline::Edit),
}

fn set_statusline(
    config: &Config,
    console: &mut Console,
    args: &[&str],
    template: &str,
) -> io::Result<()> {
    use crate::statusline::{Edit, Operation};
    let mut settings = console.statusline();
    let change = match args {
        [] => {
            let mut choices = vec![
                Choice::new(
                    if settings.enabled {
                        "Keybindings"
                    } else {
                        "Keybindings [Active]"
                    },
                    "Show composer shortcuts",
                )
                .grouped("Footer mode"),
                Choice::new(
                    if settings.enabled {
                        "Statusline [Active]"
                    } else {
                        "Statusline"
                    },
                    "Show selected fields",
                )
                .grouped("Footer mode"),
            ];
            choices.extend(STATUS_FIELDS.iter().map(|(_, label, access)| {
                let active = *access(&mut settings);
                Choice::new(
                    format!("{label}  [{}]", if active { "On" } else { "Off" }),
                    if active {
                        "Hide this field"
                    } else {
                        "Show this field"
                    },
                )
                .grouped("Statusline fields")
            }));
            choices.extend(
                settings
                    .segments
                    .iter()
                    .map(|s| Choice::new(s, "Remove this custom field").grouped("Custom segments")),
            );
            choices.push(
                Choice::new(
                    "Add custom segment",
                    "Enter text with variables such as {branch} or {pr}",
                )
                .grouped("Custom segments"),
            );
            let Some(index) =
                console.select("Footer display", &choices, usize::from(settings.enabled))?
            else {
                return Ok(());
            };
            match index {
                0 => FooterChange::Mode(false),
                1 => FooterChange::Mode(true),
                index if index < 2 + STATUS_FIELDS.len() => FooterChange::Field(index - 2, None),
                index => {
                    let Some(segment) = settings.segments.get(index - 2 - STATUS_FIELDS.len())
                    else {
                        console.prefill("/statusline add ");
                        return Ok(());
                    };
                    FooterChange::Custom(Edit::segment(Operation::Remove, segment))
                }
            }
        }
        ["add", ..] => FooterChange::Custom(Edit::segment(Operation::Add, template)),
        ["remove", ..] => FooterChange::Custom(Edit::segment(Operation::Remove, template)),
        ["set", ..] => FooterChange::Custom(Edit::segment(Operation::Set, template)),
        ["on"] => FooterChange::Mode(true),
        ["off"] => FooterChange::Mode(false),
        [name] | [name, _] => {
            let Some(index) = STATUS_FIELDS.iter().position(|(field, _, _)| field == name) else {
                return console.notice("Use /statusline on or off, or choose model, provider, adapter, context, or duration.");
            };
            let enabled = match args.get(1) {
                None | Some(&"toggle") => None,
                Some(&"on") => Some(true),
                Some(&"off") => Some(false),
                _ => return console.notice("Use /statusline FIELD on, off, or toggle."),
            };
            FooterChange::Field(index, enabled)
        }
        _ => {
            return console.notice(
                "Use /statusline on, off, FIELD [on|off|toggle], or add/remove/set TEMPLATE.",
            )
        }
    };
    let updated = config.update_statusline(|mut settings| {
        let notice = match change {
            FooterChange::Custom(edit) => {
                edit.apply(&mut settings)?;
                "Updated the statusline.".to_owned()
            }
            FooterChange::Mode(true) if !settings.has_fields() => {
                return Err("Enable a statusline field first. Showing keybindings.".into());
            }
            FooterChange::Mode(enabled) => {
                settings.enabled = enabled;
                format!(
                    "Footer: {}.",
                    if enabled { "statusline" } else { "keybindings" }
                )
            }
            FooterChange::Field(index, enabled) => {
                let (_, label, access) = STATUS_FIELDS[index];
                let field = access(&mut settings);
                *field = enabled.unwrap_or(!*field);
                let active = *field;
                let mut notice =
                    format!("Statusline {label}: {}.", if active { "on" } else { "off" });
                if active {
                    if !settings.enabled {
                        notice.push_str(" Footer: statusline.");
                    }
                    settings.enabled = true;
                } else if !settings.has_fields() {
                    settings.enabled = false;
                    notice.push_str(" No statusline fields remain. Showing keybindings.");
                }
                notice
            }
        };
        Ok((settings, notice))
    });
    match updated {
        Ok((settings, notice)) => {
            console.set_statusline(settings);
            console.notice(&notice)
        }
        Err(error) => console.notice(&error),
    }
}

fn split_argument(text: &str) -> (&str, &str) {
    text.split_once(char::is_whitespace)
        .map_or((text, ""), |(word, tail)| (word, tail.trim_start()))
}

fn current_index(
    selection: &Selection<'_>,
    profiles: &[(&String, &crate::config::Profile)],
) -> usize {
    profiles
        .iter()
        .position(|(name, _)| *name == selection.name)
        .unwrap_or(0)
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
            current.manual_adapter = true;
            session.clear_applied_adapter();
            console.update(current, session);
            console.notice(&format!("Selected adapter {name} at scale {scale}."))
        }
        Err(error) => console.notice(&error),
    }
}

fn confirm_start(current: &Selection<'_>, console: &mut Console) -> Result<bool, CliError> {
    if !console.tty() {
        return Err(CliError::usage(
            "Specify --profile NAME explicitly to start a remote session with piped input.",
        ));
    }
    let destination = format!(
        "{} · {} · model {}",
        current.name,
        current.profile.destination(),
        current.profile.model
    );
    match console {
        Console::Screen(chat) => {
            let options = [
                Choice::new("Start session", "Send new messages to this destination"),
                Choice::new("Cancel", "Exit without sending a request"),
            ];
            Ok(
                chat.select_with_note("Confirm destination", Some(&destination), &options, 1)?
                    == Some(0),
            )
        }
        Console::Plain { input, ui, .. } => {
            writeln!(
                ui,
                "Use {}? Type yes to continue.",
                terminal_text(&destination)
            )?;
            Ok(read_line(input)?.as_deref().map(str::trim) == Some("yes"))
        }
    }
}

fn prepare_profile<'a>(
    config: &'a Config,
    name: &'a str,
    mode: WorkMode,
) -> Result<(Selection<'a>, Option<Arc<crate::managed_policy::Policy>>), String> {
    let next = Selection::new(config, name)?;
    let policy = mode
        .load_policy(next.profile)
        .map_err(|error| format!("Cannot switch to profile {name:?}. {error}"))?;
    Ok((next, policy))
}

fn apply_profile_policy(
    session: &mut Session,
    console: &mut Console,
    new_session: bool,
    policy: Option<Arc<crate::managed_policy::Policy>>,
) -> io::Result<()> {
    if new_session {
        session.clear_history();
        console.clear_for_profile_change()?;
    }
    if let Some(policy) = policy {
        session.mode = WorkMode::Managed;
        session.policy = Some(policy);
    }
    Ok(())
}

fn switch_profile<'a>(
    config: &'a Config,
    name: &'a str,
    current: &mut Selection<'a>,
    session: &mut Session,
    console: &mut Console,
    clear: bool,
) -> io::Result<bool> {
    if name == current.name && !clear {
        console.notice(&format!("Profile {name:?} is already active."))?;
        return Ok(false);
    }
    let (mut next, policy) = match prepare_profile(config, name, session.mode) {
        Ok(prepared) => prepared,
        Err(error) => {
            console.notice(&error)?;
            return Ok(false);
        }
    };
    let new_session = if clear {
        true
    } else if next.profile.remote() && !next.profile.same_destination(current.profile) {
        let Some(new_session) = confirm_switch(&next, session, console)? else {
            return Ok(false);
        };
        new_session
    } else {
        false
    };
    apply_profile_policy(session, console, new_session, policy)?;
    session.clear_applied_adapter();
    if next.name == current.name {
        next.adapter = current.adapter.take();
        next.manual_adapter = current.manual_adapter;
    } else if next.backend != current.backend || next.profile.model != current.profile.model {
        session.provider.stop();
    }
    *current = next;
    console.clear_panels();
    console.update(current, session);
    console.notice(&status(current, session))?;
    Ok(true)
}

fn confirm_switch(
    next: &Selection<'_>,
    session: &Session,
    console: &mut Console,
) -> io::Result<Option<bool>> {
    if !console.tty() {
        console.notice(&format!("Use /provider {} new to switch with an empty history. Carrying history requires a terminal confirmation.", next.name))?;
        return Ok(None);
    }
    let destination = format!(
        "{} · {} · model {}",
        next.name,
        next.profile.destination(),
        next.profile.model
    );
    let history = session.history_count();
    let response = match console {
        Console::Screen(chat) => {
            let mut choices = vec![Choice::new("New session", "Send only new messages")];
            if history > 0 {
                choices.push(Choice::new(
                    format!("Carry {history} messages"),
                    "Send history with the next turn",
                ));
            }
            choices.push(Choice::new("Cancel", "Stay in the current profile"));
            match chat.select_with_note(
                "Switch destination",
                Some(&destination),
                &choices,
                choices.len() - 1,
            )? {
                Some(0) => Some(true),
                Some(1) if history > 0 => Some(false),
                _ => None,
            }
        }
        Console::Plain { input, ui, .. } => {
            writeln!(ui, "Switch to {}?", terminal_text(&destination))?;
            writeln!(ui, "Type new for an empty session, carry to send up to {history} history messages with the next turn, or cancel.")?;
            ui.flush()?;
            match read_line(input)?.as_deref().map(str::trim) {
                Some("new") => Some(true),
                Some("carry") => Some(false),
                _ => None,
            }
        }
    };
    if response.is_none() {
        console.notice("Profile switch cancelled.")?;
    }
    Ok(response)
}

fn status(current: &Selection<'_>, session: &mut Session) -> String {
    let profile = current.profile;
    let place = location(profile);
    let engine = match &current.backend {
        Backend::Llama { .. } if session.provider.is_ready() => " · running",
        Backend::Llama { .. } => " · starts with the first turn",
        _ => "",
    };
    let context = session.context_usage(current, None);
    let estimate = if context.is_estimate {
        " (estimated)"
    } else {
        ""
    };
    format!("{place} · {} ({})\n  Model   {}\n  Source  {}{engine}\n  LoRA    {}\n  Context {}/{} tokens{estimate} · {} history messages", current.name, profile.provider.label(), profile.model, profile.destination(), adapter(current, session), context.used, context.limit, session.history_count())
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
        session.applied_adapter().map_or_else(
            || "auto".to_owned(),
            |decision| format!("auto · {}", label(decision.adapter.as_ref())),
        )
    } else {
        label(current.adapter.as_ref())
    }
}

fn location(profile: &Profile) -> &'static str {
    match profile.provider {
        ProviderKind::Demo => "Offline demo",
        ProviderKind::Plugin => "Plugin",
        _ => profile.connection_group().label(),
    }
}

fn header(current: &Selection<'_>, session: &Session, draft: Option<&str>) -> Header {
    let identity = location(current.profile);
    Header {
        identity: format!("{identity} · {}", current.name),
        model: current.profile.model.clone(),
        provider: current.profile.provider.label().to_owned(),
        adapter: adapter(current, session),
        context: session.context_usage(current, draft),
        usage: session.last_usage,
    }
}

enum Console {
    Screen(Box<Chat>),
    Plain {
        tty: bool,
        input: StdinLock<'static>,
        out: StdoutLock<'static>,
        ui: StderrLock<'static>,
        failed_input: Option<ChatInput>,
        statusline: StatuslineConfig,
        transcript: std::collections::VecDeque<SavedMessage>,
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

    fn open(
        current: &Selection<'_>,
        session: &Session,
        statusline: StatuslineConfig,
    ) -> io::Result<Self> {
        if terminal::enabled() {
            return Ok(Self::Screen(Box::new(Chat::open(
                header(current, session, None),
                statusline,
            )?)));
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
            transcript: Default::default(),
            statusline,
        })
    }

    fn can_prompt(&self) -> bool {
        self.tty() && linear_key_input()
    }

    fn tty(&self) -> bool {
        match self {
            Self::Screen(_) => true,
            Self::Plain { tty, .. } => *tty,
        }
    }

    fn read(&mut self, jobs: &mut crate::agent_jobs::AgentJobs) -> io::Result<Option<ChatInput>> {
        for notice in jobs.take_notices() {
            self.notice(&notice)?;
        }
        match self {
            Self::Screen(chat) => chat.read(jobs),
            Self::Plain {
                tty,
                input,
                ui,
                failed_input,
                ..
            } => {
                if let Some(failed) = failed_input.as_ref() {
                    if *tty && linear_key_input() {
                        return terminal::recovery_line::read(failed, ui);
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
                Ok(Some(line.into()))
            }
        }
    }

    fn update(&mut self, current: &Selection<'_>, session: &Session) {
        if let Self::Screen(chat) = self {
            chat.header(header(current, session, None));
            chat.set_mode(session.mode);
            chat.set_tasklist(&session.tasklist);
        }
    }

    fn failed_input(&mut self) -> &mut Option<ChatInput> {
        match self {
            Self::Screen(chat) => &mut chat.failed_input,
            Self::Plain { failed_input, .. } => failed_input,
        }
    }

    fn clear_for_profile_change(&mut self) -> io::Result<()> {
        // The local recovery copy is only sent on explicit resubmission.
        let failed = self.failed_input().take();
        let cleared = self.clear();
        *self.failed_input() = failed;
        cleared
    }

    fn clear(&mut self) -> io::Result<()> {
        if let Self::Plain { failed_input, .. } = self {
            *failed_input = None;
        }
        if let Self::Screen(chat) = self {
            chat.clear();
            Ok(())
        } else {
            self.clear_view()
        }
    }

    fn clear_view(&mut self) -> io::Result<()> {
        if let Self::Plain { transcript, .. } = self {
            transcript.clear();
        }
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

    fn clear_panels(&mut self) {
        if let Self::Screen(chat) = self {
            chat.clear_panels();
        }
    }

    fn statusline(&self) -> StatuslineConfig {
        match self {
            Self::Screen(chat) => chat.statusline(),
            Self::Plain { statusline, .. } => statusline.clone(),
        }
    }

    fn set_statusline(&mut self, settings: StatuslineConfig) {
        match self {
            Self::Screen(chat) => chat.set_statusline(settings),
            Self::Plain { statusline, .. } => *statusline = settings,
        }
    }

    fn reasoning(&mut self) -> io::Result<()> {
        match self {
            Self::Screen(chat) => chat.toggle_reasoning(),
            _ => self.notice(
                "Use the terminal chat or JSONL output to view reasoning returned by the provider.",
            ),
        }
    }

    fn present(&mut self, presentation: Presentation) -> io::Result<()> {
        match self {
            Self::Screen(chat) => {
                chat.present(presentation);
                Ok(())
            }
            _ => self.notice(&presentation.plain_text()),
        }
    }

    fn add_provider(
        &mut self,
        path: PathBuf,
        group: ConnectionGroup,
    ) -> io::Result<Option<(Config, String)>> {
        if let Self::Screen(chat) = self {
            chat.suspend();
        }
        let setup = setup::run_group(path, group);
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

    fn prefill(&mut self, value: &str) {
        if let Self::Screen(chat) = self {
            chat.prefill(value);
        }
    }

    fn notice(&mut self, notice: &str) -> io::Result<()> {
        match self {
            Self::Screen(chat) => {
                chat.notice(notice);
                Ok(())
            }
            Self::Plain { ui, transcript, .. } => {
                checkpoints::push_message(transcript, SavedMessage::new(Role::Notice, notice));
                writeln!(ui, "{}", terminal_text(notice))
            }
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
                let mut group = None;
                for (index, choice) in choices.iter().enumerate() {
                    if let Some(name) = choice.group().filter(|name| Some(*name) != group) {
                        writeln!(ui, "{name}")?;
                    }
                    group = choice.group();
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

    fn palette(&mut self, config: &Config, current: &Selection<'_>, catalog: &Catalog) {
        let Self::Screen(chat) = self else {
            return;
        };
        let mut choices: Vec<_> = COMMANDS
            .iter()
            .map(|(command, hint)| {
                if *command == "/skill" {
                    Choice::new(*command, *hint).edit("/skill ")
                } else {
                    Choice::new(*command, *hint)
                }
            })
            .collect();
        choices.extend([
            Choice::new("/mode plan", "Plan a task and track the steps"),
            Choice::new(
                "/mode build",
                "Carry out a task with the profile’s configured tools",
            ),
            Choice::new(
                "/mode managed",
                "Work under the profile’s explicit allowlist",
            ),
        ]);
        if current.profile.subagents {
            for (syntax, hint) in [
                ("spawn ", "Delegate a task (optional --name and --profile)"),
                ("status ", "Show a subagent’s progress and output"),
                ("wait ", "Wait for a subagent’s result"),
                ("cancel ", "Stop a subagent"),
            ] {
                let cmd = format!("/agent {syntax}");
                choices.push(Choice::new(cmd.trim_end(), hint).edit(cmd));
            }
        }
        for (name, description) in catalog.actions.iter() {
            choices.push(Choice::new(format!("/{name}"), description));
        }
        for (name, skill) in &catalog.skills {
            choices.push(
                Choice::new(format!("/skill {name}"), &skill.description)
                    .edit(format!("/skill {name} ")),
            );
        }
        for (name, profile) in &config.profiles {
            if valid_alias(name) {
                choices.push(Choice::new(format!("/provider {name}"), &profile.model));
            }
            if current.profile.same_destination(profile) && valid_alias(&profile.model) {
                choices.push(Choice::new(format!("/model {}", profile.model), name));
            }
        }
        for group in ["local", "cloud"] {
            choices.push(Choice::new(
                format!("/provider add {group}"),
                "Open provider setup",
            ));
        }
        choices.push(Choice::new(
            "/statusline on",
            "Show the configured statusline",
        ));
        choices.push(Choice::new("/statusline off", "Show composer keybindings"));
        for (name, _, _) in STATUS_FIELDS {
            choices.push(Choice::new(
                format!("/statusline {name}"),
                "Toggle this statusline field",
            ));
        }
        if current.profile.lora_routing.is_some() {
            choices.push(Choice::new(
                "/adapter auto",
                "Follow this profile's LoRA routing rules",
            ));
        }
        choices.push(Choice::new("/adapter off", "Pin base model weights"));
        for name in &current.profile.adapters {
            choices.push(Choice::new(format!("/adapter {name}"), "GGUF LoRA"));
        }
        chat.set_palette(choices);
    }

    fn set_prewarm(&mut self, handle: Option<Arc<std::sync::Mutex<Option<String>>>>) {
        if let Self::Screen(chat) = self {
            chat.set_prewarm(handle);
        }
    }

    fn generate(
        &mut self,
        session: &mut Session,
        current: &Selection<'_>,
        prompt: &str,
        input: &ChatInput,
        skill: Option<&str>,
        cancel: &AtomicBool,
    ) -> io::Result<()> {
        let completed_before = !session.tasklist.is_empty() && !session.tasklist.is_active();
        let next_task_id = session.tasklist.next_id;
        let number = session.next_turn();
        let images = &input.images;
        let (result, tools_started) = match self {
            Self::Screen(chat) => {
                if let Some(skill) = skill {
                    chat.user(&format!("[Skill: {skill}]\n{prompt}"));
                } else {
                    chat.user(prompt);
                }
                let mut next = header(current, session, Some(prompt));
                next.context.used = next.context.used.saturating_add(
                    images
                        .len()
                        .saturating_mul(crate::images::ESTIMATED_IMAGE_TOKENS),
                );
                chat.header(next);
                let (elapsed, (result, started)) = chat.stream(number, cancel, |out| {
                    let result =
                        session.generate_with_images(current, prompt, images, skill, cancel, out);
                    (result, out.tools_started)
                })?;
                chat.finish_response(result.is_ok().then_some(elapsed));
                (result, started)
            }
            Self::Plain {
                out,
                tty,
                transcript,
                ..
            } => {
                let user = skill.map_or_else(
                    || prompt.to_owned(),
                    |skill| format!("[Skill: {skill}]\n{prompt}"),
                );
                checkpoints::push_message(transcript, SavedMessage::new(Role::User, &user));
                let mode = if io::stdout().is_terminal() {
                    OutputMode::Terminal
                } else {
                    OutputMode::Plain
                };
                let mut writer = TurnOutput::new(out, mode, number);
                let mut reply = SavedMessage::new(Role::Assistant, "");
                let mut observe = |kind: &str, data: &serde_json::Value| {
                    let text = data["text"].as_str().unwrap_or_default();
                    match kind {
                        "text.delta" => {
                            reply.append(text);
                            return writer.text(text);
                        }
                        "status.updated" => return Ok(()),
                        "reasoning.delta" => reply.append_reasoning(text, false),
                        "reasoning.summary" => reply.append_reasoning(text, true),
                        _ => {}
                    }
                    writer.event(kind, data.clone())
                };
                let start = std::time::Instant::now();
                let mut input_handler =
                    |request: &crate::interaction::Prompt| terminal::read_prompt(request);
                let mut turn = TurnOutput::observe(number, &mut observe);
                if *tty && linear_key_input() {
                    turn = turn.with_input(&mut input_handler);
                }
                let result =
                    session.generate_with_images(current, prompt, images, skill, cancel, &mut turn);
                if result.is_ok() || !reply.is_empty() {
                    reply.elapsed = result.is_ok().then(|| start.elapsed());
                    checkpoints::push_message(transcript, reply);
                }
                let started = writer.tools_started;
                out.write_all(b"\n")?;
                out.flush()?;
                (result, started)
            }
        };
        *self.failed_input() = result.as_ref().err().map(|_| input.clone());
        if let Some(settings) = session.updated_statusline.take() {
            self.set_statusline(settings);
        }
        self.update(current, session);
        if !completed_before || next_task_id != session.tasklist.next_id {
            if let Some(notice) = session.tasklist.completion_notice() {
                self.notice(&notice)?;
            }
        }
        match result {
            Ok(Some(report)) => self.notice(&report.notice(true))?,
            Ok(None) => {}
            Err(error) => {
                if error.code == "cancelled" {
                    self.notice("Generation cancelled.")?;
                } else {
                    self.notice(&format!("{} ({})", error.message, error.code))?;
                }
                if tools_started {
                    self.notice("A tool already started during this turn. Sending the message again can repeat its actions.")?;
                }
                let hint = match self {
                    Self::Plain { tty, .. } if !*tty || !linear_key_input() => {
                        "Enter a revised message, or /send to retry the failed message."
                    }
                    _ => {
                        "Press Up in an empty input to edit the failed message and its attachments."
                    }
                };
                self.notice(hint)?;
            }
        }
        Ok(())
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
