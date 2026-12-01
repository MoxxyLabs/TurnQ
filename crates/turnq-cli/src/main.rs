mod agent_jobs;
mod agent_plugin;
mod compaction;
mod config;
mod events;
mod extensions;
mod images;
mod interaction;
mod managed_policy;
mod mcp;
mod plugins;
mod provider;
mod repl;
mod reply_links;
mod routing;
mod session;
mod setup;
mod skills;
mod snapshots;
mod statusline;
mod tasklist;
mod terminal;
mod vault;
mod vault_plugin;
mod work_mode;

use config::{AdapterSelection, Config};
use events::{terminal_text, OutputMode, TurnOutput};
use serde_json::Value;
use session::{Selection, Session, WorkMode};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MAX_STDIN_BYTES: u64 = 4 * 1024 * 1024;
const HELP: &str = "\
TurnQ | Terminal for local and cloud language models

Usage: turnq [--config FILE] [--profile NAME]
       turnq resume [NAME] [--config FILE] [--profile NAME]
       turnq setup [--config FILE] [--profile NAME]
       turnq run [--config FILE] [--profile NAME] [--jsonl] [--adapter NAME [--scale N]] [--skill NAME] PROMPT
       turnq skills list [--config FILE] [--profile NAME]
       turnq plugin list [--config FILE] [--profile NAME] [--plugin MANIFEST]
       turnq tool list --plugin MANIFEST
       turnq tool call --plugin MANIFEST TOOL JSON_ARGS

Start an interactive session with turnq. First use opens setup in a terminal.
Choose a local connection, cloud CLI, or API. Use turnq setup to add a profile.
Use turnq resume to search saved sessions in the current directory.
Use /help during a session.
Use - as PROMPT to read UTF-8 from stdin. Use -- before a prompt beginning with -.
Use --profile NAME explicitly when sending stdin to a remote profile.

Options
  --config FILE  Configuration path (or TURNQ_CONFIG)
  --profile NAME Select a profile (or TURNQ_PROFILE or default_profile)
  --mode MODE    Start a chat or run in build, plan or managed mode
  --jsonl        Write one versioned event per line to stdout
  --adapter NAME Select a registered LoRA adapter for a single turn
  --scale N      Set the adapter scale to a number from 0 to 2 (default 1)
  --skill NAME   Apply a configured prompt skill to a single turn
  -h, --help     Show this help
  -V, --version  Print the CLI version";

#[derive(Default)]
struct Args {
    mode: Option<WorkMode>,
    config: Option<PathBuf>,
    profile: Option<String>,
    jsonl: bool,
    adapter: Option<String>,
    scale: Option<f64>,
    skill: Option<String>,
    plugin: Option<PathBuf>,
    positionals: Vec<String>,
}

#[derive(Debug)]
struct CliError {
    message: String,
    code: u8,
}

impl CliError {
    fn usage(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 2,
        }
    }

    fn runtime(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 1,
        }
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::runtime(error.to_string())
    }
}

fn main() -> ExitCode {
    match execute(env::args_os().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if !error.message.is_empty() {
                eprintln!("turnq: {}", terminal_text(&error.message));
            }
            ExitCode::from(error.code)
        }
    }
}

fn execute(raw_args: Vec<OsString>) -> Result<(), CliError> {
    match raw_args
        .iter()
        .map(|arg| arg.to_str().unwrap_or("\0"))
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["-h" | "--help"]
        | ["setup" | "run" | "resume" | "skills" | "plugin" | "tool", "-h" | "--help"] => {
            println!("{HELP}");
            return Ok(());
        }
        ["--stdio-tasklist"] => return tasklist::stdio().map_err(CliError::runtime),
        ["--stdio-vault"] => return vault_plugin::stdio().map_err(CliError::runtime),
        ["--stdio-subagents"] => return agent_plugin::stdio().map_err(CliError::runtime),
        ["--stdio-compactor"] => return compaction::serve().map_err(CliError::runtime),
        ["-V" | "--version"] => {
            println!("turnq {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {}
    }
    let args = parse_args(raw_args)?;
    if args.mode.is_some()
        && !matches!(
            args.positionals.first().map(String::as_str),
            None | Some("run")
        )
    {
        return Err(CliError::usage(
            "--mode is available when starting a chat or a run. Resume uses the saved mode.",
        ));
    }
    let run = args
        .positionals
        .first()
        .is_some_and(|command| command == "run");
    if !run
        && (args.jsonl || args.adapter.is_some() || args.scale.is_some() || args.skill.is_some())
    {
        return Err(CliError::usage(
            "--jsonl, --adapter, --scale and --skill require turnq run.",
        ));
    }
    if matches!(
        args.positionals.first().map(String::as_str),
        Some("plugin" | "tool")
    ) {
        return plugin_command(args);
    }
    if args.plugin.is_some() {
        return Err(CliError::usage(
            "--plugin is available on plugin and tool commands.",
        ));
    }
    match args.positionals.as_slice() {
        [] => interactive(args),
        [command, rest @ ..] if command == "resume" => {
            if rest.len() > 1 {
                return Err(CliError::usage("Use turnq resume [NAME]."));
            }
            let config = Config::load(args.config).map_err(CliError::usage)?;
            repl::run(
                config,
                args.profile.as_deref(),
                repl::Start::Resume(rest.first().map(String::as_str)),
            )
        }
        [command] if command == "setup" => {
            let path = config::resolve_path(args.config).map_err(CliError::usage)?;
            setup_and_chat(path, args.profile.as_deref(), args.mode.unwrap_or_default())
        }
        [command, ..] if command == "run" => run_once(args),
        [command, action] if command == "skills" && action == "list" => list_skills(args),
        _ => Err(CliError::usage("Unrecognized command. Use turnq --help.")),
    }
}

fn interactive(args: Args) -> Result<(), CliError> {
    let path = config::resolve_path(args.config).map_err(CliError::usage)?;
    if setup::has_terminal()
        && fs::symlink_metadata(&path).is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
    {
        return setup_and_chat(path, args.profile.as_deref(), args.mode.unwrap_or_default());
    }
    let config = Config::load(Some(path)).map_err(CliError::usage)?;
    repl::run(
        config,
        args.profile.as_deref(),
        repl::Start::Chat(args.mode.unwrap_or_default()),
    )
}

fn setup_and_chat(path: PathBuf, profile: Option<&str>, mode: WorkMode) -> Result<(), CliError> {
    if let Some((config, name)) = setup::run(path, profile)? {
        repl::run(config, Some(&name), repl::Start::Chat(mode))?;
    }
    Ok(())
}

fn list_skills(args: Args) -> Result<(), CliError> {
    let config = Config::load(args.config).map_err(CliError::usage)?;
    let name = config
        .initial_profile(args.profile.as_deref())
        .map_err(CliError::usage)?;
    for (name, skill) in skills::inventory(&config.profiles[name]).map_err(CliError::usage)? {
        println!(
            "{}\t{}",
            terminal_text(&name),
            terminal_text(&skill.description)
        );
    }
    Ok(())
}

fn parse_args(raw_args: Vec<OsString>) -> Result<Args, CliError> {
    let mut args = Args::default();
    let mut raw = raw_args.into_iter();
    let mut options = true;
    while let Some(arg) = raw.next() {
        if options && arg == "--" {
            options = false;
            continue;
        }
        if options {
            let missing = |option: &str| CliError::usage(format!("{option} requires a value."));
            let mut value = |option: &str| raw.next().ok_or_else(|| missing(option));
            match arg.to_str() {
                Some("--mode") if args.mode.is_none() => {
                    let mode = utf8(value("--mode")?, "Mode")?;
                    args.mode = Some(WorkMode::parse(&mode).map_err(CliError::usage)?);
                    continue;
                }
                Some("--config") if args.config.is_none() => {
                    args.config = Some(value("--config")?.into());
                    continue;
                }
                Some("--profile") if args.profile.is_none() => {
                    args.profile = Some(utf8(value("--profile")?, "Profile name")?);
                    continue;
                }
                Some("--plugin") if args.plugin.is_none() => {
                    args.plugin = Some(value("--plugin")?.into());
                    continue;
                }
                Some("--jsonl") if !args.jsonl => {
                    args.jsonl = true;
                    continue;
                }
                Some("--adapter") if args.adapter.is_none() => {
                    args.adapter = Some(utf8(value("--adapter")?, "Adapter name")?);
                    continue;
                }
                Some("--skill") if args.skill.is_none() => {
                    args.skill = Some(utf8(value("--skill")?, "Skill name")?);
                    continue;
                }
                Some("--scale") if args.scale.is_none() => {
                    args.scale = Some(
                        adapter_scale(&utf8(value("--scale")?, "Adapter scale")?)
                            .map_err(CliError::usage)?,
                    );
                    continue;
                }
                Some(flag) if flag.starts_with('-') && flag != "-" => {
                    return Err(CliError::usage(format!(
                        "Unexpected option {flag:?}. Use turnq --help."
                    )));
                }
                _ => {}
            }
        }
        args.positionals.push(utf8(arg, "Argument")?);
    }
    Ok(args)
}

fn utf8(value: OsString, subject: &str) -> Result<String, CliError> {
    value
        .into_string()
        .map_err(|_| CliError::usage(format!("{subject} must be UTF-8.")))
}

fn plugin_command(args: Args) -> Result<(), CliError> {
    let required = || {
        args.plugin
            .as_deref()
            .ok_or_else(|| CliError::usage("Select an explicit plugin with --plugin MANIFEST."))
    };
    let result = match args.positionals.as_slice() {
        [command, action] if command == "plugin" && action == "list" => {
            let (paths, bundled) = match args.plugin {
                Some(path) => (vec![path], plugins::Bundled::default()),
                None => {
                    let config = Config::load(args.config).map_err(CliError::usage)?;
                    let selected = config
                        .initial_profile(args.profile.as_deref())
                        .map_err(CliError::usage)?;
                    let profile = &config.profiles[selected];
                    (
                        profile.plugin_manifests(),
                        plugins::Bundled {
                            compactor: profile.compaction_plugin.is_none(),
                            subagents: profile.subagents && profile.subagent_plugin.is_none(),
                            tasklist: profile.tasklist_plugin.is_none(),
                            vault: profile.vault && profile.vault_plugin.is_none(),
                        },
                    )
                }
            };
            plugins::list_manifests(&paths, bundled)
        }
        [command, action] if command == "tool" && action == "list" => {
            plugins::list_tools(required()?)
        }
        [command, action, name, arguments] if command == "tool" && action == "call" => {
            let path = required()?;
            let arguments: Value = serde_json::from_str(arguments)
                .map_err(|error| CliError::usage(format!("Invalid JSON arguments ({error}).")))?;
            plugins::call_tool(path, name, arguments)
        }
        _ => {
            return Err(CliError::usage(
                "Use turnq plugin list or turnq tool list/call. See turnq --help.",
            ))
        }
    }
    .map_err(CliError::runtime)?;
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &result)
        .map_err(|error| CliError::runtime(error.to_string()))?;
    out.write_all(b"\n")?;
    Ok(())
}

fn cancel_token() -> Result<Arc<AtomicBool>, CliError> {
    let flag = Arc::new(AtomicBool::new(false));
    let handler = flag.clone();
    ctrlc::set_handler(move || handler.store(true, Ordering::Relaxed)).map_err(|error| {
        CliError::runtime(format!("Cannot install the Ctrl+C handler ({error})."))
    })?;
    Ok(flag)
}

fn run_once(args: Args) -> Result<(), CliError> {
    let [_, prompt] = args.positionals.as_slice() else {
        return Err(CliError::usage(
            "Use turnq run [--profile NAME] [--jsonl] PROMPT.",
        ));
    };
    if args.scale.is_some() && args.adapter.is_none() {
        return Err(CliError::usage("--scale requires --adapter NAME."));
    }
    let config = Arc::new(Config::load(args.config).map_err(CliError::usage)?);
    let name = config
        .initial_profile(args.profile.as_deref())
        .map_err(CliError::usage)?;
    let mut selection = Selection::new(&config, name).map_err(CliError::usage)?;
    if prompt == "-" && selection.profile.remote() && args.profile.is_none() {
        return Err(CliError::usage(
            "Specify --profile NAME explicitly to send stdin to a remote profile.",
        ));
    }
    let prompt = if prompt == "-" {
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .take(MAX_STDIN_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_STDIN_BYTES {
            return Err(CliError::usage("The stdin prompt exceeds 4 MiB."));
        }
        String::from_utf8(bytes).map_err(|_| CliError::usage("The stdin prompt must be UTF-8."))?
    } else {
        prompt.clone()
    };
    let cancel = cancel_token()?;
    let mut session = Session::new();
    session.agent_config = Some(Arc::clone(&config));
    session
        .enter_mode(args.mode.unwrap_or_default(), selection.profile)
        .map_err(CliError::usage)?;
    if let Some(adapter) = args.adapter {
        if adapter == "off" {
            if args.scale.is_some_and(|scale| scale != 0.0) {
                return Err(CliError::usage(
                    "Use scale 0 or omit the scale when the adapter is off.",
                ));
            }
        } else {
            select_adapter(
                &mut selection,
                &session,
                &adapter,
                args.scale.unwrap_or(1.0),
            )
            .map_err(CliError::usage)?;
        }
        selection.manual_adapter = true;
    }
    let stdout = io::stdout();
    let mode = if args.jsonl {
        OutputMode::Jsonl
    } else if stdout.is_terminal() {
        OutputMode::Terminal
    } else {
        OutputMode::Plain
    };
    let mut out = stdout.lock();
    let mut events = TurnOutput::new(&mut out, mode, session.next_turn());
    session
        .generate(
            &selection,
            &prompt,
            args.skill.as_deref(),
            &cancel,
            &mut events,
        )
        .map_err(|error| CliError {
            code: error.exit_code(),
            message: if args.jsonl && error.code != "output" {
                String::new()
            } else {
                format!("{} ({})", error.message, error.code)
            },
        })?;
    Ok(())
}

fn select_adapter(
    current: &mut Selection<'_>,
    session: &Session,
    name: &str,
    scale: f64,
) -> Result<(), String> {
    session
        .provider
        .validate_adapter(&current.backend, name)
        .map_err(|error| error.message)?;
    current.adapter = Some(AdapterSelection {
        alias: name.into(),
        scale,
    });
    Ok(())
}

fn adapter_scale(value: &str) -> Result<f64, String> {
    let scale = value
        .parse::<f64>()
        .map_err(|_| "Adapter scale must be a number from 0 to 2.")?;
    if scale.is_finite() && (0.0..=2.0).contains(&scale) {
        Ok(scale)
    } else {
        Err("Adapter scale must be a finite number from 0 to 2.".into())
    }
}
