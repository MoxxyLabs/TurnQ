mod agent_jobs;
mod agent_plugin;
mod coding_tools;
mod compaction;
mod config;
mod events;
mod extensions;
mod images;
mod install;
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
mod verify;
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
       turnq install [--list] [SPEC] [--quant Q] [--from-file FILE] [--dir DIR] [--engine PATH] [--no-default]
       turnq run [--config FILE] [--profile NAME] [--jsonl] [--adapter NAME [--scale N]] [--skill NAME] PROMPT
       turnq verify [--config FILE] [--profile NAME] [--k N] [--check CMD]... [--allow-test-edits] [--apply] [--jsonl] PROMPT
       turnq skills list [--config FILE] [--profile NAME]
       turnq plugin list [--config FILE] [--profile NAME] [--plugin MANIFEST]
       turnq tool list --plugin MANIFEST
       turnq tool call --plugin MANIFEST TOOL JSON_ARGS

Start an interactive session with turnq. First use opens setup in a terminal.
Choose a local connection, cloud CLI, or API. Use turnq setup to add a profile.
Use turnq resume to search saved sessions in the current directory.
Use turnq verify to run best-of-k isolated worktree attempts with cand_gate and symmetric A/B+B/A local ranking.
Use /help during a session.
Use - as PROMPT to read UTF-8 from stdin. Use -- before a prompt beginning with -.
Use --profile NAME explicitly when sending stdin to a remote profile.

Options
  --config FILE       Configuration path (or TURNQ_CONFIG)
  --profile NAME      Select a profile (or TURNQ_PROFILE or default_profile)
  --mode MODE         Start a chat or run in build, plan or managed mode
  --jsonl             Write one versioned event per line (or JSON report for verify)
  --adapter NAME      Select a registered LoRA adapter for a single turn
  --scale N           Set the adapter scale to a number from 0 to 2 (default 1)
  --skill NAME        Apply a configured prompt skill to a single turn
  --k N               Candidate count for turnq verify (1-8, default 4)
  --check CMD         Deterministic verification command for turnq verify (repeatable)
  --allow-test-edits  Allow candidates to modify test files during turnq verify
  --apply             Apply the winning verified patch to the current working tree
  --list              List built-in KERN models and VELM adapters for turnq install
  --quant NAME        Quantization variant for turnq install (e.g. Q4_K_M, Q3_K_M, Q6_K)
  --from-file PATH    Install and register a local GGUF artifact without downloading
  --dir PATH          Target model storage directory for turnq install
  --engine PATH       llama-server binary path recorded in the installed profile
  --no-default        Do not set the installed profile as default_profile
  -h, --help          Show this help
  -V, --version       Print the CLI version";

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
    k: Option<usize>,
    checks: Vec<String>,
    allow_test_edits: bool,
    apply: bool,
    list: bool,
    quant: Option<String>,
    from_file: Option<PathBuf>,
    dir: Option<PathBuf>,
    engine: Option<String>,
    no_default: bool,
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
        | ["setup" | "install" | "run" | "verify" | "resume" | "skills" | "plugin" | "tool", "-h" | "--help"] =>
        {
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
    let run_or_verify = matches!(
        args.positionals.first().map(String::as_str),
        Some("run" | "verify")
    );
    let is_verify = args
        .positionals
        .first()
        .is_some_and(|command| command == "verify");
    let is_install = args
        .positionals
        .first()
        .is_some_and(|command| command == "install");
    if !run_or_verify
        && (args.jsonl || args.adapter.is_some() || args.scale.is_some() || args.skill.is_some())
    {
        return Err(CliError::usage(
            "--jsonl, --adapter, --scale and --skill require turnq run or turnq verify.",
        ));
    }
    if !is_verify
        && (args.k.is_some() || !args.checks.is_empty() || args.allow_test_edits || args.apply)
    {
        return Err(CliError::usage(
            "--k, --check, --allow-test-edits and --apply require turnq verify.",
        ));
    }
    if !is_install
        && (args.list
            || args.quant.is_some()
            || args.from_file.is_some()
            || args.dir.is_some()
            || args.engine.is_some()
            || args.no_default)
    {
        return Err(CliError::usage(
            "--list, --quant, --from-file, --dir, --engine and --no-default require turnq install.",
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
        [command, ..] if command == "install" => run_install(args),
        [command, ..] if command == "run" => run_once(args),
        [command, ..] if command == "verify" => run_verify(args),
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
                Some("--k") if args.k.is_none() => {
                    let raw_k = utf8(value("--k")?, "Candidate count")?;
                    let parsed = raw_k
                        .parse::<usize>()
                        .map_err(|_| CliError::usage("--k must be an integer between 1 and 8."))?;
                    args.k = Some(parsed);
                    continue;
                }
                Some("--check") => {
                    args.checks.push(utf8(value("--check")?, "Check command")?);
                    continue;
                }
                Some("--allow-test-edits") if !args.allow_test_edits => {
                    args.allow_test_edits = true;
                    continue;
                }
                Some("--apply") if !args.apply => {
                    args.apply = true;
                    continue;
                }
                Some("--list") if !args.list => {
                    args.list = true;
                    continue;
                }
                Some("--quant") if args.quant.is_none() => {
                    args.quant = Some(utf8(value("--quant")?, "Quantization")?);
                    continue;
                }
                Some("--from-file") if args.from_file.is_none() => {
                    args.from_file = Some(value("--from-file")?.into());
                    continue;
                }
                Some("--dir") if args.dir.is_none() => {
                    args.dir = Some(value("--dir")?.into());
                    continue;
                }
                Some("--engine") if args.engine.is_none() => {
                    args.engine = Some(utf8(value("--engine")?, "Engine path")?);
                    continue;
                }
                Some("--no-default") if !args.no_default => {
                    args.no_default = true;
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

fn run_install(args: Args) -> Result<(), CliError> {
    if args.list {
        print!("{}", install::render_catalog());
        return Ok(());
    }
    let [_, spec] = args.positionals.as_slice() else {
        return Err(CliError::usage(
            "Use `turnq install kern@27B`, `turnq install kern@14B`, or `turnq install --list`.",
        ));
    };
    let config_path = config::resolve_path(args.config).map_err(CliError::usage)?;
    let cancel = cancel_token()?;
    let res = install::run(
        &install::InstallOptions {
            spec: spec.clone(),
            config_path,
            profile_override: args.profile,
            quant: args.quant,
            dir: args.dir,
            from_file: args.from_file,
            engine: args.engine,
            set_default: !args.no_default,
        },
        &cancel,
    )
    .map_err(CliError::runtime)?;
    if res.is_adapter {
        println!(
            "Installed VELM adapter '{}' for profile '{}'\n  file:   {}\n  sha256: {}\n  config: {}",
            res.model_or_adapter,
            res.profile_name,
            res.artifact_path.display(),
            res.sha256,
            res.config_path.display()
        );
    } else {
        println!(
            "Installed model '{}' as profile '{}'\n  file:   {}\n  sha256: {}\n  config: {}\n\nStart chatting with:\n  turnq --profile {}",
            res.model_or_adapter,
            res.profile_name,
            res.artifact_path.display(),
            res.sha256,
            res.config_path.display(),
            res.profile_name
        );
    }
    Ok(())
}

fn run_verify(args: Args) -> Result<(), CliError> {
    let [_, prompt] = args.positionals.as_slice() else {
        return Err(CliError::usage(
            "Use turnq verify [--profile NAME] [--k N] [--check CMD]... [--apply] PROMPT.",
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
    let session = Session::new();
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
    let cancel = cancel_token()?;
    let options = verify::VerifyOptions {
        k: args.k.unwrap_or(4),
        checks: args.checks,
        allow_test_edits: args.allow_test_edits,
        apply: args.apply,
        jsonl: args.jsonl,
        skill: args.skill,
    };
    let report = verify::run(Arc::clone(&config), &selection, &prompt, &options, &cancel)
        .map_err(CliError::runtime)?;
    let mut out = io::stdout().lock();
    if options.jsonl {
        serde_json::to_writer(&mut out, &report)
            .map_err(|error| CliError::runtime(error.to_string()))?;
        out.write_all(b"\n")?;
    } else {
        out.write_all(verify::render_summary(&report).as_bytes())?;
    }
    if report.winner_id.is_none() {
        return Err(CliError::runtime("No candidate passed cand_gate."));
    }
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
