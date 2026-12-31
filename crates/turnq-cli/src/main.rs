mod attachments;
mod bg_tasks;
mod candidates;
mod cartridge;
mod cli_help;
mod code_nav;
mod coding_tools;
mod compaction;
mod completion_check;
mod computer_control;
mod config;
mod config_store;
mod doctor;
mod download;
mod embedded_engine;
mod engine_install;
mod eval;
mod events;
mod foundry;
mod foundry_packs;
mod goal;
mod gpu;
mod hardware;
mod hex;
mod images;
mod install;
mod local_servers;
mod logging;
mod mcp;
mod memory;
mod models;
mod ollama;
mod paths;
mod portal;
mod provider;
mod queue;
mod repl;
mod reply_links;
mod rewind;
mod routing;
mod scratch;
mod session;
mod session_store;
mod setup;
mod shell;
mod terminal;
mod todo;
mod update;
mod workspace_index;

use config::{AdapterSelection, Config};
use events::{terminal_text, OutputMode, TurnOutput};
use session::{Selection, Session};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MAX_STDIN_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Default)]
struct Args {
    config: Option<PathBuf>,
    profile: Option<String>,
    jsonl: bool,
    adapter: Option<String>,
    scale: Option<f64>,
    think: Option<config::Thinking>,
    context: Option<u32>,
    continue_last: bool,
    last: bool,
    list: bool,
    quant: Option<String>,
    from_file: Option<PathBuf>,
    dir: Option<PathBuf>,
    engine: Option<String>,
    no_default: bool,
    dry_run: bool,
    keep_files: bool,
    yes: bool,
    portal: Option<String>,
    no_open: bool,
    no_base: bool,
    check_only: bool,
    json: bool,
    suite: Option<PathBuf>,
    repo: Option<PathBuf>,
    k: Option<usize>,
    checks: Vec<String>,
    allow_test_edits: bool,
    check_timeout: Option<u64>,
    max_steps: Option<usize>,
    max_generated_tokens: Option<u64>,
    doc_packs: Option<foundry_packs::DocPacksMode>,
    nav_mode: Option<code_nav::ReadPolicy>,
    paired: Option<String>,
    order: Option<eval::PairedOrder>,
    require_complete_pairs: bool,
    out: Option<PathBuf>,
    attempts_out: Option<PathBuf>,
    baseline: Option<PathBuf>,
    export_traces: Option<PathBuf>,
    export_trajectories: Option<PathBuf>,
    max_trace_chars: Option<usize>,
    min_net: Option<i64>,
    no_regressions: bool,
    goal: bool,
    candidates: Option<usize>,
    verify: Vec<String>,
    file: Vec<PathBuf>,
    max_iters: Option<usize>,
    max_mins: Option<u64>,
    review: bool,
    qa: bool,
    no_review: bool,
    no_auto_check: bool,
    persistent: bool,
    yolo: bool,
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
    logging::install_panic_hook();
    match execute(env::args_os().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if !error.message.is_empty() {
                logging::error("cli", &format!("exit={} {}", error.code, error.message));
                eprintln!("turnq: {}", terminal_text(&error.message));
            }
            ExitCode::from(error.code)
        }
    }
}

fn execute(raw_args: Vec<OsString>) -> Result<(), CliError> {
    if raw_args.first().and_then(|arg| arg.to_str()) == Some("__engine-serve") {
        let engine_args: Vec<OsString> = raw_args.into_iter().skip(1).collect();
        embedded_engine::run_serve_subcommand(&engine_args).map_err(CliError::runtime)?;
        return Ok(());
    }
    match raw_args
        .iter()
        .map(|arg| arg.to_str().unwrap_or("\0"))
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["-h" | "--help"] => {
            println!("{}", cli_help::PRIMARY_HELP);
            return Ok(());
        }
        ["--help-all"] => {
            println!("{}", cli_help::FULL_HELP);
            return Ok(());
        }
        [cmd, "-h" | "--help"] => {
            if let Some(help) = cli_help::command_help(cmd) {
                println!("{help}");
                return Ok(());
            }
        }
        ["adapter", "list" | "pull", "-h" | "--help"] => {
            if let Some(help) = cli_help::command_help("adapter") {
                println!("{help}");
                return Ok(());
            }
        }
        ["engine", "status" | "stop" | "dflash" | "install", "-h" | "--help"] => {
            if let Some(help) = cli_help::command_help("engine") {
                println!("{help}");
                return Ok(());
            }
        }
        ["models", "list" | "rm" | "delete" | "prune", "-h" | "--help"] => {
            if let Some(help) = cli_help::command_help("models") {
                println!("{help}");
                return Ok(());
            }
        }
        ["__daemon-watch", "--pid", pid, "--port", port, "--idle-secs", idle] => {
            let pid = pid
                .parse::<u32>()
                .map_err(|_| CliError::usage("Invalid --pid"))?;
            let port = port
                .parse::<u16>()
                .map_err(|_| CliError::usage("Invalid --port"))?;
            let idle = idle
                .parse::<u64>()
                .map_err(|_| CliError::usage("Invalid --idle-secs"))?;
            provider::daemon::run_watchdog(pid, port, idle);
            return Ok(());
        }
        ["-V" | "--version"] => {
            println!("turnq {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        ["mcp", rest @ ..] => return mcp::run_cli(rest),
        ["foundry", rest @ ..] => return foundry::run_cli(rest),
        ["pack", rest @ ..] => return run_pack_cli(rest),
        ["logs", rest @ ..] => return logging::run_cli(rest),
        ["sessions", rest @ ..] => return session_store::run_cli(rest),
        _ => {}
    }
    let args = parse_args(raw_args)?;
    let cmd_label = args
        .positionals
        .first()
        .map(String::as_str)
        .unwrap_or("chat");
    logging::info(
        "startup",
        &format!(
            "version={} os={} arch={} command={cmd_label}",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH
        ),
    );
    let is_run = args
        .positionals
        .first()
        .is_some_and(|command| command == "run");
    let is_goal = args
        .positionals
        .first()
        .is_some_and(|command| command == "goal");
    let is_eval = args
        .positionals
        .first()
        .is_some_and(|command| command == "eval");
    let is_resume = args
        .positionals
        .first()
        .is_some_and(|command| command == "resume");
    let is_install = args
        .positionals
        .first()
        .is_some_and(|command| command == "install");
    let is_login = args
        .positionals
        .first()
        .is_some_and(|command| command == "login");
    let is_pull = args
        .positionals
        .first()
        .is_some_and(|command| command == "pull");
    let is_adapter = args
        .positionals
        .first()
        .is_some_and(|command| command == "adapter");
    let is_update = args
        .positionals
        .first()
        .is_some_and(|command| command == "update");
    let is_models = args
        .positionals
        .first()
        .is_some_and(|command| command == "models");
    let is_json_cmd = matches!(
        args.positionals.first().map(String::as_str),
        Some(
            "login"
                | "logout"
                | "whoami"
                | "pull"
                | "adapter"
                | "update"
                | "engine"
                | "doctor"
                | "models"
                | "eval"
        )
    );
    if !is_run
        && !is_goal
        && !is_eval
        && (args.jsonl || args.adapter.is_some() || args.scale.is_some() || args.think.is_some())
    {
        return Err(CliError::usage(
            "--jsonl, --adapter, --scale and --think require turnq run, turnq goal, or turnq eval.",
        ));
    }
    if !is_run
        && !is_goal
        && (args.goal
            || args.candidates.is_some()
            || !args.verify.is_empty()
            || args.max_iters.is_some()
            || args.max_mins.is_some()
            || args.review
            || args.qa
            || args.no_review
            || args.no_auto_check
            || args.persistent)
    {
        return Err(CliError::usage(
            "--goal, --candidates, --verify, --max-iters, --max-mins, --review, --qa, --no-review, --no-auto-check and --persistent require turnq run or turnq goal.",
        ));
    }
    if args.persistent && args.candidates.is_some_and(|count| count > 1) {
        return Err(CliError::usage(
            "--persistent runs one goal in your working tree and cannot be combined with --candidates.",
        ));
    }
    if args.context.is_some()
        && !args.positionals.is_empty()
        && !is_run
        && !is_goal
        && !is_eval
        && !is_resume
    {
        return Err(CliError::usage(
            "--context requires turnq, turnq resume, turnq run, turnq goal, or turnq eval.",
        ));
    }
    if !is_run && !is_goal && !args.file.is_empty() {
        return Err(CliError::usage("--file requires turnq run or turnq goal."));
    }
    if args.yolo && !args.positionals.is_empty() && !is_run && !is_goal && !is_resume {
        return Err(CliError::usage(
            "--yolo (--auto-approve) requires turnq, turnq resume, turnq run, or turnq goal.",
        ));
    }
    if args.continue_last && !args.positionals.is_empty() {
        return Err(CliError::usage(
            "--continue (-c) starts the chat directly and cannot be combined with a subcommand.",
        ));
    }
    if args.last && !is_resume {
        return Err(CliError::usage("--last requires turnq resume."));
    }
    if !is_eval
        && (args.suite.is_some()
            || args.repo.is_some()
            || args.k.is_some()
            || !args.checks.is_empty()
            || args.allow_test_edits
            || args.check_timeout.is_some()
            || args.max_steps.is_some()
            || args.max_generated_tokens.is_some()
            || args.paired.is_some()
            || args.order.is_some()
            || args.require_complete_pairs
            || args.out.is_some()
            || args.attempts_out.is_some()
            || args.baseline.is_some()
            || args.export_traces.is_some()
            || (args.export_trajectories.is_some() && !is_goal && !args.goal)
            || args.max_trace_chars.is_some()
            || args.min_net.is_some()
            || args.no_regressions)
    {
        return Err(CliError::usage(
            "--suite, --repo, --k, --check, --allow-test-edits, --check-timeout, --out, --baseline, --export-traces, --max-trace-chars, --min-net and --no-regressions require turnq eval (--export-trajectories also works with turnq goal / turnq run --goal).",
        ));
    }
    if !is_install
        && (args.list
            || args.quant.is_some()
            || args.from_file.is_some()
            || args.engine.is_some()
            || args.no_default)
    {
        return Err(CliError::usage(
            "--list, --quant, --from-file, --engine and --no-default require turnq install.",
        ));
    }
    let is_engine = args
        .positionals
        .first()
        .is_some_and(|command| command == "engine");
    if args.dir.is_some() && !is_install && !is_adapter && !is_pull && !is_engine {
        return Err(CliError::usage(
            "--dir requires turnq install, turnq pull, turnq adapter pull, or turnq engine dflash.",
        ));
    }
    if args.portal.is_some() && !is_login && !is_adapter && !is_pull {
        return Err(CliError::usage(
            "--portal requires turnq login, turnq pull, or turnq adapter.",
        ));
    }
    if args.no_open && !is_login {
        return Err(CliError::usage("--no-open requires turnq login."));
    }
    if args.no_base && !is_pull && !is_adapter {
        return Err(CliError::usage(
            "--no-base requires turnq pull or turnq adapter pull.",
        ));
    }
    if args.check_only && !is_update {
        return Err(CliError::usage("--check-only requires turnq update."));
    }
    if (args.keep_files || args.yes) && !is_models {
        return Err(CliError::usage(
            "--keep-files and --yes require turnq models.",
        ));
    }
    if args.dry_run && !is_models {
        return Err(CliError::usage("--dry-run requires turnq models prune."));
    }
    if args.json && !is_json_cmd {
        return Err(CliError::usage(
            "--json requires turnq eval, turnq models, turnq doctor, turnq engine, turnq login, turnq logout, turnq whoami, turnq pull, turnq adapter, or turnq update.",
        ));
    }
    match args.positionals.as_slice() {
        [] => interactive(args),
        [command, ..] if command == "resume" => run_resume(args),
        [command] if command == "setup" => {
            let path = config::resolve_path(args.config).map_err(CliError::usage)?;
            setup_and_chat(path, args.profile.as_deref(), None, false)
        }
        [command, ..] if command == "install" => run_install(args),
        [command, ..] if command == "run" || command == "goal" => run_once(args),
        [command, ..] if command == "eval" => run_eval(args),
        [command, ..] if command == "login" => run_login(args),
        [command, ..] if command == "logout" => run_logout(args),
        [command, ..] if command == "whoami" => run_whoami(args),
        [command, ..] if command == "pull" => run_pull(args),
        [command, ..] if command == "adapter" => run_adapter(args),
        [command, ..] if command == "update" => run_update(args),
        [command, ..] if command == "engine" => run_engine(args),
        [command, ..] if command == "doctor" => run_doctor(args),
        [command, ..] if command == "models" => run_models(args),
        [command, ..] if command == "mcp" => Err(CliError::usage(
            "Put the options after the subcommand, as in turnq mcp list --config FILE.",
        )),
        [command, ..] => Err(CliError::usage(removed_command(command).unwrap_or_else(
            || format!("Unknown command {command:?}. Use turnq --help."),
        ))),
    }
}

fn interactive(args: Args) -> Result<(), CliError> {
    let path = config::resolve_path(args.config).map_err(CliError::usage)?;
    if !args.continue_last
        && setup::has_terminal()
        && fs::symlink_metadata(&path).is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
    {
        return setup_and_chat(path, args.profile.as_deref(), args.context, args.yolo);
    }
    let config = Config::load(Some(path)).map_err(CliError::usage)?;
    if args.continue_last {
        let cwd = env::current_dir().ok();
        let saved = session_store::resolve_latest(cwd.as_deref(), None).ok_or_else(|| {
            CliError::usage("No saved sessions found. Start a chat with `turnq`.")
        })?;
        let saved_profile = config
            .profiles
            .contains_key(&saved.profile)
            .then(|| saved.profile.clone());
        let profile = args.profile.as_deref().or(saved_profile.as_deref());
        return repl::run(
            config,
            profile,
            args.context,
            args.yolo,
            repl::StartupResume::Loaded(saved),
        );
    }
    repl::run(
        config,
        args.profile.as_deref(),
        args.context,
        args.yolo,
        repl::StartupResume::None,
    )
}

fn run_resume(args: Args) -> Result<(), CliError> {
    let config = Config::load(args.config).map_err(CliError::usage)?;
    let cwd = env::current_dir().ok();
    let startup = match args.positionals.as_slice() {
        [_] if args.last || !terminal::enabled() => {
            let saved = session_store::resolve_latest(cwd.as_deref(), None).ok_or_else(|| {
                CliError::usage("No saved sessions found. Start a chat with `turnq`.")
            })?;
            repl::StartupResume::Loaded(saved)
        }
        [_] => {
            if session_store::list(None).is_empty() {
                return Err(CliError::usage(
                    "No saved sessions found. Start a chat with `turnq`.",
                ));
            }
            repl::StartupResume::Pick
        }
        [_, target] if *target == "last" => {
            let saved = session_store::resolve_latest(cwd.as_deref(), None).ok_or_else(|| {
                CliError::usage("No saved sessions found. Start a chat with `turnq`.")
            })?;
            repl::StartupResume::Loaded(saved)
        }
        [_, query] => {
            let saved = session_store::resolve_by_query(query).map_err(CliError::usage)?;
            repl::StartupResume::Loaded(saved)
        }
        _ => {
            return Err(CliError::usage(
                "Use `turnq resume [ID | --last]` to resume a saved session.",
            ));
        }
    };
    let saved_profile = match &startup {
        repl::StartupResume::Loaded(saved) if config.profiles.contains_key(&saved.profile) => {
            Some(saved.profile.clone())
        }
        _ => None,
    };
    let profile = args.profile.as_deref().or(saved_profile.as_deref());
    repl::run(config, profile, args.context, args.yolo, startup)
}

fn setup_and_chat(
    path: PathBuf,
    profile: Option<&str>,
    initial_context: Option<u32>,
    initial_yolo: bool,
) -> Result<(), CliError> {
    if let Some((config, name)) = setup::run(path, profile)? {
        repl::run(
            config,
            Some(&name),
            initial_context,
            initial_yolo,
            repl::StartupResume::None,
        )?;
    }
    Ok(())
}

/// Commands that existed before 0.1.0-alpha.16, with what to use now.
fn removed_command(command: &str) -> Option<String> {
    let instead = match command {
        "verify" => {
            "This command was removed. TurnQ now covers chat, eval, models, foundry and login."
        }
        "skills" | "plugin" | "tool" => {
            "Plugins and skills were removed. The built-in coding tools need no setup."
        }
        _ => return None,
    };
    Some(format!("turnq {command}: {instead}"))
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
                Some("--config") if args.config.is_none() => {
                    args.config = Some(value("--config")?.into());
                    continue;
                }
                Some("--profile") if args.profile.is_none() => {
                    args.profile = Some(utf8(value("--profile")?, "Profile name")?);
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
                Some("--think") if args.think.is_none() => {
                    let name = utf8(value("--think")?, "Thinking")?;
                    args.think = Some(config::Thinking::parse(&name).ok_or_else(|| {
                        CliError::usage(format!("--think takes {}.", config::Thinking::CHOICES))
                    })?);
                    continue;
                }
                Some("--context" | "--ctx") if args.context.is_none() => {
                    let raw_ctx = utf8(value("--context")?, "Context size")?;
                    args.context =
                        Some(config::parse_context_tokens(&raw_ctx).map_err(CliError::usage)?);
                    continue;
                }
                Some("--continue" | "-c") if !args.continue_last => {
                    args.continue_last = true;
                    continue;
                }
                Some("--last") if !args.last => {
                    args.last = true;
                    continue;
                }
                Some("--scale") if args.scale.is_none() => {
                    args.scale = Some(
                        adapter_scale(&utf8(value("--scale")?, "Adapter scale")?)
                            .map_err(CliError::usage)?,
                    );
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
                Some("--dry-run") if !args.dry_run => {
                    args.dry_run = true;
                    continue;
                }
                Some("--keep-files") if !args.keep_files => {
                    args.keep_files = true;
                    continue;
                }
                Some("--yes" | "-y") if !args.yes => {
                    args.yes = true;
                    continue;
                }
                Some("--portal") if args.portal.is_none() => {
                    args.portal = Some(utf8(value("--portal")?, "Portal URL")?);
                    continue;
                }
                Some("--no-open") if !args.no_open => {
                    args.no_open = true;
                    continue;
                }
                Some("--no-base") if !args.no_base => {
                    args.no_base = true;
                    continue;
                }
                Some("--check-only") if !args.check_only => {
                    args.check_only = true;
                    continue;
                }
                Some("--json") if !args.json => {
                    args.json = true;
                    continue;
                }
                Some("--suite") if args.suite.is_none() => {
                    args.suite = Some(value("--suite")?.into());
                    continue;
                }
                Some("--repo") if args.repo.is_none() => {
                    args.repo = Some(value("--repo")?.into());
                    continue;
                }
                Some("--k") if args.k.is_none() => {
                    let raw_k = utf8(value("--k")?, "Attempt count")?;
                    args.k = Some(
                        raw_k
                            .parse::<usize>()
                            .map_err(|_| CliError::usage("--k must be an integer from 1 to 8."))?,
                    );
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
                Some("--check-timeout") if args.check_timeout.is_none() => {
                    let raw_t = utf8(value("--check-timeout")?, "Check timeout")?;
                    args.check_timeout = Some(raw_t.parse::<u64>().map_err(|_| {
                        CliError::usage("--check-timeout must be a positive integer (seconds).")
                    })?);
                    continue;
                }
                Some("--max-steps") if args.max_steps.is_none() => {
                    let raw_s = utf8(value("--max-steps")?, "Max steps")?;
                    let parsed = raw_s
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| (1..=500).contains(&n))
                        .ok_or_else(|| {
                            CliError::usage("--max-steps must be an integer from 1 to 500.")
                        })?;
                    args.max_steps = Some(parsed);
                    continue;
                }
                Some("--max-generated-tokens") if args.max_generated_tokens.is_none() => {
                    let raw_t = utf8(value("--max-generated-tokens")?, "Max generated tokens")?;
                    let parsed =
                        raw_t
                            .parse::<u64>()
                            .ok()
                            .filter(|&n| n >= 1)
                            .ok_or_else(|| {
                                CliError::usage(
                                    "--max-generated-tokens must be a positive integer.",
                                )
                            })?;
                    args.max_generated_tokens = Some(parsed);
                    continue;
                }
                Some("--doc-packs") if args.doc_packs.is_none() => {
                    let raw_dp = utf8(value("--doc-packs")?, "Doc packs")?;
                    args.doc_packs = Some(
                        foundry_packs::DocPacksMode::parse_cli(&raw_dp).map_err(CliError::usage)?,
                    );
                    continue;
                }
                Some("--file") => {
                    args.file.push(value("--file")?.into());
                    continue;
                }
                Some("--nav-mode") if args.nav_mode.is_none() => {
                    let raw_nav = utf8(value("--nav-mode")?, "Navigation mode")?;
                    args.nav_mode =
                        Some(code_nav::ReadPolicy::parse(&raw_nav).ok_or_else(|| {
                            CliError::usage("--nav-mode must be `legacy` or `smart`.")
                        })?);
                    continue;
                }
                Some("--paired") if args.paired.is_none() => {
                    args.paired = Some(utf8(value("--paired")?, "Paired arms")?);
                    continue;
                }
                Some("--order") if args.order.is_none() => {
                    let raw_o = utf8(value("--order")?, "Paired order")?;
                    args.order = Some(
                        eval::PairedOrder::parse(&raw_o)
                            .ok_or_else(|| CliError::usage("--order must be `abba` or `baab`."))?,
                    );
                    continue;
                }
                Some("--require-complete-pairs") if !args.require_complete_pairs => {
                    args.require_complete_pairs = true;
                    continue;
                }
                Some("--out") if args.out.is_none() => {
                    args.out = Some(value("--out")?.into());
                    continue;
                }
                Some("--attempts-out") if args.attempts_out.is_none() => {
                    args.attempts_out = Some(value("--attempts-out")?.into());
                    continue;
                }
                Some("--baseline") if args.baseline.is_none() => {
                    args.baseline = Some(value("--baseline")?.into());
                    continue;
                }
                Some("--export-traces") if args.export_traces.is_none() => {
                    args.export_traces = Some(value("--export-traces")?.into());
                    continue;
                }
                Some("--export-trajectories") if args.export_trajectories.is_none() => {
                    args.export_trajectories = Some(value("--export-trajectories")?.into());
                    continue;
                }
                Some("--max-trace-chars") if args.max_trace_chars.is_none() => {
                    let raw_m = utf8(value("--max-trace-chars")?, "Max trace chars")?;
                    args.max_trace_chars = Some(raw_m.parse::<usize>().map_err(|_| {
                        CliError::usage("--max-trace-chars must be a positive integer.")
                    })?);
                    continue;
                }
                Some("--min-net") if args.min_net.is_none() => {
                    let raw_n = utf8(value("--min-net")?, "Minimum net delta")?;
                    args.min_net = Some(
                        raw_n
                            .parse::<i64>()
                            .map_err(|_| CliError::usage("--min-net must be an integer."))?,
                    );
                    continue;
                }
                Some("--no-regressions") if !args.no_regressions => {
                    args.no_regressions = true;
                    continue;
                }
                Some("--goal") if !args.goal => {
                    args.goal = true;
                    continue;
                }
                Some("--candidates") if args.candidates.is_none() => {
                    let raw_c = utf8(value("--candidates")?, "Candidate count")?;
                    let parsed = raw_c
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| {
                            (candidates::MIN_CANDIDATES..=candidates::MAX_CANDIDATES).contains(&n)
                        })
                        .ok_or_else(|| {
                            CliError::usage(format!(
                                "--candidates must be an integer from {} to {}.",
                                candidates::MIN_CANDIDATES,
                                candidates::MAX_CANDIDATES
                            ))
                        })?;
                    args.candidates = Some(parsed);
                    continue;
                }
                Some("--verify") => {
                    args.verify
                        .push(utf8(value("--verify")?, "Verify command")?);
                    continue;
                }
                Some("--max-iters" | "--max-iterations") if args.max_iters.is_none() => {
                    let raw_i = utf8(value("--max-iters")?, "Max iterations")?;
                    let parsed = raw_i
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n <= goal::MAX_ITERATIONS_FLAG)
                        .ok_or_else(|| {
                            CliError::usage(format!(
                                "--max-iters must be between 0 (unlimited) and {}.",
                                goal::MAX_ITERATIONS_FLAG
                            ))
                        })?;
                    args.max_iters = Some(parsed);
                    continue;
                }
                Some("--max-mins" | "--max-minutes") if args.max_mins.is_none() => {
                    let raw_m = utf8(value("--max-mins")?, "Max minutes")?;
                    let parsed = raw_m
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n <= goal::MAX_MINUTES_FLAG)
                        .ok_or_else(|| {
                            CliError::usage(format!(
                                "--max-mins must be between 0 (unlimited) and {}.",
                                goal::MAX_MINUTES_FLAG
                            ))
                        })?;
                    args.max_mins = Some(parsed);
                    continue;
                }
                Some("--review") if !args.review => {
                    args.review = true;
                    continue;
                }
                Some("--qa") if !args.qa => {
                    args.qa = true;
                    continue;
                }
                Some("--no-review") if !args.no_review => {
                    args.no_review = true;
                    continue;
                }
                Some("--no-auto-check") if !args.no_auto_check => {
                    args.no_auto_check = true;
                    continue;
                }
                Some("--persistent") if !args.persistent => {
                    args.persistent = true;
                    continue;
                }
                Some("--yolo" | "--auto-approve") if !args.yolo => {
                    args.yolo = true;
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

fn cancel_token() -> Result<Arc<AtomicBool>, CliError> {
    let flag = Arc::new(AtomicBool::new(false));
    let handler = flag.clone();
    ctrlc::set_handler(move || handler.store(true, Ordering::Relaxed)).map_err(|error| {
        CliError::runtime(format!("Cannot install the Ctrl+C handler ({error})."))
    })?;
    Ok(flag)
}

fn run_once(args: Args) -> Result<(), CliError> {
    let candidate_count = args.candidates.unwrap_or(1);
    let is_goal_cmd = args
        .positionals
        .first()
        .is_some_and(|command| command == "goal");
    let goal_mode = if candidate_count > 1 {
        is_goal_cmd || args.goal || args.max_iters.is_some() || args.review || args.no_review
    } else {
        is_goal_cmd
            || args.goal
            || !args.verify.is_empty()
            || args.max_iters.is_some()
            || args.max_mins.is_some()
            || args.review
            || args.no_review
            || args.no_auto_check
            || args.persistent
    };
    let prompt = match args.positionals.as_slice() {
        [_, prompt] => prompt.clone(),
        [_, rest @ ..] if goal_mode && !rest.is_empty() => rest.join(" "),
        _ => {
            return Err(CliError::usage(if is_goal_cmd {
                "Use turnq goal [--verify CMD] [--max-iters N] [--max-mins M] [--jsonl] OBJECTIVE."
            } else {
                "Use turnq run [--profile NAME] [--think on|off] [--goal] [--jsonl] PROMPT."
            }));
        }
    };
    if args.scale.is_some() && args.adapter.is_none() {
        return Err(CliError::usage("--scale requires --adapter NAME."));
    }
    let config = Config::load(args.config).map_err(CliError::usage)?;
    let name = config
        .initial_profile(args.profile.as_deref())
        .map_err(CliError::usage)?;
    let mut selection = Selection::new(&config, name).map_err(CliError::usage)?;
    if let Some(thinking) = args.think {
        selection.thinking = thinking;
    }
    if let Some(context) = args.context {
        selection
            .set_context_tokens(context)
            .map_err(CliError::usage)?;
    }
    if let Some(doc_packs) = args.doc_packs {
        selection.doc_packs_override = Some(doc_packs);
    }
    if let Some(nav_mode) = args.nav_mode {
        selection.nav_policy_override = Some(nav_mode);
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
        prompt
    };
    let prompt = if args.file.is_empty() {
        prompt
    } else {
        let mut attached = Vec::with_capacity(args.file.len());
        let mut total_bytes = 0usize;
        for raw_path in &args.file {
            let expanded = raw_path
                .to_str()
                .map(attachments::expand_user_path)
                .unwrap_or_else(|| raw_path.clone());
            let file =
                attachments::load_attached_path(&expanded, total_bytes).map_err(CliError::usage)?;
            total_bytes = total_bytes.saturating_add(file.bytes);
            attached.push(file);
        }
        attachments::format_prompt_with_attachments(&attached, &prompt)
    };
    let cancel = cancel_token()?;
    let mut session = Session::new();
    session.soft_loop = !goal_mode && candidate_count == 1 && Session::soft_loop_run_default();
    session.yolo_mode = args.yolo;
    session.mcp = mcp::Mcp::start(&config.mcp_servers, Some(config.path()));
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
    if session.mcp.tools(Some(&cancel)).is_ok() {
        for failure in session.mcp.take_failures() {
            eprintln!("turnq: {}", terminal_text(&failure));
        }
    }
    if candidate_count > 1 {
        let goal_cfg = if goal_mode {
            let mut g = goal::GoalConfig {
                verify_commands: args.verify.clone(),
                ..Default::default()
            };
            if let Some(iters) = args.max_iters {
                g.max_iterations = iters;
            }
            if let Some(mins) = args.max_mins {
                g.max_minutes = mins;
            }
            if args.review {
                g.self_review = true;
            }
            if args.qa {
                g.self_review = true;
                g.qa_review = true;
            }
            if args.no_review {
                g.self_review = false;
                g.qa_review = false;
            }
            if args.no_auto_check {
                g.auto_detect_checks = false;
            }
            Some(g)
        } else {
            None
        };
        return candidates::run_candidates(
            &mut session,
            &selection,
            &prompt,
            candidates::CandidatesConfig {
                count: candidate_count,
                goal_cfg,
                verify_commands: args.verify,
                no_auto_check: args.no_auto_check,
                max_minutes: args.max_mins,
                yolo: args.yolo,
                jsonl: args.jsonl,
            },
            &cancel,
        );
    }
    if goal_mode {
        let mut goal_cfg = goal::GoalConfig {
            verify_commands: args.verify,
            ..if args.persistent {
                goal::GoalConfig::persistent()
            } else {
                Default::default()
            }
        };
        if let Some(iters) = args.max_iters {
            goal_cfg.max_iterations = iters;
        }
        if let Some(mins) = args.max_mins {
            goal_cfg.max_minutes = mins;
        }
        if args.review {
            goal_cfg.self_review = true;
        }
        if args.qa {
            goal_cfg.self_review = true;
            goal_cfg.qa_review = true;
        }
        if args.no_review {
            goal_cfg.self_review = false;
            goal_cfg.qa_review = false;
        }
        if args.no_auto_check {
            goal_cfg.auto_detect_checks = false;
        }
        return run_goal_headless(
            &mut session,
            &selection,
            &prompt,
            goal_cfg,
            args.jsonl,
            args.export_trajectories.as_deref(),
            &cancel,
        );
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
    let generated = session.generate(&selection, &prompt, &cancel, &mut events);
    for failure in session.mcp.take_failures() {
        eprintln!("turnq: {}", terminal_text(&failure));
    }
    generated.map_err(|error| CliError {
        code: error.exit_code(),
        message: if args.jsonl && error.code != "output" {
            String::new()
        } else {
            format!("{} ({})", error.message, error.code)
        },
    })?;
    Ok(())
}

fn append_goal_trajectory_row(path: &Path, first: &mut bool, record: &serde_json::Value) {
    if *first {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Ok(mut file) = fs::File::create(path) {
            let _ = serde_json::to_writer(&mut file, record);
            let _ = file.write_all(b"\n");
            *first = false;
        }
    } else if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = serde_json::to_writer(&mut file, record);
        let _ = file.write_all(b"\n");
    }
}

fn run_goal_headless(
    session: &mut Session,
    selection: &Selection<'_>,
    objective: &str,
    goal_cfg: goal::GoalConfig,
    jsonl: bool,
    export_trajectories: Option<&Path>,
    cancel: &AtomicBool,
) -> Result<(), CliError> {
    let workspace = session
        .workspace_dir()
        .unwrap_or_else(|_| PathBuf::from("."));
    let session_id = session_store::generate_id();
    let mut traj_first_write = true;
    // A persistent goal rewinds when it stalls, so its turns are recorded.
    let rewinds = goal_cfg.persistent.then(|| session_id.clone());
    if let Some(id) = &rewinds {
        session.rewind.bind_session(id);
    }
    let state = goal::GoalState::new(session_id, objective.to_owned(), &workspace, goal_cfg);
    let active = goal::ActiveGoal::new(state, true);
    active.save_if_enabled();
    session.todo.clear();
    session.goal = Some(active);

    let stdout = io::stdout();
    let mode = if jsonl {
        OutputMode::Jsonl
    } else if stdout.is_terminal() {
        OutputMode::Terminal
    } else {
        OutputMode::Plain
    };
    let mut out = stdout.lock();
    if jsonl {
        let mut header_out = TurnOutput::new(&mut out, OutputMode::Jsonl, 0);
        let _ = header_out.event(
            "goal.started",
            serde_json::json!({
                "objective": objective,
                "max_iterations": session.goal.as_ref().map(|g| g.state.config.max_iterations),
                "max_minutes": session.goal.as_ref().map(|g| g.state.config.max_minutes),
                "persistent": session.goal.as_ref().map(|g| g.state.config.persistent),
                "qa_review": session.goal.as_ref().map(|g| g.state.config.qa_review),
            }),
        );
    }

    let mut pending_prompt: Option<String> = None;
    let mut next_force_handoff = false;
    let final_status: goal::GoalStatus;

    loop {
        let ctx_percent = session.context_usage(selection, None).percent();
        let has_history = !session.history().is_empty();
        let plan = {
            let active = session.goal.as_mut().expect("goal active");
            goal::prepare_iteration(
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
            goal::IterationPlan::Stop { status, notice } => {
                if !jsonl {
                    eprintln!("\n[goal] {notice}");
                }
                final_status = status;
                break;
            }
            goal::IterationPlan::Run {
                iteration,
                prompt,
                handoff_summary,
                handoff_notice,
            } => {
                if let Some(summary) = handoff_summary {
                    if jsonl {
                        let mut ev =
                            TurnOutput::new(&mut out, OutputMode::Jsonl, session.next_turn());
                        let _ = ev.event(
                            "goal.handoff",
                            serde_json::json!({
                                "handoff": session.goal.as_ref().map(|g| g.state.handoffs),
                                "notice": handoff_notice,
                                "lessons": session.goal.as_ref().map(|g| g.state.lessons.len()),
                            }),
                        );
                    } else if let Some(notice) = handoff_notice {
                        eprintln!("\n[goal] {notice}");
                    }
                    session.handoff_for_goal(&summary);
                }
                let turn_num = session.next_turn();
                if jsonl {
                    let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, turn_num);
                    let _ = ev.event(
                        "goal.iteration",
                        serde_json::json!({
                            "iteration": iteration,
                            "badge": session.goal_badge(),
                        }),
                    );
                } else {
                    eprintln!(
                        "\n[goal] iteration {iteration} ({})",
                        session.goal_badge().unwrap_or_default()
                    );
                }
                let started = std::time::Instant::now();
                let mut events = TurnOutput::new(&mut out, mode, turn_num);
                let res = session.generate(selection, &prompt, cancel, &mut events);
                let elapsed_ms = started.elapsed().as_millis() as u64;
                if !jsonl {
                    let _ = out.write_all(b"\n");
                    let _ = out.flush();
                }
                for failure in session.mcp.take_failures() {
                    eprintln!("turnq: {}", terminal_text(&failure));
                }
                let err_pair = res.as_ref().err().map(|e| (e.code, e.message.as_str()));
                if let Some(traj_path) = export_trajectories {
                    let handoffs = session.goal.as_ref().map_or(0, |g| g.state.handoffs);
                    let stats = &session.last_attempt_stats;
                    append_goal_trajectory_row(
                        traj_path,
                        &mut traj_first_write,
                        &serde_json::json!({
                            "kind": "goal_episode",
                            "session_id": session.goal.as_ref().map(|g| g.state.session_id.as_str()),
                            "objective": objective,
                            "iteration": iteration,
                            "handoffs": handoffs,
                            "model": selection.profile.model,
                            "ok": res.is_ok(),
                            "error_code": err_pair.map(|(code, _)| code),
                            "termination_reason": stats.termination_reason,
                            "model_steps": stats.model_steps,
                            "prompt_tokens": stats.prompt_tokens,
                            "generated_tokens": stats.generated_tokens,
                            "tool_calls": stats.tool_calls,
                            "elapsed_ms": elapsed_ms,
                            "messages": session.last_attempt_messages,
                        }),
                    );
                }
                let outcome = {
                    let active = session.goal.as_mut().expect("goal active");
                    goal::evaluate_iteration(active, &workspace, err_pair, elapsed_ms)
                };
                match outcome {
                    goal::IterationOutcome::Continue {
                        next_prompt,
                        notice,
                        force_handoff,
                        rewind,
                        wait_ms,
                    } => {
                        if let Some(n) = notice {
                            if !jsonl {
                                eprintln!("[goal] {n}");
                            }
                        }
                        pending_prompt = Some(next_prompt);
                        next_force_handoff = force_handoff;
                        if let Some(rewound) =
                            rewind.and_then(|plan| session.rewind_goal(&plan, &workspace))
                        {
                            if jsonl {
                                let mut ev = TurnOutput::new(&mut out, OutputMode::Jsonl, turn_num);
                                let _ = ev.event(
                                    "goal.rewound",
                                    serde_json::json!({"notice": rewound.notice}),
                                );
                            } else {
                                eprintln!("[goal] {}", rewound.notice);
                            }
                            pending_prompt = Some(rewound.prompt);
                        }
                        if !goal::wait(wait_ms, cancel) {
                            if let Some(active) = session.goal.as_mut() {
                                active.state.status = goal::GoalStatus::Paused;
                                active.save_if_enabled();
                            }
                            final_status = goal::GoalStatus::Paused;
                            break;
                        }
                    }
                    goal::IterationOutcome::RunReview {
                        review_prompt,
                        summary,
                        evidence,
                        round,
                    } => {
                        if !jsonl {
                            eprintln!("[goal] running independent diff review (round {round})...");
                        }
                        let mut review_events =
                            TurnOutput::new(&mut out, mode, session.next_turn());
                        match session.run_goal_review(
                            selection,
                            &review_prompt,
                            cancel,
                            &mut review_events,
                        ) {
                            Ok(verdict) => {
                                if let Some(traj_path) = export_trajectories {
                                    let verdict_label = match &verdict {
                                        goal::ReviewVerdict::Pass(_) => "pass",
                                        goal::ReviewVerdict::NeedsWork(_) => "needs_work",
                                    };
                                    append_goal_trajectory_row(
                                        traj_path,
                                        &mut traj_first_write,
                                        &serde_json::json!({
                                            "kind": "goal_qa_review",
                                            "session_id": session.goal.as_ref().map(|g| g.state.session_id.as_str()),
                                            "objective": objective,
                                            "round": round,
                                            "qa": session.goal.as_ref().is_some_and(|g| g.state.config.qa_review),
                                            "verdict": verdict_label,
                                            "model": selection.profile.model,
                                            "messages": session.last_review_messages,
                                        }),
                                    );
                                }
                                let decision = {
                                    let active = session.goal.as_mut().expect("goal active");
                                    goal::evaluate_review(
                                        active, &workspace, verdict, summary, evidence,
                                    )
                                };
                                match decision {
                                    goal::ReviewOutcome::Accepted { notice } => {
                                        if !jsonl {
                                            eprintln!("[goal] {notice}");
                                        }
                                        final_status = goal::GoalStatus::Done;
                                        break;
                                    }
                                    goal::ReviewOutcome::NeedsWork {
                                        next_prompt,
                                        notice,
                                    } => {
                                        if !jsonl {
                                            eprintln!("[goal] {notice}");
                                        }
                                        pending_prompt = Some(next_prompt);
                                    }
                                }
                            }
                            Err(err) if err.code == "cancelled" => {
                                if let Some(active) = session.goal.as_mut() {
                                    active.state.status = goal::GoalStatus::Paused;
                                    active.save_if_enabled();
                                }
                                final_status = goal::GoalStatus::Paused;
                                break;
                            }
                            Err(_) => {
                                if let Some(active) = session.goal.as_mut() {
                                    active.state.status = goal::GoalStatus::Done;
                                    active.state.final_summary = Some(summary);
                                    active.state.final_evidence = evidence;
                                    active.save_if_enabled();
                                }
                                final_status = goal::GoalStatus::Done;
                                break;
                            }
                        }
                    }
                    goal::IterationOutcome::Finished { status, notice } => {
                        if !jsonl {
                            eprintln!("[goal] {notice}");
                        }
                        final_status = status;
                        break;
                    }
                }
            }
        }
    }

    // The run cannot be resumed, so what it recorded for rewinds has no use left.
    if let Some(id) = &rewinds {
        rewind::delete_for_session(id);
    }
    let done_turn = session.next_turn();
    if let Some(active) = &session.goal {
        if jsonl {
            let mut done_out = TurnOutput::new(&mut out, OutputMode::Jsonl, done_turn);
            let _ = done_out.event(
                "goal.completed",
                serde_json::json!({
                    "status": final_status.label(),
                    "iterations": active.state.iteration,
                    "elapsed_ms": active.state.elapsed_ms,
                    "handoffs": active.state.handoffs,
                    "summary": active.state.final_summary,
                    "blocked_reason": active.state.blocked_reason,
                }),
            );
        } else {
            eprintln!("\n{}", active.state.format_status());
        }
    }

    match final_status {
        goal::GoalStatus::Done => Ok(()),
        goal::GoalStatus::Paused | goal::GoalStatus::Cancelled => Err(CliError {
            code: 130,
            message: if jsonl {
                String::new()
            } else {
                "Goal paused.".to_owned()
            },
        }),
        other => Err(CliError {
            code: 1,
            message: if jsonl {
                String::new()
            } else {
                format!("Goal stopped with status: {}.", other.label())
            },
        }),
    }
}

fn run_eval(args: Args) -> Result<(), CliError> {
    let suite_path = match (args.suite, args.positionals.as_slice()) {
        (Some(path), [_]) => path,
        (None, [_, positional]) => PathBuf::from(positional),
        (Some(_), [_, ..]) => {
            return Err(CliError::usage(
                "Pass the suite either as --suite FILE or as a positional argument, not both.",
            ));
        }
        _ => {
            return Err(CliError::usage(
                "Use turnq eval --suite FILE [--repo DIR] [--adapter NAME] [--check CMD] [--out FILE].",
            ));
        }
    };
    if args.json && args.jsonl {
        return Err(CliError::usage(
            "Choose either --json or --jsonl for turnq eval, not both.",
        ));
    }
    if args.scale.is_some() && args.adapter.is_none() && args.paired.is_none() {
        return Err(CliError::usage(
            "--scale requires --adapter NAME or --paired ARM_A,ARM_B.",
        ));
    }
    if args.adapter.is_some() && args.paired.is_some() {
        return Err(CliError::usage(
            "Use either --adapter or --paired, not both.",
        ));
    }
    let paired = args
        .paired
        .as_deref()
        .map(eval::PairedArms::parse)
        .transpose()
        .map_err(CliError::usage)?;
    if args.order.is_some() && paired.is_none() {
        return Err(CliError::usage("--order requires --paired ARM_A,ARM_B."));
    }
    let config = Config::load(args.config).map_err(CliError::usage)?;
    let name = config
        .initial_profile(args.profile.as_deref())
        .map_err(CliError::usage)?;
    let mut selection = Selection::new(&config, name).map_err(CliError::usage)?;
    if let Some(thinking) = args.think {
        selection.thinking = thinking;
    }
    if let Some(context) = args.context {
        selection
            .set_context_tokens(context)
            .map_err(CliError::usage)?;
    }
    if let Some(doc_packs) = args.doc_packs {
        selection.doc_packs_override = Some(doc_packs);
    }
    if let Some(nav_mode) = args.nav_mode {
        selection.nav_policy_override = Some(nav_mode);
    }
    let cancel = cancel_token()?;
    let mut session = Session::new();
    session.mcp_read_only = true;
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
    } else if paired.is_some() {
        if let Some(scale) = args.scale {
            if !scale.is_finite() || !(0.0..=2.0).contains(&scale) {
                return Err(CliError::usage(
                    "Adapter scale must be finite and between 0 and 2.",
                ));
            }
            selection.adapter = Some(config::AdapterSelection {
                alias: String::new(),
                scale,
            });
        }
    }

    let options = eval::EvalOptions {
        suite_path,
        repo_path: args.repo,
        k: args.k.unwrap_or(1),
        extra_checks: args.checks,
        allow_test_edits: args.allow_test_edits,
        check_timeout_secs: args
            .check_timeout
            .unwrap_or(eval::DEFAULT_CHECK_TIMEOUT_SECS),
        max_steps: args.max_steps,
        max_generated_tokens: args.max_generated_tokens,
        doc_packs: selection.doc_packs_override.clone(),
        nav_policy: selection.nav_policy_override,
        paired,
        order: args.order.unwrap_or_default(),
        require_complete_pairs: args.require_complete_pairs,
        jsonl: args.jsonl,
        out_path: args.out,
        attempts_out_path: args.attempts_out,
        baseline_path: args.baseline,
        export_traces_path: args.export_traces,
        export_trajectories_path: args.export_trajectories,
        max_trace_chars: args
            .max_trace_chars
            .unwrap_or(eval::DEFAULT_MAX_TRACE_CHARS),
        min_net: args.min_net,
        no_regressions: args.no_regressions,
    };

    let report =
        eval::run(&mut session, &selection, &options, &cancel).map_err(CliError::runtime)?;

    if args.json {
        write_pretty_json(&report)?;
    } else if !args.jsonl {
        print!("{}", eval::render_summary(&report));
    }

    eval::check_gates_strict(
        &report,
        options.min_net,
        options.no_regressions,
        options.require_complete_pairs,
    )
    .map_err(CliError::runtime)?;
    Ok(())
}

fn run_install(args: Args) -> Result<(), CliError> {
    if args.list {
        print!("{}", install::render_catalog());
        return Ok(());
    }
    let [_, spec] = args.positionals.as_slice() else {
        return Err(CliError::usage(
            "Use `turnq install kern@35B`, `turnq install kern@27B`, or `turnq install --list`.",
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
    } else if res.core_release.is_some() || !res.installed_adapters.is_empty() {
        println!(
            "Installed bundle '{}' as profile '{}'",
            res.model_or_adapter, res.profile_name
        );
        if let Some(core_rel) = &res.core_release {
            println!("  core:     {} ({})", core_rel, res.artifact_path.display());
        } else {
            println!("  core:     {}", res.artifact_path.display());
        }
        if let Some(engram) = &res.engram_path {
            println!("  engram:   {}", engram.display());
        }
        if !res.installed_adapters.is_empty() {
            println!("  adapters: {}", res.installed_adapters.join(", "));
        }
        println!(
            "  sha256:   {}\n  config:   {}\n\nStart chatting with:\n  turnq --profile {}",
            res.sha256,
            res.config_path.display(),
            res.profile_name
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

fn write_pretty_json<T: serde::Serialize>(value: &T) -> Result<(), CliError> {
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, value)
        .map_err(|error| CliError::runtime(error.to_string()))?;
    out.write_all(b"\n")?;
    Ok(())
}

fn run_login(args: Args) -> Result<(), CliError> {
    if args.positionals.len() > 1 {
        return Err(CliError::usage(
            "Use turnq login [--portal URL] [--no-open] [--json].",
        ));
    }
    let cancel = cancel_token()?;
    let res = portal::login(
        &portal::LoginOptions {
            portal_override: args.portal,
            no_open: args.no_open,
            json: args.json,
        },
        &cancel,
    )
    .map_err(CliError::runtime)?;
    if args.json {
        write_pretty_json(&res)?;
    } else {
        print!("{}", portal::render_login_summary(&res));
    }
    Ok(())
}

fn run_logout(args: Args) -> Result<(), CliError> {
    if args.positionals.len() > 1 {
        return Err(CliError::usage("Use turnq logout [--json]."));
    }
    let res = portal::logout().map_err(CliError::runtime)?;
    if args.json {
        write_pretty_json(&res)?;
    } else if res.was_logged_in {
        println!(
            "Logged out from MoxxyLabs (removed {}).",
            res.credentials_path
        );
    } else {
        println!("Already logged out.");
    }
    Ok(())
}

fn run_whoami(args: Args) -> Result<(), CliError> {
    if args.positionals.len() > 1 {
        return Err(CliError::usage("Use turnq whoami [--json]."));
    }
    let res = portal::whoami().map_err(CliError::runtime)?;
    if args.json {
        write_pretty_json(&res)?;
    } else {
        print!("{}", portal::render_whoami(&res));
    }
    Ok(())
}

fn print_pull_ready_footer(config_path: &std::path::Path, profile: Option<&str>) {
    if let Some(prof) = profile {
        println!(
            "\nConfigured TurnQ profile '{}' in {}",
            prof,
            config_path.display()
        );
        if embedded_engine::supported_on_this_platform()
            || engine_install::available("llama-server")
        {
            println!("Ready! Start coding locally with:\n  turnq");
        } else {
            println!(
                "One last step: install llama.cpp once:\n  {}\nThen start coding locally with:\n  turnq",
                engine_install::install_hint()
            );
        }
        println!(
            "\nHow your local engine runs:\n  • Pre-warms in background on open (live progress shown in chat).\n  • Context is auto-sized for your laptop RAM to prevent swap.\n  • Stops when the last TurnQ window closes, and after 30m idle.\n  • Manage anytime with `turnq engine status`, `turnq engine stop`, or `/engine stop`."
        );
    } else {
        println!(
            "\nAdapter saved. Pull a matching base model (`turnq pull kern-27b-v0.1`) or run `turnq` to chat."
        );
    }
}

fn run_pull(args: Args) -> Result<(), CliError> {
    let [_, spec] = args.positionals.as_slice() else {
        return Err(CliError::usage(
            "Use `turnq pull <slug[@version]> [--portal URL] [--dir PATH] [--no-base] [--json]`.",
        ));
    };
    let cancel = cancel_token()?;
    let res = portal::adapter_pull(
        &portal::PullOptions {
            spec: spec.clone(),
            portal_override: args.portal,
            dir: args.dir,
            pull_base: !args.no_base,
            json: args.json,
        },
        &cancel,
    )
    .map_err(CliError::runtime)?;
    let configured_profile = config::resolve_path(args.config).ok().and_then(|cfg_path| {
        install::register_pulled_result(&cfg_path, &res)
            .ok()
            .flatten()
            .map(|p| (cfg_path, p))
    });
    if args.json {
        write_pretty_json(&res)?;
    } else {
        print!("{}", portal::render_pull_summary(&res));
        match configured_profile {
            Some((cfg_path, prof)) => print_pull_ready_footer(&cfg_path, Some(&prof)),
            None => print_pull_ready_footer(std::path::Path::new(""), None),
        }
    }
    Ok(())
}

fn run_adapter(args: Args) -> Result<(), CliError> {
    match args.positionals.as_slice() {
        [_, action] if action == "list" => {
            if args.dir.is_some() {
                return Err(CliError::usage("--dir is only valid with turnq adapter pull."));
            }
            if args.no_base {
                return Err(CliError::usage(
                    "--no-base is only valid with turnq pull or turnq adapter pull.",
                ));
            }
            let catalog =
                portal::adapter_list(args.portal.as_deref()).map_err(CliError::runtime)?;
            if args.json {
                write_pretty_json(&catalog)?;
            } else {
                print!("{}", portal::render_catalog_table(&catalog));
            }
            Ok(())
        }
        [_, action, spec] if action == "pull" => {
            let cancel = cancel_token()?;
            let res = portal::adapter_pull(
                &portal::PullOptions {
                    spec: spec.clone(),
                    portal_override: args.portal,
                    dir: args.dir,
                    pull_base: !args.no_base,
                    json: args.json,
                },
                &cancel,
            )
            .map_err(CliError::runtime)?;
            let configured_profile = config::resolve_path(args.config)
                .ok()
                .and_then(|cfg_path| {
                    install::register_pulled_result(&cfg_path, &res)
                        .ok()
                        .flatten()
                        .map(|p| (cfg_path, p))
                });
            if args.json {
                write_pretty_json(&res)?;
            } else {
                print!("{}", portal::render_pull_summary(&res));
                if let Some((cfg_path, prof)) = configured_profile {
                    print_pull_ready_footer(&cfg_path, Some(&prof));
                }
            }
            Ok(())
        }
        _ => Err(CliError::usage(
            "Use `turnq adapter list [--portal URL] [--json]` or `turnq adapter pull <slug[@version]> [--portal URL] [--dir PATH] [--no-base] [--json]`.",
        )),
    }
}

/// Adds the LoRA a pack pulled with `--with-lora` to the config, so it is mounted.
fn register_pack_loras(packs: &[portal::PackPullResult]) {
    let Ok(cfg_path) = config::resolve_path(None) else {
        return;
    };
    for lora in packs.iter().filter_map(|pack| pack.lora_pull.as_deref()) {
        if let Err(err) = install::register_pulled_result(&cfg_path, lora) {
            eprintln!(
                "{}@{} was downloaded but not added to your config: {err}",
                lora.slug, lora.version
            );
        }
    }
}

fn run_pack_cli(raw: &[&str]) -> Result<(), CliError> {
    if raw
        .first()
        .is_some_and(|a| matches!(*a, "-h" | "--help" | "help"))
        || raw.iter().any(|a| matches!(*a, "-h" | "--help"))
    {
        if let Some(help) = cli_help::command_help("pack") {
            println!("{help}");
        }
        return Ok(());
    }
    let (sub, rest) = match raw {
        [] => ("list", &[][..]),
        [first, ..] if first.starts_with('-') => ("list", raw),
        [first, tail @ ..] => (*first, tail),
    };
    let as_json = rest.iter().any(|a| *a == "--json");

    match sub {
        "list" => {
            let mut remote = false;
            let mut portal_override: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i] {
                    "--json" => {}
                    "--remote" => remote = true,
                    "--portal" => {
                        i += 1;
                        portal_override = Some(
                            rest.get(i)
                                .ok_or_else(|| CliError::usage("--portal requires a URL."))?
                                .to_string(),
                        );
                    }
                    other => {
                        return Err(CliError::usage(format!(
                            "Unknown option {other:?} for `turnq pack list`."
                        )));
                    }
                }
                i += 1;
            }
            if remote {
                let packs =
                    portal::pack_list(portal_override.as_deref()).map_err(CliError::runtime)?;
                if as_json {
                    write_pretty_json(&packs)?;
                } else if packs.is_empty() {
                    println!("No signed Foundry Doc Packs published in the registry catalog.");
                } else {
                    println!("Registry Foundry Doc Packs ({} available):", packs.len());
                    for rel in &packs {
                        let eco = if rel.ecosystem.is_empty() {
                            "any"
                        } else {
                            rel.ecosystem.as_str()
                        };
                        let range = rel
                            .semver_range
                            .as_deref()
                            .map(|r| format!(" ({r})"))
                            .unwrap_or_default();
                        println!(
                            "  - {:<24} {:<10} [{}] {}{}",
                            rel.slug, rel.version, eco, rel.name, range
                        );
                    }
                }
            } else {
                let packs = foundry_packs::list_pack_summaries();
                if as_json {
                    write_pretty_json(&packs)?;
                } else {
                    println!(
                        "Installed Foundry Doc Packs ({} available, 0 GPU):",
                        packs.len()
                    );
                    if packs.is_empty() {
                        println!(
                            "  No local packs installed. Doc packs are distributed as Ed25519-signed registry releases\n  (pulled with `turnq pull <model>`, or on demand via `turnq pack sync` / `turnq pack pull <slug>`)."
                        );
                    }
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
                            .map(|l| format!("  lora: {}", l.spec()))
                            .unwrap_or_default();
                        let triggers = if !p.packages.is_empty() {
                            p.packages.join(", ")
                        } else {
                            p.files.join(", ")
                        };
                        println!(
                            "  - {:<14} {:<30} {:>2} cards  [{}/{}]  {}{}{}",
                            p.name, p.title, p.cards_count, p.source, eco, triggers, range, lora
                        );
                    }
                }
            }
            Ok(())
        }
        "pull" => {
            let mut spec: Option<String> = None;
            let mut portal_override: Option<String> = None;
            let mut with_lora = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i] {
                    "--json" => {}
                    "--with-lora" => with_lora = true,
                    "--portal" => {
                        i += 1;
                        portal_override = Some(
                            rest.get(i)
                                .ok_or_else(|| CliError::usage("--portal requires a URL."))?
                                .to_string(),
                        );
                    }
                    flag if flag.starts_with('-') => {
                        return Err(CliError::usage(format!(
                            "Unknown option {flag:?} for `turnq pack pull`."
                        )));
                    }
                    pos => {
                        if spec.is_some() {
                            return Err(CliError::usage(
                                "Pass a single pack slug to `turnq pack pull <slug[@version]>`.",
                            ));
                        }
                        spec = Some(pos.to_owned());
                    }
                }
                i += 1;
            }
            let spec = spec.ok_or_else(|| {
                CliError::usage(
                    "Use `turnq pack pull <slug[@version]> [--portal URL] [--with-lora] [--json]`.",
                )
            })?;
            let cancel = cancel_token()?;
            let res = portal::pack_pull(
                &portal::PackPullOptions {
                    spec,
                    portal_override,
                    with_lora,
                    json: as_json,
                },
                &cancel,
            )
            .map_err(CliError::runtime)?;
            register_pack_loras(std::slice::from_ref(&res));
            if as_json {
                write_pretty_json(&res)?;
            } else {
                print!("{}", portal::render_pack_pull_summary(&res));
            }
            Ok(())
        }
        "sync" => {
            let mut workspace: Option<PathBuf> = None;
            let mut portal_override: Option<String> = None;
            let mut with_lora = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i] {
                    "--json" => {}
                    "--with-lora" => with_lora = true,
                    "--portal" => {
                        i += 1;
                        portal_override = Some(
                            rest.get(i)
                                .ok_or_else(|| CliError::usage("--portal requires a URL."))?
                                .to_string(),
                        );
                    }
                    flag if flag.starts_with('-') => {
                        return Err(CliError::usage(format!(
                            "Unknown option {flag:?} for `turnq pack sync`."
                        )));
                    }
                    pos => {
                        if workspace.is_some() {
                            return Err(CliError::usage(
                                "Pass at most one workspace path to `turnq pack sync [PATH]`.",
                            ));
                        }
                        workspace = Some(PathBuf::from(pos));
                    }
                }
                i += 1;
            }
            let target = match workspace {
                Some(p) => p,
                None => env::current_dir().map_err(|e| CliError::runtime(e.to_string()))?,
            };
            let cancel = cancel_token()?;
            let res = portal::pack_sync(
                &target,
                portal_override.as_deref(),
                with_lora,
                as_json,
                &cancel,
            )
            .map_err(CliError::runtime)?;
            register_pack_loras(&res.pulled);
            if as_json {
                write_pretty_json(&res)?;
            } else {
                print!("{}", portal::render_pack_sync_summary(&res));
            }
            if !res.errors.is_empty() && res.pulled.is_empty() {
                return Err(CliError::runtime(res.errors.join("; ")));
            }
            Ok(())
        }
        "search" => {
            let mut pack_name: Option<String> = None;
            let mut top_k = 5usize;
            let mut query_parts: Vec<String> = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i] {
                    "--json" => {}
                    "--pack" | "--index" => {
                        i += 1;
                        pack_name = Some(
                            rest.get(i)
                                .ok_or_else(|| CliError::usage("--pack requires a value."))?
                                .to_string(),
                        );
                    }
                    "--top-k" => {
                        i += 1;
                        let val = rest
                            .get(i)
                            .ok_or_else(|| CliError::usage("--top-k requires a number."))?;
                        top_k = val
                            .parse::<usize>()
                            .map_err(|_| CliError::usage("--top-k must be a positive integer."))?
                            .clamp(1, 20);
                    }
                    flag if flag.starts_with('-') => {
                        return Err(CliError::usage(format!(
                            "Unknown option {flag:?} for `turnq pack search`."
                        )));
                    }
                    part => query_parts.push(part.to_owned()),
                }
                i += 1;
            }
            let query = query_parts.join(" ");
            if query.trim().is_empty() {
                return Err(CliError::usage(
                    "Use `turnq pack search <QUERY> [--pack NAME] [--top-k N] [--json]`.",
                ));
            }
            let scope: Vec<String> = pack_name.into_iter().collect();
            let hits = foundry_packs::search_packs(&scope, &query, top_k);
            if as_json {
                write_pretty_json(&hits)?;
            } else if hits.is_empty() {
                println!("No Doc Pack matches found for {query:?}.");
            } else {
                println!("{}", foundry::format_context_pack(&hits, 9_000));
            }
            Ok(())
        }
        other => Err(CliError::usage(format!(
            "Unknown pack subcommand {other:?}. Use `turnq pack --help`."
        ))),
    }
}

fn run_engine(args: Args) -> Result<(), CliError> {
    match args.positionals.as_slice() {
        [_, action] if action == "status" => {
            let st = provider::daemon::status();
            if args.json {
                write_pretty_json(&st)?;
            } else {
                print!("{}", provider::daemon::render_status(&st));
            }
            Ok(())
        }
        [_, action] if action == "stop" => {
            let res = provider::daemon::stop().map_err(CliError::runtime)?;
            if args.json {
                write_pretty_json(&res)?;
            } else {
                println!("{}", res.message);
            }
            Ok(())
        }
        [_, action] if action == "dflash" => {
            let cfg_path = config::resolve_path(args.config).map_err(CliError::usage)?;
            let loaded = Config::load(Some(cfg_path.clone())).map_err(CliError::usage)?;
            let profile_name = loaded
                .initial_profile(args.profile.as_deref())
                .map_err(CliError::usage)?
                .to_owned();
            let cancel = cancel_token()?;
            let res = install::enable_dflash2_on_profile(
                &cfg_path,
                &profile_name,
                args.dir.as_deref(),
                &cancel,
            )
            .map_err(CliError::runtime)?;
            // Stop any running resident daemon so the next turn starts with DFlash 2 immediately.
            let _ = provider::daemon::stop();
            if args.json {
                write_pretty_json(&res)?;
            } else {
                println!(
                    "Enabled DFlash 2 speculative decoding on profile '{}' ({}).",
                    res.profile, res.draft_path
                );
                println!(
                    "Restarted local engine state. Run `turnq` to chat with ~2x faster decode."
                );
            }
            Ok(())
        }
        [_, action] if action == "licenses" => {
            if args.json {
                write_pretty_json(&serde_json::json!({
                    "attribution": embedded_engine::ATTRIBUTION,
                    "licenses": embedded_engine::THIRD_PARTY_LICENSES,
                }))?;
            } else {
                print!("{}", embedded_engine::THIRD_PARTY_LICENSES);
            }
            Ok(())
        }
        [_, action, backend @ ..] if action == "install" && backend.len() <= 1 => {
            if let Some(arg) = backend.first() {
                if arg.eq_ignore_ascii_case("nvrtc") {
                    let cancel = cancel_token()?;
                    let nvrtc = embedded_engine::install_nvrtc_wheel(true, false, &cancel)
                        .map_err(CliError::runtime)?;
                    if args.json {
                        write_pretty_json(&serde_json::json!({
                            "engine": "turnq-strata",
                            "backend": "cuda-nvrtc",
                            "nvrtc": nvrtc.path,
                            "downloaded": nvrtc.downloaded,
                            "attribution": embedded_engine::ATTRIBUTION,
                        }))?;
                    } else {
                        println!(
                            "Installed NVIDIA CUDA 12.9 NVRTC for TurnQ's built-in engine:\n  {}\n  ({})",
                            nvrtc.path.display(),
                            embedded_engine::ATTRIBUTION
                        );
                    }
                    return Ok(());
                }
            } else {
                let active_uses_llama = Config::load(args.config.clone())
                    .ok()
                    .and_then(|cfg| {
                        let name = cfg
                            .initial_profile(args.profile.as_deref())
                            .ok()?
                            .to_owned();
                        let prof = cfg.profiles.get(&name)?;
                        Some(
                            prof.provider == config::ProviderKind::Llama
                                && prof
                                    .engine
                                    .as_deref()
                                    .is_some_and(|e| !embedded_engine::is_builtin_engine(e)),
                        )
                    })
                    .unwrap_or(false);
                if embedded_engine::supported_on_this_platform()
                    && !active_uses_llama
                    && engine_install::installed().is_none()
                {
                    let cancel = cancel_token()?;
                    let nvrtc = embedded_engine::ensure_nvrtc_if_nvidia(false, false, &cancel)
                        .map_err(CliError::runtime)?;
                    if args.json {
                        write_pretty_json(&serde_json::json!({
                            "engine": "turnq-strata",
                            "built_in": true,
                            "nvrtc": nvrtc.as_ref().map(|n| &n.path),
                            "downloaded": nvrtc.as_ref().is_some_and(|n| n.downloaded),
                            "attribution": embedded_engine::ATTRIBUTION,
                        }))?;
                    } else if let Some(nvrtc) = nvrtc {
                        println!(
                            "{} NVIDIA CUDA 12.9 NVRTC for TurnQ's built-in engine:\n  {}\n  ({})\n  (Pass `turnq engine install cuda|vulkan|cpu` to install optional llama.cpp instead.)",
                            if nvrtc.downloaded {
                                "Installed"
                            } else {
                                "Ready with"
                            },
                            nvrtc.path.display(),
                            embedded_engine::ATTRIBUTION
                        );
                    } else {
                        println!(
                            "TurnQ's inference engine is built in (Vulkan/CPU, zero download needed).\n  ({})\n  (Pass `turnq engine install cuda|vulkan|cpu` to install optional llama.cpp instead.)",
                            embedded_engine::ATTRIBUTION
                        );
                    }
                    return Ok(());
                }
            }
            let backend = match backend.first() {
                Some(name) => Some(engine_install::Backend::parse(name).ok_or_else(|| {
                    CliError::usage(format!(
                        "`turnq engine install` takes nvrtc, {}.",
                        engine_install::Backend::CHOICES
                    ))
                })?),
                None => None,
            };
            let cancel = cancel_token()?;
            // An explicit build replaces the one in place. Without one, an installed
            // current build is kept.
            let installed = engine_install::install(backend, backend.is_some(), &cancel)
                .map_err(CliError::runtime)?;
            if args.json {
                write_pretty_json(&installed.record)?;
            } else {
                println!(
                    "{} llama.cpp {} for {}:\n  {}",
                    if installed.downloaded {
                        "Installed"
                    } else {
                        "Kept the installed"
                    },
                    engine_install::LLAMA_VERSION,
                    installed.record.backend.label(),
                    installed.record.server.display()
                );
            }
            Ok(())
        }
        _ => Err(CliError::usage(
            "Use `turnq engine status|stop|install|dflash|licenses [--profile NAME] [--json]`.",
        )),
    }
}

fn run_doctor(args: Args) -> Result<(), CliError> {
    if args.positionals.len() > 1 {
        return Err(CliError::usage(
            "Use `turnq doctor [--config FILE] [--profile NAME] [--json]`.",
        ));
    }
    let report = doctor::run(args.config, args.profile.as_deref());
    if args.json {
        write_pretty_json(&report)?;
    } else {
        print!("{}", doctor::render(&report));
    }
    if report.ok {
        Ok(())
    } else {
        Err(CliError::runtime(""))
    }
}

fn run_models(args: Args) -> Result<(), CliError> {
    let sub: Vec<&str> = args
        .positionals
        .iter()
        .skip(1)
        .map(String::as_str)
        .collect();
    match sub.as_slice() {
        [] | ["list"] => {
            if args.keep_files || args.yes || args.dry_run {
                return Err(CliError::usage(
                    "Use `turnq models [list] [--config FILE] [--json]`.",
                ));
            }
            let report = models::list(args.config).map_err(CliError::runtime)?;
            if args.json {
                write_pretty_json(&report)?;
            } else {
                print!("{}", models::render_list(&report));
            }
            Ok(())
        }
        ["rm" | "delete", name] => {
            if args.yes || args.dry_run {
                return Err(CliError::usage(
                    "Use `turnq models rm NAME [--keep-files] [--config FILE] [--json]`.",
                ));
            }
            let res =
                models::remove(args.config, name, args.keep_files).map_err(CliError::runtime)?;
            if args.json {
                write_pretty_json(&res)?;
            } else {
                print!("{}", models::render_remove(&res));
            }
            Ok(())
        }
        ["prune"] => {
            if args.keep_files {
                return Err(CliError::usage(
                    "Use `turnq models prune [--dry-run] [--yes] [--config FILE] [--json]`.",
                ));
            }
            if args.dry_run {
                let res = models::prune(args.config, true).map_err(CliError::runtime)?;
                if args.json {
                    write_pretty_json(&res)?;
                } else {
                    print!("{}", models::render_prune(&res));
                }
                return Ok(());
            }
            if !args.yes {
                let preview =
                    models::prune(args.config.clone(), true).map_err(CliError::runtime)?;
                if preview.files.is_empty() {
                    if args.json {
                        write_pretty_json(&preview)?;
                    } else {
                        print!("{}", models::render_prune(&preview));
                    }
                    return Ok(());
                }
                if args.json || !io::stdin().is_terminal() {
                    return Err(CliError::usage(
                        "Refusing to prune without --yes in non-interactive or --json mode. Pass --dry-run to preview or --yes to delete.",
                    ));
                }
                print!("{}", models::render_prune(&preview));
                print!(
                    "Delete {} file(s) and free {}? [y/N]: ",
                    preview.files.len(),
                    models::format_bytes(preview.freed_bytes)
                );
                io::stdout().flush()?;
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                let ans = answer.trim().to_ascii_lowercase();
                if ans != "y" && ans != "yes" {
                    println!("Cancelled.");
                    return Ok(());
                }
            }
            let res = models::prune(args.config, false).map_err(CliError::runtime)?;
            if args.json {
                write_pretty_json(&res)?;
            } else {
                print!("{}", models::render_prune(&res));
            }
            Ok(())
        }
        _ => Err(CliError::usage(
            "Use `turnq models [list]`, `turnq models rm NAME [--keep-files]`, or `turnq models prune [--dry-run] [--yes]`.",
        )),
    }
}

fn run_update(args: Args) -> Result<(), CliError> {
    let check_subcmd = match args.positionals.as_slice() {
        [_] => false,
        [_, sub] if sub == "check" => true,
        _ => {
            return Err(CliError::usage(
                "Use `turnq update [check] [--check-only] [--json]`.",
            ));
        }
    };
    let cancel = cancel_token()?;
    let res = update::run(
        &update::UpdateOptions {
            check_only: args.check_only || check_subcmd,
            json: args.json,
        },
        &cancel,
    )
    .map_err(CliError::runtime)?;
    if args.json {
        write_pretty_json(&res)?;
    } else {
        print!("{}", update::render_update_result(&res));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_accepts_yolo_and_auto_approve_aliases() {
        let a = parse_args(vec![OsString::from("--yolo")]).unwrap();
        assert!(a.yolo);
        let b = parse_args(vec![
            OsString::from("run"),
            OsString::from("--auto-approve"),
            OsString::from("hello"),
        ])
        .unwrap();
        assert!(b.yolo);
        assert_eq!(b.positionals, vec!["run", "hello"]);
    }
}
