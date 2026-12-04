mod agent_jobs;
mod agent_plugin;
mod coding_tools;
mod compaction;
mod config;
mod eval;
mod events;
mod extensions;
mod foundry;
mod images;
mod install;
mod interaction;
mod managed_policy;
mod mcp;
mod plugins;
mod portal;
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
mod update;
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
       turnq eval --suite FILE [--config FILE] [--profile NAME] [--k N] [--out FILE] [--baseline FILE] [--export-traces FILE] [--min-net N] [--no-regressions] [--jsonl]
       turnq foundry init|status|install|train|promote|register-backend [OPTIONS]
       turnq login [--portal URL] [--no-open] [--json]
       turnq logout [--json]
       turnq whoami [--json]
       turnq pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
       turnq adapter list [--portal URL] [--json]
       turnq adapter pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
       turnq update [check] [--check-only] [--json]
       turnq engine status|stop|dflash [--profile NAME] [--json]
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
  --dir PATH          Target storage directory for turnq install, foundry, or adapter pull
  --engine PATH       llama-server binary path recorded in the installed profile
  --no-default        Do not set the installed profile as default_profile
  --suite FILE        Task suite JSONL/JSON for turnq eval
  --out PATH          Output report file (eval) or output directory (foundry train)
  --baseline FILE     Baseline eval_report.json for paired McNemar comparison
  --export-traces FILE Export verified passing trajectories to traces.jsonl
  --min-net N         Fail eval/promote if paired net delta is below N
  --no-regressions    Fail eval/promote if any baseline-passing task regresses
  --backend NAME      Backend for foundry (mlx-lm|cuda-trl|mock|sglang|sglang-mlx|mlx)
  --model ID          Base model ID for foundry init / register-backend
  --endpoint URL      Server endpoint URL for foundry register-backend
  --rank N            LoRA rank for foundry init (default 32)
  --recipe FILE       Path to foundry.yaml for foundry train
  --traces FILE       Path to verified traces.jsonl for foundry train
  --plugin-dir PATH   Explicit kern-foundry plugin directory
  --from-dir PATH     Install kern-foundry plugin from local directory
  --from-archive PATH Install kern-foundry plugin from offline tar archive
  --bootstrap-python  Install standalone uv (if missing) and managed Python 3.12 during foundry install
  --run-dir PATH      Completed foundry run directory for foundry promote
  --eval-report FILE  Evaluation report JSON for foundry promote
  --adapter-name NAME Adapter alias to register in config.toml on promote
  --workspace-file F  Workspace routing glob for promoted adapter (repeatable)
  --dry-run           Validate foundry recipe & traces without training
  --portal URL        MoxxyLabs Portal URL (default https://app.moxxylabs.com or TURNQ_PORTAL_URL)
  --no-open           Do not open the browser automatically during turnq login
  --no-base           Skip automatically pulling the matching base model during turnq pull
  --check-only        Check for a newer TurnQ release without installing (turnq update)
  --json              Write machine-readable JSON output (login, logout, whoami, pull, adapter, update)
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
    suite: Option<PathBuf>,
    out: Option<PathBuf>,
    baseline: Option<PathBuf>,
    export_traces: Option<PathBuf>,
    min_net: Option<i64>,
    no_regressions: bool,
    backend: Option<String>,
    model: Option<String>,
    endpoint: Option<String>,
    rank: Option<u32>,
    recipe: Option<PathBuf>,
    traces: Option<PathBuf>,
    plugin_dir: Option<PathBuf>,
    from_dir: Option<PathBuf>,
    from_archive: Option<PathBuf>,
    bootstrap_python: bool,
    run_dir: Option<PathBuf>,
    eval_report: Option<PathBuf>,
    adapter_name: Option<String>,
    workspace_files: Vec<String>,
    dry_run: bool,
    portal: Option<String>,
    no_open: bool,
    no_base: bool,
    check_only: bool,
    json: bool,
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
        | ["setup" | "install" | "run" | "verify" | "eval" | "foundry" | "resume" | "skills"
        | "plugin" | "tool" | "login" | "logout" | "whoami" | "pull" | "adapter" | "update"
        | "engine", "-h" | "--help"]
        | ["adapter", "list" | "pull", "-h" | "--help"]
        | ["engine", "status" | "stop" | "dflash", "-h" | "--help"] => {
            println!("{HELP}");
            return Ok(());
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
        Some("run" | "verify" | "eval")
    );
    let is_verify_or_eval = matches!(
        args.positionals.first().map(String::as_str),
        Some("verify" | "eval")
    );
    let is_install = args
        .positionals
        .first()
        .is_some_and(|command| command == "install");
    let is_foundry = args
        .positionals
        .first()
        .is_some_and(|command| command == "foundry");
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
    let is_portal_cmd = matches!(
        args.positionals.first().map(String::as_str),
        Some("login" | "logout" | "whoami" | "pull" | "adapter" | "update" | "engine")
    );
    if !run_or_verify
        && (args.jsonl || args.adapter.is_some() || args.scale.is_some() || args.skill.is_some())
    {
        return Err(CliError::usage(
            "--jsonl, --adapter, --scale and --skill require turnq run, turnq verify, or turnq eval.",
        ));
    }
    if !is_verify_or_eval
        && (args.k.is_some() || !args.checks.is_empty() || args.allow_test_edits || args.apply)
    {
        return Err(CliError::usage(
            "--k, --check, --allow-test-edits and --apply require turnq verify or turnq eval.",
        ));
    }
    if !is_install
        && !is_foundry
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
    if args.dir.is_some() && !is_install && !is_foundry && !is_adapter && !is_pull && !is_engine {
        return Err(CliError::usage(
            "--dir requires turnq install, turnq foundry, turnq pull, turnq adapter pull, or turnq engine dflash.",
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
    if args.json && !is_portal_cmd {
        return Err(CliError::usage(
            "--json requires turnq login, turnq logout, turnq whoami, turnq pull, turnq adapter, or turnq update.",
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
        [command, ..] if command == "eval" => run_eval(args),
        [command, ..] if command == "foundry" => run_foundry(args),
        [command, ..] if command == "login" => run_login(args),
        [command, ..] if command == "logout" => run_logout(args),
        [command, ..] if command == "whoami" => run_whoami(args),
        [command, ..] if command == "pull" => run_pull(args),
        [command, ..] if command == "adapter" => run_adapter(args),
        [command, ..] if command == "update" => run_update(args),
        [command, ..] if command == "engine" => run_engine(args),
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
                Some("--suite") if args.suite.is_none() => {
                    args.suite = Some(value("--suite")?.into());
                    continue;
                }
                Some("--out") if args.out.is_none() => {
                    args.out = Some(value("--out")?.into());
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
                Some("--min-net") if args.min_net.is_none() => {
                    let raw_n = utf8(value("--min-net")?, "Minimum net delta")?;
                    let parsed = raw_n
                        .parse::<i64>()
                        .map_err(|_| CliError::usage("--min-net must be an integer."))?;
                    args.min_net = Some(parsed);
                    continue;
                }
                Some("--no-regressions") if !args.no_regressions => {
                    args.no_regressions = true;
                    continue;
                }
                Some("--backend") if args.backend.is_none() => {
                    args.backend = Some(utf8(value("--backend")?, "Backend")?);
                    continue;
                }
                Some("--model") if args.model.is_none() => {
                    args.model = Some(utf8(value("--model")?, "Model")?);
                    continue;
                }
                Some("--endpoint") if args.endpoint.is_none() => {
                    args.endpoint = Some(utf8(value("--endpoint")?, "Endpoint")?);
                    continue;
                }
                Some("--rank") if args.rank.is_none() => {
                    let raw_r = utf8(value("--rank")?, "LoRA rank")?;
                    let parsed = raw_r
                        .parse::<u32>()
                        .map_err(|_| CliError::usage("--rank must be a positive integer."))?;
                    args.rank = Some(parsed);
                    continue;
                }
                Some("--recipe") if args.recipe.is_none() => {
                    args.recipe = Some(value("--recipe")?.into());
                    continue;
                }
                Some("--traces") if args.traces.is_none() => {
                    args.traces = Some(value("--traces")?.into());
                    continue;
                }
                Some("--plugin-dir") if args.plugin_dir.is_none() => {
                    args.plugin_dir = Some(value("--plugin-dir")?.into());
                    continue;
                }
                Some("--from-dir") if args.from_dir.is_none() => {
                    args.from_dir = Some(value("--from-dir")?.into());
                    continue;
                }
                Some("--from-archive") if args.from_archive.is_none() => {
                    args.from_archive = Some(value("--from-archive")?.into());
                    continue;
                }
                Some("--bootstrap-python") if !args.bootstrap_python => {
                    args.bootstrap_python = true;
                    continue;
                }
                Some("--run-dir") if args.run_dir.is_none() => {
                    args.run_dir = Some(value("--run-dir")?.into());
                    continue;
                }
                Some("--eval-report") if args.eval_report.is_none() => {
                    args.eval_report = Some(value("--eval-report")?.into());
                    continue;
                }
                Some("--adapter-name") if args.adapter_name.is_none() => {
                    args.adapter_name = Some(utf8(value("--adapter-name")?, "Adapter name")?);
                    continue;
                }
                Some("--workspace-file") => {
                    args.workspace_files
                        .push(utf8(value("--workspace-file")?, "Workspace file")?);
                    continue;
                }
                Some("--dry-run") if !args.dry_run => {
                    args.dry_run = true;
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

fn run_eval(args: Args) -> Result<(), CliError> {
    let suite_path = args
        .suite
        .or_else(|| args.positionals.get(1).map(PathBuf::from))
        .ok_or_else(|| {
            CliError::usage(
                "Use turnq eval --suite FILE [--profile NAME] [--k N] [--out FILE] [--baseline FILE].",
            )
        })?;
    if args.scale.is_some() && args.adapter.is_none() {
        return Err(CliError::usage("--scale requires --adapter NAME."));
    }
    let config = Arc::new(Config::load(args.config).map_err(CliError::usage)?);
    let name = config
        .initial_profile(args.profile.as_deref())
        .map_err(CliError::usage)?;
    let mut selection = Selection::new(&config, name).map_err(CliError::usage)?;
    let session = Session::new();
    if let Some(adapter) = args.adapter {
        if adapter != "off" {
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
    let options = eval::EvalOptions {
        suite_path,
        k: args.k.unwrap_or(1),
        extra_checks: args.checks,
        allow_test_edits: args.allow_test_edits,
        jsonl: args.jsonl,
        skill: args.skill,
        out_path: args.out,
        baseline_path: args.baseline,
        export_traces_path: args.export_traces,
        min_net: args.min_net,
        no_regressions: args.no_regressions,
        ..eval::EvalOptions::default()
    };
    let report =
        eval::run(Arc::clone(&config), &selection, &options, &cancel).map_err(CliError::runtime)?;
    let mut out = io::stdout().lock();
    if options.jsonl {
        serde_json::to_writer(&mut out, &report)
            .map_err(|error| CliError::runtime(error.to_string()))?;
        out.write_all(b"\n")?;
    } else {
        out.write_all(eval::render_summary(&report).as_bytes())?;
    }
    eval::check_gates(&report, options.min_net, options.no_regressions)
        .map_err(CliError::runtime)?;
    Ok(())
}

fn run_foundry(args: Args) -> Result<(), CliError> {
    let sub = args.positionals.get(1).map(String::as_str).unwrap_or("");
    let json_out = match sub {
        "init" => {
            let dir = args
                .dir
                .unwrap_or_else(|| PathBuf::from(".turnq").join("foundry").join("run-01"));
            let path = foundry::init_recipe(
                &dir,
                args.model.as_deref(),
                args.backend.as_deref(),
                args.rank,
            )
            .map_err(CliError::runtime)?;
            serde_json::json!({
                "ok": true,
                "recipe_path": path.display().to_string(),
            })
        }
        "status" => {
            let st = foundry::status(args.dir.as_deref(), args.plugin_dir.as_deref());
            serde_json::to_value(st).map_err(|e| CliError::runtime(e.to_string()))?
        }
        "install" => {
            let dest = foundry::install_plugin(
                args.from_dir.as_deref(),
                args.from_archive.as_deref(),
                args.dir.as_deref(),
            )
            .map_err(CliError::runtime)?;
            let runtime = if args.bootstrap_python {
                Some(foundry::bootstrap_python_runtime(true).map_err(CliError::runtime)?)
            } else {
                None
            };
            serde_json::json!({
                "ok": true,
                "installed_plugin_dir": dest.display().to_string(),
                "managed_python_version": foundry::MANAGED_PYTHON_VERSION,
                "runtime_bootstrap": runtime,
            })
        }
        "train" => {
            let recipe_path = args.recipe.ok_or_else(|| {
                CliError::usage(
                    "Use turnq foundry train --recipe foundry.yaml --traces traces.jsonl [--out DIR] [--backend mlx-lm|cuda-trl|mock].",
                )
            })?;
            let traces_path = args.traces.ok_or_else(|| {
                CliError::usage("turnq foundry train requires --traces traces.jsonl.")
            })?;
            let out_dir = args.out.unwrap_or_else(|| {
                recipe_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join("out")
            });
            foundry::run_train(&foundry::TrainOptions {
                recipe_path,
                traces_path,
                out_dir,
                backend_override: args.backend,
                plugin_dir: args.plugin_dir,
                dry_run: args.dry_run,
            })
            .map_err(CliError::runtime)?
        }
        "promote" => {
            let run_dir = args.run_dir.ok_or_else(|| {
                CliError::usage(
                    "Use turnq foundry promote --run-dir DIR --eval-report eval_report.json --adapter-name NAME [--baseline FILE] [--min-net N] [--no-regressions].",
                )
            })?;
            let eval_report_path = args.eval_report.ok_or_else(|| {
                CliError::usage("turnq foundry promote requires --eval-report FILE.")
            })?;
            let adapter_name = args.adapter_name.ok_or_else(|| {
                CliError::usage("turnq foundry promote requires --adapter-name NAME.")
            })?;
            let config_path = config::resolve_path(args.config).map_err(CliError::usage)?;
            let profile_name = args.profile.unwrap_or_else(|| "kern-27b".to_owned());
            let res = foundry::promote_adapter(&foundry::PromoteOptions {
                run_dir,
                eval_report_path,
                baseline_report_path: args.baseline,
                min_net: args.min_net,
                no_regressions: args.no_regressions,
                config_path,
                profile_name,
                adapter_name,
                workspace_files: args.workspace_files,
            })
            .map_err(CliError::runtime)?;
            serde_json::to_value(res).map_err(|e| CliError::runtime(e.to_string()))?
        }
        "register-backend" => {
            let backend = args.backend.ok_or_else(|| {
                CliError::usage(
                    "Use turnq foundry register-backend --backend sglang|sglang-mlx|mlx [--endpoint URL] [--model ID] [--profile NAME].",
                )
            })?;
            let config_path = config::resolve_path(args.config).map_err(CliError::usage)?;
            foundry::register_inference_backend(
                &config_path,
                &backend,
                args.profile.as_deref(),
                args.endpoint.as_deref(),
                args.model.as_deref(),
                !args.no_default,
            )
            .map_err(CliError::runtime)?
        }
        _ => {
            return Err(CliError::usage(
                "Use turnq foundry init|status|install|train|promote|register-backend. See turnq --help.",
            ));
        }
    };
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &json_out)
        .map_err(|error| CliError::runtime(error.to_string()))?;
    out.write_all(b"\n")?;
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
        if install::is_engine_on_path("llama-server") {
            println!("Ready! Start coding locally with:\n  turnq");
        } else {
            println!(
                "One last step: install llama.cpp once:\n  brew install llama.cpp\nThen start coding locally with:\n  turnq"
            );
        }
        println!(
            "\nHow your local engine runs:\n  • Pre-warms in background on open (live progress shown in chat).\n  • Context is auto-sized for your laptop RAM to prevent swap.\n  • Stays resident between sessions (<1s reopen) and auto-stops after 30m idle.\n  • Manage anytime with `turnq engine status`, `turnq engine stop`, or `/engine stop`."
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
        _ => Err(CliError::usage(
            "Use `turnq engine status|stop|dflash [--profile NAME] [--json]`.",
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
