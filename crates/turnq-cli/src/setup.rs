use crate::config::{
    loopback_url, Config, ConnectionGroup, Preset, ProviderKind, StatuslineConfig, CLOUD_PRESETS,
    LOCAL_PRESETS,
};
use crate::events::terminal_text;
use crate::install::{self, InstallOptions};
use crate::portal;
use crate::provider::{self, Backend};
use crate::{terminal, CliError};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use toml_edit::{value, Array, DocumentMut, Item, Table, TableLike};

const GROUPS: &[&str] = &[
    "Local · Private on-device AI (KERN-27B/14B, custom GGUF, local server, or demo)",
    "Cloud · Official CLIs (Claude Code, Codex) or API keys",
    "Cancel setup",
];

const KERN_LOCAL_CHOICE: &str = "KERN · Recommended local coding model (auto-tuned for your RAM)";

const KERN_MODELS: &[(&str, &str, u64, &str)] = &[
    (
        "kern@27B",
        "Q4_K_M",
        17 * 1024 * 1024 * 1024,
        "KERN-27B · Flagship Q4_K_M (16.6 GB · best for 36 GB+ RAM)",
    ),
    (
        "kern@27B",
        "Q3_K_M",
        13 * 1024 * 1024 * 1024,
        "KERN-27B · Compact Q3_K_M (13.1 GB · best for 24-32 GB RAM)",
    ),
    (
        "kern@14B",
        "Q4_K_M",
        9 * 1024 * 1024 * 1024,
        "KERN-14B · Fast Q4_K_M (8.4 GB · best for 16 GB RAM)",
    ),
];

fn host_ram_gb() -> Option<u64> {
    const GIB: u64 = 1024 * 1024 * 1024;
    provider::daemon::host_ram_bytes().map(|b| (b + (GIB / 2)) / GIB)
}

fn recommended_kern_index(ram_gb: Option<u64>) -> usize {
    match ram_gb {
        Some(gb) if gb <= 18 => 2, // KERN-14B Q4_K_M
        Some(gb) if gb <= 34 => 1, // KERN-27B Q3_K_M (24 GB & 32 GB M1 Max)
        _ => 0,                    // KERN-27B Q4_K_M (36 GB+)
    }
}

fn hardware_readiness_lines(engine: &str) -> Vec<String> {
    let ram_note = match host_ram_gb() {
        Some(gb) => {
            let ctx = provider::daemon::recommended_context_tokens(Some(17 * 1024 * 1024 * 1024));
            format!("Detected machine: {gb} GB RAM · safe default context for 27B Q4: {ctx} tokens")
        }
        None => "Safe default context: auto-sized for your laptop to prevent swapping".into(),
    };
    let engine_note = if install::is_engine_on_path(engine) {
        format!("Local engine: {engine} found on PATH (ready)")
    } else {
        format!("Local engine: {engine} not found yet (install once: brew install llama.cpp)")
    };
    vec![
        ram_note,
        engine_note,
        "Local daemon: pre-warms when TurnQ opens, stays warm for <1s reopen, auto-stops after 30m idle."
            .into(),
    ]
}

fn format_kern_model_choices(ram_gb: Option<u64>) -> Vec<String> {
    let rec = recommended_kern_index(ram_gb);
    KERN_MODELS
        .iter()
        .enumerate()
        .map(|(i, (_, _, size_bytes, base))| {
            let ctx = provider::daemon::recommended_context_tokens_for_ram(
                ram_gb.map(|g| g * 1024 * 1024 * 1024),
                Some(*size_bytes),
            );
            let ctx_k = ctx / 1024;
            if i == rec {
                format!("{base} · {ctx_k}K ctx  [Recommended]")
            } else {
                format!("{base} · {ctx_k}K ctx")
            }
        })
        .collect()
}

enum Step {
    Group,
    KernModel,
    KernSource,
    KernFile,
    KernEngine,
    KernReview,
    Presets,
    Engine,
    Gguf,
    Adapter,
    Endpoint,
    Model,
    KeyVariable,
    Reasoning,
    Review,
}

struct KernSetup {
    spec: &'static str,
    quant: &'static str,
    approx_bytes: u64,
    label: &'static str,
    from_file: Option<PathBuf>,
    engine: String,
}

impl Default for KernSetup {
    fn default() -> Self {
        Self {
            spec: KERN_MODELS[0].0,
            quant: KERN_MODELS[0].1,
            approx_bytes: KERN_MODELS[0].2,
            label: KERN_MODELS[0].3,
            from_file: None,
            engine: "llama-server".into(),
        }
    }
}

enum SetupOutcome {
    Standard(Answers),
    KernInstall(KernSetup),
}

struct Answers {
    preset: Preset,
    engine: String,
    gguf: String,
    adapter: String,
    base_url: String,
    model: String,
    key_variable: String,
    include_reasoning: bool,
}

impl Answers {
    fn for_preset(preset: Preset) -> Self {
        Self {
            preset,
            engine: preset
                .kind
                .cli()
                .map_or_else(|| "llama-server".to_owned(), |(name, _)| name.to_owned()),
            gguf: String::new(),
            adapter: String::new(),
            base_url: preset.endpoint.to_owned(),
            model: preset.model.to_owned(),
            key_variable: preset.api_key_env.to_owned(),
            include_reasoning: matches!(
                preset.kind,
                ProviderKind::Llama
                    | ProviderKind::LocalCompatible
                    | ProviderKind::OpenAi
                    | ProviderKind::Codex
                    | ProviderKind::ClaudeCode
            ),
        }
    }
}

pub(crate) fn has_terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal() && io::stderr().is_terminal()
}

pub(crate) fn run(
    path: PathBuf,
    requested: Option<&str>,
) -> Result<Option<(Config, String)>, CliError> {
    run_wizard(path, requested, None)
}

pub(crate) fn run_group(
    path: PathBuf,
    group: ConnectionGroup,
) -> Result<Option<(Config, String)>, CliError> {
    run_wizard(path, None, Some(group))
}

fn run_wizard(
    path: PathBuf,
    requested: Option<&str>,
    group: Option<ConnectionGroup>,
) -> Result<Option<(Config, String)>, CliError> {
    if !has_terminal() {
        return Err(CliError::usage("turnq setup requires an interactive terminal. See docs/setup.md for manual configuration."));
    }
    if requested.is_some_and(|name| !valid_profile_name(name)) {
        return Err(CliError::usage(
            "Profile names may use letters, digits, hyphens, and underscores.",
        ));
    }
    let original = read_target(&path)?;
    let mut document = match original.as_deref() {
        Some(source) => source.parse::<DocumentMut>().map_err(|_| {
            CliError::usage("The existing configuration is invalid TOML. Fix it or select another --config path.")
        })?,
        None => "schema = 1\n".parse().expect("valid configuration template"),
    };
    if document.get("schema").and_then(Item::as_integer) != Some(1) {
        return Err(CliError::usage(
            "Setup requires an existing configuration with schema = 1.",
        ));
    }
    if let Some(name) = requested {
        if document
            .get("profiles")
            .and_then(Item::as_table_like)
            .is_some_and(|profiles| profiles.contains_key(name))
        {
            return Err(CliError::usage(format!(
                "Profile {name:?} already exists. Choose a new --profile name."
            )));
        }
    }

    let action = if original.is_some() {
        "Add a profile"
    } else {
        "First-run setup"
    };
    let view = if terminal::enabled() {
        Some(terminal::SetupView::open(action)?)
    } else {
        eprintln!(
            "\nTurnQ  ·  {action}\n{}",
            terminal_text(&path.display().to_string())
        );
        eprintln!("Enter :back to go back or :cancel to leave setup.");
        None
    };
    let guidance = guide(view.as_ref(), &path, &document, requested, group);
    drop(view);
    let outcome = match guidance {
        Ok(Some(outcome)) => outcome,
        Ok(None) => {
            eprintln!("Setup cancelled.");
            return Ok(None);
        }
        Err(error) if error.kind() == io::ErrorKind::Interrupted => {
            eprintln!("Setup cancelled.");
            return Ok(None);
        }
        Err(error) => return Err(error.into()),
    };
    match outcome {
        SetupOutcome::Standard(answers) => {
            let name = add_profile(&mut document, requested, answers).map_err(CliError::usage)?;
            let config = save(&path, original.as_deref(), &document, &name)?;
            eprintln!(
                "Saved profile {name:?} in {}.",
                terminal_text(&path.display().to_string())
            );
            Ok(Some((config, name)))
        }
        SetupOutcome::KernInstall(kern) => {
            let cancel = AtomicBool::new(false);
            let (config, name) = complete_kern_setup(&path, requested, &kern, &cancel)?;
            eprintln!(
                "\nInstalled KERN profile {name:?} in {}.",
                terminal_text(&path.display().to_string())
            );
            eprintln!("How your local engine works:");
            eprintln!(
                "  • Pre-warms automatically when TurnQ opens (live progress shown in chat)."
            );
            eprintln!(
                "  • Stays resident between sessions (<1s reopen) and auto-stops after 30m idle."
            );
            eprintln!("  • Manage RAM anytime with `/engine status`, `/engine stop`, or `turnq engine stop`.");
            eprintln!("  • Add domain VELM adapters anytime with `turnq pull mod-nextjs16-27b` (or `turnq adapter list`).");
            if !install::is_engine_on_path(&kern.engine) {
                eprintln!(
                    "\nOne last step before chatting: `{}` was not found on PATH.\nInstall llama.cpp once with:\n  brew install llama.cpp\nThen start TurnQ with:\n  turnq",
                    kern.engine
                );
                return Ok(None);
            }
            Ok(Some((config, name)))
        }
    }
}

fn complete_kern_setup(
    config_path: &Path,
    requested: Option<&str>,
    kern: &KernSetup,
    cancel: &AtomicBool,
) -> Result<(Config, String), CliError> {
    if kern.from_file.is_none() {
        let needs_login = match portal::whoami() {
            Ok(w) => !w.authenticated || w.expired,
            Err(_) => true,
        };
        if needs_login {
            eprintln!(
                "\nAuthenticating with MoxxyLabs Private Registry ({}) ...",
                portal::DEFAULT_PORTAL_URL
            );
            portal::login(
                &portal::LoginOptions {
                    portal_override: None,
                    no_open: false,
                    json: false,
                },
                cancel,
            )
            .map_err(CliError::runtime)?;
        }
    }
    let installed = install::run(
        &InstallOptions {
            spec: kern.spec.to_owned(),
            config_path: config_path.to_path_buf(),
            profile_override: requested.map(str::to_owned),
            quant: Some(kern.quant.to_owned()),
            dir: None,
            from_file: kern.from_file.clone(),
            engine: Some(kern.engine.clone()),
            set_default: true,
        },
        cancel,
    )
    .map_err(CliError::runtime)?;
    let config = Config::load(Some(config_path.to_path_buf())).map_err(CliError::runtime)?;
    Ok((config, installed.profile_name))
}

fn guide(
    view: Option<&terminal::SetupView>,
    path: &Path,
    document: &DocumentMut,
    requested: Option<&str>,
    initial_group: Option<ConnectionGroup>,
) -> io::Result<Option<SetupOutcome>> {
    let mut answers = Answers::for_preset(LOCAL_PRESETS[0]);
    let mut kern = KernSetup::default();
    let mut group = initial_group.unwrap_or(ConnectionGroup::Local);
    let mut step = if initial_group.is_some() {
        Step::Presets
    } else {
        Step::Group
    };
    loop {
        step = match step {
            Step::Group => {
                let details = hardware_readiness_lines("llama-server");
                match choose(
                    view,
                    "1 · Choose a connection",
                    "Run 100% locally on your laptop with KERN, or connect a cloud CLI / API.",
                    &details,
                    GROUPS,
                )? {
                    Some(0) => {
                        group = ConnectionGroup::Local;
                        Step::Presets
                    }
                    Some(1) => {
                        group = ConnectionGroup::Cloud;
                        Step::Presets
                    }
                    _ => return Ok(None),
                }
            }
            Step::KernModel => {
                let ram_gb = host_ram_gb();
                let formatted = format_kern_model_choices(ram_gb);
                let mut choices: Vec<&str> = formatted.iter().map(String::as_str).collect();
                choices.push("Back");
                let details = match ram_gb {
                    Some(gb) if gb <= 18 => vec![
                        format!("Detected {gb} GB RAM: KERN-14B Q4_K_M is recommended for smooth zero-swap coding."),
                        "Context size is automatically sized to your laptop RAM.".into(),
                    ],
                    Some(gb) if gb <= 26 => vec![
                        format!("Detected {gb} GB RAM: KERN-27B Q3_K_M (32K ctx) is recommended for zero macOS swap."),
                        "KERN-27B Q4_K_M also runs cleanly with auto-sized 16K context.".into(),
                    ],
                    Some(gb) => vec![
                        format!("Detected {gb} GB RAM: KERN-27B Q4_K_M is recommended for maximum coding accuracy."),
                        "Context size is automatically tuned to your RAM to prevent disk swapping.".into(),
                    ],
                    None => vec![
                        "TurnQ automatically configures KV cache quantization and safe context limits."
                            .into(),
                    ],
                };
                match choose(
                    view,
                    "2 · Choose a local KERN model",
                    "Pick the model that best fits your laptop's unified RAM. You can add VELM adapters later.",
                    &details,
                    &choices,
                )? {
                    Some(idx) if idx < KERN_MODELS.len() => {
                        let (spec, quant, approx_bytes, label) = KERN_MODELS[idx];
                        kern.spec = spec;
                        kern.quant = quant;
                        kern.approx_bytes = approx_bytes;
                        kern.label = label;
                        Step::KernSource
                    }
                    _ => Step::Presets,
                }
            }
            Step::KernSource => match choose(
                view,
                "3 · Where should TurnQ get the model?",
                "Download directly from your MoxxyLabs account (opens browser login once), or pick a local GGUF file.",
                &[],
                &[
                    "Download from MoxxyLabs Registry (recommended · verifies integrity automatically)",
                    "Use a GGUF file already saved on this computer",
                    "Back",
                ],
            )? {
                Some(0) => {
                    kern.from_file = None;
                    if install::is_engine_on_path(&kern.engine) {
                        Step::KernReview
                    } else {
                        Step::KernEngine
                    }
                }
                Some(1) => Step::KernFile,
                _ => Step::KernModel,
            },
            Step::KernFile => {
                let current = kern
                    .from_file
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                match field(
                    view,
                    "3 · Local KERN GGUF file path",
                    "Enter the path to an existing GGUF file (integrity is verified once and cached).",
                    &current,
                    gguf_path,
                )? {
                    Some(file) => {
                        kern.from_file = Some(PathBuf::from(file));
                        if install::is_engine_on_path(&kern.engine) {
                            Step::KernReview
                        } else {
                            Step::KernEngine
                        }
                    }
                    None => Step::KernSource,
                }
            }
            Step::KernEngine => {
                let hint = if install::is_engine_on_path(&kern.engine) {
                    "llama-server was detected on PATH. Press Enter to keep it or type a custom binary path."
                } else {
                    "llama-server was not found on PATH. Install with `brew install llama.cpp`, or press Enter to continue setup first."
                };
                match field(view, "4 · Local engine (llama-server)", hint, &kern.engine, |value| {
                    let trimmed = value.trim();
                    if trimmed.is_empty() {
                        return Ok("llama-server".into());
                    }
                    engine_path(trimmed).or_else(|_| Ok(trimmed.to_owned()))
                })? {
                    Some(engine) => {
                        kern.engine = engine;
                        Step::KernReview
                    }
                    None => {
                        if kern.from_file.is_some() {
                            Step::KernFile
                        } else {
                            Step::KernSource
                        }
                    }
                }
            }
            Step::KernReview => {
                let profile_label = requested
                    .map(str::to_owned)
                    .unwrap_or_else(|| kern.spec.replace('@', "-").to_ascii_lowercase());
                let source_line = match &kern.from_file {
                    Some(file) => format!(
                        "Source: local file ({})",
                        terminal_text(&file.display().to_string())
                    ),
                    None => format!(
                        "Source: MoxxyLabs Registry ({} · {})",
                        kern.spec, kern.quant
                    ),
                };
                let safe_ctx = provider::daemon::recommended_context_tokens(Some(kern.approx_bytes));
                let ram_ctx_line = match host_ram_gb() {
                    Some(gb) => format!(
                        "Memory tuning: {gb} GB RAM -> {safe_ctx} token safe context (prevents macOS swap)"
                    ),
                    None => format!("Memory tuning: {safe_ctx} token safe context + q8_0 KV cache"),
                };
                let engine_line = if install::is_engine_on_path(&kern.engine) {
                    format!("Engine: {} (detected on PATH)", terminal_text(&kern.engine))
                } else {
                    format!(
                        "Engine: {} (install with `brew install llama.cpp` before chatting)",
                        terminal_text(&kern.engine)
                    )
                };
                let details = vec![
                    format!("Profile: {profile_label} (default) -> {}", terminal_text(&path.display().to_string())),
                    format!("Model: {}", kern.label),
                    source_line,
                    engine_line,
                    ram_ctx_line,
                    "Lifecycle: pre-warms in background on open, stays resident (<1s reopen), auto-stops after 30m idle.".into(),
                    "Tips: use `/engine status` or `/engine stop` to manage RAM; add adapters with `turnq pull mod-nextjs16-27b`.".into(),
                ];
                match choose(
                    view,
                    "Review KERN setup",
                    "Everything is tuned automatically for fast local startup (~10-25s cold, <1s warm).",
                    &details,
                    &[
                        "Install and start TurnQ",
                        "Change llama-server path",
                        "Back",
                        "Cancel setup",
                    ],
                )? {
                    Some(0) => return Ok(Some(SetupOutcome::KernInstall(kern))),
                    Some(1) => Step::KernEngine,
                    Some(3) => return Ok(None),
                    _ => {
                        if kern.from_file.is_some() {
                            Step::KernFile
                        } else {
                            Step::KernSource
                        }
                    }
                }
            }
            Step::Presets => {
                let (title, hint, presets) = if group == ConnectionGroup::Cloud {
                    (
                        "Cloud connections",
                        "Choose an official CLI or an API connection. Your provider handles plan usage or API charges.",
                        CLOUD_PRESETS,
                    )
                } else {
                    (
                        "Local connections",
                        "Choose KERN for one-click tuned local coding, or connect a custom GGUF / local server.",
                        LOCAL_PRESETS,
                    )
                };
                let mut choices: Vec<&str> = Vec::new();
                let kern_choice_idx = if group == ConnectionGroup::Local {
                    choices.push(KERN_LOCAL_CHOICE);
                    Some(0)
                } else {
                    None
                };
                let preset_offset = choices.len();
                choices.extend(presets.iter().map(|preset| preset.label));
                choices.push("Back");
                let details = if group == ConnectionGroup::Local {
                    hardware_readiness_lines("llama-server")
                } else {
                    Vec::new()
                };
                let picked = choose(view, title, hint, &details, &choices)?;
                if picked.is_some() && picked == kern_choice_idx {
                    Step::KernModel
                } else if let Some(preset) = picked
                    .and_then(|index| index.checked_sub(preset_offset))
                    .and_then(|index| presets.get(index))
                {
                    if answers.preset.kind != preset.kind {
                        answers = Answers::for_preset(*preset);
                    }
                    match preset.kind {
                        ProviderKind::Llama | ProviderKind::ClaudeCode | ProviderKind::Codex => {
                            Step::Engine
                        }
                        ProviderKind::LocalCompatible | ProviderKind::OpenAi => Step::Endpoint,
                        ProviderKind::Demo => Step::Review,
                        ProviderKind::OpenAiResponses | ProviderKind::Anthropic => Step::Model,
                        ProviderKind::Plugin => {
                            unreachable!("plugin profiles are configured separately")
                        }
                    }
                } else if initial_group.is_some() {
                    return Ok(None);
                } else {
                    Step::Group
                }
            }
            Step::Engine => {
                let kind = answers.preset.kind;
                let (label, hint) = match kind.cli() {
                    Some((_, login)) => ("2 · Official CLI path or command", login),
                    None => (
                        "2 · llama-server path or command",
                        "Use an executable path or press Enter for llama-server on PATH.",
                    ),
                };
                match field(view, label, hint, &answers.engine, engine_path)? {
                    Some(engine) => {
                        answers.engine = engine;
                        if kind.cli().is_some() {
                            Step::Model
                        } else {
                            Step::Gguf
                        }
                    }
                    None => Step::Presets,
                }
            }
            Step::Gguf => match field(
                view,
                "3 · GGUF model path",
                "Choose an existing GGUF chat model file.",
                &answers.gguf,
                gguf_path,
            )? {
                Some(gguf) => {
                    answers.gguf = gguf;
                    Step::Adapter
                }
                None => Step::Engine,
            },
            Step::Adapter => match field(
                view,
                "4 · Optional GGUF LoRA path",
                "Enter a compatible adapter for automatic use. Leave blank to skip.",
                &answers.adapter,
                |path| {
                    if path.is_empty() || path == "-" {
                        return Ok(String::new());
                    }
                    let adapter = gguf_path(path)?;
                    if adapter == answers.gguf {
                        return Err(
                            "Choose an adapter file separate from the base GGUF model.".into()
                        );
                    }
                    Ok(adapter)
                },
            )? {
                Some(adapter) => {
                    answers.adapter = adapter;
                    Step::Review
                }
                None => Step::Gguf,
            },
            Step::Endpoint => match field(
                view,
                "2 · API base URL",
                if group == ConnectionGroup::Local {
                    "Use a loopback URL such as http://127.0.0.1:1234/v1."
                } else {
                    "Use the provider's HTTPS API base URL."
                },
                &answers.base_url,
                |url| {
                    let url = validate_url(url)?;
                    if group == ConnectionGroup::Local && !loopback_url(&url) {
                        return Err("The local server URL must use loopback, such as localhost or 127.0.0.1.".into());
                    }
                    if group == ConnectionGroup::Cloud
                        && reqwest::Url::parse(&url).is_ok_and(|url| url.scheme() != "https")
                    {
                        return Err("Use an HTTPS URL for Cloud connections.".into());
                    }
                    Ok(url)
                },
            )? {
                Some(url) => {
                    answers.base_url = url;
                    Step::Model
                }
                None => Step::Presets,
            },
            Step::Model => match field(
                view,
                "3 · Model or deployment ID",
                if answers.preset.kind.cli().is_some() {
                    "Press Enter to let the official CLI choose its default model."
                } else {
                    "Enter a model ID available to your API account."
                },
                &answers.model,
                nonempty,
            )? {
                Some(model) => {
                    answers.model = model;
                    if answers.preset.kind.cli().is_some() {
                        Step::Review
                    } else {
                        Step::KeyVariable
                    }
                }
                None if answers.preset.kind.cli().is_some() => Step::Engine,
                None if !answers.preset.endpoint.is_empty() => Step::Presets,
                None => Step::Endpoint,
            },
            Step::KeyVariable => match field(
                view,
                "4 · API key variable name",
                if answers.preset.api_key_env.is_empty() {
                    "Enter a set environment variable name, or leave blank for no key."
                } else {
                    "Enter the name of the environment variable holding the API key."
                },
                &answers.key_variable,
                |name| {
                    let name = key_variable(name)?;
                    if name.is_empty() && !answers.preset.api_key_env.is_empty() {
                        return Err("Set the API key in your shell and enter its environment variable name.".into());
                    }
                    Ok(name)
                },
            )? {
                Some(variable) => {
                    answers.key_variable = variable;
                    if answers.preset.api_key_env.is_empty() {
                        Step::Review
                    } else {
                        Step::Reasoning
                    }
                }
                None => Step::Model,
            },
            Step::Reasoning => match choose(
                view,
                "5 · Provider reasoning summaries",
                "Requesting a summary may use more billable output tokens.",
                &[],
                &[
                    "Use standard provider settings",
                    "Request reasoning summaries",
                    "Back",
                ],
            )? {
                Some(0) => {
                    answers.include_reasoning = false;
                    Step::Review
                }
                Some(1) => {
                    answers.include_reasoning = true;
                    Step::Review
                }
                _ => Step::KeyVariable,
            },
            Step::Review => {
                let name = profile_name(document, requested, answers.preset);
                let mut details = vec![
                    format!(
                        "Configuration: {}",
                        terminal_text(&path.display().to_string())
                    ),
                    format!("Default profile: {name}"),
                ];
                match answers.preset.kind {
                    ProviderKind::Llama => {
                        details.push("Provider: Local GGUF (llama.cpp)".into());
                        details.push(format!("Model: {}", terminal_text(&answers.gguf)));
                        if !answers.adapter.is_empty() {
                            details.push(format!(
                                "Automatic LoRA: {}",
                                terminal_text(&answers.adapter)
                            ));
                        }
                    }
                    ProviderKind::Codex | ProviderKind::ClaudeCode => {
                        let kind = answers.preset.kind;
                        details.push(format!("Provider: {} (official CLI)", kind.label()));
                        details.push(format!("Model: {}", terminal_text(&answers.model)));
                        details.push(format!("Executable: {}", terminal_text(&answers.engine)));
                        if kind == ProviderKind::Codex {
                            details.push("Codex runs in an isolated directory and a read-only sandbox. Native read-only abilities may remain.".into());
                        }
                        details.push(kind.cli().expect("official CLI profile").1.into());
                    }
                    ProviderKind::Demo => {
                        details.push("Provider: Offline demo".into());
                        details.push("Model: Built-in deterministic replies".into());
                    }
                    kind => {
                        details.push(format!("Provider: {}", kind.label()));
                        details.push(format!("Endpoint: {}", terminal_text(&answers.base_url)));
                        details.push(format!("Model: {}", terminal_text(&answers.model)));
                        if !answers.key_variable.is_empty() {
                            details.push(format!("Key variable: {}", answers.key_variable));
                        }
                    }
                }
                if answers.include_reasoning {
                    details.push(if answers.preset.kind == ProviderKind::ClaudeCode {
                        "Reasoning: show provider activity".into()
                    } else if answers.preset.api_key_env.is_empty() {
                        "Reasoning: show provider-supplied summaries".into()
                    } else {
                        "Reasoning: request provider summaries".into()
                    });
                }
                match choose(
                    view,
                    "Review setup",
                    if group == ConnectionGroup::Cloud {
                        "Prompts will go to this provider. Your plan or API account covers usage."
                    } else {
                        "Save this profile to open a chat."
                    },
                    &details,
                    &["Save and start chat", "Back", "Cancel setup"],
                )? {
                    Some(0) => return Ok(Some(SetupOutcome::Standard(answers))),
                    Some(2) => return Ok(None),
                    _ => match answers.preset.kind {
                        ProviderKind::Llama => Step::Adapter,
                        ProviderKind::Codex | ProviderKind::ClaudeCode => Step::Model,
                        ProviderKind::Demo => Step::Presets,
                        ProviderKind::OpenAiResponses | ProviderKind::Anthropic => Step::Reasoning,
                        _ => Step::KeyVariable,
                    },
                }
            }
        };
    }
}

fn choose(
    view: Option<&terminal::SetupView>,
    label: &str,
    hint: &str,
    details: &[String],
    choices: &[&str],
) -> io::Result<Option<usize>> {
    if let Some(view) = view {
        return view.select(label, hint, details, choices);
    }
    eprintln!("{label}");
    eprintln!("{hint}");
    for detail in details {
        eprintln!("{detail}");
    }
    for (index, choice) in choices.iter().enumerate() {
        eprintln!("  {}. {choice}", index + 1);
    }
    loop {
        let Some(answer) = plain_input("Choice")? else {
            return Ok(None);
        };
        if let Ok(index) = answer.trim().parse::<usize>() {
            if (1..=choices.len()).contains(&index) {
                return Ok(Some(index - 1));
            }
        }
        eprintln!("Enter a number from 1 to {}.", choices.len());
    }
}

fn field(
    view: Option<&terminal::SetupView>,
    label: &str,
    hint: &str,
    default: &str,
    check: impl Fn(&str) -> Result<String, String>,
) -> io::Result<Option<String>> {
    let mut error = None;
    loop {
        let answer = if let Some(view) = view {
            view.read_line(label, hint, &terminal_text(default), error.as_deref())?
        } else {
            eprintln!("{hint}");
            if let Some(message) = &error {
                eprintln!("{message}");
            }
            let label = if default.is_empty() {
                label.to_owned()
            } else {
                format!("{label} [{}]", terminal_text(default))
            };
            plain_input(&label)?
        };
        let Some(answer) = answer else {
            return Ok(None);
        };
        let answer = answer.trim();
        let answer = if answer.is_empty() { default } else { answer };
        match check(answer) {
            Ok(value) => return Ok(Some(value)),
            Err(message) => error = Some(terminal_text(&message)),
        }
    }
}

fn plain_input(label: &str) -> io::Result<Option<String>> {
    eprint!("{label} > ");
    io::stderr().flush()?;
    let mut line = String::new();
    if io::stdin().read_line(&mut line)? == 0 || line.trim() == ":cancel" {
        return Err(io::ErrorKind::Interrupted.into());
    }
    Ok((line.trim() != ":back").then_some(line))
}

fn nonempty(value: &str) -> Result<String, String> {
    if value.is_empty() || value.chars().any(char::is_control) {
        return Err("Enter a model or deployment ID.".into());
    }
    Ok(value.to_owned())
}

fn validate_url(value: &str) -> Result<String, String> {
    provider::validate_backend(&Backend::OpenAi {
        base_url: value.to_owned(),
        api_key_env: None,
    })
    .map_err(|error| error.message)?;
    Ok(value.to_owned())
}

fn key_variable(name: &str) -> Result<String, String> {
    if name.is_empty() || name == "-" {
        return Ok(String::new());
    }
    if !valid_variable_name(name) || env::var_os(name).is_none_or(|value| value.is_empty()) {
        return Err(
            "Enter the name of a set environment variable, or enter - for no API key.".into(),
        );
    }
    Ok(name.to_owned())
}

fn valid_variable_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn valid_profile_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn engine_path(value: &str) -> Result<String, String> {
    let path = Path::new(value);
    let candidates = if path.components().count() == 1 {
        env::var_os("PATH")
            .map(|search| {
                env::split_paths(&search)
                    .map(|directory| directory.join(path))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        vec![path.to_owned()]
    };
    for candidate in candidates {
        if executable(&candidate) {
            return canonical_text(&candidate);
        }
        if cfg!(windows)
            && candidate.extension().is_none()
            && executable(&candidate.with_extension("exe"))
        {
            return canonical_text(&candidate.with_extension("exe"));
        }
    }
    Err("Choose an executable file or install the required command on PATH.".into())
}

fn executable(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(windows)]
    {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
    }
}

fn gguf_path(value: &str) -> Result<String, String> {
    let path = Path::new(value);
    if path.metadata().is_ok_and(|metadata| metadata.is_file()) {
        let mut signature = [0; 4];
        if File::open(path)
            .and_then(|mut file| file.read_exact(&mut signature))
            .is_ok()
            && &signature == b"GGUF"
        {
            return canonical_text(path);
        }
    }
    Err("Choose a readable model file with a GGUF header.".into())
}

fn canonical_text(path: &Path) -> Result<String, String> {
    fs::canonicalize(path)
        .map_err(|_| "Could not resolve the selected path.".to_owned())?
        .into_os_string()
        .into_string()
        .map_err(|_| "Choose a path that can be stored as UTF-8.".into())
}

fn profile_name(document: &DocumentMut, explicit: Option<&str>, preset: Preset) -> String {
    explicit.map(str::to_owned).unwrap_or_else(|| {
        free_name(
            document.get("profiles").and_then(Item::as_table_like),
            preset.name,
        )
    })
}

fn free_name(table: Option<&dyn TableLike>, base: &str) -> String {
    let occupied = |name: &str| table.is_some_and(|table| table.contains_key(name));
    if !occupied(base) {
        return base.to_owned();
    }
    (2..)
        .map(|suffix| format!("{base}-{suffix}"))
        .find(|name| !occupied(name))
        .expect("unused name")
}

fn table<'a>(document: &'a mut DocumentMut, name: &str) -> Result<&'a mut dyn TableLike, String> {
    document
        .entry(name)
        .or_insert(Item::Table(Table::new()))
        .as_table_like_mut()
        .ok_or_else(|| format!("Use a TOML table for [{name}] in the existing configuration."))
}

fn add_profile(
    document: &mut DocumentMut,
    requested: Option<&str>,
    answers: Answers,
) -> Result<String, String> {
    let name = profile_name(document, requested, answers.preset);
    let kind = answers.preset.kind;
    let mut profile = Table::new();
    profile.insert("provider", value(kind.config_id()));
    if answers.include_reasoning {
        profile.insert("include_reasoning", value(true));
    }
    match kind {
        ProviderKind::Llama => {
            let models = table(document, "models")?;
            let alias = free_name(Some(models), &format!("{name}-model"));
            let mut model = Table::new();
            model.insert("file", value(answers.gguf));
            models.insert(&alias, Item::Table(model));
            profile.insert("model", value(&alias));
            profile.insert("engine", value(answers.engine));
            if !answers.adapter.is_empty() {
                let adapters = table(document, "adapters")?;
                let adapter_alias = free_name(Some(adapters), &format!("{name}-adapter"));
                let mut adapter = Table::new();
                adapter.insert("file", value(answers.adapter));
                adapter.insert("base", value(alias));
                adapters.insert(&adapter_alias, Item::Table(adapter));
                let mut aliases = Array::new();
                aliases.push(&adapter_alias);
                profile.insert("adapters", value(aliases));
                let mut routing = Table::new();
                routing.insert("default", value(adapter_alias));
                profile.insert("lora_routing", Item::Table(routing));
            }
        }
        ProviderKind::Codex | ProviderKind::ClaudeCode => {
            profile.insert("engine", value(answers.engine));
            profile.insert("model", value(answers.model));
        }
        ProviderKind::Demo => {
            profile.insert("model", value(answers.model));
        }
        _ => {
            profile.insert("model", value(answers.model));
            profile.insert("base_url", value(answers.base_url));
            if !answers.key_variable.is_empty() {
                profile.insert("api_key_env", value(answers.key_variable));
            }
        }
    }
    let profiles = table(document, "profiles")?;
    if profiles.contains_key(&name) {
        return Err(format!("Profile {name:?} already exists."));
    }
    profiles.insert(&name, Item::Table(profile));
    replace_value(document.as_table_mut(), "default_profile", value(&name));
    Ok(name)
}

fn replace_value(table: &mut dyn TableLike, key: &str, mut item: Item) {
    if let Some(previous) = table.get(key).and_then(Item::as_value) {
        *item.as_value_mut().expect("TOML value").decor_mut() = previous.decor().clone();
    }
    table.insert(key, item);
}

pub(crate) fn update_statusline(
    path: &Path,
    update: impl FnOnce(StatuslineConfig) -> Result<(StatuslineConfig, String), String>,
) -> Result<(StatuslineConfig, String), String> {
    let original = read_target(path)
        .map_err(|error| error.to_string())?
        .ok_or("The configuration file is missing.")?;
    let mut document = original
        .parse::<DocumentMut>()
        .map_err(|_| "Fix the configuration TOML before updating the statusline.")?;
    let current = Config::from_toml(path.to_path_buf(), &original)?.statusline;
    let (prefs, notice) = update(current)?;
    let statusline = table(&mut document, "statusline")?;
    for (name, enabled) in [
        ("enabled", prefs.enabled && prefs.has_fields()),
        ("provider", prefs.provider),
        ("model", prefs.model),
        ("adapter", prefs.adapter),
        ("context", prefs.context),
        ("duration", prefs.duration),
    ] {
        replace_value(statusline, name, value(enabled));
    }
    if !prefs.segments.is_empty() || statusline.contains_key("segments") {
        let segments: toml_edit::Array = prefs.segments.iter().map(String::as_str).collect();
        replace_value(statusline, "segments", value(segments));
    }
    let content = document.to_string();
    Config::from_toml(path.to_path_buf(), &content)?;
    write_config(path, Some(&original), &content).map_err(|error| error.message)?;
    Ok((prefs, notice))
}

fn read_target(path: &Path) -> io::Result<Option<String>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() => fs::read_to_string(path).map(Some),
        Ok(_) => Err(io::Error::other(
            "Choose a regular configuration file for setup, without a symlink.",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) struct CleanupPath(PathBuf);

impl Drop for CleanupPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(crate) fn exclusive_file(path: PathBuf) -> io::Result<(File, CleanupPath)> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&path)?;
    Ok((file, CleanupPath(path)))
}

fn save(
    path: &Path,
    original: Option<&str>,
    document: &DocumentMut,
    name: &str,
) -> Result<Config, CliError> {
    let content = document.to_string();
    let config = Config::from_toml(path.to_path_buf(), &content).map_err(CliError::usage)?;
    config
        .backend(&config.profiles[name])
        .map_err(CliError::usage)?;
    write_config(path, original, &content)?;
    Ok(config)
}

fn write_config(path: &Path, original: Option<&str>, content: &str) -> Result<(), CliError> {
    let directory = path
        .parent()
        .ok_or_else(|| CliError::usage("Choose a configuration file path."))?;
    let mut lock_name = path
        .file_name()
        .ok_or_else(|| CliError::usage("Choose a configuration file name."))?
        .to_os_string();
    lock_name.push(".setup.lock");
    fs::create_dir_all(directory)?;
    let mut random = [0; 8];
    getrandom::fill(&mut random).map_err(|error| {
        CliError::runtime(format!("Cannot prepare a configuration file ({error})."))
    })?;
    let temporary_path = directory.join(format!(
        ".turnq-setup-{:016x}.tmp",
        u64::from_ne_bytes(random)
    ));
    let (mut file, temporary) = exclusive_file(temporary_path)?;
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    drop(file);

    let lock_path = directory.join(lock_name);
    let (lock_file, _lock) = exclusive_file(lock_path.clone()).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            CliError::runtime(format!("Another TurnQ process may be writing this configuration. If it ended, remove {} and retry.", lock_path.display()))
        } else {
            error.into()
        }
    })?;
    drop(lock_file);
    if read_target(path)?.as_deref() != original {
        return Err(CliError::runtime(
            "The configuration changed during the update. Retry the configuration change.",
        ));
    }
    if original.is_some() {
        fs::set_permissions(&temporary.0, fs::metadata(path)?.permissions())?;
        fs::rename(&temporary.0, path)?;
    } else {
        fs::hard_link(&temporary.0, path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGINAL: &str = "# Keep this note.\nschema = 1\ndefault_profile = \"demo\" # active\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n";

    fn demo() -> Answers {
        Answers::for_preset(LOCAL_PRESETS[2])
    }

    #[test]
    fn adds_a_distinct_default_while_preserving_profile_and_comments() {
        let mut document = ORIGINAL.parse().unwrap();
        assert_eq!(add_profile(&mut document, None, demo()).unwrap(), "demo-2");
        let serialized = document.to_string();
        assert!(serialized.contains("# Keep this note."));
        assert!(serialized.contains("default_profile = \"demo-2\" # active"));
        assert!(serialized.contains("[profiles.demo]\n"));
        assert!(serialized.contains("[profiles.demo-2]\n"));
    }

    #[test]
    fn accepts_local_http_and_cloud_https_and_discards_embedded_secrets() {
        assert!(validate_url("http://127.0.0.1:1234/v1").is_ok());
        assert!(validate_url("https://api.openai.com/v1").is_ok());
        assert!(validate_url("http://api.openai.com/v1").is_err());
        assert!(validate_url("https://example.com/v1?secret=token").is_err());
        assert!(!key_variable("sk-test-secret")
            .unwrap_err()
            .contains("sk-test-secret"));
        assert!(valid_variable_name("OPENAI_API_KEY"));
    }

    #[test]
    fn optional_adapter_links_to_the_model_and_routes_automatically() {
        let mut document = "schema = 1\n".parse().unwrap();
        add_profile(
            &mut document,
            Some("studio"),
            Answers {
                engine: "llama-server".into(),
                gguf: "base.gguf".into(),
                adapter: "adapter.gguf".into(),
                ..Answers::for_preset(LOCAL_PRESETS[0])
            },
        )
        .unwrap();
        assert_eq!(
            document["adapters"]["studio-adapter"]["base"].as_str(),
            Some("studio-model")
        );
        assert_eq!(
            document["profiles"]["studio"]["lora_routing"]["default"].as_str(),
            Some("studio-adapter")
        );
    }

    #[test]
    fn new_connection_presets_only_automatically_enable_display_only_reasoning() {
        for (preset, enabled) in [
            (LOCAL_PRESETS[0], true),
            (LOCAL_PRESETS[1], true),
            (LOCAL_PRESETS[2], false),
            (CLOUD_PRESETS[0], true),
            (CLOUD_PRESETS[1], true),
            (CLOUD_PRESETS[2], false),
            (CLOUD_PRESETS[3], false),
            (CLOUD_PRESETS[4], true),
        ] {
            assert_eq!(
                Answers::for_preset(preset).include_reasoning,
                enabled,
                "{}",
                preset.name
            );
        }
        let mut document = "schema = 1\n".parse().unwrap();
        let mut answers = Answers::for_preset(CLOUD_PRESETS[1]);
        answers.key_variable = "not-stored".into();
        add_profile(&mut document, None, answers).unwrap();
        let text = document.to_string();
        assert!(text.contains("provider = \"codex\""));
        assert!(text.contains("model = \"default\""));
        assert!(!text.contains("api_key_env") && !text.contains("not-stored"));
    }

    #[test]
    fn older_loopback_profiles_keep_remote_consent_while_local_preset_requires_loopback() {
        let path = env::temp_dir().join("turnq-config-test.toml");
        let source = |kind, endpoint| {
            format!("schema=1\n[profiles.test]\nprovider=\"{kind}\"\nmodel=\"model\"\nbase_url=\"{endpoint}\"\n")
        };
        let old = Config::from_toml(
            path.clone(),
            &source("openai-compatible", "http://127.0.0.1:8080/v1"),
        )
        .unwrap();
        assert!(old.profiles["test"].remote());
        assert_eq!(
            old.profiles["test"].connection_group(),
            ConnectionGroup::Local
        );
        let local = Config::from_toml(
            path.clone(),
            &source("local-openai-compatible", "http://127.0.0.1:8080/v1"),
        )
        .unwrap();
        assert!(!local.profiles["test"].remote());
        assert!(local.backend(&local.profiles["test"]).is_ok());
        let outside = Config::from_toml(
            path,
            &source("local-openai-compatible", "https://example.net/v1"),
        )
        .unwrap();
        assert!(outside.backend(&outside.profiles["test"]).is_err());
    }

    #[test]
    fn detects_configuration_edits_before_atomic_save() {
        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let directory = env::temp_dir().join(format!(
            "turnq-setup-test-{:016x}",
            u64::from_ne_bytes(random)
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("config.toml");
        let mut document = ORIGINAL.parse().unwrap();
        let name = add_profile(&mut document, None, demo()).unwrap();
        let changed = format!("{ORIGINAL}# Changed while setup was open.\n");
        fs::write(&path, &changed).unwrap();
        assert!(save(&path, Some(ORIGINAL), &document, &name).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), changed);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        let current = Config::load(Some(path.clone())).unwrap();
        assert_eq!(current.path(), path);
        let prefs = StatuslineConfig {
            context: true,
            model: false,
            ..StatuslineConfig::default()
        };
        current
            .update_statusline(|_| Ok((prefs, String::new())))
            .unwrap();
        let (prefs, _) = current
            .update_statusline(|mut saved| {
                assert!(saved.context);
                assert!(!saved.model);
                saved.enabled = true;
                Ok((saved, String::new()))
            })
            .unwrap();
        assert_eq!(Config::load(Some(path.clone())).unwrap().statusline, prefs);
        assert!(fs::read_to_string(&path)
            .unwrap()
            .contains("# Changed while setup was open."));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn kern_onboarding_installs_and_configures_tuned_profile() {
        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let directory = env::temp_dir().join(format!(
            "turnq-kern-onboarding-{:016x}",
            u64::from_ne_bytes(random)
        ));
        fs::create_dir(&directory).unwrap();
        let gguf = directory.join("KERN-27B-Q4_K_M.gguf");
        fs::write(&gguf, b"GGUF onboarding fixture").unwrap();
        let cfg = directory.join("config.toml");

        let kern = KernSetup {
            from_file: Some(gguf),
            ..KernSetup::default()
        };
        let cancel = AtomicBool::new(false);
        let (config, name) = complete_kern_setup(&cfg, None, &kern, &cancel).unwrap();
        assert_eq!(name, "kern-27b");
        assert_eq!(config.default_profile.as_deref(), Some("kern-27b"));
        let prof = &config.profiles["kern-27b"];
        assert!(prof.coding_tools);
        assert_eq!(prof.kv_cache_type.as_deref(), Some("q8_0"));
        assert_eq!(prof.reasoning.as_deref(), Some("off"));
        assert_eq!(prof.spec_type.as_deref(), Some("ngram-simple"));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn recommends_ram_appropriate_kern_model_and_context_labels() {
        assert_eq!(recommended_kern_index(Some(16)), 2); // 14B Q4
        assert_eq!(recommended_kern_index(Some(24)), 1); // 27B Q3
        assert_eq!(recommended_kern_index(Some(32)), 1); // 27B Q3 (stays below 21.3 GB Metal wired limit)
        assert_eq!(recommended_kern_index(Some(36)), 0); // 27B Q4
        assert_eq!(recommended_kern_index(Some(64)), 0); // 27B Q4

        let choices_24 = format_kern_model_choices(Some(24));
        assert!(choices_24[0].contains("16K ctx"));
        assert!(!choices_24[0].contains("[Recommended]"));
        assert!(choices_24[1].contains("16K ctx"));
        assert!(choices_24[1].contains("[Recommended]"));

        let choices_32 = format_kern_model_choices(Some(32));
        assert!(choices_32[0].contains("32K ctx"));
        assert!(!choices_32[0].contains("[Recommended]"));
        assert!(choices_32[1].contains("32K ctx"));
        assert!(choices_32[1].contains("[Recommended]"));

        let choices_64 = format_kern_model_choices(Some(64));
        assert!(choices_64[0].contains("64K ctx"));
        assert!(choices_64[0].contains("[Recommended]"));
    }
}
