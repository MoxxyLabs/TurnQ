use crate::config::{Config, ProviderKind};
use crate::engine_install;
use crate::events::terminal_text;
use crate::hardware::HardwareRecommendation;
use crate::install::{self, InstallOptions};
use crate::local_servers::{self, DiscoveredModel, ServerKind, ServerProbe};
use crate::ollama;
use crate::portal;
use crate::provider::{self, Backend};
use crate::{terminal, CliError};
use std::env;
use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use toml_edit::{value, DocumentMut, Item, Table, TableLike};

const KERN_MODELS: &[(&str, &str, u64, &str)] = &[
    (
        "kern@9B",
        "Q4_K_M",
        5_597 * 1024 * 1024,
        "KERN-9B · Q4_K_M with MTP (5.5 GB · 16 GB laptops without 6 GB+ GPU)",
    ),
    (
        "kern@35B",
        "UD-IQ2_XS",
        12_400 * 1024 * 1024,
        "KERN-35B · UD-IQ2_XS with MTP (12.1 GB + 10.7 GB Engram · 6-12 GB GPU or 24 GB Mac)",
    ),
    (
        "kern@35B",
        "UD-Q3_K_XL",
        18_464 * 1024 * 1024,
        "KERN-35B · UD-Q3_K_XL with MTP (18.0 GB + 10.7 GB Engram · 16-24 GB GPU or 32-36 GB Mac)",
    ),
    (
        "kern@35B",
        "UD-Q4_K_XL",
        23_931 * 1024 * 1024,
        "KERN-35B · UD-Q4_K_XL with MTP (23.4 GB + 10.7 GB Engram · 24-32 GB+ GPU or 48 GB+ Mac)",
    ),
];

/// The memory models are sized by at runtime, in GB.
fn host_ram_gb() -> Option<u64> {
    const GIB: u64 = 1024 * 1024 * 1024;
    provider::daemon::model_memory_bytes().map(|b| (b + (GIB / 2)) / GIB)
}

/// What the machine has, for display: "32 GB RAM + NVIDIA GeForce RTX 4090 (24 GB)".
fn detected_memory() -> String {
    provider::daemon::memory_summary().unwrap_or_else(|| "unknown memory".into())
}

fn recommended_kern_index_for(rec: &HardwareRecommendation) -> usize {
    KERN_MODELS
        .iter()
        .position(|(spec, quant, _, _)| {
            spec.eq_ignore_ascii_case(rec.spec) && quant.eq_ignore_ascii_case(rec.quant)
        })
        .unwrap_or(0)
}

#[cfg(test)]
fn recommended_kern_index(ram_gb: Option<u64>) -> usize {
    let rec = crate::hardware::recommend_for_ram(ram_gb.map(|g| g * crate::hardware::GIB));
    recommended_kern_index_for(&rec)
}

/// How many of the detected local servers' models the first screen lists.
const FOUND_MODELS_SHOWN: usize = 5;
const SERVER_CONTEXT_LIMIT: u32 = 32_768;
const MIN_CODING_TOOLS_CONTEXT: u32 = 8_192;

fn discovered_coding_tools(model: &DiscoveredModel) -> bool {
    model.tools
        && model
            .loaded_context
            .is_none_or(|ctx| ctx >= MIN_CODING_TOOLS_CONTEXT)
}

/// The context a model on the user's own server gets: uses the server's reported
/// loaded context when available, otherwise sized to this machine up to 32K.
fn server_context_tokens(ram_bytes: Option<u64>, model: &DiscoveredModel) -> u32 {
    if let Some(loaded) = model.loaded_context.filter(|&c| c > 0) {
        return loaded;
    }
    let sized = crate::hardware::recommended_context_tokens(
        ram_bytes,
        model.size_bytes,
        crate::hardware::ModelFamily::Other,
    )
    .min(SERVER_CONTEXT_LIMIT);
    model.max_context.map_or(sized, |max| sized.min(max))
}

fn found_model_choice(model: &DiscoveredModel) -> String {
    let server = model.kind.label();
    let name = terminal_text(&model.name);
    match model.kind {
        ServerKind::Ollama => {
            let size = model.size_bytes.unwrap_or(0) as f64 / 1e9;
            if model.tools {
                format!("{server} · {name} · {size:.1} GB, ready now")
            } else {
                format!(
                    "{server} · {name} · {size:.1} GB, chat only: this model does not call tools"
                )
            }
        }
        ServerKind::LmStudio => {
            if !model.loaded {
                if let Some(ctx) = model.loaded_context {
                    format!(
                        "{server} · {name} · {} ctx, not loaded (set context in LM Studio)",
                        crate::config::format_context_tokens(ctx)
                    )
                } else {
                    format!("{server} · {name} · not loaded (set context in LM Studio)")
                }
            } else if let Some(ctx) = model.loaded_context {
                if ctx < MIN_CODING_TOOLS_CONTEXT {
                    format!(
                        "{server} · {name} · {} ctx (raise to 8K+ for coding tools), loaded",
                        crate::config::format_context_tokens(ctx)
                    )
                } else {
                    format!(
                        "{server} · {name} · {} ctx, loaded, ready now",
                        crate::config::format_context_tokens(ctx)
                    )
                }
            } else {
                format!("{server} · {name} · loaded, ready now")
            }
        }
        ServerKind::LlamaServer => {
            if let Some(ctx) = model.loaded_context {
                if ctx < MIN_CODING_TOOLS_CONTEXT {
                    format!(
                        "{server} · {name} · {} ctx (raise to 8K+ for coding tools), ready now",
                        crate::config::format_context_tokens(ctx)
                    )
                } else {
                    format!(
                        "{server} · {name} · {} ctx, ready now",
                        crate::config::format_context_tokens(ctx)
                    )
                }
            } else {
                format!("{server} · {name} · ready now")
            }
        }
    }
}

fn hardware_readiness_lines(engine: &str, rec: &HardwareRecommendation) -> Vec<String> {
    let ram_note = match host_ram_gb() {
        Some(_) => format!(
            "Detected machine: {} · recommended: {} @ {}K ctx",
            detected_memory(),
            rec.label,
            rec.default_context_tokens / 1024
        ),
        None => "Safe default context: auto-sized for your machine to prevent swapping".into(),
    };
    let engine_note = if crate::embedded_engine::is_builtin_engine(Path::new(engine))
        && crate::embedded_engine::supported_on_this_platform()
    {
        format!("Local engine: {}", crate::embedded_engine::status_summary())
    } else if install::is_engine_on_path(engine) {
        format!("Local engine: {engine} found on PATH (ready)")
    } else if engine_install::available(engine) {
        format!("Local engine: {engine} installed by TurnQ (ready)")
    } else if engine_install::supported() {
        format!(
            "Local engine: setup downloads llama.cpp {} automatically if needed",
            engine_install::LLAMA_VERSION
        )
    } else {
        format!("Local engine: {engine} not found yet (install once: brew install llama.cpp)")
    };
    vec![ram_note, engine_note]
}

fn format_kern_model_choices_for(
    rec: &HardwareRecommendation,
    ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
) -> Vec<String> {
    let rec_idx = recommended_kern_index_for(rec);
    KERN_MODELS
        .iter()
        .enumerate()
        .map(|(i, (spec, _, size_bytes, base))| {
            let mem = crate::hardware::context_memory_for_kern(ram_bytes, primary_vram_bytes, spec);
            let family = crate::hardware::ModelFamily::from_hint(spec, Some(*size_bytes));
            let ctx = crate::hardware::recommended_context_tokens(mem, Some(*size_bytes), family);
            let ctx_k = ctx / 1024;
            if i == rec_idx {
                format!("{base} · {ctx_k}K ctx  [Recommended]")
            } else {
                format!("{base} · {ctx_k}K ctx")
            }
        })
        .collect()
}

enum Step {
    Source,
    KernModel,
    KernEngine,
    KernReview,
    Engine,
    Gguf,
    Endpoint,
    ServerModelPick,
    Model,
    KeyVariable,
    Review,
}

struct KernSetup {
    spec: &'static str,
    quant: &'static str,
    approx_bytes: u64,
    label: &'static str,
    from_file: Option<PathBuf>,
    engine: String,
    from_recommended_shortcut: bool,
}

impl KernSetup {
    fn from_index(idx: usize, from_recommended_shortcut: bool) -> Self {
        let (spec, quant, approx_bytes, label) = KERN_MODELS[idx.min(KERN_MODELS.len() - 1)];
        Self {
            spec,
            quant,
            approx_bytes,
            label,
            from_file: None,
            engine: crate::embedded_engine::default_engine_name().into(),
            from_recommended_shortcut,
        }
    }
}

impl Default for KernSetup {
    fn default() -> Self {
        Self::from_index(0, false)
    }
}

enum SetupOutcome {
    Standard(Answers),
    KernInstall(KernSetup),
}

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Gguf,
    Server,
    Discovered(ServerKind),
}

struct Answers {
    source: Source,
    engine: String,
    gguf: String,
    base_url: String,
    model: String,
    key_variable: String,
    context_tokens: Option<u32>,
    coding_tools: bool,
}

impl Answers {
    fn new(source: Source) -> Self {
        Self {
            source,
            engine: crate::embedded_engine::default_engine_name().into(),
            gguf: String::new(),
            base_url: "http://127.0.0.1:11434/v1".into(),
            model: String::new(),
            key_variable: String::new(),
            context_tokens: None,
            coding_tools: false,
        }
    }

    fn base_name(&self) -> &'static str {
        match self.source {
            Source::Gguf => "local",
            Source::Server => "local-server",
            Source::Discovered(kind) => kind.profile_base(),
        }
    }
}

fn set_server_endpoint(answers: &mut Answers, url: String) {
    if answers.base_url != url {
        answers.base_url = url;
        answers.model.clear();
        answers.key_variable.clear();
    }
}

/// The model name an Ollama profile runs on: a variant with the context the
/// profile counts on, since Ollama cuts a longer prompt to the model's own.
fn ollama_variant(answers: &Answers) -> Result<String, String> {
    let tokens = answers.context_tokens.unwrap_or(SERVER_CONTEXT_LIMIT);
    eprintln!(
        "Giving {} a {} context in Ollama (no download) ...",
        terminal_text(&answers.model),
        crate::config::format_context_tokens(tokens)
    );
    ollama::with_context(
        answers.base_url.trim_end_matches("/v1"),
        &answers.model,
        tokens,
    )
}

pub(crate) fn has_terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal() && io::stderr().is_terminal()
}

pub(crate) fn run(
    path: PathBuf,
    requested: Option<&str>,
) -> Result<Option<(Config, String)>, CliError> {
    run_wizard(path, requested)
}

/// Add a model from inside a running chat.
pub(crate) fn run_add(path: PathBuf) -> Result<Option<(Config, String)>, CliError> {
    run_wizard(path, None)
}

fn run_wizard(
    path: PathBuf,
    requested: Option<&str>,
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
        "Add a model"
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
    let guidance = guide(view.as_ref(), &path, &document, requested);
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
        SetupOutcome::Standard(mut answers) => {
            if answers.source == Source::Discovered(ServerKind::Ollama) {
                answers.model = ollama_variant(&answers).map_err(CliError::runtime)?;
            }
            let engine = (answers.source == Source::Gguf).then(|| answers.engine.clone());
            let name = add_profile(&mut document, requested, answers).map_err(CliError::usage)?;
            let config = save(&path, original.as_deref(), &document, &name)?;
            eprintln!(
                "Saved profile {name:?} in {}.",
                terminal_text(&path.display().to_string())
            );
            if engine.is_some_and(|engine| !ensure_engine(&engine)) {
                eprintln!(
                    "\nInstall llama.cpp with:\n  {}\nThen start TurnQ with:\n  turnq",
                    engine_install::install_hint()
                );
                return Ok(None);
            }
            Ok(Some((config, name)))
        }
        SetupOutcome::KernInstall(kern) => {
            let cancel = AtomicBool::new(false);
            let (config, name) = complete_kern_setup(&path, requested, &kern, &cancel)?;
            eprintln!(
                "\nInstalled KERN profile {name:?} in {}.",
                terminal_text(&path.display().to_string())
            );
            eprintln!("The model loads when TurnQ opens and leaves memory when TurnQ closes.");
            eprintln!("Free the memory sooner with /engine stop. Switch thinking with /think.");
            if !ensure_engine(&kern.engine) {
                eprintln!(
                    "\nOne last step before chatting: `{}` was not found on PATH.\nInstall llama.cpp once with:\n  {}\nThen start TurnQ with:\n  turnq",
                    kern.engine,
                    engine_install::install_hint()
                );
                return Ok(None);
            }
            Ok(Some((config, name)))
        }
    }
}

/// Whether setup can go on without asking where the engine is: built in,
/// already present, or setup downloads it at the end.
fn engine_settled(engine: &str) -> bool {
    (crate::embedded_engine::is_builtin_engine(Path::new(engine))
        && crate::embedded_engine::supported_on_this_platform())
        || engine_install::available(engine)
        || engine_install::supported()
}

/// Whether `engine` can run, after preparing built-in CUDA NVRTC or downloading llama.cpp.
fn ensure_engine(engine: &str) -> bool {
    if crate::embedded_engine::is_builtin_engine(Path::new(engine))
        && crate::embedded_engine::supported_on_this_platform()
    {
        if let Err(err) =
            crate::embedded_engine::ensure_nvrtc_if_nvidia(false, false, &AtomicBool::new(false))
        {
            eprintln!("CUDA NVRTC unavailable ({err}); built-in engine will use Vulkan fallback.");
        }
        return true;
    }
    if engine_install::available(engine) {
        return true;
    }
    if !engine_install::supported() || engine != "llama-server" {
        return false;
    }
    eprintln!();
    match engine_install::install(None, false, &AtomicBool::new(false)) {
        Ok(installed) => {
            eprintln!(
                "Installed llama.cpp {} for {}.",
                engine_install::LLAMA_VERSION,
                installed.record.backend.label()
            );
            true
        }
        Err(error) => {
            eprintln!("Could not install llama.cpp: {error}");
            false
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
                "\nAuthenticating with MoxxyLabs Registry ({}) ...",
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
) -> io::Result<Option<SetupOutcome>> {
    let rec = provider::daemon::recommended_hardware();
    let rec_idx = recommended_kern_index_for(&rec);
    let mut answers = Answers::new(Source::Gguf);
    let mut kern = KernSetup::from_index(rec_idx, true);
    let mut probed_models: Vec<String> = Vec::new();
    let mut key_from_auth_error = false;
    // An engine found on PATH or auto-installable is used as is.
    let ask_engine = !engine_settled(&answers.engine);
    let found =
        local_servers::select_top_models(local_servers::discover_local(), FOUND_MODELS_SHOWN);
    let found_choices: Vec<String> = found.iter().map(found_model_choice).collect();
    let rec_choice = format!("KERN · {}  [Recommended]", rec.label);
    let mut step = Step::Source;
    loop {
        step = match step {
            Step::Source => {
                let mut details = hardware_readiness_lines(
                    crate::embedded_engine::default_engine_name(),
                    &rec,
                );
                if !found.is_empty() {
                    let has_ollama = found.iter().any(|m| m.kind == ServerKind::Ollama);
                    let notice = if has_ollama {
                        "Local server detected. Pick one of its models to start now (no download, no account; Ollama gets a larger context variant automatically)."
                    } else {
                        "Local server detected. Pick one of its models to start now (no download, no account)."
                    };
                    details.insert(0, notice.into());
                }
                let static_choices: [&str; 5] = [
                    &rec_choice,
                    "Other KERN models · Pick another size or quantization",
                    "GGUF file · A model file already on this computer",
                    "Local or LAN server · Ollama, LM Studio or another OpenAI-compatible server",
                    "Cancel setup",
                ];
                let choices: Vec<&str> = found_choices
                    .iter()
                    .map(String::as_str)
                    .chain(static_choices)
                    .collect();
                let chosen = choose(
                    view,
                    "1 · Choose a model",
                    "Models run on this machine or on a server in your own network. Nothing goes to a cloud service.",
                    &details,
                    &choices,
                )?;
                if let Some(model) = chosen.and_then(|index| found.get(index)) {
                    return Ok(Some(SetupOutcome::Standard(Answers {
                        base_url: model.base_url.clone(),
                        model: model.name.clone(),
                        context_tokens: Some(server_context_tokens(
                            provider::daemon::model_memory_bytes(),
                            model,
                        )),
                        coding_tools: discovered_coding_tools(model),
                        ..Answers::new(Source::Discovered(model.kind))
                    })));
                }
                match chosen.map(|index| index - found.len()) {
                    Some(0) => {
                        kern = KernSetup::from_index(rec_idx, true);
                        if engine_settled(&kern.engine) {
                            Step::KernReview
                        } else {
                            Step::KernEngine
                        }
                    }
                    Some(1) => Step::KernModel,
                    Some(2) => {
                        if answers.source != Source::Gguf {
                            answers = Answers::new(Source::Gguf);
                        }
                        if ask_engine {
                            Step::Engine
                        } else {
                            Step::Gguf
                        }
                    }
                    Some(3) => {
                        if answers.source != Source::Server {
                            answers = Answers::new(Source::Server);
                        }
                        probed_models.clear();
                        key_from_auth_error = false;
                        Step::Endpoint
                    }
                    _ => return Ok(None),
                }
            }
            Step::KernModel => {
                let formatted = format_kern_model_choices_for(
                    &rec,
                    provider::daemon::host_ram_bytes(),
                    crate::gpu::primary_vram_bytes(),
                );
                let mut choices: Vec<&str> = formatted.iter().map(String::as_str).collect();
                choices.push("Back");
                let details = vec![
                    format!(
                        "Detected {}: recommended is {}.",
                        detected_memory(),
                        rec.label
                    ),
                    "Downloads resume automatically if interrupted. No per-cartridge build step."
                        .into(),
                ];
                match choose(
                    view,
                    "2 · Choose a local KERN model",
                    "Pick a model that fits your GPU VRAM (PC) or unified RAM (Mac).",
                    &details,
                    &choices,
                )? {
                    Some(idx) if idx < KERN_MODELS.len() => {
                        kern = KernSetup::from_index(idx, false);
                        if engine_settled(&kern.engine) {
                            Step::KernReview
                        } else {
                            Step::KernEngine
                        }
                    }
                    _ => Step::Source,
                }
            }
            Step::KernEngine => {
                let hint = if install::is_engine_on_path(&kern.engine) {
                    "llama-server was detected on PATH. Press Enter to keep it or type a custom binary path."
                } else if engine_install::supported() {
                    "Press Enter to let TurnQ download llama.cpp automatically, or type the path to your own llama-server."
                } else {
                    "llama-server was not found on PATH. Install with `brew install llama.cpp`, or press Enter to continue setup first."
                };
                match field(
                    view,
                    "Local engine (llama-server)",
                    hint,
                    &kern.engine,
                    |value| {
                        let trimmed = value.trim();
                        if trimmed.is_empty() {
                            return Ok("llama-server".into());
                        }
                        engine_path(trimmed).or_else(|_| Ok(trimmed.to_owned()))
                    },
                )? {
                    Some(engine) => {
                        kern.engine = engine;
                        Step::KernReview
                    }
                    None => {
                        if kern.from_recommended_shortcut {
                            Step::Source
                        } else {
                            Step::KernModel
                        }
                    }
                }
            }
            Step::KernReview => {
                let profile_label = requested
                    .map(str::to_owned)
                    .unwrap_or_else(|| kern.spec.replace('@', "-").to_ascii_lowercase());
                let ctx_mem = crate::hardware::context_memory_for_kern(
                    provider::daemon::host_ram_bytes(),
                    crate::gpu::primary_vram_bytes(),
                    kern.spec,
                );
                let safe_ctx = crate::hardware::recommended_context_tokens(
                    ctx_mem,
                    Some(kern.approx_bytes),
                    crate::hardware::ModelFamily::from_hint(kern.spec, Some(kern.approx_bytes)),
                );
                let ram_ctx_line = match host_ram_gb() {
                    Some(_) => format!(
                        "Memory: {} -> {}K context",
                        detected_memory(),
                        safe_ctx / 1024
                    ),
                    None => format!("Memory: {}K safe context + q8_0 KV cache", safe_ctx / 1024),
                };
                let engine_line = if crate::embedded_engine::is_builtin_engine(Path::new(&kern.engine))
                    && crate::embedded_engine::supported_on_this_platform()
                {
                    format!("Engine: {}", crate::embedded_engine::status_summary())
                } else if install::is_engine_on_path(&kern.engine) {
                    format!("Engine: {} (found on PATH)", terminal_text(&kern.engine))
                } else if engine_install::available(&kern.engine) {
                    format!(
                        "Engine: {} (installed by TurnQ)",
                        terminal_text(&kern.engine)
                    )
                } else if engine_install::supported() && kern.engine == "llama-server" {
                    let backend = engine_install::backend_for(crate::gpu::dedicated());
                    format!(
                        "Engine: llama.cpp {}, downloaded automatically ({} MB, for {})",
                        engine_install::LLAMA_VERSION,
                        backend.download_mb(),
                        backend.label()
                    )
                } else {
                    format!(
                        "Engine: {} (install with `brew install llama.cpp` before chatting)",
                        terminal_text(&kern.engine)
                    )
                };
                let mut details = vec![
                    format!(
                        "Profile: {profile_label} (default) -> {}",
                        terminal_text(&path.display().to_string())
                    ),
                    format!("Model: {}", kern.label),
                    engine_line,
                    ram_ctx_line,
                ];
                if kern.spec.eq_ignore_ascii_case("kern@35B") {
                    if let Some(vram) = crate::gpu::primary_vram_bytes() {
                        if (vram as f64 / crate::hardware::GIB as f64) < 22.0 {
                            if crate::embedded_engine::supported_on_this_platform() {
                                details.push(format!(
                                    "Hybrid GPU+CPU MoE: TurnQ's built-in engine keeps hot experts on your {} GB GPU and runs overflow experts in parallel on CPU.",
                                    (vram + crate::hardware::GIB / 2) / crate::hardware::GIB
                                ));
                            } else {
                                details.push(format!(
                                    "Note: KERN-35B exceeds your {} GB GPU, so part of it offloads to system RAM. KERN-9B (5.5 GB) fits fully in VRAM.",
                                    (vram + crate::hardware::GIB / 2) / crate::hardware::GIB
                                ));
                            }
                        }
                    }
                }
                match choose(
                    view,
                    "Review KERN setup",
                    "Downloads resume automatically if interrupted. Browser sign-in opens once if needed.",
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
                        if kern.from_recommended_shortcut {
                            Step::Source
                        } else {
                            Step::KernModel
                        }
                    }
                }
            }
            Step::Engine => match field(
                view,
                "2 · Local engine (llama-server)",
                "llama-server was not found on PATH. Install it with `brew install llama.cpp`, or enter the path to the executable.",
                &answers.engine,
                engine_path,
            )? {
                Some(engine) => {
                    answers.engine = engine;
                    Step::Gguf
                }
                None => Step::Source,
            },
            Step::Gguf => match field(
                view,
                if ask_engine {
                    "3 · GGUF model file"
                } else {
                    "2 · GGUF model file"
                },
                "Type or paste the path to a GGUF chat model on this computer.",
                &answers.gguf,
                gguf_path,
            )? {
                Some(gguf) => {
                    answers.gguf = gguf;
                    Step::Review
                }
                None if ask_engine => Step::Engine,
                None => Step::Source,
            },
            Step::Endpoint => match field(
                view,
                "2 · Server URL",
                "Use a loopback or LAN URL such as http://127.0.0.1:1234/v1 (LM Studio), http://127.0.0.1:11434/v1 (Ollama), or http://macbook.local:8080/v1.",
                &answers.base_url,
                validate_url,
            )? {
                Some(url) => {
                    set_server_endpoint(&mut answers, url);
                    match local_servers::probe_openai_models(&answers.base_url) {
                        ServerProbe::Models(models) => {
                            probed_models = models
                                .into_iter()
                                .filter(|m| nonempty(m).is_ok())
                                .collect();
                            key_from_auth_error = false;
                            if probed_models.is_empty() {
                                Step::Model
                            } else {
                                Step::ServerModelPick
                            }
                        }
                        ServerProbe::NeedsAuth => {
                            probed_models.clear();
                            key_from_auth_error = true;
                            Step::KeyVariable
                        }
                        ServerProbe::Unavailable => {
                            probed_models.clear();
                            key_from_auth_error = false;
                            Step::Model
                        }
                    }
                }
                None => Step::Source,
            },
            Step::ServerModelPick => {
                let display_models: Vec<String> =
                    probed_models.iter().map(|m| terminal_text(m)).collect();
                let mut choices: Vec<&str> = display_models.iter().map(String::as_str).collect();
                choices.push("Enter model name manually");
                choices.push("Back");
                match choose(
                    view,
                    "3 · Choose a model on this server",
                    "Models returned by the server's /v1/models endpoint.",
                    &[format!("Server: {}", terminal_text(&answers.base_url))],
                    &choices,
                )? {
                    Some(idx) if idx < probed_models.len() => {
                        answers.model = probed_models[idx].clone();
                        Step::Review
                    }
                    Some(idx) if idx == probed_models.len() => Step::Model,
                    _ => Step::Endpoint,
                }
            }
            Step::Model => match field(
                view,
                "3 · Model name",
                "Enter the model name the server uses, for example qwen3:14b.",
                &answers.model,
                nonempty,
            )? {
                Some(model) => {
                    answers.model = model;
                    Step::Review
                }
                None if !probed_models.is_empty() => Step::ServerModelPick,
                None if key_from_auth_error => Step::KeyVariable,
                None => Step::Endpoint,
            },
            Step::KeyVariable => match field(
                view,
                "API key variable (optional)",
                "Most local servers need no key. Press Enter to skip, or name an environment variable that holds one.",
                &answers.key_variable,
                key_variable,
            )? {
                Some(variable) => {
                    answers.key_variable = variable;
                    if answers.model.is_empty() {
                        Step::Model
                    } else {
                        Step::Review
                    }
                }
                None if key_from_auth_error => Step::Endpoint,
                None => Step::Review,
            },
            Step::Review => {
                let name = profile_name(document, requested, &answers);
                let mut details = vec![
                    format!(
                        "Configuration: {}",
                        terminal_text(&path.display().to_string())
                    ),
                    format!("Default profile: {name}"),
                ];
                match answers.source {
                    Source::Gguf => {
                        if crate::embedded_engine::is_builtin_engine(Path::new(&answers.engine))
                            && crate::embedded_engine::supported_on_this_platform()
                        {
                            details.push(format!(
                                "Engine: {}",
                                crate::embedded_engine::status_summary()
                            ));
                        } else {
                            details.push("Engine: managed llama-server".into());
                        }
                        details.push(format!("Model: {}", terminal_text(&answers.gguf)));
                    }
                    Source::Server | Source::Discovered(_) => {
                        details.push(format!("Server: {}", terminal_text(&answers.base_url)));
                        details.push(format!("Model: {}", terminal_text(&answers.model)));
                        if !answers.key_variable.is_empty() {
                            details.push(format!("Key variable: {}", answers.key_variable));
                        }
                    }
                }
                if answers.source == Source::Gguf {
                    match choose(
                        view,
                        "Review setup",
                        "Save this profile to open a chat.",
                        &details,
                        &["Save and start chat", "Back", "Cancel setup"],
                    )? {
                        Some(0) => return Ok(Some(SetupOutcome::Standard(answers))),
                        Some(2) => return Ok(None),
                        _ => Step::Gguf,
                    }
                } else {
                    match choose(
                        view,
                        "Review setup",
                        "Save this profile to open a chat.",
                        &details,
                        &[
                            "Save and start chat",
                            "Set API key variable (optional)",
                            "Back",
                            "Cancel setup",
                        ],
                    )? {
                        Some(0) => return Ok(Some(SetupOutcome::Standard(answers))),
                        Some(1) => {
                            key_from_auth_error = false;
                            Step::KeyVariable
                        }
                        Some(3) => return Ok(None),
                        _ if !probed_models.is_empty() => Step::ServerModelPick,
                        _ => Step::Model,
                    }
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
    provider::validate_backend(&Backend::LocalEndpoint {
        base_url: value.to_owned(),
        api_key_env: None,
        reasoning_effort: false,
        vision: None,
        allow_remote: false,
        adapters: Vec::new(),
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
    crate::paths::canonical(path)
        .map_err(|_| "Could not resolve the selected path.".to_owned())?
        .into_os_string()
        .into_string()
        .map_err(|_| "Choose a path that can be stored as UTF-8.".into())
}

fn profile_name(document: &DocumentMut, explicit: Option<&str>, answers: &Answers) -> String {
    explicit.map(str::to_owned).unwrap_or_else(|| {
        free_name(
            document.get("profiles").and_then(Item::as_table_like),
            answers.base_name(),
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
    let name = profile_name(document, requested, &answers);
    let mut profile = Table::new();
    profile.insert("include_reasoning", value(true));
    match answers.source {
        Source::Gguf => {
            let models = table(document, "models")?;
            let alias = free_name(Some(models), &format!("{name}-model"));
            let mut model = Table::new();
            model.insert("file", value(answers.gguf));
            models.insert(&alias, Item::Table(model));
            profile.insert("model", value(&alias));
            if crate::embedded_engine::is_builtin_engine(Path::new(&answers.engine))
                && crate::embedded_engine::supported_on_this_platform()
            {
                profile.insert("provider", value(ProviderKind::Strata.config_id()));
            } else {
                profile.insert("provider", value(ProviderKind::Llama.config_id()));
                profile.insert("engine", value(answers.engine));
            }
        }
        Source::Server | Source::Discovered(_) => {
            profile.insert("provider", value(ProviderKind::LocalCompatible.config_id()));
            profile.insert("model", value(answers.model));
            profile.insert("base_url", value(answers.base_url));
            if !answers.key_variable.is_empty() {
                profile.insert("api_key_env", value(answers.key_variable));
            }
            if let Some(tokens) = answers.context_tokens {
                profile.insert("context_tokens", value(i64::from(tokens)));
                profile.insert(
                    "max_output_tokens",
                    value(i64::from((tokens / 4).min(8192))),
                );
            }
            if answers.coding_tools {
                profile.insert("tools", value(true));
                profile.insert("coding_tools", value(true));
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

fn read_target(path: &Path) -> io::Result<Option<String>> {
    crate::config_store::read_regular(path)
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
    crate::config_store::write_atomic(path, original, content).map_err(CliError::runtime)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const ORIGINAL: &str = "# Keep this note.\nschema = 1\ndefault_profile = \"demo\" # active\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n";

    fn server() -> Answers {
        Answers {
            model: "qwen3:14b".into(),
            ..Answers::new(Source::Server)
        }
    }

    #[test]
    fn adds_a_distinct_default_while_preserving_profile_and_comments() {
        let mut document: DocumentMut = ORIGINAL.parse().unwrap();
        assert_eq!(
            add_profile(&mut document, None, server()).unwrap(),
            "local-server"
        );
        assert_eq!(
            add_profile(&mut document, None, server()).unwrap(),
            "local-server-2"
        );
        let serialized = document.to_string();
        assert!(serialized.contains("# Keep this note."));
        assert!(serialized.contains("default_profile = \"local-server-2\" # active"));
        assert!(serialized.contains("[profiles.demo]\n"));
        assert!(serialized.contains("provider = \"local-openai-compatible\""));
        assert!(Config::from_toml("config.toml".into(), &serialized).is_ok());
    }

    #[test]
    fn a_discovered_server_model_gets_context_that_fits_and_coding_tools() {
        let model = |size_gb: u64, max_context, loaded_context| DiscoveredModel {
            kind: ServerKind::Ollama,
            base_url: "http://127.0.0.1:11434/v1".into(),
            name: "coder:14b".into(),
            size_bytes: Some(size_gb << 30),
            max_context,
            loaded_context,
            loaded: true,
            tools: true,
        };
        let long = Some(131_072);
        assert_eq!(
            server_context_tokens(Some(16 << 30), &model(9, long, None)),
            16_384
        );
        assert_eq!(
            server_context_tokens(Some(64 << 30), &model(20, long, None)),
            32_768
        );
        assert_eq!(
            server_context_tokens(Some(64 << 30), &model(20, Some(8_192), None)),
            8_192
        );
        assert_eq!(
            server_context_tokens(Some(64 << 30), &model(20, long, Some(65_536))),
            65_536
        );
        assert_eq!(server_context_tokens(None, &model(20, None, None)), 32_768);

        let mut document: DocumentMut = ORIGINAL.parse().unwrap();
        let answers = Answers {
            model: "coder-turnq:14b".into(),
            context_tokens: Some(16_384),
            coding_tools: true,
            ..Answers::new(Source::Discovered(ServerKind::Ollama))
        };
        assert_eq!(add_profile(&mut document, None, answers).unwrap(), "ollama");
        let config = Config::from_toml("config.toml".into(), &document.to_string()).unwrap();
        let profile = &config.profiles["ollama"];
        assert_eq!(profile.model, "coder-turnq:14b");
        assert_eq!(profile.context_tokens(), 16_384);
        assert_eq!(profile.max_output_tokens(), 4_096);
        assert!(profile.coding_tools);

        let lm = Answers {
            model: "qwen3.5-9b".into(),
            base_url: "http://127.0.0.1:1234/v1".into(),
            context_tokens: Some(32_768),
            coding_tools: true,
            ..Answers::new(Source::Discovered(ServerKind::LmStudio))
        };
        assert_eq!(add_profile(&mut document, None, lm).unwrap(), "lmstudio");
    }

    #[test]
    fn accepts_loopback_and_lan_servers_and_never_echoes_a_pasted_key() {
        assert!(validate_url("http://127.0.0.1:1234/v1").is_ok());
        assert!(validate_url("http://localhost:11434/v1").is_ok());
        assert!(validate_url("http://192.168.1.20:8080/v1").is_ok());
        assert!(validate_url("http://macbook.local:8080/v1").is_ok());
        assert!(validate_url("https://api.openai.com/v1").is_err());
        assert!(!key_variable("sk-test-secret")
            .unwrap_err()
            .contains("sk-test-secret"));
        assert!(valid_variable_name("LOCAL_API_KEY"));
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
        let name = add_profile(&mut document, None, server()).unwrap();
        let changed = format!("{ORIGINAL}# Changed while setup was open.\n");
        fs::write(&path, &changed).unwrap();
        assert!(save(&path, Some(ORIGINAL), &document, &name).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), changed);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        let current = Config::load(Some(path.clone())).unwrap();
        assert_eq!(current.path(), path);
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
        let gguf = directory.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        fs::write(&gguf, b"GGUF onboarding fixture").unwrap();
        let cfg = directory.join("config.toml");

        let kern = KernSetup {
            from_file: Some(gguf),
            ..KernSetup::from_index(3, false)
        };
        let cancel = AtomicBool::new(false);
        let (config, name) = complete_kern_setup(&cfg, None, &kern, &cancel).unwrap();
        assert_eq!(name, "kern-qwen4");
        assert_eq!(config.default_profile.as_deref(), Some("kern-qwen4"));
        let prof = &config.profiles["kern-qwen4"];
        assert!(prof.coding_tools);
        assert_eq!(prof.kv_cache_type.as_deref(), Some("q8_0"));
        assert_eq!(prof.reasoning.as_deref(), Some("on"));
        assert_eq!(prof.spec_type, None);
        assert_eq!(prof.spec_draft_n_max, None);
        assert_eq!(prof.temperature, Some(0.2));
        assert!(prof
            .extra_args
            .windows(2)
            .any(|w| w == ["--reasoning-budget", "1024"]));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn recommends_ram_and_gpu_appropriate_kern_model_and_context_labels() {
        assert_eq!(recommended_kern_index(Some(16)), 0); // KERN-9B Q4_K_M with MTP
        assert_eq!(recommended_kern_index(Some(24)), 1); // KERN-35B UD-IQ2_XS
        assert_eq!(recommended_kern_index(Some(32)), 2); // KERN-35B UD-Q3_K_XL
        assert_eq!(recommended_kern_index(Some(36)), 2); // KERN-35B UD-Q3_K_XL
        assert_eq!(recommended_kern_index(Some(48)), 3); // KERN-35B UD-Q4_K_XL
        assert_eq!(recommended_kern_index(Some(64)), 3); // KERN-35B UD-Q4_K_XL

        // Built-in Strata hybrid MoE tiers (Windows/Linux x64):
        // 6 GB GPU + 16 GB RAM and 12 GB GPU + 32 GB RAM -> KERN-35B UD-IQ2_XS (index 1).
        let strata_6 = crate::hardware::recommend_for_hardware_with_engine(
            Some(16 * crate::hardware::GIB),
            Some(6 * crate::hardware::GIB),
            true,
        );
        assert_eq!(recommended_kern_index_for(&strata_6), 1);

        let strata_12 = crate::hardware::recommend_for_hardware_with_engine(
            Some(32 * crate::hardware::GIB),
            Some(12 * crate::hardware::GIB),
            true,
        );
        assert_eq!(recommended_kern_index_for(&strata_12), 1);

        // RTX 4070 Ti Super (16 GB VRAM) + 32 GB RAM -> UD-Q3_K_XL (index 2) under Strata,
        // UD-IQ2_XS (index 1) under llama.cpp VRAM-resident fallback.
        let strata_16 = crate::hardware::recommend_for_hardware_with_engine(
            Some(32 * crate::hardware::GIB),
            Some(16_376 * 1024 * 1024),
            true,
        );
        assert_eq!(recommended_kern_index_for(&strata_16), 2);

        let llama_16 = crate::hardware::recommend_for_hardware_with_engine(
            Some(32 * crate::hardware::GIB),
            Some(16_376 * 1024 * 1024),
            false,
        );
        assert_eq!(recommended_kern_index_for(&llama_16), 1);

        // 12 GB discrete GPU under llama.cpp VRAM-resident fallback recommends KERN-9B (index 0).
        let llama_12 = crate::hardware::recommend_for_hardware_with_engine(
            Some(32 * crate::hardware::GIB),
            Some(12 * crate::hardware::GIB),
            false,
        );
        assert_eq!(recommended_kern_index_for(&llama_12), 0);

        let choices_32 = format_kern_model_choices_for(
            &crate::hardware::recommend_for_ram(Some(32 * crate::hardware::GIB)),
            Some(32 * crate::hardware::GIB),
            None,
        );
        assert!(choices_32[2].contains("UD-Q3_K_XL"));
        assert!(choices_32[2].contains("128K ctx"));
        assert!(choices_32[2].contains("[Recommended]"));
        assert!(choices_32.iter().all(|c| !c.contains("KERN-27B")));

        // 8 GB discrete GPU + 64 GB RAM sizes KERN-9B context from VRAM (32K, not 64K).
        let gpu_8_ram_64_llama = crate::hardware::recommend_for_hardware_with_engine(
            Some(64 * crate::hardware::GIB),
            Some(8 * crate::hardware::GIB),
            false,
        );
        let choices_8g = format_kern_model_choices_for(
            &gpu_8_ram_64_llama,
            Some(64 * crate::hardware::GIB),
            Some(8 * crate::hardware::GIB),
        );
        assert!(choices_8g[0].contains("KERN-9B"));
        assert!(
            choices_8g[0].contains("32K ctx"),
            "expected 32K ctx from 8 GB VRAM, got: {}",
            choices_8g[0]
        );
        assert!(choices_8g[0].contains("[Recommended]"));
    }

    #[test]
    fn found_model_choice_warns_on_unloaded_and_small_context_models() {
        let base = DiscoveredModel {
            kind: ServerKind::LmStudio,
            base_url: "http://127.0.0.1:1234/v1".into(),
            name: "qwen3.5-9b".into(),
            size_bytes: None,
            max_context: Some(131_072),
            loaded_context: None,
            loaded: false,
            tools: true,
        };
        let unloaded = found_model_choice(&base);
        assert!(unloaded.contains("not loaded (set context in LM Studio)"));
        assert!(discovered_coding_tools(&base));

        let small_ctx = DiscoveredModel {
            loaded: true,
            loaded_context: Some(4_096),
            ..base.clone()
        };
        let small_label = found_model_choice(&small_ctx);
        assert!(small_label.contains("raise to 8K+ for coding tools"));
        assert!(!discovered_coding_tools(&small_ctx));

        let ready = DiscoveredModel {
            loaded: true,
            loaded_context: Some(32_768),
            ..base
        };
        assert!(found_model_choice(&ready).contains("32K ctx, loaded, ready now"));
        assert!(discovered_coding_tools(&ready));
    }

    #[test]
    fn changing_server_endpoint_clears_stale_model_and_key_variable() {
        let mut answers = Answers {
            base_url: "http://127.0.0.1:1234/v1".into(),
            model: "qwen3.5-9b".into(),
            key_variable: "OLD_KEY".into(),
            ..Answers::new(Source::Server)
        };
        set_server_endpoint(&mut answers, "http://127.0.0.1:1234/v1".into());
        assert_eq!(answers.model, "qwen3.5-9b");
        assert_eq!(answers.key_variable, "OLD_KEY");

        set_server_endpoint(&mut answers, "http://127.0.0.1:8080/v1".into());
        assert_eq!(answers.base_url, "http://127.0.0.1:8080/v1");
        assert!(answers.model.is_empty());
        assert!(answers.key_variable.is_empty());
    }
}
