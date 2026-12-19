use crate::config::{Config, ProviderKind};
use crate::events::terminal_text;
use crate::local_env;
use crate::provider::{self, Backend};
use crate::{terminal, CliError};
use std::env;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use toml_edit::{value, DocumentMut, Item, Table, TableLike};

const SOURCES: &[&str] = &[
    "Local or LAN server · LM Studio, Ollama, or MacBook llama-server",
    "GGUF file · A model file already on this computer",
    "Cancel setup",
];

fn host_ram_gb() -> Option<u64> {
    const GIB: u64 = 1024 * 1024 * 1024;
    provider::daemon::host_ram_bytes().map(|b| (b + (GIB / 2)) / GIB)
}

fn hardware_readiness_lines(engine: &str) -> Vec<String> {
    let ram_note = match host_ram_gb() {
        Some(gb) => {
            let rec = crate::hardware::recommend_for_ram(Some(gb * crate::hardware::GIB));
            format!(
                "Detected machine: {gb} GB RAM · recommended: {} @ {}K ctx",
                rec.label,
                rec.default_context_tokens / 1024
            )
        }
        None => "Safe default context: auto-sized for your machine to prevent swapping".into(),
    };
    let engine_note = if local_env::is_engine_on_path(engine) {
        format!("Local engine: {engine} found on PATH (ready)")
    } else {
        format!("Local engine: {engine} not found yet (only needed for GGUF file profiles)")
    };
    vec![
        ram_note,
        engine_note,
        "Local daemon: pre-warms when TurnQ opens, stops when TurnQ closes or after 30m idle."
            .into(),
    ]
}

enum Step {
    Source,
    Engine,
    Gguf,
    Endpoint,
    Model,
    KeyVariable,
    Review,
}

enum SetupOutcome {
    Standard(Answers),
}

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Gguf,
    Server,
}

struct Answers {
    source: Source,
    engine: String,
    gguf: String,
    base_url: String,
    model: String,
    key_variable: String,
}

impl Answers {
    fn new(source: Source) -> Self {
        Self {
            source,
            engine: "llama-server".into(),
            gguf: String::new(),
            base_url: "http://127.0.0.1:11434/v1".into(),
            model: String::new(),
            key_variable: String::new(),
        }
    }

    fn base_name(&self) -> &'static str {
        match self.source {
            Source::Gguf => "local",
            Source::Server => "local-server",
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
        SetupOutcome::Standard(answers) => {
            let name = add_profile(&mut document, requested, answers).map_err(CliError::usage)?;
            let config = save(&path, original.as_deref(), &document, &name)?;
            eprintln!(
                "Saved profile {name:?} in {}.",
                terminal_text(&path.display().to_string())
            );
            Ok(Some((config, name)))
        }
    }
}

fn guide(
    view: Option<&terminal::SetupView>,
    path: &Path,
    document: &DocumentMut,
    requested: Option<&str>,
) -> io::Result<Option<SetupOutcome>> {
    let mut answers = Answers::new(Source::Server);
    // An engine found on PATH is used as is. Only a missing one is asked about.
    let ask_engine = !local_env::is_engine_on_path(&answers.engine);
    let mut step = Step::Source;
    loop {
        step = match step {
            Step::Source => {
                let details = hardware_readiness_lines("llama-server");
                let source = match choose(
                    view,
                    "1 · Choose a model",
                    "Runs against loopback or private LAN servers only.",
                    &details,
                    SOURCES,
                )? {
                    Some(0) => Source::Server,
                    Some(1) => Source::Gguf,
                    _ => return Ok(None),
                };
                if answers.source != source {
                    answers = Answers::new(source);
                }
                match source {
                    Source::Gguf if ask_engine => Step::Engine,
                    Source::Gguf => Step::Gguf,
                    Source::Server => Step::Endpoint,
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
                    answers.base_url = url;
                    Step::Model
                }
                None => Step::Source,
            },
            Step::Model => match field(
                view,
                "3 · Model name",
                "Enter the model name the server uses, for example qwen3:14b.",
                &answers.model,
                nonempty,
            )? {
                Some(model) => {
                    answers.model = model;
                    Step::KeyVariable
                }
                None => Step::Endpoint,
            },
            Step::KeyVariable => match field(
                view,
                "4 · API key variable (optional)",
                "Most local servers need no key. Press Enter to skip, or name an environment variable that holds one.",
                &answers.key_variable,
                key_variable,
            )? {
                Some(variable) => {
                    answers.key_variable = variable;
                    Step::Review
                }
                None => Step::Model,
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
                        details.push("Engine: managed llama-server".into());
                        details.push(format!("Model: {}", terminal_text(&answers.gguf)));
                    }
                    Source::Server => {
                        details.push(format!("Server: {}", terminal_text(&answers.base_url)));
                        details.push(format!("Model: {}", terminal_text(&answers.model)));
                        if !answers.key_variable.is_empty() {
                            details.push(format!("Key variable: {}", answers.key_variable));
                        }
                    }
                }
                match choose(
                    view,
                    "Review setup",
                    "Save this profile to open a chat.",
                    &details,
                    &["Save and start chat", "Back", "Cancel setup"],
                )? {
                    Some(0) => return Ok(Some(SetupOutcome::Standard(answers))),
                    Some(2) => return Ok(None),
                    _ if answers.source == Source::Gguf => Step::Gguf,
                    _ => Step::KeyVariable,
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
    fs::canonicalize(path)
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
            profile.insert("provider", value(ProviderKind::Llama.config_id()));
            let models = table(document, "models")?;
            let alias = free_name(Some(models), &format!("{name}-model"));
            let mut model = Table::new();
            model.insert("file", value(answers.gguf));
            models.insert(&alias, Item::Table(model));
            profile.insert("model", value(&alias));
            profile.insert("engine", value(answers.engine));
        }
        Source::Server => {
            profile.insert("provider", value(ProviderKind::LocalCompatible.config_id()));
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
}
