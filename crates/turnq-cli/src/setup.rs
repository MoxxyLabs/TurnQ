use crate::config::Config;
use crate::events::terminal_text;
use crate::provider::{self, Backend};
use crate::{terminal, CliError};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use toml_edit::{value, Array, DocumentMut, Item, Table, TableLike};

const PROVIDERS: &[&str] = &[
    "Local GGUF · run on this machine",
    "Cloud or local endpoint · OpenAI-compatible",
    "Offline demo · ready immediately",
    "Cancel setup",
];

#[derive(Clone, Copy, Default)]
enum Provider {
    #[default]
    Local,
    Endpoint,
    Demo,
}

impl Provider {
    fn profile(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Endpoint => "endpoint",
            Self::Demo => "demo",
        }
    }
}

enum Step {
    ChooseProvider,
    Engine,
    Gguf,
    Adapter,
    Endpoint,
    Model,
    KeyVariable,
    Review,
}

#[derive(Default)]
struct Answers {
    provider: Provider,
    engine: String,
    gguf: String,
    adapter: String,
    base_url: String,
    model: String,
    key_variable: String,
}

pub(crate) fn has_terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal() && io::stderr().is_terminal()
}

pub(crate) fn run(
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
    let guidance = guide(view.as_ref(), &path, &document, requested);
    drop(view);
    let answers = match guidance {
        Ok(Some(answers)) => answers,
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
    let name = add_profile(&mut document, requested, answers).map_err(CliError::usage)?;
    let config = save(&path, original.as_deref(), &document, &name)?;
    eprintln!(
        "Saved profile {name:?} in {}.",
        terminal_text(&path.display().to_string())
    );
    Ok(Some((config, name)))
}

fn guide(
    view: Option<&terminal::SetupView>,
    path: &Path,
    document: &DocumentMut,
    requested: Option<&str>,
) -> io::Result<Option<Answers>> {
    let mut answers = Answers {
        engine: "llama-server".to_owned(),
        ..Answers::default()
    };
    let mut step = Step::ChooseProvider;
    loop {
        step = match step {
            Step::ChooseProvider => match choose(view, "1 · Choose a provider", "Connect a model or explore TurnQ in an offline session.", &[], PROVIDERS)? {
                Some(0) => {
                    answers.provider = Provider::Local;
                    Step::Engine
                }
                Some(1) => {
                    answers.provider = Provider::Endpoint;
                    Step::Endpoint
                }
                Some(2) => {
                    answers.provider = Provider::Demo;
                    Step::Review
                }
                _ => return Ok(None),
            },
            Step::Engine => match field(
                view,
                "2 · llama-server path or command",
                "Enter the executable path or press Enter to use llama-server on PATH.",
                &answers.engine,
                engine_path,
            )? {
                Some(engine) => {
                    answers.engine = engine;
                    Step::Gguf
                }
                None => Step::ChooseProvider,
            },
            Step::Gguf => match field(view, "3 · GGUF model path", "Choose an existing GGUF chat model file.", &answers.gguf, gguf_path)? {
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
                "Use a local URL like http://127.0.0.1:1234/v1 or an HTTPS cloud URL.",
                &answers.base_url,
                validate_url,
            )? {
                Some(url) => {
                    answers.base_url = url;
                    Step::Model
                }
                None => Step::ChooseProvider,
            },
            Step::Model => match field(view, "3 · Model or deployment ID", "Use the exact model ID reported by the endpoint.", &answers.model, nonempty)? {
                Some(model) => {
                    answers.model = model;
                    Step::KeyVariable
                }
                None => Step::Endpoint,
            },
            Step::KeyVariable => match field(
                view,
                "4 · API key variable name",
                "Enter an environment variable name such as OPENAI_API_KEY. Leave blank for no key.",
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
                let name = profile_name(document, requested, answers.provider);
                let mut details = vec![
                    format!("Configuration: {}", terminal_text(&path.display().to_string())),
                    format!("Default profile: {name}"),
                ];
                match answers.provider {
                    Provider::Local => {
                        details.push("Provider: Local GGUF (llama.cpp)".into());
                        details.push(format!("Model: {}", terminal_text(&answers.gguf)));
                        if !answers.adapter.is_empty() {
                            details.push(format!("Automatic LoRA: {}", terminal_text(&answers.adapter)));
                        }
                    }
                    Provider::Endpoint => {
                        details.push("Provider: OpenAI-compatible endpoint".into());
                        details.push(format!("Endpoint: {}", terminal_text(&answers.base_url)));
                        details.push(format!("Model: {}", terminal_text(&answers.model)));
                        if !answers.key_variable.is_empty() {
                            details.push(format!("Key variable: {}", answers.key_variable));
                        }
                    }
                    Provider::Demo => {
                        details.push("Provider: Offline demo".into());
                        details.push("Model: Built-in deterministic replies".into());
                    }
                }
                match choose(
                    view,
                    "Review setup",
                    "Save this profile to open a chat.",
                    &details,
                    &["Save and start chat", "Back", "Cancel setup"],
                )? {
                    Some(0) => return Ok(Some(answers)),
                    Some(2) => return Ok(None),
                    _ => match answers.provider {
                        Provider::Local => Step::Adapter,
                        Provider::Endpoint => Step::KeyVariable,
                        Provider::Demo => Step::ChooseProvider,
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
    Err("Choose an executable llama-server file or install llama-server on PATH.".into())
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

fn profile_name(document: &DocumentMut, explicit: Option<&str>, provider: Provider) -> String {
    explicit.map(str::to_owned).unwrap_or_else(|| {
        free_name(
            document.get("profiles").and_then(Item::as_table_like),
            provider.profile(),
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
    let name = profile_name(document, requested, answers.provider);
    let mut profile = Table::new();
    match answers.provider {
        Provider::Local => {
            let models = table(document, "models")?;
            let alias = free_name(Some(models), &format!("{name}-model"));
            let mut model = Table::new();
            model.insert("file", value(answers.gguf));
            models.insert(&alias, Item::Table(model));
            profile.insert("provider", value("llama.cpp"));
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
        Provider::Endpoint => {
            profile.insert("provider", value("openai-compatible"));
            profile.insert("model", value(answers.model));
            profile.insert("base_url", value(answers.base_url));
            if !answers.key_variable.is_empty() {
                profile.insert("api_key_env", value(answers.key_variable));
            }
        }
        Provider::Demo => {
            profile.insert("provider", value("demo"));
            profile.insert("model", value("offline-demo"));
        }
    }
    let profiles = table(document, "profiles")?;
    if profiles.contains_key(&name) {
        return Err(format!("Profile {name:?} already exists."));
    }
    profiles.insert(&name, Item::Table(profile));
    let mut default = value(&name);
    if let Some(previous) = document.get("default_profile").and_then(Item::as_value) {
        *default.as_value_mut().expect("profile value").decor_mut() = previous.decor().clone();
    }
    document["default_profile"] = default;
    Ok(name)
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

struct CleanupPath(PathBuf);

impl Drop for CleanupPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn exclusive_file(path: PathBuf) -> io::Result<(File, CleanupPath)> {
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
    file.write_all(document.to_string().as_bytes())?;
    file.sync_all()?;
    drop(file);

    let config = Config::load(Some(temporary.0.clone())).map_err(CliError::usage)?;
    config
        .backend(&config.profiles[name])
        .map_err(CliError::usage)?;

    let lock_path = directory.join(lock_name);
    let (lock_file, _lock) = exclusive_file(lock_path.clone()).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            CliError::runtime(format!("Another setup may be writing this configuration. If it ended, remove {} and retry.", lock_path.display()))
        } else {
            error.into()
        }
    })?;
    drop(lock_file);
    if read_target(path)?.as_deref() != original {
        return Err(CliError::runtime(
            "The configuration changed during setup. Run turnq setup again.",
        ));
    }
    if original.is_some() {
        fs::set_permissions(&temporary.0, fs::metadata(path)?.permissions())?;
        fs::rename(&temporary.0, path)?;
    } else {
        fs::hard_link(&temporary.0, path)?;
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGINAL: &str = "# Keep this note.\nschema = 1\ndefault_profile = \"demo\" # active\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n";

    fn demo() -> Answers {
        Answers {
            provider: Provider::Demo,
            ..Answers::default()
        }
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
                ..Answers::default()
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
        fs::remove_dir_all(directory).unwrap();
    }
}
