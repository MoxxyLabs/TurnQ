use crate::provider::{self, Backend, LocalAdapter};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    schema: u32,
    pub default_profile: Option<String>,
    #[serde(default)]
    pub profiles: BTreeMap<String, Profile>,
    #[serde(default)]
    models: BTreeMap<String, ModelConfig>,
    #[serde(default)]
    adapters: BTreeMap<String, AdapterConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ProviderKind {
    #[serde(rename = "llama.cpp")]
    Llama,
    #[serde(rename = "openai-compatible")]
    OpenAi,
    #[serde(rename = "plugin")]
    Plugin,
}

impl ProviderKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Llama => "llama.cpp",
            Self::OpenAi => "openai-compatible",
            Self::Plugin => "plugin",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub provider: ProviderKind,
    pub model: String,
    engine: Option<PathBuf>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    manifest: Option<PathBuf>,
    #[serde(default)]
    pub adapters: Vec<String>,
    context_tokens: Option<u32>,
    max_output_tokens: Option<u32>,
    #[serde(default)]
    pub tools: bool,
    #[serde(default)]
    pub plugins: Vec<PathBuf>,
    pub system_prompt: Option<String>,
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelConfig {
    file: PathBuf,
    sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdapterConfig {
    file: PathBuf,
    base: String,
    sha256: Option<String>,
    base_sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AdapterSelection {
    pub alias: String,
    pub scale: f64,
}

impl Config {
    pub fn load(explicit: Option<PathBuf>) -> Result<Self, String> {
        let path = match explicit.or_else(|| env::var_os("TURNQ_CONFIG").map(PathBuf::from)) {
            Some(path) => path,
            None => default_path().ok_or("Set TURNQ_CONFIG to the path of your config.toml.")?,
        };
        let path = if path.is_absolute() {
            path
        } else {
            env::current_dir()
                .map_err(|error| error.to_string())?
                .join(path)
        };
        let content = fs::read_to_string(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                format!(
                    "Configuration not found at {}. Create it using the setup guide at https://github.com/MoxxyLabs/TurnQ/blob/main/docs/usage.md",
                    path.display()
                )
            } else {
                format!("Cannot read configuration at {} ({error}).", path.display())
            }
        })?;
        let mut config: Self = toml::from_str(&content).map_err(|error: toml::de::Error| {
            // TOML diagnostics may include configuration values. Report the
            // parser's message and location without echoing the source line.
            let line = error.span().map(|span| {
                content[..span.start]
                    .bytes()
                    .filter(|b| *b == b'\n')
                    .count()
                    + 1
            });
            let location = match line {
                Some(line) => format!("{} line {line}", path.display()),
                None => path.display().to_string(),
            };
            format!("Invalid configuration at {location} ({})", error.message())
        })?;
        if config.schema != 1 {
            return Err("Unsupported configuration schema. Set schema = 1.".into());
        }
        let directory = path
            .parent()
            .ok_or("The config path has no parent directory.")?;
        for profile in config.profiles.values_mut() {
            if let Some(engine) = &mut profile.engine {
                // A bare command uses PATH. A relative filename with a slash
                // (including ./) refers to the configuration directory.
                if engine
                    .parent()
                    .is_some_and(|parent| !parent.as_os_str().is_empty())
                {
                    *engine = directory.join(&*engine);
                }
            }
            for plugin in &mut profile.plugins {
                *plugin = directory.join(&*plugin);
            }
            if let Some(manifest) = &mut profile.manifest {
                *manifest = directory.join(&*manifest);
            }
        }
        for model in config.models.values_mut() {
            model.file = directory.join(&model.file);
        }
        for adapter in config.adapters.values_mut() {
            adapter.file = directory.join(&adapter.file);
        }
        Ok(config)
    }

    pub fn initial_profile(&self, explicit: Option<&str>) -> Result<&str, String> {
        let from_env = env::var("TURNQ_PROFILE").ok();
        let name = explicit
            .or(from_env.as_deref())
            .or(self.default_profile.as_deref())
            .ok_or("Choose a profile with --profile NAME or set default_profile in config.toml.")?;
        self.profiles
            .get_key_value(name)
            .map(|(key, _)| key.as_str())
            .ok_or_else(|| format!("Unknown profile {name:?}."))
    }

    pub fn backend(&self, profile: &Profile) -> Result<Backend, String> {
        profile.validate()?;
        let backend = match profile.provider {
            ProviderKind::Llama => match (&profile.engine, &profile.base_url) {
                (Some(engine), None) => self.managed_backend(profile, engine)?,
                (None, Some(base_url)) if profile.adapters.is_empty() => {
                    Backend::LocalEndpoint { base_url: base_url.clone() }
                }
                (None, Some(_)) => return Err("LoRA requires a managed llama.cpp profile with engine and a registered GGUF model.".into()),
                _ => return Err("Set either engine or base_url on a llama.cpp profile.".into()),
            },
            ProviderKind::OpenAi => {
                if profile.engine.is_some() || !profile.adapters.is_empty() {
                    return Err("OpenAI-compatible profiles support base_url and api_key_env. Local engines and LoRA require a llama.cpp profile.".into());
                }
                Backend::OpenAi {
                    base_url: profile.base_url.clone().ok_or("Set base_url on the OpenAI-compatible profile.")?,
                    api_key_env: profile.api_key_env.clone(),
                }
            }
            ProviderKind::Plugin => {
                if profile.engine.is_some() || profile.base_url.is_some() || profile.api_key_env.is_some() || !profile.adapters.is_empty() || profile.tools {
                    return Err("Provider plugins support text profiles with a manifest and model. Local engines, endpoint settings, LoRA and tool calls require a built-in provider.".into());
                }
                Backend::Plugin { manifest: profile.manifest.clone().ok_or("Set manifest on the plugin profile.")? }
            }
        };
        provider::validate_backend(&backend).map_err(|error| error.message)?;
        Ok(backend)
    }

    fn managed_backend(&self, profile: &Profile, engine: &Path) -> Result<Backend, String> {
        let model = self.models.get(&profile.model).ok_or_else(|| {
            format!(
                "Register model {:?} under [models] with its GGUF file.",
                profile.model
            )
        })?;
        let mut adapters = Vec::new();
        for alias in &profile.adapters {
            if adapters
                .iter()
                .any(|adapter: &LocalAdapter| &adapter.alias == alias)
            {
                return Err(format!("Duplicate adapter {alias:?}."));
            }
            let adapter = self
                .adapters
                .get(alias)
                .ok_or_else(|| format!("Register adapter {alias:?} under [adapters]."))?;
            if adapter.base != profile.model {
                return Err(format!(
                    "Adapter {alias:?} targets {:?}, profile model is {:?}.",
                    adapter.base, profile.model
                ));
            }
            adapters.push(LocalAdapter {
                alias: alias.clone(),
                path: adapter.file.clone(),
                digest: adapter.sha256.clone(),
                base_digest: adapter.base_sha256.clone(),
            });
        }
        Ok(Backend::Llama {
            engine: engine.to_path_buf(),
            model_file: model.file.clone(),
            model_digest: model.sha256.clone(),
            context_tokens: profile.context_tokens(),
            adapters,
        })
    }
}

impl Profile {
    fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("A profile needs a nonempty model alias or deployment ID.".into());
        }
        if self.context_tokens() < 128
            || self.max_output_tokens() >= self.context_tokens()
            || self.max_output_tokens() == 0
        {
            return Err("Set context_tokens to at least 128 and max_output_tokens between 1 and context_tokens minus one.".into());
        }
        if self
            .temperature
            .is_some_and(|value| !value.is_finite() || !(0.0..=2.0).contains(&value))
        {
            return Err("Set temperature between 0 and 2.".into());
        }
        if self.provider == ProviderKind::Llama && self.api_key_env.is_some() {
            return Err("api_key_env is available on OpenAI-compatible profiles.".into());
        }
        if self.provider != ProviderKind::Plugin && self.manifest.is_some() {
            return Err("manifest is available on plugin profiles.".into());
        }
        if self.api_key_env.as_ref().is_some_and(|key| {
            key.is_empty() || !key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        }) {
            return Err("api_key_env must name an environment variable using letters, digits or underscores.".into());
        }
        if self.adapters.iter().any(|alias| {
            alias.is_empty() || alias == "off" || alias.chars().any(char::is_whitespace)
        }) {
            return Err("Adapter aliases must be nonempty words other than off.".into());
        }
        Ok(())
    }

    pub fn context_tokens(&self) -> u32 {
        self.context_tokens.unwrap_or(match self.provider {
            ProviderKind::Llama => 4096,
            ProviderKind::OpenAi | ProviderKind::Plugin => 32768,
        })
    }

    pub fn max_output_tokens(&self) -> u32 {
        self.max_output_tokens
            .unwrap_or_else(|| 1024.min(self.context_tokens() / 4))
    }

    pub fn remote(&self) -> bool {
        self.provider != ProviderKind::Llama
    }

    pub fn same_destination(&self, other: &Self) -> bool {
        self.provider == other.provider
            && match self.provider {
                ProviderKind::Llama => true,
                ProviderKind::OpenAi => {
                    self.base_url
                        .as_deref()
                        .map(|url| url.trim_end_matches('/'))
                        == other
                            .base_url
                            .as_deref()
                            .map(|url| url.trim_end_matches('/'))
                        && self.api_key_env == other.api_key_env
                }
                ProviderKind::Plugin => {
                    self.manifest == other.manifest && self.model == other.model
                }
            }
    }

    pub fn destination(&self) -> String {
        if let Some(manifest) = &self.manifest {
            return format!("plugin {}", manifest.display());
        }
        if let Some(url) = self
            .base_url
            .as_deref()
            .and_then(|url| reqwest::Url::parse(url).ok())
        {
            let host = url.host_str().unwrap_or("unknown host");
            let origin = match url.port() {
                Some(port) => format!("{}://{host}:{port}", url.scheme()),
                None => format!("{}://{host}", url.scheme()),
            };
            format!("{origin}{}", url.path().trim_end_matches('/'))
        } else {
            "managed local process".into()
        }
    }
}

fn default_path() -> Option<PathBuf> {
    if cfg!(windows) {
        env::var_os("APPDATA")
            .map(PathBuf::from)
            .map(|path| path.join("TurnQ").join("config.toml"))
    } else {
        env::var_os("XDG_CONFIG_HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("HOME")
                    .map(PathBuf::from)
                    .map(|home| home.join(".config"))
            })
            .map(|path| path.join("turnq").join("config.toml"))
    }
}
