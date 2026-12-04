use crate::provider::{self, Backend, LlamaOptions, LocalAdapter};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io;
use std::net::IpAddr;
use std::path::{Path, PathBuf};

const OPENAI_API: &str = "https://api.openai.com/v1";
const ANTHROPIC_API: &str = "https://api.anthropic.com/v1";
const OPENAI_KEY: &str = "OPENAI_API_KEY";
const ANTHROPIC_KEY: &str = "ANTHROPIC_API_KEY";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(skip)]
    path: PathBuf,
    schema: u32,
    pub default_profile: Option<String>,
    #[serde(default)]
    pub profiles: BTreeMap<String, Profile>,
    #[serde(default)]
    models: BTreeMap<String, ModelConfig>,
    #[serde(default)]
    adapters: BTreeMap<String, AdapterConfig>,
    #[serde(default)]
    pub statusline: StatuslineConfig,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(from = "StoredStatusline")]
pub struct StatuslineConfig {
    pub enabled: bool,
    pub provider: bool,
    pub model: bool,
    pub adapter: bool,
    pub context: bool,
    pub duration: bool,
    pub segments: Vec<String>,
}

impl Default for StatuslineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: false,
            model: true,
            adapter: true,
            context: false,
            duration: false,
            segments: Vec::new(),
        }
    }
}

impl StatuslineConfig {
    pub(crate) fn has_fields(&self) -> bool {
        self.provider
            || self.model
            || self.adapter
            || self.context
            || self.duration
            || !self.segments.is_empty()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredStatusline {
    enabled: Option<bool>,
    provider: Option<bool>,
    model: Option<bool>,
    adapter: Option<bool>,
    context: Option<bool>,
    duration: Option<bool>,
    #[serde(default)]
    segments: Vec<String>,
}

impl From<StoredStatusline> for StatuslineConfig {
    fn from(saved: StoredStatusline) -> Self {
        let mut settings = Self::default();
        let has_saved_fields = [
            saved.provider,
            saved.model,
            saved.adapter,
            saved.context,
            saved.duration,
        ]
        .iter()
        .any(Option::is_some);
        settings.provider = saved.provider.unwrap_or(settings.provider);
        settings.model = saved.model.unwrap_or(settings.model);
        settings.adapter = saved.adapter.unwrap_or(settings.adapter);
        settings.context = saved.context.unwrap_or(settings.context);
        settings.duration = saved.duration.unwrap_or(settings.duration);
        settings.segments = saved.segments;
        let has_saved_fields = has_saved_fields || !settings.segments.is_empty();
        // Alpha.3 saved fields without a mode. Keep their visible statusline.
        settings.enabled = saved.enabled.unwrap_or(has_saved_fields) && settings.has_fields();
        settings
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectionGroup {
    Local,
    Cloud,
    Other,
}

impl ConnectionGroup {
    pub fn label(self) -> &'static str {
        match self {
            Self::Local => "Local",
            Self::Cloud => "Cloud",
            Self::Other => "Other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ProviderKind {
    #[serde(rename = "llama.cpp")]
    Llama,
    #[serde(rename = "openai-compatible")]
    OpenAi,
    #[serde(rename = "local-openai-compatible")]
    LocalCompatible,
    #[serde(rename = "openai")]
    OpenAiResponses,
    #[serde(rename = "anthropic")]
    Anthropic,
    #[serde(rename = "codex")]
    Codex,
    #[serde(rename = "claude-code")]
    ClaudeCode,
    #[serde(rename = "plugin")]
    Plugin,
    #[serde(rename = "demo")]
    Demo,
}

impl ProviderKind {
    pub(crate) fn config_id(self) -> &'static str {
        match self {
            Self::Llama => "llama.cpp",
            Self::OpenAi => "openai-compatible",
            Self::LocalCompatible => "local-openai-compatible",
            Self::OpenAiResponses => "openai",
            Self::Anthropic => "anthropic",
            Self::Codex => "codex",
            Self::ClaudeCode => "claude-code",
            Self::Plugin => "plugin",
            Self::Demo => "demo",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Llama => "llama.cpp",
            Self::OpenAi => "openai-compatible",
            Self::LocalCompatible => "openai-compatible (local)",
            Self::OpenAiResponses => "OpenAI",
            Self::Anthropic => "Claude",
            Self::Codex => "Codex",
            Self::ClaudeCode => "Claude Code",
            Self::Plugin => "plugin",
            Self::Demo => "demo",
        }
    }

    pub(crate) fn cli(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Codex => Some(("codex", "Run codex login or codex login --device-auth in your shell.")),
            Self::ClaudeCode => Some(("claude", "Run claude setup-token and set CLAUDE_CODE_OAUTH_TOKEN in your shell before starting TurnQ.")),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Preset {
    pub kind: ProviderKind,
    pub label: &'static str,
    pub name: &'static str,
    pub model: &'static str,
    pub endpoint: &'static str,
    pub api_key_env: &'static str,
}

pub(crate) const LOCAL_PRESETS: &[Preset] = &[
    Preset {
        kind: ProviderKind::Llama,
        label: "Managed GGUF · llama.cpp",
        name: "local",
        model: "",
        endpoint: "",
        api_key_env: "",
    },
    Preset {
        kind: ProviderKind::LocalCompatible,
        label: "Existing local server · Ollama, LM Studio, or compatible",
        name: "local-server",
        model: "",
        endpoint: "",
        api_key_env: "",
    },
    Preset {
        kind: ProviderKind::Demo,
        label: "Offline demo · ready immediately",
        name: "demo",
        model: "offline-demo",
        endpoint: "",
        api_key_env: "",
    },
];

pub(crate) const CLOUD_PRESETS: &[Preset] = &[
    Preset {
        kind: ProviderKind::ClaudeCode,
        label: "Claude Code · official CLI token or login",
        name: "claude-code",
        model: "default",
        endpoint: "",
        api_key_env: "",
    },
    Preset {
        kind: ProviderKind::Codex,
        label: "Codex · official CLI OAuth",
        name: "codex",
        model: "default",
        endpoint: "",
        api_key_env: "",
    },
    Preset {
        kind: ProviderKind::OpenAiResponses,
        label: "ChatGPT / OpenAI · API key",
        name: "openai",
        model: "gpt-6-luna",
        endpoint: OPENAI_API,
        api_key_env: OPENAI_KEY,
    },
    Preset {
        kind: ProviderKind::Anthropic,
        label: "Claude · API key",
        name: "claude",
        model: "claude-haiku-5-5",
        endpoint: ANTHROPIC_API,
        api_key_env: ANTHROPIC_KEY,
    },
    Preset {
        kind: ProviderKind::OpenAi,
        label: "Custom remote · OpenAI-compatible",
        name: "endpoint",
        model: "",
        endpoint: "",
        api_key_env: "",
    },
];

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub tasklist: bool,
    pub tasklist_plugin: Option<PathBuf>,
    #[serde(default = "vault_enabled")]
    pub vault: bool,
    pub vault_plugin: Option<PathBuf>,
    pub managed_policy: Option<PathBuf>,
    pub provider: ProviderKind,
    pub model: String,
    pub image_input: Option<bool>,
    engine: Option<PathBuf>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    manifest: Option<PathBuf>,
    pub compaction_plugin: Option<PathBuf>,
    #[serde(default)]
    pub subagents: bool,
    #[serde(default)]
    pub subagent_profiles: Vec<String>,
    pub subagent_plugin: Option<PathBuf>,
    #[serde(default)]
    pub adapters: Vec<String>,
    #[serde(default)]
    pub lora_routing: Option<crate::routing::Routing>,
    context_tokens: Option<u32>,
    max_output_tokens: Option<u32>,
    #[serde(default)]
    pub tools: bool,
    #[serde(default)]
    pub plugins: Vec<PathBuf>,
    #[serde(default)]
    pub skills: Vec<PathBuf>,
    #[serde(default)]
    pub extensions: Vec<ExtensionConfig>,
    #[serde(default)]
    pub mcp: BTreeMap<String, crate::mcp::ServerConfig>,
    pub system_prompt: Option<String>,
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    #[serde(default)]
    pub include_usage: bool,
    #[serde(default)]
    pub include_reasoning: bool,
    pub cache_prompt: Option<bool>,
    pub kv_cache_type: Option<String>,
    pub reasoning: Option<String>,
    pub spec_type: Option<String>,
    pub spec_draft_model: Option<PathBuf>,
    pub spec_draft_sha256: Option<String>,
    pub spec_draft_n_max: Option<u32>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub coding_tools: bool,
    pub max_tool_output_bytes: Option<usize>,
    pub max_steps: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionConfig {
    pub manifest: PathBuf,
    #[serde(default)]
    pub actions: bool,
    #[serde(default)]
    pub prompt_hook: bool,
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

#[derive(Debug, Clone, PartialEq)]
pub struct AdapterSelection {
    pub alias: String,
    pub scale: f64,
}

impl Config {
    pub fn load(explicit: Option<PathBuf>) -> Result<Self, String> {
        let path = resolve_path(explicit)?;
        let content = fs::read_to_string(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                format!(
                    "Configuration not found at {}. Run turnq setup or see the setup guide at https://github.com/MoxxyLabs/TurnQ/blob/main/docs/setup.md",
                    path.display()
                )
            } else {
                format!("Cannot read configuration at {} ({error}).", path.display())
            }
        })?;
        Self::from_toml(path, &content)
    }

    pub(crate) fn from_toml(path: PathBuf, content: &str) -> Result<Self, String> {
        let mut config: Self = toml::from_str(content).map_err(|error: toml::de::Error| {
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
        crate::statusline::validate(&config.statusline.segments)?;
        if config.schema != 1 {
            return Err("Unsupported configuration schema. Set schema = 1.".into());
        }
        let directory = path
            .parent()
            .ok_or("The config path has no parent directory.")?;
        for (name, profile) in &config.profiles {
            for target in &profile.subagent_profiles {
                if !config.profiles.contains_key(target) {
                    return Err(format!(
                        "Profile {name:?} lists unknown subagent profile {target:?}."
                    ));
                }
            }
        }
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
            for path in [
                &mut profile.subagent_plugin,
                &mut profile.tasklist_plugin,
                &mut profile.vault_plugin,
                &mut profile.managed_policy,
            ]
            .into_iter()
            .flatten()
            {
                *path = directory.join(&*path);
            }
            if let Some(path) = &mut profile.compaction_plugin {
                *path = directory.join(&*path);
            }
            for plugin in &mut profile.plugins {
                *plugin = directory.join(&*plugin);
            }
            for path in &mut profile.skills {
                *path = directory.join(&*path);
            }
            for extension in &mut profile.extensions {
                extension.manifest = directory.join(&extension.manifest);
            }
            for (name, server) in &mut profile.mcp {
                server.resolve(name, directory)?;
            }
            if let Some(manifest) = &mut profile.manifest {
                *manifest = directory.join(&*manifest);
            }
            if let Some(draft) = &mut profile.spec_draft_model {
                *draft = directory.join(&*draft);
            }
        }
        for model in config.models.values_mut() {
            model.file = directory.join(&model.file);
        }
        for adapter in config.adapters.values_mut() {
            adapter.file = directory.join(&adapter.file);
        }
        config.path = path;
        Ok(config)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn update_statusline(
        &self,
        update: impl FnOnce(StatuslineConfig) -> Result<(StatuslineConfig, String), String>,
    ) -> Result<(StatuslineConfig, String), String> {
        crate::setup::update_statusline(&self.path, update)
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
            ProviderKind::OpenAi | ProviderKind::LocalCompatible => {
                if profile.engine.is_some() || !profile.adapters.is_empty() {
                    return Err("OpenAI-compatible profiles support base_url and api_key_env. Local engines and LoRA require a llama.cpp profile.".into());
                }
                let base_url = profile.base_url.clone().ok_or("Set base_url on the OpenAI-compatible profile.")?;
                if profile.provider == ProviderKind::LocalCompatible && !loopback_url(&base_url) {
                    return Err("The local OpenAI-compatible profile requires a loopback URL.".into());
                }
                Backend::OpenAi {
                    base_url,
                    api_key_env: profile.api_key_env.clone(),
                }
            }
            ProviderKind::OpenAiResponses | ProviderKind::Anthropic => {
                if profile.engine.is_some() || !profile.adapters.is_empty() {
                    return Err("API profiles support base_url and api_key_env. Managed engines and LoRA require a llama.cpp profile.".into());
                }
                if profile.seed.is_some() || profile.temperature.is_some() && (profile.provider == ProviderKind::Anthropic || profile.include_reasoning) {
                    return Err("The selected API does not support these temperature or seed settings.".into());
                }
                let (base_url, api_key_env) = profile.endpoint();
                let base_url = base_url.expect("native API base URL");
                let default_endpoint = if profile.provider == ProviderKind::Anthropic { ANTHROPIC_API } else { OPENAI_API };
                if base_url.trim_end_matches('/') != default_endpoint && profile.api_key_env.is_none() {
                    return Err("Set api_key_env explicitly when overriding a native API's base URL.".into());
                }
                let base_url = base_url.to_owned();
                let api_key_env = api_key_env.expect("native API environment variable").to_owned();
                if profile.provider == ProviderKind::Anthropic {
                    Backend::Anthropic { base_url, api_key_env }
                } else {
                    Backend::OpenAiResponses { base_url, api_key_env }
                }
            }
            ProviderKind::ClaudeCode | ProviderKind::Codex => {
                if profile.base_url.is_some() || profile.api_key_env.is_some() || !profile.adapters.is_empty() || profile.tools || !profile.mcp.is_empty() || profile.temperature.is_some() || profile.seed.is_some() {
                    return Err("Official CLI profiles use their own authentication and generation settings. Choose an API or managed profile for TurnQ endpoints, LoRA, model-callable tools, temperature, or seed.".into());
                }
                let flavor = if profile.provider == ProviderKind::Codex { provider::CloudFlavor::Codex } else { provider::CloudFlavor::ClaudeCode };
                Backend::CloudCli { flavor, executable: profile.cli_executable().expect("official CLI profile").to_path_buf() }
            }
            ProviderKind::Plugin => {
                if profile.engine.is_some() || profile.base_url.is_some() || profile.api_key_env.is_some() || !profile.adapters.is_empty() || profile.tools {
                    return Err("Provider plugins support text profiles with a manifest and model. Local engines, endpoint settings, LoRA and tool calls require a built-in provider.".into());
                }
                Backend::Plugin { manifest: profile.manifest.clone().ok_or("Set manifest on the plugin profile.")? }
            }
            ProviderKind::Demo => {
                if profile.engine.is_some() || profile.base_url.is_some() || profile.api_key_env.is_some()
                    || !profile.adapters.is_empty() || profile.tools || !profile.plugins.is_empty() || !profile.mcp.is_empty() {
                    return Err("The offline demo uses the built-in provider without an engine, endpoint, adapters, or tools.".into());
                }
                Backend::Demo
            }
        };
        provider::validate_backend(&backend).map_err(|error| error.message)?;
        if let Some(routing) = &profile.lora_routing {
            routing.validate(profile, &backend)?;
        }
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
            options: LlamaOptions {
                cache_prompt: profile.cache_prompt.unwrap_or(true),
                kv_cache_type: profile.kv_cache_type.clone(),
                reasoning: profile.reasoning.clone(),
                spec_type: profile.spec_type.clone(),
                spec_draft_model: profile.spec_draft_model.clone(),
                spec_draft_sha256: profile.spec_draft_sha256.clone(),
                spec_draft_n_max: profile.spec_draft_n_max,
                extra_args: profile.extra_args.clone(),
            },
        })
    }
}

fn vault_enabled() -> bool {
    true
}

impl Profile {
    pub fn plugin_manifests(&self) -> Vec<PathBuf> {
        self.plugins
            .iter()
            .chain(self.manifest.iter())
            .chain(self.compaction_plugin.iter())
            .chain(self.tasklist_plugin.iter())
            .chain(self.vault_plugin.iter().filter(|_| self.vault))
            .chain(self.subagent_plugin.iter().filter(|_| self.subagents))
            .chain(self.extensions.iter().map(|extension| &extension.manifest))
            .cloned()
            .collect()
    }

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
        let has_llama_options = self.cache_prompt.is_some()
            || self.kv_cache_type.is_some()
            || self.reasoning.is_some()
            || self.spec_type.is_some()
            || self.spec_draft_model.is_some()
            || self.spec_draft_sha256.is_some()
            || self.spec_draft_n_max.is_some()
            || !self.extra_args.is_empty();
        if has_llama_options && (self.provider != ProviderKind::Llama || self.engine.is_none()) {
            return Err("Managed llama.cpp options (cache_prompt, kv_cache_type, reasoning, spec_type, spec_draft_model, spec_draft_n_max, extra_args) require a managed llama.cpp profile with engine.".into());
        }
        if let Some(kv) = self.kv_cache_type.as_deref() {
            if !matches!(
                kv,
                "f16" | "bf16" | "q8_0" | "q4_0" | "q4_1" | "iq4_nl" | "q5_0" | "q5_1"
            ) {
                return Err(
                    "kv_cache_type must be one of f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1."
                        .into(),
                );
            }
        }
        if let Some(reasoning) = self.reasoning.as_deref() {
            if !matches!(reasoning, "off" | "on" | "auto") {
                return Err("reasoning must be one of off, on, or auto.".into());
            }
        }
        if let Some(spec) = self.spec_type.as_deref() {
            if !matches!(
                spec,
                "ngram-simple"
                    | "ngram-cache"
                    | "ngram-mod"
                    | "ngram-map-k"
                    | "ngram-map-k4v"
                    | "draft-dflash"
                    | "draft-dflash2"
                    | "draft-simple"
                    | "draft-eagle3"
                    | "draft-mtp"
            ) {
                return Err("spec_type must be one of draft-dflash, draft-dflash2, draft-simple, draft-eagle3, draft-mtp, ngram-simple, ngram-cache, ngram-mod, ngram-map-k, or ngram-map-k4v.".into());
            }
            if matches!(
                spec,
                "draft-dflash" | "draft-dflash2" | "draft-simple" | "draft-eagle3"
            ) && self.spec_draft_model.is_none()
            {
                return Err(format!(
                    "spec_type = {spec:?} requires spec_draft_model to be set."
                ));
            }
        }
        if self.spec_draft_sha256.is_some() && self.spec_draft_model.is_none() {
            return Err("spec_draft_sha256 requires spec_draft_model to be set.".into());
        }
        if let Some(draft_max) = self.spec_draft_n_max {
            if self.spec_type.is_none() {
                return Err("spec_draft_n_max requires spec_type to be set.".into());
            }
            if !(1..=128).contains(&draft_max) {
                return Err("spec_draft_n_max must be between 1 and 128.".into());
            }
        }
        if self.extra_args.len() > 32 {
            return Err("A profile may pass at most 32 extra_args to llama-server.".into());
        }
        for arg in &self.extra_args {
            if arg.is_empty() || arg.chars().any(char::is_control) {
                return Err("extra_args entries must be nonempty single-line arguments.".into());
            }
            let flag = arg.split('=').next().unwrap_or(arg.as_str());
            if matches!(
                flag,
                "--host"
                    | "--port"
                    | "--model"
                    | "-m"
                    | "--model-draft"
                    | "--spec-draft-model"
                    | "-md"
                    | "--alias"
                    | "--api-key"
                    | "--lora"
                    | "--lora-scaled"
                    | "--lora-init-without-apply"
                    | "--webui"
                    | "--ctx-size"
                    | "-c"
                    | "--parallel"
                    | "-np"
                    | "--no-cache-prompt"
                    | "--cache-prompt"
            ) {
                return Err(format!(
                    "extra_args may not override managed llama-server flag {flag:?}."
                ));
            }
        }
        if let Some(limit) = self.max_tool_output_bytes {
            if !(256..=1_048_576).contains(&limit) {
                return Err("max_tool_output_bytes must be between 256 and 1048576 bytes.".into());
            }
        }
        if let Some(steps) = self.max_steps {
            if !(1..=200).contains(&steps) {
                return Err("max_steps must be between 1 and 200.".into());
            }
        }
        Ok(())
    }

    pub(crate) fn accepts_images(&self) -> bool {
        let transport_supports_images = match self.provider {
            ProviderKind::Llama => self.base_url.is_some(),
            ProviderKind::Demo | ProviderKind::Plugin => false,
            ProviderKind::OpenAi
            | ProviderKind::OpenAiResponses
            | ProviderKind::Anthropic
            | ProviderKind::LocalCompatible
            | ProviderKind::Codex
            | ProviderKind::ClaudeCode => true,
        };
        transport_supports_images && self.image_input != Some(false)
    }

    pub fn context_tokens(&self) -> u32 {
        self.context_tokens.unwrap_or(match self.provider {
            ProviderKind::Llama | ProviderKind::Demo => 4096,
            _ => 32768,
        })
    }

    pub fn max_output_tokens(&self) -> u32 {
        self.max_output_tokens
            .unwrap_or_else(|| 1024.min(self.context_tokens() / 4))
    }

    pub fn remote(&self) -> bool {
        !matches!(
            self.provider,
            ProviderKind::Llama | ProviderKind::LocalCompatible | ProviderKind::Demo
        )
    }

    pub fn connection_group(&self) -> ConnectionGroup {
        match self.provider {
            ProviderKind::Llama | ProviderKind::LocalCompatible | ProviderKind::Demo => {
                ConnectionGroup::Local
            }
            ProviderKind::Plugin => ConnectionGroup::Other,
            ProviderKind::OpenAi if self.base_url.as_deref().is_some_and(loopback_url) => {
                ConnectionGroup::Local
            }
            _ => ConnectionGroup::Cloud,
        }
    }

    fn endpoint(&self) -> (Option<&str>, Option<&str>) {
        let defaults = match self.provider {
            ProviderKind::OpenAiResponses => (Some(OPENAI_API), Some(OPENAI_KEY)),
            ProviderKind::Anthropic => (Some(ANTHROPIC_API), Some(ANTHROPIC_KEY)),
            _ => (None, None),
        };
        (
            self.base_url.as_deref().or(defaults.0),
            self.api_key_env.as_deref().or(defaults.1),
        )
    }

    fn cli_executable(&self) -> Option<&Path> {
        let (command, _) = self.provider.cli()?;
        Some(self.engine.as_deref().unwrap_or_else(|| Path::new(command)))
    }

    pub fn same_destination(&self, other: &Self) -> bool {
        self.provider == other.provider
            && match self.provider {
                ProviderKind::Llama | ProviderKind::Demo => true,
                ProviderKind::OpenAi
                | ProviderKind::LocalCompatible
                | ProviderKind::OpenAiResponses
                | ProviderKind::Anthropic => {
                    let (current, key) = self.endpoint();
                    let (next, next_key) = other.endpoint();
                    current.map(|url| url.trim_end_matches('/'))
                        == next.map(|url| url.trim_end_matches('/'))
                        && key == next_key
                }
                ProviderKind::Codex | ProviderKind::ClaudeCode => {
                    self.cli_executable() == other.cli_executable()
                }
                ProviderKind::Plugin => {
                    self.manifest == other.manifest && self.model == other.model
                }
            }
    }

    pub fn destination(&self) -> String {
        if self.provider == ProviderKind::Demo {
            return "built-in offline demo".into();
        }
        if let Some(manifest) = &self.manifest {
            return format!("plugin {}", manifest.display());
        }
        if self.provider.cli().is_some() {
            return format!("official {} CLI", self.provider.label());
        }
        if let Some(url) = self
            .endpoint()
            .0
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

pub(crate) fn loopback_url(value: &str) -> bool {
    reqwest::Url::parse(value).is_ok_and(|url| {
        url.host_str().is_some_and(|host| {
            host.eq_ignore_ascii_case("localhost")
                || host
                    .trim_matches(['[', ']'])
                    .parse::<IpAddr>()
                    .is_ok_and(|address| address.is_loopback())
        })
    })
}

pub fn resolve_path(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    let path = explicit
        .or_else(|| env::var_os("TURNQ_CONFIG").map(PathBuf::from))
        .or_else(default_path)
        .ok_or("Set TURNQ_CONFIG to the path of your config.toml.")?;
    if path.is_absolute() {
        return Ok(path);
    }
    env::current_dir()
        .map_err(|error| error.to_string())
        .map(|dir| dir.join(path))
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
