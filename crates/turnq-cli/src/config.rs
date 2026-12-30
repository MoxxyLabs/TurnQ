use crate::hardware::ModelFamily;
use crate::provider::{self, Backend, LlamaOptions, LocalAdapter};

pub(crate) const KERN_QWEN4_DEFAULT_TEMPERATURE: f64 = 0.2;
/// The temperature the KERN-9B benchmarks ran with.
pub(crate) const KERN_9B_DEFAULT_TEMPERATURE: f64 = 0.4;
/// Locked SWE / agent-turn reasoning budget (confirmed by P1.M21 think-sweep `KEEP_1024`).
pub(crate) const KERN_QWEN4_DEFAULT_SWE_REASONING_BUDGET: i64 = 1_024;
/// Gentle anti-repetition defaults for Qwen4 / `kern@35B` at low temperature.
pub(crate) const KERN_QWEN4_DEFAULT_PRESENCE_PENALTY: f64 = 0.4;
pub(crate) const KERN_QWEN4_DEFAULT_DRY_MULTIPLIER: f64 = 0.5;
pub(crate) const KERN_QWEN4_DEFAULT_DRY_BASE: f64 = 1.75;
pub(crate) const KERN_QWEN4_DEFAULT_DRY_ALLOWED_LENGTH: u32 = 4;
/// Hard per-request ceiling so a misconfigured profile cannot emit a 32K+ token runaway.
pub(crate) const HARD_MAX_STEP_OUTPUT_TOKENS: u32 = 16_384;
pub(crate) const HARD_MAX_STEP_OUTPUT_TOKENS_XHIGH: u32 = 16_384;
pub(crate) const MIN_CONTEXT_TOKENS: u32 = 128;

/// Parse a user-supplied context window size such as `32768` or `32k`.
pub fn parse_context_tokens(raw: &str) -> Result<u32, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Context size must be a token count like 8192 or 32k (at least 128).".into());
    }
    let tokens = if let Some(prefix) = trimmed
        .strip_suffix('k')
        .or_else(|| trimmed.strip_suffix('K'))
    {
        let prefix = prefix.trim();
        let count = prefix.parse::<u32>().map_err(|_| {
            "Context size must be a token count like 8192 or 32k (at least 128).".to_owned()
        })?;
        count.checked_mul(1024).ok_or_else(|| {
            "Context size is too large. Use a token count like 32k or 131072.".to_owned()
        })?
    } else {
        trimmed.parse::<u32>().map_err(|_| {
            "Context size must be a token count like 8192 or 32k (at least 128).".to_owned()
        })?
    };
    if tokens < MIN_CONTEXT_TOKENS {
        return Err(format!(
            "Context size must be at least {MIN_CONTEXT_TOKENS} tokens."
        ));
    }
    Ok(tokens)
}

/// Compact display label for a context size (`32K` for exact KiB multiples, raw number otherwise).
pub fn format_context_tokens(tokens: u32) -> String {
    if tokens >= 1024 && tokens % 1024 == 0 {
        format!("{}K", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

/// Options that existed before 0.1.0-alpha.16 and are no longer read.
const REMOVED_OPTIONS: &[&str] = &[
    "statusline",
    "tasklist",
    "tasklist_plugin",
    "vault",
    "vault_plugin",
    "managed_policy",
    "image_input",
    "manifest",
    "compaction_plugin",
    "subagents",
    "subagent_profiles",
    "subagent_plugin",
    "plugins",
    "skills",
    "extensions",
    "mcp",
    "skill",
];
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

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
    cartridges: BTreeMap<String, CartridgeConfig>,
    #[serde(default)]
    pub mcp_servers: BTreeMap<String, crate::mcp::ServerConfig>,
}

/// How much the model reasons before it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Thinking {
    /// The model's chat template decides.
    Auto,
    Off,
    On,
    Low,
    Medium,
    High,
    XHigh,
}

impl Thinking {
    pub const CHOICES: &'static str = "off, low, medium, high, xhigh, on or auto";

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "auto" => Self::Auto,
            "off" => Self::Off,
            "on" => Self::On,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" | "x-high" => Self::XHigh,
            _ => return None,
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::On => "on",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// The level for a request whose reasoning nobody reads. KERN's template
    /// starts the prompt the same way for off and medium, so the engine keeps
    /// what it has read of the conversation.
    pub fn quiet(self) -> Self {
        match self {
            Self::Medium => Self::Off,
            level => level,
        }
    }

    /// Arguments for the chat template. Qwen and KERN templates read
    /// `enable_thinking`. Legacy KERN-27B reads `low`/`medium`/`xhigh`, while
    /// Qwen4-35B-A3B accepts only `low`, `high`, `xhigh` and `off` (rejecting
    /// `medium` with a template exception) and supports `preserve_thinking`.
    pub fn template_kwargs_for(
        self,
        family: ModelFamily,
        preserve_thinking: Option<bool>,
    ) -> Option<Value> {
        let is_qwen4 = family == ModelFamily::KernQwen4;
        let effort = match self {
            Self::Auto => {
                return preserve_thinking.map(|preserve| json!({"preserve_thinking": preserve}));
            }
            Self::Off => {
                let mut kwargs = json!({"enable_thinking": false});
                if let Some(preserve) = preserve_thinking {
                    kwargs["preserve_thinking"] = json!(preserve);
                }
                return Some(kwargs);
            }
            Self::On => None,
            Self::Low => Some("low"),
            Self::Medium if is_qwen4 => Some("high"),
            Self::Medium => Some("medium"),
            Self::High if is_qwen4 => Some("high"),
            Self::High | Self::XHigh => Some("xhigh"),
        };
        let mut kwargs = json!({"enable_thinking": true});
        if let Some(effort) = effort {
            kwargs["reasoning_effort"] = json!(effort);
        }
        if let Some(preserve) = preserve_thinking {
            kwargs["preserve_thinking"] = json!(preserve);
        }
        Some(kwargs)
    }

    /// The level as an OpenAI-style `reasoning_effort`, for cloud APIs.
    pub fn reasoning_effort(self) -> Option<&'static str> {
        match self {
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
            Self::XHigh => Some("xhigh"),
            Self::Auto | Self::Off | Self::On => None,
        }
    }

    /// Per-request token budget for `llama-server`'s `reasoning_budget_tokens`
    /// sampler. Overrides any server-level `--reasoning-budget` (such as Qwen4's
    /// default 1024) so `low`, `medium`, `high`, `xhigh`, and `on` actually change depth
    /// even when a model's chat template only checks `enable_thinking`.
    ///
    /// `on` picks by task type: a turn that can call tools gets 1,024, the budget
    /// every published KERN agent number was measured at; a plain question gets
    /// 4,096, where LiveCodeBench v6 medium stopped improving.
    pub fn reasoning_budget_tokens(
        self,
        max_output_tokens: Option<u32>,
        has_tools: bool,
    ) -> Option<i64> {
        let budget = match self {
            Self::Auto => return None,
            Self::Off => return Some(0),
            Self::On if has_tools => KERN_QWEN4_DEFAULT_SWE_REASONING_BUDGET,
            Self::On => 4_096_i64,
            Self::Low => 1_024_i64,
            Self::Medium => 2_048_i64,
            Self::High => 4_096_i64,
            Self::XHigh => 8_192_i64,
        };
        let capped = match max_output_tokens {
            Some(max_out) if max_out > 0 => {
                // Keep at least 25% of step output tokens for the reply / tool call.
                let safe_cap = ((i64::from(max_out) * 3) / 4).max(128);
                budget.min(safe_cap)
            }
            _ => budget,
        };
        Some(capped)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ProviderKind {
    #[serde(rename = "strata", alias = "turnq", alias = "builtin")]
    Strata,
    #[serde(rename = "llama.cpp")]
    Llama,
    #[serde(rename = "openai-compatible")]
    OpenAi,
    #[serde(rename = "local-openai-compatible")]
    LocalCompatible,
    #[serde(rename = "demo")]
    Demo,
}

impl ProviderKind {
    pub(crate) fn config_id(self) -> &'static str {
        match self {
            Self::Strata => "strata",
            Self::Llama => "llama.cpp",
            Self::OpenAi => "openai-compatible",
            Self::LocalCompatible => "local-openai-compatible",
            Self::Demo => "demo",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Strata => "TurnQ Engine (Strata)",
            Self::Llama => "llama.cpp",
            Self::OpenAi | Self::LocalCompatible => "local server",
            Self::Demo => "demo",
        }
    }

    /// True when TurnQ manages the local GGUF engine lifecycle directly
    /// (built-in RustingStrata daemon or managed `llama-server`).
    pub(crate) fn is_local_managed(self) -> bool {
        matches!(self, Self::Strata | Self::Llama)
    }
}

/// A profile's `context_tokens`: a token count, or `"auto"` for the largest context
/// that fits this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "RawContextSetting")]
enum ContextSetting {
    Auto,
    Tokens(u32),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawContextSetting {
    Tokens(u32),
    Word(String),
}

impl TryFrom<RawContextSetting> for ContextSetting {
    type Error = String;

    fn try_from(raw: RawContextSetting) -> Result<Self, String> {
        match raw {
            RawContextSetting::Tokens(tokens) => Ok(Self::Tokens(tokens)),
            RawContextSetting::Word(word) if word.trim().eq_ignore_ascii_case("auto") => {
                Ok(Self::Auto)
            }
            RawContextSetting::Word(word) => Err(format!(
                "Set context_tokens to a token count or \"auto\", not {word:?}."
            )),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub provider: ProviderKind,
    pub model: String,
    pub(crate) engine: Option<PathBuf>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    #[serde(default)]
    allow_remote: bool,
    #[serde(default)]
    pub adapters: Vec<String>,
    #[serde(default)]
    pub lora_routing: Option<crate::routing::Routing>,
    context_tokens: Option<ContextSetting>,
    max_output_tokens: Option<u32>,
    #[serde(default)]
    pub tools: bool,
    pub system_prompt: Option<String>,
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub dry_multiplier: Option<f64>,
    #[serde(default)]
    pub include_usage: bool,
    #[serde(default)]
    pub include_reasoning: Option<bool>,
    pub cache_prompt: Option<bool>,
    pub vision: Option<bool>,
    /// Override bijective U+2060 control-tag escaping on wire/SSE. Default: on for
    /// local/managed `llama.cpp` Qwen/KERN profiles, off for `openai-compatible`,
    /// `local-openai-compatible`, `allow_remote = true`, and non-Qwen/KERN models.
    pub escape_control_tags: Option<bool>,
    pub kv_cache_type: Option<String>,
    pub reasoning: Option<String>,
    /// Keep prior assistant `reasoning_content` across turns and pass
    /// `preserve_thinking` in `chat_template_kwargs`. Defaults to `true` for
    /// local Qwen4 / `kern@35B` profiles (`llama.cpp` and `local-openai-compatible`),
    /// and `false` elsewhere.
    pub preserve_thinking: Option<bool>,
    pub spec_type: Option<String>,
    pub spec_draft_model: Option<PathBuf>,
    pub spec_draft_sha256: Option<String>,
    pub spec_draft_n_max: Option<u32>,
    pub parallel_sessions: Option<u32>,
    #[serde(default)]
    pub extra_args: Vec<String>,
    #[serde(default)]
    pub coding_tools: bool,
    /// Include the auto-detected OS/PATH environment note in the system prompt
    /// when `coding_tools = true`. Defaults to `true`; set `false` to disable
    /// (for example in adapter evals trained without the note).
    pub environment_preamble: Option<bool>,
    #[serde(default)]
    pub computer_control: bool,
    #[serde(default)]
    pub foundry: bool,
    #[serde(default)]
    pub foundry_indexes: Vec<String>,
    #[serde(default)]
    pub doc_packs: Option<crate::foundry_packs::DocPacksMode>,
    #[serde(default)]
    pub nav_mode: Option<crate::code_nav::ReadPolicy>,
    pub max_tool_output_bytes: Option<usize>,
    /// Ignored. Kept so older config.toml files written by `turnq install` still load.
    #[allow(dead_code)]
    max_steps: Option<usize>,
    pub completion_check: Option<crate::completion_check::Setting>,
    pub completion_check_timeout_secs: Option<u64>,
    pub completion_check_before_secs: Option<u64>,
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
    #[serde(default)]
    #[allow(dead_code)]
    workspace_files: Vec<String>,
}

/// A copy of a base model file with a patch cartridge written in. It runs in
/// place of the base in projects that match one of its doc packs.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CartridgeConfig {
    file: PathBuf,
    base: String,
    sha256: String,
    base_sha256: String,
    patch_sha256: Option<String>,
    #[serde(default)]
    packs: Vec<String>,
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
                content.as_bytes()[..span.start.min(content.len())]
                    .iter()
                    .filter(|b| **b == b'\n')
                    .count()
                    + 1
            });
            let location = match line {
                Some(line) => format!("{} line {line}", path.display()),
                None => path.display().to_string(),
            };
            let message = error.message();
            let removed = REMOVED_OPTIONS
                .iter()
                .find(|name| message.contains(&format!("unknown field `{name}`")));
            match removed {
                Some(name) => format!(
                    "Invalid configuration at {location}: `{name}` was removed in this version of TurnQ. Delete it from the file."
                ),
                None if message.contains("unknown variant") && message.contains("`llama.cpp`") => format!(
                    "Invalid configuration at {location}: this provider was removed. TurnQ runs local and LAN models (llama.cpp or an OpenAI-compatible server). Run turnq setup to add one."
                ),
                None => format!("Invalid configuration at {location} ({message})"),
            }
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
        for cartridge in config.cartridges.values_mut() {
            cartridge.file = directory.join(&cartridge.file);
        }
        for (name, server) in &mut config.mcp_servers {
            server.resolve(name, directory).map_err(|error| {
                format!("Invalid configuration at {} ({error})", path.display())
            })?;
        }
        config.path = path;
        Ok(config)
    }

    pub fn path(&self) -> &Path {
        &self.path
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
            ProviderKind::Strata => {
                if profile.base_url.is_some() {
                    return Err(
                        "Built-in strata profiles run local GGUF models directly without base_url."
                            .into(),
                    );
                }
                self.managed_strata_backend(profile)?
            }
            ProviderKind::Llama => match (&profile.engine, &profile.base_url) {
                (Some(engine), None) if crate::embedded_engine::is_builtin_engine(engine) => {
                    self.managed_strata_backend(profile)?
                }
                (Some(engine), None) => self.managed_backend(profile, engine)?,
                (None, Some(base_url)) => Backend::LocalEndpoint {
                    base_url: base_url.clone(),
                    api_key_env: profile.api_key_env.clone(),
                    reasoning_effort: false,
                    vision: profile.vision,
                    allow_remote: profile.allow_remote,
                    adapters: self.endpoint_adapters(profile)?,
                },
                _ => return Err("Set either engine or base_url on a llama.cpp profile.".into()),
            },
            ProviderKind::OpenAi | ProviderKind::LocalCompatible => {
                if profile.engine.is_some() || !profile.adapters.is_empty() {
                    return Err("OpenAI-compatible profiles support base_url and api_key_env. Local engines and LoRA require a llama.cpp profile.".into());
                }
                Backend::LocalEndpoint {
                    base_url: profile
                        .base_url
                        .clone()
                        .ok_or("Set base_url on the OpenAI-compatible profile.")?,
                    api_key_env: profile.api_key_env.clone(),
                    reasoning_effort: profile.provider == ProviderKind::OpenAi,
                    vision: profile.vision,
                    allow_remote: profile.allow_remote,
                    adapters: Vec::new(),
                }
            }
            ProviderKind::Demo => {
                if profile.engine.is_some()
                    || profile.base_url.is_some()
                    || profile.api_key_env.is_some()
                    || !profile.adapters.is_empty()
                    || profile.tools
                {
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

    pub(crate) fn registered_models(&self) -> Vec<(String, PathBuf)> {
        self.models
            .iter()
            .map(|(name, model)| (name.clone(), model.file.clone()))
            .collect()
    }

    pub(crate) fn registered_adapters(&self) -> Vec<(String, PathBuf)> {
        self.adapters
            .iter()
            .map(|(name, adapter)| (name.clone(), adapter.file.clone()))
            .collect()
    }

    pub(crate) fn registered_adapters_with_base(&self) -> Vec<(String, String, PathBuf)> {
        self.adapters
            .iter()
            .map(|(name, adapter)| (name.clone(), adapter.base.clone(), adapter.file.clone()))
            .collect()
    }

    pub(crate) fn referenced_artifact_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        for model in self.models.values() {
            paths.push(model.file.clone());
        }
        for adapter in self.adapters.values() {
            paths.push(adapter.file.clone());
        }
        for profile in self.profiles.values() {
            if let Some(draft) = &profile.spec_draft_model {
                paths.push(draft.clone());
            }
            paths.extend(profile.shard_paths());
        }
        paths
    }

    fn endpoint_adapters(
        &self,
        profile: &Profile,
    ) -> Result<Vec<provider::EndpointAdapter>, String> {
        let mut adapters = Vec::new();
        for alias in &profile.adapters {
            if adapters
                .iter()
                .any(|entry: &provider::EndpointAdapter| &entry.alias == alias)
            {
                return Err(format!("Duplicate adapter {alias:?}."));
            }
            let file = if let Some(registered) = self.adapters.get(alias) {
                if registered.base != profile.model {
                    return Err(format!(
                        "Adapter {alias:?} targets {:?}, profile model is {:?}.",
                        registered.base, profile.model
                    ));
                }
                Some(registered.file.clone())
            } else {
                None
            };
            adapters.push(provider::EndpointAdapter {
                alias: alias.clone(),
                file,
            });
        }
        Ok(adapters)
    }

    /// The cartridge that runs in place of model `id` in the current directory:
    /// the one whose doc packs match most of the project, the first by name on
    /// a tie. A cartridge made from another file of the model is left out.
    fn mounted_cartridge(&self, id: &str) -> Option<&CartridgeConfig> {
        let base_sha = self.models.get(id)?.sha256.as_deref()?;
        let fitting: Vec<_> = self
            .cartridges
            .values()
            .filter(|cartridge| {
                cartridge.base == id
                    && !cartridge.packs.is_empty()
                    && cartridge.base_sha256.eq_ignore_ascii_case(base_sha)
                    && cartridge.file.is_file()
            })
            .collect();
        if fitting.is_empty() {
            return None;
        }
        let active = crate::foundry_packs::resolve_active_packs(
            &env::current_dir().ok()?,
            &crate::foundry_packs::DocPacksMode::Auto,
        );
        let mut best = None;
        let mut best_count = 0;
        for cartridge in fitting {
            let count = cartridge
                .packs
                .iter()
                .filter(|name| active.iter().any(|pack| pack.eq_ignore_ascii_case(name)))
                .count();
            if count > best_count {
                best_count = count;
                best = Some(cartridge);
            }
        }
        best
    }

    /// The name of the cartridge `backend` runs, if it runs one.
    pub(crate) fn cartridge_of(&self, backend: &Backend) -> Option<&str> {
        let model_file = backend.managed_model_file()?;
        self.cartridges
            .iter()
            .find(|(_, cartridge)| cartridge.file.as_path() == model_file)
            .map(|(name, _)| name.as_str())
    }

    /// The file and SHA-256 of cartridge `alias`, when it was built from the
    /// base file `base_sha` and the patch `patch_sha`.
    pub(crate) fn cartridge_file(
        &self,
        alias: &str,
        base_sha: &str,
        patch_sha: &str,
    ) -> Option<(&Path, &str)> {
        let cartridge = self.cartridges.get(alias)?;
        (cartridge.base_sha256.eq_ignore_ascii_case(base_sha)
            && cartridge
                .patch_sha256
                .as_deref()
                .is_some_and(|sha| sha.eq_ignore_ascii_case(patch_sha)))
        .then_some((cartridge.file.as_path(), cartridge.sha256.as_str()))
    }

    /// The file and recorded SHA-256 of a registered model.
    pub(crate) fn model_file(&self, id: &str) -> Option<(&Path, Option<&str>)> {
        self.models
            .get(id)
            .map(|model| (model.file.as_path(), model.sha256.as_deref()))
    }

    fn managed_strata_backend(&self, profile: &Profile) -> Result<Backend, String> {
        let (model_file, model_digest, context_tokens, adapters, options) =
            self.resolve_managed_parts(profile, true)?;
        Ok(Backend::Strata {
            model_file,
            model_digest,
            context_tokens,
            adapters,
            options,
        })
    }

    fn managed_backend(&self, profile: &Profile, engine: &Path) -> Result<Backend, String> {
        let (model_file, model_digest, context_tokens, adapters, options) =
            self.resolve_managed_parts(profile, false)?;
        Ok(Backend::Llama {
            engine: crate::engine_install::resolve(engine),
            model_file,
            model_digest,
            context_tokens,
            adapters,
            options,
        })
    }

    fn resolve_managed_parts(
        &self,
        profile: &Profile,
        is_strata: bool,
    ) -> Result<
        (
            PathBuf,
            Option<String>,
            u32,
            Vec<LocalAdapter>,
            LlamaOptions,
        ),
        String,
    > {
        let model = self.models.get(&profile.model).ok_or_else(|| {
            format!(
                "Register model {:?} under [models] with its GGUF file.",
                profile.model
            )
        })?;
        let cartridge = self.mounted_cartridge(&profile.model);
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
            // A cartridge replaces whole expert tensors of its base and keeps
            // every shape, so an adapter made for that base fits it too.
            let base_digest = match (&adapter.base_sha256, cartridge) {
                (Some(pinned), Some(cartridge))
                    if pinned.eq_ignore_ascii_case(&cartridge.base_sha256) =>
                {
                    Some(cartridge.sha256.clone())
                }
                (pinned, _) => pinned.clone(),
            };
            adapters.push(LocalAdapter {
                alias: alias.clone(),
                path: adapter.file.clone(),
                digest: adapter.sha256.clone(),
                base_digest,
            });
        }
        let options = LlamaOptions {
            cache_prompt: profile.cache_prompt.unwrap_or(true),
            kv_cache_type: profile.kv_cache_type.clone(),
            spec_type: profile.spec_type.clone(),
            spec_draft_model: profile.spec_draft_model.clone(),
            spec_draft_sha256: profile.spec_draft_sha256.clone(),
            spec_draft_n_max: profile.spec_draft_n_max,
            parallel_sessions: profile.parallel_sessions,
            extra_args: profile.extra_args.clone(),
        };
        let context_tokens = if profile.context_is_auto() {
            provider::daemon::auto_context_tokens_for_backend(
                is_strata,
                &model.file,
                &profile.model,
                &options,
            )
        } else {
            profile.context_tokens()
        };
        Ok((
            cartridge.map_or(&model.file, |c| &c.file).clone(),
            match cartridge {
                Some(cartridge) => Some(cartridge.sha256.clone()),
                None => model.sha256.clone(),
            },
            context_tokens,
            adapters,
            options,
        ))
    }
}

impl Profile {
    /// Whether the session-start environment note should be attached to the
    /// system prompt for this profile.
    pub fn environment_preamble_enabled(&self) -> bool {
        self.coding_tools && self.environment_preamble.unwrap_or(true)
    }

    /// Extra shards of a split model, which only `extra_args` name.
    pub(crate) fn shard_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let mut args = self.extra_args.iter();
        while let Some(arg) = args.next() {
            let listed = match arg.split_once('=') {
                Some(("--ple" | "--shard", listed)) => Some(listed),
                None if matches!(arg.as_str(), "--ple" | "--shard") => {
                    args.next().map(String::as_str)
                }
                _ => None,
            };
            paths.extend(
                listed
                    .into_iter()
                    .flat_map(|l| l.split(','))
                    .map(PathBuf::from),
            );
        }
        paths
    }

    pub fn should_include_reasoning(&self) -> bool {
        self.include_reasoning.unwrap_or(true)
    }

    fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("A profile needs a nonempty model alias or deployment ID.".into());
        }
        // An auto context is sized at startup; output beyond it is halved at runtime.
        if (!self.context_is_auto()
            && (self.context_tokens() < 128 || self.max_output_tokens() >= self.context_tokens()))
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
        if self
            .presence_penalty
            .is_some_and(|value| !value.is_finite() || !(-2.0..=2.0).contains(&value))
        {
            return Err("Set presence_penalty between -2 and 2.".into());
        }
        if self
            .dry_multiplier
            .is_some_and(|value| !value.is_finite() || !(0.0..=4.0).contains(&value))
        {
            return Err("Set dry_multiplier between 0 and 4.".into());
        }
        if self.provider.is_local_managed() && self.api_key_env.is_some() {
            return Err("api_key_env is available on OpenAI-compatible profiles.".into());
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
            || self.spec_type.is_some()
            || self.spec_draft_model.is_some()
            || self.spec_draft_sha256.is_some()
            || self.spec_draft_n_max.is_some()
            || self.parallel_sessions.is_some()
            || !self.extra_args.is_empty();
        let is_managed_engine = self.provider == ProviderKind::Strata
            || (self.provider == ProviderKind::Llama && self.engine.is_some());
        if has_llama_options && !is_managed_engine {
            return Err("Managed engine options (cache_prompt, kv_cache_type, spec_type, spec_draft_model, spec_draft_n_max, parallel_sessions, extra_args) require a built-in strata profile or a managed llama.cpp profile with engine.".into());
        }
        if self.vision.is_some() && self.base_url.is_none() {
            return Err("vision applies to profiles with base_url. A managed local profile takes images when extra_args has --mmproj.".into());
        }
        if self
            .parallel_sessions
            .is_some_and(|sessions| !(1..=8).contains(&sessions))
        {
            return Err("parallel_sessions must be between 1 and 8.".into());
        }
        if let Some(kv) = self.kv_cache_type.as_deref() {
            if !matches!(
                kv,
                "f16"
                    | "bf16"
                    | "q8"
                    | "q8_0"
                    | "q4"
                    | "q4_0"
                    | "q4_1"
                    | "iq4_nl"
                    | "q5"
                    | "q5_0"
                    | "q5_1"
                    | "q2"
                    | "turbo4"
                    | "turbo3"
                    | "turbo2"
            ) {
                return Err(
                    "kv_cache_type must be one of f16, bf16, q8_0, q8, q4_0, q4, q4_1, iq4_nl, q5_0, q5, q5_1, q2, turbo4, turbo3, or turbo2."
                        .into(),
                );
            }
        }
        if let Some(reasoning) = self.reasoning.as_deref() {
            if Thinking::parse(reasoning).is_none() {
                return Err(format!("reasoning must be one of {}.", Thinking::CHOICES));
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
        if let Some(seconds) = self.completion_check_timeout_secs {
            if !(1..=86_400).contains(&seconds) {
                return Err("completion_check_timeout_secs must be between 1 and 86400.".into());
            }
        }
        if self
            .completion_check_before_secs
            .is_some_and(|seconds| seconds > 86_400)
        {
            return Err("completion_check_before_secs must be between 0 and 86400.".into());
        }
        Ok(())
    }

    /// The configured token count. An auto context only resolves for a managed engine,
    /// through `Config::backend`; elsewhere it counts as unset.
    pub fn context_tokens(&self) -> u32 {
        match self.context_tokens {
            Some(ContextSetting::Tokens(tokens)) => tokens,
            Some(ContextSetting::Auto) | None => match self.provider {
                ProviderKind::Strata | ProviderKind::Llama | ProviderKind::Demo => 4096,
                _ => 32768,
            },
        }
    }

    pub fn context_is_auto(&self) -> bool {
        self.context_tokens == Some(ContextSetting::Auto)
    }

    pub fn max_output_tokens(&self) -> u32 {
        self.max_output_tokens
            .unwrap_or_else(|| 1024.min(self.context_tokens() / 4))
    }

    pub fn effective_max_output_tokens(&self) -> u32 {
        self.max_output_tokens().min(HARD_MAX_STEP_OUTPUT_TOKENS)
    }

    pub(crate) fn model_family_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> ModelFamily {
        if self.is_kern_qwen4(profile_name, model_file) {
            return ModelFamily::KernQwen4;
        }
        let from_model = ModelFamily::from_hint(&self.model, None);
        if from_model != ModelFamily::Other {
            return from_model;
        }
        let from_profile = ModelFamily::from_hint(profile_name, None);
        if from_profile != ModelFamily::Other {
            return from_profile;
        }
        model_file
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|name| ModelFamily::from_hint(name, None))
            .unwrap_or(ModelFamily::Other)
    }

    /// Whether multi-turn reasoning preservation (`preserve_thinking`) is sent
    /// to the chat template and retained across turns until compaction trims it.
    pub fn effective_preserve_thinking_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> Option<bool> {
        if let Some(explicit) = self.preserve_thinking {
            return Some(explicit);
        }
        (matches!(
            self.provider,
            ProviderKind::Strata | ProviderKind::Llama | ProviderKind::LocalCompatible
        ) && self.is_kern_qwen4(profile_name, model_file))
        .then_some(true)
    }

    fn is_kern_qwen4(&self, profile_name: &str, model_file: Option<&Path>) -> bool {
        ModelFamily::from_hint(&self.model, None) == ModelFamily::KernQwen4
            || ModelFamily::from_hint(profile_name, None) == ModelFamily::KernQwen4
            || model_file
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .is_some_and(|name| ModelFamily::from_hint(name, None) == ModelFamily::KernQwen4)
    }

    /// Whether bijective U+2060 control-tag escaping is enabled for this profile.
    /// Defaults to `true` only for local/managed `strata` or `llama.cpp` Qwen4/KERN-35B profiles
    /// (detected by `is_kern_qwen4`, with `allow_remote = false`), and `false` for
    /// `openai-compatible`, `local-openai-compatible`, remote endpoints, and other models.
    pub fn effective_escape_control_tags_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> bool {
        if let Some(explicit) = self.escape_control_tags {
            return explicit;
        }
        self.provider.is_local_managed()
            && !self.allow_remote
            && self.is_kern_qwen4(profile_name, model_file)
    }

    /// Default low temperature (`0.2`) for Qwen4 / `kern@35B` profiles while
    /// allowing any explicit `temperature` in `config.toml` to override it.
    pub fn effective_temperature_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> Option<f64> {
        if let Some(temp) = self.temperature {
            return Some(temp);
        }
        self.is_kern_qwen4(profile_name, model_file)
            .then_some(KERN_QWEN4_DEFAULT_TEMPERATURE)
    }

    /// Gentle default `presence_penalty` (`0.4`) for Qwen4 / `kern@35B` profiles
    /// to prevent repetitive loops at low temperature; overridable in `config.toml`.
    pub fn effective_presence_penalty_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> Option<f64> {
        if let Some(pp) = self.presence_penalty {
            return Some(pp);
        }
        self.is_kern_qwen4(profile_name, model_file)
            .then_some(KERN_QWEN4_DEFAULT_PRESENCE_PENALTY)
    }

    /// Default DRY repetition-breaker (`0.5`) for managed local Qwen4 / `kern@35B`
    /// profiles (`dry_allowed_length = 4` preserves code identifiers and JSON syntax).
    pub fn effective_dry_multiplier_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> Option<f64> {
        if let Some(dry) = self.dry_multiplier {
            return (dry > 0.0).then_some(dry);
        }
        (self.provider.is_local_managed() && self.is_kern_qwen4(profile_name, model_file))
            .then_some(KERN_QWEN4_DEFAULT_DRY_MULTIPLIER)
    }

    /// The thinking level this profile starts with.
    pub fn effective_doc_packs(&self) -> crate::foundry_packs::DocPacksMode {
        if let Some(mode) = &self.doc_packs {
            return mode.clone();
        }
        if self.coding_tools {
            crate::foundry_packs::DocPacksMode::Auto
        } else {
            crate::foundry_packs::DocPacksMode::Off
        }
    }

    pub fn effective_nav_policy(&self) -> crate::code_nav::ReadPolicy {
        if let Some(mode) = self.nav_mode {
            return mode;
        }
        if self.coding_tools {
            crate::code_nav::ReadPolicy::SmartV1
        } else {
            crate::code_nav::ReadPolicy::Legacy
        }
    }

    pub fn thinking(&self) -> Thinking {
        self.reasoning
            .as_deref()
            .and_then(Thinking::parse)
            .unwrap_or(Thinking::Auto)
    }

    /// Default thinking level for a session, locking `Thinking::On` (`reasoning_budget = 1024`
    /// on tool/SWE turns) for Qwen4 / `kern@35B` coding profiles when `reasoning` is unset.
    pub fn effective_thinking_for(
        &self,
        profile_name: &str,
        model_file: Option<&Path>,
    ) -> Thinking {
        if self.reasoning.is_some() {
            return self.thinking();
        }
        if self.coding_tools && self.is_kern_qwen4(profile_name, model_file) {
            return Thinking::On;
        }
        self.thinking()
    }

    pub fn destination(&self) -> String {
        if self.provider == ProviderKind::Demo {
            return "built-in offline demo".into();
        }
        match self
            .base_url
            .as_deref()
            .and_then(|url| reqwest::Url::parse(url).ok())
        {
            Some(url) => {
                let host = url.host_str().unwrap_or("unknown host");
                match url.port() {
                    Some(port) => format!("{host}:{port}"),
                    None => host.to_owned(),
                }
            }
            None => "managed llama-server".into(),
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_example_configurations_load() {
        for (name, content) in [
            ("config.toml", include_str!("../../../examples/config.toml")),
            (
                "lora-routing.toml",
                include_str!("../../../examples/lora-routing.toml"),
            ),
        ] {
            if let Err(error) = Config::from_toml(PathBuf::from(name), content) {
                panic!("{name}: {error}");
            }
        }
    }

    #[test]
    fn only_cloud_profiles_send_reasoning_effort() {
        for (provider, expected) in [
            ("openai-compatible", true),
            ("local-openai-compatible", false),
            ("llama.cpp", false),
        ] {
            let config = Config::from_toml(
                PathBuf::from("config.toml"),
                &format!("schema = 1\ndefault_profile = \"p\"\n\n[profiles.p]\nprovider = \"{provider}\"\nmodel = \"m\"\nbase_url = \"http://127.0.0.1:8080/v1\"\ncontext_tokens = 32768\n"),
            )
            .unwrap();
            let backend = config.backend(&config.profiles["p"]).unwrap();
            assert!(
                matches!(backend, Backend::LocalEndpoint { reasoning_effort, .. } if reasoning_effort == expected),
                "{provider}"
            );
        }
    }

    #[test]
    fn control_tag_escaping_defaults_to_local_llama_qwen4_only_and_covers_managed() {
        let cases = [
            // Cloud/remote/openai-compatible profiles stay off by default (byte-identical to main).
            (
                "provider = \"openai-compatible\"\nmodel = \"kern-35b\"\nbase_url = \"http://127.0.0.1:8080/v1\"\n",
                None,
                false,
            ),
            (
                "provider = \"local-openai-compatible\"\nmodel = \"Qwen4-35B\"\nbase_url = \"http://127.0.0.1:8080/v1\"\n",
                None,
                false,
            ),
            (
                "provider = \"llama.cpp\"\nmodel = \"kern-35b\"\nbase_url = \"https://api.example.com/v1\"\nallow_remote = true\n",
                None,
                false,
            ),
            // Non-Qwen4 llama.cpp models stay off by default.
            (
                "provider = \"llama.cpp\"\nmodel = \"llama-3.3-70b\"\nbase_url = \"http://127.0.0.1:8080/v1\"\n",
                None,
                false,
            ),
            // Local llama.cpp Qwen4/KERN-35B profiles turn on by default.
            (
                "provider = \"llama.cpp\"\nmodel = \"kern-35b\"\nbase_url = \"http://127.0.0.1:8080/v1\"\n",
                None,
                true,
            ),
            (
                "provider = \"llama.cpp\"\nmodel = \"Qwen4-35B-A3B\"\nbase_url = \"http://127.0.0.1:8080/v1\"\n",
                None,
                true,
            ),
            // Managed llama.cpp profile detects Qwen4 from the GGUF file name as well.
            (
                "provider = \"llama.cpp\"\nmodel = \"local-alias\"\nengine = \"llama-server\"\n",
                Some(Path::new("/models/Qwen4-35B-A3B-UD-IQ4_XS.gguf")),
                true,
            ),
            (
                "provider = \"llama.cpp\"\nmodel = \"local-alias\"\nengine = \"llama-server\"\n",
                Some(Path::new("/models/llama-3.3-70b.gguf")),
                false,
            ),
            // Explicit profile override wins in both directions.
            (
                "provider = \"llama.cpp\"\nmodel = \"kern-35b\"\nbase_url = \"http://127.0.0.1:8080/v1\"\nescape_control_tags = false\n",
                None,
                false,
            ),
            (
                "provider = \"openai-compatible\"\nmodel = \"gpt\"\nbase_url = \"http://127.0.0.1:8080/v1\"\nescape_control_tags = true\n",
                None,
                true,
            ),
        ];
        for (body, model_file, expected) in cases {
            let config = Config::from_toml(
                PathBuf::from("config.toml"),
                &format!("schema = 1\ndefault_profile = \"p\"\n\n[profiles.p]\n{body}context_tokens = 32768\n"),
            )
            .unwrap();
            let got = config.profiles["p"].effective_escape_control_tags_for("p", model_file);
            assert_eq!(got, expected, "{body} model_file={model_file:?}");
        }
    }

    #[test]
    fn parallel_sessions_needs_a_managed_engine_and_stays_in_range() {
        let profile = |extra: &str| -> Profile {
            toml::from_str(&format!("provider='llama.cpp'\nmodel='m'\n{extra}")).unwrap()
        };
        assert!(profile("engine='llama-server'\nparallel_sessions=4")
            .validate()
            .is_ok());
        for sessions in [0, 9] {
            assert_eq!(
                profile(&format!(
                    "engine='llama-server'\nparallel_sessions={sessions}"
                ))
                .validate()
                .unwrap_err(),
                "parallel_sessions must be between 1 and 8."
            );
        }
        assert!(
            profile("base_url='http://127.0.0.1:8080/v1'\nparallel_sessions=2")
                .validate()
                .unwrap_err()
                .contains("parallel_sessions")
        );
    }

    #[test]
    fn qwen4_profiles_default_to_low_temperature_with_override_and_capped_output() {
        let qwen4: Profile = toml::from_str(
            "provider='demo'\nmodel='kern-qwen4'\ncontext_tokens=131072\nmax_output_tokens=32768",
        )
        .unwrap();
        assert_eq!(
            qwen4.effective_temperature_for("kern-qwen4", None),
            Some(0.2)
        );
        assert_eq!(qwen4.effective_max_output_tokens(), 16_384);

        let by_name: Profile = toml::from_str(
            "provider='demo'\nmodel='local-model'\ncontext_tokens=32768\nmax_output_tokens=4096",
        )
        .unwrap();
        assert_eq!(
            by_name.effective_temperature_for("kern@35B", None),
            Some(0.2)
        );
        assert_eq!(
            by_name.effective_temperature_for(
                "local",
                Some(Path::new("/models/Qwen4-35B-A3B-UD-IQ4_XS.gguf"))
            ),
            Some(0.2)
        );
        assert_eq!(by_name.effective_temperature_for("kern-27b", None), None);
        assert_eq!(by_name.effective_max_output_tokens(), 4_096);

        let overridden: Profile = toml::from_str(
            "provider='demo'\nmodel='kern-qwen4'\ntemperature=0.6\npresence_penalty=0.0\ndry_multiplier=0.0\ncontext_tokens=32768",
        )
        .unwrap();
        assert_eq!(
            overridden.effective_temperature_for("kern-qwen4", None),
            Some(0.6)
        );
        assert_eq!(
            overridden.effective_presence_penalty_for("kern-qwen4", None),
            Some(0.0)
        );
        assert_eq!(
            overridden.effective_dry_multiplier_for("kern-qwen4", None),
            None
        );
        assert_eq!(
            qwen4.effective_presence_penalty_for("kern-qwen4", None),
            Some(KERN_QWEN4_DEFAULT_PRESENCE_PENALTY)
        );
        assert_eq!(
            by_name.effective_presence_penalty_for("kern-27b", None),
            None
        );

        let llama_qwen4: Profile =
            toml::from_str("provider='llama.cpp'\nmodel='kern-qwen4'\ncontext_tokens=32768")
                .unwrap();
        assert_eq!(
            llama_qwen4.effective_dry_multiplier_for("kern@35B", None),
            Some(KERN_QWEN4_DEFAULT_DRY_MULTIPLIER)
        );

        let swe_qwen4: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='kern-qwen4'\ncoding_tools=true\ncontext_tokens=65536",
        )
        .unwrap();
        assert_eq!(
            swe_qwen4.effective_thinking_for("kern-qwen4", None),
            Thinking::On
        );
        assert_eq!(
            swe_qwen4
                .effective_thinking_for("kern-qwen4", None)
                .reasoning_budget_tokens(Some(16_384), true),
            Some(1_024)
        );
        let swe_qwen4_off: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='kern-qwen4'\ncoding_tools=true\nreasoning='off'\ncontext_tokens=65536",
        )
        .unwrap();
        assert_eq!(
            swe_qwen4_off.effective_thinking_for("kern-qwen4", None),
            Thinking::Off
        );
        let generic_swe: Profile = toml::from_str(
            "provider='llama.cpp'\nmodel='local-model'\ncoding_tools=true\ncontext_tokens=32768",
        )
        .unwrap();
        assert_eq!(
            generic_swe.effective_thinking_for("local", None),
            Thinking::Auto
        );
    }

    #[test]
    fn context_tokens_takes_a_count_or_auto() {
        let parse = |value: &str| {
            toml::from_str::<Profile>(&format!(
                "provider='llama.cpp'\nmodel='kern-qwen4'\ncontext_tokens={value}"
            ))
        };
        let auto = parse("'auto'").unwrap();
        assert!(auto.context_is_auto());
        assert!(auto.validate().is_ok());
        let fixed = parse("16384").unwrap();
        assert!(!fixed.context_is_auto());
        assert_eq!(fixed.context_tokens(), 16384);
        let error = parse("'big'").unwrap_err().to_string();
        assert!(error.contains(r#"a token count or "auto""#), "{error}");
    }

    #[test]
    fn parses_and_formats_context_token_sizes() {
        assert_eq!(parse_context_tokens("128"), Ok(128));
        assert_eq!(parse_context_tokens("4096"), Ok(4096));
        assert_eq!(parse_context_tokens("32768"), Ok(32768));
        assert_eq!(parse_context_tokens("4k"), Ok(4096));
        assert_eq!(parse_context_tokens("16K"), Ok(16384));
        assert_eq!(parse_context_tokens(" 64k "), Ok(65536));
        assert_eq!(parse_context_tokens("128K"), Ok(131072));

        assert!(parse_context_tokens("").is_err());
        assert!(parse_context_tokens("0").is_err());
        assert!(parse_context_tokens("127").is_err());
        assert!(parse_context_tokens("0k").is_err());
        assert!(parse_context_tokens("-16k").is_err());
        assert!(parse_context_tokens("32m").is_err());
        assert!(parse_context_tokens("99999999k").is_err());

        assert_eq!(format_context_tokens(4096), "4K");
        assert_eq!(format_context_tokens(32768), "32K");
        assert_eq!(format_context_tokens(4000), "4000");
        assert_eq!(format_context_tokens(512), "512");
    }

    #[test]
    fn parses_strata_provider_aliases_kv_types_and_builtin_llama_bridge() {
        for provider in ["strata", "turnq", "builtin"] {
            let raw = format!(
                r#"schema = 1
default_profile = "kern"

[models.kern35b]
file = "/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"

[profiles.kern]
provider = "{provider}"
model = "kern35b"
context_tokens = 32768
kv_cache_type = "q4"
"#
            );
            let cfg = Config::from_toml(PathBuf::from("config.toml"), &raw).unwrap();
            let prof = &cfg.profiles["kern"];
            assert_eq!(prof.provider, ProviderKind::Strata);
            assert!(prof.provider.is_local_managed());
            let backend = cfg.backend(prof).unwrap();
            assert!(backend.is_strata());
            assert!(backend.is_managed());
        }

        // Legacy `provider = "llama.cpp"` with `engine = "builtin"` also bridges to Strata.
        let bridged = Config::from_toml(
            PathBuf::from("config.toml"),
            r#"schema = 1
default_profile = "kern"

[models.kern35b]
file = "/models/Qwen4-35B-A3B.gguf"

[profiles.kern]
provider = "llama.cpp"
engine = "builtin"
model = "kern35b"
kv_cache_type = "turbo4"
"#,
        )
        .unwrap();
        assert!(bridged
            .backend(&bridged.profiles["kern"])
            .unwrap()
            .is_strata());

        // Strata profiles reject base_url.
        let invalid = Config::from_toml(
            PathBuf::from("config.toml"),
            r#"schema = 1
default_profile = "kern"

[models.kern35b]
file = "/models/Qwen4-35B-A3B.gguf"

[profiles.kern]
provider = "strata"
model = "kern35b"
base_url = "http://127.0.0.1:8080/v1"
"#,
        )
        .unwrap();
        assert!(invalid.backend(&invalid.profiles["kern"]).is_err());
    }
}
