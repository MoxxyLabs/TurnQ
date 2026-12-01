use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::json;

use crate::config::{ExtensionConfig, Profile};
use crate::plugins::Plugin;

const MAX_EXTENSIONS: usize = 8;
const MAX_ACTIONS: usize = 64;
const MAX_TEXT: usize = 64 << 10;
const BUILT_INS: &[&str] = &[
    "help", "status", "model", "provider", "adapter", "tools", "mcp", "skills", "skill", "exit",
];

#[derive(Default)]
pub(crate) struct Actions(BTreeMap<String, Action>);

struct Action {
    description: String,
    plugin: Arc<Plugin>,
}

#[derive(Deserialize)]
struct ActionList {
    actions: Vec<ActionDescriptor>,
}

#[derive(Deserialize)]
struct ActionDescriptor {
    name: String,
    description: String,
}

#[derive(Deserialize)]
struct ActionResult {
    text: String,
}

#[derive(Deserialize)]
struct HookResult {
    prompt: String,
}

impl Actions {
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0
            .iter()
            .map(|(name, action)| (name.as_str(), action.description.as_str()))
    }

    pub(crate) fn invoke(
        &self,
        name: &str,
        text: &str,
        cancel: &AtomicBool,
    ) -> Result<Option<String>, String> {
        let Some(action) = self.0.get(name) else {
            return Ok(None);
        };
        if text.len() > MAX_TEXT {
            return Err("Action input exceeds 64 KiB.".into());
        }
        let reply = action.plugin.rpc(
            "actions/call",
            json!({"name": name, "text": text}),
            Some(cancel),
        )?;
        let result: ActionResult = serde_json::from_value(reply).map_err(|_| {
            format!(
                "Plugin {} returned an invalid action result.",
                action.plugin.id()
            )
        })?;
        if result.text.len() > MAX_TEXT {
            return Err("Action output exceeds 64 KiB.".into());
        }
        Ok(Some(result.text))
    }
}

pub(crate) fn actions(profile: &Profile, cancel: Option<&AtomicBool>) -> Result<Actions, String> {
    let mut actions = Actions::default();
    for plugin in enabled(profile, |extension| extension.actions)? {
        let reply = plugin.rpc("actions/list", json!({}), cancel)?;
        let list: ActionList = serde_json::from_value(reply)
            .map_err(|_| format!("Plugin {} returned an invalid action list.", plugin.id()))?;
        if list.actions.len() > MAX_ACTIONS - actions.0.len() {
            return Err(format!(
                "A profile can expose up to {MAX_ACTIONS} plugin actions."
            ));
        }
        let plugin = Arc::new(plugin);
        for descriptor in list.actions {
            if !valid_action_name(&descriptor.name) || !valid_description(&descriptor.description) {
                return Err(format!(
                    "Plugin {} returned an invalid action descriptor.",
                    plugin.id()
                ));
            }
            if BUILT_INS.contains(&descriptor.name.as_str())
                || actions.0.contains_key(&descriptor.name)
            {
                return Err(format!(
                    "Slash action /{} is already assigned.",
                    descriptor.name
                ));
            }
            actions.0.insert(
                descriptor.name,
                Action {
                    description: descriptor.description,
                    plugin: plugin.clone(),
                },
            );
        }
    }
    Ok(actions)
}

pub(crate) fn transform_prompt(
    profile: &Profile,
    prompt: &str,
    cancel: &AtomicBool,
) -> Result<Option<String>, String> {
    let mut transformed = None;
    for plugin in enabled(profile, |extension| extension.prompt_hook)? {
        let prompt = transformed.as_deref().unwrap_or(prompt);
        if prompt.len() > MAX_TEXT {
            return Err("Prompt hook input exceeds 64 KiB.".into());
        }
        let reply = plugin.rpc("hooks/prompt", json!({"prompt": prompt}), Some(cancel))?;
        let result: HookResult = serde_json::from_value(reply).map_err(|_| {
            format!(
                "Plugin {} returned an invalid prompt hook result.",
                plugin.id()
            )
        })?;
        if result.prompt.trim().is_empty() || result.prompt.len() > MAX_TEXT {
            return Err(format!(
                "Plugin {} must return a nonempty prompt of up to 64 KiB.",
                plugin.id()
            ));
        }
        transformed = Some(result.prompt);
    }
    Ok(transformed)
}

fn enabled(
    profile: &Profile,
    use_extension: impl Fn(&ExtensionConfig) -> bool,
) -> Result<Vec<Plugin>, String> {
    if profile.extensions.len() > MAX_EXTENSIONS {
        return Err(format!(
            "A profile can include up to {MAX_EXTENSIONS} extension packages."
        ));
    }
    let mut plugins = Vec::new();
    let mut ids = BTreeSet::new();
    for extension in profile
        .extensions
        .iter()
        .filter(|entry| use_extension(entry))
    {
        let plugin = Plugin::load_for_kind(&extension.manifest, "extension")?;
        if !ids.insert(plugin.id().to_owned()) {
            return Err(format!("Duplicate extension {}.", plugin.id()));
        }
        plugins.push(plugin);
    }
    Ok(plugins)
}

fn valid_action_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 32
        && !name.starts_with('-')
        && !name.ends_with('-')
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
}

fn valid_description(description: &str) -> bool {
    !description.trim().is_empty()
        && description.chars().count() <= 160
        && !description.chars().any(char::is_control)
}
