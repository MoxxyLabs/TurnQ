//! A user-selected allowlist for a conversation and all of its children.
use crate::config::Profile;
use crate::plugins::Plugin;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

const SOURCE_LIMIT: usize = 64 * 1024;
const MAX_RESOURCES: usize = 32;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rules {
    schema: u32,
    #[serde(default)]
    tools: BTreeSet<String>,
    #[serde(default)]
    profiles: BTreeSet<String>,
    #[serde(default)]
    vault_keys: BTreeSet<String>,
    #[serde(default)]
    skills: BTreeSet<String>,
    #[serde(default)]
    plugin_tools: BTreeMap<String, BTreeSet<String>>,
    #[serde(default)]
    mcp_tools: BTreeMap<String, BTreeSet<String>>,
    #[serde(default)]
    read_files: BTreeMap<String, PathBuf>,
}

pub(crate) struct Policy {
    rules: Rules,
    // Snapshot authorized contents once. A model-supplied argument is always a
    // map lookup, including after a file is renamed or replaced on disk.
    resources: BTreeMap<String, String>,
}

fn read_text(path: &Path) -> Result<String, String> {
    let fail = || {
        format!(
            "Cannot read managed file {} as a regular UTF-8 file of up to 64 KiB.",
            path.display()
        )
    };
    if !path
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() <= SOURCE_LIMIT as u64)
    {
        return Err(fail());
    }
    let file = File::open(path).map_err(|_| fail())?;
    if !file.metadata().is_ok_and(|m| m.is_file()) {
        return Err(fail());
    }
    let mut text = String::new();
    file.take(SOURCE_LIMIT as u64 + 1)
        .read_to_string(&mut text)
        .map_err(|_| fail())?;
    if text.len() > SOURCE_LIMIT {
        return Err(fail());
    }
    Ok(text)
}

impl Policy {
    pub(crate) fn load(profile: &Profile) -> Result<Self, String> {
        let path = profile
            .managed_policy
            .as_ref()
            .ok_or("Set managed_policy in the selected profile before entering Managed mode.")?;
        let source = read_text(path)?;
        let rules: Rules = toml::from_str(&source).map_err(|e| {
            format!(
                "Invalid managed policy at {} ({})",
                path.display(),
                e.message()
            )
        })?;
        if rules.schema != 1 || rules.read_files.len() > MAX_RESOURCES {
            return Err("Managed policy requires schema = 1 and at most 32 named files.".into());
        }
        let known = [
            "ask_user",
            "tasklist",
            "subagent",
            "read_resource",
            "request_secret",
            "load_skill",
            "select_adapter",
            "configure_statusline",
        ];
        for action in &rules.tools {
            if !known.contains(&action.as_str()) {
                return Err(format!("Unknown managed host tool {action:?}. Configure external tools in plugin_tools or mcp_tools."));
            }
        }
        for key in &rules.vault_keys {
            crate::vault::validate_key(key)?;
        }
        let base = path
            .parent()
            .ok_or("Managed policy has no parent directory.")?
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let mut resources = BTreeMap::new();
        for (alias, relative) in &rules.read_files {
            if alias.is_empty()
                || alias.len() > 64
                || !alias
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
                || relative.as_os_str().is_empty()
                || relative
                    .components()
                    .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
            {
                return Err("A managed resource needs a simple name and a relative file inside the policy directory.".into());
            }
            let target = base
                .join(relative)
                .canonicalize()
                .map_err(|_| format!("Cannot resolve managed resource {alias:?}."))?;
            if !target.starts_with(&base) {
                return Err(format!(
                    "Managed resource {alias:?} leaves the policy directory."
                ));
            }
            resources.insert(alias.clone(), read_text(&target)?);
        }
        Ok(Self { rules, resources })
    }

    pub(crate) fn permits_tool(&self, name: &str) -> bool {
        self.rules.tools.contains(name)
    }
    pub(crate) fn permits_profile(&self, name: &str, current: &str) -> bool {
        name == current || self.rules.profiles.contains(name)
    }
    pub(crate) fn permits_vault(&self, name: &str) -> bool {
        self.rules.vault_keys.contains(name)
    }
    pub(crate) fn permits_skill(&self, name: &str) -> bool {
        self.permits_tool("load_skill") && self.rules.skills.contains(name)
    }
    pub(crate) fn permits_native(&self, plugin: &str, tool: &str) -> bool {
        self.rules
            .plugin_tools
            .get(plugin)
            .is_some_and(|tools| tools.contains(tool))
    }
    pub(crate) fn has_resources(&self) -> bool {
        self.permits_tool("read_resource") && !self.resources.is_empty()
    }
    pub(crate) fn resource_definition(&self) -> Value {
        json!({"type":"function","function":{"name":"read_resource","description":"Read an explicitly authorized text resource by name.",
            "parameters":{"type":"object","properties":{"name":{"type":"string","enum":self.resources.keys().collect::<Vec<_>>()}},
            "required":["name"],"additionalProperties":false}}})
    }
    pub(crate) fn read_resource(&self, args: Value) -> Result<Value, String> {
        let name = args["name"]
            .as_str()
            .ok_or("Specify a managed resource name.")?;
        if !self.has_resources() || args.as_object().map_or(0, |o| o.len()) != 1 {
            return Err("Managed policy denies this resource request.".into());
        }
        let contents = self
            .resources
            .get(name)
            .ok_or("Managed policy denies access to that resource.")?;
        Ok(json!({"name":name,"text":contents}))
    }

    pub(crate) fn project(&self, profile: &Profile) -> Result<Profile, String> {
        let mut effective = profile.clone();
        effective.extensions.clear();
        effective.compaction_plugin = None;
        effective.tasklist_plugin = None;
        effective.vault_plugin = None;
        effective.subagent_plugin = None;
        effective.subagents &= self.permits_tool("subagent");
        effective.vault &= self.permits_tool("request_secret");
        effective.tasklist &= self.permits_tool("tasklist");
        effective
            .subagent_profiles
            .retain(|p| self.rules.profiles.contains(p));
        if self.rules.skills.is_empty() || !self.permits_tool("load_skill") {
            effective.skills.clear();
        }
        effective.plugins.clear();
        if !self.rules.plugin_tools.is_empty() {
            for path in &profile.plugins {
                let plugin = Plugin::load(path)?;
                if self
                    .rules
                    .plugin_tools
                    .get(plugin.id())
                    .is_some_and(|tools| !tools.is_empty())
                {
                    effective.plugins.push(path.clone());
                }
            }
        }
        effective.mcp.retain(|name, server| {
            if let Some(aliases) = self.rules.mcp_tools.get(name) {
                server.restrict_tools(aliases);
                return !server.allowed_tools().is_empty();
            }
            false
        });
        Ok(effective)
    }
}
