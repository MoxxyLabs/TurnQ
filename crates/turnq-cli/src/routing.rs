//! Automatic, per-turn selection of adapters already loaded for a managed model.

use crate::coding_tools::simple_glob_match;
use crate::config::{AdapterSelection, Profile};
use crate::provider::Backend;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const TOOL_NAME: &str = "select_adapter";
const OFF: &str = "off";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Routing {
    default: Option<String>,
    default_scale: Option<f64>,
    #[serde(default)]
    pub(crate) model_select: bool,
    #[serde(default)]
    descriptions: BTreeMap<String, String>,
    #[serde(default)]
    rules: Vec<Rule>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rule {
    #[serde(default)]
    contains: Vec<String>,
    #[serde(default)]
    files: Vec<String>,
    skill: Option<String>,
    adapter: String,
    scale: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub adapter: Option<AdapterSelection>,
    pub reason: &'static str,
}

impl Decision {
    pub(crate) fn fields(&self) -> Value {
        json!({
            "alias": self.adapter.as_ref().map(|adapter| adapter.alias.as_str()),
            "scale": self.adapter.as_ref().map_or(0.0, |adapter| adapter.scale),
            "reason": self.reason,
        })
    }
}

impl Routing {
    pub(crate) fn validate(&self, profile: &Profile, backend: &Backend) -> Result<(), String> {
        if !matches!(backend, Backend::Llama { .. }) {
            return Err(
                "Automatic LoRA routing requires a managed llama.cpp model profile.".into(),
            );
        }
        let aliases = &profile.adapters;
        if aliases
            .iter()
            .any(|alias| matches!(alias.as_str(), "off" | "auto"))
        {
            return Err("Automatic LoRA routing reserves the adapter names off and auto.".into());
        }
        if self.model_select && (!profile.tools || aliases.is_empty()) {
            return Err(
                "LoRA model_select requires tools = true and at least one enabled adapter.".into(),
            );
        }
        target(
            self.default.as_deref().unwrap_or(OFF),
            self.default_scale,
            aliases,
        )?;
        if self.rules.len() > 64 {
            return Err("A profile may configure at most 64 LoRA routing rules.".into());
        }
        for rule in &self.rules {
            if (rule.contains.is_empty() && rule.files.is_empty() && rule.skill.is_none())
                || rule.contains.len() > 16
                || rule
                    .contains
                    .iter()
                    .any(|phrase| phrase.trim().is_empty() || phrase.len() > 512)
                || rule.files.len() > 16
                || rule.files.iter().any(|pattern| {
                    pattern.trim().is_empty()
                        || pattern.len() > 256
                        || pattern.starts_with('/')
                        || pattern.starts_with('\\')
                        || pattern.split(['/', '\\']).any(|seg| seg == "..")
                })
                || rule
                    .skill
                    .as_ref()
                    .is_some_and(|skill| skill.trim().is_empty())
            {
                return Err(
                    "A LoRA routing rule needs a skill, up to 16 nonempty contains phrases, or up to 16 workspace-relative files patterns."
                        .into(),
                );
            }
            target(&rule.adapter, rule.scale, aliases)?;
        }
        if self.descriptions.iter().any(|(alias, description)| {
            !aliases.contains(alias)
                || description.len() > 240
                || description.chars().any(char::is_control)
        }) {
            return Err("LoRA descriptions must name enabled adapters and contain up to 240 bytes of single-line text.".into());
        }
        Ok(())
    }

    pub(crate) fn start<'a>(
        &'a self,
        aliases: &'a [String],
        prompt: &str,
        skill: Option<&str>,
        workspace: Option<&Path>,
        manual: bool,
        manual_adapter: Option<&AdapterSelection>,
    ) -> Turn<'a> {
        let prompt = if manual || self.rules.is_empty() {
            String::new()
        } else {
            prompt.to_lowercase()
        };
        let decision = if manual {
            Decision {
                adapter: manual_adapter.cloned(),
                reason: "manual",
            }
        } else {
            let matched = self.matching_rule(&prompt, skill, workspace);
            let (alias, scale, reason) = matched.map_or_else(
                || {
                    (
                        self.default.as_deref().unwrap_or(OFF),
                        self.default_scale,
                        "default",
                    )
                },
                |rule| {
                    let reason = if !rule.files.is_empty()
                        && rule.contains.is_empty()
                        && rule.skill.is_none()
                    {
                        "workspace"
                    } else {
                        "rule"
                    };
                    (rule.adapter.as_str(), rule.scale, reason)
                },
            );
            Decision {
                adapter: target(alias, scale, aliases)
                    .expect("routing validated at profile selection"),
                reason,
            }
        };
        Turn {
            settings: self,
            aliases,
            prompt,
            workspace: workspace.map(Path::to_path_buf),
            decision,
            pending: true,
            model_allowed: self.model_select && !manual,
            selection_call: None,
            skill_routed: false,
        }
    }

    fn matching_rule(
        &self,
        prompt: &str,
        skill: Option<&str>,
        workspace: Option<&Path>,
    ) -> Option<&Rule> {
        self.rules.iter().find(|rule| {
            rule.skill
                .as_deref()
                .is_none_or(|required| skill == Some(required))
                && (rule.contains.is_empty()
                    || rule
                        .contains
                        .iter()
                        .any(|phrase| prompt.contains(&phrase.to_lowercase())))
                && (rule.files.is_empty()
                    || workspace.is_some_and(|dir| {
                        rule.files
                            .iter()
                            .any(|pattern| workspace_matches_pattern(dir, pattern))
                    }))
        })
    }

    pub(crate) fn tool_definition(&self, aliases: &[String]) -> Value {
        let choices = std::iter::once(OFF)
            .chain(aliases.iter().map(String::as_str))
            .collect::<Vec<_>>();
        let mut description = "Choose a LoRA adapter for the remainder of this turn if it helps the task. The next model step uses that selection. Use off for the base model. The adapter can be selected once per turn.".to_owned();
        for alias in aliases {
            if let Some(detail) = self.descriptions.get(alias) {
                description.push_str(&format!(" {alias}: {detail}"));
            }
        }
        json!({
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "adapter": {"type": "string", "enum": choices},
                        "scale": {"type": "number", "minimum": 0.0, "maximum": 2.0}
                    },
                    "required": ["adapter"],
                    "additionalProperties": false
                }
            }
        })
    }
}

pub(crate) struct Turn<'a> {
    settings: &'a Routing,
    aliases: &'a [String],
    prompt: String,
    workspace: Option<PathBuf>,
    decision: Decision,
    pending: bool,
    model_allowed: bool,
    selection_call: Option<String>,
    skill_routed: bool,
}

impl Turn<'_> {
    pub(crate) fn adapter(&self) -> Option<&AdapterSelection> {
        self.decision.adapter.as_ref()
    }

    pub(crate) fn pending_decision(&mut self) -> Option<&Decision> {
        std::mem::take(&mut self.pending).then_some(&self.decision)
    }

    pub(crate) fn can_select(&self) -> bool {
        self.model_allowed && self.selection_call.is_none()
    }

    pub(crate) fn skill_loaded(&mut self, skill: &str) {
        if self.skill_routed || self.decision.reason == "manual" || self.selection_call.is_some() {
            return;
        }
        let Some(rule) = self
            .settings
            .matching_rule(&self.prompt, Some(skill), self.workspace.as_deref())
            .filter(|rule| rule.skill.is_some())
        else {
            return;
        };
        self.skill_routed = true;
        let adapter = target(&rule.adapter, rule.scale, self.aliases)
            .expect("routing validated at profile selection");
        if adapter != self.decision.adapter {
            self.decision = Decision {
                adapter,
                reason: "rule",
            };
            self.pending = true;
        }
    }

    pub(crate) fn select(&mut self, call_id: &str, arguments: &Value) -> Result<Value, String> {
        if !self.can_select() {
            return Err("The model may select an adapter only once in an automatic turn.".into());
        }
        let arguments = arguments
            .as_object()
            .ok_or("Adapter selection requires object arguments.")?;
        if arguments
            .keys()
            .any(|key| key != "adapter" && key != "scale")
        {
            return Err("Adapter selection accepts adapter and an optional scale.".into());
        }
        let alias = arguments
            .get("adapter")
            .and_then(Value::as_str)
            .ok_or("Adapter selection needs an adapter name.")?;
        let scale = arguments
            .get("scale")
            .map(|value| {
                value
                    .as_f64()
                    .ok_or("Adapter scale must be a number from 0 to 2.")
            })
            .transpose()?;
        let adapter = target(alias, scale, self.aliases)?;
        self.decision = Decision {
            adapter,
            reason: "model",
        };
        self.pending = true;
        self.selection_call = Some(call_id.to_owned());
        Ok(json!({
            "adapter": alias,
            "scale": self.decision.adapter.as_ref().map_or(0.0, |adapter| adapter.scale),
            "scope": "turn"
        }))
    }

    pub(crate) fn remove_control_messages(&self, messages: &mut Vec<Value>) {
        let Some(id) = &self.selection_call else {
            return;
        };
        messages.retain_mut(|message| {
            if message["role"] == "tool" {
                return message["tool_call_id"] != *id;
            }
            if let Some(calls) = message["tool_calls"].as_array_mut() {
                let previous = calls.len();
                calls.retain(|call| call["id"] != *id);
                if calls.is_empty() && previous != 0 {
                    message
                        .as_object_mut()
                        .expect("message object")
                        .remove("tool_calls");
                    return !message["content"].is_null();
                }
            }
            true
        });
    }
}

fn target(
    alias: &str,
    scale: Option<f64>,
    aliases: &[String],
) -> Result<Option<AdapterSelection>, String> {
    if scale.is_some_and(|scale| !scale.is_finite() || !(0.0..=2.0).contains(&scale)) {
        return Err("Adapter scale must be finite and between 0 and 2.".into());
    }
    if alias == OFF {
        if scale.is_some_and(|scale| scale != 0.0) {
            return Err("Use scale 0 or omit the scale when the adapter is off.".into());
        }
        return Ok(None);
    }
    if !aliases.iter().any(|configured| configured == alias) {
        return Err(format!(
            "LoRA routing target {alias:?} is not enabled for this profile."
        ));
    }
    Ok(Some(AdapterSelection {
        alias: alias.into(),
        scale: scale.unwrap_or(1.0),
    }))
}

fn workspace_matches_pattern(workspace: &Path, pattern: &str) -> bool {
    let normalized = pattern.replace('\\', "/");
    if !normalized.contains('*') && !normalized.contains('?') {
        return workspace.join(&normalized).exists();
    }
    let (dir, name_pattern) = match normalized.rsplit_once('/') {
        Some((parent, file)) => (workspace.join(parent), file),
        None => (workspace.to_path_buf(), normalized.as_str()),
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .take(512)
        .any(|entry| simple_glob_match(name_pattern, &entry.file_name().to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_adapter_from_workspace_file_patterns() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir =
            std::env::temp_dir().join(format!("turnq-routing-files-{}", u64::from_ne_bytes(rand)));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("next.config.ts"), "export default {};").unwrap();

        let routing: Routing = toml::from_str(
            r#"
            default = "off"
            [[rules]]
            files = ["next.config.*"]
            adapter = "nextjs16"
            scale = 1.0
            [[rules]]
            files = ["pyproject.toml"]
            adapter = "python"
            "#,
        )
        .unwrap();
        let aliases = vec!["nextjs16".to_owned(), "python".to_owned()];
        let turn = routing.start(
            &aliases,
            "fix the broken route",
            None,
            Some(&dir),
            false,
            None,
        );
        assert_eq!(turn.decision.reason, "workspace");
        assert_eq!(
            turn.adapter().map(|a| (a.alias.as_str(), a.scale)),
            Some(("nextjs16", 1.0))
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
