//! Automatic, per-turn selection of adapters already loaded for a managed model.

use crate::coding_tools::simple_glob_match;
use crate::config::{AdapterSelection, Profile};
use crate::provider::Backend;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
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
    #[serde(default)]
    packages: Vec<String>,
    /// Doc packs, one of which has to match the workspace. This is how a
    /// knowledge cartridge follows the libraries and versions a project uses.
    #[serde(default)]
    packs: Vec<String>,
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
        let supports_lora = matches!(
            backend,
            Backend::Strata { .. } | Backend::Llama { .. } | Backend::LocalEndpoint { .. }
        ) && profile.provider.is_local_managed();
        if !supports_lora {
            return Err("Automatic LoRA routing requires a llama.cpp model profile.".into());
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
            if (rule.contains.is_empty()
                && rule.files.is_empty()
                && rule.packages.is_empty()
                && rule.packs.is_empty())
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
                || rule.packages.len() > 16
                || rule.packages.iter().any(|name| {
                    name.is_empty()
                        || name.len() > 214
                        || name.chars().any(|c| c.is_whitespace() || c.is_control())
                })
                || rule.packs.len() > 16
                || rule.packs.iter().any(|name| {
                    name.is_empty()
                        || name.len() > 64
                        || name.chars().any(|c| c.is_whitespace() || c.is_control())
                })
            {
                return Err(
                    "A LoRA routing rule needs up to 16 nonempty contains phrases, workspace-relative files patterns, npm package names or doc pack names."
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

    pub(crate) fn start(
        &self,
        aliases: &[String],
        prompt: &str,
        workspace: Option<&Path>,
        manual: bool,
        manual_adapter: Option<&AdapterSelection>,
    ) -> Turn {
        let prompt = if manual || self.rules.is_empty() {
            String::new()
        } else {
            prompt.to_lowercase()
        };
        let projects = self.projects(workspace);
        let packs = self.packs(workspace);
        let decision = if manual {
            Decision {
                adapter: manual_adapter.cloned(),
                reason: "manual",
            }
        } else {
            let matched = self.matching_rule(&prompt, workspace, &projects, &packs, aliases);
            let (alias, scale, reason) = matched.map_or_else(
                || {
                    (
                        self.default.as_deref().unwrap_or(OFF),
                        self.default_scale,
                        "default",
                    )
                },
                |rule| {
                    let reason = if rule.contains.is_empty() {
                        "workspace"
                    } else {
                        "rule"
                    };
                    (rule.adapter.as_str(), rule.scale, reason)
                },
            );
            // If the configured default adapter was disabled at runtime, fall back to base weights.
            let adapter = target(alias, scale, aliases).unwrap_or(None);
            Decision { adapter, reason }
        };
        let selectable: Vec<String> = aliases
            .iter()
            .filter(|alias| self.fits(alias, workspace, &projects, &packs) != Some(false))
            .cloned()
            .collect();
        Turn {
            model_allowed: self.model_select && !manual && !selectable.is_empty(),
            aliases: selectable,
            decision,
            pending: true,
            selection_call: None,
        }
    }

    /// Whether `alias` suits `workspace`, judged by the rules that look at the workspace.
    /// `None` when no such rule names the adapter.
    pub(crate) fn fits_workspace(&self, alias: &str, workspace: Option<&Path>) -> Option<bool> {
        self.fits(
            alias,
            workspace,
            &self.projects(workspace),
            &self.packs(workspace),
        )
    }

    fn fits(
        &self,
        alias: &str,
        workspace: Option<&Path>,
        projects: &[PathBuf],
        packs: &[String],
    ) -> Option<bool> {
        let mut rules = self
            .rules
            .iter()
            .filter(|rule| {
                rule.adapter == alias
                    && rule.contains.is_empty()
                    && (!rule.files.is_empty()
                        || !rule.packages.is_empty()
                        || !rule.packs.is_empty())
            })
            .peekable();
        rules.peek()?;
        Some(rules.any(|rule| workspace_matches(rule, workspace, projects, packs)))
    }

    /// The folders holding a package.json, read only when a rule names packages.
    fn projects(&self, workspace: Option<&Path>) -> Vec<PathBuf> {
        if self.rules.iter().any(|rule| !rule.packages.is_empty()) {
            workspace.map(project_dirs).unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    /// The doc packs that match the workspace, read only when a rule names packs.
    fn packs(&self, workspace: Option<&Path>) -> Vec<String> {
        if self.rules.iter().any(|rule| !rule.packs.is_empty()) {
            workspace
                .map(|dir| {
                    crate::foundry_packs::resolve_active_packs(
                        dir,
                        &crate::foundry_packs::DocPacksMode::Auto,
                    )
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    fn matching_rule(
        &self,
        prompt: &str,
        workspace: Option<&Path>,
        projects: &[PathBuf],
        packs: &[String],
        enabled_aliases: &[String],
    ) -> Option<&Rule> {
        let matches = |rule: &&Rule| {
            (rule.adapter == OFF || enabled_aliases.contains(&rule.adapter))
                && (rule.contains.is_empty()
                    || rule
                        .contains
                        .iter()
                        .any(|phrase| prompt.contains(&phrase.to_lowercase())))
                && workspace_matches(rule, workspace, projects, packs)
        };
        let first = self.rules.iter().find(matches)?;
        if first.packs.is_empty() {
            return Some(first);
        }
        // One cartridge is mounted at a time. When several fit a project, the one
        // that covers most of its libraries wins, and the earlier rule on a tie.
        Some(
            self.rules
                .iter()
                .filter(|rule| !rule.packs.is_empty())
                .filter(matches)
                .fold(first, |best, rule| {
                    if matching_packs(rule, packs) > matching_packs(best, packs) {
                        rule
                    } else {
                        best
                    }
                }),
        )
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

pub(crate) struct Turn {
    aliases: Vec<String>,
    decision: Decision,
    pending: bool,
    model_allowed: bool,
    selection_call: Option<String>,
}

impl Turn {
    /// The adapters the model may pick in this turn.
    pub(crate) fn selectable(&self) -> &[String] {
        &self.aliases
    }

    pub(crate) fn adapter(&self) -> Option<&AdapterSelection> {
        self.decision.adapter.as_ref()
    }

    /// Creates a routing turn from an active Foundry Doc Pack's `recommended_lora`.
    pub(crate) fn from_pack_recommendation(
        aliases: Vec<String>,
        adapter: AdapterSelection,
    ) -> Self {
        Self {
            aliases,
            decision: Decision {
                adapter: Some(adapter),
                reason: "doc_pack",
            },
            pending: true,
            model_allowed: false,
            selection_call: None,
        }
    }

    /// Applies a Foundry Doc Pack's `recommended_lora` when routing fell through
    /// to an empty default (no manual override and no explicit rule match).
    pub(crate) fn apply_pack_recommendation(&mut self, adapter: AdapterSelection) -> bool {
        if self.decision.reason != "default" || self.decision.adapter.is_some() {
            return false;
        }
        self.decision = Decision {
            adapter: Some(adapter),
            reason: "doc_pack",
        };
        self.pending = true;
        true
    }

    pub(crate) fn pending_decision(&mut self) -> Option<&Decision> {
        std::mem::take(&mut self.pending).then_some(&self.decision)
    }

    pub(crate) fn can_select(&self) -> bool {
        self.model_allowed && self.selection_call.is_none()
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
        let adapter = target(alias, scale, &self.aliases)?;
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

fn matching_packs(rule: &Rule, active: &[String]) -> usize {
    rule.packs
        .iter()
        .filter(|name| active.iter().any(|pack| pack.eq_ignore_ascii_case(name)))
        .count()
}

fn workspace_matches(
    rule: &Rule,
    workspace: Option<&Path>,
    projects: &[PathBuf],
    packs: &[String],
) -> bool {
    (rule.files.is_empty()
        || workspace.is_some_and(|dir| {
            rule.files
                .iter()
                .any(|pattern| workspace_matches_pattern(dir, pattern))
        }))
        && (rule.packages.is_empty()
            || projects
                .iter()
                .any(|project| uses_package(project, &rule.packages)))
        && (rule.packs.is_empty() || matching_packs(rule, packs) > 0)
}

const PROJECT_DEPTH: usize = 2;
const PROJECT_DIRS: usize = 200;
const SKIPPED_DIRS: [&str; 6] = ["node_modules", "target", "dist", "build", "vendor", "out"];

/// The workspace and the folders up to two levels below it that hold a package.json,
/// so a monorepo's apps/web counts. The walk stops after 200 folders.
fn project_dirs(workspace: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut level = vec![workspace.to_path_buf()];
    let mut visited = 0;
    for depth in 0..=PROJECT_DEPTH {
        let mut next = Vec::new();
        for dir in level {
            visited += 1;
            if visited > PROJECT_DIRS {
                return found;
            }
            if dir.join("package.json").is_file() {
                found.push(dir.clone());
            }
            if depth == PROJECT_DEPTH {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok).take(512) {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') || SKIPPED_DIRS.contains(&name.as_ref()) {
                    continue;
                }
                if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                    next.push(entry.path());
                }
            }
        }
        level = next;
    }
    found
}

fn uses_package(project: &Path, names: &[String]) -> bool {
    let Ok(file) = fs::File::open(project.join("package.json")) else {
        return false;
    };
    let mut text = String::new();
    if file.take(1 << 20).read_to_string(&mut text).is_err() {
        return false;
    }
    let Ok(manifest) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    ["dependencies", "devDependencies", "peerDependencies"]
        .iter()
        .filter_map(|field| manifest.get(field).and_then(Value::as_object))
        .any(|deps| names.iter().any(|name| deps.contains_key(name)))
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
        let turn = routing.start(&aliases, "fix the broken route", Some(&dir), false, None);
        assert_eq!(turn.decision.reason, "workspace");
        assert_eq!(
            turn.adapter().map(|a| (a.alias.as_str(), a.scale)),
            Some(("nextjs16", 1.0))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn temp_workspace(name: &str) -> PathBuf {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir =
            std::env::temp_dir().join(format!("turnq-routing-{name}-{}", u64::from_ne_bytes(rand)));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(dir: &Path, path: &str, text: &str) {
        let file = dir.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, text).unwrap();
    }

    #[test]
    fn a_pack_rule_mounts_the_cartridge_that_covers_most_of_the_project() {
        let routing: Routing = toml::from_str(
            r#"
            default = "off"
            [[rules]]
            packs = ["react19", "vitest3"]
            adapter = "domain-a"
            [[rules]]
            packs = ["drizzle", "vite6", "tailwind4"]
            adapter = "domain-b"
            "#,
        )
        .unwrap();
        let both = vec!["domain-a".to_owned(), "domain-b".to_owned()];
        let pick = |active: &[&str], enabled: &[String]| {
            let packs: Vec<String> = active.iter().map(|name| (*name).to_owned()).collect();
            routing
                .matching_rule("", None, &[], &packs, enabled)
                .map(|rule| rule.adapter.clone())
        };
        assert_eq!(pick(&[], &both), None);
        assert_eq!(pick(&["zod4"], &both), None);
        assert_eq!(pick(&["react19"], &both).as_deref(), Some("domain-a"));
        assert_eq!(pick(&["Tailwind4"], &both).as_deref(), Some("domain-b"));
        assert_eq!(
            pick(&["react19", "vite6", "tailwind4"], &both).as_deref(),
            Some("domain-b")
        );
        // A tie goes to the earlier rule.
        assert_eq!(
            pick(&["react19", "tailwind4"], &both).as_deref(),
            Some("domain-a")
        );
        // A cartridge that is switched off is never picked.
        assert_eq!(
            pick(&["react19", "tailwind4"], &both[1..]).as_deref(),
            Some("domain-b")
        );
        assert_eq!(pick(&["react19"], &both[1..]), None);

        let active = vec!["tailwind4".to_owned()];
        assert_eq!(routing.fits("domain-a", None, &[], &active), Some(false));
        assert_eq!(routing.fits("domain-b", None, &[], &active), Some(true));
    }

    fn next_routing() -> Routing {
        toml::from_str(
            r#"
            default = "off"
            model_select = true
            [[rules]]
            packages = ["next"]
            adapter = "nextjs16"
            "#,
        )
        .unwrap()
    }

    #[test]
    fn a_next_dependency_in_the_workspace_or_a_monorepo_app_turns_the_adapter_on() {
        let routing = next_routing();
        let aliases = vec!["nextjs16".to_owned()];

        let app = temp_workspace("next-app");
        write(
            &app,
            "package.json",
            r#"{"dependencies":{"next":"16.0.0","react":"19.1.0"}}"#,
        );
        let turn = routing.start(&aliases, "make a game", Some(&app), false, None);
        assert_eq!(turn.decision.reason, "workspace");
        assert_eq!(turn.adapter().map(|a| a.alias.as_str()), Some("nextjs16"));

        let mono = temp_workspace("monorepo");
        write(
            &mono,
            "package.json",
            r#"{"private":true,"workspaces":["apps/*"]}"#,
        );
        write(
            &mono,
            "apps/web/package.json",
            r#"{"devDependencies":{"next":"16.0.0"}}"#,
        );
        let turn = routing.start(&aliases, "fix the header", Some(&mono), false, None);
        assert_eq!(turn.adapter().map(|a| a.alias.as_str()), Some("nextjs16"));

        for dir in [app, mono] {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn other_projects_and_installed_packages_keep_the_base_model() {
        let routing = next_routing();
        let aliases = vec!["nextjs16".to_owned()];

        let game = temp_workspace("threejs");
        write(
            &game,
            "package.json",
            r#"{"dependencies":{"three":"0.160.0"}}"#,
        );
        write(
            &game,
            "node_modules/some-lib/package.json",
            r#"{"dependencies":{"next":"16.0.0"}}"#,
        );
        write(&game, "broken/package.json", "{ not json");
        let turn = routing.start(&aliases, "make a three.js game", Some(&game), false, None);
        assert_eq!(turn.decision.reason, "default");
        assert!(turn.adapter().is_none());

        let empty = temp_workspace("empty");
        assert!(routing
            .start(&aliases, "write a script", Some(&empty), false, None)
            .adapter()
            .is_none());

        for dir in [game, empty] {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn the_model_may_pick_only_adapters_that_fit_the_workspace() {
        let routing: Routing = toml::from_str(
            r#"
            default = "off"
            model_select = true
            [[rules]]
            packages = ["next"]
            adapter = "nextjs16"
            [[rules]]
            contains = ["changelog"]
            adapter = "docs"
            "#,
        )
        .unwrap();
        let aliases = vec!["nextjs16".to_owned(), "docs".to_owned()];
        let game = temp_workspace("pick-game");
        write(
            &game,
            "package.json",
            r#"{"dependencies":{"three":"0.160.0"}}"#,
        );
        let app = temp_workspace("pick-app");
        write(
            &app,
            "package.json",
            r#"{"dependencies":{"next":"16.0.0"}}"#,
        );

        assert_eq!(routing.fits_workspace("nextjs16", Some(&game)), Some(false));
        assert_eq!(routing.fits_workspace("nextjs16", Some(&app)), Some(true));
        assert_eq!(routing.fits_workspace("docs", Some(&game)), None);

        let mut turn = routing.start(&aliases, "make a game", Some(&game), false, None);
        assert_eq!(turn.selectable(), ["docs"]);
        assert!(turn
            .select("call-1", &json!({"adapter": "nextjs16"}))
            .is_err());
        assert!(turn.select("call-2", &json!({"adapter": "docs"})).is_ok());

        let turn = routing.start(&aliases, "add a page", Some(&app), false, None);
        assert_eq!(turn.selectable(), ["nextjs16", "docs"]);

        for dir in [game, app] {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn disabled_adapters_are_skipped_by_rules_default_and_model_select() {
        let routing: Routing = toml::from_str(
            r#"
            default = "nextjs16"
            model_select = true
            [[rules]]
            contains = ["css"]
            adapter = "nextjs16"
            scale = 1.0
            [[rules]]
            contains = ["css"]
            adapter = "tailwind"
            scale = 0.8
            "#,
        )
        .unwrap();
        // With nextjs16 disabled, rule falls through to tailwind.
        let enabled = vec!["tailwind".to_owned()];
        let turn = routing.start(&enabled, "fix css spacing", None, false, None);
        assert_eq!(
            turn.adapter().map(|a| (a.alias.as_str(), a.scale)),
            Some(("tailwind", 0.8))
        );
        // With all adapters disabled, default falls back to base weights and model_select is off.
        let none: Vec<String> = Vec::new();
        let fallback = routing.start(&none, "unrelated prompt", None, false, None);
        assert!(fallback.adapter().is_none());
        assert!(!fallback.can_select());
    }
}
