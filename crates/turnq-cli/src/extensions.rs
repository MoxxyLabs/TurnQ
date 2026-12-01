use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::{ExtensionConfig, Profile};
use crate::plugins::Plugin;

const MAX_EXTENSIONS: usize = 8;
const MAX_ACTIONS: usize = 64;
const MAX_TEXT: usize = 64 << 10;
const MAX_FIELDS: usize = 24;
const MAX_SECTIONS: usize = 12;
const MAX_LABEL: usize = 160;
const MAX_FIELD_VALUE: usize = 4 << 10;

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

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Placement {
    Inline,
    Rail,
    Modal,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Presentation {
    pub placement: Placement,
    pub title: Option<String>,
    pub text: Option<String>,
    #[serde(default)]
    pub fields: Vec<Field>,
    #[serde(default)]
    pub sections: Vec<Section>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(from = "WireField")]
pub(crate) struct Field {
    pub label: String,
    pub value: String,
    source: Option<Source>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum WireField {
    Literal { label: String, value: String },
    Bound { label: String, source: Source },
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Model,
    Provider,
    Adapter,
    #[serde(rename = "context.used")]
    ContextUsed,
    #[serde(rename = "context.limit")]
    ContextLimit,
    #[serde(rename = "context.percent")]
    ContextPercent,
    #[serde(rename = "usage.input")]
    UsageInput,
    #[serde(rename = "usage.output")]
    UsageOutput,
    #[serde(rename = "usage.total")]
    UsageTotal,
}

impl From<WireField> for Field {
    fn from(field: WireField) -> Self {
        match field {
            WireField::Literal { label, value } => Self {
                label,
                value,
                source: None,
            },
            WireField::Bound { label, source } => Self {
                label,
                value: String::new(),
                source: Some(source),
            },
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Section {
    pub title: String,
    pub text: String,
}

#[derive(Deserialize)]
struct LegacyText {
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
    ) -> Result<Option<Presentation>, String> {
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
        Presentation::parse(reply)
            .map(Some)
            .map_err(|error| format!("Plugin {}: {error}", action.plugin.id()))
    }
}

impl Presentation {
    fn parse(reply: Value) -> Result<Self, &'static str> {
        const INVALID: &str = "Invalid action result.";
        const OVERSIZE: &str = "Action output exceeds 64 KiB.";
        let object = reply.as_object().ok_or(INVALID)?;
        // Legacy results can carry extra metadata. An explicit placement opts in
        // to the typed contract and its closed set of presentation properties.
        if !object.contains_key("placement") {
            let LegacyText { text } = serde_json::from_value(reply).map_err(|_| INVALID)?;
            if text.len() > MAX_TEXT {
                return Err(OVERSIZE);
            }
            return Ok(Self {
                placement: Placement::Inline,
                title: None,
                text: Some(text),
                fields: Vec::new(),
                sections: Vec::new(),
            });
        }
        if object.keys().any(|key| {
            !matches!(
                key.as_str(),
                "placement" | "title" | "text" | "fields" | "sections"
            )
        }) || ["fields", "sections"].iter().any(|key| {
            object
                .get(*key)
                .and_then(Value::as_array)
                .is_some_and(|rows| rows.iter().any(|row| !row.is_object()))
        }) {
            return Err(INVALID);
        }
        let result: Self = serde_json::from_value(reply).map_err(|_| INVALID)?;
        let bytes = result.title.as_ref().map_or(0, String::len)
            + result.text.as_ref().map_or(0, String::len)
            + result
                .fields
                .iter()
                .map(|field| field.label.len() + field.value.len())
                .sum::<usize>()
            + result
                .sections
                .iter()
                .map(|section| section.title.len() + section.text.len())
                .sum::<usize>();
        if bytes > MAX_TEXT {
            return Err(OVERSIZE);
        }
        if result.placement == Placement::Inline {
            if result.text.is_none()
                || result.title.is_some()
                || !result.fields.is_empty()
                || !result.sections.is_empty()
            {
                return Err(INVALID);
            }
            return Ok(result);
        }
        if !result
            .title
            .as_deref()
            .is_some_and(|title| single_line(title, MAX_LABEL))
            || result.fields.len() > MAX_FIELDS
            || result.sections.len() > MAX_SECTIONS
            || result.text.as_deref().is_some_and(|text| !valid_body(text))
            || result.fields.iter().any(|field| {
                !single_line(&field.label, MAX_LABEL)
                    || (field.source.is_none() && !single_line(&field.value, MAX_FIELD_VALUE))
            })
            || result.sections.iter().any(|section| {
                !single_line(&section.title, MAX_LABEL)
                    || section.text.trim().is_empty()
                    || !valid_body(&section.text)
            })
            || (result.fields.is_empty()
                && result.sections.is_empty()
                && result
                    .text
                    .as_deref()
                    .is_none_or(|text| text.trim().is_empty()))
        {
            return Err(INVALID);
        }
        Ok(result)
    }

    pub(crate) fn refresh(&mut self, header: &crate::terminal::Header) {
        for field in &mut self.fields {
            let Some(source) = field.source else { continue };
            let context = &header.context;
            let tokens = |n: Option<u64>| n.map_or_else(|| "Unavailable".into(), |n| n.to_string());
            field.value = match source {
                Source::UsageInput => tokens(header.usage.input),
                Source::UsageOutput => tokens(header.usage.output),
                Source::UsageTotal => tokens(header.usage.total),
                Source::Model => header.model.clone(),
                Source::Provider => header.provider.clone(),
                Source::Adapter => header.adapter.clone(),
                Source::ContextUsed => context.used.to_string(),
                Source::ContextLimit => context.limit.to_string(),
                Source::ContextPercent => format!("{}%", context.percent()),
            };
        }
    }

    pub(crate) fn plain_text(&self) -> String {
        if self.placement == Placement::Inline {
            return self.text.clone().unwrap_or_default();
        }
        let mut lines = Vec::new();
        if let Some(title) = &self.title {
            lines.push(title.clone());
        }
        if let Some(text) = self.text.as_ref().filter(|text| !text.trim().is_empty()) {
            lines.push(text.clone());
        }
        for field in &self.fields {
            lines.push(format!("{}: {}", field.label, field.value));
        }
        for section in &self.sections {
            lines.push(format!("{}\n{}", section.title, section.text));
        }
        lines.join("\n")
    }
}

fn single_line(text: &str, max_bytes: usize) -> bool {
    !text.trim().is_empty() && text.len() <= max_bytes && !text.chars().any(char::is_control)
}

fn valid_body(text: &str) -> bool {
    text.chars().all(|ch| !ch.is_control() || ch == '\n')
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
            if crate::repl::is_builtin_command(&descriptor.name)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_action_text_is_unchanged() {
        let result =
            Presentation::parse(json!({"text": "Hello\nworld", "metadata": {"v": 1}})).unwrap();
        assert_eq!(result.placement, Placement::Inline);
        assert_eq!(result.plain_text(), "Hello\nworld");
        assert_eq!(
            Presentation::parse(json!({"text": ""}))
                .unwrap()
                .plain_text(),
            ""
        );
    }

    #[test]
    fn panels_have_ordered_plain_text_fallbacks() {
        for (placement, expected) in [("rail", Placement::Rail), ("modal", Placement::Modal)] {
            let result = Presentation::parse(json!({
                "placement": placement,
                "title": "Résumé",
                "text": "Project summary",
                "fields": [{"label": "State", "value": "Ready"}],
                "sections": [{"title": "Next steps", "text": "Review\nPublish"}],
            }))
            .unwrap();
            assert_eq!(result.placement, expected);
            assert_eq!(
                result.plain_text(),
                "Résumé\nProject summary\nState: Ready\nNext steps\nReview\nPublish"
            );
        }
    }

    #[test]
    fn bound_fields_refresh_in_place_and_reject_unknown_or_ambiguous_sources() {
        let panel = |fields: Value| json!({"placement":"rail","title":"Usage","fields": fields});
        let mut result = Presentation::parse(panel(json!([
            {"label":"Context","source":"context.percent"}, {"label":"State","value":"Ready"},
            {"label":"Total","source":"usage.total"}
        ])))
        .unwrap();
        let mut header = crate::terminal::Header {
            identity: "Demo".into(),
            model: "test".into(),
            provider: "demo".into(),
            adapter: "off".into(),
            usage: Default::default(),
            context: crate::session::ContextUsage {
                used: 5,
                limit: 20,
                is_estimate: true,
            },
        };
        result.refresh(&header);
        assert!(result.plain_text().contains("Context: 25%"));
        assert!(result.plain_text().contains("Total: Unavailable"));
        header.context.used = 10;
        header.usage.total = Some(42);
        result.refresh(&header);
        assert!(result
            .plain_text()
            .contains("Context: 50%\nState: Ready\nTotal: 42"));
        assert!(Presentation::parse(panel(json!([{"label":"X","source":"env.secret"}]))).is_err());
        assert!(
            Presentation::parse(panel(json!([{"label":"X","source":"model","value":"x"}])))
                .is_err()
        );
    }

    #[test]
    fn typed_actions_reject_non_data_shapes_and_invalid_content() {
        for malformed in [
            json!(["Legacy"]),
            json!({"placement": "overlay", "title": "Summary", "text": "Result"}),
            json!({"placement": "rail", "text": "Missing title"}),
            json!({"placement": "rail", "title": "Empty panel"}),
            json!({"placement": "modal", "title": "Summary", "text": "Value", "command": "do-something"}),
            json!({"placement": "modal", "title": "Summary", "fields": [["Name", "Value"]]}),
            json!({"placement": "rail", "title": "Summary", "fields": [{"label": "Name", "value": 5}]}),
            json!({"placement": "rail", "title": "Summary", "sections": [{"title": "Log", "text": "\u{1b}[2J"}]}),
            json!({"placement": "modal", "title": "Summary\nControls", "text": "Value"}),
            json!({"placement": "inline", "title": "Summary", "text": "Value"}),
        ] {
            assert!(
                Presentation::parse(malformed.clone()).is_err(),
                "{malformed}"
            );
        }
    }

    #[test]
    fn panel_limits_apply_to_the_combined_text_and_row_count() {
        let value = "x".repeat(MAX_FIELD_VALUE);
        let fields = vec![json!({"label": "Field", "value": value}); 17];
        let result =
            Presentation::parse(json!({"placement": "rail", "title": "Summary", "fields": fields}));
        assert_eq!(result.unwrap_err(), "Action output exceeds 64 KiB.");
        let fields = vec![json!({"label": "Field", "value": "Value"}); MAX_FIELDS + 1];
        assert!(Presentation::parse(
            json!({"placement": "modal", "title": "Summary", "fields": fields})
        )
        .is_err());
        let legacy = Presentation::parse(json!({"text": "x".repeat(MAX_TEXT + 1)}));
        assert_eq!(legacy.unwrap_err(), "Action output exceeds 64 KiB.");
    }
}
