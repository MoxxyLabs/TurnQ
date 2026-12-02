//! Profile tool discovery, scoped grants, and native tool call dispatch.
use super::actions::ModelAction;
use super::{check_cancel, Failure, Selection, Session, WorkMode};
use crate::agent_plugin::{self, TOOL_NAME as AGENT_TOOL};
use crate::coding_tools::{self, BuiltinTool};
use crate::config::Profile;
use crate::events::TurnOutput;
use crate::mcp::{self, RegisteredMcpTool};
use crate::plugins::Plugin;
use crate::{interaction, routing, skills, tasklist};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

pub struct RegisteredTool {
    pub(super) definition: Value,
    host: RegisteredHost,
}

enum RegisteredHost {
    Builtin(BuiltinTool),
    Native(std::rc::Rc<Plugin>),
    Mcp(RegisteredMcpTool),
    Skill(BTreeMap<String, skills::Skill>),
    Statusline(PathBuf),
    Action(ModelAction),
    Adapter,
}

impl RegisteredTool {
    pub fn plugin_id(&self) -> &str {
        match &self.host {
            RegisteredHost::Builtin(_) => "TurnQ coding tools",
            RegisteredHost::Native(host) => host.id(),
            RegisteredHost::Mcp(tool) => tool.server_id(),
            RegisteredHost::Skill(_) => "TurnQ skills",
            RegisteredHost::Statusline(_) => "TurnQ statusline",
            RegisteredHost::Action(ModelAction::Subagent) => "TurnQ subagents",
            RegisteredHost::Action(ModelAction::Tasklist) => "TurnQ tasklist",
            RegisteredHost::Action(ModelAction::Ask) => "TurnQ chat",
            RegisteredHost::Action(ModelAction::Secret) => "TurnQ vault",
            RegisteredHost::Action(ModelAction::Resource) => "TurnQ managed resources",
            RegisteredHost::Adapter => "TurnQ LoRA routing",
        }
    }

    pub(super) fn is_adapter(&self) -> bool {
        matches!(&self.host, RegisteredHost::Adapter)
    }

    pub(super) fn turn_scoped(&self) -> bool {
        matches!(&self.host, RegisteredHost::Skill(_))
    }
}

impl Session {
    pub(crate) fn discover_tools(
        &self,
        profile: &Profile,
        can_prompt: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
        let profile = self.project(profile)?;
        let ui = self.interactive_actions(&profile, can_prompt);
        self.discover_effective_tools(&profile, &ui, cancel)
    }

    pub(super) fn discover_effective_tools(
        &self,
        profile: &Profile,
        ui: &[ModelAction],
        cancel: Option<&AtomicBool>,
    ) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
        let mut tools = BTreeMap::new();
        if !profile.tools && !profile.coding_tools {
            return Ok(tools);
        }
        if profile.coding_tools {
            for tool in BuiltinTool::ALL {
                let allowed = match self.mode {
                    WorkMode::Build => true,
                    WorkMode::Plan => tool.is_read_only(),
                    WorkMode::Managed => tool.is_read_only() && self.permits(tool.name()),
                };
                if allowed {
                    tools.insert(
                        tool.name().to_owned(),
                        RegisteredTool {
                            definition: tool.definition(),
                            host: RegisteredHost::Builtin(*tool),
                        },
                    );
                }
            }
        }
        let mut plugins = BTreeSet::new();
        for manifest in &profile.plugins {
            let host = std::rc::Rc::new(Plugin::load(manifest).map_err(plugin_error)?);
            if !plugins.insert(host.id().to_owned()) {
                return Err(Failure::new(
                    "plugin_config",
                    format!("Duplicate plugin {}.", host.id()),
                ));
            }
            let listed = match cancel {
                Some(cancel) => host.tools_with_cancel(cancel),
                None => host.tools(),
            }
            .map_err(plugin_error)?;
            if let Some(descriptors) = listed["tools"].as_array() {
                for tool in descriptors {
                    if tool["read_only"].as_bool() != Some(true) {
                        continue;
                    }
                    let name = tool["name"].as_str().ok_or_else(|| {
                        Failure::new("plugin_protocol", "A tool descriptor is missing its name.")
                    })?;
                    if self.mode == WorkMode::Managed && reserved_host_name(name) {
                        continue;
                    }
                    if self.mode == WorkMode::Managed
                        && !self
                            .policy
                            .as_ref()
                            .is_some_and(|p| p.permits_native(host.id(), name))
                    {
                        continue;
                    }
                    if tools.contains_key(name) {
                        return Err(Failure::new(
                            "plugin_config",
                            format!("Multiple plugins offer {name:?}."),
                        ));
                    }
                    let definition = json!({"type": "function", "function": {"name": name, "description": tool["description"], "parameters": tool["input_schema"]}});
                    tools.insert(
                        name.to_owned(),
                        RegisteredTool {
                            definition,
                            host: RegisteredHost::Native(host.clone()),
                        },
                    );
                }
            }
        }
        if self.mode != WorkMode::Plan {
            for tool in mcp::discover(&profile.mcp, cancel).map_err(mcp_error)? {
                if self.mode == WorkMode::Managed && reserved_host_name(&tool.alias) {
                    continue;
                }
                if tools.contains_key(&tool.alias) {
                    return Err(Failure::new(
                        "mcp_config",
                        format!("Multiple tools use the model alias {:?}.", tool.alias),
                    ));
                }
                tools.insert(
                    tool.alias.clone(),
                    RegisteredTool {
                        definition: tool.definition.clone(),
                        host: RegisteredHost::Mcp(tool),
                    },
                );
            }
        }
        let mut inventory = if self.permits(skills::TOOL_NAME) {
            skills::inventory(profile).map_err(|error| Failure::new("skill_config", error))?
        } else {
            BTreeMap::new()
        };
        if self.mode == WorkMode::Managed {
            inventory.retain(|name, _| self.policy.as_ref().is_some_and(|p| p.permits_skill(name)));
        }
        if let Some(definition) = skills::tool_definition(&inventory) {
            if tools.contains_key(skills::TOOL_NAME) {
                return Err(Failure::new(
                    "skill_config",
                    "The tool name load_skill is reserved when the profile includes skills.",
                ));
            }
            tools.insert(
                skills::TOOL_NAME.into(),
                RegisteredTool {
                    definition,
                    host: RegisteredHost::Skill(inventory),
                },
            );
        }
        if let Some(routing) = profile
            .lora_routing
            .as_ref()
            .filter(|routing| routing.model_select && self.permits(routing::TOOL_NAME))
        {
            if tools.contains_key(routing::TOOL_NAME) {
                return Err(Failure::new(
                    "configuration",
                    "The tool name select_adapter is reserved when model LoRA routing is enabled.",
                ));
            }
            tools.insert(
                routing::TOOL_NAME.into(),
                RegisteredTool {
                    definition: routing.tool_definition(&profile.adapters),
                    host: RegisteredHost::Adapter,
                },
            );
        }
        if self.has_subagents(profile) {
            if tools.contains_key(AGENT_TOOL) {
                return Err(Failure::new(
                    "configuration",
                    "The subagent tool name is reserved in profiles with subagents enabled.",
                ));
            }
            let definition = agent_plugin::definition(profile, cancel).map_err(plugin_error)?;
            tools.insert(
                AGENT_TOOL.into(),
                RegisteredTool {
                    definition,
                    host: RegisteredHost::Action(ModelAction::Subagent),
                },
            );
        }
        let mut actions = Vec::new();
        if ui.contains(&ModelAction::Ask) {
            actions.push((ModelAction::Ask, interaction::ask_definition()));
        }
        if ui.contains(&ModelAction::Secret) {
            actions.push((ModelAction::Secret, crate::vault_plugin::definition()));
        }
        if self.resource_access() {
            actions.push((
                ModelAction::Resource,
                self.policy
                    .as_ref()
                    .expect("checked resource access")
                    .resource_definition(),
            ));
        }
        for (action, definition) in actions {
            if tools.contains_key(action.name()) {
                return Err(Failure::new(
                    "configuration",
                    format!(
                        "The tool name {} is reserved in this session.",
                        action.name()
                    ),
                ));
            }
            tools.insert(
                action.name().to_owned(),
                RegisteredTool {
                    definition,
                    host: RegisteredHost::Action(action),
                },
            );
        }
        if self.has_tasklist(profile) {
            let name = ModelAction::Tasklist.name();
            if tools.contains_key(name) {
                return Err(Failure::new(
                    "configuration",
                    "The tasklist tool name is reserved while task tracking is active.",
                ));
            }
            tools.insert(
                name.into(),
                RegisteredTool {
                    definition: tasklist::definition(),
                    host: RegisteredHost::Action(ModelAction::Tasklist),
                },
            );
        }
        if let Some(path) = self
            .statusline_path
            .as_deref()
            .filter(|_| self.mode != WorkMode::Plan && self.permits(crate::statusline::TOOL))
        {
            if tools.contains_key(crate::statusline::TOOL) {
                return Err(Failure::new(
                    "configuration",
                    "The tool name configure_statusline is reserved in chat.",
                ));
            }
            tools.insert(
                crate::statusline::TOOL.into(),
                RegisteredTool {
                    definition: crate::statusline::definition(),
                    host: RegisteredHost::Statusline(path.to_owned()),
                },
            );
        }
        Ok(tools)
    }

    pub(super) fn run_tool(
        &mut self,
        selection: &Selection<'_>,
        call: &Value,
        registry: &BTreeMap<String, RegisteredTool>,
        ids: &mut BTreeSet<String>,
        routing: Option<&mut routing::Turn<'_>>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<Value, Failure> {
        let id = call["id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or_else(|| Failure::new("tool_call", "A proposed tool call is missing its ID."))?;
        if !ids.insert(id.to_owned()) {
            return Err(Failure::new(
                "tool_call",
                "A proposed tool call repeats an ID.",
            ));
        }
        let name = call["function"]["name"].as_str().ok_or_else(|| {
            Failure::new("tool_call", "A proposed tool call is missing its name.")
        })?;
        let tool = registry.get(name).ok_or_else(|| {
            Failure::new(
                "tool_unavailable",
                "The model requested a tool that is unavailable for this profile.",
            )
        })?;
        let arguments = call["function"]["arguments"]
            .as_str()
            .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
            .filter(Value::is_object)
            .ok_or_else(|| {
                Failure::new(
                    "tool_arguments",
                    "The model returned invalid JSON object arguments for a tool.",
                )
            });
        let arguments = match arguments {
            Ok(args) => args,
            Err(error) => {
                if let RegisteredHost::Action(action) = &tool.host {
                    let result = action.error(&error.message);
                    return Ok(
                        json!({"role":"tool","tool_call_id":id,"content":result.to_string()}),
                    );
                }
                return Err(error);
            }
        };
        if matches!(&tool.host, RegisteredHost::Adapter)
            && !routing.as_ref().is_some_and(|routing| routing.can_select())
        {
            return Err(Failure::new(
                "tool_unavailable",
                "Model adapter selection is unavailable for this turn.",
            ));
        }
        out.event("tool.started", json!({"name": name}))?;
        let result = match &tool.host {
            RegisteredHost::Builtin(builtin) => {
                let workspace = self.workspace_dir().map_err(|error| {
                    Failure::new("configuration", format!("Workspace unavailable: {error}."))
                })?;
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                match coding_tools::execute(*builtin, &workspace, &arguments, max_bytes, cancel) {
                    Ok(output) => output,
                    Err(message) if message.starts_with("cancelled:") => {
                        return Err(Failure::cancelled());
                    }
                    Err(message) => json!({"error": message}),
                }
            }
            RegisteredHost::Action(action) => {
                self.apply_model_action(*action, selection, arguments, cancel, out)?
            }
            RegisteredHost::Native(host) => host
                .call_read_only_with_cancel(name, arguments, cancel)
                .map_err(plugin_error)?,
            RegisteredHost::Mcp(tool) => tool.call(arguments, cancel).map_err(mcp_error)?,
            RegisteredHost::Statusline(path) => {
                let edit = serde_json::from_value(arguments).map_err(|_| {
                    Failure::new(
                        "tool_arguments",
                        "Invalid statusline operation or segments.",
                    )
                })?;
                let (prefs, notice) = crate::statusline::save(path, edit)
                    .map_err(|error| Failure::new("configuration", error))?;
                let result = json!({"message":notice, "segments":prefs.segments});
                self.updated_statusline = Some(prefs);
                result
            }
            RegisteredHost::Adapter => routing
                .expect("routing availability checked")
                .select(id, &arguments)
                .map_err(|error| Failure::new("tool_arguments", error))?,
            RegisteredHost::Skill(skills) => {
                let result = skills::tool_call(skills, &arguments)
                    .map_err(|error| Failure::new("tool_arguments", error))?;
                if let (Some(routing), Some(skill)) = (routing, arguments["name"].as_str()) {
                    routing.skill_loaded(skill);
                }
                result
            }
        };
        check_cancel(cancel)?;
        out.event("tool.completed", json!({"name": name}))?;
        let raw_content = result.to_string();
        let content = if let Some(limit) = selection.profile.max_tool_output_bytes {
            coding_tools::truncate_output(&raw_content, limit).0
        } else {
            raw_content
        };
        Ok(json!({"role": "tool", "tool_call_id": id, "content": content}))
    }
}

// A managed grant for an external tool must never impersonate a host capability.
fn reserved_host_name(name: &str) -> bool {
    coding_tools::is_reserved_name(name)
        || matches!(
            name,
            AGENT_TOOL
                | tasklist::TOOL_NAME
                | skills::TOOL_NAME
                | routing::TOOL_NAME
                | crate::statusline::TOOL
                | "request_secret"
                | "ask_user"
                | "read_resource"
        )
}

fn mcp_error(error: mcp::Error) -> Failure {
    Failure::new(error.code, error.message)
}

pub(super) fn plugin_error(message: String) -> Failure {
    if message.starts_with("cancelled:") {
        return Failure::cancelled();
    }
    let code = if message.starts_with("plugin_timeout") {
        "plugin_timeout"
    } else {
        "plugin_error"
    };
    Failure::new(code, message)
}
