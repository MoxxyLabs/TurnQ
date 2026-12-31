//! Tools the model may call: workspace coding tools, LoRA adapter selection and MCP servers.
use super::{check_cancel, Failure, FileReadState, Selection, Session};
use crate::code_nav::{NavReadKind, ReadPolicy};
use crate::coding_tools::{self, BuiltinTool};
use crate::computer_control::{self, ComputerTool};
use crate::config::Profile;
use crate::events::{Decision, TurnOutput};
use crate::mcp::{self, Mcp};
use crate::paths::PathExt;
use crate::routing;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;

pub(crate) struct RegisteredTool {
    pub(super) definition: Value,
    host: Host,
}

enum Host {
    Builtin(BuiltinTool),
    Computer(ComputerTool),
    Screenshot,
    Foundry,
    WorkspaceSearch,
    MemorySave,
    MemoryRecall,
    TaskManage,
    ScratchScript,
    TodoWrite,
    GoalUpdate,
    GoalFinish,
    GoalRewind,
    Adapter,
    Mcp(mcp::Tool),
    McpLoad,
    McpCall,
}

pub(super) struct ToolResult {
    pub(super) message: Value,
    pub(super) images: Vec<crate::images::ToolImage>,
    pub(super) ok: bool,
    pub(super) hard_error: bool,
}

impl ToolResult {
    fn new(id: &str, content: String, ok: bool, hard_error: bool) -> Self {
        Self {
            message: json!({"role": "tool", "tool_call_id": id, "content": content}),
            images: Vec::new(),
            ok,
            hard_error,
        }
    }

    fn with_images(
        id: &str,
        content: String,
        images: Vec<crate::images::ToolImage>,
        ok: bool,
        hard_error: bool,
    ) -> Self {
        Self {
            message: json!({"role": "tool", "tool_call_id": id, "content": content}),
            images,
            ok,
            hard_error,
        }
    }
}

pub(super) fn skip_repeated_call(
    call: &Value,
    ids: &mut BTreeSet<String>,
    message: &str,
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
    let name = call["function"]["name"]
        .as_str()
        .ok_or_else(|| Failure::new("tool_call", "A proposed tool call is missing its name."))?;
    let detail = arguments(call).and_then(|args| summarize_tool_args(name, &args));
    let mut started = json!({"name": name});
    let mut completed = json!({"name": name, "ok": false, "summary": "repeated call skipped"});
    if let Some(d) = &detail {
        started["detail"] = json!(d);
        completed["detail"] = json!(d);
    }
    if out.is_observed() {
        if let Some(raw_args) = format_raw_call_arguments(call) {
            started["arguments"] = json!(raw_args);
        }
        completed["output"] = json!(truncate_detail_text(message));
    }
    out.event("tool.started", started)?;
    out.event("tool.completed", completed)?;
    Ok(json!({
        "role": "tool",
        "tool_call_id": id,
        "content": json!({"error": message}).to_string(),
    }))
}

/// The arguments of a proposed call, when they are one JSON object.
pub(super) fn arguments(call: &Value) -> Option<Value> {
    call["function"]["arguments"]
        .as_str()
        .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
        .filter(Value::is_object)
}

/// With `wait`, MCP servers still connecting are waited for, unless `wait` cancels.
#[cfg(test)]
pub(crate) fn discover(
    profile: &Profile,
    computer_control: bool,
    foundry_indexes: &[String],
    goal_active: bool,
    servers: &Mcp,
    wait: Option<&AtomicBool>,
) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
    discover_with_adapters(
        profile,
        &profile.adapters,
        computer_control,
        foundry_indexes,
        goal_active,
        servers,
        wait,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_with_adapters(
    profile: &Profile,
    enabled_adapters: &[String],
    computer_control: bool,
    foundry_indexes: &[String],
    goal_active: bool,
    servers: &Mcp,
    wait: Option<&AtomicBool>,
) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
    discover_with_adapters_and_nav(
        profile,
        enabled_adapters,
        computer_control,
        foundry_indexes,
        goal_active,
        profile.effective_nav_policy(),
        servers,
        wait,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_with_adapters_and_nav(
    profile: &Profile,
    enabled_adapters: &[String],
    computer_control: bool,
    foundry_indexes: &[String],
    goal_active: bool,
    nav_policy: ReadPolicy,
    servers: &Mcp,
    wait: Option<&AtomicBool>,
) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
    discover_with_options(
        profile,
        enabled_adapters,
        computer_control,
        profile.vision.unwrap_or(false),
        foundry_indexes,
        goal_active,
        nav_policy,
        servers,
        wait,
    )
}

/// Discovers the fixed tool set for a session turn. `vision_enabled` comes from
/// the active backend (`Selection::configured_vision`) so text-only coding models
/// do not pay prompt/schema overhead for `take_screenshot`, while keeping the
/// tool list identical across warm-up, turns, and compaction for KV-cache hits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_with_options(
    profile: &Profile,
    enabled_adapters: &[String],
    computer_control: bool,
    vision_enabled: bool,
    foundry_indexes: &[String],
    goal_active: bool,
    nav_policy: ReadPolicy,
    servers: &Mcp,
    wait: Option<&AtomicBool>,
) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
    let mut tools = BTreeMap::new();
    if profile.coding_tools {
        for tool in BuiltinTool::ALL {
            tools.insert(
                tool.name().to_owned(),
                RegisteredTool {
                    definition: tool.definition_for(nav_policy),
                    host: Host::Builtin(*tool),
                },
            );
        }
        tools.insert(
            crate::memory::TOOL_SAVE.to_owned(),
            RegisteredTool {
                definition: crate::memory::save_tool_definition(),
                host: Host::MemorySave,
            },
        );
        tools.insert(
            crate::memory::TOOL_RECALL.to_owned(),
            RegisteredTool {
                definition: crate::memory::recall_tool_definition(),
                host: Host::MemoryRecall,
            },
        );
        tools.insert(
            crate::bg_tasks::TOOL_MANAGE.to_owned(),
            RegisteredTool {
                definition: crate::bg_tasks::manage_tool_definition(),
                host: Host::TaskManage,
            },
        );
        tools.insert(
            crate::scratch::TOOL_NAME.to_owned(),
            RegisteredTool {
                definition: crate::scratch::tool_definition(),
                host: Host::ScratchScript,
            },
        );
        if !goal_active {
            tools.insert(
                crate::todo::TOOL_NAME.to_owned(),
                RegisteredTool {
                    definition: crate::todo::tool_definition(),
                    host: Host::TodoWrite,
                },
            );
        }
    }
    if computer_control || (profile.coding_tools && vision_enabled) {
        tools.insert(
            computer_control::TOOL_SCREENSHOT.to_owned(),
            RegisteredTool {
                definition: computer_control::screenshot_tool_definition(),
                host: Host::Screenshot,
            },
        );
    }
    if computer_control {
        for tool in ComputerTool::ALL {
            tools.insert(
                tool.name().to_owned(),
                RegisteredTool {
                    definition: tool.definition(),
                    host: Host::Computer(*tool),
                },
            );
        }
    }
    if !foundry_indexes.is_empty() && (profile.tools || profile.coding_tools) {
        tools.insert(
            crate::foundry::TOOL_NAME.to_owned(),
            RegisteredTool {
                definition: crate::foundry::tool_definition(foundry_indexes),
                host: Host::Foundry,
            },
        );
    }
    if goal_active {
        tools.insert(
            crate::goal::TOOL_UPDATE.to_owned(),
            RegisteredTool {
                definition: crate::goal::update_tool_definition(),
                host: Host::GoalUpdate,
            },
        );
        tools.insert(
            crate::goal::TOOL_FINISH.to_owned(),
            RegisteredTool {
                definition: crate::goal::finish_tool_definition(),
                host: Host::GoalFinish,
            },
        );
    }
    if let Some(routing) = profile.lora_routing.as_ref().filter(|routing| {
        (profile.tools || profile.coding_tools)
            && routing.model_select
            && !enabled_adapters.is_empty()
    }) {
        tools.insert(
            routing::TOOL_NAME.into(),
            RegisteredTool {
                definition: routing.tool_definition(enabled_adapters),
                host: Host::Adapter,
            },
        );
    }
    let offered = servers
        .tools(wait)
        .map_err(|mcp::Cancelled| Failure::cancelled())?;
    for tool in offered {
        tools.entry(tool.name.clone()).or_insert(RegisteredTool {
            definition: tool.definition.clone(),
            host: Host::Mcp(tool),
        });
    }
    if let (Some(load_def), Some(call_def)) = (
        servers.load_tool_definition(),
        servers.call_tool_definition(),
    ) {
        tools
            .entry(mcp::LOAD_TOOL_NAME.to_owned())
            .or_insert(RegisteredTool {
                definition: load_def,
                host: Host::McpLoad,
            });
        tools
            .entry(mcp::CALL_TOOL_NAME.to_owned())
            .or_insert(RegisteredTool {
                definition: call_def,
                host: Host::McpCall,
            });
    }
    Ok(tools)
}

pub(crate) fn register_workspace_search(tools: &mut BTreeMap<String, RegisteredTool>) {
    tools.insert(
        crate::workspace_index::TOOL_NAME.to_owned(),
        RegisteredTool {
            definition: crate::workspace_index::tool_definition(),
            host: Host::WorkspaceSearch,
        },
    );
}

pub(crate) fn register_goal_rewind(tools: &mut BTreeMap<String, RegisteredTool>) {
    tools.insert(
        crate::goal::TOOL_REWIND.to_owned(),
        RegisteredTool {
            definition: crate::goal::rewind_tool_definition(),
            host: Host::GoalRewind,
        },
    );
}

impl Session {
    /// Names of the tools this profile offers to the model now.
    pub(crate) fn tool_names(&self, selection: &Selection<'_>) -> Vec<String> {
        let workspace = self.workspace_dir().ok();
        let foundry_indexes = selection.all_active_foundry_sources(workspace.as_deref());
        let mut reg = discover_with_options(
            selection.profile,
            &selection.profile.adapters,
            selection.computer_control_enabled(),
            selection.configured_vision(),
            &foundry_indexes,
            self.is_goal_running(),
            selection.effective_nav_policy(),
            &self.mcp,
            None,
        )
        .unwrap_or_default();
        if self.has_active_goal() {
            reg.remove(crate::todo::TOOL_NAME);
        }
        if self.is_persistent_goal_running() {
            register_goal_rewind(&mut reg);
        }
        if selection.profile.coding_tools && self.workspace_index.is_active() {
            register_workspace_search(&mut reg);
        }
        reg.into_keys().collect()
    }
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_tool(
        &mut self,
        selection: &Selection<'_>,
        call: &Value,
        registry: &BTreeMap<String, RegisteredTool>,
        ids: &mut BTreeSet<String>,
        routing: Option<&mut routing::Turn>,
        cut_off_at: Option<u32>,
        cancel: &AtomicBool,
        out: &mut TurnOutput<'_>,
    ) -> Result<ToolResult, Failure> {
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
        // A local model sometimes invents a tool or sends broken JSON. Tell it
        // so it can correct itself instead of failing the whole turn.
        let Some(tool) = registry.get(name) else {
            let known: Vec<_> = registry.keys().map(String::as_str).collect();
            let err_text = format!(
                "Unknown tool {name:?}. Available tools: {}.",
                known.join(", ")
            );
            let mut started = json!({"name": name});
            let mut completed = json!({"name": name, "ok": false, "summary": "unknown tool"});
            if out.is_observed() {
                if let Some(raw_args) = format_raw_call_arguments(call) {
                    started["arguments"] = json!(raw_args);
                }
                completed["output"] = json!(truncate_detail_text(&err_text));
            }
            out.event("tool.started", started)?;
            out.event("tool.completed", completed)?;
            return Ok(ToolResult::new(
                id,
                json!({"error": err_text}).to_string(),
                false,
                true,
            ));
        };
        let Some(arguments) = arguments(call) else {
            let (summary, error) = match cut_off_at {
                Some(limit) => {
                    let mut error = format!(
                        "The reply reached its limit of {limit} output tokens before this call was complete, so it did not run. Send a shorter call."
                    );
                    if matches!(name, "write_file" | "edit_file") {
                        error.push_str(
                            " Write a long file in parts: the first part with write_file, each further part with edit_file.",
                        );
                    }
                    ("cut off at the output limit", error)
                }
                None => (
                    "invalid arguments",
                    "Tool arguments must be one valid JSON object.".to_owned(),
                ),
            };
            let mut started = json!({"name": name});
            let mut completed = json!({"name": name, "ok": false, "summary": summary});
            if out.is_observed() {
                if let Some(raw_args) = format_raw_call_arguments(call) {
                    started["arguments"] = json!(raw_args);
                }
                completed["output"] = json!(truncate_detail_text(&error));
            }
            out.event("tool.started", started)?;
            out.event("tool.completed", completed)?;
            return Ok(ToolResult::new(
                id,
                json!({"error": error}).to_string(),
                false,
                true,
            ));
        };
        if matches!(&tool.host, Host::Adapter)
            && !routing.as_ref().is_some_and(|routing| routing.can_select())
        {
            return Err(Failure::new(
                "tool_unavailable",
                "Model adapter selection is unavailable for this turn.",
            ));
        }
        let detail = summarize_tool_args(name, &arguments);
        let mut started_fields = json!({"name": name});
        if let Some(d) = &detail {
            started_fields["detail"] = json!(d);
        }
        if out.is_observed() {
            if let Some(args_text) = format_tool_arguments(&arguments) {
                started_fields["arguments"] = json!(args_text);
            }
        }
        let resolved_mcp_call = if matches!(&tool.host, Host::McpCall) {
            let parsed = parse_mcp_call_args(&arguments).and_then(|(server, remote, call_args)| {
                if self.mcp.is_server_idle(server) {
                    let _ = out.status(&format!("Connecting to MCP server {server}"));
                }
                match self.mcp.resolve_tool(server, remote, cancel) {
                    Ok(Ok(resolved)) => Ok((resolved, call_args)),
                    Ok(Err(message)) => Err(Ok(message)),
                    Err(mcp::Cancelled) => Err(Err(Failure::cancelled())),
                }
            });
            match parsed {
                Ok(pair) => Some(pair),
                Err(Err(cancelled)) => return Err(cancelled),
                Err(Ok(error)) => {
                    out.event("tool.started", started_fields)?;
                    let mut completed = json!({
                        "name": name,
                        "ok": false,
                        "summary": clip_one_line(&error, 56),
                    });
                    if let Some(d) = &detail {
                        completed["detail"] = json!(d);
                    }
                    if out.is_observed() {
                        completed["output"] = json!(truncate_detail_text(&error));
                    }
                    out.event("tool.completed", completed)?;
                    return Ok(ToolResult::new(
                        id,
                        json!({"error": error}).to_string(),
                        false,
                        true,
                    ));
                }
            }
        } else {
            None
        };
        let mcp_target: Option<(&mcp::Tool, &Value)> = match (&tool.host, &resolved_mcp_call) {
            (Host::Mcp(remote), _) => Some((remote, &arguments)),
            (Host::McpCall, Some((remote, call_args))) => Some((remote, call_args)),
            _ => None,
        };
        if self.mcp_read_only {
            if let Some((remote, _)) = mcp_target {
                if let Err(message) = self.mcp.check_read_only_allowed(remote) {
                    out.event("tool.started", started_fields.clone())?;
                    let mut completed =
                        json!({"name": name, "ok": false, "summary": "read-only blocked"});
                    if let Some(d) = &detail {
                        completed["detail"] = json!(d);
                    }
                    if out.is_observed() {
                        completed["output"] = json!(truncate_detail_text(&message));
                    }
                    out.event("tool.completed", completed)?;
                    return Ok(ToolResult::new(
                        id,
                        json!({"error": format!("{message} Do not call it again. Answer the user instead.")})
                            .to_string(),
                        false,
                        true,
                    ));
                }
            }
        }
        if let Some(request) = mcp_target.and_then(|(remote, args)| self.mcp.approval(remote, args))
        {
            let decision = if self.auto_approve_active() {
                Decision::Allow
            } else {
                out.approve(&request)?
            };
            check_cancel(cancel)?;
            let refusal = match decision {
                Decision::Allow => None,
                Decision::AllowForChat => {
                    if let Some((remote, _)) = mcp_target {
                        self.mcp.approve_for_chat(remote);
                    }
                    None
                }
                Decision::AllowServer => {
                    if let Some((remote, _)) = mcp_target {
                        self.mcp.approve_server(remote);
                    }
                    None
                }
                Decision::Decline => Some(("declined", "The user declined this tool call.")),
                Decision::Unavailable => Some((
                    "needs approval",
                    "This tool needs the user's approval, and nobody can be asked here.",
                )),
            };
            if let Some((summary, message)) = refusal {
                out.event("tool.started", started_fields.clone())?;
                let mut completed = json!({"name": name, "ok": false, "summary": summary});
                if let Some(d) = &detail {
                    completed["detail"] = json!(d);
                }
                if out.is_observed() {
                    completed["output"] = json!(truncate_detail_text(message));
                }
                out.event("tool.completed", completed)?;
                return Ok(ToolResult::new(
                    id,
                    json!({"error": format!("{message} Do not call it again. Answer the user instead.")})
                        .to_string(),
                    false,
                    true,
                ));
            }
        }
        let pending_computer_access =
            if matches!(&tool.host, Host::Computer(ComputerTool::RequestAccess)) {
                match self.computer.prepare_access_request(&arguments) {
                    Ok(pending) => {
                        let decision = if self.auto_approve_active() {
                            Decision::AllowForChat
                        } else {
                            out.approve(&pending.approval)?
                        };
                        check_cancel(cancel)?;
                        match decision {
                            Decision::Allow | Decision::AllowForChat | Decision::AllowServer => {
                                Some(pending)
                            }
                            Decision::Decline | Decision::Unavailable => {
                                let summary = if decision == Decision::Decline {
                                    "declined"
                                } else {
                                    "needs approval"
                                };
                                out.event("tool.started", started_fields.clone())?;
                                let mut completed =
                                    json!({"name": name, "ok": false, "summary": summary});
                                if let Some(d) = &detail {
                                    completed["detail"] = json!(d);
                                }
                                if out.is_observed() {
                                    completed["output"] = json!(truncate_detail_text(
                                        computer_control::COMPUTER_REFUSAL
                                    ));
                                }
                                out.event("tool.completed", completed)?;
                                return Ok(ToolResult::new(
                                    id,
                                    json!({
                                        "error": computer_control::COMPUTER_REFUSAL,
                                        "code": "permission_denied",
                                    })
                                    .to_string(),
                                    false,
                                    true,
                                ));
                            }
                        }
                    }
                    Err(err_payload) => {
                        out.event("tool.started", started_fields.clone())?;
                        let err_msg = err_payload["error"].as_str().unwrap_or("invalid arguments");
                        let mut completed = json!({
                            "name": name,
                            "ok": false,
                            "summary": clip_one_line(err_msg, 56),
                        });
                        if let Some(d) = &detail {
                            completed["detail"] = json!(d);
                        }
                        if out.is_observed() {
                            completed["output"] = json!(truncate_detail_text(err_msg));
                        }
                        out.event("tool.completed", completed)?;
                        return Ok(ToolResult::new(id, err_payload.to_string(), false, true));
                    }
                }
            } else {
                None
            };
        out.event("tool.started", started_fields)?;
        let started_at = std::time::Instant::now();
        let mut prebounded_json = false;
        let (mut result, mut images) = match &tool.host {
            Host::Builtin(builtin) => {
                let workspace = self.workspace_dir().map_err(|error| {
                    Failure::new("configuration", format!("Workspace unavailable: {error}."))
                })?;
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                if matches!(builtin, BuiltinTool::RunCommand)
                    && arguments.get("background").and_then(Value::as_bool) == Some(true)
                {
                    let command = arguments
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let wait_secs = arguments.get("wait_secs").and_then(Value::as_u64);
                    match self
                        .tasks
                        .start(&workspace, command, wait_secs, max_bytes, cancel)
                    {
                        Ok(payload) => (payload, Vec::new()),
                        Err(message) if message.starts_with("cancelled:") => {
                            return Err(Failure::cancelled());
                        }
                        Err(message) => (json!({"error": message}), Vec::new()),
                    }
                } else {
                    let resolved_edit_path =
                        if let (BuiltinTool::EditFile | BuiltinTool::WriteFile, Some(raw)) =
                            (builtin, arguments.get("path").and_then(Value::as_str))
                        {
                            let must_exist = matches!(builtin, BuiltinTool::EditFile);
                            if let Ok(path) =
                                coding_tools::resolve_workspace_path(&workspace, raw, must_exist)
                            {
                                self.rewind.capture(&path);
                                self.step_journal.capture(&path);
                                Some(path)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let nav_policy = selection.effective_nav_policy();
                    let nav_ctx = coding_tools::SmartNavContext {
                        policy: nav_policy,
                        cache: &mut self.nav_cache,
                        workspace_index: Some(&self.workspace_index),
                    };
                    match coding_tools::execute_with_nav(
                        *builtin,
                        &workspace,
                        &arguments,
                        max_bytes,
                        cancel,
                        Some(nav_ctx),
                    ) {
                        Ok(output) => {
                            prebounded_json = output.prebounded_json;
                            let ok = output.payload.get("error").is_none()
                                && output
                                    .payload
                                    .get("exit_code")
                                    .and_then(Value::as_i64)
                                    .is_none_or(|c| c == 0);
                            if let Some(read_kind) = output.nav_read_kind {
                                match read_kind {
                                    NavReadKind::Outline => {
                                        self.last_attempt_stats.outline_reads += 1;
                                    }
                                    NavReadKind::Symbol => {
                                        self.last_attempt_stats.symbol_reads += 1;
                                    }
                                    NavReadKind::Range => {
                                        self.last_attempt_stats.range_reads += 1;
                                    }
                                    NavReadKind::Ambiguous | NavReadKind::UnresolvedSymbol => {
                                        self.last_attempt_stats.unresolved_symbols += 1;
                                    }
                                }
                                if let Some(raw_p) = arguments.get("path").and_then(Value::as_str) {
                                    if let Ok(canon) = coding_tools::resolve_workspace_path(
                                        &workspace, raw_p, true,
                                    ) {
                                        let next_state = match read_kind {
                                            NavReadKind::Symbol | NavReadKind::Range => {
                                                FileReadState::SourceRead
                                            }
                                            NavReadKind::Outline
                                            | NavReadKind::Ambiguous
                                            | NavReadKind::UnresolvedSymbol => {
                                                FileReadState::OutlineOnly
                                            }
                                        };
                                        let entry =
                                            self.nav_read_states.entry(canon).or_insert(next_state);
                                        if next_state == FileReadState::SourceRead {
                                            *entry = FileReadState::SourceRead;
                                        }
                                    }
                                }
                            }
                            match builtin {
                                BuiltinTool::EditFile | BuiltinTool::WriteFile if ok => {
                                    if let Some(path) =
                                        arguments.get("path").and_then(Value::as_str)
                                    {
                                        self.memory.record_verified_edit(path);
                                        if let Some(active) = self.goal.as_mut() {
                                            active.state.record_touched_file(&workspace, path);
                                        }
                                        self.nav_cache.invalidate_path(path);
                                        if let Some(canon) = &resolved_edit_path {
                                            if let Ok(root) = workspace.canonical() {
                                                if let Ok(rel) = canon.strip_prefix(&root) {
                                                    self.nav_cache
                                                        .invalidate_path(&rel.to_string_lossy());
                                                }
                                            }
                                            self.nav_read_states
                                                .insert(canon.clone(), FileReadState::SourceRead);
                                        }
                                    }
                                }
                                BuiltinTool::RunCommand => {
                                    if let Some(cmd) =
                                        arguments.get("command").and_then(Value::as_str)
                                    {
                                        if looks_like_verification_command(cmd) {
                                            self.memory.record_verified_check(cmd, ok);
                                        }
                                        if !ok {
                                            if let Some(active) = self.goal.as_mut() {
                                                let exit = output
                                                    .payload
                                                    .get("exit_code")
                                                    .and_then(Value::as_i64)
                                                    .map(|c| format!(" (exit {c})"))
                                                    .unwrap_or_default();
                                                active.record_failure_hint(format!(
                                                    "run_command `{}`{exit}",
                                                    cmd.trim()
                                                ));
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                            (output.payload, output.images)
                        }
                        Err(message) if message.starts_with("cancelled:") => {
                            return Err(Failure::cancelled());
                        }
                        Err(mut message) => {
                            if matches!(builtin, BuiltinTool::EditFile)
                                && message.contains("was not found")
                            {
                                if let Some(canon) = &resolved_edit_path {
                                    if self.nav_read_states.get(canon)
                                        == Some(&FileReadState::OutlineOnly)
                                    {
                                        message.push_str(" Note: you only viewed an outline of this file. Call read_file with a symbol or offset/limit to read the exact source lines before editing.");
                                    }
                                }
                            }
                            if let Some(active) = self.goal.as_mut() {
                                active.record_failure_hint(format!(
                                    "{}: {}",
                                    builtin.name(),
                                    message.trim()
                                ));
                            }
                            (json!({"error": message}), Vec::new())
                        }
                    }
                }
            }
            Host::Computer(ComputerTool::RequestAccess) => {
                let pending = pending_computer_access.expect("prepared and approved above");
                (self.computer.commit_access_request(pending), Vec::new())
            }
            Host::Computer(computer_tool) => self.computer.execute(
                *computer_tool,
                &arguments,
                selection.supports_vision(),
                cancel,
            ),
            Host::Screenshot => {
                let workspace = self.workspace_dir().ok();
                computer_control::execute_screenshot(
                    &arguments,
                    workspace.as_deref(),
                    selection.supports_vision(),
                )
            }
            Host::Foundry => {
                let workspace = self.workspace_dir().ok();
                let active = selection.all_active_foundry_sources(workspace.as_deref());
                match crate::foundry::execute_tool(&arguments, &active) {
                    Ok(payload) => (payload, Vec::new()),
                    Err(message) => (json!({"error": message}), Vec::new()),
                }
            }
            Host::WorkspaceSearch => (self.workspace_index.execute_search(&arguments), Vec::new()),
            Host::MemorySave => (self.memory.execute_save(&arguments), Vec::new()),
            Host::MemoryRecall => (self.memory.execute_recall(&arguments), Vec::new()),
            Host::TaskManage => {
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                (self.tasks.execute_manage(&arguments, max_bytes), Vec::new())
            }
            Host::ScratchScript => {
                let workspace = self.workspace_dir().map_err(|error| {
                    Failure::new("configuration", format!("Workspace unavailable: {error}."))
                })?;
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                match self
                    .scratch
                    .execute(&workspace, &arguments, max_bytes, cancel)
                {
                    Ok(payload) => (payload, Vec::new()),
                    Err(message) if message.starts_with("cancelled:") => {
                        return Err(Failure::cancelled());
                    }
                    Err(message) => (json!({"error": message}), Vec::new()),
                }
            }
            Host::TodoWrite => {
                if self.has_active_goal() {
                    (
                        json!({"error": "Goal Mode is active. Use `goal_update` for the goal checklist instead of `todo_write` (or run /goal stop first)."}),
                        Vec::new(),
                    )
                } else {
                    if self
                        .goal
                        .as_ref()
                        .is_some_and(|g| g.state.status == crate::goal::GoalStatus::Done)
                    {
                        self.goal = None;
                    }
                    (self.todo.execute(&arguments), Vec::new())
                }
            }
            Host::GoalUpdate => {
                let workspace = self.workspace_dir().map_err(|error| {
                    Failure::new("configuration", format!("Workspace unavailable: {error}."))
                })?;
                match self.goal.as_mut() {
                    Some(active) => {
                        match crate::goal::apply_update_tool(active, &workspace, &arguments, out) {
                            Ok((payload, _)) => (payload, Vec::new()),
                            Err(message) => (json!({"error": message}), Vec::new()),
                        }
                    }
                    None => (
                        json!({"error": "No active goal in this session."}),
                        Vec::new(),
                    ),
                }
            }
            Host::GoalFinish => {
                let workspace = self.workspace_dir().map_err(|error| {
                    Failure::new("configuration", format!("Workspace unavailable: {error}."))
                })?;
                match self.goal.as_mut() {
                    Some(active) => {
                        match crate::goal::apply_finish_tool(
                            active, &workspace, &arguments, cancel, out,
                        ) {
                            Ok((payload, _)) => (payload, Vec::new()),
                            Err(message) if message.contains("Cancelled") => {
                                return Err(Failure::cancelled());
                            }
                            Err(message) => (json!({"error": message}), Vec::new()),
                        }
                    }
                    None => (
                        json!({"error": "No active goal in this session."}),
                        Vec::new(),
                    ),
                }
            }
            Host::GoalRewind => match self.goal.as_mut() {
                Some(active) => match crate::goal::apply_rewind_tool(active, &arguments) {
                    Ok(payload) => (payload, Vec::new()),
                    Err(message) => (json!({"error": message}), Vec::new()),
                },
                None => (
                    json!({"error": "No active goal in this session."}),
                    Vec::new(),
                ),
            },
            Host::Adapter => (
                routing
                    .expect("routing availability checked")
                    .select(id, &arguments)
                    .map_err(|error| Failure::new("tool_arguments", error))?,
                Vec::new(),
            ),
            Host::Mcp(tool) => {
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                self.mcp
                    .call_in_mode(tool, arguments, max_bytes, self.mcp_read_only, cancel)
                    .map_err(|mcp::Cancelled| Failure::cancelled())?
            }
            Host::McpLoad => {
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                let server = arguments
                    .get("server")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let query = arguments.get("query").and_then(Value::as_str);
                match server {
                    Some(server) => {
                        if self.mcp.is_server_idle(server) {
                            let _ = out.status(&format!("Connecting to MCP server {server}"));
                        }
                        let payload = self
                            .mcp
                            .inspect_server(server, query, max_bytes, cancel)
                            .map_err(|mcp::Cancelled| Failure::cancelled())?;
                        (payload, Vec::new())
                    }
                    None => (
                        json!({"error": "Missing required string field \"server\"."}),
                        Vec::new(),
                    ),
                }
            }
            Host::McpCall => {
                let (remote, call_args) = resolved_mcp_call.expect("resolved above");
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                self.mcp
                    .call_in_mode(&remote, call_args, max_bytes, self.mcp_read_only, cancel)
                    .map_err(|mcp::Cancelled| Failure::cancelled())?
            }
        };
        if !images.is_empty() && !selection.supports_vision() {
            images.clear();
            match &tool.host {
                Host::Builtin(BuiltinTool::ReadFile) => {
                    result["note"] = json!(crate::images::VISION_DISABLED_TOOL_ERROR);
                }
                Host::Mcp(_) | Host::McpCall => {
                    if let Some(output) = result.get("output").and_then(Value::as_str) {
                        let note = "[Visual recognition is turned off for this profile; image saved to disk only.]";
                        let combined = if output.is_empty() {
                            note.to_owned()
                        } else {
                            format!("{output}\n{note}")
                        };
                        result["output"] = json!(combined);
                    }
                }
                _ => {}
            }
        }
        check_cancel(cancel)?;
        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        let hard_error = result.get("error").is_some();
        let (ok, summary) = summarize_tool_result(name, &result);
        let mut completed_fields = json!({
            "name": name,
            "ok": ok,
            "duration_ms": elapsed_ms,
        });
        if let Some(d) = &detail {
            completed_fields["detail"] = json!(d);
        }
        if let Some(s) = &summary {
            completed_fields["summary"] = json!(s);
        }
        if out.is_observed() {
            if let Some(output_text) = format_tool_output(name, &result) {
                completed_fields["output"] = json!(output_text);
            }
        }
        out.event("tool.completed", completed_fields)?;
        let raw_content = result.to_string();
        let content = if prebounded_json {
            raw_content
        } else if let Some(limit) = selection.profile.max_tool_output_bytes {
            coding_tools::truncate_output(&raw_content, limit).0
        } else {
            raw_content
        };
        Ok(ToolResult::with_images(id, content, images, ok, hard_error))
    }
}

fn clip_one_line(raw: &str, max_chars: usize) -> String {
    let first = raw
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    let cleaned: String = first
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let mut out = String::new();
    for (idx, ch) in cleaned.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

/// Single-line human target summary for tool call display.
fn summarize_tool_args(name: &str, args: &Value) -> Option<String> {
    let obj = args.as_object()?;
    let pick = |key: &str| {
        obj.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    let raw = match name {
        "read_file" | "edit_file" | "write_file" => {
            let path = pick("path")?;
            if let Some(sym) = pick("symbol") {
                format!("{path}#{sym}")
            } else if let (Some(off), Some(lim)) = (
                obj.get("offset").and_then(Value::as_u64),
                obj.get("limit").and_then(Value::as_u64),
            ) {
                format!("{path}:{off}..{}", off.saturating_add(lim))
            } else if let Some(off) = obj.get("offset").and_then(Value::as_u64) {
                format!("{path}:{off}+")
            } else {
                path.to_owned()
            }
        }
        "glob" | "glob_files" | "grep" | "grep_files" => {
            let pat = pick("pattern")?;
            match pick("path") {
                Some(p) => format!("{pat} in {p}"),
                None => pat.to_owned(),
            }
        }
        "run_command" => {
            let cmd = pick("command")?;
            if obj.get("background").and_then(Value::as_bool) == Some(true) {
                format!("[bg] {cmd}")
            } else {
                cmd.to_owned()
            }
        }
        crate::bg_tasks::TOOL_MANAGE => {
            let action = pick("action")?;
            match pick("task_id") {
                Some(id) => format!("{action} {id}"),
                None => action.to_owned(),
            }
        }
        "select_adapter" => pick("adapter")?.to_owned(),
        crate::foundry::TOOL_NAME => {
            let query = pick("query")?;
            match pick("index") {
                Some(idx) => format!("{query} in {idx}"),
                None => query.to_owned(),
            }
        }
        crate::workspace_index::TOOL_NAME => {
            let query = pick("query")?;
            match pick("path_prefix") {
                Some(prefix) => format!("{query} in {prefix}"),
                None => query.to_owned(),
            }
        }
        crate::memory::TOOL_SAVE => pick("key")?.to_owned(),
        crate::memory::TOOL_RECALL => match (pick("key"), pick("query")) {
            (Some(key), _) => key.to_owned(),
            (None, Some(query)) => format!("search: {query}"),
            (None, None) => "list".to_owned(),
        },
        crate::scratch::TOOL_NAME => match (pick("name"), pick("runtime")) {
            (Some(n), Some(rt)) => format!("{n} ({rt})"),
            (Some(n), None) => n.to_owned(),
            _ => return None,
        },
        crate::todo::TOOL_NAME => {
            let count = obj
                .get("items")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let noun = if count == 1 { "step" } else { "steps" };
            format!("{count} {noun}")
        }
        crate::goal::TOOL_UPDATE => pick("summary")?.to_owned(),
        crate::goal::TOOL_REWIND => pick("reason")?.to_owned(),
        crate::goal::TOOL_FINISH => {
            let status = pick("status").unwrap_or("done");
            match pick("summary") {
                Some(sum) => format!("{status}: {sum}"),
                None => status.to_owned(),
            }
        }
        mcp::LOAD_TOOL_NAME => {
            let server = pick("server")?;
            match pick("query") {
                Some(q) => format!("{server}: {q}"),
                None => server.to_owned(),
            }
        }
        mcp::CALL_TOOL_NAME => match (pick("server"), pick("tool")) {
            (Some(server), Some(tool)) => format!("{server}/{tool}"),
            (Some(server), None) => server.to_owned(),
            (None, Some(tool)) => tool.to_owned(),
            (None, None) => return None,
        },
        "computer_request_access" => {
            let apps = obj
                .get("apps")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .filter(|s| !s.is_empty())?;
            apps
        }
        computer_control::TOOL_SCREENSHOT => {
            if let Some(app) = pick("app") {
                app.to_owned()
            } else if obj.get("region").is_some() {
                "region".to_owned()
            } else if let Some(d) = obj.get("display").and_then(Value::as_u64) {
                format!("display {d}")
            } else {
                "screen".to_owned()
            }
        }
        "computer_list_apps" => pick("query").map(ToOwned::to_owned).unwrap_or_default(),
        "computer_get_app_state" | "computer_zoom" => pick("app")?.to_owned(),
        "computer_click" => {
            let app = pick("app")?;
            if let Some(idx) = obj.get("element_index").and_then(Value::as_u64) {
                format!("{app} [{idx}]")
            } else if let (Some(x), Some(y)) = (
                obj.get("x").and_then(Value::as_f64),
                obj.get("y").and_then(Value::as_f64),
            ) {
                format!("{app} ({x:.0}, {y:.0})")
            } else {
                app.to_owned()
            }
        }
        "computer_type_text" => format!("{} {:?}", pick("app")?, pick("text").unwrap_or("")),
        "computer_press_key" => format!("{} {}", pick("app")?, pick("key").unwrap_or("")),
        "computer_scroll" => format!("{} {}", pick("app")?, pick("direction").unwrap_or("")),
        "computer_drag" => pick("app")?.to_owned(),
        "computer_set_value" => {
            let app = pick("app")?;
            match obj.get("element_index").and_then(Value::as_u64) {
                Some(idx) => format!("{app} [{idx}]"),
                None => app.to_owned(),
            }
        }
        "computer_batch" => {
            let app = pick("app")?;
            let count = obj
                .get("steps")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let noun = if count == 1 { "step" } else { "steps" };
            format!("{app} ({count} {noun})")
        }
        "computer_perform_secondary_action" => {
            format!(
                "{} {}",
                pick("app")?,
                pick("secondary_action").unwrap_or("")
            )
        }
        _ => return None,
    };
    let clipped = clip_one_line(&raw, 72);
    (!clipped.is_empty()).then_some(clipped)
}

fn summarize_tool_result(name: &str, result: &Value) -> (bool, Option<String>) {
    if let Some(err) = result.get("error").and_then(Value::as_str) {
        return (false, Some(clip_one_line(err, 56)));
    }
    if name == crate::memory::TOOL_SAVE {
        let action = result
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("saved");
        if let Some(total) = result.get("total_entries").and_then(Value::as_u64) {
            return (true, Some(format!("{action} ({total} total)")));
        }
        return (true, Some(action.to_owned()));
    }
    if name == crate::memory::TOOL_RECALL {
        if let Some(found) = result.get("found").and_then(Value::as_bool) {
            return (
                true,
                Some(if found { "found" } else { "not found" }.to_owned()),
            );
        }
        if let Some(matches) = result.get("matches").and_then(Value::as_array) {
            let n = matches.len();
            let noun = if n == 1 { "match" } else { "matches" };
            return (true, Some(format!("{n} {noun}")));
        }
        if let Some(entries) = result.get("entries").and_then(Value::as_array) {
            let n = entries.len();
            let noun = if n == 1 { "entry" } else { "entries" };
            return (true, Some(format!("{n} {noun}")));
        }
    }
    if name == crate::goal::TOOL_UPDATE {
        if let (Some(done), Some(total)) = (
            result.get("done").and_then(Value::as_u64),
            result.get("total").and_then(Value::as_u64),
        ) {
            return (true, Some(format!("{done}/{total} done")));
        }
    }
    if name == crate::goal::TOOL_FINISH {
        let accepted = result
            .get("accepted")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if accepted {
            let st = result
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("done");
            return (true, Some(format!("accepted ({st})")));
        }
        let reason = result
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("rejected");
        return (false, Some(reason.replace('_', " ")));
    }
    if name == crate::bg_tasks::TOOL_MANAGE {
        if let Some(tasks) = result.get("tasks").and_then(Value::as_array) {
            let running = result
                .get("running_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            return (
                true,
                Some(format!("{running} running / {} total", tasks.len())),
            );
        }
        if let Some(stopped) = result.get("stopped_count").and_then(Value::as_u64) {
            return (true, Some(format!("stopped {stopped}")));
        }
        if let Some(status) = result.get("status").and_then(Value::as_str) {
            let id = result.get("task_id").and_then(Value::as_str).unwrap_or("");
            if id.is_empty() {
                return (true, Some(status.to_owned()));
            }
            return (true, Some(format!("{id} {status}")));
        }
    }
    if name == crate::todo::TOOL_NAME {
        if let (Some(done), Some(total)) = (
            result.get("done").and_then(Value::as_u64),
            result.get("total").and_then(Value::as_u64),
        ) {
            return (true, Some(format!("{done}/{total} done")));
        }
    }
    if name == crate::scratch::TOOL_NAME {
        if result.get("timed_out").and_then(Value::as_bool) == Some(true) {
            return (false, Some("timed out".to_owned()));
        }
        if let Some(code) = result.get("exit_code").and_then(Value::as_i64) {
            return (code == 0, Some(format!("exit {code}")));
        }
    }
    if name == "run_command" {
        if result.get("background").and_then(Value::as_bool) == Some(true) {
            let id = result
                .get("task_id")
                .and_then(Value::as_str)
                .unwrap_or("bg");
            let status = result
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("running");
            let running = result
                .get("running")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let exit_ok = running || result.get("exit_code").and_then(Value::as_i64) == Some(0);
            let url = result
                .get("urls")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(Value::as_str);
            let summary = match url {
                Some(u) => format!("{id} {status} · {u}"),
                None => format!("{id} {status}"),
            };
            return (exit_ok, Some(summary));
        }
        if result.get("timed_out").and_then(Value::as_bool) == Some(true) {
            let msg = if result
                .get("idle_after_test_summary")
                .and_then(Value::as_bool)
                == Some(true)
            {
                "timed out (idle after test summary)"
            } else {
                "timed out"
            };
            return (false, Some(msg.to_owned()));
        }
        if let Some(code) = result.get("exit_code").and_then(Value::as_i64) {
            return (code == 0, Some(format!("exit {code}")));
        }
    }
    if name == "read_file" {
        if result.get("kind").and_then(Value::as_str) == Some("outline") {
            let decls = result
                .get("declarations")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            return (true, Some(format!("outline · {decls} symbols")));
        }
        if result.get("kind").and_then(Value::as_str) == Some("ambiguous") {
            return (true, Some("ambiguous symbol".to_owned()));
        }
        if result.get("kind").and_then(Value::as_str) == Some("symbol_not_found") {
            return (false, Some("symbol not found".to_owned()));
        }
        if result.get("kind").and_then(Value::as_str) == Some("image") {
            let mime = result
                .get("mime_type")
                .and_then(Value::as_str)
                .unwrap_or("image");
            if let Some(bytes) = result.get("bytes").and_then(Value::as_u64) {
                let kb = bytes.div_ceil(1024);
                return (true, Some(format!("{mime} · {kb} KB")));
            }
            return (true, Some(mime.to_owned()));
        }
        if let Some(n) = result
            .get("returned_lines")
            .or_else(|| result.get("lines_returned"))
            .and_then(Value::as_u64)
        {
            return (true, Some(format!("{n} lines")));
        }
    }
    if matches!(name, "grep" | "grep_files") {
        if let Some(n) = result.get("matches").and_then(Value::as_u64) {
            return (true, Some(format!("{n} matches")));
        }
        if let Some(arr) = result.get("matches").and_then(Value::as_array) {
            return (true, Some(format!("{} matches", arr.len())));
        }
    }
    if matches!(name, "glob" | "glob_files") {
        if let Some(arr) = result.get("files").and_then(Value::as_array) {
            return (true, Some(format!("{} files", arr.len())));
        }
    }
    if name == crate::foundry::TOOL_NAME {
        if let Some(n) = result.get("count").and_then(Value::as_u64) {
            let noun = if n == 1 { "chunk" } else { "chunks" };
            return (true, Some(format!("{n} {noun}")));
        }
    }
    if name == crate::workspace_index::TOOL_NAME {
        if let Some(hits) = result.get("hits").and_then(Value::as_array) {
            let n = hits.len();
            let noun = if n == 1 { "hit" } else { "hits" };
            return (true, Some(format!("{n} {noun}")));
        }
    }
    if name == mcp::LOAD_TOOL_NAME {
        if let Some(arr) = result.get("tools").and_then(Value::as_array) {
            let shown = arr.len();
            if let Some(total) = result.get("tool_count").and_then(Value::as_u64) {
                let total = total as usize;
                if shown != total {
                    return (true, Some(format!("{shown} of {total} tools")));
                }
            }
            let noun = if shown == 1 { "tool" } else { "tools" };
            return (true, Some(format!("{shown} {noun}")));
        }
    }
    if name == computer_control::TOOL_SCREENSHOT {
        if let (Some(w), Some(h)) = (
            result.get("width").and_then(Value::as_u64),
            result.get("height").and_then(Value::as_u64),
        ) {
            if let Some(bytes) = result.get("bytes").and_then(Value::as_u64) {
                let kb = bytes.div_ceil(1024);
                return (true, Some(format!("{w}x{h} · {kb} KB")));
            }
            return (true, Some(format!("{w}x{h}")));
        }
    }
    if name == "computer_batch" {
        if let Some(batch) = result.get("batch").and_then(Value::as_object) {
            let done = batch.get("completed").and_then(Value::as_u64).unwrap_or(0);
            let total = batch.get("total").and_then(Value::as_u64).unwrap_or(0);
            let failed = batch.get("failed_step").is_some();
            let checkpoints = batch
                .get("checkpoints")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let shot = result
                .get("screenshot")
                .and_then(Value::as_object)
                .and_then(|s| Some((s.get("width")?.as_u64()?, s.get("height")?.as_u64()?)));
            let total_shots = checkpoints + usize::from(shot.is_some());
            let label = match (shot, total_shots) {
                (Some((w, h)), n) if n > 1 => format!("{done}/{total} steps · {n} shots ({w}x{h})"),
                (Some((w, h)), _) => format!("{done}/{total} steps · {w}x{h}"),
                (None, n) if n > 0 => format!("{done}/{total} steps · {n} shots"),
                _ => format!("{done}/{total} steps"),
            };
            return (!failed, Some(label));
        }
    }
    if name.starts_with("computer_") {
        if let Some(status) = result
            .get("outcome")
            .and_then(|o| o.get("status"))
            .and_then(Value::as_str)
        {
            return (true, Some(status.to_owned()));
        }
        if let Some(shot) = result.get("screenshot").and_then(Value::as_object) {
            if let (Some(w), Some(h)) = (
                shot.get("width").and_then(Value::as_u64),
                shot.get("height").and_then(Value::as_u64),
            ) {
                return (true, Some(format!("screenshot {w}x{h}")));
            }
        }
        if let Some(notes) = result.get("notes").and_then(Value::as_array) {
            if let Some(note) = notes
                .iter()
                .filter_map(Value::as_str)
                .find(|n| n.contains("Screenshot") || n.contains("Visual recognition"))
            {
                return (true, Some(clip_one_line(note, 56)));
            }
        }
        if let Some(arr) = result.get("apps").and_then(Value::as_array) {
            return (true, Some(format!("{} apps", arr.len())));
        }
        if let Some(arr) = result.get("granted").and_then(Value::as_array) {
            return (true, Some(format!("{} granted", arr.len())));
        }
        if let Some(ready) = result.get("ready").and_then(Value::as_bool) {
            return (
                true,
                Some(if ready { "ready" } else { "not ready" }.to_owned()),
            );
        }
    }
    (true, None)
}

fn parse_mcp_call_args(arguments: &Value) -> Result<(&str, &str, Value), Result<String, Failure>> {
    let server = arguments
        .get("server")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Ok("Missing required string field \"server\".".to_owned()))?;
    let tool = arguments
        .get("tool")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Ok("Missing required string field \"tool\".".to_owned()))?;
    let call_args = match arguments.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(value) if value.is_object() => value.clone(),
        Some(_) => {
            return Err(Ok(
                "Field \"arguments\" for mcp_call must be a JSON object.".to_owned(),
            ));
        }
    };
    Ok((server, tool, call_args))
}

const MAX_TOOL_DETAIL_BYTES: usize = 12 * 1024;

fn truncate_detail_text(raw: &str) -> String {
    let trimmed = raw.trim_end();
    if trimmed.len() <= MAX_TOOL_DETAIL_BYTES {
        return trimmed.to_owned();
    }
    let mut end = MAX_TOOL_DETAIL_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n… [truncated]", &trimmed[..end])
}

fn format_raw_call_arguments(call: &Value) -> Option<String> {
    if let Some(parsed) = arguments(call) {
        return format_tool_arguments(&parsed);
    }
    let raw = call["function"]["arguments"].as_str()?.trim();
    (!raw.is_empty()).then(|| truncate_detail_text(raw))
}

fn format_tool_arguments(args: &Value) -> Option<String> {
    if args.as_object().is_some_and(|obj| obj.is_empty()) {
        return None;
    }
    let pretty = serde_json::to_string_pretty(args).ok()?;
    let trimmed = pretty.trim();
    (!trimmed.is_empty()).then(|| truncate_detail_text(trimmed))
}

fn format_tool_output(name: &str, result: &Value) -> Option<String> {
    if let Some(err) = result.get("error").and_then(Value::as_str) {
        let trimmed = err.trim();
        return (!trimmed.is_empty()).then(|| truncate_detail_text(trimmed));
    }
    if name == "run_command" || name == crate::scratch::TOOL_NAME {
        let mut sections = Vec::new();
        if let Some(code) = result.get("exit_code").and_then(Value::as_i64) {
            sections.push(format!("exit_code: {code}"));
        }
        if result.get("timed_out").and_then(Value::as_bool) == Some(true) {
            sections.push("timed_out: true".to_owned());
        }
        if let Some(stdout) = result
            .get("stdout")
            .and_then(Value::as_str)
            .map(str::trim_end)
            .filter(|s| !s.is_empty())
        {
            sections.push(stdout.to_owned());
        }
        if let Some(stderr) = result
            .get("stderr")
            .and_then(Value::as_str)
            .map(str::trim_end)
            .filter(|s| !s.is_empty())
        {
            sections.push(format!("stderr:\n{stderr}"));
        }
        if !sections.is_empty() {
            return Some(truncate_detail_text(&sections.join("\n")));
        }
    }
    if name == "read_file" {
        if let Some(content) = result.get("content").and_then(Value::as_str) {
            let trimmed = content.trim_end();
            if !trimmed.is_empty() {
                return Some(truncate_detail_text(trimmed));
            }
        }
    }
    if matches!(name, "grep" | "grep_files") {
        if let Some(output) = result.get("output").and_then(Value::as_str) {
            let trimmed = output.trim_end();
            return Some(if trimmed.is_empty() {
                "(no matches)".to_owned()
            } else {
                truncate_detail_text(trimmed)
            });
        }
    }
    if matches!(name, "glob" | "glob_files") {
        if let Some(files) = result.get("files").and_then(Value::as_array) {
            let lines: Vec<_> = files.iter().filter_map(Value::as_str).collect();
            return Some(if lines.is_empty() {
                "(no matching files)".to_owned()
            } else {
                truncate_detail_text(&lines.join("\n"))
            });
        }
    }
    if name == crate::foundry::TOOL_NAME {
        if let Some(ctx) = result.get("context").and_then(Value::as_str) {
            let trimmed = ctx.trim_end();
            if !trimmed.is_empty() {
                return Some(truncate_detail_text(trimmed));
            }
        }
    }
    let pretty = serde_json::to_string_pretty(result).ok()?;
    let trimmed = pretty.trim();
    (!trimmed.is_empty()).then(|| truncate_detail_text(trimmed))
}

fn looks_like_verification_command(command: &str) -> bool {
    let lower = command.trim().to_ascii_lowercase();
    [
        "cargo test",
        "cargo check",
        "cargo clippy",
        "cargo build",
        "npm test",
        "npm run test",
        "npm run build",
        "npm run lint",
        "pnpm test",
        "pnpm build",
        "vitest",
        "jest",
        "pytest",
        "go test",
        "tsc",
        "eslint",
        "biome",
        "ruff",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_run_command_reports_timeouts_as_failed() {
        assert_eq!(
            summarize_tool_result(
                "run_command",
                &json!({"exit_code": null, "timed_out": true, "stdout": "", "stderr": ""})
            ),
            (false, Some("timed out".to_owned()))
        );
        assert_eq!(
            summarize_tool_result(
                "run_command",
                &json!({
                    "exit_code": null,
                    "timed_out": true,
                    "idle_after_test_summary": true,
                    "stdout": "  12 passing (1s)\n",
                    "stderr": ""
                })
            ),
            (
                false,
                Some("timed out (idle after test summary)".to_owned())
            )
        );
        assert_eq!(
            summarize_tool_result(
                "run_command",
                &json!({"exit_code": 0, "timed_out": false, "stdout": "ok", "stderr": ""})
            ),
            (true, Some("exit 0".to_owned()))
        );
    }
}
