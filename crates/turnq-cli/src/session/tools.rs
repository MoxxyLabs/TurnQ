//! Tools the model may call: workspace coding tools, LoRA adapter selection and MCP servers.
use super::{check_cancel, Failure, Selection, Session};
use crate::coding_tools::{self, BuiltinTool};
use crate::config::Profile;
use crate::events::{Decision, TurnOutput};
use crate::mcp::{self, Mcp};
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
    Adapter,
    Mcp(mcp::Tool),
}

pub(super) struct ToolResult {
    pub(super) message: Value,
    pub(super) ok: bool,
    pub(super) hard_error: bool,
}

impl ToolResult {
    fn new(id: &str, content: String, ok: bool, hard_error: bool) -> Self {
        Self {
            message: json!({"role": "tool", "tool_call_id": id, "content": content}),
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
pub(crate) fn discover(
    profile: &Profile,
    servers: &Mcp,
    wait: Option<&AtomicBool>,
) -> Result<BTreeMap<String, RegisteredTool>, Failure> {
    let mut tools = BTreeMap::new();
    if profile.coding_tools {
        for tool in BuiltinTool::ALL {
            tools.insert(
                tool.name().to_owned(),
                RegisteredTool {
                    definition: tool.definition(),
                    host: Host::Builtin(*tool),
                },
            );
        }
    }
    if let Some(routing) = profile
        .lora_routing
        .as_ref()
        .filter(|routing| (profile.tools || profile.coding_tools) && routing.model_select)
    {
        tools.insert(
            routing::TOOL_NAME.into(),
            RegisteredTool {
                definition: routing.tool_definition(&profile.adapters),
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
    Ok(tools)
}

impl Session {
    /// Names of the tools this profile offers to the model now.
    pub(crate) fn tool_names(&self, profile: &Profile) -> Vec<String> {
        discover(profile, &self.mcp, None)
            .map(|tools| tools.into_keys().collect())
            .unwrap_or_default()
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
        routing: Option<&mut routing::Turn<'_>>,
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
            out.event("tool.started", json!({"name": name}))?;
            out.event(
                "tool.completed",
                json!({"name": name, "ok": false, "summary": "unknown tool"}),
            )?;
            return Ok(ToolResult::new(
                id,
                json!({"error": format!("Unknown tool {name:?}. Available tools: {}.", known.join(", "))})
                    .to_string(),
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
            out.event("tool.started", json!({"name": name}))?;
            out.event(
                "tool.completed",
                json!({"name": name, "ok": false, "summary": summary}),
            )?;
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
        if let Some(request) = match &tool.host {
            Host::Mcp(remote) => self.mcp.approval(remote, &arguments),
            _ => None,
        } {
            let decision = out.approve(&request)?;
            check_cancel(cancel)?;
            let refusal = match decision {
                Decision::Allow => None,
                Decision::AllowForChat => {
                    if let Host::Mcp(remote) = &tool.host {
                        self.mcp.approve_for_chat(remote);
                    }
                    None
                }
                Decision::AllowServer => {
                    if let Host::Mcp(remote) = &tool.host {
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
        out.event("tool.started", started_fields)?;
        let started_at = std::time::Instant::now();
        let result = match &tool.host {
            Host::Builtin(builtin) => {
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
            Host::Adapter => routing
                .expect("routing availability checked")
                .select(id, &arguments)
                .map_err(|error| Failure::new("tool_arguments", error))?,
            Host::Mcp(tool) => {
                let max_bytes = selection
                    .profile
                    .max_tool_output_bytes
                    .unwrap_or(coding_tools::DEFAULT_MAX_OUTPUT_BYTES);
                self.mcp
                    .call(tool, arguments, max_bytes, cancel)
                    .map_err(|mcp::Cancelled| Failure::cancelled())?
            }
        };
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
        out.event("tool.completed", completed_fields)?;
        let raw_content = result.to_string();
        let content = if let Some(limit) = selection.profile.max_tool_output_bytes {
            coding_tools::truncate_output(&raw_content, limit).0
        } else {
            raw_content
        };
        Ok(ToolResult::new(id, content, ok, hard_error))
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
            if let (Some(off), Some(lim)) = (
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
        "glob" | "grep" => {
            let pat = pick("pattern")?;
            match pick("path") {
                Some(p) => format!("{pat} in {p}"),
                None => pat.to_owned(),
            }
        }
        "run_command" => pick("command")?.to_owned(),
        "select_adapter" => pick("adapter")?.to_owned(),
        _ => return None,
    };
    let clipped = clip_one_line(&raw, 72);
    (!clipped.is_empty()).then_some(clipped)
}

fn summarize_tool_result(name: &str, result: &Value) -> (bool, Option<String>) {
    if let Some(err) = result.get("error").and_then(Value::as_str) {
        return (false, Some(clip_one_line(err, 56)));
    }
    if name == "run_command" {
        if let Some(code) = result.get("exit_code").and_then(Value::as_i64) {
            return (code == 0, Some(format!("exit {code}")));
        }
    }
    if name == "read_file" {
        if let Some(n) = result.get("lines_returned").and_then(Value::as_u64) {
            return (true, Some(format!("{n} lines")));
        }
    }
    if name == "grep" {
        if let Some(arr) = result.get("matches").and_then(Value::as_array) {
            return (true, Some(format!("{} matches", arr.len())));
        }
    }
    if name == "glob" {
        if let Some(arr) = result.get("files").and_then(Value::as_array) {
            return (true, Some(format!("{} files", arr.len())));
        }
    }
    (true, None)
}
