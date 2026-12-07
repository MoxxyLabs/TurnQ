//! Per-chat agent task checklist (`todo_write` tool + `/plan` command + live TUI dock).
//!
//! Lets the model break down multi-step work into a visible checklist outside Goal Mode
//! and update step statuses as it progresses. Persisted per session so `/resume` keeps
//! the checklist intact, and injected into compaction summaries while steps remain open.

use crate::session_store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

pub const TOOL_NAME: &str = "todo_write";
pub const COMPACTION_HEADER: &str =
    "Active task checklist (update with `todo_write` as you progress):";

const SCHEMA_VERSION: u32 = 1;
const MAX_ITEMS: usize = 32;
const MAX_TITLE_CHARS: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Done,
}

impl TodoStatus {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pending" | "todo" | "open" | "not_started" => Some(Self::Pending),
            "in_progress" | "in-progress" | "active" | "working" | "doing" => {
                Some(Self::InProgress)
            }
            "done" | "completed" | "complete" | "finished" => Some(Self::Done),
            _ => None,
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::Pending => "[ ]",
            Self::InProgress => "[~]",
            Self::Done => "[x]",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Done => "done",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub id: String,
    pub title: String,
    pub status: TodoStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedTodo {
    version: u32,
    session_id: String,
    items: Vec<TodoItem>,
}

#[derive(Debug, Default)]
struct TodoState {
    session_id: Option<String>,
    items: Vec<TodoItem>,
}

#[derive(Debug, Default)]
pub struct TodoStore {
    state: Mutex<TodoState>,
}

impl TodoStore {
    pub fn bind_session(&self, session_id: String) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.session_id = Some(session_id);
    }

    pub fn load_for_session(&self, session_id: String) -> usize {
        let loaded = load(&session_id).unwrap_or_default();
        let count = loaded.len();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.session_id = Some(session_id);
        state.items = loaded;
        count
    }

    pub fn clear(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.items.clear();
        if let Some(id) = &state.session_id {
            delete(id);
        }
    }

    pub fn items(&self) -> Vec<TodoItem> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .items
            .clone()
    }

    pub fn counts(&self) -> (usize, usize) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let done = state
            .items
            .iter()
            .filter(|i| i.status == TodoStatus::Done)
            .count();
        (done, state.items.len())
    }

    pub fn execute(&self, args: &Value) -> Value {
        let Some(raw_items) = args.get("items").and_then(Value::as_array) else {
            return json!({"error": "todo_write requires an `items` array of {id, title, status}."});
        };
        if raw_items.len() > MAX_ITEMS {
            return json!({"error": format!("Too many checklist items (max {MAX_ITEMS}).")});
        }

        let mut parsed = Vec::with_capacity(raw_items.len());
        for (idx, item) in raw_items.iter().enumerate() {
            let title = item
                .get("title")
                .or_else(|| item.get("content"))
                .or_else(|| item.get("text"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(title) = title else {
                return json!({"error": format!("Item {} is missing a non-empty `title`.", idx + 1)});
            };
            let id = item
                .get("id")
                .and_then(|v| {
                    v.as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .or_else(|| v.as_u64().map(|n| n.to_string()))
                })
                .unwrap_or_else(|| (idx + 1).to_string());
            let status_raw = item
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("pending");
            let Some(status) = TodoStatus::parse(status_raw) else {
                return json!({
                    "error": format!("Invalid status {status_raw:?} on item {id:?}. Use \"pending\", \"in_progress\", or \"done\".")
                });
            };
            parsed.push(TodoItem {
                id,
                title: clip_chars(title, MAX_TITLE_CHARS),
                status,
            });
        }

        let done = parsed
            .iter()
            .filter(|i| i.status == TodoStatus::Done)
            .count();
        let total = parsed.len();
        let remaining = total.saturating_sub(done);

        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.items = parsed.clone();
            if let Some(id) = &state.session_id {
                if state.items.is_empty() {
                    delete(id);
                } else if let Err(err) = save(id, &state.items) {
                    crate::logging::warn("todo", &format!("failed to persist todo list: {err}"));
                }
            }
        }

        json!({
            "ok": true,
            "done": done,
            "total": total,
            "remaining": remaining,
            "items": parsed.iter().map(|i| json!({
                "id": i.id,
                "title": i.title,
                "status": i.status.label(),
            })).collect::<Vec<_>>(),
        })
    }

    pub fn compaction_index(&self) -> Option<String> {
        let items = self.items();
        if items.is_empty() || items.iter().all(|i| i.status == TodoStatus::Done) {
            return None;
        }
        let mut lines = vec![COMPACTION_HEADER.to_owned()];
        for item in &items {
            lines.push(format!(
                "- {} [{}] {}",
                item.status.icon(),
                item.id,
                item.title
            ));
        }
        Some(lines.join("\n"))
    }

    pub fn status_line(&self) -> Option<String> {
        let (done, total) = self.counts();
        if total == 0 {
            return None;
        }
        Some(format!("{done}/{total} done (/tasks to view)"))
    }

    pub fn format_summary(&self) -> String {
        let items = self.items();
        if items.is_empty() {
            return "No active tasks in this chat.\nFor multi-step work, the model can create and track tasks with `todo_write`."
                .to_owned();
        }
        let done = items
            .iter()
            .filter(|i| i.status == TodoStatus::Done)
            .count();
        let mut out = format!("Tasks ({done}/{} done):", items.len());
        for item in &items {
            out.push_str(&format!("\n  {} {}", item.status.icon(), item.title));
        }
        out.push_str("\n\nUse /tasks clear to dismiss this list.");
        out
    }
}

pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Plan and track steps for complex multi-step tasks; update statuses as you work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "done"]}
                            },
                            "required": ["id", "title", "status"]
                        }
                    }
                },
                "required": ["items"]
            }
        }
    })
}

fn todo_path(session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || !session_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return None;
    }
    session_store::sessions_dir().map(|dir| dir.join(format!("{session_id}.todo.json")))
}

pub fn load(session_id: &str) -> Option<Vec<TodoItem>> {
    let path = todo_path(session_id)?;
    let raw = fs::read_to_string(path).ok()?;
    let parsed: PersistedTodo = serde_json::from_str(&raw).ok()?;
    Some(parsed.items)
}

pub fn delete(session_id: &str) {
    if let Some(path) = todo_path(session_id) {
        let _ = fs::remove_file(path);
    }
}

fn save(session_id: &str, items: &[TodoItem]) -> Result<(), String> {
    let Some(target) = todo_path(session_id) else {
        return Err("Could not resolve ~/.turnq/sessions.".to_owned());
    };
    let Some(dir) = target.parent() else {
        return Err("Invalid todo path.".to_owned());
    };
    fs::create_dir_all(dir)
        .map_err(|e| format!("Cannot create session directory {}: {e}.", dir.display()))?;
    let payload = PersistedTodo {
        version: SCHEMA_VERSION,
        session_id: session_id.to_owned(),
        items: items.to_vec(),
    };
    let mut bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| format!("Cannot serialize todo list: {e}."))?;
    bytes.push(b'\n');

    let mut rand = [0u8; 4];
    let _ = getrandom::fill(&mut rand);
    let tmp = dir.join(format!(
        ".todo-{session_id}-{:08x}.tmp",
        u32::from_ne_bytes(rand)
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}.", tmp.display()))?;
    file.write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}.", tmp.display()))?;
    drop(file);
    #[cfg(windows)]
    if target.exists() {
        let _ = fs::remove_file(&target);
    }
    fs::rename(&tmp, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot save {}: {e}.", target.display())
    })
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    let single: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = head.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", trimmed.trim_end())
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_updates_compacts_and_clears_todo_list() {
        let store = TodoStore::default();
        assert_eq!(store.counts(), (0, 0));
        assert!(store.compaction_index().is_none());

        let res = store.execute(&json!({
            "items": [
                {"id": "1", "title": "Inspect parser", "status": "done"},
                {"id": "2", "title": "Implement feature", "status": "in_progress"},
                {"id": "3", "title": "Add unit tests", "status": "pending"}
            ]
        }));
        assert_eq!(res["ok"], json!(true));
        assert_eq!(res["done"], json!(1));
        assert_eq!(res["total"], json!(3));
        assert_eq!(res["remaining"], json!(2));

        let idx = store.compaction_index().expect("open checklist compacts");
        assert!(idx.contains("[x] [1] Inspect parser"));
        assert!(idx.contains("[~] [2] Implement feature"));
        assert!(idx.contains("[ ] [3] Add unit tests"));

        // Completing all items drops it from compaction_index.
        let done_res = store.execute(&json!({
            "items": [
                {"id": "1", "title": "Inspect parser", "status": "done"},
                {"id": "2", "title": "Implement feature", "status": "done"},
                {"id": "3", "title": "Add unit tests", "status": "done"}
            ]
        }));
        assert_eq!(done_res["remaining"], json!(0));
        assert!(store.compaction_index().is_none());

        store.clear();
        assert_eq!(store.counts(), (0, 0));
    }
}
