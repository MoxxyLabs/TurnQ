//! Session-scoped task lists with a replaceable, stateless transition plugin.
use crate::config::Profile;
use crate::plugins::{self, Plugin};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const PLUGIN_ID: &str = "turnq/tasklist";
pub(crate) const TOOL_NAME: &str = "tasklist";
pub(crate) const HELP: &str = "Use /tasks to view progress, add TITLE, start|done|reopen ID [ID…], set ID STATUS, rename ID TITLE, remove ID, summary TEXT, or clear.";
const MAX_TASKS: usize = 64;
const MAX_TITLE: usize = 512;
const MAX_SUMMARY: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Status {
    #[default]
    Pending,
    InProgress,
    Done,
}

impl Status {
    pub(crate) fn marker(self) -> &'static str {
        match self {
            Self::Pending => "[ ]",
            Self::InProgress => "[~]",
            Self::Done => "[x]",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Task {
    pub(crate) id: u64,
    pub(crate) title: String,
    pub(crate) status: Status,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct State {
    pub(crate) next_id: u64,
    pub(crate) tasks: Vec<Task>,
    pub(crate) summary: Option<String>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            next_id: 1,
            tasks: Vec::new(),
            summary: None,
        }
    }
}

fn valid_title(title: &str) -> bool {
    !title.trim().is_empty() && title.len() <= MAX_TITLE && !title.chars().any(char::is_control)
}
fn valid_summary(text: &str) -> bool {
    !text.trim().is_empty()
        && text.len() <= MAX_SUMMARY
        && !text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
}

impl State {
    pub(crate) fn validate(&self) -> Result<(), String> {
        let mut ids = BTreeSet::new();
        if self.tasks.len() > MAX_TASKS
            || self.next_id == 0
            || self.tasks.iter().any(|t| {
                t.id == 0 || t.id >= self.next_id || !ids.insert(t.id) || !valid_title(&t.title)
            })
            || self.summary.as_deref().is_some_and(|s| !valid_summary(s))
        {
            return Err(
                "Invalid task list: check IDs, titles, summary and the 64-task limit.".into(),
            );
        }
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub(crate) fn is_active(&self) -> bool {
        self.tasks.iter().any(|task| task.status != Status::Done)
    }

    pub(crate) fn completion_notice(&self) -> Option<String> {
        if self.is_empty() || self.is_active() {
            return None;
        }
        let count = self.tasks.len();
        let mut notice = format!("Tasks · {count}/{count} done");
        if let Some(summary) = &self.summary {
            notice.push('\n');
            notice.push_str(summary);
        }
        Some(notice)
    }

    pub(crate) fn progress(&self) -> (usize, usize) {
        (
            self.tasks
                .iter()
                .filter(|t| t.status == Status::Done)
                .count(),
            self.tasks.len(),
        )
    }
}

pub(crate) fn render(state: &State) -> String {
    let (done, total) = state.progress();
    let mut lines = vec![format!("Tasks · {done}/{total} done")];
    lines.extend(
        state
            .tasks
            .iter()
            .map(|t| format!("{} {}. {}", t.status.marker(), t.id, t.title)),
    );
    if let Some(summary) = &state.summary {
        lines.push(format!("Summary: {summary}"));
    }
    lines.join("\n")
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Update {
    List,
    Create {
        tasks: Vec<String>,
    },
    Add {
        tasks: Vec<String>,
    },
    Set {
        id: Option<u64>,
        ids: Option<Vec<u64>>,
        status: Status,
    },
    Rename {
        id: u64,
        title: String,
    },
    Remove {
        id: u64,
    },
    Clear,
    Summary {
        text: String,
    },
}

impl Update {
    fn parse(value: &Value) -> Result<Self, String> {
        if matches!(value["op"].as_str(), Some("list" | "clear"))
            && value.as_object().is_some_and(|o| o.len() != 1)
        {
            return Err("List and clear take no other fields.".into());
        }
        serde_json::from_value(value.clone())
            .map_err(|_| format!("Invalid task list update. {HELP}"))
    }

    fn validate(&self, state: &State) -> Result<(), String> {
        let existing = |id: u64| {
            if state.tasks.iter().any(|t| t.id == id) {
                Ok(())
            } else {
                Err(format!("Unknown task ID {id}."))
            }
        };
        match self {
            Self::Create { .. } if !state.is_empty() => {
                Err("A task list already exists. Add tasks or clear it first.".into())
            }
            Self::Create { tasks } | Self::Add { tasks } => {
                if tasks.is_empty()
                    || tasks.len() > MAX_TASKS - state.tasks.len()
                    || tasks.iter().any(|t| !valid_title(t))
                {
                    return Err("Add nonempty, single-line titles up to 512 bytes, with at most 64 tasks in the list.".into());
                }
                state
                    .next_id
                    .checked_add(tasks.len() as u64)
                    .ok_or("Task ID limit reached.")?;
                Ok(())
            }
            Self::Set { id, ids, .. } => {
                let targets = target_ids(id, ids)?;
                let mut unique = BTreeSet::new();
                for &id in targets {
                    existing(id)?;
                    if !unique.insert(id) {
                        return Err("Specify each task ID once.".into());
                    }
                }
                Ok(())
            }
            Self::Rename { id, title } => {
                existing(*id)?;
                if valid_title(title) {
                    Ok(())
                } else {
                    Err("A task title must be a nonempty single line of up to 512 bytes.".into())
                }
            }
            Self::Remove { id } => existing(*id),
            Self::Summary { text } if !valid_summary(text) => {
                Err("Use a nonempty summary of up to 2048 bytes.".into())
            }
            _ => Ok(()),
        }
    }

    fn transition(self, mut state: State) -> Result<State, String> {
        state.validate()?;
        self.validate(&state)?;
        match self {
            Self::List => {}
            Self::Create { tasks } | Self::Add { tasks } => {
                for title in tasks {
                    state.tasks.push(Task {
                        id: state.next_id,
                        title,
                        status: Status::Pending,
                    });
                    state.next_id += 1;
                }
            }
            Self::Set { id, ids, status } => {
                let targets = target_ids(&id, &ids)?;
                for task in &mut state.tasks {
                    if targets.contains(&task.id) {
                        task.status = status;
                    }
                }
            }
            Self::Rename { id, title } => {
                state
                    .tasks
                    .iter_mut()
                    .find(|t| t.id == id)
                    .expect("validated task ID")
                    .title = title;
            }
            Self::Remove { id } => state.tasks.retain(|t| t.id != id),
            Self::Clear => {
                state.tasks.clear();
                state.summary = None;
            }
            Self::Summary { text } => state.summary = Some(text),
        }
        Ok(state)
    }
}

fn target_ids<'a>(id: &'a Option<u64>, ids: &'a Option<Vec<u64>>) -> Result<&'a [u64], String> {
    match (id, ids) {
        (Some(id), None) => Ok(std::slice::from_ref(id)),
        (None, Some(ids)) if !ids.is_empty() && ids.len() <= MAX_TASKS => Ok(ids),
        _ => Err("Specify either one id or a nonempty ids array.".into()),
    }
}

pub(crate) fn definition() -> Value {
    json!({"type":"function","function":{
        "name":TOOL_NAME,
        "description":"Maintain the shared task list. Create the whole plan with one call, update real progress by stable ID, and summarize the result when finished.",
        "parameters":{"type":"object","properties":{
            "op":{"type":"string","enum":["list","create","add","set","rename","remove","clear","summary"]},
            "tasks":{"type":"array","items":{"type":"string"},"description":"One or more task titles for create/add."},
            "id":{"type":"integer","description":"Task ID for set, rename or remove."},
            "ids":{"type":"array","items":{"type":"integer"},"description":"Use instead of id to set several tasks atomically."},
            "title":{"type":"string","description":"New title for rename."},
            "status":{"type":"string","enum":["pending","in_progress","done"]},
            "text":{"type":"string","description":"Outcome for summary."}
        },"required":["op"],"additionalProperties":false}
    }})
}

pub(crate) fn parse_slash(arguments: &str) -> Result<Value, String> {
    let split = |text: &str| text.find(char::is_whitespace).unwrap_or(text.len());
    let text = arguments.trim();
    let (op, tail) = text.split_at(split(text));
    let tail = tail.trim_start();
    let (id, rest) = tail.split_at(split(tail));
    let rest = rest.trim_start();
    let parse_id = |s: &str| {
        s.parse::<u64>()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| "Use a numeric task ID from /tasks.".to_owned())
    };
    let value = match op {
        "" | "list" if tail.is_empty() => json!({"op":"list"}),
        "clear" if tail.is_empty() => json!({"op":"clear"}),
        "add" | "create" if !tail.is_empty() => json!({"op":op,"tasks":[tail]}),
        "set" => json!({"op":"set","id":parse_id(id)?,"status":rest}),
        "start" | "done" | "reopen" => {
            let ids = tail
                .split_whitespace()
                .map(parse_id)
                .collect::<Result<Vec<_>, _>>()?;
            if ids.is_empty() {
                return Err(HELP.into());
            }
            let status = match op {
                "start" => Status::InProgress,
                "done" => Status::Done,
                _ => Status::Pending,
            };
            json!({"op":"set","ids":ids,"status":status})
        }
        "remove" if rest.is_empty() => json!({"op":"remove","id":parse_id(id)?}),
        "rename" if !rest.is_empty() => json!({"op":"rename","id":parse_id(id)?,"title":rest}),
        "summary" if !tail.is_empty() => json!({"op":"summary","text":tail}),
        _ => return Err(HELP.into()),
    };
    Update::parse(&value)?;
    Ok(value)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    state: State,
}

pub(crate) fn apply(
    profile: &Profile,
    state: &State,
    args: Value,
    cancel: &AtomicBool,
) -> Result<State, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled: task list update cancelled".into());
    }
    let update = Update::parse(&args)?;
    let listing = matches!(update, Update::List);
    let summary_requested = matches!(update, Update::Clear | Update::Summary { .. });
    let expected = update.transition(state.clone())?;
    if listing {
        return Ok(expected);
    }
    let plugin = match &profile.tasklist_plugin {
        Some(path) => Plugin::load_for_kind(path, "extension")?,
        None => Plugin::bundled_extension(PLUGIN_ID, "--stdio-tasklist")?,
    };
    let reply = plugin.rpc(
        "tasks/apply",
        json!({"state":state,"update":args}),
        Some(cancel),
    )?;
    let reply: Reply = serde_json::from_value(reply)
        .map_err(|_| "Invalid tasks/apply result; expected an object containing state.")?;
    verify_result(reply.state, &expected, summary_requested)
}

fn verify_result(next: State, expected: &State, summary_requested: bool) -> Result<State, String> {
    next.validate()?;
    // The extension can order rows and generate progress summaries. IDs remain
    // stable, including across clears. Check each requested edit by identity.
    if next.next_id != expected.next_id
        || next.tasks.len() != expected.tasks.len()
        || !expected.tasks.iter().all(|t| next.tasks.contains(t))
        || (summary_requested && next.summary != expected.summary)
    {
        return Err(
            "The task list plugin returned changes inconsistent with the requested update.".into(),
        );
    }
    Ok(next)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    state: State,
    update: Value,
}

pub(crate) fn stdio() -> Result<(), String> {
    plugins::serve_extension(PLUGIN_ID, |method, params| {
        if method != "tasks/apply" {
            return Err((-32601, "Unknown method".into()));
        }
        let request: Request = serde_json::from_value(params.clone())
            .map_err(|_| (-32602, "Invalid task list request".into()))?;
        let state = Update::parse(&request.update)
            .and_then(|u| u.transition(request.state))
            .map_err(|e| (-32602, e))?;
        Ok(json!({"state":state}))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn change(state: &State, args: Value) -> Result<State, String> {
        Update::parse(&args)?.transition(state.clone())
    }

    #[test]
    fn stable_ids_survive_removal_clear_and_batch_updates() {
        let state = change(
            &State::default(),
            json!({"op":"create","tasks":["Draft","Review","Ship"]}),
        )
        .unwrap();
        assert_eq!(state.progress(), (0, 3));
        assert!(change(&state, json!({"op":"set","ids":[1,99],"status":"done"})).is_err());
        let state = change(&state, parse_slash("done 1 3").unwrap()).unwrap();
        assert_eq!(state.progress(), (2, 3));
        let state = change(&state, parse_slash("remove 1").unwrap()).unwrap();
        let state = change(&state, parse_slash("rename 2 Peer review").unwrap()).unwrap();
        assert_eq!(state.tasks[0].id, 2);
        let state = change(&state, parse_slash("summary Reviewed the draft.").unwrap()).unwrap();
        assert!(render(&state).contains("Reviewed the draft."));
        let state = change(&state, parse_slash("clear").unwrap()).unwrap();
        assert!(state.summary.is_none());
        let state = change(&state, parse_slash("add Follow-up").unwrap()).unwrap();
        assert_eq!(state.tasks[0].id, 4);
    }

    #[test]
    fn replacement_can_supply_summary_and_order_but_not_reassign_rows() {
        let expected =
            change(&State::default(), json!({"op":"add","tasks":["One","Two"]})).unwrap();
        let mut result = expected.clone();
        result.tasks.reverse();
        result.summary = Some("Ready for review.".into());
        assert!(verify_result(result.clone(), &expected, false).is_ok());
        result.tasks[0].id = 1;
        assert!(verify_result(result, &expected, false).is_err());
        let mut changed = expected.clone();
        changed.tasks[0].title = "Something else".into();
        assert!(verify_result(changed, &expected, false).is_err());
        assert!(change(&expected, json!({"op":"clear","tasks":[]})).is_err());
    }
}
