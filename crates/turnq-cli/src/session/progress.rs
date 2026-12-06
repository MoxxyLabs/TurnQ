//! Whether a coding turn still moves forward, and what to ask of a model that stopped.
//!
//! A tool call is progress when the turn has not made the same call since files or
//! commands last changed anything. Reading a file again that nothing has touched since
//! is not. A reply may write `STALL_BYTES` of visible text past the last progress;
//! after that the stream stops as a loop and the turn resumes once with a next step.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Visible text a coding turn may write without progress, about 3,000 tokens.
/// Passing benchmark runs stayed under 3.5 KB; the looping KERN run wrote 33 KB.
pub(super) const STALL_BYTES: usize = 12 * 1024;
const LISTED_PATHS: usize = 8;

pub(super) struct Progress {
    /// Calls made since the last call that could change files.
    seen: BTreeSet<String>,
    stall_left: usize,
    /// A resume is used up until the turn makes progress again.
    resume_used: bool,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            seen: BTreeSet::new(),
            stall_left: STALL_BYTES,
            resume_used: false,
        }
    }
}

impl Progress {
    /// Visible text the next reply may write before it counts as stalled.
    pub(super) fn stall_bytes(&self) -> usize {
        self.stall_left
    }

    /// The model wrote this much visible text in a reply that ended normally.
    pub(super) fn wrote(&mut self, bytes: usize) {
        self.stall_left = self.stall_left.saturating_sub(bytes);
    }

    /// Record a call the turn ran. True when it moved the turn forward.
    pub(super) fn called(&mut self, call: &Value) -> bool {
        let name = call["function"]["name"].as_str().unwrap_or_default();
        let arguments = call["function"]["arguments"]
            .as_str()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .map_or_else(String::new, |arguments| arguments.to_string());
        let signature = format!("{name}\u{0}{arguments}");
        let new = !self.seen.contains(&signature);
        if changes_files(name) {
            self.seen.clear();
        }
        self.seen.insert(signature);
        if new {
            self.stall_left = STALL_BYTES;
            self.resume_used = false;
        }
        new
    }

    /// Whether a stall now may be resumed: not when the last resume has not
    /// led to any progress yet.
    pub(super) fn can_resume(&self) -> bool {
        !self.resume_used
    }

    /// A resume gives the model a fresh allowance.
    pub(super) fn resume(&mut self) {
        self.stall_left = STALL_BYTES;
        self.resume_used = true;
    }
}

fn changes_files(tool: &str) -> bool {
    matches!(tool, "edit_file" | "write_file" | "run_command")
}

/// What the turn has done so far, read from its messages.
#[derive(Default)]
struct Done {
    read: Vec<String>,
    changed: Vec<String>,
    /// Whether a command ran after the last change.
    checked: bool,
}

impl Done {
    fn of(current: &[Value]) -> Self {
        let results: BTreeMap<&str, &str> = current
            .iter()
            .filter_map(|message| {
                Some((
                    message["tool_call_id"].as_str()?,
                    message["content"].as_str()?,
                ))
            })
            .collect();
        let mut done = Self::default();
        let calls = current
            .iter()
            .filter_map(|message| message["tool_calls"].as_array())
            .flatten();
        for call in calls {
            let failed = call["id"]
                .as_str()
                .and_then(|id| results.get(id))
                .is_none_or(|content| content.starts_with("{\"error\""));
            if failed {
                continue;
            }
            let arguments: Value = call["function"]["arguments"]
                .as_str()
                .and_then(|raw| serde_json::from_str(raw).ok())
                .unwrap_or_default();
            let path = arguments["path"].as_str().map(str::to_owned);
            match call["function"]["name"].as_str().unwrap_or_default() {
                "read_file" => push_unique(&mut done.read, path),
                "edit_file" | "write_file" => {
                    push_unique(&mut done.changed, path);
                    done.checked = false;
                }
                "run_command" => done.checked = !done.changed.is_empty(),
                _ => {}
            }
        }
        done
    }
}

fn push_unique(list: &mut Vec<String>, path: Option<String>) {
    if let Some(path) = path.filter(|path| !list.contains(path)) {
        list.push(path);
    }
}

fn listed(paths: &[String]) -> String {
    let mut text = paths
        .iter()
        .take(LISTED_PATHS)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    if paths.len() > LISTED_PATHS {
        text.push_str(&format!(" and {} more", paths.len() - LISTED_PATHS));
    }
    text
}

/// The message that resumes a coding turn after a stall: one concrete next step,
/// built from what the turn has already done so the model does not redo it.
pub(super) fn next_step(current: &[Value]) -> String {
    let done = Done::of(current);
    let mut text = String::from(
        "Stop thinking out loud and do not repeat your analysis. Everything you read and ran is above.",
    );
    if !done.read.is_empty() {
        text.push_str(&format!(
            " You already read {}, so do not read them again unless you change them.",
            listed(&done.read)
        ));
    }
    if done.changed.is_empty() {
        text.push_str(
            " Next step: make the smallest fix you are confident in with edit_file or write_file, then run the tests with run_command. If nothing needs to change, give a brief final answer instead.",
        );
    } else if !done.checked {
        text.push_str(&format!(
            " You changed {}. Next step: run the tests or a quick check with run_command to verify the change.",
            listed(&done.changed)
        ));
    } else {
        text.push_str(&format!(
            " You changed {} and ran a check after it. Next step: give a brief final answer with what you changed and what the check showed. Edit again only if the check failed.",
            listed(&done.changed)
        ));
    }
    text
}

/// What the turn changed, for the reason a stalled turn ends with.
pub(super) fn changed_files(current: &[Value]) -> String {
    let done = Done::of(current);
    if done.changed.is_empty() {
        "No files changed in this turn.".to_owned()
    } else {
        format!(
            "This turn changed {}, and the conversation keeps it.",
            listed(&done.changed)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(id: &str, name: &str, arguments: Value) -> Value {
        json!({"id": id, "type": "function",
            "function": {"name": name, "arguments": arguments.to_string()}})
    }

    fn step(id: &str, name: &str, arguments: Value, result: &str) -> [Value; 2] {
        [
            json!({"role": "assistant", "content": null, "tool_calls": [call(id, name, arguments)]}),
            json!({"role": "tool", "tool_call_id": id, "content": result}),
        ]
    }

    #[test]
    fn reading_the_same_file_again_is_progress_only_after_something_changed() {
        let mut progress = Progress::default();
        let read = call("1", "read_file", json!({"path": "a.py"}));
        assert!(progress.called(&read));
        progress.wrote(5_000);
        assert!(!progress.called(&read));
        assert_eq!(progress.stall_bytes(), STALL_BYTES - 5_000);
        // The same arguments in another order are the same call.
        let reordered = json!({"id": "2", "type": "function", "function": {"name": "read_file",
            "arguments": "{ \"limit\": 50, \"path\": \"a.py\" }"}});
        let ordered = call("3", "read_file", json!({"path": "a.py", "limit": 50}));
        assert!(progress.called(&reordered));
        assert!(!progress.called(&ordered));

        assert!(progress.called(&call("4", "edit_file", json!({"path": "a.py"}))));
        assert!(progress.called(&read));
        assert_eq!(progress.stall_bytes(), STALL_BYTES);
        let test = call("5", "run_command", json!({"command": "pytest"}));
        assert!(progress.called(&test));
        assert!(!progress.called(&test));
    }

    #[test]
    fn a_resume_is_used_up_until_the_turn_makes_progress_again() {
        let mut progress = Progress::default();
        let read = call("1", "read_file", json!({"path": "a.py"}));
        progress.called(&read);
        assert!(progress.can_resume());
        progress.wrote(STALL_BYTES);
        progress.resume();
        assert_eq!(progress.stall_bytes(), STALL_BYTES);
        assert!(!progress.can_resume());
        // Reading the same file again does not help; changing it does.
        progress.called(&read);
        assert!(!progress.can_resume());
        progress.called(&call("2", "edit_file", json!({"path": "a.py"})));
        assert!(progress.can_resume());
    }

    #[test]
    fn the_next_step_follows_what_the_turn_already_did() {
        let mut current = vec![json!({"role": "user", "content": "Fix it."})];
        current.extend(step(
            "1",
            "read_file",
            json!({"path": "a.py"}),
            "{\"content\":\"x\"}",
        ));
        current.extend(step(
            "2",
            "read_file",
            json!({"path": "b.py"}),
            "{\"error\":\"missing\"}",
        ));
        let first = next_step(&current);
        assert!(
            first.contains("You already read a.py, so do not read"),
            "{first}"
        );
        assert!(!first.contains("b.py"), "{first}");
        assert!(first.contains("edit_file or write_file"), "{first}");
        assert_eq!(changed_files(&current), "No files changed in this turn.");

        current.extend(step(
            "3",
            "edit_file",
            json!({"path": "a.py"}),
            "{\"replaced\":1}",
        ));
        let second = next_step(&current);
        assert!(
            second.contains("You changed a.py. Next step: run the tests"),
            "{second}"
        );

        current.extend(step(
            "4",
            "run_command",
            json!({"command": "pytest"}),
            "{\"exit_code\":0}",
        ));
        let third = next_step(&current);
        assert!(third.contains("give a brief final answer"), "{third}");
        assert!(changed_files(&current).contains("changed a.py"));
    }
}
