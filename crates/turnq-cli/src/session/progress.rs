//! Whether a coding turn still moves forward, and what to ask of a model that stopped.
//!
//! A tool call is progress when the turn has not made the same call since files or
//! commands last changed anything. Reading a file again that nothing has touched since
//! is not. A reply may write `STALL_BYTES` of visible text past the last progress;
//! after that the stream stops as a loop and the turn resumes once with a next step.
//!
//! A model can also go round in circles with calls that are all new: each check is
//! worded differently, but what the model concludes from it is the same finding with
//! other numbers. Such a finding coming back in several steps since the last edit gets
//! the same next step, once until a file changes. A check that shows fewer failing
//! tests than the last comparable one, out of the same total, is progress too: words
//! that stay the same while the count drops do not make a circle.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Visible text a coding turn may write without progress, about 3,000 tokens.
/// Passing benchmark runs stayed under 3.5 KB; the looping KERN run wrote 33 KB.
pub(super) const STALL_BYTES: usize = 12 * 1024;
const LISTED_PATHS: usize = 8;
/// Steps a paragraph or a sentence must come back in before it counts as circling,
/// with the length and distinct words that make it a finding rather than a remark.
/// They match the stream's repetition check.
const PARAGRAPH: Unit = Unit {
    min_chars: 60,
    min_words: 8,
    steps: 3,
};
const SENTENCE: Unit = Unit {
    min_chars: 48,
    min_words: 7,
    steps: 4,
};
const MAX_FINDINGS: usize = 1_024;

pub(super) struct Progress {
    /// Calls made since the last call that could change files.
    seen: BTreeSet<String>,
    stall_left: usize,
    /// A resume is used up until the turn makes progress again.
    resume_used: bool,
    /// Findings since the last edit, by how many steps wrote them.
    findings: BTreeMap<String, usize>,
    /// Whether the turn already heard about a finding coming back since the last edit.
    circled: bool,
    /// Failed and passed tests the last check that reported them showed.
    tests: Option<(u64, u64)>,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            seen: BTreeSet::new(),
            stall_left: STALL_BYTES,
            resume_used: false,
            findings: BTreeMap::new(),
            circled: false,
            tests: None,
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
        if matches!(name, "edit_file" | "write_file") {
            self.findings.clear();
            self.circled = false;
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

    /// Record what a command showed. Fewer failing tests than the last check that
    /// counted the same number of tests starts the findings over.
    pub(super) fn checked(&mut self, call: &Value, result: &Value) {
        if call["function"]["name"] != "run_command" {
            return;
        }
        let Some(output) = result["content"]
            .as_str()
            .and_then(|content| serde_json::from_str::<Value>(content).ok())
        else {
            return;
        };
        let text = format!(
            "{}\n{}",
            output["stdout"].as_str().unwrap_or_default(),
            output["stderr"].as_str().unwrap_or_default()
        );
        let Some((failed, passed)) = test_counts(&text) else {
            return;
        };
        if let Some((was_failed, was_passed)) = self.tests {
            if failed < was_failed && failed + passed == was_failed + was_passed {
                self.findings.clear();
                self.circled = false;
            }
        }
        self.tests = Some((failed, passed));
    }

    /// Record the visible text of a step that called tools. True the first time
    /// since the last edit that a finding comes back in enough steps, numbers aside.
    pub(super) fn repeats_finding(&mut self, text: &str) -> bool {
        let mut step = BTreeSet::new();
        for paragraph in paragraphs(text) {
            step.extend(PARAGRAPH.key(paragraph, 'p'));
        }
        for sentence in sentences(text) {
            step.extend(SENTENCE.key(sentence, 's'));
        }
        if self.findings.len() + step.len() > MAX_FINDINGS {
            self.findings.retain(|_, steps| *steps > 1);
        }
        let mut circling = false;
        for (key, needed) in step {
            let steps = self.findings.entry(key).or_default();
            *steps += 1;
            circling |= *steps >= needed;
        }
        let first = circling && !self.circled;
        self.circled |= circling;
        first
    }
}

struct Unit {
    min_chars: usize,
    min_words: usize,
    steps: usize,
}

impl Unit {
    /// The unit with whitespace collapsed and digits masked, with the number of
    /// steps it must come back in, when it is long and varied enough to count.
    fn key(&self, raw: &str, kind: char) -> Option<(String, usize)> {
        let words: Vec<&str> = raw.split_whitespace().collect();
        let distinct = words.iter().collect::<BTreeSet<_>>().len();
        let masked: String = words
            .join(" ")
            .chars()
            .map(|c| if c.is_ascii_digit() { '#' } else { c })
            .collect();
        (masked.len() >= self.min_chars && distinct >= self.min_words)
            .then(|| (format!("{kind}{masked}"), self.steps))
    }
}

/// The last failed and passed test counts a test run printed, as in "3 failed,
/// 6 passed" or "test result: FAILED. 6 passed; 3 failed". Passed must be there;
/// a run that names no failures had none.
fn test_counts(text: &str) -> Option<(u64, u64)> {
    let words: Vec<&str> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    let last = |names: &[&str]| {
        words
            .windows(2)
            .rev()
            .find(|pair| names.contains(&pair[1]))
            .and_then(|pair| pair[0].parse::<u64>().ok())
    };
    let passed = last(&["passed", "passing"])?;
    Some((last(&["failed", "failing"]).unwrap_or(0), passed))
}

fn paragraphs(text: &str) -> impl Iterator<Item = &str> {
    text.split("\n\n").flat_map(|part| part.split("\r\n\r\n"))
}

/// Sentences end at a line break, or at . ! ? followed by whitespace.
fn sentences(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    for (index, &byte) in bytes.iter().enumerate() {
        let end = match byte {
            b'\n' => Some(index),
            b'.' | b'!' | b'?' if bytes.get(index + 1).is_some_and(u8::is_ascii_whitespace) => {
                Some(index + 1)
            }
            _ => None,
        };
        if let Some(end) = end {
            out.push(&text[start..end]);
            start = index + 1;
        }
    }
    out.push(&text[start..]);
    out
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

    /// A finding as KERN wrote it again and again in the run that timed out.
    fn finding(bridge: u32) -> String {
        format!(
            "Bridge at {bridge} still did not merge A, so session {bridge} matched neither of the two windows.\n\nTry {} next.",
            bridge + 1
        )
    }

    #[test]
    fn a_finding_that_comes_back_in_three_steps_with_other_numbers_is_circling() {
        let mut progress = Progress::default();
        assert!(!progress.repeats_finding(&finding(113)));
        // Within one step a finding counts once; commands do not reset the count.
        progress.called(&call("1", "run_command", json!({"command": "echo 1"})));
        let twice = format!("{}\n\n{}", finding(108), finding(107));
        assert!(!progress.repeats_finding(&twice));
        assert!(progress.repeats_finding(&finding(111)));
        // It is reported once until a file changes.
        assert!(!progress.repeats_finding(&finding(109)));
        progress.called(&call("2", "edit_file", json!({"path": "a.py"})));
        assert!(!progress.repeats_finding(&finding(110)));
        assert!(!progress.repeats_finding(&finding(112)));
        assert!(progress.repeats_finding(&finding(114)));
    }

    fn ran(id: &str, command: &str, stdout: &str) -> (Value, Value) {
        let result = json!({"exit_code": 1, "timed_out": false, "truncated": false,
            "stdout": stdout, "stderr": ""});
        (
            call(id, "run_command", json!({"command": command})),
            json!({"role": "tool", "tool_call_id": id, "content": result.to_string()}),
        )
    }

    #[test]
    fn a_check_with_fewer_failing_tests_starts_the_findings_over() {
        let mut progress = Progress::default();
        for (index, failed) in [7, 5, 3, 1, 0].into_iter().enumerate() {
            let (call, result) = ran(
                &index.to_string(),
                &format!("pytest -k part{index}"),
                &format!("=== {failed} failed, {} passed in 0.31s ===", 9 - failed),
            );
            progress.called(&call);
            progress.checked(&call, &result);
            assert!(
                !progress.repeats_finding(&finding(110 + index as u32)),
                "{index}"
            );
        }
    }

    #[test]
    fn checks_that_do_not_compare_leave_the_findings_alone() {
        let mut progress = Progress::default();
        // Another suite with fewer tests, the same count, and no count at all.
        let outputs = [
            "7 failed, 2 passed",
            "3 failed, 1 passed",
            "3 failed, 1 passed",
            "bridge=113 merged=0",
        ];
        let mut circling = Vec::new();
        for (index, stdout) in outputs.into_iter().enumerate() {
            let (call, result) = ran(&index.to_string(), &format!("check {index}"), stdout);
            progress.called(&call);
            progress.checked(&call, &result);
            circling.push(progress.repeats_finding(&finding(110 + index as u32)));
        }
        assert_eq!(circling, [false, false, true, false]);
    }

    #[test]
    fn findings_that_move_on_and_short_remarks_are_not_circling() {
        let mut progress = Progress::default();
        let findings = [
            "Two sessions exist and none of them merged, so the merge never ran.",
            "The late event at t=7 arrives after watermark 9, so the merger drops it.",
            "The collector reclaimed session 1 at watermark 9, before the event came.",
            "Retention 5 is shorter than the gap of 10, which is why the session goes.",
            "It compares created_at=3 with the watermark instead of the last event.",
        ];
        for finding in findings {
            let step = format!("{finding}\n\nLet me check that from another angle.");
            assert!(!progress.repeats_finding(&step), "{step}");
        }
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
