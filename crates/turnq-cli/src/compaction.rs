//! Summarize older turns so a long conversation keeps fitting the model context.
use crate::session::{context_cost, Failure};
use serde_json::{json, Value};

const PREFIX: &str = "Earlier conversation:\n";
const INPUT_BYTES: usize = 128 * 1024;
const INPUT_MESSAGES: usize = 512;

pub(crate) fn history_cost(turns: &[Vec<Value>]) -> usize {
    turns.iter().flatten().map(context_cost).sum()
}

/// The size of the prompt before and after a compaction.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct Report {
    before_estimated_tokens: usize,
    after_estimated_tokens: usize,
}

impl Report {
    pub(crate) fn new(before: usize, after: usize) -> Self {
        Self {
            before_estimated_tokens: before,
            after_estimated_tokens: after,
        }
    }

    pub(crate) fn notice(&self, automatic: bool) -> String {
        let verb = if automatic {
            "Automatically compacted"
        } else {
            "Compacted"
        };
        format!(
            "{verb} conversation history from {} to {} estimated tokens.",
            self.before_estimated_tokens, self.after_estimated_tokens
        )
    }
}

fn error(message: impl std::fmt::Display) -> Failure {
    Failure::new(
        "compaction_error",
        format!("Cannot compact conversation history. {message}"),
    )
}

/// Wrap `text` as a synthetic user/assistant turn so strict alternation templates stay valid.
pub(crate) fn summary_turn(text: &str) -> Vec<Value> {
    // Managed models can require strict user/assistant alternation. Keep the
    // summary at user authority and close this synthetic turn before replay.
    vec![
        json!({"role":"user", "content":format!("{PREFIX}{text}")}),
        json!({"role":"assistant", "content":"Understood."}),
    ]
}

pub(crate) fn summary_overhead() -> usize {
    summary_turn("").iter().map(context_cost).sum()
}

/// Whether the history holds more than the summary of an earlier compaction.
pub(crate) fn can_reduce(history: &[Vec<Value>]) -> bool {
    history.len() > 1 || history.first().is_some_and(|turn| previous(turn).is_none())
}

fn previous(turn: &[Value]) -> Option<&str> {
    turn.first()?["content"].as_str()?.strip_prefix(PREFIX)
}

/// Which turns a summary replaces and how many bytes it may take.
#[derive(Debug)]
pub(crate) struct Plan {
    pub split: usize,
    pub summary: usize,
}

/// Keep the recent turns that fit `aim` bytes beside a summary of `summary`
/// bytes. `room` is all the history may take.
pub(crate) fn plan(
    history: &[Vec<Value>],
    aim: usize,
    room: usize,
    summary: usize,
) -> Result<Plan, Failure> {
    let overhead = summary_overhead();
    let summary = summary.min(room.saturating_sub(overhead));
    if summary == 0 {
        return Err(error("There is no room for a summary. Shorten the prompt, start a new chat, or increase context_tokens."));
    }
    let recent_budget = aim.saturating_sub(overhead + summary);
    let mut split = history.len();
    let mut retained_cost = 0;
    for turn in history.iter().skip(1).rev() {
        let cost: usize = turn.iter().map(context_cost).sum();
        if cost + retained_cost > recent_budget {
            break;
        }
        retained_cost += cost;
        split -= 1;
    }
    // A summary longer than half of what it replaces frees too little.
    let replaced = history_cost(&history[..split]);
    Ok(Plan {
        split,
        summary: summary.min(replaced / 2).max(1),
    })
}

/// The message that asks the model for the summary. It follows the turns it
/// covers, so the engine has already read everything before it.
pub(crate) fn request(words: usize) -> Value {
    json!({"role": "user", "content": format!(
        "The conversation above is about to be removed from your context. Write the summary that \
         will replace it, for your own later use, in the language of the conversation and in at \
         most {words} words. Keep goals, modified/read file paths, commands run with pass/fail \
         exit codes and key errors, decisions, what is done and the next open step. Include any \
         earlier summary. Do not re-run unchanged failing commands later. Reply with the summary \
         only and do not call a tool."
    )})
}

/// The history with its first `split` turns replaced by `summary`.
pub(crate) fn replace(history: &[Vec<Value>], split: usize, summary: &str) -> Vec<Vec<Value>> {
    let mut result = Vec::with_capacity(1 + history.len() - split);
    result.push(summary_turn(summary));
    result.extend_from_slice(&history[split..]);
    result
}

/// A summary made without the model: what the previous summary held, then
/// the start and end of each newer message.
pub(crate) fn digest(history: &[Vec<Value>], limit: usize) -> Result<String, Failure> {
    let Some(carried) = history.first().and_then(|turn| previous(turn)) else {
        return summarize(&excerpts(history), limit).map_err(error);
    };
    let newer = excerpts(&history[1..]);
    if newer.is_empty() {
        return Ok(squeeze(carried, limit));
    }
    // Everything older lives only in the previous summary, so it keeps half the room.
    let carried = squeeze(carried, limit / 2);
    let room = limit.saturating_sub(encoded_len(&carried) + encoded_len("\n"));
    match summarize(&newer, room) {
        Ok(newer) if !carried.is_empty() => Ok(format!("{carried}\n{newer}")),
        Ok(newer) => Ok(newer),
        Err(_) if !carried.is_empty() => Ok(carried),
        Err(message) => Err(error(message)),
    }
}

// Keep the original goal and the most recent messages when the history is long.
fn excerpts(history: &[Vec<Value>]) -> Vec<Message> {
    let count: usize = history.iter().map(Vec::len).sum();
    let per_message = INPUT_BYTES / count.clamp(1, INPUT_MESSAGES);
    history
        .iter()
        .flatten()
        .enumerate()
        .filter(|(index, _)| *index == 0 || count - index < INPUT_MESSAGES)
        .map(|(_, msg)| {
            let content = crate::images::message_text(&msg["content"]).unwrap_or_default();
            let text = clip(
                content.strip_prefix(PREFIX).unwrap_or(&content),
                per_message,
            );
            let text = if let Some(calls) = msg["tool_calls"].as_array() {
                let names: Vec<String> = calls
                    .iter()
                    .filter_map(|call| {
                        let name = call["function"]["name"].as_str()?;
                        let target = call["function"]["arguments"]
                            .as_str()
                            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                            .and_then(|args| {
                                args.get("path")
                                    .or_else(|| args.get("command"))
                                    .or_else(|| args.get("pattern"))
                                    .or_else(|| args.get("query"))
                                    .and_then(Value::as_str)
                                    .map(|s| clip(s.trim(), 48))
                            });
                        Some(match target {
                            Some(t) if !t.is_empty() => format!("{name}({t})"),
                            _ => name.to_owned(),
                        })
                    })
                    .collect();
                clip(
                    &format!("{text} [called {}]", names.join(", ")),
                    per_message,
                )
            } else {
                text
            };
            Message {
                role: msg["role"].as_str().unwrap_or_default().to_owned(),
                text,
            }
        })
        .collect()
}

fn encoded_len(text: &str) -> usize {
    serde_json::to_string(text)
        .expect("serializing a string")
        .len()
        - 2
}

// Keep both ends of a long excerpt on UTF-8 scalar boundaries.
fn clip(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.into();
    }
    let available = limit.saturating_sub(3);
    let mut end = available.div_ceil(2);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut start = text.len() - available / 2;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    if limit < 4 {
        let mut end = limit;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        return text[..end].into();
    }
    format!("{}…{}", &text[..end], &text[start..])
}

/// Both ends of `text` in at most `budget` bytes of JSON.
pub(crate) fn squeeze(text: &str, budget: usize) -> String {
    let mut excerpt = clip(text, budget);
    loop {
        let encoded = encoded_len(&excerpt);
        if encoded <= budget {
            return excerpt;
        }
        excerpt = clip(&excerpt, excerpt.len() * budget / encoded);
    }
}

struct Message {
    role: String,
    text: String,
}

fn summarize(messages: &[Message], limit: usize) -> Result<String, &'static str> {
    if messages.is_empty() || limit == 0 {
        return Err("Missing conversation or summary budget");
    }
    // Allocate space across the original goal and recent messages. Normalize
    // whitespace for readable excerpts. Check escaped JSON size before returning.
    let count = messages.len().min((limit / 40).max(1));
    let total = messages.len();
    let mut lines = Vec::new();
    let mut bytes = 0;
    for (index, msg) in messages.iter().enumerate() {
        if index != 0 && total - index >= count {
            continue;
        }
        let text = msg.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            continue;
        }
        let line = format!("{}: {}", msg.role, text);
        let budget = limit.saturating_sub(bytes + 2 * usize::from(!lines.is_empty()))
            / (count - lines.len()).max(1);
        let excerpt = squeeze(&line, budget);
        if !excerpt.is_empty() {
            bytes += encoded_len(&excerpt) + 2 * usize::from(!lines.is_empty());
            lines.push(excerpt);
        }
    }
    let summary = lines.join("\n");
    if summary.trim().is_empty() {
        return Err("Budget too small for a meaningful summary");
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_respects_escaped_utf8_budget() {
        let messages = [
            Message {
                role: "user".into(),
                text: "用λ😀\\\" ".repeat(128),
            },
            Message {
                role: "assistant".into(),
                text: "見つかりました".repeat(12),
            },
        ];
        for limit in 1..160 {
            let text = summarize(&messages, limit).unwrap();
            assert!(serde_json::to_string(&text).unwrap().len() - 2 <= limit);
        }
    }

    fn turn(n: usize) -> Vec<Value> {
        vec![
            json!({"role":"user","content":format!("question {n} {}", "x".repeat(200))}),
            json!({"role":"assistant","content":format!("answer {n} {}", "y".repeat(200))}),
        ]
    }

    #[test]
    fn a_plan_keeps_recent_turns_and_a_summary_replaces_the_older_ones() {
        let history: Vec<_> = (0..8).map(turn).collect();
        let before = history_cost(&history);
        let plan = plan(&history, before / 2, before, 400).unwrap();
        assert!(0 < plan.split && plan.split < history.len());
        let summary = digest(&history[..plan.split], plan.summary).unwrap();
        let reduced = replace(&history, plan.split, &summary);
        assert!(history_cost(&reduced) <= before / 2);
        assert!(reduced[0][0]["content"]
            .as_str()
            .unwrap()
            .starts_with(PREFIX));
        assert_eq!(reduced.last(), history.last());
        assert!(can_reduce(&reduced));
        assert!(!can_reduce(&reduced[..1]));
        assert!(!can_reduce(&[]));
    }

    #[test]
    fn a_summary_is_at_most_half_of_what_it_replaces_and_needs_room() {
        let history = vec![turn(0)];
        let replaced = history_cost(&history);
        assert_eq!(plan(&history, 0, 4096, 4096).unwrap().summary, replaced / 2);
        assert_eq!(
            plan(&history, 0, summary_overhead(), 4096)
                .unwrap_err()
                .code,
            "compaction_error"
        );
    }

    #[test]
    fn a_later_digest_carries_both_ends_of_the_one_before() {
        let first: Vec<_> = (0..6).map(turn).collect();
        let summary = digest(&first, 600).unwrap();
        let mut history = replace(&first, first.len(), &summary);
        history.extend((6..12).map(turn));
        let later = digest(&history, 600).unwrap();
        assert!(encoded_len(&later) <= 600);
        for kept in ["question 0", "answer 5", "question 6", "question 11"] {
            assert!(later.contains(kept), "{kept} is missing from {later}");
        }
        assert!(!later.contains("Understood."));

        // A summary on its own shrinks to the room it is given.
        let alone = replace(&history, history.len(), &later);
        let smaller = digest(&alone, 200).unwrap();
        assert!(encoded_len(&smaller) <= 200 && smaller.contains("question 0"));
    }
}
