//! Summarize older turns so a long conversation keeps fitting the model context.
use crate::session::{context_cost, Failure};
use serde_json::{json, Value};

const PREFIX: &str = "Earlier conversation:\n";
const SUMMARY_LIMIT: usize = 16 * 1024;
const INPUT_BYTES: usize = 128 * 1024;
const INPUT_MESSAGES: usize = 512;

pub(crate) fn history_cost(turns: &[Vec<Value>]) -> usize {
    turns.iter().flatten().map(context_cost).sum()
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct Report {
    before_estimated_tokens: usize,
    after_estimated_tokens: usize,
}

impl Report {
    pub(crate) fn between(
        before: &[Vec<Value>],
        after: &[Vec<Value>],
        bytes_per_token: f64,
    ) -> Self {
        let tokens = |history| (history_cost(history) as f64 / bytes_per_token).round() as usize;
        Self {
            before_estimated_tokens: tokens(before),
            after_estimated_tokens: tokens(after),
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

fn summary_turn(text: &str) -> Vec<Value> {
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

/// Summarize a prefix of complete turns and preserve recent turns verbatim.
pub(crate) fn reduce(history: &[Vec<Value>], target: usize) -> Result<Vec<Vec<Value>>, Failure> {
    let overhead = summary_overhead();
    let recent_budget = (target / 2).min(target.saturating_sub(overhead + 32));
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
    let allowance = (target - retained_cost).saturating_sub(overhead);
    if allowance == 0 {
        return Err(error("There is no room for a summary. Shorten the prompt, start a new chat, or increase context_tokens."));
    }
    let limit = allowance.min(SUMMARY_LIMIT);
    let text = summarize(&excerpts(&history[..split]), limit).map_err(error)?;
    let mut result = Vec::with_capacity(1 + history.len() - split);
    result.push(summary_turn(&text));
    result.extend_from_slice(&history[split..]);
    Ok(result)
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
            let content = msg["content"].as_str().unwrap_or_default();
            let text = clip(content.strip_prefix(PREFIX).unwrap_or(content), per_message);
            let text = if let Some(calls) = msg["tool_calls"].as_array() {
                let names: Vec<_> = calls
                    .iter()
                    .filter_map(|call| call["function"]["name"].as_str())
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
        let mut excerpt = clip(&line, budget);
        loop {
            let encoded = encoded_len(&excerpt);
            if encoded <= budget {
                break;
            }
            excerpt = clip(&excerpt, excerpt.len() * budget / encoded);
        }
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

    #[test]
    fn reduce_keeps_recent_turns_and_replaces_older_ones_with_a_summary() {
        let turn = |n: usize| {
            vec![
                json!({"role":"user","content":format!("question {n} {}", "x".repeat(200))}),
                json!({"role":"assistant","content":format!("answer {n} {}", "y".repeat(200))}),
            ]
        };
        let history: Vec<_> = (0..8).map(turn).collect();
        let before = history_cost(&history);
        let reduced = reduce(&history, before / 2).unwrap();
        assert!(history_cost(&reduced) <= before / 2);
        assert!(reduced[0][0]["content"]
            .as_str()
            .unwrap()
            .starts_with(PREFIX));
        assert_eq!(reduced.last(), history.last());
    }
}
