//! The bundled compactor and profile-selected replacements use the same stdio RPC.
use crate::config::Profile;
use crate::plugins::{read_frame, Plugin, PROTOCOL_MAJOR, PROTOCOL_MINOR};
use crate::session::{context_cost, Failure};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const PLUGIN_ID: &str = "turnq/compact";
const PREFIX: &str = "Earlier conversation:\n";
const SUMMARY_LIMIT: usize = 16 * 1024;
// Even six-byte JSON escapes leave space in the one-MiB plugin frame.
const INPUT_BYTES: usize = 128 * 1024;
const INPUT_MESSAGES: usize = 512;

pub(crate) fn history_cost(turns: &[Vec<Value>]) -> usize {
    turns.iter().flatten().map(context_cost).sum()
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct Report {
    before_estimated_tokens: usize,
    after_estimated_tokens: usize,
    images_removed: usize,
}

impl Report {
    pub(crate) fn between(before: &[Vec<Value>], after: &[Vec<Value>]) -> Self {
        let images = |turns: &[Vec<Value>]| {
            turns
                .iter()
                .flatten()
                .filter_map(|message| message["content"].as_array())
                .flatten()
                .filter(|part| part["type"] == "image_url")
                .count()
        };
        Self {
            before_estimated_tokens: history_cost(before),
            after_estimated_tokens: history_cost(after),
            images_removed: images(before) - images(after),
        }
    }

    pub(crate) fn notice(&self, automatic: bool) -> String {
        let verb = if automatic {
            "Automatically compacted"
        } else {
            "Compacted"
        };
        let mut text = format!(
            "{verb} conversation history from {} to {} estimated tokens.",
            self.before_estimated_tokens, self.after_estimated_tokens
        );
        if self.images_removed > 0 {
            let noun = if self.images_removed == 1 {
                "image"
            } else {
                "images"
            };
            text.push_str(&format!(
                " Removed {} {noun} from model context. Attach again if needed.",
                self.images_removed
            ));
        }
        text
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
pub(crate) fn reduce(
    profile: &Profile,
    history: &[Vec<Value>],
    target: usize,
    cancel: &AtomicBool,
) -> Result<Vec<Vec<Value>>, Failure> {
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
    let plugin = match &profile.compaction_plugin {
        Some(path) => Plugin::load_for_kind(path, "extension"),
        None => Plugin::bundled_compactor(),
    }
    .map_err(error)?;
    let limit = allowance.min(SUMMARY_LIMIT);
    let params = json!({"messages": excerpts(&history[..split]), "max_summary_bytes": limit});
    let result = plugin.rpc("context/compact", params, Some(cancel));
    if cancel.load(Ordering::Relaxed) {
        return Err(Failure::new("cancelled", "Compaction cancelled."));
    }
    let result = result.map_err(error)?;
    let text = result["summary"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| error("The plugin returned an empty or invalid summary."))?;
    if encoded_len(text) > limit {
        return Err(error("The plugin's summary exceeds the requested budget."));
    }
    let mut result = Vec::with_capacity(1 + history.len() - split);
    result.push(summary_turn(text));
    result.extend_from_slice(&history[split..]);
    Ok(result)
}

// Pass textual content only. Keep the original goal and recent history when the
// input would exceed the plugin transport's frame limit. Never serialize images.
fn excerpts(history: &[Vec<Value>]) -> Vec<Value> {
    let count: usize = history.iter().map(Vec::len).sum();
    let per_message = INPUT_BYTES / count.clamp(1, INPUT_MESSAGES);
    history
        .iter()
        .flatten()
        .enumerate()
        .filter(|(index, _)| *index == 0 || count - index < INPUT_MESSAGES)
        .map(|(_, msg)| {
            let text = if let Some(content) = msg["content"].as_str() {
                clip(content.strip_prefix(PREFIX).unwrap_or(content), per_message)
            } else if let Some(parts) = msg["content"].as_array() {
                let mut text = String::new();
                for part in parts {
                    let piece = part["text"].as_str().unwrap_or("[image]");
                    text.push_str(&clip(piece, per_message.saturating_sub(text.len())));
                    if text.len() == per_message {
                        break;
                    }
                }
                text
            } else {
                String::new()
            };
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
            json!({"role":msg["role"], "text":text})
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

#[derive(Deserialize)]
struct Message {
    role: String,
    text: String,
}

#[derive(Deserialize)]
struct Input {
    messages: Vec<Message>,
    max_summary_bytes: usize,
}

fn summarize(params: &Value) -> Result<Value, &'static str> {
    let input: Input =
        serde_json::from_value(params.clone()).map_err(|_| "Invalid compact input")?;
    let limit = input.max_summary_bytes.min(SUMMARY_LIMIT);
    if input.messages.is_empty() || limit == 0 {
        return Err("Missing conversation or summary budget");
    }
    // Allocate space across the original goal and recent messages. Normalize
    // whitespace for readable excerpts. Check escaped JSON size before returning.
    let count = input.messages.len().min((limit / 40).max(1));
    let total = input.messages.len();
    let mut lines = Vec::new();
    let mut bytes = 0;
    for (index, msg) in input.messages.iter().enumerate() {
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
    Ok(json!({"summary":summary}))
}

/// Bundled extension entrypoint, started through the normal plugin transport.
pub(crate) fn serve() -> Result<(), String> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut ready = false;
    while !input.fill_buf().map_err(|e| e.to_string())?.is_empty() {
        let request = read_frame(&mut input)?;
        let params = &request["params"];
        let reply = match request["method"].as_str() {
            Some("initialize") if params["protocol_major"] == PROTOCOL_MAJOR => {
                ready = true;
                Ok(
                    json!({"protocol_major":PROTOCOL_MAJOR, "protocol_minor":PROTOCOL_MINOR, "plugin_id":PLUGIN_ID,"kinds":["extension"]}),
                )
            }
            Some("context/compact") if ready => {
                summarize(params).map_err(|message| (-32602, message))
            }
            Some("initialize") => Err((-32602, "Unsupported protocol version")),
            _ => Err((-32601, "Unknown method or session not initialized")),
        };
        let mut frame = json!({"jsonrpc":"2.0","id":request["id"]});
        match reply {
            Ok(result) => frame["result"] = result,
            Err((code, message)) => frame["error"] = json!({"code":code,"message":message}),
        }
        serde_json::to_writer(&mut output, &frame).map_err(|e| e.to_string())?;
        output
            .write_all(b"\n")
            .and_then(|_| output.flush())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compactor_receives_an_image_marker_and_text() {
        let turns = vec![vec![json!({"role":"user","content":[
            {"type":"text","text":"Describe "},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,private"}}
        ]})]];
        assert_eq!(
            excerpts(&turns),
            vec![json!({"role":"user","text":"Describe [image]"})]
        );
    }

    #[test]
    fn a_retained_image_does_not_trigger_a_removal_warning() {
        let image_turn = vec![
            json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"example"}}]}),
        ];
        let before = vec![
            vec![json!({"role":"user","content":"older text"})],
            image_turn.clone(),
        ];
        let after = vec![summary_turn("summary"), image_turn];
        let report = Report::between(&before, &after);
        assert_eq!(report.images_removed, 0);
        assert!(!report.notice(true).contains("image"));
    }

    #[test]
    fn bundled_summary_respects_escaped_utf8_budget() {
        for limit in 1..160 {
            let result = summarize(&json!({"messages":[
                {"role":"user","text":"用λ😀\\\" ".repeat(128)},
                {"role":"assistant","text":"見つかりました".repeat(12)}
            ],"max_summary_bytes":limit}))
            .unwrap();
            let text = result["summary"].as_str().unwrap();
            assert!(serde_json::to_string(text).unwrap().len() - 2 <= limit);
        }
    }
}
