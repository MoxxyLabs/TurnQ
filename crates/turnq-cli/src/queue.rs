//! Live message queue for steering the model mid-turn or queueing follow-up prompts.
//!
//! While TurnQ is running a turn (thinking, executing tools, or streaming), the user can keep
//! typing and pressing Enter to enqueue messages. Between tool steps inside `Session::steps`,
//! queued messages are drained and injected into the active turn so the model immediately adapts
//! its behavior without breaking KV prefix caching or tool-call pairing. Any messages still
//! queued after a turn finishes run automatically in FIFO order (or feed into the next Goal Mode
//! iteration).

use crate::images::PromptInput;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::Mutex;

/// Internal header prepended to in-turn steering messages sent to the model.
pub(crate) const STEER_PREFIX: &str =
    "[Live message from the user while you were working — take this into account immediately before your next step:]\n";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QueuedMessage {
    pub id: u64,
    pub input: PromptInput,
}

impl QueuedMessage {
    /// Compact one-line preview for the TUI dock and pickers.
    pub(crate) fn preview(&self) -> String {
        let one_line: String = self
            .input
            .text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if one_line.is_empty() && self.input.has_images() {
            let n = self.input.images.len();
            if n == 1 {
                "[1 image]".to_owned()
            } else {
                format!("[{n} images]")
            }
        } else {
            one_line
        }
    }
}

#[derive(Default)]
struct QueueInner {
    next_id: u64,
    items: VecDeque<QueuedMessage>,
}

/// Thread-safe FIFO message queue shared between the TUI input thread and the model worker.
#[derive(Default)]
pub(crate) struct MessageQueue {
    inner: Mutex<QueueInner>,
}

impl MessageQueue {
    pub(crate) fn push(&self, input: PromptInput) -> Option<u64> {
        if input.is_empty() {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.next_id += 1;
        let id = inner.next_id;
        inner.items.push_back(QueuedMessage { id, input });
        Some(id)
    }

    pub(crate) fn pop_front(&self) -> Option<QueuedMessage> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.items.pop_front()
    }

    pub(crate) fn pop_back(&self) -> Option<QueuedMessage> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.items.pop_back()
    }

    pub(crate) fn drain_all(&self) -> Vec<QueuedMessage> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.items.drain(..).collect()
    }

    /// Remove a 1-based queue item (matching `/queue` display numbering).
    pub(crate) fn remove_one_based(&self, index: usize) -> Option<QueuedMessage> {
        if index == 0 {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.items.remove(index - 1)
    }

    pub(crate) fn clear(&self) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let n = inner.items.len();
        inner.items.clear();
        n
    }

    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .items
            .len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn snapshot(&self) -> Vec<QueuedMessage> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .items
            .iter()
            .cloned()
            .collect()
    }

    pub(crate) fn status_line(&self) -> Option<String> {
        let n = self.len();
        if n == 0 {
            return None;
        }
        let noun = if n == 1 { "message" } else { "messages" };
        Some(format!("{n} {noun} queued (/queue to view)"))
    }

    pub(crate) fn format_summary(&self, paused: bool) -> String {
        let items = self.snapshot();
        if items.is_empty() {
            return "Message queue is empty.\n\nWhile TurnQ is working, type a message and press Enter to queue it. Queued messages inject automatically before the model's next tool step (or run right after the current reply finishes).".to_owned();
        }
        let n = items.len();
        let noun = if n == 1 { "message" } else { "messages" };
        let state = if paused {
            "paused after cancel — use /queue send to resume"
        } else {
            "will steer next step or run right after this turn"
        };
        let mut lines = vec![format!("Message queue ({n} {noun} · {state}):")];
        for (idx, item) in items.iter().enumerate() {
            let img_tag = match item.input.images.len() {
                0 => String::new(),
                1 => " [1 image]".to_owned(),
                k => format!(" [{k} images]"),
            };
            let text = item.input.text.trim();
            if text.is_empty() {
                lines.push(format!("  {}.{}", idx + 1, img_tag));
            } else {
                let indented = text.replace('\n', "\n     ");
                lines.push(format!("  {}. {indented}{img_tag}", idx + 1));
            }
        }
        lines.push(String::new());
        lines.push("Commands: /queue rm N · /queue clear · /queue send".to_owned());
        lines.join("\n")
    }
}

/// Strip the internal in-turn steering prefix when displaying restored history messages.
pub(crate) fn strip_steer_prefix(text: &str) -> (&str, bool) {
    if let Some(rest) = text.strip_prefix(STEER_PREFIX) {
        (rest, true)
    } else {
        (text, false)
    }
}

/// Build an OpenAI-compatible `role: "user"` message carrying one or more in-turn steering inputs.
pub(crate) fn build_steering_message(items: &[QueuedMessage]) -> Value {
    let any_images = items.iter().any(|item| item.input.has_images());
    if !any_images {
        let body = items
            .iter()
            .map(|item| item.input.text.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        return json!({
            "role": "user",
            "content": format!("{STEER_PREFIX}{body}"),
        });
    }
    let mut parts = vec![json!({
        "type": "text",
        "text": STEER_PREFIX,
    })];
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            parts.push(json!({"type": "text", "text": "\n\n"}));
        }
        let msg = item.input.user_message();
        match msg.get("content") {
            Some(Value::Array(arr)) => parts.extend(arr.iter().cloned()),
            Some(Value::String(s)) if !s.is_empty() => {
                parts.push(json!({"type": "text", "text": s}));
            }
            _ => {}
        }
    }
    json!({
        "role": "user",
        "content": parts,
    })
}

/// Append a steering `role: "user"` message to `current`, merging into a trailing synthetic
/// `role: "user"` message (such as tool-returned images) so consecutive `user` roles never occur.
pub(crate) fn append_steering_message(current: &mut Vec<Value>, items: &[QueuedMessage]) {
    if items.is_empty() {
        return;
    }
    let steer = build_steering_message(items);
    let merge_into_last = current
        .last()
        .is_some_and(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    if !merge_into_last {
        current.push(steer);
        return;
    }
    let last = current.last_mut().expect("last user message exists");
    // Once real user steering is merged in, drop any synthetic tool-image marker so
    // session replay keeps the steering text visible.
    if let Some(obj) = last.as_object_mut() {
        obj.remove("turnq_tool_images");
    }
    let new_content = steer.get("content").cloned().unwrap_or(Value::Null);
    match (last.get_mut("content"), new_content) {
        (Some(Value::String(existing)), Value::String(added)) => {
            if !existing.is_empty() {
                existing.push_str("\n\n");
            }
            existing.push_str(&added);
        }
        (Some(Value::Array(existing)), Value::Array(added)) => {
            existing.push(json!({"type": "text", "text": "\n\n"}));
            existing.extend(added);
        }
        (Some(Value::Array(existing)), Value::String(added)) => {
            existing.push(json!({"type": "text", "text": format!("\n\n{added}")}));
        }
        (Some(Value::String(existing)), Value::Array(added)) => {
            let mut merged = Vec::with_capacity(added.len() + 2);
            if !existing.is_empty() {
                merged.push(json!({"type": "text", "text": existing.clone()}));
                merged.push(json!({"type": "text", "text": "\n\n"}));
            }
            merged.extend(added);
            last["content"] = Value::Array(merged);
        }
        _ => current.push(steer),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::images::{AttachedImage, ImageAttachment};

    #[test]
    fn queue_push_remove_drain_and_clear_work_in_fifo_order() {
        let q = MessageQueue::default();
        assert!(q.is_empty());
        assert_eq!(q.push(PromptInput::text_only("   ")), None);

        let id1 = q.push(PromptInput::text_only("first")).unwrap();
        let id2 = q.push(PromptInput::text_only("second")).unwrap();
        let id3 = q.push(PromptInput::text_only("third")).unwrap();
        assert!(id1 < id2 && id2 < id3);
        assert_eq!(q.len(), 3);

        let removed = q.remove_one_based(2).unwrap();
        assert_eq!(removed.input.text, "second");
        assert_eq!(q.len(), 2);

        let drained = q.drain_all();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].input.text, "first");
        assert_eq!(drained[1].input.text, "third");
        assert!(q.is_empty());

        q.push(PromptInput::text_only("keep"));
        assert_eq!(q.clear(), 1);
        assert!(q.is_empty());
    }

    #[test]
    fn steering_message_merges_cleanly_with_trailing_tool_images_message() {
        let q = MessageQueue::default();
        q.push(PromptInput::text_only("Use vitest instead"));
        let items = q.drain_all();

        let mut current = vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": "Attached image from screenshot.png: [Image#1]"}],
            "turnq_tool_images": true
        })];
        append_steering_message(&mut current, &items);
        assert_eq!(current.len(), 1);
        assert!(current[0].get("turnq_tool_images").is_none());
        let parts = current[0]["content"].as_array().unwrap();
        assert!(parts.iter().any(|p| p["text"]
            .as_str()
            .is_some_and(|s| s.contains("Use vitest instead"))));
    }

    #[test]
    fn steering_message_preserves_images_and_strips_prefix() {
        let mut input = PromptInput::text_only("Look at [Image#1]");
        input.images.push(AttachedImage {
            id: 1,
            range: 8..17,
            data: ImageAttachment::new("image/png", vec![1, 2, 3]).unwrap(),
        });
        let q = MessageQueue::default();
        q.push(input);
        let items = q.drain_all();
        let msg = build_steering_message(&items);
        let parts = msg["content"].as_array().unwrap();
        assert!(parts.iter().any(|p| p["type"] == "image_url"));

        let wrapped = format!("{STEER_PREFIX}Focus on tests");
        let (plain, stripped) = strip_steer_prefix(&wrapped);
        assert!(stripped);
        assert_eq!(plain, "Focus on tests");
    }
}
