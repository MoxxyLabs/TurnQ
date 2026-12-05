use std::collections::BTreeMap;
use std::io;

use serde_json::{json, Value};

use super::{emit_delta, Completion, Error, StreamDelta, Timings};

const MAX_SSE_FRAME_BYTES: usize = 1024 * 1024;
const MAX_TOOL_CALLS: usize = 64;
const MAX_TOOL_CALL_BYTES: usize = 1024 * 1024;
const TOOL_PROGRESS_STEP_BYTES: usize = 256;

#[derive(Default)]
pub(super) struct Sse {
    line: Vec<u8>,
    data: Vec<u8>,
    has_data: bool,
    saw_first_line: bool,
    skip_lf: bool,
}

impl Sse {
    pub(super) fn push(
        &mut self,
        bytes: &[u8],
        mut on_data: impl FnMut(&[u8]) -> Result<bool, Error>,
    ) -> Result<bool, Error> {
        for &byte in bytes {
            if self.skip_lf {
                self.skip_lf = false;
                if byte == b'\n' {
                    continue;
                }
            }
            if byte == b'\r' || byte == b'\n' {
                self.skip_lf = byte == b'\r';
                if self.end_line(&mut on_data)? {
                    return Ok(true);
                }
            } else {
                if self.line.len() >= MAX_SSE_FRAME_BYTES {
                    return Err(Error::protocol("Provider SSE line exceeded 1 MiB."));
                }
                self.line.push(byte);
            }
        }
        Ok(false)
    }

    fn end_line(
        &mut self,
        on_data: &mut impl FnMut(&[u8]) -> Result<bool, Error>,
    ) -> Result<bool, Error> {
        let line = if self.saw_first_line {
            &self.line
        } else {
            self.saw_first_line = true;
            self.line
                .strip_prefix(b"\xef\xbb\xbf")
                .unwrap_or(&self.line)
        };
        let mut done = false;
        if line.is_empty() {
            if self.has_data {
                done = on_data(&self.data)?;
                self.data.clear();
                self.has_data = false;
            }
        } else if line == b"data" || line.starts_with(b"data:") {
            let raw = line.strip_prefix(b"data:").unwrap_or_default();
            let chunk = raw.strip_prefix(b" ").unwrap_or(raw);
            if self.data.len() + chunk.len() + usize::from(self.has_data) > MAX_SSE_FRAME_BYTES {
                return Err(Error::protocol("Provider SSE event exceeded 1 MiB."));
            }
            if self.has_data {
                self.data.push(b'\n');
            }
            self.data.extend_from_slice(chunk);
            self.has_data = true;
        }
        self.line.clear();
        Ok(done)
    }
}

#[derive(Default)]
pub(super) struct CompletionStream {
    finished: bool,
    saw_done: bool,
    calls: BTreeMap<u64, ToolCall>,
    call_bytes: usize,
    usage: Option<Value>,
    tokens_per_second: Option<f64>,
    timings: Option<Timings>,
    truncated: bool,
}

#[derive(Default)]
struct ToolCall {
    id: String,
    name: String,
    arguments: String,
    announced: bool,
    target: Option<String>,
    last_progress_bytes: usize,
}

impl CompletionStream {
    pub(super) fn accept(
        &mut self,
        frame: &[u8],
        include_reasoning: bool,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<bool, Error> {
        let data = std::str::from_utf8(frame)
            .map_err(|_| Error::protocol("Provider SSE event was not valid UTF-8."))?
            .trim();
        if data.is_empty() {
            return Ok(false);
        }
        if data == "[DONE]" {
            self.saw_done = true;
            return Ok(true);
        }
        let event: Value = serde_json::from_str(data)
            .map_err(|_| Error::protocol("Provider SSE event was not valid JSON."))?;
        if let Some(error) = event.get("error").filter(|error| !error.is_null()) {
            if let Some(diagnostic) = super::diagnostics::classify(error) {
                return Err(diagnostic);
            }
            return Err(Error::new(
                "server_error",
                "Provider reported a stream error.",
            ));
        }
        if let Some(usage) = event.get("usage").filter(|usage| !usage.is_null()) {
            if !usage.is_object() {
                return Err(Error::protocol("Provider returned invalid usage data."));
            }
            self.usage = Some(usage.clone());
        }
        // llama-server reports prefill/cache/decode timings on its final chunk.
        if let Some(timings_obj) = event.get("timings").filter(|v| v.is_object()) {
            let speed = timings_obj["predicted_per_second"]
                .as_f64()
                .filter(|speed| speed.is_finite() && *speed > 0.0);
            if let Some(speed) = speed {
                self.tokens_per_second = Some(speed);
            }
            let parsed = Timings {
                cache_n: timings_obj["cache_n"].as_u64(),
                prompt_n: timings_obj["prompt_n"].as_u64(),
                prompt_ms: timings_obj["prompt_ms"]
                    .as_f64()
                    .filter(|ms| ms.is_finite() && *ms >= 0.0),
                predicted_n: timings_obj["predicted_n"].as_u64(),
                predicted_per_second: speed,
            };
            if parsed.cache_n.is_some()
                || parsed.prompt_n.is_some()
                || parsed.prompt_ms.is_some()
                || parsed.predicted_n.is_some()
                || parsed.predicted_per_second.is_some()
            {
                self.timings = Some(parsed);
            }
        }
        let choices = event
            .get("choices")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::protocol("Provider SSE JSON lacked a choices array."))?;
        for choice in choices {
            if choice
                .get("index")
                .is_some_and(|index| index.as_u64() != Some(0))
            {
                return Err(Error::protocol(
                    "Provider returned an unexpected completion choice.",
                ));
            }
            if let Some(delta) = choice.get("delta").filter(|delta| !delta.is_null()) {
                if !delta.is_object() {
                    return Err(Error::protocol(
                        "Provider returned an invalid completion delta.",
                    ));
                }
                if include_reasoning {
                    // Compatible servers commonly publish one of these two string fields.
                    let reasoning = match optional_string(delta, "reasoning_content")? {
                        Some(text) => Some(text),
                        None => optional_string(delta, "reasoning")?,
                    };
                    if let Some(text) = reasoning.filter(|text| !text.is_empty()) {
                        if self.finished {
                            return Err(Error::protocol(
                                "Provider sent reasoning after the finish reason.",
                            ));
                        }
                        emit_delta(emit, StreamDelta::ReasoningDelta(text))?;
                    }
                }
                if let Some(text) = optional_string(delta, "content")? {
                    if !text.is_empty() {
                        if self.finished {
                            return Err(Error::protocol(
                                "Provider sent text after the finish reason.",
                            ));
                        }
                        emit_delta(emit, StreamDelta::Text(text))?;
                    }
                }
                if let Some(calls) = delta.get("tool_calls").filter(|calls| !calls.is_null()) {
                    if self.finished {
                        return Err(Error::protocol(
                            "Provider sent tool calls after the finish reason.",
                        ));
                    }
                    let entries = calls.as_array().ok_or_else(|| {
                        Error::protocol("Provider returned invalid tool call deltas.")
                    })?;
                    for entry in entries {
                        if let Some(announced_name) = self.add_tool_call(entry)? {
                            emit_delta(emit, StreamDelta::ToolCallProgress(&announced_name))?;
                        }
                    }
                }
            }
            if let Some(reason) = optional_string(choice, "finish_reason")? {
                self.finished |= !reason.is_empty();
                self.truncated |= reason == "length";
            }
        }
        Ok(false)
    }

    fn add_tool_call(&mut self, entry: &Value) -> Result<Option<String>, Error> {
        let index = entry
            .get("index")
            .and_then(Value::as_u64)
            .filter(|&index| index < MAX_TOOL_CALLS as u64)
            .ok_or_else(|| Error::protocol("Provider returned an invalid tool call index."))?;
        if optional_string(entry, "type")?.is_some_and(|kind| kind != "function") {
            return Err(Error::protocol(
                "Provider returned an unsupported tool call type.",
            ));
        }
        let id = optional_string(entry, "id")?.unwrap_or_default();
        let function = &entry["function"];
        if !function.is_object() && !function.is_null() {
            return Err(Error::protocol(
                "Provider returned an invalid tool call function.",
            ));
        }
        let name = optional_string(function, "name")?.unwrap_or_default();
        let arguments = optional_string(function, "arguments")?.unwrap_or_default();
        self.call_bytes += id.len() + name.len() + arguments.len();
        if self.call_bytes > MAX_TOOL_CALL_BYTES {
            return Err(Error::protocol("Provider tool call deltas exceeded 1 MiB."));
        }
        let call = self.calls.entry(index).or_default();
        call.id.push_str(id);
        call.name.push_str(name);
        call.arguments.push_str(arguments);
        if call.name.is_empty() {
            return Ok(None);
        }
        let target_changed = if call.target.is_none() && !call.arguments.is_empty() {
            call.target = extract_tool_target(&call.name, &call.arguments);
            call.target.is_some()
        } else {
            false
        };
        let bytes = call.arguments.len();
        let should_emit = if !call.announced {
            call.announced = true;
            call.last_progress_bytes = bytes;
            true
        } else if target_changed
            || bytes.saturating_sub(call.last_progress_bytes) >= TOOL_PROGRESS_STEP_BYTES
        {
            call.last_progress_bytes = bytes;
            true
        } else {
            false
        };
        if !should_emit {
            return Ok(None);
        }
        Ok(Some(format_tool_progress(
            &call.name,
            call.target.as_deref(),
            bytes,
        )))
    }

    pub(super) fn finish(self) -> Result<Completion, Error> {
        if !(self.finished || self.saw_done) {
            return Err(Error::new(
                "stream_interrupted",
                "Provider stream ended without a completion marker or finish reason.",
            ));
        }
        let mut tool_calls = Vec::with_capacity(self.calls.len());
        for call in self.calls.into_values() {
            if call.id.is_empty() || call.name.is_empty() {
                return Err(Error::protocol("Provider ended an incomplete tool call."));
            }
            if tool_calls
                .iter()
                .any(|entry: &Value| entry["id"] == call.id)
            {
                return Err(Error::protocol("Provider repeated a tool call ID."));
            }
            tool_calls.push(json!({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments
                }
            }));
        }
        Ok(Completion {
            tool_calls,
            usage: self.usage,
            tokens_per_second: self.tokens_per_second,
            timings: self.timings,
            truncated: self.truncated,
        })
    }
}

fn format_tool_progress(name: &str, target: Option<&str>, arg_bytes: usize) -> String {
    let mut label = name.to_owned();
    if let Some(target) = target {
        label.push(' ');
        label.push_str(target);
    }
    if arg_bytes >= TOOL_PROGRESS_STEP_BYTES {
        label.push_str(&format!(" ({})", format_stream_bytes(arg_bytes)));
    }
    label
}

fn format_stream_bytes(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn extract_tool_target(tool_name: &str, partial_json: &str) -> Option<String> {
    let keys: &[&str] = match tool_name {
        "read_file" | "edit_file" | "write_file" => &["path", "file_path"],
        "run_command" => &["command"],
        "glob_files" | "grep_files" => &["pattern", "path"],
        "select_adapter" => &["adapter"],
        _ => &["path", "file_path", "command", "pattern"],
    };
    for key in keys {
        if let Some(raw) = extract_partial_json_string(partial_json, key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(shorten_target(trimmed, 42));
            }
        }
    }
    None
}

/// Extract a complete JSON string value for `key` from a streaming (possibly incomplete) JSON object.
fn extract_partial_json_string(input: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut offset = 0;
    while let Some(pos) = input[offset..].find(&needle) {
        let after_key = offset + pos + needle.len();
        let rest = input[after_key..].trim_start();
        let Some(after_colon) = rest.strip_prefix(':') else {
            offset = after_key;
            continue;
        };
        let after_colon = after_colon.trim_start();
        let Some(mut chars) = after_colon.strip_prefix('"').map(str::chars) else {
            offset = after_key;
            continue;
        };
        let mut out = String::new();
        while let Some(ch) = chars.next() {
            match ch {
                '"' => return Some(out),
                '\\' => match chars.next()? {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push(' '),
                    'r' => {}
                    't' => out.push(' '),
                    other => out.push(other),
                },
                c if c.is_control() => out.push(' '),
                c => out.push(c),
            }
        }
        // String value is still streaming; wait for the closing quote so we don't show truncated paths.
        return None;
    }
    None
}

fn shorten_target(value: &str, max_chars: usize) -> String {
    let count = value.chars().count();
    if count <= max_chars {
        return value.to_owned();
    }
    if value.contains('/') || value.contains('\\') {
        let keep = max_chars.saturating_sub(1);
        let tail: String = value
            .chars()
            .rev()
            .take(keep)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("…{tail}")
    } else {
        let head: String = value.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

fn optional_string<'a>(object: &'a Value, key: &str) -> Result<Option<&'a str>, Error> {
    object
        .get(key)
        .filter(|value| !value.is_null())
        .map(|value| {
            value.as_str().ok_or_else(|| {
                Error::protocol("Provider returned an invalid string in an SSE event.")
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_tool_call_target_and_byte_progress_plus_timings() {
        let mut stream = CompletionStream::default();
        let mut progress = Vec::new();
        let mut emit = |delta: StreamDelta<'_>| {
            if let StreamDelta::ToolCallProgress(msg) = delta {
                progress.push(msg.to_owned());
            }
            Ok(())
        };

        let frames = [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"write_file","arguments":""}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":\"src/app/page.tsx\",\"content\":\""}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"x".repeat(300)}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"y".repeat(800) + "\"}"}}]},"finish_reason":"tool_calls"}],"timings":{"cache_n":12000,"prompt_n":400,"prompt_ms":910.0,"predicted_n":350,"predicted_per_second":54.2}}),
        ];
        for frame in &frames {
            let bytes = serde_json::to_vec(frame).unwrap();
            stream.accept(&bytes, true, &mut emit).unwrap();
        }
        let completion = stream.finish().unwrap();
        assert_eq!(progress[0], "write_file");
        assert_eq!(progress[1], "write_file src/app/page.tsx");
        assert!(
            progress[2].starts_with("write_file src/app/page.tsx ("),
            "{progress:?}"
        );
        assert!(
            progress.last().unwrap().contains("KB)"),
            "expected KB counter in {progress:?}"
        );

        let timings = completion.timings.expect("parsed timings");
        assert_eq!(timings.cache_n, Some(12000));
        assert_eq!(timings.prompt_n, Some(400));
        assert_eq!(timings.cache_hit_percent(), Some(97));
        assert_eq!(
            timings.format_compact().as_deref(),
            Some("TTFT 0.9s (97% cache)")
        );

        let cold = Timings {
            cache_n: Some(0),
            prompt_n: Some(14_000),
            prompt_ms: Some(14_200.0),
            predicted_n: Some(120),
            predicted_per_second: Some(48.0),
        };
        assert_eq!(cold.format_compact().as_deref(), Some("TTFT 14s (cold)"));
    }
}
