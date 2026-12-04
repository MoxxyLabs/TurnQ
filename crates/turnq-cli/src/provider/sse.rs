use std::collections::BTreeMap;
use std::io;

use serde_json::{json, Value};

use super::{emit_delta, Completion, Error, StreamDelta};

const MAX_SSE_FRAME_BYTES: usize = 1024 * 1024;
const MAX_TOOL_CALLS: usize = 64;
const MAX_TOOL_CALL_BYTES: usize = 1024 * 1024;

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
    truncated: bool,
}

#[derive(Default)]
struct ToolCall {
    id: String,
    name: String,
    arguments: String,
    announced: bool,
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
        // llama-server reports decode speed on its final chunk.
        if let Some(speed) = event["timings"]["predicted_per_second"]
            .as_f64()
            .filter(|speed| speed.is_finite() && *speed > 0.0)
        {
            self.tokens_per_second = Some(speed);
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
        let announced = if !call.announced && !call.name.is_empty() {
            call.announced = true;
            Some(call.name.clone())
        } else {
            None
        };
        Ok(announced)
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
            truncated: self.truncated,
        })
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
