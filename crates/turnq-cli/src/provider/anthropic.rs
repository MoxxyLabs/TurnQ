use std::collections::BTreeMap;
use std::io;

use serde_json::{json, Value};

use super::{emit_delta, native_frame, Completion, Error, Request, StreamDelta, NATIVE_ASSISTANT};

pub(super) const VERSION: &str = "2026-10-21";
const MAX_BLOCKS: usize = 256;
const MAX_ACCUMULATED_BYTES: usize = 8 * 1024 * 1024;

pub(super) fn body(model: &str, request: &Request<'_>) -> Result<Value, Error> {
    let mut messages: Vec<Value> = Vec::new();
    let mut system = Vec::new();
    for message in request.messages {
        let (role, blocks) = match message["role"].as_str() {
            Some("system") => {
                system.push(required_string(message, "content")?);
                continue;
            }
            Some("user") => (
                "user",
                super::vision::parts(&message["content"])?
                    .iter()
                    .map(super::vision::Part::anthropic)
                    .collect(),
            ),
            Some("tool") => (
                "user",
                vec![json!({
                    "type":"tool_result",
                    "tool_use_id": required_string(message, "tool_call_id")?,
                    "content": required_string(message, "content")?,
                })],
            ),
            Some("assistant") => ("assistant", assistant_blocks(message)?),
            _ => {
                return Err(Error::protocol(
                    "The conversation contains an unsupported Anthropic input role.",
                ))
            }
        };
        if blocks.is_empty() {
            continue;
        }
        if let Some(previous) = messages
            .last_mut()
            .filter(|previous| previous["role"] == role)
        {
            previous["content"]
                .as_array_mut()
                .expect("Anthropic message content")
                .extend(blocks);
        } else {
            messages.push(json!({"role": role, "content": blocks}));
        }
    }
    let mut body = json!({
        "model": model,
        "max_tokens": request.max_tokens.unwrap_or(256),
        "messages": messages,
        "stream": true,
    });
    if !system.is_empty() {
        body["system"] = json!(system.join("\n\n"));
    }
    if request.include_reasoning {
        body["thinking"] = json!({"type":"adaptive","display":"summarized"});
    }
    if !request.tools.is_empty() {
        let tools: Vec<_> = request
            .tools
            .iter()
            .map(|tool| {
                let function = &tool["function"];
                json!({
                    "name": function["name"],
                    "description": function["description"],
                    "input_schema": function["parameters"],
                })
            })
            .collect();
        body["tools"] = json!(tools);
    }
    Ok(body)
}

fn assistant_blocks(message: &Value) -> Result<Vec<Value>, Error> {
    if let Some(blocks) = message[NATIVE_ASSISTANT].as_array() {
        return Ok(blocks.clone());
    }
    let mut blocks = Vec::new();
    if let Some(text) = message["content"].as_str().filter(|text| !text.is_empty()) {
        blocks.push(json!({"type":"text", "text":text}));
    }
    if let Some(calls) = message["tool_calls"].as_array() {
        for call in calls {
            let function = &call["function"];
            let arguments = required_string(function, "arguments")?;
            let input: Value = serde_json::from_str(arguments).map_err(|_| {
                Error::protocol("Conversation history contained invalid tool arguments.")
            })?;
            if !input.is_object() {
                return Err(Error::protocol(
                    "Anthropic tool arguments must be a JSON object.",
                ));
            }
            blocks.push(json!({
                "type":"tool_use",
                "id": required_string(call, "id")?,
                "name": required_string(function, "name")?,
                "input": input,
            }));
        }
    }
    Ok(blocks)
}

#[derive(Default)]
pub(super) struct Stream {
    started: bool,
    stopped: bool,
    stop_reason: Option<String>,
    blocks: BTreeMap<u64, Block>,
    usage: serde_json::Map<String, Value>,
    accumulated_bytes: usize,
}

struct Block {
    value: Value,
    text: String,
    signature: String,
    partial_json: String,
    stopped: bool,
}

impl Stream {
    pub(super) fn accept(
        &mut self,
        frame: &[u8],
        include_reasoning: bool,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<bool, Error> {
        let Some(event) = native_frame(frame)? else {
            return Ok(false);
        };
        let kind = required_string(&event, "type")?;
        match kind {
            "ping" => return Ok(false),
            "error" => {
                if let Some(error) = super::diagnostics::classify(&event["error"]) {
                    return Err(error);
                }
                let kind = event["error"]["type"].as_str();
                return Err(match kind {
                    Some("overloaded_error") => Error::new(
                        "server_error",
                        "Anthropic reported that the service is overloaded.",
                    ),
                    _ => Error::new("server_error", "Anthropic reported a stream error."),
                });
            }
            "message_start" if !self.started => {
                self.started = true;
                self.merge_usage(&event["message"]["usage"]);
                return Ok(false);
            }
            "message_start" => {
                return Err(Error::protocol(
                    "Anthropic sent more than one message_start.",
                ))
            }
            _ => {}
        }
        if !self.started {
            return Err(Error::protocol(
                "Anthropic stream did not begin with message_start.",
            ));
        }
        match kind {
            "content_block_start" => {
                let index = index(&event)?;
                let value = event["content_block"].clone();
                let kind = required_string(&value, "type")?;
                if self.blocks.len() >= MAX_BLOCKS || self.blocks.contains_key(&index) {
                    return Err(Error::protocol(
                        "Anthropic returned too many or duplicate content blocks.",
                    ));
                }
                self.add_bytes(value.to_string().len())?;
                match kind {
                    "text" => {
                        emit_delta(emit, StreamDelta::Text(required_string(&value, "text")?))?
                    }
                    "thinking" if include_reasoning => {
                        emit_delta(emit, StreamDelta::ReasoningStarted)?;
                        emit_delta(
                            emit,
                            StreamDelta::ReasoningSummary(required_string(&value, "thinking")?),
                        )?;
                    }
                    _ => {}
                }
                let text = match kind {
                    "text" => value["text"].as_str().unwrap_or_default(),
                    "thinking" => value["thinking"].as_str().unwrap_or_default(),
                    _ => "",
                }
                .to_owned();
                let signature = value["signature"].as_str().unwrap_or_default().to_owned();
                self.blocks.insert(
                    index,
                    Block {
                        value,
                        text,
                        signature,
                        partial_json: String::new(),
                        stopped: false,
                    },
                );
            }
            "content_block_delta" => {
                let index = index(&event)?;
                let delta = &event["delta"];
                let kind = required_string(delta, "type")?;
                let (block_kind, value) = match kind {
                    "text_delta" => ("text", required_string(delta, "text")?),
                    "thinking_delta" => ("thinking", required_string(delta, "thinking")?),
                    "signature_delta" => ("thinking", required_string(delta, "signature")?),
                    "input_json_delta" => ("tool_use", required_string(delta, "partial_json")?),
                    _ => return Ok(false),
                };
                self.add_bytes(value.len())?;
                let block = self.open_block(index)?;
                if block.value["type"] != block_kind {
                    return Err(Error::protocol(
                        "Anthropic sent a delta for the wrong content block type.",
                    ));
                }
                match kind {
                    "signature_delta" => block.signature.push_str(value),
                    "input_json_delta" => block.partial_json.push_str(value),
                    _ => block.text.push_str(value),
                }
                if kind == "text_delta" {
                    emit_delta(emit, StreamDelta::Text(value))?;
                } else if kind == "thinking_delta" && include_reasoning {
                    emit_delta(emit, StreamDelta::ReasoningSummary(value))?;
                }
            }
            "content_block_stop" => {
                self.open_block(index(&event)?)?.stopped = true;
            }
            "message_delta" => {
                if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                    self.stop_reason = Some(reason.to_owned());
                }
                self.merge_usage(&event["usage"]);
            }
            "message_stop" => {
                self.stopped = true;
                return Ok(true);
            }
            _ => {}
        }
        Ok(false)
    }

    fn add_bytes(&mut self, length: usize) -> Result<(), Error> {
        self.accumulated_bytes += length;
        if self.accumulated_bytes > MAX_ACCUMULATED_BYTES {
            return Err(Error::protocol(
                "Anthropic accumulated content exceeded 8 MiB.",
            ));
        }
        Ok(())
    }

    fn open_block(&mut self, index: u64) -> Result<&mut Block, Error> {
        self.blocks
            .get_mut(&index)
            .filter(|block| !block.stopped)
            .ok_or_else(|| {
                Error::protocol("Anthropic sent a delta or stop for an inactive content block.")
            })
    }

    fn merge_usage(&mut self, usage: &Value) {
        if let Some(fields) = usage.as_object() {
            self.usage.extend(
                fields
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        }
    }

    pub(super) fn finish(self) -> Result<Completion, Error> {
        if !self.stopped {
            return Err(Error::new(
                "stream_interrupted",
                "Anthropic stream ended before message_stop.",
            ));
        }
        let stop_reason = self
            .stop_reason
            .as_deref()
            .ok_or_else(|| Error::protocol("Anthropic stopped without a stop reason."))?;
        match stop_reason {
            "max_tokens" => {
                return Err(Error::new(
                    "output_limit",
                    "Anthropic reached max_output_tokens before completion.",
                ))
            }
            "model_context_window_exceeded" => {
                return Err(Error::new(
                    "context_limit",
                    "Anthropic reached the model context limit.",
                ))
            }
            "pause_turn" => {
                return Err(Error::new(
                    "provider_incomplete",
                    "Anthropic paused the response before completion.",
                ))
            }
            _ => {}
        }
        let mut content = Vec::new();
        let mut tool_calls = Vec::new();
        for mut block in self.blocks.into_values() {
            if !block.stopped {
                return Err(Error::protocol(
                    "Anthropic ended with an unfinished content block.",
                ));
            }
            if block.value["type"] == "text" {
                block.value["text"] = json!(block.text);
            } else if block.value["type"] == "thinking" {
                block.value["thinking"] = json!(block.text);
                block.value["signature"] = json!(block.signature);
            } else if block.value["type"] == "tool_use" {
                if !block.partial_json.is_empty() {
                    block.value["input"] =
                        serde_json::from_str(&block.partial_json).map_err(|_| {
                            Error::protocol("Anthropic returned incomplete tool arguments.")
                        })?;
                }
                if !block.value["input"].is_object() {
                    return Err(Error::protocol(
                        "Anthropic returned non-object tool arguments.",
                    ));
                }
                tool_calls.push(json!({
                    "id": required_string(&block.value, "id")?,
                    "type":"function",
                    "function": {
                        "name": required_string(&block.value, "name")?,
                        "arguments": block.value["input"].to_string(),
                    },
                }));
            }
            content.push(block.value);
        }
        if (stop_reason == "tool_use") != !tool_calls.is_empty() {
            return Err(Error::protocol(
                "Anthropic stop reason does not match the streamed tool calls.",
            ));
        }
        let tokens = |key| self.usage.get(key).and_then(Value::as_u64);
        let usage = match (tokens("input_tokens"), tokens("output_tokens")) {
            (Some(input), Some(output)) => {
                let input = input
                    .saturating_add(tokens("cache_read_input_tokens").unwrap_or(0))
                    .saturating_add(tokens("cache_creation_input_tokens").unwrap_or(0));
                Some(super::token_usage(input, output))
            }
            _ => None,
        };
        Ok(Completion {
            native_assistant: (!tool_calls.is_empty()).then_some(Value::Array(content)),
            tool_calls,
            usage,
        })
    }
}

fn index(event: &Value) -> Result<u64, Error> {
    event["index"].as_u64().ok_or_else(|| {
        Error::protocol("Anthropic stream event lacked a valid content block index.")
    })
}

fn required_string<'a>(value: &'a Value, key: &str) -> Result<&'a str, Error> {
    value[key]
        .as_str()
        .ok_or_else(|| Error::protocol(format!("Anthropic data lacked a string field {key}.")))
}
