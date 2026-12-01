use std::io;

use serde_json::{json, Value};

use super::{emit_delta, native_frame, Completion, Error, Request, StreamDelta, NATIVE_ASSISTANT};

pub(super) fn body(model: &str, request: &Request<'_>) -> Result<Value, Error> {
    let mut input = Vec::new();
    for message in request.messages {
        match message["role"].as_str() {
            Some("system" | "user") => input.push(json!({
                "role": message["role"], "content": required_string(message, "content")?
            })),
            Some("assistant") => {
                if let Some(items) = message[NATIVE_ASSISTANT].as_array() {
                    input.extend(items.iter().cloned());
                    continue;
                }
                if let Some(text) = message["content"].as_str().filter(|text| !text.is_empty()) {
                    input.push(json!({"role":"assistant", "content":text}));
                }
                if let Some(calls) = message["tool_calls"].as_array() {
                    for call in calls {
                        let function = &call["function"];
                        input.push(json!({
                            "type":"function_call",
                            "call_id": required_string(call, "id")?,
                            "name": required_string(function, "name")?,
                            "arguments": required_string(function, "arguments")?,
                        }));
                    }
                }
            }
            Some("tool") => input.push(json!({
                "type":"function_call_output",
                "call_id": required_string(message, "tool_call_id")?,
                "output": required_string(message, "content")?,
            })),
            _ => {
                return Err(Error::protocol(
                    "The conversation contains an unsupported OpenAI input role.",
                ))
            }
        }
    }
    let mut body = json!({
        "model": model,
        "input": input,
        "stream": true,
        "store": false,
    });
    if let Some(limit) = request.max_tokens {
        body["max_output_tokens"] = json!(limit);
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if request.include_reasoning {
        body["reasoning"] = json!({"effort":"low", "summary":"auto"});
    }
    if !request.tools.is_empty() {
        let tools: Vec<_> = request
            .tools
            .iter()
            .map(|tool| {
                let function = &tool["function"];
                json!({
                    "type":"function",
                    "name": function["name"],
                    "description": function["description"],
                    "parameters": function["parameters"],
                    "strict": false,
                })
            })
            .collect();
        body["tools"] = json!(tools);
        // Older Responses deployments require the explicit include when using store=false.
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
    Ok(body)
}

#[derive(Default)]
pub(super) struct Stream {
    completion: Option<Completion>,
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
        match event["type"].as_str() {
            Some("response.output_item.added")
                if include_reasoning && event["item"]["type"] == "reasoning" =>
            {
                emit_delta(emit, StreamDelta::ReasoningStarted)?;
            }
            Some("response.output_text.delta" | "response.refusal.delta") => {
                emit_delta(emit, StreamDelta::Text(required_string(&event, "delta")?))?;
            }
            Some("response.reasoning_summary_text.delta") if include_reasoning => {
                emit_delta(
                    emit,
                    StreamDelta::ReasoningSummary(required_string(&event, "delta")?),
                )?;
            }
            Some("response.completed") => {
                self.completion = Some(complete(&event["response"])?);
                return Ok(true);
            }
            Some("response.failed" | "error") => {
                let code = event["response"]["error"]["code"]
                    .as_str()
                    .or_else(|| event["code"].as_str());
                return Err(match code {
                    Some("rate_limit_exceeded") => {
                        Error::new("rate_limited", "OpenAI reported a rate limit.")
                    }
                    Some("context_length_exceeded") => Error::new(
                        "context_limit",
                        "OpenAI reported that the input exceeds the model context.",
                    ),
                    _ => Error::new("server_error", "OpenAI reported a stream error."),
                });
            }
            Some("response.incomplete") => {
                let reason = event["response"]["incomplete_details"]["reason"].as_str();
                return Err(match reason {
                    Some("max_output_tokens") => Error::new(
                        "output_limit",
                        "OpenAI reached max_output_tokens before completion.",
                    ),
                    Some("content_filter") => Error::new(
                        "provider_incomplete",
                        "OpenAI stopped generation after a content filter response.",
                    ),
                    _ => Error::new(
                        "provider_incomplete",
                        "OpenAI marked the response incomplete.",
                    ),
                });
            }
            Some(_) => {}
            None => {
                return Err(Error::protocol(
                    "OpenAI stream event did not contain a type.",
                ))
            }
        }
        Ok(false)
    }

    pub(super) fn finish(self) -> Result<Completion, Error> {
        self.completion.ok_or_else(|| {
            Error::new(
                "stream_interrupted",
                "OpenAI stream ended before response.completed.",
            )
        })
    }
}

fn complete(response: &Value) -> Result<Completion, Error> {
    let output = response["output"]
        .as_array()
        .ok_or_else(|| Error::protocol("OpenAI completed the response without an output array."))?;
    let mut tool_calls = Vec::new();
    for item in output {
        if item["type"] == "function_call" {
            if item["status"]
                .as_str()
                .is_some_and(|status| status != "completed")
            {
                return Err(Error::protocol("OpenAI returned an incomplete tool call."));
            }
            tool_calls.push(json!({
                "id": required_string(item, "call_id")?,
                "type": "function",
                "function": {
                    "name": required_string(item, "name")?,
                    "arguments": required_string(item, "arguments")?,
                }
            }));
        }
    }
    let usage = &response["usage"];
    let usage = match (
        usage["input_tokens"].as_u64(),
        usage["output_tokens"].as_u64(),
    ) {
        (Some(input), Some(output)) => Some(super::token_usage(input, output)),
        _ => None,
    };
    Ok(Completion {
        native_assistant: (!tool_calls.is_empty()).then(|| Value::Array(output.clone())),
        tool_calls,
        usage,
    })
}

fn required_string<'a>(value: &'a Value, key: &str) -> Result<&'a str, Error> {
    value[key]
        .as_str()
        .ok_or_else(|| Error::protocol(format!("OpenAI data lacked a string field {key}.")))
}
