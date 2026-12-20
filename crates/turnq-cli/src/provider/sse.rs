use std::collections::BTreeMap;
use std::io;

use serde_json::{json, Value};

use super::control_tags::{self, StreamUnescaper};
use super::{emit_delta, Completion, Error, StreamDelta, Timings};

const MAX_SSE_FRAME_BYTES: usize = 1024 * 1024;
const MAX_TOOL_CALLS: usize = 64;
const MAX_TOOL_CALL_BYTES: usize = 1024 * 1024;
const TOOL_PROGRESS_STEP_BYTES: usize = 256;
const LOOP_MIN_BYTES: usize = 1_024;
const REASONING_LOOP_MIN_BYTES: usize = 2_048;
const TAIL_KEEP_BYTES: usize = 16_384;
const TAIL_TRIM_AT_BYTES: usize = 24_576;
const TAIL_WINDOW_BYTES: usize = 6_144;
const MAX_TRACKED_UNITS: usize = 512;

#[derive(Default)]
pub(crate) struct Sse {
    line: Vec<u8>,
    data: Vec<u8>,
    has_data: bool,
    saw_first_line: bool,
    skip_lf: bool,
}

impl Sse {
    pub(crate) fn push(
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
    loop_guard: Option<LoopGuard>,
    reasoning_loop_guard: Option<LoopGuard>,
    escape_control_tags: bool,
    text_unescaper: StreamUnescaper,
    reasoning_unescaper: StreamUnescaper,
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
    pub(super) fn new(loop_guard_enabled: bool, escape_control_tags: bool) -> Self {
        Self {
            loop_guard: loop_guard_enabled.then(LoopGuard::for_content),
            reasoning_loop_guard: loop_guard_enabled.then(LoopGuard::for_reasoning),
            escape_control_tags,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(super) fn with_loop_guard(enabled: bool) -> Self {
        Self::new(enabled, false)
    }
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
            self.flush_unescapers(include_reasoning, emit)?;
            self.saw_done = true;
            return Ok(true);
        }
        let event: Value = serde_json::from_str(data)
            .map_err(|_| Error::protocol("Provider SSE event was not valid JSON."))?;
        if let Some(error) = event.get("error").filter(|error| !error.is_null()) {
            if let Some(diagnostic) = super::diagnostics::classify(error) {
                return Err(diagnostic);
            }
            let message = super::diagnostics::safe_reason(error)
                .unwrap_or_else(|| "The model stream stopped before finishing.".to_owned());
            return Err(Error::new("server_error", message));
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
                        if self.calls.is_empty() {
                            if let Some(guard) = &mut self.reasoning_loop_guard {
                                if guard.push(text) {
                                    self.flush_unescapers(include_reasoning, emit)?;
                                    return Err(Error::new(
                                        "loop_detected",
                                        "Model reasoning entered a repetitive loop.",
                                    ));
                                }
                            }
                        }
                        if self.escape_control_tags {
                            let clean = self.reasoning_unescaper.push(text);
                            if !clean.is_empty() {
                                emit_delta(emit, StreamDelta::ReasoningDelta(&clean))?;
                            }
                        } else {
                            emit_delta(emit, StreamDelta::ReasoningDelta(text))?;
                        }
                    }
                }
                if let Some(text) = optional_string(delta, "content")? {
                    if !text.is_empty() {
                        if self.finished {
                            return Err(Error::protocol(
                                "Provider sent text after the finish reason.",
                            ));
                        }
                        if self.escape_control_tags && include_reasoning {
                            let rem = self.reasoning_unescaper.flush_all();
                            if !rem.is_empty() {
                                emit_delta(emit, StreamDelta::ReasoningDelta(&rem))?;
                            }
                        }
                        if self.calls.is_empty() {
                            if let Some(guard) = &mut self.loop_guard {
                                if guard.push(text) {
                                    self.flush_unescapers(include_reasoning, emit)?;
                                    return Err(Error::new(
                                        "loop_detected",
                                        "Model output entered a repetitive loop without calling a tool.",
                                    ));
                                }
                            }
                        }
                        if self.escape_control_tags {
                            let clean = self.text_unescaper.push(text);
                            if !clean.is_empty() {
                                emit_delta(emit, StreamDelta::Text(&clean))?;
                            }
                        } else {
                            emit_delta(emit, StreamDelta::Text(text))?;
                        }
                    }
                }
                if let Some(calls) = delta.get("tool_calls").filter(|calls| !calls.is_null()) {
                    if self.finished {
                        return Err(Error::protocol(
                            "Provider sent tool calls after the finish reason.",
                        ));
                    }
                    self.flush_unescapers(include_reasoning, emit)?;
                    self.loop_guard = None;
                    self.reasoning_loop_guard = None;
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
                if !reason.is_empty() {
                    self.flush_unescapers(include_reasoning, emit)?;
                    self.finished = true;
                }
                self.truncated |= reason == "length";
            }
        }
        Ok(false)
    }

    pub(super) fn flush_pending(
        &mut self,
        include_reasoning: bool,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<(), Error> {
        self.flush_unescapers(include_reasoning, emit)
    }

    fn flush_unescapers(
        &mut self,
        include_reasoning: bool,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<(), Error> {
        if !self.escape_control_tags {
            return Ok(());
        }
        if include_reasoning {
            let rem = self.reasoning_unescaper.flush_all();
            if !rem.is_empty() {
                emit_delta(emit, StreamDelta::ReasoningDelta(&rem))?;
            }
        }
        let rem = self.text_unescaper.flush_all();
        if !rem.is_empty() {
            emit_delta(emit, StreamDelta::Text(&rem))?;
        }
        Ok(())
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
            let clean_arguments = if self.escape_control_tags {
                control_tags::unescape_tool_arguments(&call.arguments).into_owned()
            } else {
                call.arguments
            };
            tool_calls.push(json!({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": clean_arguments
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
        "mcp_load" => &["server", "query"],
        "mcp_call" => &["tool", "server"],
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

/// Streaming repetition loop detector. Aborts generation early when a model
/// repeats paragraphs, sentences, or cyclic blocks in visible text or reasoning
/// without calling a tool.
struct LoopGuard {
    min_bytes: usize,
    para_long_repeats: u8,
    para_med_repeats: u8,
    sent_repeats: u8,
    total_bytes: usize,
    bytes_since_tail_check: usize,
    tail: String,
    pending_para: String,
    pending_sent: String,
    para_counts: BTreeMap<(usize, u64), u8>,
    sent_counts: BTreeMap<(usize, u64), u8>,
}

impl Default for LoopGuard {
    fn default() -> Self {
        Self::for_content()
    }
}

impl LoopGuard {
    fn for_content() -> Self {
        Self::with_limits(LOOP_MIN_BYTES, 3, 4, 5)
    }

    fn for_reasoning() -> Self {
        // Reasoning traces legitimately revisit constraints and restate checks across
        // long multi-step tasks; require stronger repetition before aborting thought streams.
        Self::with_limits(REASONING_LOOP_MIN_BYTES, 4, 5, 6)
    }

    fn with_limits(
        min_bytes: usize,
        para_long_repeats: u8,
        para_med_repeats: u8,
        sent_repeats: u8,
    ) -> Self {
        Self {
            min_bytes,
            para_long_repeats,
            para_med_repeats,
            sent_repeats,
            total_bytes: 0,
            bytes_since_tail_check: 0,
            tail: String::new(),
            pending_para: String::new(),
            pending_sent: String::new(),
            para_counts: BTreeMap::new(),
            sent_counts: BTreeMap::new(),
        }
    }

    fn push(&mut self, delta: &str) -> bool {
        self.total_bytes = self.total_bytes.saturating_add(delta.len());
        self.bytes_since_tail_check = self.bytes_since_tail_check.saturating_add(delta.len());
        self.tail.push_str(delta);
        if self.tail.len() > TAIL_TRIM_AT_BYTES {
            drain_prefix_to_keep(&mut self.tail, TAIL_KEEP_BYTES);
        }

        self.pending_para.push_str(delta);
        while let Some((end, sep_len)) = find_para_break(&self.pending_para) {
            let unit = self.pending_para[..end].to_owned();
            self.pending_para.drain(..end + sep_len);
            let (count, norm_len, word_count) =
                Self::record_unit(&mut self.para_counts, &unit, 60, 8);
            let repeated_long =
                count >= self.para_long_repeats && norm_len >= 100 && word_count >= 12;
            let repeated_med = count >= self.para_med_repeats;
            if (repeated_long || repeated_med) && self.total_bytes >= self.min_bytes {
                return true;
            }
        }
        if self.pending_para.len() > 4_096 {
            drain_prefix_to_keep(&mut self.pending_para, 1_024);
        }

        self.pending_sent.push_str(delta);
        while let Some((end, sep_len)) = find_sentence_break(&self.pending_sent) {
            let unit = self.pending_sent[..end].to_owned();
            self.pending_sent.drain(..end + sep_len);
            let (count, _, _) = Self::record_unit(&mut self.sent_counts, &unit, 50, 8);
            if count >= self.sent_repeats && self.total_bytes >= self.min_bytes {
                return true;
            }
        }
        if self.pending_sent.len() > 2_048 {
            drain_prefix_to_keep(&mut self.pending_sent, 512);
        }

        if self.total_bytes >= self.min_bytes && self.bytes_since_tail_check >= 128 {
            self.bytes_since_tail_check = 0;
            if has_tail_cycle(&self.tail) {
                return true;
            }
        }
        false
    }

    fn record_unit(
        counts: &mut BTreeMap<(usize, u64), u8>,
        raw: &str,
        min_chars: usize,
        min_distinct_words: usize,
    ) -> (u8, usize, usize) {
        let mut norm_len = 0usize;
        let mut words = std::collections::BTreeSet::new();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut first = true;
        for word in raw.split_whitespace() {
            if !first {
                norm_len += 1;
                hash ^= b' ' as u64;
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            first = false;
            norm_len += word.len();
            words.insert(word);
            for &b in word.as_bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        let word_count = words.len();
        if norm_len < min_chars || word_count < min_distinct_words {
            return (0, norm_len, word_count);
        }
        if counts.len() >= MAX_TRACKED_UNITS && !counts.contains_key(&(norm_len, hash)) {
            counts.retain(|_, count| *count >= 2);
            if counts.len() >= MAX_TRACKED_UNITS {
                counts.clear();
            }
        }
        let entry = counts.entry((norm_len, hash)).or_insert(0);
        *entry = entry.saturating_add(1);
        (*entry, norm_len, word_count)
    }
}

fn drain_prefix_to_keep(buf: &mut String, keep_bytes: usize) {
    if buf.len() <= keep_bytes {
        return;
    }
    let mut cut = buf.len() - keep_bytes;
    while !buf.is_char_boundary(cut) {
        cut += 1;
    }
    buf.drain(..cut);
}

fn find_para_break(text: &str) -> Option<(usize, usize)> {
    let lf = text.find("\n\n").map(|pos| (pos, 2));
    let crlf = text.find("\r\n\r\n").map(|pos| (pos, 4));
    match (lf, crlf) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (a, b) => a.or(b),
    }
}

fn find_sentence_break(text: &str) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            return Some((idx, 1));
        }
        if matches!(b, b'.' | b'!' | b'?') {
            if let Some(&next) = bytes.get(idx + 1) {
                if next.is_ascii_whitespace() {
                    return Some((idx + 1, 1));
                }
            }
        }
    }
    None
}

fn distinct_words(text: &str) -> usize {
    text.split_whitespace()
        .collect::<std::collections::BTreeSet<_>>()
        .len()
}

fn has_tail_cycle(tail: &str) -> bool {
    let start = if tail.len() > TAIL_WINDOW_BYTES {
        let mut s = tail.len() - TAIL_WINDOW_BYTES;
        while !tail.is_char_boundary(s) {
            s += 1;
        }
        s
    } else {
        0
    };
    let bytes = tail[start..].as_bytes();
    let len = bytes.len();
    const ANCHOR: usize = 24;
    if len < 144 {
        return false;
    }
    let anchor = &bytes[len - ANCHOR..];
    if anchor.iter().filter(|b| !b.is_ascii_whitespace()).count() < 12 {
        return false;
    }
    let mut seen_bytes = [false; 256];
    let mut distinct = 0usize;
    for &b in anchor {
        if !seen_bytes[b as usize] {
            seen_bytes[b as usize] = true;
            distinct += 1;
        }
    }
    if distinct < 5 {
        return false;
    }
    let mut end = len - ANCHOR;
    while end >= ANCHOR {
        let Some(pos) = bytes[..end].windows(ANCHOR).rposition(|w| w == anchor) else {
            break;
        };
        let period = (len - ANCHOR) - pos;
        if (320..=2048).contains(&period) && len >= 2 * period {
            let a = &bytes[len - 2 * period..len - period];
            let b = &bytes[len - period..len];
            if a == b && std::str::from_utf8(b).is_ok_and(|s| distinct_words(s) >= 30) {
                return true;
            }
        }
        if (60..=2048).contains(&period) && len >= 3 * period {
            let a = &bytes[len - 3 * period..len - 2 * period];
            let b = &bytes[len - 2 * period..len - period];
            let c = &bytes[len - period..len];
            if a == b && b == c && std::str::from_utf8(c).is_ok_and(|s| distinct_words(s) >= 8) {
                return true;
            }
        } else if (24..60).contains(&period) && len >= 5 * period {
            let unit = &bytes[len - period..len];
            if (1..5).all(|k| &bytes[len - (k + 1) * period..len - k * period] == unit)
                && std::str::from_utf8(unit).is_ok_and(|s| distinct_words(s) >= 4)
            {
                return true;
            }
        }
        if pos == 0 {
            break;
        }
        end = pos + ANCHOR - 1;
    }
    false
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

    #[test]
    fn loop_guard_aborts_visible_rumination_repeats_and_allows_normal_or_tool_responses() {
        let mut guard = LoopGuard::default();
        let preamble = (0..12)
            .map(|i| {
                format!(
                    "I reviewed test case #{i} and checked how the shared download queue behaves. "
                )
            })
            .collect::<String>();
        assert!(!guard.push(&preamble));
        assert!(!guard.push("\n\n"));

        let para_a = "Actually — wait. Let me reconsider. The fetch is called twice, but only one task is registered in the shared queue.";
        let para_b = "Hmm, let me reconsider. Maybe the issue is that the spy wraps the instance after the singleton already captured it.";
        let para_c = "I'm stuck. Let me just simplify the test by removing the internal spy assertions and checking observable behavior.";

        // First and second occurrences of para_a separated by other paragraphs pass without false-positiving.
        for p in [para_a, para_b, para_a, para_c] {
            assert!(!guard.push(p));
            assert!(!guard.push("\n\n"));
        }
        // Third occurrence of long paragraph para_a trips the loop guard.
        assert!(!guard.push(para_a));
        assert!(guard.push("\n\n"));

        // Tail cycle without paragraph breaks trips on third consecutive repeat of a medium block once past LOOP_MIN_BYTES.
        let mut tail_guard = LoopGuard::default();
        let preamble_tail = (0..48)
            .map(|i| format!("Context note #{i} before loop "))
            .collect::<String>();
        let cycle_unit = "Wait let me double check why the mock spy fired twice in this test run when the singleton already captured the fetch instance now ";
        assert!(!tail_guard.push(&preamble_tail));
        assert!(!tail_guard.push(cycle_unit));
        assert!(!tail_guard.push(cycle_unit));
        assert!(tail_guard.push(cycle_unit));

        // Single repeated filler word ("word " * 400) never false-positives.
        let mut stream = CompletionStream::with_loop_guard(true);
        let filler = "word ".repeat(400);
        let frame = serde_json::to_vec(
            &json!({"choices":[{"index":0,"delta":{"content":filler},"finish_reason":"stop"}]}),
        )
        .unwrap();
        let mut emit = |_: StreamDelta<'_>| Ok(());
        stream.accept(&frame, false, &mut emit).unwrap();
        stream.finish().unwrap();

        // Once a tool call starts, loop guard disengages for any earlier text.
        let mut tool_stream = CompletionStream::with_loop_guard(true);
        let repeated_chunk = format!("{para_a}\n\n{para_a}\n\n");
        let f1 = serde_json::to_vec(
            &json!({"choices":[{"index":0,"delta":{"content":repeated_chunk}}]}),
        )
        .unwrap();
        let f2 = serde_json::to_vec(
            &json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"write_file","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}),
        )
        .unwrap();
        tool_stream.accept(&f1, false, &mut emit).unwrap();
        tool_stream.accept(&f2, false, &mut emit).unwrap();
        assert_eq!(tool_stream.finish().unwrap().tool_calls.len(), 1);
    }

    #[test]
    fn loop_guard_aborts_repetitive_reasoning_stream_without_tripping_on_single_restatement() {
        let mut stream = CompletionStream::with_loop_guard(true);
        let mut emit = |_: StreamDelta<'_>| Ok(());
        let preamble = (0..26)
            .map(|i| {
                format!(
                    "Inspecting handler step #{i} to find where incoming headers and tokens are validated. "
                )
            })
            .collect::<String>();
        let loop_para = "Wait, let me re-read the exact same header validation function again to be completely sure about the token format.\n\n";
        // Two occurrences in reasoning must NOT trip (models legitimately restate checks).
        for chunk in [preamble.as_str(), "\n\n", loop_para, loop_para] {
            let frame = serde_json::to_vec(
                &json!({"choices":[{"index":0,"delta":{"reasoning_content":chunk}}]}),
            )
            .unwrap();
            stream
                .accept(&frame, true, &mut emit)
                .expect("two occurrences in reasoning should not false-positive");
        }
        // Four occurrences in reasoning trip the loop guard.
        let mut tripped = false;
        for chunk in [loop_para, loop_para] {
            let frame = serde_json::to_vec(
                &json!({"choices":[{"index":0,"delta":{"reasoning_content":chunk}}]}),
            )
            .unwrap();
            match stream.accept(&frame, true, &mut emit) {
                Ok(_) => {}
                Err(err) => {
                    assert_eq!(err.code, "loop_detected");
                    tripped = true;
                    break;
                }
            }
        }
        assert!(tripped, "repetitive reasoning stream must trip loop_guard");
    }
}
