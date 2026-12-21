//! Multimodal image attachments, clipboard/file loading, and OpenAI message formatting.

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::{Command, Stdio};

/// Upper bound on a single attached image so one paste cannot exhaust RAM.
pub(crate) const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Estimated byte equivalent of one image in context budgeting (~1000 tokens at ~4 B/tok).
pub(crate) const IMAGE_CONTEXT_COST_BYTES: usize = 4096;

pub(crate) const VISION_DISABLED_NOTICE: &str =
    "Visual recognition is turned off for this profile. Add --mmproj <path-to-mmproj.gguf> to extra_args in config.toml, or start your llama-server with --mmproj, to enable image input.";

pub(crate) const VISION_DISABLED_TOOL_ERROR: &str =
    "The model server takes text only (no --mmproj, or vision = false in the profile), so the image was not attached and cannot be inspected visually.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImageAttachment {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

impl ImageAttachment {
    pub(crate) fn new(mime_type: impl Into<String>, bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("Image is empty.".into());
        }
        if bytes.len() > MAX_IMAGE_BYTES {
            let mb = bytes.len() as f64 / (1024.0 * 1024.0);
            let limit = MAX_IMAGE_BYTES / (1024 * 1024);
            return Err(format!(
                "Image is too large ({mb:.1} MB; maximum is {limit} MB)."
            ));
        }
        Ok(Self {
            mime_type: mime_type.into(),
            bytes,
        })
    }

    pub(crate) fn data_url(&self) -> String {
        format!(
            "data:{};base64,{}",
            self.mime_type,
            STANDARD.encode(&self.bytes)
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AttachedImage {
    pub id: u32,
    pub range: Range<usize>,
    pub data: ImageAttachment,
}

/// An image returned by a tool (such as `read_file` on a PNG or an MCP browser screenshot).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ToolImage {
    pub source: String,
    pub data: ImageAttachment,
}

/// User prompt ready to send, carrying display text and any inline image attachments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PromptInput {
    pub text: String,
    pub images: Vec<AttachedImage>,
}

impl PromptInput {
    pub(crate) fn text_only(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            images: Vec::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.images.is_empty()
    }

    pub(crate) fn has_images(&self) -> bool {
        !self.images.is_empty()
    }

    /// Build the OpenAI-compatible `role: "user"` JSON message.
    ///
    /// Plain text prompts keep `"content": "<string>"` for full compatibility.
    /// Prompts with images emit an ordered content-parts array where each
    /// `[Image#N]` label precedes its `image_url` part so the model knows which
    /// image each label refers to and plain-text extraction round-trips cleanly.
    pub(crate) fn user_message(&self) -> Value {
        if self.images.is_empty() {
            return json!({"role": "user", "content": self.text});
        }
        let mut sorted: Vec<&AttachedImage> = self.images.iter().collect();
        sorted.sort_by_key(|img| img.range.start);

        let mut parts = Vec::with_capacity(sorted.len() * 2 + 1);
        let mut cursor = 0_usize;
        for image in sorted {
            let end = clamp_char_boundary(&self.text, image.range.end);
            if end > cursor {
                parts.push(json!({
                    "type": "text",
                    "text": &self.text[cursor..end],
                }));
                cursor = end;
            }
            parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": image.data.data_url(),
                }
            }));
        }
        if cursor < self.text.len() {
            parts.push(json!({
                "type": "text",
                "text": &self.text[cursor..],
            }));
        }
        json!({"role": "user", "content": parts})
    }
}

pub(crate) fn chip_label(id: u32) -> String {
    format!("[Image#{id}]")
}

/// Build the follow-up `role: "user"` multimodal message that delivers tool-returned
/// images right after the `role: "tool"` results of a step.
///
/// Carrying images in a `user` message ensures compatibility with OpenAI Chat
/// Completions and `llama-server` chat templates (such as Qwen4) where `role: "tool"`
/// messages are string-only. The internal `turnq_tool_images` marker is stripped
/// before sending to the model and lets `/resume` avoid rendering synthetic user bubbles.
pub(crate) fn tool_images_message(images: &[ToolImage]) -> Value {
    let mut parts = Vec::with_capacity(images.len() * 2);
    for (idx, image) in images.iter().enumerate() {
        let label = chip_label((idx + 1) as u32);
        parts.push(json!({
            "type": "text",
            "text": format!("Attached image from {}: {label}", image.source),
        }));
        parts.push(json!({
            "type": "image_url",
            "image_url": {
                "url": image.data.data_url(),
            }
        }));
    }
    json!({
        "role": "user",
        "content": parts,
        "turnq_tool_images": true,
    })
}

pub(crate) fn is_tool_image_message(message: &Value) -> bool {
    message.get("turnq_tool_images").and_then(Value::as_bool) == Some(true)
}

/// Extract displayable text from either a plain string or multimodal content array.
pub(crate) fn message_text(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            let mut image_count = 0_u32;
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(chunk) = part.get("text").and_then(Value::as_str) {
                            text.push_str(chunk);
                        }
                    }
                    Some("image_url") => {
                        image_count += 1;
                    }
                    _ => {}
                }
            }
            if !text.is_empty() {
                Some(text)
            } else if image_count > 0 {
                let labels: Vec<String> = (1..=image_count).map(chip_label).collect();
                Some(labels.join(" "))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Count `image_url` parts in a message's `content`.
pub(crate) fn count_images(content: &Value) -> usize {
    content.as_array().map_or(0, |parts| {
        parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("image_url"))
            .count()
    })
}

/// Collapse multimodal `content` arrays to their display text before persisting
/// to `~/.turnq/sessions/*.jsonl`, keeping session files compact and fast to resume.
pub(crate) fn strip_images_for_storage(turn: &[Value]) -> Vec<Value> {
    turn.iter()
        .map(|msg| {
            let mut msg = msg.clone();
            strip_images_in_place(&mut msg);
            msg
        })
        .collect()
}

/// Replace a multimodal `content` array with its plain text representation.
pub(crate) fn strip_images_in_place(message: &mut Value) -> bool {
    let Some(content) = message.get("content") else {
        return false;
    };
    if !content.is_array() {
        return false;
    }
    let replacement = message_text(content).unwrap_or_default();
    message["content"] = json!(replacement);
    true
}

/// Estimate the byte cost of a message value for context budgeting without
/// counting raw base64 image payloads as text tokens.
pub(crate) fn content_context_cost(value: &Value) -> usize {
    let Some(obj) = value.as_object() else {
        return value.to_string().len().saturating_add(8);
    };
    let Some(parts) = obj.get("content").and_then(Value::as_array) else {
        return value.to_string().len().saturating_add(8);
    };
    let mut total = 32_usize;
    for (key, field) in obj {
        if key == "content" {
            continue;
        }
        total = total
            .saturating_add(key.len())
            .saturating_add(field.to_string().len());
    }
    for part in parts {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    total = total.saturating_add(text.len());
                }
            }
            Some("image_url") => {
                total = total.saturating_add(IMAGE_CONTEXT_COST_BYTES);
            }
            _ => {
                total = total.saturating_add(part.to_string().len());
            }
        }
    }
    total
}

/// Locate `[Image#<digits>]` chip spans in a string for visual highlighting.
pub(crate) fn find_chip_ranges(text: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let bytes = text.as_bytes();
    let prefix = b"[Image#";
    let mut i = 0;
    while i + prefix.len() + 2 <= bytes.len() {
        if bytes[i..].starts_with(prefix) {
            let digits_start = i + prefix.len();
            let mut j = digits_start;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > digits_start && j < bytes.len() && bytes[j] == b']' {
                ranges.push(i..j + 1);
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    ranges
}

pub(crate) fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.len() >= 3 && bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.len() >= 6 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

pub(crate) fn is_image_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "heic" | "heif"
    )
}

pub(crate) fn looks_like_image_filename(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        return false;
    }
    is_image_extension(Path::new(trimmed))
}

pub(crate) fn load_file(path: &Path) -> Result<ImageAttachment, String> {
    let meta =
        fs::metadata(path).map_err(|e| format!("Cannot read image {}: {e}.", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a file.", path.display()));
    }
    if meta.len() as usize > MAX_IMAGE_BYTES {
        let mb = meta.len() as f64 / (1024.0 * 1024.0);
        let limit = MAX_IMAGE_BYTES / (1024 * 1024);
        return Err(format!(
            "Image {} is too large ({mb:.1} MB; maximum is {limit} MB).",
            path.display()
        ));
    }
    let bytes =
        fs::read(path).map_err(|e| format!("Cannot read image {}: {e}.", path.display()))?;
    if let Some(mime) = sniff_mime(&bytes) {
        return ImageAttachment::new(mime, bytes);
    }
    #[cfg(target_os = "macos")]
    if is_image_extension(path) {
        let converted = convert_to_png_macos(path)?;
        return ImageAttachment::new("image/png", converted);
    }
    Err(format!(
        "Unsupported image format in {} (use PNG, JPEG, WebP, or GIF).",
        path.display()
    ))
}

#[cfg(target_os = "macos")]
fn convert_to_png_macos(path: &Path) -> Result<Vec<u8>, String> {
    let mut rand = [0u8; 6];
    let _ = getrandom::fill(&mut rand);
    let tmp = env::temp_dir().join(format!("turnq-img-{}.png", crate::hex::encode(&rand)));
    let status = Command::new("/usr/bin/sips")
        .args(["-s", "format", "png"])
        .arg(path)
        .arg("--out")
        .arg(&tmp)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("Cannot convert image {}: {e}.", path.display()))?;
    let result = if status.success() {
        fs::read(&tmp).map_err(|e| format!("Cannot read converted PNG: {e}."))
    } else {
        Err(format!("Cannot convert {} to PNG.", path.display()))
    };
    let _ = fs::remove_file(&tmp);
    let bytes = result?;
    if sniff_mime(&bytes) != Some("image/png") {
        return Err(format!("Cannot decode image {}.", path.display()));
    }
    Ok(bytes)
}

/// If a pasted string consists solely of one or more existing local image file
/// paths (such as files dragged from Finder or copied as paths), return them.
pub(crate) fn parse_pasted_image_paths(text: &str) -> Option<Vec<PathBuf>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Single direct path (handles unescaped paths with spaces like pasted from Finder/scripts).
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        if let Some(path) = resolve_existing_image_path(trimmed) {
            return Some(vec![path]);
        }
    }
    let tokens = split_shell_tokens(trimmed);
    if tokens.is_empty() {
        return None;
    }
    let mut paths = Vec::with_capacity(tokens.len());
    for token in tokens {
        let path = resolve_existing_image_path(&token)?;
        paths.push(path);
    }
    Some(paths)
}

fn resolve_existing_image_path(raw: &str) -> Option<PathBuf> {
    let unquoted = strip_matching_quotes(raw.trim());
    if unquoted.is_empty() {
        return None;
    }
    let decoded = if let Some(rest) = unquoted.strip_prefix("file://") {
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        let decoded = percent_decode(rest);
        if cfg!(windows)
            && decoded.len() >= 3
            && decoded.as_bytes()[0] == b'/'
            && decoded.as_bytes()[1].is_ascii_alphabetic()
            && decoded.as_bytes()[2] == b':'
        {
            decoded[1..].to_owned()
        } else {
            decoded
        }
    } else if let Some(rest) = unquoted.strip_prefix("~/") {
        let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
        let mut p = PathBuf::from(home);
        p.push(rest);
        return check_image_file(p);
    } else {
        unquoted.to_owned()
    };
    let path = PathBuf::from(decoded);
    check_image_file(path)
}

fn check_image_file(path: PathBuf) -> Option<PathBuf> {
    if is_image_extension(&path) && path.is_file() {
        Some(path)
    } else {
        None
    }
}

fn strip_matching_quotes(s: &str) -> &str {
    if s.len() >= 2
        && ((s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

fn split_shell_tokens(input: &str) -> Vec<String> {
    split_shell_tokens_for_platform(input, cfg!(windows))
}

fn split_shell_tokens_for_platform(input: &str, windows: bool) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut chars = input.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(ch) = chars.next() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some('"') if ch == '\\' => {
                if let Some(&next) = chars.peek() {
                    let escapable = if windows {
                        next == '"'
                    } else {
                        matches!(next, '"' | '\\' | '$' | '`')
                    };
                    if escapable {
                        current.push(chars.next().unwrap());
                    } else {
                        current.push(ch);
                    }
                } else {
                    current.push(ch);
                }
            }
            Some(_) => current.push(ch),
            None => match ch {
                '\'' | '"' => quote = Some(ch),
                '\\' => {
                    if windows {
                        if let Some(&next) = chars.peek() {
                            if matches!(next, ' ' | '\t' | '"' | '\'') {
                                current.push(chars.next().unwrap());
                            } else {
                                current.push(ch);
                            }
                        } else {
                            current.push(ch);
                        }
                    } else if let Some(next) = chars.next() {
                        current.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !current.is_empty() {
                        tokens.push(std::mem::take(&mut current));
                    }
                }
                _ => current.push(ch),
            },
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn clamp_char_boundary(text: &str, index: usize) -> usize {
    let mut i = index.min(text.len());
    while i > 0 && !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY_PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";

    #[test]
    fn prompt_input_builds_ordered_multimodal_parts_and_roundtrips_text() {
        let prompt = PromptInput {
            text: "Sprawdz mi co jest na [Image#1] i [Image#2]".into(),
            images: vec![
                AttachedImage {
                    id: 1,
                    range: 22..31,
                    data: ImageAttachment::new("image/png", TINY_PNG.to_vec()).unwrap(),
                },
                AttachedImage {
                    id: 2,
                    range: 34..43,
                    data: ImageAttachment::new("image/jpeg", vec![0xFF, 0xD8, 0xFF, 0xE0]).unwrap(),
                },
            ],
        };
        let msg = prompt.user_message();
        assert_eq!(msg["role"], "user");
        let parts = msg["content"].as_array().unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "Sprawdz mi co jest na [Image#1]");
        assert_eq!(parts[1]["type"], "image_url");
        assert!(parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
        assert_eq!(parts[2]["type"], "text");
        assert_eq!(parts[2]["text"], " i [Image#2]");
        assert_eq!(parts[3]["type"], "image_url");
        assert!(parts[3]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/jpeg;base64,"));
        assert_eq!(
            message_text(&msg["content"]).as_deref(),
            Some("Sprawdz mi co jest na [Image#1] i [Image#2]")
        );
        assert_eq!(count_images(&msg["content"]), 2);
    }

    #[test]
    fn context_cost_does_not_count_raw_base64_payload_as_text() {
        let big_png = {
            let mut v = TINY_PNG.to_vec();
            v.resize(500_000, 0x42);
            v
        };
        let prompt = PromptInput {
            text: "Check [Image#1]".into(),
            images: vec![AttachedImage {
                id: 1,
                range: 6..15,
                data: ImageAttachment::new("image/png", big_png).unwrap(),
            }],
        };
        let msg = prompt.user_message();
        let cost = content_context_cost(&msg);
        assert!(cost < 10_000, "expected ~4KB cost, got {cost}");
        assert!(cost >= IMAGE_CONTEXT_COST_BYTES);
    }

    #[test]
    fn strip_images_for_storage_collapses_multimodal_array_to_display_text() {
        let prompt = PromptInput {
            text: "Look at [Image#1]".into(),
            images: vec![AttachedImage {
                id: 1,
                range: 8..17,
                data: ImageAttachment::new("image/png", TINY_PNG.to_vec()).unwrap(),
            }],
        };
        let turn = vec![
            prompt.user_message(),
            json!({"role": "assistant", "content": "I see it."}),
        ];
        let stored = strip_images_for_storage(&turn);
        assert_eq!(stored[0]["content"], "Look at [Image#1]");
        assert_eq!(stored[1]["content"], "I see it.");
    }

    #[test]
    fn find_chip_ranges_matches_only_valid_image_chips() {
        let text = "Sprawdz [Image#1] i [Image#23] ale nie [Image#] ani [Image#x]";
        let ranges = find_chip_ranges(text);
        let found: Vec<&str> = ranges.into_iter().map(|r| &text[r]).collect();
        assert_eq!(found, vec!["[Image#1]", "[Image#23]"]);
    }

    #[test]
    fn parse_pasted_image_paths_handles_escaped_quoted_and_file_urls() {
        let dir = env::temp_dir().join(format!("turnq-img-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let one = dir.join("shot one.png");
        let two = dir.join("shot_two.jpg");
        fs::write(&one, TINY_PNG).unwrap();
        fs::write(&two, [0xFF, 0xD8, 0xFF, 0xE0]).unwrap();

        let escaped = one.display().to_string().replace(' ', "\\ ");
        assert_eq!(parse_pasted_image_paths(&escaped), Some(vec![one.clone()]));
        assert_eq!(
            parse_pasted_image_paths(&format!("'{}' \"{}\"", one.display(), two.display())),
            Some(vec![one.clone(), two.clone()])
        );
        let url = format!("file://{}", one.display().to_string().replace(' ', "%20"));
        assert_eq!(parse_pasted_image_paths(&url), Some(vec![one.clone()]));
        assert_eq!(parse_pasted_image_paths("hello world"), None);
        assert_eq!(parse_pasted_image_paths("/nonexistent/image.png"), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_shell_tokens_preserves_windows_backslashes_while_unescaping_spaces() {
        let escaped = r"C:\Users\RUNNER~1\AppData\Local\Temp\shot\ one.png";
        assert_eq!(
            split_shell_tokens_for_platform(escaped, true),
            vec![r"C:\Users\RUNNER~1\AppData\Local\Temp\shot one.png"]
        );
        let quoted = r#"'C:\Users\a\shot one.png' "C:\Users\a\shot_two.jpg""#;
        assert_eq!(
            split_shell_tokens_for_platform(quoted, true),
            vec![r"C:\Users\a\shot one.png", r"C:\Users\a\shot_two.jpg"]
        );
    }
}
