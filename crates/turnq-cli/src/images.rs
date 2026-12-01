use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

/// Original clipboard bytes, owned by one draft until its markers are submitted.
#[derive(Clone, Debug)]
pub struct ImageAttachment {
    pub id: usize,
    pub mime: &'static str,
    pub bytes: Vec<u8>,
}

/// Build ordered Chat Completions content. Only markers with a matching
/// attachment represent images. A marker typed into a fresh draft is text.
pub(crate) fn content(text: &str, images: &[ImageAttachment]) -> Result<Value, &'static str> {
    if images.is_empty() {
        return Ok(json!(text));
    }
    let mut positions = Vec::with_capacity(images.len());
    for image in images {
        let marker = format!("[Image#{}]", image.id);
        let start = text.find(&marker).ok_or("A prompt hook removed an image marker. Keep each attached image marker in the transformed prompt.")?;
        if text[start + marker.len()..].contains(&marker) {
            return Err("A prompt hook duplicated an image marker. Keep each attached image marker exactly once.");
        }
        positions.push((start, marker.len(), image));
    }
    positions.sort_unstable_by_key(|(start, _, _)| *start);
    let mut parts = Vec::new();
    let mut offset = 0;
    for (start, len, image) in positions {
        if start > offset {
            parts.push(json!({"type":"text", "text": &text[offset..start]}));
        }
        let url = format!(
            "data:{};base64,{}",
            image.mime,
            STANDARD.encode(&image.bytes)
        );
        parts.push(json!({"type":"image_url", "image_url":{"url":url}}));
        offset = start + len;
    }
    if offset < text.len() {
        parts.push(json!({"type":"text", "text": &text[offset..]}));
    }
    Ok(Value::Array(parts))
}

pub(crate) fn has_images(message: &Value) -> bool {
    message["role"] == "user" && message["content"].is_array()
}

/// Estimate costs independently of the size of the base64 transport encoding.
/// Actual tokenization depends on model, dimensions and provider resizing.
pub(crate) const ESTIMATED_IMAGE_TOKENS: usize = 1568;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_attached_markers_become_images_and_follow_text_order() {
        let image = |id, byte| ImageAttachment {
            id,
            mime: "image/png",
            bytes: vec![byte],
        };
        let images = [image(1, 0), image(2, 1)];
        assert_eq!(
            content("α [Image#2] then [Image#1] or [Image#7]", &images).unwrap(),
            json!([
                {"type":"text","text":"α "},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AQ=="}},
                {"type":"text","text":" then "},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
                {"type":"text","text":" or [Image#7]"}
            ])
        );
        assert_eq!(content("[Image#1]", &[]).unwrap(), "[Image#1]");
        assert!(content("removed by a hook", &images).is_err());
        assert!(content("[Image#1] repeated [Image#1] [Image#2]", &images).is_err());
    }
}
