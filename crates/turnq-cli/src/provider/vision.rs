use serde_json::{json, Value};

use super::Error;

pub(super) enum Part<'a> {
    Text(&'a str),
    Image {
        url: &'a str,
        mime: &'a str,
        data: &'a str,
    },
}

pub(super) fn parts(content: &Value) -> Result<Vec<Part<'_>>, Error> {
    let invalid = || Error::protocol("The conversation contains an invalid user content block.");
    if let Some(text) = content.as_str() {
        return Ok(vec![Part::Text(text)]);
    }
    content
        .as_array()
        .ok_or_else(invalid)?
        .iter()
        .map(|block| match block["type"].as_str() {
            Some("text") => Ok(Part::Text(block["text"].as_str().ok_or_else(invalid)?)),
            Some("image_url") => {
                let url = block["image_url"]["url"].as_str().ok_or_else(invalid)?;
                let (mime, data) = url
                    .strip_prefix("data:")
                    .and_then(|value| value.split_once(";base64,"))
                    .ok_or_else(invalid)?;
                Ok(Part::Image { url, mime, data })
            }
            _ => Err(invalid()),
        })
        .collect()
}

impl Part<'_> {
    pub(super) fn responses(&self) -> Value {
        match self {
            Self::Text(text) => json!({"type":"input_text","text":text}),
            Self::Image { url, .. } => json!({"type":"input_image","image_url":url}),
        }
    }

    pub(super) fn anthropic(&self) -> Value {
        match self {
            Self::Text(text) => json!({"type":"text","text":text}),
            Self::Image { mime, data, .. } => {
                json!({"type":"image","source":{"type":"base64","media_type":mime,"data":data}})
            }
        }
    }
}
