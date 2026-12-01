use super::Error;
use serde_json::Value;

// Classify only known signals. Provider messages may echo prompts or credentials.
pub(super) fn classify(error: &Value) -> Option<Error> {
    let detail = error["message"]
        .as_str()
        .or_else(|| error.as_str())
        .and_then(message);
    for key in ["code", "type"] {
        let diagnostic = match error[key].as_str().unwrap_or_default() {
            "insufficient_quota" | "insufficient_credits" | "billing_hard_limit_reached"
            | "billing_error" => credits(),
            "rate_limit_exceeded" | "rate_limit_error" => Error::new("rate_limited", "Provider rate limit reached. Retry after the limit resets."),
            "context_length_exceeded" => Error::new("context_limit", "The model context limit was reached. Use /compact or shorten the prompt."),
            "model_not_found" => Error::new("endpoint_or_model", "Check the model ID and endpoint in the active profile."),
            "invalid_api_key" | "authentication_error" => Error::new("auth", "Provider rejected authentication. Check the credentials for the active profile."),
            "unsupported_parameter" | "unsupported_value" => detail.unwrap_or_else(|| Error::new("provider_configuration", "The provider rejected a model setting. Check the active profile's generation options.")),
            _ => continue,
        };
        return Some(diagnostic);
    }
    detail
}

fn credits() -> Error {
    Error::new("insufficient_credits", "The provider reports insufficient credits or billing quota. Check the account balance and spending limit, or switch profiles.")
}

pub(super) fn message(text: &str) -> Option<Error> {
    let lower = text.to_ascii_lowercase();
    if [
        "credit balance is too low",
        "insufficient credits",
        "not enough credits",
        "insufficient_quota",
        "exceeded your current quota",
        "out of credits",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
    {
        Some(credits())
    } else if [
        "does not support image",
        "image_url is only supported",
        "image input is not supported",
        "does not support vision",
        "image inputs are not supported",
        "image input is unsupported",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
    {
        Some(Error::new("images_unsupported", "The selected model does not support image input. Choose a vision-capable model or remove the images."))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn provider_detail_refines_generic_parameter_errors() {
        for (detail, code) in [
            (
                "This model does not support image inputs.",
                "images_unsupported",
            ),
            (
                "Bad value for the selected deployment.",
                "provider_configuration",
            ),
        ] {
            let error = classify(&json!({"code":"unsupported_value","message":detail})).unwrap();
            assert_eq!(error.code, code);
            assert!(!error.message.contains(detail));
        }
    }
}
