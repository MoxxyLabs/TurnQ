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
            "context_length_exceeded" | "exceed_context_size_error" => {
                let mut limit = Error::new("context_limit", "The model context limit was reached. Use /compact or shorten the prompt.");
                limit.prompt_tokens = prompt_tokens(error);
                limit
            }
            "model_not_found" => Error::new("endpoint_or_model", "Check the model ID and endpoint in the active profile."),
            "invalid_api_key" | "authentication_error" => Error::new("auth", "Provider rejected authentication. Check the credentials for the active profile."),
            "unsupported_parameter" | "unsupported_value" => detail.unwrap_or_else(|| Error::new("provider_configuration", "The provider rejected a model setting. Check the active profile's generation options.")),
            _ => continue,
        };
        return Some(diagnostic);
    }
    detail
}

/// llama.cpp names the size of the prompt it rejected, in a field and in the message.
fn prompt_tokens(error: &Value) -> Option<u64> {
    error["n_prompt_tokens"].as_u64().or_else(|| {
        let sized = error["message"].as_str()?.strip_prefix("request (")?;
        sized.split(' ').next()?.parse().ok()
    })
}

fn credits() -> Error {
    Error::new("insufficient_credits", "The provider reports insufficient credits or billing quota. Check the account balance and spending limit, or switch profiles.")
}

pub(super) fn message(text: &str) -> Option<Error> {
    let lower = text.to_ascii_lowercase();
    // llama.cpp reports a failed GPU computation this way. Its backend stays
    // unusable afterwards, so the caller has to restart the engine.
    if lower.trim() == "compute error."
        || lower.contains("out of memory")
        || lower.contains("failed to allocate")
    {
        return Some(Error::new(
            "engine_compute",
            "The engine could not compute a reply. This usually means the GPU ran out of memory.",
        ));
    }
    if lower.contains("loading model") || lower.contains("model is loading") {
        return Some(Error::new(
            "engine_loading",
            "The local model is still loading into memory. Try again in a moment.",
        ));
    }
    if lower.contains("slot unavailable")
        || lower.contains("no available slot")
        || lower.contains("server is busy")
    {
        return Some(Error::new(
            "engine_busy",
            "The local model engine is busy with another request. Try again in a moment.",
        ));
    }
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
    } else {
        None
    }
}

/// Extract a concise, user-safe reason from a structured JSON error payload
/// so users see the real cause instead of a vague "internal/server error".
pub(super) fn safe_reason(error: &Value) -> Option<String> {
    let raw = error["message"].as_str().or_else(|| error.as_str())?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    if [
        "bearer ",
        "sk-",
        "api_key",
        "api key",
        "authorization",
        "secret",
        "password",
        "token=",
    ]
    .iter()
    .any(|sensitive| lower.contains(sensitive))
    {
        return None;
    }
    let mut cleaned = raw;
    for prefix in [
        "internal server error:",
        "internal error:",
        "server error:",
        "error:",
    ] {
        if let Some(rest) = cleaned.get(..prefix.len()) {
            if rest.eq_ignore_ascii_case(prefix) {
                cleaned = cleaned[prefix.len()..].trim();
            }
        }
    }
    let compact: String = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let compact_lower = compact.to_ascii_lowercase();
    if compact.is_empty()
        || matches!(
            compact_lower.as_str(),
            "internal error"
                | "internal error."
                | "internal server error"
                | "internal server error."
                | "server error"
                | "server error."
                | "unknown error"
                | "unknown error."
        )
    {
        return None;
    }
    let mut out = String::new();
    for (idx, ch) in compact.chars().enumerate() {
        if idx >= 200 {
            out.push('…');
            break;
        }
        if !ch.is_control() {
            out.push(ch);
        }
    }
    (!out.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classifies_known_engine_errors_without_echoing_their_text() {
        for (error, code) in [
            (
                json!({"type":"exceed_context_size_error","message":"request (9000 tokens) exceeds the available context size (8192 tokens)"}),
                "context_limit",
            ),
            (
                json!({"code":"unsupported_value","message":"Bad value for the selected deployment."}),
                "provider_configuration",
            ),
            (
                json!({"code":500,"message":"Compute error.","type":"server_error"}),
                "engine_compute",
            ),
        ] {
            let detail = error["message"].as_str().unwrap().to_owned();
            let error = classify(&error).unwrap();
            assert_eq!(error.code, code);
            assert!(!error.message.contains(&detail));
        }
    }

    #[test]
    fn a_rejected_prompt_carries_the_engines_token_count() {
        for (error, tokens) in [
            (
                json!({"type":"exceed_context_size_error","message":"request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it"}),
                Some(9000),
            ),
            (
                json!({"type":"exceed_context_size_error","message":"too long","n_prompt_tokens":4100,"n_ctx":4096}),
                Some(4100),
            ),
            (
                json!({"code":"context_length_exceeded","message":"This model's maximum context length is 8192 tokens."}),
                None,
            ),
        ] {
            let error = classify(&error).unwrap();
            assert_eq!(error.code, "context_limit");
            assert_eq!(error.prompt_tokens, tokens);
        }
    }

    #[test]
    fn safe_reason_strips_internal_prefix_and_filters_generic_or_sensitive_messages() {
        assert_eq!(
            safe_reason(&json!({"message": "Internal error: Failed to parse tool call at pos 12"})),
            Some("Failed to parse tool call at pos 12".to_owned())
        );
        assert_eq!(
            safe_reason(&json!({"message": "Internal Server Error"})),
            None
        );
        assert_eq!(
            safe_reason(&json!({"message": "Invalid Bearer sk-secret-token"})),
            None
        );
    }
}
