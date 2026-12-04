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
    if lower.trim() == "compute error." {
        return Some(Error::new(
            "engine_compute",
            "The engine could not compute a reply. This usually means the GPU ran out of memory.",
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
}
