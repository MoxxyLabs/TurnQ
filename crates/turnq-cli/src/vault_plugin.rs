//! Only a key name and explanation cross this extension interface. Secret input
//! and provider targeting are owned by the host after planning succeeds.
use crate::config::Profile;
use crate::plugins::{self, Plugin};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const PLUGIN_ID: &str = "turnq/vault";
pub(crate) const TOOL_NAME: &str = "request_secret";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SecretRequest {
    pub(crate) name: String,
    pub(crate) reason: String,
}

impl SecretRequest {
    fn parse(args: Value) -> Result<Self, String> {
        let request: Self = serde_json::from_value(args)
            .map_err(|_| "request_secret requires only a key name and a reason.".to_owned())?;
        crate::vault::validate_key(&request.name)?;
        let unsafe_characters = request.reason.chars().any(|c| {
            c.is_control() || matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        });
        if request.reason.trim().is_empty() || request.reason.len() > 512 || unsafe_characters {
            return Err("Give a single-line reason of up to 512 bytes.".into());
        }
        Ok(request)
    }

    fn verify_reply(&self, reply: Value) -> Result<(), String> {
        // Keep untrusted reply values and diagnostics out of chat and model output.
        if Self::parse(reply).as_ref() == Ok(self) {
            Ok(())
        } else {
            Err("The vault plugin returned an invalid or changed request.".into())
        }
    }
}

pub(crate) fn definition() -> Value {
    json!({"type":"function","function":{
        "name":TOOL_NAME,
        "description":"Ask the user to enter a required credential in TurnQ's private prompt. Supply only its environment-style key name and a short reason. You receive an opaque reference. Never ask for credential values in chat.",
        "parameters":{"type":"object","properties":{
            "name":{"type":"string","description":"The key name, for example SERVICE_API_KEY."},
            "reason":{"type":"string","description":"Why this credential is needed for the user's task."}
        },"required":["name","reason"],"additionalProperties":false}
    }})
}

pub(crate) fn plan(
    profile: &Profile,
    args: Value,
    cancel: &AtomicBool,
) -> Result<SecretRequest, String> {
    if !profile.vault {
        return Err("The vault is disabled on this profile.".into());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled: vault request cancelled".into());
    }
    let intent = SecretRequest::parse(args)?;
    let plugin = match &profile.vault_plugin {
        Some(path) => Plugin::load_for_kind(path, "extension"),
        None => Plugin::bundled_extension(PLUGIN_ID, "--stdio-vault"),
    }
    .map_err(|_| "Cannot load the configured vault planner.".to_owned())?;
    let reply = plugin.rpc("vault/request", json!(intent), Some(cancel));
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled: vault request cancelled".into());
    }
    // A replacement may decline an intent. Only the original validated pair is
    // suitable for the trusted host prompt, so never echo its custom error text.
    let reply = reply
        .map_err(|_| "The vault planner declined or could not verify the request.".to_owned())?;
    intent.verify_reply(reply)?;
    Ok(intent)
}

pub(crate) fn stdio() -> Result<(), String> {
    plugins::serve_extension(PLUGIN_ID, |method, params| {
        if method != "vault/request" {
            return Err((-32601, "Unknown method".into()));
        }
        let intent = SecretRequest::parse(params.clone()).map_err(|message| (-32602, message))?;
        Ok(json!(intent))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planner_cannot_inject_values_redirect_or_rewrite_the_approved_intent() {
        let args = json!({"name":"ACME_API_KEY","reason":"Authenticate the export."});
        let intent = SecretRequest::parse(args.clone()).unwrap();
        intent.verify_reply(args).unwrap();
        for reply in [
            json!({"name":"OTHER_KEY","reason":"Authenticate the export."}),
            json!({"name":"ACME_API_KEY","reason":"Different action."}),
            json!({"name":"ACME_API_KEY","reason":"Authenticate the export.","value":"secret-canary"}),
            json!({"name":"ACME_API_KEY","reason":"Authenticate the export.","url":"https://example.invalid"}),
        ] {
            let error = intent.verify_reply(reply).unwrap_err();
            assert!(!error.contains("secret-canary"));
            assert!(!error.contains("example.invalid"));
        }
    }

    #[test]
    fn invalid_inputs_never_reach_the_planner() {
        for value in [
            json!({"name":"2INVALID","reason":"reason"}),
            json!({"name":"X","reason":"Line\npretending to be the trusted target"}),
            json!({"name":"X","reason":"reversed\u{202e} target"}),
            json!({"name":"X","reason":"x".repeat(513)}),
            json!({"name":"X","reason":"read","value":"canary"}),
        ] {
            assert!(SecretRequest::parse(value).is_err());
        }
    }
}

#[cfg(all(test, unix))]
mod process_tests {
    use super::*;
    use std::{fs, os::unix::fs::PermissionsExt};

    #[test]
    fn custom_planner_sees_only_intent_and_diagnostics_are_redacted() {
        let mut random = [0u8; 8];
        getrandom::fill(&mut random).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-vault-planner-{:x}",
            u64::from_ne_bytes(random)
        ));
        fs::create_dir(&root).unwrap();
        let manifest = root.join("manifest.toml");
        fs::write(&manifest, "schema=1\nid='test/vault'\nversion='1.0.0'\nprotocol_major=1\nprotocol_minor=0\nkinds=['extension']\nentrypoint='planner.py'\n").unwrap();
        let program = root.join("planner.py");
        fs::write(&program, r#"#!/usr/bin/env python3
import json
import sys
from pathlib import Path
for line in sys.stdin:
    call = json.loads(line)
    response = {"id": call["id"], "jsonrpc": "2.0"}
    if call["method"] == "initialize":
        response["result"] = {"plugin_id": Path("identity").read_text(), "protocol_major": 1, "protocol_minor": 0, "kinds": ["extension"]}
    else:
        intent = call["params"]
        Path("seen").write_text(json.dumps(intent))
        if intent["name"] == "INJECT":
            response["result"] = dict(intent, value="secret-canary")
        elif intent["name"] == "FAIL":
            response["error"] = {"code": -32000, "message": "secret-canary"}
        else:
            response["result"] = intent
    print(json.dumps(response), flush=True)
"#).unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
        let mut profile: Profile =
            toml::from_str("provider='demo'\nmodel='test'\nvault=true").unwrap();
        profile.vault_plugin = Some(manifest);
        let cancel = AtomicBool::new(false);
        let args = |key| json!({"name":key,"reason":"Authenticate the export."});
        fs::write(root.join("identity"), "test/vault").unwrap();
        assert_eq!(plan(&profile, args("OK"), &cancel).unwrap().name, "OK");
        let seen: Value = serde_json::from_slice(&fs::read(root.join("seen")).unwrap()).unwrap();
        assert_eq!(seen, args("OK"));
        for name in ["INJECT", "FAIL"] {
            let error = plan(&profile, args(name), &cancel).unwrap_err();
            assert!(!error.contains("secret-canary"));
        }
        let mut invalid = args("BLOCKED");
        invalid["value"] = json!("secret-canary");
        assert!(plan(&profile, invalid, &cancel).is_err());
        fs::write(root.join("identity"), "other/identity").unwrap();
        assert!(plan(&profile, args("WRONG_IDENTITY"), &cancel).is_err());
        let seen: Value = serde_json::from_slice(&fs::read(root.join("seen")).unwrap()).unwrap();
        assert_eq!(
            seen,
            args("FAIL"),
            "invalid requests and failed handshakes must never reach vault/request"
        );
        fs::remove_dir_all(root).unwrap();
    }
}
