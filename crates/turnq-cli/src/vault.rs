//! Volatile, profile-scoped credentials. References are identifiers, never bearer tokens.
use crate::provider::{Backend, Error};
use crate::session::Selection;
use reqwest::header::{HeaderValue, AUTHORIZATION};
use serde::Serialize;
use std::collections::BTreeMap;
use zeroize::Zeroizing;

const MAX_ENTRIES: usize = 128;
pub(crate) const MAX_SECRET: usize = 16 * 1024;

/// Move-only, zeroized on drop. Deliberately has no Display, Debug or Serialize.
pub(crate) struct Secret(Zeroizing<String>);
impl Secret {
    pub(crate) fn new(value: String) -> Self {
        Self(Zeroizing::new(value))
    }
}

#[derive(Serialize)]
pub(crate) struct EntryInfo {
    pub(crate) key: String,
    pub(crate) reference: String,
    pub(crate) provider_auth: bool,
}

struct Entry {
    reference: String,
    secret: Secret,
}

#[derive(Default)]
pub(crate) struct Vault {
    // (profile alias, destination fingerprint, variable name)
    entries: BTreeMap<(String, String, String), Entry>,
}

pub(crate) fn validate_key(name: &str) -> Result<(), String> {
    if name.len() <= 128 && crate::provider::valid_env_name(name) {
        Ok(())
    } else {
        Err("Use a variable name of up to 128 ASCII letters, digits or underscores, starting with a letter or underscore.".into())
    }
}

fn auth_name(backend: &Backend) -> Option<&str> {
    match backend {
        Backend::OpenAi { api_key_env, .. } => api_key_env.as_deref(),
        Backend::OpenAiResponses { api_key_env, .. } | Backend::Anthropic { api_key_env, .. } => {
            Some(api_key_env)
        }
        _ => None,
    }
}

pub(crate) fn provider_auth(current: &Selection<'_>, key: &str) -> bool {
    auth_name(&current.backend) == Some(key)
}

pub(crate) fn purpose(current: &Selection<'_>, key: &str) -> String {
    if provider_auth(current, key) {
        format!(
            "TurnQ will use {key} as the API credential for profile {:?} at {}.",
            current.name,
            current.profile.destination()
        )
    } else {
        format!(
            "TurnQ will store {key} as a reference-only value for profile {:?} at {}.",
            current.name,
            current.profile.destination()
        )
    }
}

fn scope(current: &Selection<'_>, name: &str) -> (String, String, String) {
    (
        current.name.into(),
        crate::snapshots::destination(current),
        name.into(),
    )
}

impl Vault {
    pub(crate) fn set(
        &mut self,
        current: &Selection<'_>,
        key: &str,
        secret: Secret,
    ) -> Result<String, String> {
        validate_key(key)?;
        if secret.0.is_empty() || secret.0.len() > MAX_SECRET {
            return Err("Enter a nonempty secret of at most 16 KiB.".into());
        }
        if provider_auth(current, key) && !secret.0.bytes().all(|b| matches!(b, b'!'..=b'~')) {
            return Err(
                "The API credential must contain printable ASCII characters without spaces.".into(),
            );
        }
        let scope = scope(current, key);
        if self.entries.len() >= MAX_ENTRIES && !self.entries.contains_key(&scope) {
            return Err("The session vault is full. Forget an entry before adding another.".into());
        }
        let mut nonce = [0; 16];
        getrandom::fill(&mut nonce).map_err(|_| "Cannot create a secure vault reference.")?;
        let reference = format!("vault://{:032x}", u128::from_be_bytes(nonce));
        self.entries.insert(
            scope,
            Entry {
                reference: reference.clone(),
                secret,
            },
        );
        Ok(reference)
    }

    pub(crate) fn list(&self, current: &Selection<'_>) -> Vec<EntryInfo> {
        let target = crate::snapshots::destination(current);
        self.entries
            .iter()
            .filter(|((profile, destination, _), _)| {
                profile == current.name && destination == &target
            })
            .map(|((_, _, key), entry)| EntryInfo {
                key: key.clone(),
                reference: entry.reference.clone(),
                provider_auth: provider_auth(current, key),
            })
            .collect()
    }

    pub(crate) fn forget(&mut self, current: &Selection<'_>, key: &str) -> bool {
        self.entries.remove(&scope(current, key)).is_some()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn permitted_for(
        &self,
        current: &Selection<'_>,
        mode: crate::session::WorkMode,
        policy: Option<&crate::managed_policy::Policy>,
    ) -> Option<&Self> {
        (mode != crate::session::WorkMode::Managed
            || auth_name(&current.backend)
                .is_some_and(|key| policy.is_some_and(|rules| rules.permits_vault(key))))
        .then_some(self)
    }

    /// The HTTP transport receives a capability to attach one credential. It
    /// cannot ask for arbitrary entries by name or by a model-supplied reference.
    pub(crate) fn authorization(&self, current: &Selection<'_>) -> Option<Authorization<'_>> {
        let key = auth_name(&current.backend)?;
        let entry = self.entries.get(&scope(current, key))?;
        Some(Authorization {
            secret: &entry.secret,
            anthropic: matches!(&current.backend, Backend::Anthropic { .. }),
        })
    }
}

pub(crate) struct Authorization<'a> {
    secret: &'a Secret,
    anthropic: bool,
}

impl Authorization<'_> {
    pub(crate) fn apply(
        &self,
        request: reqwest::RequestBuilder,
    ) -> Result<reqwest::RequestBuilder, Error> {
        let mut bearer;
        let (header, bytes) = if self.anthropic {
            ("x-api-key", self.secret.0.as_bytes())
        } else {
            bearer = Zeroizing::new(String::with_capacity(7 + self.secret.0.len()));
            bearer.push_str("Bearer ");
            bearer.push_str(&self.secret.0);
            (AUTHORIZATION.as_str(), bearer.as_bytes())
        };
        let mut value = HeaderValue::from_bytes(bytes)
            .map_err(|_| Error::new("auth", "Invalid stored API credential."))?;
        value.set_sensitive(true);
        Ok(request.header(header, value))
    }
}

impl<'a> Authorization<'a> {
    pub(crate) fn response_guard(&self) -> ResponseGuard<'a> {
        let bytes = self.secret.0.as_bytes();
        let mut fallback = vec![0; bytes.len()];
        let mut n = 0;
        for i in 1..bytes.len() {
            while n != 0 && bytes[n] != bytes[i] {
                n = fallback[n - 1];
            }
            if bytes[n] == bytes[i] {
                n += 1;
            }
            fallback[i] = n;
        }
        ResponseGuard {
            secret: self.secret,
            fallback,
            partial: [0; 3],
            reflected: false,
        }
    }
}

/// A server can echo an auth header across SSE deltas. Delay only a suffix
/// matching a credential prefix, independently for answer and reasoning streams.
pub(crate) struct ResponseGuard<'a> {
    secret: &'a Secret,
    fallback: Vec<usize>,
    partial: [usize; 3],
    reflected: bool,
}

impl ResponseGuard<'_> {
    pub(crate) fn forward(
        &mut self,
        delta: crate::provider::StreamDelta<'_>,
        emit: &mut impl FnMut(crate::provider::StreamDelta<'_>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        use crate::provider::StreamDelta::*;
        let (channel, text) = match delta {
            Text(t) => (0, t),
            ReasoningDelta(t) => (1, t),
            ReasoningSummary(t) => (2, t),
            ReasoningStarted => return emit(ReasoningStarted),
        };
        let key = self.secret.0.as_bytes();
        let old = self.partial[channel];
        let mut matched = old;
        for &byte in text.as_bytes() {
            while matched != 0 && key[matched] != byte {
                matched = self.fallback[matched - 1];
            }
            if key[matched] == byte {
                matched += 1;
            }
            if matched == key.len() {
                self.reflected = true;
                return Err(std::io::Error::other(
                    "Credential reflected in provider response.",
                ));
            }
        }
        self.partial[channel] = matched;
        let safe = old + text.len() - matched;
        send_delta(channel, &self.secret.0[..old.min(safe)], emit)?;
        send_delta(channel, &text[..safe.saturating_sub(old)], emit)
    }

    pub(crate) fn finish(
        self,
        result: Result<crate::provider::Completion, Error>,
        emit: &mut impl FnMut(crate::provider::StreamDelta<'_>) -> std::io::Result<()>,
    ) -> Result<crate::provider::Completion, Error> {
        let refused = || {
            Error::new(
                "provider_protocol",
                "The provider reflected a credential in its response.",
            )
        };
        if self.reflected {
            return Err(refused());
        }
        let completion = result.map_err(|mut error| {
            if error
                .retry_after
                .as_deref()
                .is_some_and(|v| v.contains(self.secret.0.as_str()))
                || error.message.contains(self.secret.0.as_str())
            {
                error.retry_after = None;
                error.message = "The authenticated request failed.".into();
            }
            error
        })?;
        let sensitive = |v: &serde_json::Value| contains_credential(v, &self.secret.0);
        if completion.tool_calls.iter().any(|call| {
            sensitive(call)
                || call["function"]["arguments"]
                    .as_str()
                    .and_then(|wire| serde_json::from_str::<serde_json::Value>(wire).ok())
                    .as_ref()
                    .is_some_and(sensitive)
        }) || completion.usage.as_ref().is_some_and(sensitive)
            || completion.native_assistant.as_ref().is_some_and(sensitive)
        {
            return Err(refused());
        }
        for (channel, length) in self.partial.into_iter().enumerate() {
            send_delta(channel, &self.secret.0[..length], emit)
                .map_err(|_| Error::new("output", "Could not write model output."))?;
        }
        Ok(completion)
    }
}

fn send_delta(
    channel: usize,
    text: &str,
    emit: &mut impl FnMut(crate::provider::StreamDelta<'_>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use crate::provider::StreamDelta::*;
    if text.is_empty() {
        return Ok(());
    }
    emit(match channel {
        0 => Text(text),
        1 => ReasoningDelta(text),
        _ => ReasoningSummary(text),
    })
}

fn contains_credential(value: &serde_json::Value, key: &str) -> bool {
    use serde_json::Value;
    match value {
        Value::String(s) => s.contains(key),
        Value::Object(o) => o
            .iter()
            .any(|(name, v)| name.contains(key) || contains_credential(v, key)),
        Value::Array(values) => values.iter().any(|v| contains_credential(v, key)),
        Value::Number(n) => n.to_string() == key,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::provider::{Completion, StreamDelta};

    fn config(url: &str) -> Config {
        let text=format!("schema=1\n[profiles.api]\nprovider='openai-compatible'\nmodel='test'\nbase_url='{url}'\napi_key_env='TOKEN'");
        Config::from_toml("settings.toml".into(), &text).unwrap()
    }

    #[test]
    fn references_are_scoped_replaced_and_cleared_without_serializing_values() {
        let a = config("https://a.example.test/v1");
        let b = config("https://b.example.test/v1");
        let primary = Selection::new(&a, "api").unwrap();
        let other = Selection::new(&b, "api").unwrap();
        let mut vault = Vault::default();
        const TOKEN: &str = "never-export-this-test-key";
        let first = vault
            .set(&primary, "TOKEN", Secret::new(TOKEN.into()))
            .unwrap();
        assert!(first.starts_with("vault://"));
        assert!(vault
            .set(&primary, "TOKEN", Secret::new("bad\nheader".into()))
            .is_err());
        assert_eq!(vault.list(&primary)[0].reference, first);
        let second = vault
            .set(&primary, "TOKEN", Secret::new(TOKEN.into()))
            .unwrap();
        assert_ne!(first, second);
        vault
            .set(
                &primary,
                "REFERENCE_ONLY",
                Secret::new("some other secret".into()),
            )
            .unwrap();
        assert!(!serde_json::to_string(&vault.list(&primary))
            .unwrap()
            .contains(TOKEN));
        assert!(!vault.list(&primary)[0].provider_auth);
        assert!(vault.list(&other).is_empty() && vault.authorization(&other).is_none());
        assert!(!vault.forget(&other, "TOKEN"));
        vault.clear();
        assert!(vault.authorization(&primary).is_none());
    }

    #[test]
    fn managed_auth_requires_an_explicit_key_grant_even_for_existing_secrets() {
        use crate::managed_policy::Policy;
        use crate::session::WorkMode;
        use std::io::Write;

        let mut cfg = config("https://a.example.test/v1");
        let mut random = [0; 16];
        getrandom::fill(&mut random).unwrap();
        let path = std::env::temp_dir().join(format!(
            "turnq-vault-policy-{:032x}.toml",
            u128::from_be_bytes(random)
        ));
        let (mut file, _cleanup) = crate::setup::exclusive_file(path.clone()).unwrap();
        file.write_all(b"schema=1\n").unwrap();
        drop(file);
        cfg.profiles.get_mut("api").unwrap().managed_policy = Some(path.clone());
        let current = Selection::new(&cfg, "api").unwrap();
        let mut vault = Vault::default();
        vault
            .set(&current, "TOKEN", Secret::new("synthetic-value".into()))
            .unwrap();
        let deny = Policy::load(current.profile).unwrap();
        assert!(vault
            .permitted_for(&current, WorkMode::Managed, None)
            .is_none());
        assert!(vault
            .permitted_for(&current, WorkMode::Managed, Some(&deny))
            .is_none());
        std::fs::write(path, "schema=1\nvault_keys=['TOKEN']\n").unwrap();
        let allow = Policy::load(current.profile).unwrap();
        assert!(vault
            .permitted_for(&current, WorkMode::Managed, Some(&allow))
            .and_then(|v| v.authorization(&current))
            .is_some());
        assert!(vault
            .permitted_for(&current, WorkMode::Build, None)
            .is_some());
    }

    #[test]
    fn split_reflections_never_reach_the_answer_or_reasoning() {
        let secret = Secret::new("ababc".into());
        let auth = Authorization {
            secret: &secret,
            anthropic: false,
        };
        let mut guard = auth.response_guard();
        let mut shown = String::new();
        let mut emit = |d: StreamDelta<'_>| {
            if let StreamDelta::Text(t) | StreamDelta::ReasoningSummary(t) = d {
                shown.push_str(t);
            }
            Ok(())
        };
        guard
            .forward(StreamDelta::Text("safe ä abab"), &mut emit)
            .unwrap();
        guard
            .forward(StreamDelta::ReasoningSummary("ok!"), &mut emit)
            .unwrap();
        assert!(guard.forward(StreamDelta::Text("c"), &mut emit).is_err());
        assert!(guard.finish(Ok(Completion::default()), &mut emit).is_err());
        assert_eq!(shown, "safe ä ok!");

        let mut clean = String::new();
        let mut emit = |d: StreamDelta<'_>| {
            if let StreamDelta::Text(t) = d {
                clean.push_str(t);
            }
            Ok(())
        };
        let mut guard = auth.response_guard();
        for piece in ["ab", "aba", "by", "äa", "b"] {
            guard.forward(StreamDelta::Text(piece), &mut emit).unwrap();
        }
        guard.finish(Ok(Completion::default()), &mut emit).unwrap();
        assert_eq!(clean, "abababyäab");
    }
}
