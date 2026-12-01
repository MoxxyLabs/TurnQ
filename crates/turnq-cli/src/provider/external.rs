use std::collections::HashSet;
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::plugins::{
    read_frame, Plugin, PluginChild, HANDSHAKE_TIMEOUT, MAX_FRAME, PROTOCOL_MAJOR, PROTOCOL_MINOR,
};

use super::{check_cancel, Completion, Error, Request, CANCEL_POLL, STREAM_IDLE_TIMEOUT};

const MAX_STREAM_BYTES: usize = 16 << 20;
const TURN_TIMEOUT: Duration = Duration::from_secs(300);
const CANCEL_GRACE: Duration = Duration::from_millis(200);

pub(super) fn validate(manifest: &Path) -> Result<(), Error> {
    load(manifest).map(|_| ())
}

fn load(manifest: &Path) -> Result<Plugin, Error> {
    Plugin::load_for_kind(manifest, "provider").map_err(|error| Error::new("configuration", error))
}

pub(super) fn generate(
    manifest: &Path,
    model: &str,
    request: Request<'_>,
    cancel: &AtomicBool,
    emit: &mut impl FnMut(&str) -> io::Result<()>,
) -> Result<Completion, Error> {
    if !request.tools.is_empty() || request.adapter.is_some() {
        return Err(Error::new(
            "provider_request",
            "Provider plugins support text generation without tools or adapters.",
        ));
    }
    if request.messages.iter().any(|message| {
        !matches!(
            message["role"].as_str(),
            Some("system" | "user" | "assistant")
        ) || !message["content"].is_string()
            || message.get("tool_calls").is_some()
    }) {
        return Err(Error::new(
            "provider_request",
            "Provider plugins require text-only message history.",
        ));
    }
    let plugin = load(manifest)?;
    let mut wire = Wire::start(&plugin)?;
    let hello = wire.rpc(
        "initialize",
        json!({"protocol_major": PROTOCOL_MAJOR, "protocol_minor": PROTOCOL_MINOR}),
        cancel,
    )?;
    plugin.verify_handshake(&hello).map_err(Error::protocol)?;
    check_model(&wire.rpc("provider/models", json!({}), cancel)?, model)?;
    let capabilities: Capabilities = serde_json::from_value(wire.rpc(
        "provider/capabilities",
        json!({"model": model}),
        cancel,
    )?)
    .map_err(|_| Error::protocol("Provider plugin returned invalid capabilities."))?;
    capabilities.check(&request)?;

    check_cancel(cancel)?;
    let id = wire.send(
        "provider/start",
        Start {
            turn_id: request.turn_id,
            model,
            messages: request.messages,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            seed: request.seed,
            include_usage: request.include_usage,
        },
    )?;
    let result = wire.reply("provider/start", id, cancel).and_then(|ack| {
        if ack["accepted"].as_bool() != Some(true)
            || ack["turn_id"].as_str() != Some(request.turn_id)
        {
            return Err(Error::protocol(
                "Provider plugin did not acknowledge the turn.",
            ));
        }
        wire.stream(request.turn_id, request.include_usage, cancel, emit)
    });
    if result.as_ref().is_err_and(|error| {
        error.code == "output" || (error.code == "cancelled" && cancel.load(Ordering::Relaxed))
    }) {
        wire.cancel(request.turn_id);
    }
    result
}

fn check_model(result: &Value, model: &str) -> Result<(), Error> {
    let models = result["models"]
        .as_array()
        .ok_or_else(|| Error::protocol("Provider plugin returned an invalid model list."))?;
    let mut ids = HashSet::new();
    for model in models {
        let id = model["id"]
            .as_str()
            .filter(|id| !id.trim().is_empty())
            .ok_or_else(|| Error::protocol("Provider plugin returned an invalid model ID."))?;
        if !ids.insert(id) {
            return Err(Error::protocol(
                "Provider plugin returned duplicate model IDs.",
            ));
        }
    }
    if !ids.contains(model) {
        return Err(Error::new(
            "endpoint_or_model",
            format!("Provider plugin does not offer model {model:?}."),
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
struct Capabilities {
    stream_text: bool,
    #[serde(default)]
    temperature: bool,
    #[serde(default)]
    seed: bool,
    #[serde(default)]
    usage: bool,
}

impl Capabilities {
    fn check(&self, request: &Request<'_>) -> Result<(), Error> {
        if !self.stream_text {
            return Err(Error::new(
                "provider_request",
                "The configured provider model does not offer text streaming.",
            ));
        }
        for (requested, supported, option) in [
            (
                request.temperature.is_some(),
                self.temperature,
                "temperature",
            ),
            (request.seed.is_some(), self.seed, "seed"),
            (request.include_usage, self.usage, "include_usage"),
        ] {
            if requested && !supported {
                return Err(Error::new(
                    "provider_request",
                    format!("The configured provider model does not support {option}."),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct Start<'a> {
    turn_id: &'a str,
    model: &'a str,
    messages: &'a [Value],
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    include_usage: bool,
}

#[derive(Serialize)]
struct Call<'a, P> {
    jsonrpc: &'static str,
    id: u64,
    method: &'a str,
    params: P,
}

#[derive(Default)]
struct Frame(Vec<u8>);

impl Write for Frame {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.len() > MAX_FRAME - self.0.len() {
            return Err(io::Error::from(io::ErrorKind::FileTooLarge));
        }
        self.0.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Wire {
    _child: PluginChild,
    outgoing: SyncSender<Vec<u8>>,
    incoming: Receiver<Result<Value, Error>>,
    next_id: u64,
}

impl Wire {
    fn start(plugin: &Plugin) -> Result<Self, Error> {
        let (child, mut input, output) = plugin
            .spawn()
            .map_err(|error| Error::new("plugin_io", error))?;
        let (outgoing, requests) = mpsc::sync_channel::<Vec<u8>>(2);
        let (responses, incoming) = mpsc::sync_channel(4);
        let read_responses = responses.clone();

        // Independent pipes allow a cancellation request to reach a provider
        // while its generation is active. The bounded queues apply backpressure.
        thread::Builder::new()
            .name("turnq-provider-read".into())
            .spawn(move || {
                let mut output = BufReader::new(output);
                loop {
                    let frame = read_frame(&mut output).map_err(Error::protocol);
                    let failed = frame.is_err();
                    if read_responses.send(frame).is_err() || failed {
                        break;
                    }
                }
            })
            .map_err(thread_error)?;
        thread::Builder::new()
            .name("turnq-provider-write".into())
            .spawn(move || {
                for request in requests {
                    if input
                        .write_all(&request)
                        .and_then(|()| input.flush())
                        .is_err()
                    {
                        let _ = responses.send(Err(Error::new(
                            "plugin_io",
                            "Could not write to provider plugin stdin.",
                        )));
                        break;
                    }
                }
            })
            .map_err(thread_error)?;

        Ok(Self {
            _child: child,
            outgoing,
            incoming,
            next_id: 1,
        })
    }

    fn send(&mut self, method: &str, params: impl Serialize) -> Result<u64, Error> {
        let id = self.next_id;
        let mut frame = Frame::default();
        serde_json::to_writer(
            &mut frame,
            &Call {
                jsonrpc: "2.0",
                id,
                method,
                params,
            },
        )
        .map_err(|error| {
            if error.io_error_kind() == Some(io::ErrorKind::FileTooLarge) {
                Error::new(
                    "provider_request",
                    format!("Provider plugin {method} request exceeds 1 MiB."),
                )
            } else {
                Error::new(
                    "provider_request",
                    format!("Could not encode provider plugin {method} request."),
                )
            }
        })?;
        frame.0.push(b'\n');
        self.outgoing
            .try_send(frame.0)
            .map_err(|_| Error::new("plugin_io", "Could not queue a provider plugin request."))?;
        self.next_id += 1;
        Ok(id)
    }

    fn receive(&self, deadline: Instant, cancel: &AtomicBool) -> Result<Value, Error> {
        loop {
            check_cancel(cancel)?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::new("plugin_timeout", "Provider plugin timed out."));
            }
            match self.incoming.recv_timeout(remaining.min(CANCEL_POLL)) {
                Ok(frame) => {
                    check_cancel(cancel)?;
                    return frame;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::new("plugin_io", "Provider plugin I/O stopped."));
                }
                Err(RecvTimeoutError::Timeout) => continue,
            }
        }
    }

    fn rpc(
        &mut self,
        method: &str,
        params: impl Serialize,
        cancel: &AtomicBool,
    ) -> Result<Value, Error> {
        check_cancel(cancel)?;
        let id = self.send(method, params)?;
        self.reply(method, id, cancel)
    }

    fn reply(&self, method: &str, id: u64, cancel: &AtomicBool) -> Result<Value, Error> {
        let mut reply = self.receive(Instant::now() + HANDSHAKE_TIMEOUT, cancel)?;
        if reply["jsonrpc"].as_str() != Some("2.0")
            || reply["id"].as_u64() != Some(id)
            || reply.get("method").is_some()
        {
            return Err(Error::protocol(format!(
                "Expected a correlated reply to {method}."
            )));
        }
        let fields = reply.as_object_mut().expect("read_frame returns an object");
        match (fields.remove("result"), fields.remove("error")) {
            (Some(result), None) => Ok(result),
            (None, Some(error)) => match (error["code"].as_i64(), error["message"].as_str()) {
                (Some(code), Some(_)) => Err(Error::new(
                    "provider_request",
                    format!("Provider plugin rejected {method} (JSON-RPC error {code})."),
                )),
                _ => Err(Error::protocol(
                    "Provider plugin returned an invalid JSON-RPC error.",
                )),
            },
            _ => Err(Error::protocol(
                "Provider plugin reply requires exactly one result or error.",
            )),
        }
    }

    fn stream(
        &self,
        turn_id: &str,
        include_usage: bool,
        cancel: &AtomicBool,
        emit: &mut impl FnMut(&str) -> io::Result<()>,
    ) -> Result<Completion, Error> {
        let end = Instant::now() + TURN_TIMEOUT;
        let mut next_seq = 0;
        let mut bytes = 0;
        loop {
            let frame = self.receive(end.min(Instant::now() + STREAM_IDLE_TIMEOUT), cancel)?;
            if frame["jsonrpc"].as_str() != Some("2.0")
                || frame["method"].as_str() != Some("provider/event")
                || frame.get("id").is_some()
                || frame.get("result").is_some()
                || frame.get("error").is_some()
            {
                return Err(Error::protocol("Expected a provider/event notification."));
            }
            let event = &frame["params"];
            if event["turn_id"].as_str() != Some(turn_id) || event["seq"].as_u64() != Some(next_seq)
            {
                return Err(Error::protocol(
                    "Provider plugin sent an unexpected turn ID or sequence number.",
                ));
            }
            next_seq += 1;
            match event["type"].as_str() {
                Some("text.delta") => {
                    let text = event["text"].as_str().ok_or_else(|| {
                        Error::protocol("Provider plugin text delta requires a text string.")
                    })?;
                    bytes += text.len();
                    if bytes > MAX_STREAM_BYTES {
                        return Err(Error::protocol("Provider plugin output exceeded 16 MiB."));
                    }
                    if !text.is_empty() {
                        emit(text)
                            .map_err(|_| Error::new("output", "Could not write model output."))?;
                    }
                }
                Some("turn.completed") => {
                    let usage = match event.get("usage") {
                        None => None,
                        Some(usage) if include_usage && usage.is_object() => Some(usage.clone()),
                        Some(_) => {
                            return Err(Error::protocol(
                                "Provider plugin returned invalid or unrequested usage data.",
                            ))
                        }
                    };
                    return Ok(Completion {
                        usage,
                        ..Completion::default()
                    });
                }
                Some("turn.cancelled") => return Err(Error::cancelled()),
                Some("turn.failed") => {
                    return Err(Error::new(
                        "server_error",
                        "Provider plugin reported a generation failure.",
                    ));
                }
                _ => {
                    return Err(Error::protocol(
                        "Provider plugin sent an unsupported event type.",
                    ))
                }
            }
        }
    }

    fn cancel(&mut self, turn_id: &str) {
        let Ok(id) = self.send("provider/cancel", json!({"turn_id": turn_id})) else {
            return;
        };
        let deadline = Instant::now() + CANCEL_GRACE;
        let never_cancel = AtomicBool::new(false);
        while let Ok(frame) = self.receive(deadline, &never_cancel) {
            if frame["jsonrpc"].as_str() == Some("2.0") && frame["id"].as_u64() == Some(id) {
                break;
            }
        }
    }
}

fn thread_error(_: io::Error) -> Error {
    Error::new("plugin_io", "Could not start provider plugin I/O.")
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    const SETUP: &str = r#"#!/bin/sh
set -e
IFS= read -r request
printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"protocol_major":1,"protocol_minor":0,"plugin_id":"test/provider","kinds":["provider"]}}'
IFS= read -r request
printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"models":[{"id":"fixture"}]}}'
IFS= read -r request
printf '%s\n' '{"jsonrpc":"2.0","id":3,"result":{"stream_text":true}}'
IFS= read -r request
"#;
    const ACK: &str = r#"{"jsonrpc":"2.0","id":4,"result":{"accepted":true,"turn_id":"t7"}}"#;
    const DELTA: &str = r#"{"jsonrpc":"2.0","method":"provider/event","params":{"turn_id":"t7","seq":0,"type":"text.delta","text":"partial"}}"#;
    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    struct Fixture(PathBuf);

    impl Fixture {
        fn new(body: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "turnq-provider-test-{}-{}",
                std::process::id(),
                NEXT_DIR.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            let fixture = Self(path);
            fs::write(
                fixture.manifest(),
                "schema = 1\nid = \"test/provider\"\nversion = \"0.1.0\"\nprotocol_major = 1\nprotocol_minor = 0\nkinds = [\"provider\"]\nentrypoint = \"./fixture.sh\"\n",
            )
            .unwrap();
            let script = fixture.0.join("fixture.sh");
            fs::write(&script, format!("{SETUP}{body}\n")).unwrap();
            fs::set_permissions(&script, fs::Permissions::from_mode(0o700)).unwrap();
            fixture
        }

        fn manifest(&self) -> PathBuf {
            self.0.join("turnq-plugin.toml")
        }

        fn generate(
            &self,
            cancel: &AtomicBool,
            mut emit: impl FnMut(&str) -> io::Result<()>,
        ) -> Result<Completion, Error> {
            let messages = [json!({"role": "user", "content": "fixture input"})];
            generate(
                &self.manifest(),
                "fixture",
                Request {
                    turn_id: "t7",
                    messages: &messages,
                    tools: &[],
                    adapter: None,
                    max_tokens: Some(50),
                    temperature: None,
                    seed: None,
                    include_usage: false,
                    include_reasoning: false,
                },
                cancel,
                &mut emit,
            )
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn out_of_order_frames_or_missing_terminal_fail_the_generation() {
        let wrong_turn = DELTA.replace("t7", "t8");
        let wrong_seq = DELTA.replace("\"seq\":0", "\"seq\":1");
        for (body, expected_message) in [
            (
                format!("printf '%s\\n' '{DELTA}' '{ACK}'"),
                "correlated reply",
            ),
            (
                format!("printf '%s\\n' '{ACK}' '{wrong_turn}'"),
                "turn ID or sequence",
            ),
            (
                format!("printf '%s\\n' '{ACK}' '{wrong_seq}'"),
                "turn ID or sequence",
            ),
            (format!("printf '%s\\n' '{ACK}'"), "closed stdout"),
        ] {
            let fixture = Fixture::new(&body);
            let err = fixture
                .generate(&AtomicBool::new(false), |_| panic!("unexpected text delta"))
                .unwrap_err();
            assert_eq!(err.code, "provider_protocol");
            assert!(err.message.contains(expected_message), "{err}");
        }
    }

    #[test]
    fn local_cancellation_sends_a_turn_scoped_request() {
        let fixture = Fixture::new(&format!(
            r#"printf '%s\n' '{ACK}' '{DELTA}'
IFS= read -r request
printf '%s' "$request" > cancel-seen.json
printf '%s\n' '{{"jsonrpc":"2.0","id":5,"result":{{"cancelled":true}}}}'"#
        ));
        let cancel = AtomicBool::new(false);
        let mut text = String::new();
        let error = fixture
            .generate(&cancel, |delta| {
                text.push_str(delta);
                cancel.store(true, Ordering::Relaxed);
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.code, "cancelled");
        assert_eq!(text, "partial");
        let seen: Value =
            serde_json::from_slice(&fs::read(fixture.0.join("cancel-seen.json")).unwrap()).unwrap();
        assert_eq!(seen["method"], "provider/cancel");
        assert_eq!(seen["params"]["turn_id"], "t7");
    }

    #[test]
    fn frame_writer_enforces_the_wire_limit() {
        let mut frame = Frame::default();
        frame.write_all(&vec![b'a'; MAX_FRAME]).unwrap();
        let error = frame.write_all(b"b").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::FileTooLarge);
        assert_eq!(frame.0.len(), MAX_FRAME);
    }
}
