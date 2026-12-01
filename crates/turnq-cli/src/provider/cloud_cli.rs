use std::env;
use std::fs::{self, DirBuilder};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Map, Value};

use super::vision::{self, Part};

use crate::plugins::{read_frame, spawn_stdio_with_stderr, PluginChild};

use super::{
    check_cancel, Completion, Error, Request, StreamDelta, CANCEL_POLL, STREAM_IDLE_TIMEOUT,
};

const MAX_PROMPT: usize = 1 << 20;
const MAX_OUTPUT: usize = 16 << 20;
const MAX_DIAGNOSTIC: usize = 8 << 10;
const TURN_TIMEOUT: Duration = Duration::from_secs(300);
const EXIT_TIMEOUT: Duration = Duration::from_secs(5);
const CLAUDE_TOKEN: &str = "CLAUDE_CODE_OAUTH_TOKEN";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloudFlavor {
    Codex,
    ClaudeCode,
}

impl CloudFlavor {
    fn label(self) -> &'static str {
        match self {
            Self::Codex => "Codex CLI",
            Self::ClaudeCode => "Claude Code",
        }
    }

    fn auth_hint(self) -> &'static str {
        match self {
            Self::Codex => "Run codex login and sign in with ChatGPT.",
            Self::ClaudeCode => {
                "Run claude setup-token and set CLAUDE_CODE_OAUTH_TOKEN in the environment."
            }
        }
    }
}

pub(super) fn validate(flavor: CloudFlavor, executable: &Path) -> Result<(), Error> {
    resolve_executable(flavor, executable).map(|_| ())
}

fn resolve_executable(flavor: CloudFlavor, executable: &Path) -> Result<PathBuf, Error> {
    let executable = if executable.is_absolute() {
        explicit_executable(executable)
    } else if executable.components().count() == 1 {
        env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .filter(|part| part.is_absolute())
            .find_map(|part| {
                let path = part.join(executable);
                #[cfg(windows)]
                let path = if path.extension().is_none() {
                    path.with_extension("exe")
                } else {
                    path
                };
                explicit_executable(&path)
            })
    } else {
        None
    };
    executable.ok_or_else(|| {
        Error::new(
            "configuration",
            format!(
                "Install {} on PATH or set engine to its executable path.",
                flavor.label()
            ),
        )
    })
}

fn explicit_executable(path: &Path) -> Option<PathBuf> {
    let path = path.canonicalize().ok()?;
    let metadata = path.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o111 == 0 {
            return None;
        }
    }
    #[cfg(windows)]
    if !path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
    {
        return None;
    }
    Some(path)
}

struct WorkDir(PathBuf);

impl WorkDir {
    fn create() -> Result<Self, Error> {
        let failed = || {
            Error::new(
                "transport",
                "Cannot create a private working directory for the provider CLI.",
            )
        };
        let mut random = [0; 16];
        getrandom::fill(&mut random).map_err(|_| failed())?;
        let path = env::temp_dir().join(format!("turnq-cli-{:032x}", u128::from_be_bytes(random)));
        let builder = DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        builder.create(&path).map_err(|_| failed())?;
        let mut directory = Self(path);
        // Native clients decide which project settings to load using their
        // working directory. Supply the newly created directory by absolute path.
        directory.0 = directory.0.canonicalize().map_err(|_| failed())?;
        Ok(directory)
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command_environment(
    flavor: CloudFlavor,
    executable: &Path,
    directory: &Path,
) -> Result<Command, Error> {
    let mut command = Command::new(executable);
    command.current_dir(directory).env_clear();
    let path: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .filter(|part| part.is_absolute())
        .collect();
    let path = env::join_paths(path)
        .map_err(|_| Error::new("configuration", "Could not prepare provider CLI PATH."))?;
    command.env("PATH", path);
    for name in [
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "SystemRoot",
        "WINDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
    ] {
        if let Some(value) = env::var_os(name) {
            command.env(name, value);
        }
    }
    if flavor == CloudFlavor::Codex {
        for name in ["CODEX_HOME", "CODEX_CA_CERTIFICATE"] {
            if let Some(value) = env::var_os(name).filter(|path| Path::new(path).is_absolute()) {
                command.env(name, value);
            }
        }
    }
    Ok(command)
}

fn cli_command(
    flavor: CloudFlavor,
    executable: &Path,
    model: &str,
    directory: &Path,
) -> Result<Command, Error> {
    let mut command = command_environment(flavor, executable, directory)?;
    match flavor {
        CloudFlavor::Codex => {
            command.args([
                "exec",
                "--json",
                "--color",
                "never",
                "--ephemeral",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-c",
                "approval_policy=\"never\"",
                "-c",
                "forced_login_method=\"chatgpt\"",
                "-c",
                "features.shell_tool=false",
                "-c",
                "features.shell_snapshot=false",
                "-c",
                "features.apps=false",
                "-c",
                "features.hooks=false",
                "-c",
                "features.multi_agent=false",
                "-c",
                "features.view_image=false",
                "-c",
                "features.skill_mcp_dependency_install=false",
                "-c",
                "web_search=\"disabled\"",
                "-c",
                "mcp_servers={}",
                "-c",
                "project_doc_max_bytes=0",
                "-c",
                "shell_environment_policy.inherit=\"none\"",
            ]);
        }
        CloudFlavor::ClaudeCode => {
            let token = env::var_os(CLAUDE_TOKEN)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| Error::new("auth", flavor.auth_hint()))?;
            command
                .env(CLAUDE_TOKEN, token)
                .env("CLAUDE_CONFIG_DIR", directory.join("claude"))
                .args([
                    "--print",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--include-partial-messages",
                    "--restricted",
                    "--safe-mode",
                    "--no-session-persistence",
                    "--no-chrome",
                    "--disable-slash-commands",
                    "--tools",
                    "",
                    "--disallowedTools",
                    "*",
                    "--strict-mcp-config",
                    "--mcp-config",
                    "{\"mcpServers\":{}}",
                    "--settings",
                    "{\"disableAllHooks\":true}",
                    "--permission-mode",
                    "dontAsk",
                    "--max-turns",
                    "1",
                ]);
        }
    }
    if model != "default" {
        command.arg(format!("--model={model}"));
    }
    Ok(command)
}

fn check_codex_auth(executable: &Path, directory: &Path, cancel: &AtomicBool) -> Result<(), Error> {
    // The native CLI checks its own auth store. This step keeps a missing login
    // from entering the generation client's upstream retry loop.
    let flavor = CloudFlavor::Codex;
    check_cancel(cancel)?;
    let mut command = command_environment(flavor, executable, directory)?;
    command.args(["login", "status", "-c", "forced_login_method=\"chatgpt\""]);
    let (mut child, stdin, _stdout, stderr) = spawn_stdio_with_stderr(&mut command)
        .map_err(|_| Error::new("cli_start", "Could not check the Codex CLI login status."))?;
    drop(stdin);
    let diagnostics = capture_diagnostics(stderr)?;
    let status = wait_status(&mut child, Instant::now() + EXIT_TIMEOUT, cancel)?;
    let log = diagnostics
        .recv_timeout(Duration::from_millis(100))
        .unwrap_or_default();
    let chatgpt = String::from_utf8_lossy(&log)
        .lines()
        .any(|line| line.trim().eq_ignore_ascii_case("logged in using chatgpt"));
    if status.success() && chatgpt {
        Ok(())
    } else {
        Err(Error::new("auth", flavor.auth_hint()))
    }
}

/// Native CLIs receive one prompt. Number images across the replayed transcript
/// so references from earlier turns keep pointing to the right attachment.
fn prompt(
    flavor: CloudFlavor,
    command: &mut Command,
    directory: &Path,
    request: &Request<'_>,
) -> Result<Vec<u8>, Error> {
    if !request.tools.is_empty()
        || request.adapter.is_some()
        || request.seed.is_some()
        || request.temperature.is_some()
    {
        return Err(Error::new("provider_request", "Provider CLI profiles accept turns without TurnQ tools, adapters, seed, or temperature settings."));
    }
    let mut messages = Vec::new();
    let mut images = Vec::new();
    for message in request.messages {
        let role = message["role"].as_str().unwrap_or_default();
        let content = &message["content"];
        if !matches!(role, "system" | "user" | "assistant") || message.get("tool_calls").is_some() {
            return Err(Error::new(
                "provider_request",
                "Provider CLI profiles cannot replay tool history.",
            ));
        }
        let text = if let Some(text) = content.as_str() {
            text.to_owned()
        } else if role == "user" {
            let mut text = String::new();
            for part in vision::parts(content)? {
                match part {
                    Part::Text(value) => text.push_str(value),
                    image @ Part::Image { .. } => {
                        images.push(image);
                        text.push_str(&format!("[Attached image {}]", images.len()));
                    }
                }
            }
            text
        } else {
            return Err(Error::protocol(
                "The conversation contains invalid message content.",
            ));
        };
        messages.push(json!({"role":role, "content":text}));
    }

    let mut prompt = b"Continue this conversation and answer its final user message as plain text. The JSON array records system instructions and previous messages in order. Answer without calling tools or accessing files.".to_vec();
    if !images.is_empty() {
        prompt.extend_from_slice(
            b" Each numbered image marker refers to the corresponding attached image in order.",
        );
    }
    prompt.extend_from_slice(b"\n\n");
    serde_json::to_writer(&mut prompt, &messages).map_err(|_| {
        Error::new(
            "provider_request",
            "Could not encode the provider CLI prompt.",
        )
    })?;
    if prompt.len() > MAX_PROMPT {
        return Err(Error::new(
            "provider_request",
            "Provider CLI prompt text exceeds 1 MiB.",
        ));
    }
    if flavor == CloudFlavor::Codex {
        for (number, image) in images.iter().enumerate() {
            let Part::Image { data, mime, .. } = image else {
                unreachable!()
            };
            let extension = match *mime {
                "image/png" => "png",
                "image/jpeg" => "jpg",
                "image/gif" => "gif",
                "image/webp" => "webp",
                _ => {
                    return Err(Error::new(
                        "provider_request",
                        "Unsupported clipboard image format.",
                    ))
                }
            };
            let path = directory.join(format!("attachment-{}.{extension}", number + 1));
            let bytes = STANDARD
                .decode(data)
                .map_err(|_| Error::protocol("Invalid attachment encoding."))?;
            fs::write(&path, bytes)
                .map_err(|_| Error::new("cli_io", "Cannot prepare the image for Codex."))?;
            command.arg("--image").arg(path);
        }
        command.arg("-");
    } else if !images.is_empty() {
        command.args(["--input-format", "stream-json"]);
        let text = String::from_utf8(prompt).expect("JSON and instructions are UTF-8");
        let mut blocks = vec![json!({"type":"text", "text":text})];
        blocks.extend(images.iter().map(Part::anthropic));
        prompt = serde_json::to_vec(&json!({"type":"user","message":{"role":"user","content":blocks},"parent_tool_use_id":null,"session_id":""}))
            .map_err(|_| Error::protocol("Could not encode the Claude Code input."))?;
        prompt.push(b'\n');
    }
    Ok(prompt)
}

pub(super) fn generate(
    flavor: CloudFlavor,
    executable: &Path,
    model: &str,
    request: Request<'_>,
    cancel: &AtomicBool,
    emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
) -> Result<Completion, Error> {
    let executable = resolve_executable(flavor, executable)?;
    let work_dir = WorkDir::create()?;
    if flavor == CloudFlavor::Codex {
        check_codex_auth(&executable, &work_dir.0, cancel)?;
    }
    let mut command = cli_command(flavor, &executable, model, &work_dir.0)?;
    let prompt = prompt(flavor, &mut command, &work_dir.0, &request)?;
    check_cancel(cancel)?;
    let (mut child, mut stdin, stdout, stderr) = spawn_stdio_with_stderr(&mut command)
        .map_err(|_| Error::new("cli_start", format!("Could not start {}.", flavor.label())))?;
    let (send, receive) = mpsc::sync_channel(4);
    let input_error = send.clone();
    let read_error = || Error::new("cli_io", "Could not start a provider CLI I/O worker.");
    thread::Builder::new()
        .name("turnq-cli-input".into())
        .spawn(move || {
            if stdin.write_all(&prompt).is_err() {
                let _ = input_error.send(Err(Error::new(
                    "cli_io",
                    "Could not send the prompt to the provider CLI.",
                )));
            }
        })
        .map_err(|_| read_error())?;
    thread::Builder::new()
        .name("turnq-cli-output".into())
        .spawn(move || {
            let mut output = BufReader::new(stdout);
            loop {
                let event = next_frame(&mut output);
                let stop = !matches!(&event, Ok(Some(_)));
                if send.send(event).is_err() || stop {
                    break;
                }
            }
        })
        .map_err(|_| read_error())?;
    let diagnostic_rx = capture_diagnostics(stderr)?;

    let mut stream = Stream::new(flavor, request.include_usage, request.include_reasoning);
    let end = Instant::now() + TURN_TIMEOUT;
    let mut deadline = end.min(Instant::now() + STREAM_IDLE_TIMEOUT);
    let mut input_failure = None;
    let mut terminal = false;
    loop {
        check_cancel(cancel)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::new(
                "cli_timeout",
                format!("{} timed out.", flavor.label()),
            ));
        }
        match receive.recv_timeout(remaining.min(CANCEL_POLL)) {
            Ok(Ok(Some(frame))) => {
                check_cancel(cancel)?;
                if terminal {
                    return Err(Error::protocol(
                        "Provider CLI sent data after its terminal event.",
                    ));
                }
                terminal = stream.accept(&frame, emit)?;
                let next_deadline = if terminal {
                    EXIT_TIMEOUT
                } else {
                    STREAM_IDLE_TIMEOUT
                };
                deadline = end.min(Instant::now() + next_deadline);
            }
            Ok(Err(error)) if error.code == "cli_io" => input_failure = Some(error),
            Ok(Err(error)) => return Err(error),
            Ok(Ok(None)) => break,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(Error::new("cli_io", "Provider CLI output stopped."))
            }
            Err(RecvTimeoutError::Timeout) => continue,
        }
    }
    let status = wait_status(&mut child, end.min(Instant::now() + EXIT_TIMEOUT), cancel)?;
    if !status.success() || !terminal {
        let stderr = diagnostic_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default();
        let error = summarize_error(flavor, &String::from_utf8_lossy(&stderr));
        return Err(if error.code == "cli_failed" && status.success() {
            input_failure.unwrap_or_else(|| {
                Error::new(
                    "stream_interrupted",
                    "Provider CLI closed stdout before a complete response.",
                )
            })
        } else {
            error
        });
    }
    Ok(Completion {
        usage: stream.usage,
        ..Completion::default()
    })
}

fn next_frame(output: &mut impl BufRead) -> Result<Option<Value>, Error> {
    if output
        .fill_buf()
        .map_err(|_| Error::protocol("Could not read the provider CLI output."))?
        .is_empty()
    {
        return Ok(None);
    }
    read_frame(output)
        .map(Some)
        .map_err(|_| Error::protocol("Provider CLI stdout must contain JSON lines of up to 1 MiB."))
}

fn diagnostics(mut input: impl Read) -> Vec<u8> {
    let mut tail = Vec::new();
    let mut block = [0; 4096];
    while let Ok(count) = input.read(&mut block) {
        if count == 0 {
            break;
        }
        let excess = (tail.len() + count).saturating_sub(MAX_DIAGNOSTIC);
        tail.drain(..excess);
        tail.extend_from_slice(&block[..count]);
    }
    tail
}

fn capture_diagnostics(stderr: impl Read + Send + 'static) -> Result<Receiver<Vec<u8>>, Error> {
    let (send, receive) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("turnq-cli-diagnostic".into())
        .spawn(move || {
            let _ = send.send(diagnostics(stderr));
        })
        .map_err(|_| Error::new("cli_io", "Could not read provider CLI diagnostics."))?;
    Ok(receive)
}

fn wait_status(
    child: &mut PluginChild,
    deadline: Instant,
    cancel: &AtomicBool,
) -> Result<std::process::ExitStatus, Error> {
    loop {
        check_cancel(cancel)?;
        if let Some(status) = child
            .try_exit_status()
            .map_err(|_| Error::new("cli_io", "Could not read the provider CLI exit status."))?
        {
            return Ok(status);
        }
        if Instant::now() >= deadline {
            return Err(Error::new(
                "cli_timeout",
                "Provider CLI did not exit before the deadline.",
            ));
        }
        thread::sleep(CANCEL_POLL);
    }
}

fn summarize_error(flavor: CloudFlavor, text: &str) -> Error {
    if let Some(error) = super::diagnostics::message(text) {
        return error;
    }
    let text = text.to_ascii_lowercase();
    if [
        "unauthorized",
        "not logged in",
        "not signed in",
        "not authenticated",
        "authentication",
        "invalid oauth",
        "no api key",
        "invalid api key",
        "401",
        "login required",
        "please run /login",
    ]
    .iter()
    .any(|marker| text.contains(marker))
    {
        return Error::new("auth", flavor.auth_hint());
    }
    if text.contains("rate limit") || text.contains("429") {
        return Error::new(
            "rate_limited",
            format!("{} reported a rate limit.", flavor.label()),
        );
    }
    if text.contains("unknown model") || text.contains("model not found") {
        return Error::new(
            "endpoint_or_model",
            format!("{} did not recognize the selected model.", flavor.label()),
        );
    }
    Error::new(
        "cli_failed",
        format!(
            "{} ended unsuccessfully. Check its installed version and sign-in. {}",
            flavor.label(),
            flavor.auth_hint()
        ),
    )
}

struct Stream {
    flavor: CloudFlavor,
    include_usage: bool,
    include_reasoning: bool,
    bytes: usize,
    emitted_text: bool,
    reasoning_started: bool,
    usage: Option<Value>,
}

impl Stream {
    fn new(flavor: CloudFlavor, include_usage: bool, include_reasoning: bool) -> Self {
        Self {
            flavor,
            include_usage,
            include_reasoning,
            bytes: 0,
            emitted_text: false,
            reasoning_started: false,
            usage: None,
        }
    }

    fn accept(
        &mut self,
        frame: &Value,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<bool, Error> {
        match self.flavor {
            CloudFlavor::Codex => self.codex(frame, emit),
            CloudFlavor::ClaudeCode => self.claude(frame, emit),
        }
    }

    fn codex(
        &mut self,
        frame: &Value,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<bool, Error> {
        let item = &frame["item"];
        let kind = item["type"].as_str().unwrap_or_default();
        if matches!(
            kind,
            "command_execution"
                | "file_change"
                | "mcp_tool_call"
                | "collab_tool_call"
                | "web_search"
        ) {
            return Err(tool_event());
        }
        let event = frame["type"].as_str();
        if kind == "reasoning"
            && matches!(
                event,
                Some("item.started" | "item.updated" | "item.completed")
            )
        {
            self.start_reasoning(emit)?;
        }
        match event {
            Some("item.completed") if kind == "agent_message" => {
                let text = event_text(&item["text"])?;
                if self.emitted_text && !text.is_empty() {
                    self.text("\n\n", emit)?;
                }
                self.text(text, emit)?;
            }
            Some("item.completed") if kind == "reasoning" && self.include_reasoning => {
                // Codex exec's public Reasoning item contains a provider summary.
                let summary = event_text(&item["text"])?;
                self.emit_delta(summary, StreamDelta::ReasoningSummary(summary), emit)?;
            }
            Some("turn.completed") => {
                self.record_usage(&frame["usage"]);
                return Ok(true);
            }
            Some("turn.failed" | "error") => {
                return Err(summarize_error(
                    self.flavor,
                    frame["error"]["message"]
                        .as_str()
                        .or_else(|| frame["message"].as_str())
                        .unwrap_or_default(),
                ))
            }
            _ => {}
        }
        Ok(false)
    }

    fn claude(
        &mut self,
        frame: &Value,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<bool, Error> {
        match frame["type"].as_str() {
            Some("system")
                if frame["subtype"] == "init"
                    && frame["tools"]
                        .as_array()
                        .is_some_and(|tools| !tools.is_empty()) =>
            {
                return Err(tool_event())
            }
            Some("stream_event") => {
                let event = &frame["event"];
                let block = &event["content_block"];
                let delta = &event["delta"];
                match event["type"].as_str() {
                    Some("content_block_start") if block["type"] == "tool_use" => {
                        return Err(tool_event())
                    }
                    Some("content_block_start") if block["type"] == "text" => {
                        self.text(event_text(&block["text"])?, emit)?
                    }
                    Some("content_block_delta") if delta["type"] == "text_delta" => {
                        self.text(event_text(&delta["text"])?, emit)?
                    }
                    Some("content_block_start")
                        if matches!(
                            block["type"].as_str(),
                            Some("thinking" | "redacted_thinking")
                        ) =>
                    {
                        self.start_reasoning(emit)?;
                    }
                    Some("content_block_delta")
                        if matches!(
                            delta["type"].as_str(),
                            Some("thinking_delta" | "signature_delta")
                        ) =>
                    {
                        self.start_reasoning(emit)?;
                    }
                    _ => {}
                }
            }
            Some("assistant") => {
                if let Some(content) = frame["message"]["content"].as_array() {
                    if content.iter().any(|block| block["type"] == "tool_use") {
                        return Err(tool_event());
                    }
                    if content.iter().any(|block| {
                        matches!(
                            block["type"].as_str(),
                            Some("thinking" | "redacted_thinking")
                        )
                    }) {
                        self.start_reasoning(emit)?;
                    }
                    if !self.emitted_text {
                        for block in content.iter().filter(|block| block["type"] == "text") {
                            self.text(event_text(&block["text"])?, emit)?;
                        }
                    }
                }
            }
            Some("result") => {
                if frame["is_error"] != false || frame["subtype"] != "success" {
                    let error = frame["result"].as_str().unwrap_or_default();
                    let error = frame["errors"]
                        .as_array()
                        .and_then(|errors| errors.iter().find_map(Value::as_str))
                        .unwrap_or(error);
                    return Err(summarize_error(self.flavor, error));
                }
                if !self.emitted_text {
                    if let Some(text) = frame["result"].as_str() {
                        self.text(text, emit)?;
                    }
                }
                self.record_usage(&frame["usage"]);
                return Ok(true);
            }
            _ => {}
        }
        Ok(false)
    }

    fn record_usage(&mut self, usage: &Value) {
        if self.include_usage {
            let counters: Map<_, _> = [
                "input_tokens",
                "output_tokens",
                "cached_input_tokens",
                "cache_write_input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "reasoning_output_tokens",
            ]
            .into_iter()
            .filter_map(|key| {
                usage[key]
                    .as_u64()
                    .map(|count| (key.to_owned(), Value::from(count)))
            })
            .collect();
            if counters.contains_key("input_tokens") && counters.contains_key("output_tokens") {
                self.usage = Some(Value::Object(counters));
            }
        }
    }

    fn text(
        &mut self,
        text: &str,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<(), Error> {
        self.emit_delta(text, StreamDelta::Text(text), emit)?;
        self.emitted_text |= !text.is_empty();
        Ok(())
    }

    fn start_reasoning(
        &mut self,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<(), Error> {
        if self.include_reasoning && !self.reasoning_started {
            emit(StreamDelta::ReasoningStarted)
                .map_err(|_| Error::new("output", "Could not write provider CLI output."))?;
            self.reasoning_started = true;
        }
        Ok(())
    }

    fn emit_delta(
        &mut self,
        text: &str,
        delta: StreamDelta<'_>,
        emit: &mut impl FnMut(StreamDelta<'_>) -> io::Result<()>,
    ) -> Result<(), Error> {
        self.bytes += text.len();
        if self.bytes > MAX_OUTPUT {
            return Err(Error::protocol("Provider CLI output exceeded 16 MiB."));
        }
        if !text.is_empty() {
            emit(delta)
                .map_err(|_| Error::new("output", "Could not write provider CLI output."))?;
        }
        Ok(())
    }
}

fn event_text(value: &Value) -> Result<&str, Error> {
    value
        .as_str()
        .ok_or_else(|| Error::protocol("Provider CLI returned a message without text."))
}

fn tool_event() -> Error {
    Error::new(
        "cli_policy",
        "Provider CLI attempted an external action during a conversation turn.",
    )
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn cli_images_are_numbered_across_turns_and_sent_as_native_inputs() {
        let media = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}});
        let messages = [
            json!({"role":"user","content":[media]}),
            json!({"role":"assistant","content":"first"}),
            json!({"role":"user","content":[{"type":"text","text":"compare "},media]}),
        ];
        let request = crate::provider::tests::test_request(&messages);
        let work = WorkDir::create().unwrap();
        let mut command = Command::new("codex");
        let text = prompt(CloudFlavor::Codex, &mut command, &work.0, &request).unwrap();
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args[0], OsStr::new("--image"));
        assert_eq!(args[2], OsStr::new("--image"));
        assert_eq!(args[4], OsStr::new("-"));
        assert_ne!(args[1], args[3]);
        assert_eq!(fs::read(args[3]).unwrap(), b"a");
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains("compare [Attached image 2]"));
        assert!(!text.contains("base64"));
        let mut command = Command::new("claude");
        let input = prompt(CloudFlavor::ClaudeCode, &mut command, &work.0, &request).unwrap();
        assert!(input.ends_with(b"\n"));
        assert_eq!(command.get_args().last(), Some(OsStr::new("stream-json")));
        let envelope: Value = serde_json::from_slice(&input).unwrap();
        assert_eq!(envelope["type"], "user");
        let blocks = envelope["message"]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["text"], text);
        assert_eq!(blocks[1]["source"]["data"], "YQ==");
        assert_eq!(blocks[1], blocks[2]);
    }
}
