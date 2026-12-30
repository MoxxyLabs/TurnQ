use crate::paths::PathExt;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{File, Metadata};
use std::io::{BufRead, BufReader, Read};
use std::net::{Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError, Weak};
use std::time::{Duration, Instant, UNIX_EPOCH};

use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    check_cancel, daemon, wait_or_cancel, Backend, Endpoint, Error, LlamaOptions, LocalAdapter,
    Transport,
};

const ENGINE_START_TIMEOUT: Duration = Duration::from_secs(180);
const ENGINE_START_REQUEST_TIMEOUT: Duration = Duration::from_secs(4);
const ENGINE_PROBE_TIMEOUT: Duration = Duration::from_millis(225);
const ENGINE_CANCEL_TIMEOUT: Duration = Duration::from_secs(1);
const ENGINE_PROBE_INTERVAL: Duration = Duration::from_millis(45);
const MAX_ENGINE_METADATA_BYTES: usize = 1024 * 1024;
const STDERR_RING_LIMIT: usize = 40;
const STDERR_LINE_LIMIT: usize = 512;
const LOG_FOLLOW_INTERVAL: Duration = Duration::from_millis(100);
const VERIFY_REPORT_INTERVAL: Duration = Duration::from_millis(300);
const VERIFY_CACHE_LIMIT: usize = 64;
const COUNT_TIMEOUT: Duration = Duration::from_secs(5);

/// Only live providers and accepted jobs keep a worker alive. The registry holds
/// weak references, so the final release reaps the process and its recovery task.
static WORKERS: Mutex<Vec<RegisteredWorker>> = Mutex::new(Vec::new());

struct RegisteredWorker {
    backend: Backend,
    model: String,
    connection: Weak<Mutex<super::Connection>>,
}

#[derive(Clone)]
pub(super) struct Lease {
    backend: Backend,
    model: String,
    connection: Arc<Mutex<super::Connection>>,
}

impl Lease {
    pub(super) fn acquire(backend: &Backend, model: &str) -> Self {
        let mut registry = WORKERS.lock().unwrap_or_else(|error| error.into_inner());
        registry.retain(|entry| entry.connection.strong_count() > 0);
        let connection = registry
            .iter()
            .find(|entry| &entry.backend == backend && entry.model == model)
            .and_then(|entry| entry.connection.upgrade())
            .unwrap_or_else(|| {
                let connection = Arc::new(Mutex::new(super::Connection::default()));
                registry.push(RegisteredWorker {
                    backend: backend.clone(),
                    model: model.to_owned(),
                    connection: Arc::downgrade(&connection),
                });
                connection
            });
        Self {
            backend: backend.clone(),
            model: model.to_owned(),
            connection,
        }
    }

    pub(super) fn matches(&self, backend: &Backend, model: &str) -> bool {
        &self.backend == backend && self.model == model
    }

    pub(super) fn try_connection(&self) -> Option<MutexGuard<'_, super::Connection>> {
        match self.connection.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(poisoned)) => {
                // A consumer callback can unwind halfway through a stream. Drop
                // the interrupted engine before handing its only slot to a peer.
                let mut guard = poisoned.into_inner();
                *guard = super::Connection::default();
                self.connection.clear_poison();
                Some(guard)
            }
        }
    }

    pub(super) fn connection(
        &self,
        cancel: &AtomicBool,
    ) -> Result<MutexGuard<'_, super::Connection>, Error> {
        loop {
            check_cancel(cancel)?;
            if let Some(connection) = self.try_connection() {
                return Ok(connection);
            }
            std::thread::sleep(super::CANCEL_POLL);
        }
    }

    pub(super) fn is_ready(&self) -> bool {
        self.try_connection()
            .is_some_and(|mut connection| connection.is_ready())
    }
}

#[derive(Default)]
struct EngineLogState {
    lines: VecDeque<String>,
    stage: Option<String>,
}

struct EngineLog {
    state: Arc<Mutex<EngineLogState>>,
    // Ends the reader of a log file, which has no end of its own.
    stop: Arc<AtomicBool>,
}

impl Drop for EngineLog {
    fn drop(&mut self) {
        self.stop_following();
    }
}

impl EngineLog {
    fn attach(stderr: Option<std::process::ChildStderr>) -> Self {
        Self::read(stderr, false)
    }

    fn follow(log: File) -> Self {
        Self::read(Some(log), true)
    }

    fn stop_following(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    fn read(source: Option<impl Read + Send + 'static>, follow: bool) -> Self {
        let state = Arc::new(Mutex::new(EngineLogState::default()));
        let stop = Arc::new(AtomicBool::new(false));
        if let Some(source) = source {
            let shared = Arc::clone(&state);
            let stopped = Arc::clone(&stop);
            let _ = std::thread::Builder::new()
                .name("turnq-llama-stderr".into())
                .spawn(move || {
                    let mut reader = BufReader::new(source);
                    let mut buf = Vec::with_capacity(256);
                    loop {
                        match reader.read_until(b'\n', &mut buf) {
                            Err(_) => break,
                            Ok(0) if !follow || stopped.load(Ordering::Relaxed) => break,
                            // A followed file ends where the engine has written so far.
                            Ok(_) if follow && !buf.ends_with(b"\n") => {
                                std::thread::sleep(LOG_FOLLOW_INTERVAL);
                            }
                            Ok(_) => {
                                if buf.len() > STDERR_LINE_LIMIT {
                                    buf.truncate(STDERR_LINE_LIMIT);
                                }
                                let line = String::from_utf8_lossy(&buf).trim().to_owned();
                                buf.clear();
                                if line.is_empty() {
                                    continue;
                                }
                                let stage = infer_engine_stage(&line);
                                let mut guard =
                                    shared.lock().unwrap_or_else(|error| error.into_inner());
                                if let Some(stage) = stage {
                                    guard.stage = Some(stage.to_owned());
                                }
                                // Skip progress-dot-only lines in the error tail buffer.
                                if !line.chars().all(|c| c == '.' || c.is_whitespace()) {
                                    if guard.lines.len() >= STDERR_RING_LIMIT {
                                        guard.lines.pop_front();
                                    }
                                    guard.lines.push_back(line);
                                }
                            }
                        }
                    }
                });
        }
        Self { state, stop }
    }

    fn current_stage(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .stage
            .clone()
    }

    fn recent_error_summary(&self) -> Option<String> {
        let guard = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let tail: Vec<&str> = guard
            .lines
            .iter()
            .rev()
            .take(3)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if tail.is_empty() {
            None
        } else {
            Some(tail.join(" | "))
        }
    }
}

fn infer_engine_stage(line: &str) -> Option<&'static str> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("warming up the model") {
        return Some("Warming up model");
    }
    if lower.contains("llama_adapter_lora_init") || lower.contains("loading lora adapter") {
        return Some("Loading VELM LoRA adapter");
    }
    if lower.contains("llama_kv_cache")
        || lower.contains("constructing llama_context")
        || lower.contains("kv_self")
        || lower.contains("allocating kv context cache")
    {
        return Some("Allocating KV context cache");
    }
    if lower.contains("offloaded ") || lower.contains("offloading ") {
        return Some("Offloading layers to GPU");
    }
    if lower.contains("load_tensors")
        || lower.contains("llama_model_load")
        || lower.contains("loading model tensors")
        || lower.contains("loading model weights into gpu/ram")
    {
        return Some("Loading model weights into GPU/RAM");
    }
    if lower.contains("ggml_metal") {
        return Some("Initializing Metal GPU");
    }
    if lower.contains("ggml_cuda") || lower.contains("initializing cuda") {
        return Some("Initializing CUDA GPU");
    }
    if lower.contains("initializing vulkan") {
        return Some("Initializing Vulkan GPU");
    }
    if lower.contains("server is listening on") || lower.contains("starting the main loop") {
        return Some("Connecting to local engine");
    }
    None
}

enum EngineProcess {
    Owned(Child),
    Detached { child: Option<Child>, pid: u32 },
}

impl EngineProcess {
    fn pid(&self) -> u32 {
        match self {
            Self::Owned(child) => child.id(),
            Self::Detached { pid, .. } => *pid,
        }
    }

    fn try_exited(&mut self) -> Result<Option<String>, ()> {
        match self {
            Self::Owned(child) => match child.try_wait() {
                Ok(None) => Ok(None),
                Ok(Some(status)) => Ok(Some(status.to_string())),
                Err(_) => Err(()),
            },
            Self::Detached {
                child: Some(child), ..
            } => match child.try_wait() {
                Ok(None) => Ok(None),
                Ok(Some(status)) => Ok(Some(status.to_string())),
                Err(_) => Err(()),
            },
            Self::Detached { child: None, pid } => {
                if daemon::is_pid_alive(*pid) {
                    Ok(None)
                } else {
                    Ok(Some("process exited".into()))
                }
            }
        }
    }

    fn is_detached(&self) -> bool {
        matches!(self, Self::Detached { .. })
    }

    fn detach(&mut self) {
        if let Self::Owned(_) = self {
            let placeholder = Self::Detached {
                child: None,
                pid: 0,
            };
            let prev = std::mem::replace(self, placeholder);
            if let Self::Owned(child) = prev {
                let pid = child.id();
                *self = Self::Detached {
                    child: Some(child),
                    pid,
                };
            }
        }
    }
}

pub(super) struct Managed {
    process: EngineProcess,
    config: Backend,
    model: String,
    strata_lora: Option<(String, u64)>,
    endpoint: Endpoint,
    origin: Url,
    key: String,
    artifacts: Vec<Artifact>,
    adapters: BTreeMap<String, u64>,
    cache_prompt: bool,
    last_lora_state: Option<Option<Value>>,
    logs: EngineLog,
}

impl Managed {
    pub(super) fn normalize_strata_lora(
        backend: &Backend,
        selection: Option<(&str, f64)>,
    ) -> Option<(String, u64)> {
        if !backend.is_strata() {
            return None;
        }
        let (alias, scale) = selection?;
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let milli = ((scale * 1000.0).round() as u64).max(1);
        Some((alias.to_owned(), milli))
    }

    pub(super) fn start(
        config: &Backend,
        model: &str,
        transport: &Transport,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<Self, Error> {
        Self::start_with_strata_lora(config, model, None, transport, cancel, on_status)
    }

    pub(super) fn start_with_strata_lora(
        config: &Backend,
        model: &str,
        strata_lora: Option<(String, u64)>,
        transport: &Transport,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<Self, Error> {
        let is_strata = config.is_strata();
        let strata_exe: PathBuf;
        let (engine, model_file, model_digest, context_tokens, adapters, options) = match config {
            Backend::Llama {
                engine,
                model_file,
                model_digest,
                context_tokens,
                adapters,
                options,
            } => (
                engine.as_path(),
                model_file,
                model_digest,
                context_tokens,
                adapters,
                options,
            ),
            Backend::Strata {
                model_file,
                model_digest,
                context_tokens,
                adapters,
                options,
            } => {
                if !crate::embedded_engine::supported_on_this_platform() && !cfg!(test) {
                    return Err(Error::new(
                        "engine_start",
                        "TurnQ's built-in RustingStrata engine targets Windows and Linux x86_64. On macOS Apple Silicon, use `provider = \"llama.cpp\"` with Metal llama-server.",
                    ));
                }
                strata_exe = std::env::current_exe().map_err(|err| {
                    Error::new(
                        "engine_start",
                        format!(
                            "Could not locate the TurnQ executable for the built-in engine: {err}."
                        ),
                    )
                })?;
                (
                    strata_exe.as_path(),
                    model_file,
                    model_digest,
                    context_tokens,
                    adapters,
                    options,
                )
            }
            _ => unreachable!("called managed provider with an endpoint backend"),
        };
        let calculate_base_digest =
            model_digest.is_some() || adapters.iter().any(|entry| entry.base_digest.is_some());
        let (base, base_digest) = Artifact::load(
            model_file,
            model_digest.as_deref(),
            calculate_base_digest,
            "model",
            cancel,
            on_status,
        )?;
        let mut adapter_files = BTreeMap::new();
        let mut paths = BTreeSet::new();
        let mut artifacts = vec![base];
        for adapter in adapters {
            check_base_digest(adapter, base_digest.as_deref())?;
            let (artifact, _) = Artifact::load(
                &adapter.path,
                adapter.digest.as_deref(),
                adapter.digest.is_some(),
                "adapter",
                cancel,
                on_status,
            )?;
            if !paths.insert(artifact.path.clone()) || adapter_files.contains_key(&adapter.alias) {
                return Err(Error::new(
                    "configuration",
                    "Managed adapters require distinct aliases and GGUF files.",
                ));
            }
            adapter_files.insert(adapter.alias.clone(), artifact.path.clone());
            artifacts.push(artifact);
        }
        let mut effective_options = options.clone();
        if let Some(draft_path) = options.spec_draft_model.as_deref() {
            let wants_draft = options
                .spec_type
                .as_deref()
                .is_some_and(|s| s.starts_with("draft-"));
            let ram_ok = cfg!(test)
                || daemon::should_use_dflash_for_ram(
                    daemon::host_ram_bytes(),
                    Some(artifacts[0].stamp.size),
                );
            if wants_draft && ram_ok {
                let (draft_artifact, _) = Artifact::load(
                    draft_path,
                    options.spec_draft_sha256.as_deref(),
                    options.spec_draft_sha256.is_some(),
                    "draft model",
                    cancel,
                    on_status,
                )?;
                effective_options.spec_draft_model = Some(draft_artifact.path.clone());
                artifacts.push(draft_artifact);
            } else if wants_draft {
                // Keep 24 GB Macs with Q4_K_M out of swap by falling back to n-gram spec.
                effective_options.spec_type = Some("ngram-simple".into());
                effective_options.spec_draft_model = None;
                effective_options.spec_draft_sha256 = None;
                effective_options.spec_draft_n_max = Some(16);
            }
        }
        check_cancel(cancel)?;

        let family = crate::hardware::ModelFamily::from_hint(model, Some(artifacts[0].stamp.size));
        let effective_ctx = daemon::effective_context_tokens_for_model(
            *context_tokens,
            daemon::context_memory_for_backend(is_strata, family),
            Some(artifacts[0].stamp.size),
            model,
            options,
        );
        effective_options.parallel_sessions = if is_strata {
            Some(1)
        } else {
            Some(options.parallel_sessions.unwrap_or_else(|| {
                crate::hardware::default_parallel_sessions_with_spec(
                    crate::hardware::ModelFamily::from_hint(model, Some(artifacts[0].stamp.size)),
                    daemon::model_memory_bytes(),
                    Some(artifacts[0].stamp.size),
                    effective_ctx,
                    options.kv_cache_type.as_deref(),
                    effective_options.spec_type.as_deref(),
                )
            }))
        };
        let persist = if is_strata {
            daemon::should_persist_strata()
        } else {
            daemon::should_persist_engine(engine)
        };
        let fingerprint_engine = if is_strata {
            Path::new("turnq-strata-builtin")
        } else {
            engine
        };
        let active_strata_lora = if is_strata {
            match strata_lora {
                Some((alias, scale_milli)) => {
                    let path = adapter_files.get(&alias).cloned().ok_or_else(|| {
                        Error::new("adapter_unsupported", format!("Unknown adapter '{alias}'."))
                    })?;
                    Some((alias, path, scale_milli))
                }
                None => None,
            }
        } else {
            None
        };
        let strata_lora_key = active_strata_lora
            .as_ref()
            .map(|(alias, _, scale_milli)| (alias.clone(), *scale_milli));
        let fingerprint_adapters: BTreeMap<String, PathBuf> = if is_strata {
            active_strata_lora
                .as_ref()
                .map(|(alias, path, scale_milli)| (format!("{alias}@{scale_milli}"), path.clone()))
                .into_iter()
                .collect()
        } else {
            adapter_files.clone()
        };
        let fingerprint = daemon::compute_fingerprint(
            fingerprint_engine,
            &artifacts[0].path,
            model,
            effective_ctx,
            &fingerprint_adapters,
            &effective_options,
        );

        let engine_label = if is_strata {
            "TurnQ Engine"
        } else {
            "llama-server"
        };

        if persist {
            if let Some(record) = daemon::read_record() {
                if record.fingerprint == fingerprint && daemon::is_pid_alive(record.pid) {
                    on_status(&format!("Connecting to resident {engine_label}"));
                    if let Some(attached) = Self::try_attach_daemon(
                        &record,
                        config,
                        model,
                        strata_lora_key.clone(),
                        artifacts.clone(),
                        &adapter_files,
                        effective_options.cache_prompt,
                        transport,
                        cancel,
                        on_status,
                    ) {
                        daemon::touch_heartbeat(record.pid);
                        return Ok(attached);
                    }
                    if cancel.load(Ordering::Relaxed) {
                        return Err(Error::cancelled());
                    }
                }
                // Never keep two multi-GB models competing for unified RAM. That
                // includes a daemon for this model that no longer answers.
                if daemon::is_pid_alive(record.pid) {
                    on_status(&format!("Stopping previous {engine_label}"));
                    let _ = daemon::terminate_pid(record.pid);
                }
                daemon::remove_if_pid(record.pid);
            }
        }

        if is_strata && !cfg!(test) {
            if crate::gpu::dedicated().iter().any(|gpu| gpu.nvidia)
                && crate::embedded_engine::find_nvrtc().is_none()
            {
                let mb = if cfg!(windows) {
                    crate::embedded_engine::NVRTC_WIN_DOWNLOAD_MB
                } else {
                    crate::embedded_engine::NVRTC_LINUX_DOWNLOAD_MB
                };
                on_status(&format!(
                    "Downloading NVIDIA CUDA runtime ({mb} MB, Vulkan fallback if offline)"
                ));
                if let Err(err) =
                    crate::embedded_engine::ensure_nvrtc_if_nvidia(false, true, cancel)
                {
                    crate::logging::warn(
                        "engine",
                        &format!(
                            "NVRTC auto-download failed ({err}); continuing with Vulkan fallback"
                        ),
                    );
                    on_status("CUDA NVRTC unavailable, starting TurnQ Engine on Vulkan");
                }
            }
        }

        if effective_ctx < *context_tokens {
            on_status(&format!(
                "Starting {engine_label} (ctx {effective_ctx} for host RAM)"
            ));
        } else if effective_options
            .spec_type
            .as_deref()
            .is_some_and(|s| s.starts_with("draft-dflash"))
        {
            on_status(&format!("Starting {engine_label} (DFlash 2)"));
        } else {
            on_status(&format!("Starting {engine_label}"));
        }

        let mut current_opts = effective_options;
        let mut current_fp = fingerprint;
        let active_lora_arg = active_strata_lora
            .as_ref()
            .map(|(_, path, scale_milli)| (path.as_path(), *scale_milli as f64 / 1000.0));
        for _ in 0..3 {
            match Self::spawn_and_wait(
                engine,
                config,
                model,
                strata_lora_key.clone(),
                active_lora_arg,
                effective_ctx,
                artifacts.clone(),
                &adapter_files,
                &current_opts,
                transport,
                cancel,
                on_status,
                persist,
                &current_fp,
            ) {
                Ok(managed) => return Ok(managed),
                Err(err)
                    if has_lazy_load_args(&current_opts.extra_args)
                        && is_unsupported_lazy_load_error(&err) =>
                {
                    on_status(
                        "Lazy mmap flags unsupported by this llama-server, retrying with defaults",
                    );
                    current_opts.extra_args = strip_lazy_load_args(&current_opts.extra_args);
                    current_fp = daemon::compute_fingerprint(
                        fingerprint_engine,
                        &artifacts[0].path,
                        model,
                        effective_ctx,
                        &fingerprint_adapters,
                        &current_opts,
                    );
                }
                Err(err)
                    if current_opts
                        .spec_type
                        .as_deref()
                        .is_some_and(|s| s.starts_with("draft-"))
                        && is_unsupported_draft_error(&err) =>
                {
                    if family == crate::hardware::ModelFamily::KernQwen4 {
                        on_status(
                            "MTP decoding unsupported by this llama-server, continuing without speculation",
                        );
                        current_opts.spec_type = None;
                        current_opts.spec_draft_model = None;
                        current_opts.spec_draft_sha256 = None;
                        current_opts.spec_draft_n_max = None;
                    } else {
                        on_status(
                            "Draft spec unsupported by this llama-server, falling back to ngram-simple",
                        );
                        current_opts.spec_type = Some("ngram-simple".into());
                        current_opts.spec_draft_model = None;
                        current_opts.spec_draft_sha256 = None;
                        current_opts.spec_draft_n_max = Some(16);
                    }
                    current_fp = daemon::compute_fingerprint(
                        fingerprint_engine,
                        &artifacts[0].path,
                        model,
                        effective_ctx,
                        &fingerprint_adapters,
                        &current_opts,
                    );
                }
                Err(err) => return Err(err),
            }
        }
        unreachable!("fallback loop returns within 3 attempts")
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_and_wait(
        engine: &Path,
        config: &Backend,
        model: &str,
        strata_lora: Option<(String, u64)>,
        active_strata_lora: Option<(&Path, f64)>,
        effective_ctx: u32,
        artifacts: Vec<Artifact>,
        adapter_files: &BTreeMap<String, PathBuf>,
        options: &LlamaOptions,
        transport: &Transport,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
        persist: bool,
        fingerprint: &str,
    ) -> Result<Self, Error> {
        for attempt in 0..2 {
            match Self::spawn_and_wait_once(
                engine,
                config,
                model,
                strata_lora.clone(),
                active_strata_lora,
                effective_ctx,
                artifacts.clone(),
                adapter_files,
                options,
                transport,
                cancel,
                on_status,
                persist,
                fingerprint,
            ) {
                Ok(managed) => return Ok(managed),
                Err(error)
                    if attempt == 0
                        && !cancel.load(Ordering::Relaxed)
                        && is_port_race_error(&error) =>
                {
                    // Another process can claim the ephemeral port between `drop(listener)`
                    // and `llama-server` binding it; retry once with a fresh loopback port.
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        unreachable!("loop returns on attempt 1")
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_and_wait_once(
        engine: &Path,
        config: &Backend,
        model: &str,
        strata_lora: Option<(String, u64)>,
        active_strata_lora: Option<(&Path, f64)>,
        effective_ctx: u32,
        artifacts: Vec<Artifact>,
        adapter_files: &BTreeMap<String, PathBuf>,
        options: &LlamaOptions,
        transport: &Transport,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
        persist: bool,
        fingerprint: &str,
    ) -> Result<Self, Error> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .map_err(|_| Error::new("engine_start", "Could not reserve a loopback port."))?;
        let port = listener
            .local_addr()
            .map_err(|_| {
                Error::new(
                    "engine_start",
                    "Could not inspect the reserved loopback port.",
                )
            })?
            .port();
        let origin = Url::parse(&format!("http://127.0.0.1:{port}/")).expect("valid loopback URL");
        let endpoint = Endpoint::new(&format!("http://127.0.0.1:{port}/v1"))?;
        let key = engine_key()?;
        let is_strata = config.is_strata();
        let mut command = Command::new(engine);
        let strata_nvrtc_path = if is_strata {
            let nvrtc_path = crate::embedded_engine::find_nvrtc().map(|s| s.path);
            command.arg("__engine-serve");
            command.args(build_strata_args(
                port,
                &artifacts[0].path,
                model,
                effective_ctx,
                active_strata_lora,
                options,
                nvrtc_path.as_deref(),
                daemon::host_ram_bytes(),
                crate::gpu::primary_vram_bytes(),
            ));
            nvrtc_path
        } else {
            command.args(build_llama_args(
                port,
                &artifacts[0].path,
                model,
                effective_ctx,
                adapter_files,
                options,
            ));
            None
        };
        command.env_clear();
        for name in [
            "PATH",
            "HOME",
            "SystemRoot",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
            "GGML_METAL_PATH_RESOURCES",
            "CUDA_PATH",
            "CUDA_HOME",
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "GGML_VK_VISIBLE_DEVICES",
            "VK_ICD_FILENAMES",
            "STRATA_NVRTC",
            "STRATA_BACKEND",
            "STRATA_RAM_FLOOR_MB",
            "STRATA_DIRECT_ROWS",
            "STRATA_PRELOAD_PLE",
        ] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        let mut log = None;
        let stderr = match persist.then(daemon::open_engine_log).flatten() {
            Some((writer, reader)) => {
                log = Some(reader);
                Stdio::from(writer)
            }
            None => Stdio::piped(),
        };
        if is_strata {
            command.env("TURNQ_ENGINE_API_KEY", &key);
            // On Linux, `libnvrtc.so.12` dynamically loads `libnvrtc-builtins.so.12.9`
            // from the library search path; prepend TurnQ's NVRTC cache directory.
            #[cfg(target_os = "linux")]
            if let Some(nvrtc_dir) = strata_nvrtc_path.as_deref().and_then(Path::parent) {
                let mut paths = vec![nvrtc_dir.to_path_buf()];
                if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
                    paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(paths) {
                    command.env("LD_LIBRARY_PATH", joined);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = &strata_nvrtc_path;
        } else {
            command.env("LLAMA_API_KEY", &key);
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr);
        isolate_engine_signals(&mut command);
        drop(listener);
        let engine_label = if is_strata {
            "TurnQ Engine"
        } else {
            "llama-server"
        };
        let mut child = command.spawn().map_err(|error| {
            crate::logging::error(
                "engine",
                &format!("spawn failed path={} error={error}", engine.display()),
            );
            Error::new(
                "engine_start",
                format!(
                    "Could not start {engine_label} at '{}': {error}.",
                    engine.display()
                ),
            )
        })?;
        crate::logging::info(
            "engine",
            &format!(
                "spawned {engine_label} pid={} port={} model={model} ctx={effective_ctx}",
                child.id(),
                port
            ),
        );
        let logs = match log {
            Some(log) => EngineLog::follow(log),
            None => EngineLog::attach(child.stderr.take()),
        };
        let mut managed = Self {
            process: EngineProcess::Owned(child),
            config: config.clone(),
            model: model.to_owned(),
            strata_lora,
            endpoint,
            origin,
            key,
            artifacts,
            adapters: BTreeMap::new(),
            cache_prompt: options.cache_prompt,
            last_lora_state: None,
            logs,
        };
        // The daemon is recorded and watched before it is ready. A TurnQ that exits
        // while the model loads then leaves an engine the next start reuses and the
        // watchdog stops, never an unreachable process holding the model in memory.
        if persist {
            let pid = managed.process.pid();
            let now = daemon::now_unix();
            let idle_secs = daemon::idle_timeout_secs();
            let record = daemon::DaemonRecord {
                pid,
                port,
                key: managed.key.clone(),
                fingerprint: fingerprint.to_owned(),
                model: model.to_owned(),
                context_tokens: effective_ctx,
                started_at_unix: now,
                last_used_unix: now,
                idle_timeout_secs: idle_secs,
                resident: daemon::keeps_engine_resident(),
            };
            if daemon::write_record(&record).is_ok() {
                managed.process.detach();
                // Before the watchdog looks for the processes using the engine.
                daemon::register_client(pid);
                daemon::spawn_idle_watchdog(pid, port, idle_secs);
            }
        }
        let client = &transport.client;
        let ready = transport
            .runtime
            .block_on(wait_or_cancel(
                managed.wait_for_ready(client, adapter_files, on_status),
                cancel,
            ))
            .and_then(|mapping| {
                managed.adapters = mapping;
                managed.check_files()
            });
        match ready {
            Ok(()) => {
                // Loading stages are over. Errors after this are read from the file.
                managed.logs.stop_following();
                Ok(managed)
            }
            Err(error) => {
                crate::logging::error(
                    "engine",
                    &format!(
                        "not ready model={model} code={} {}",
                        error.code, error.message
                    ),
                );
                managed.discard();
                Err(error)
            }
        }
    }

    /// Stops an engine that is not usable, including one already recorded.
    pub(super) fn discard(mut self) {
        let pid = self.process.pid();
        match &mut self.process {
            EngineProcess::Detached {
                child: Some(child), ..
            } => {
                let _ = child.kill();
                let _ = child.wait();
            }
            EngineProcess::Detached { child: None, .. } => {
                let _ = daemon::terminate_pid(pid);
            }
            // Dropping an owned engine stops it.
            EngineProcess::Owned(_) => {}
        }
        daemon::remove_if_pid(pid);
    }

    #[allow(clippy::too_many_arguments)]
    fn try_attach_daemon(
        record: &daemon::DaemonRecord,
        config: &Backend,
        model: &str,
        strata_lora: Option<(String, u64)>,
        artifacts: Vec<Artifact>,
        adapter_files: &BTreeMap<String, PathBuf>,
        cache_prompt: bool,
        transport: &Transport,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
    ) -> Option<Self> {
        let origin = Url::parse(&format!("http://127.0.0.1:{}/", record.port)).ok()?;
        let endpoint = Endpoint::new(&format!("http://127.0.0.1:{}/v1", record.port)).ok()?;
        let client = &transport.client;
        let mut candidate = Self {
            process: EngineProcess::Detached {
                child: None,
                pid: record.pid,
            },
            config: config.clone(),
            model: model.to_owned(),
            strata_lora,
            endpoint,
            origin,
            key: record.key.clone(),
            artifacts,
            adapters: BTreeMap::new(),
            cache_prompt,
            last_lora_state: None,
            logs: EngineLog::attach(None),
        };
        let health_url = candidate.origin.join("health").ok()?;
        let slots_url = candidate.slot_url();
        let mapping = transport
            .runtime
            .block_on(wait_or_cancel(
                async {
                    // Another TurnQ may have started this daemon moments ago. Wait
                    // while it loads the model instead of starting a second engine.
                    let deadline = Instant::now() + ENGINE_START_TIMEOUT;
                    let mut liveness_check = Instant::now() + Duration::from_secs(1);
                    loop {
                        let health = client
                            .get(health_url.clone())
                            .timeout(ENGINE_PROBE_TIMEOUT)
                            .send()
                            .await;
                        if health.is_ok_and(|r| r.status().is_success()) {
                            break;
                        }
                        if Instant::now() >= liveness_check {
                            if Instant::now() >= deadline || !daemon::is_pid_alive(record.pid) {
                                return Err(Error::new("engine_not_ready", "daemon unhealthy"));
                            }
                            on_status("Loading model into memory");
                            liveness_check = Instant::now() + Duration::from_secs(1);
                        }
                        tokio::time::sleep(ENGINE_PROBE_INTERVAL).await;
                    }
                    let auth = client
                        .get(slots_url)
                        .bearer_auth(&candidate.key)
                        .timeout(ENGINE_START_REQUEST_TIMEOUT)
                        .send()
                        .await;
                    if !auth.is_ok_and(|r| {
                        r.status().is_success()
                            || r.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE
                    }) {
                        return Err(Error::new("engine_start", "daemon auth mismatch"));
                    }
                    if adapter_files.is_empty() || config.is_strata() {
                        return Ok(BTreeMap::new());
                    }
                    let lora_url = candidate.origin.join("lora-adapters").expect("valid URL");
                    let resp = client
                        .get(lora_url)
                        .bearer_auth(&candidate.key)
                        .timeout(Duration::from_secs(2))
                        .send()
                        .await
                        .map_err(|_| Error::new("adapter_incompatible", "lora query failed"))?;
                    if !resp.status().is_success() {
                        return Err(Error::new("adapter_incompatible", "lora query rejected"));
                    }
                    let entries = engine_json(resp).await?;
                    map_adapters(&entries, adapter_files)
                },
                cancel,
            ))
            .ok()?;
        candidate.adapters = mapping;
        candidate.check_files().ok()?;
        daemon::register_client(record.pid);
        Some(candidate)
    }

    async fn wait_for_ready(
        &mut self,
        client: &reqwest::Client,
        adapter_files: &BTreeMap<String, PathBuf>,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<BTreeMap<String, u64>, Error> {
        let deadline = Instant::now() + ENGINE_START_TIMEOUT;
        let health_url = self.origin.join("health").expect("valid health URL");
        let mut last_stage = String::from("Loading model into memory");
        on_status(&last_stage);
        loop {
            if let Some(stage) = self.logs.current_stage() {
                if stage != last_stage {
                    on_status(&stage);
                    last_stage = stage;
                }
            }
            self.check_running()?;
            if Instant::now() >= deadline {
                let tail = self
                    .logs
                    .recent_error_summary()
                    .map(|summary| format!(" Last engine output: {summary}"))
                    .unwrap_or_default();
                let label = if self.config.is_strata() {
                    "TurnQ Engine"
                } else {
                    "llama-server"
                };
                return Err(Error::new(
                    "engine_not_ready",
                    format!("{label} did not become ready within three minutes.{tail}"),
                ));
            }
            let response = client
                .get(health_url.clone())
                .timeout(ENGINE_PROBE_TIMEOUT)
                .send()
                .await;
            if response.is_ok_and(|response| response.status().is_success()) {
                self.check_running()?;
                break;
            }
            tokio::time::sleep(ENGINE_PROBE_INTERVAL).await;
        }
        on_status("Verifying local engine");
        let slots = self.slot_url();
        // These one-shot checks establish authentication. A busy engine can answer
        // them more slowly than a health or recovery polling interval.
        let unauthenticated = client
            .get(slots.clone())
            .timeout(ENGINE_START_REQUEST_TIMEOUT)
            .send()
            .await;
        let authenticated = client
            .get(slots)
            .bearer_auth(&self.key)
            .timeout(ENGINE_START_REQUEST_TIMEOUT)
            .send()
            .await;
        if !unauthenticated.is_ok_and(|response| {
            matches!(
                response.status(),
                reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
            )
        }) || !authenticated.is_ok_and(|response| response.status().is_success())
        {
            let label = if self.config.is_strata() {
                "TurnQ Engine"
            } else {
                "llama-server"
            };
            return Err(Error::new(
                "engine_start",
                format!("{label} did not provide an authenticated slot endpoint."),
            ));
        }
        if adapter_files.is_empty() || self.config.is_strata() {
            return Ok(BTreeMap::new());
        }
        on_status("Checking VELM LoRA adapter");
        let url = self
            .origin
            .join("lora-adapters")
            .expect("valid adapter URL");
        let response = client
            .get(url)
            .bearer_auth(&self.key)
            .timeout(ENGINE_START_REQUEST_TIMEOUT)
            .send()
            .await
            .map_err(|_| {
                Error::new(
                    "adapter_incompatible",
                    "Could not read the loaded LoRA adapters.",
                )
            })?;
        if !response.status().is_success() {
            return Err(Error::new(
                "adapter_incompatible",
                "llama-server rejected the loaded adapter query.",
            ));
        }
        let entries = engine_json(response).await?;
        map_adapters(&entries, adapter_files)
    }

    fn check_running(&mut self) -> Result<(), Error> {
        let label = if self.config.is_strata() {
            "TurnQ Engine"
        } else {
            "llama-server"
        };
        match self.process.try_exited() {
            Ok(None) => Ok(()),
            Ok(Some(status)) => {
                // Give the stderr reader a moment to drain the final error lines.
                for _ in 0..5 {
                    if self.logs.recent_error_summary().is_some() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                let detail = match self.logs.recent_error_summary() {
                    Some(summary) => format!(": {summary}"),
                    None => ". Check the engine build and GGUF artifacts.".to_owned(),
                };
                Err(Error::new(
                    "engine_start",
                    format!("{label} exited during startup ({status}){detail}"),
                ))
            }
            Err(()) => Err(Error::new(
                "engine_start",
                format!("Could not inspect the {label} process."),
            )),
        }
    }

    pub(super) fn is_running(&mut self) -> bool {
        matches!(self.process.try_exited(), Ok(None))
    }

    pub(super) fn matches(&self, config: &Backend) -> bool {
        &self.config == config
    }

    pub(super) fn matches_strata_lora(&self, want: &Option<(String, u64)>) -> bool {
        !self.config.is_strata() || &self.strata_lora == want
    }

    pub(super) fn has_model(&self, model: &str) -> bool {
        self.model == model
    }

    pub(super) fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    pub(super) fn check_files(&self) -> Result<(), Error> {
        for artifact in &self.artifacts {
            artifact.check_unchanged()?;
        }
        Ok(())
    }

    pub(super) fn scales(&self, selection: Option<(&str, f64)>) -> Option<Value> {
        if self.adapters.is_empty() || self.config.is_strata() {
            return None;
        }
        let scales = self
            .adapters
            .iter()
            .map(|(alias, id)| {
                let scale = selection
                    .filter(|(selected, _)| *selected == alias)
                    .map_or(0.0, |(_, scale)| scale);
                json!({ "id": id, "scale": scale })
            })
            .collect();
        Some(Value::Array(scales))
    }

    /// Whether this process has sent the engine a request.
    pub(super) fn was_used(&self) -> bool {
        self.last_lora_state.is_some()
    }

    /// Marks the engine as used and says whether its prompt cache may serve this request.
    pub(super) fn begin_request(&mut self, scales: &Option<Value>) -> bool {
        if self.process.is_detached() {
            daemon::touch_heartbeat(self.process.pid());
        }
        self.last_lora_state = Some(scales.clone());
        // llama-server stores the LoRA scales with each slot's cache and clears that
        // cache for a request with other scales. A check here across all processes
        // would flush every session's slot whenever two sessions use different adapters.
        self.cache_prompt
    }

    /// Tokens of a chat request as the engine reads it, by its own chat template
    /// and tokenizer. Neither touches the model. `None` when the engine cannot
    /// tell.
    pub(super) async fn count_tokens(
        &self,
        client: &reqwest::Client,
        body: &Value,
    ) -> Option<usize> {
        let ask = |path: &str, body: &Value| {
            let url = self.origin.join(path).expect("valid engine URL");
            let request = client.post(url).bearer_auth(&self.key).json(body);
            async move {
                let response = request.timeout(COUNT_TIMEOUT).send().await.ok()?;
                response.error_for_status().ok()?.json::<Value>().await.ok()
            }
        };
        let rendered = ask("apply-template", body).await?;
        let prompt = rendered["prompt"].as_str()?;
        let tokens = json!({"content": prompt, "add_special": true, "parse_special": true});
        Some(ask("tokenize", &tokens).await?["tokens"].as_array()?.len())
    }

    fn slot_url(&self) -> Url {
        self.origin
            .join("slots?fail_on_no_slot=1")
            .expect("valid slots URL")
    }

    pub(super) async fn wait_for_idle(&self, client: &reqwest::Client) -> bool {
        let url = self.slot_url();
        tokio::time::timeout(ENGINE_CANCEL_TIMEOUT, async {
            let mut idle = false;
            loop {
                let response = client
                    .get(url.clone())
                    .bearer_auth(&self.key)
                    .timeout(ENGINE_PROBE_TIMEOUT)
                    .send()
                    .await;
                let available = response.is_ok_and(|response| response.status().is_success());
                // Allow a just-disconnected request time to leave the engine queue.
                if idle && available {
                    break;
                }
                idle = available;
                tokio::time::sleep(ENGINE_PROBE_INTERVAL).await;
            }
        })
        .await
        .is_ok()
    }
}

impl Drop for Managed {
    fn drop(&mut self) {
        match &mut self.process {
            EngineProcess::Owned(child) => {
                if !matches!(child.try_wait(), Ok(Some(_))) {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            EngineProcess::Detached { child, pid } => {
                if daemon::release_client(*pid) {
                    match child {
                        // Waiting also keeps a dead engine from looking alive.
                        Some(child) => {
                            let _ = child.kill();
                            let _ = child.wait();
                        }
                        None => {
                            let _ = daemon::terminate_pid(*pid);
                        }
                    }
                    daemon::remove_if_pid(*pid);
                }
            }
        }
    }
}

fn has_flag(extra_args: &[String], flag: &str) -> bool {
    extra_args
        .iter()
        .any(|arg| arg == flag || arg.starts_with(&format!("{flag}=")))
}

#[allow(clippy::too_many_arguments)]
fn build_strata_args(
    port: u16,
    model_path: &Path,
    model_alias: &str,
    context_tokens: u32,
    active_lora: Option<(&Path, f64)>,
    options: &LlamaOptions,
    nvrtc_path: Option<&Path>,
    host_ram_bytes: Option<u64>,
    primary_vram_bytes: Option<u64>,
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("--host"),
        OsString::from("127.0.0.1"),
        OsString::from("--port"),
        OsString::from(port.to_string()),
        OsString::from("--model"),
        model_path.as_os_str().to_owned(),
        OsString::from("--alias"),
        OsString::from(model_alias),
        OsString::from("--ctx-size"),
        OsString::from(context_tokens.to_string()),
        OsString::from("--vram-margin"),
        OsString::from("512"),
        OsString::from("--watchdog"),
    ];
    if !options.cache_prompt {
        args.push(OsString::from("--no-cache-prompt"));
    }
    let vram_gib = primary_vram_bytes.map(|b| b as f64 / crate::hardware::GIB as f64);
    let default_kv = if vram_gib.is_some_and(|g| g <= 6.5) {
        "q4"
    } else {
        "q8"
    };
    let kv = options.kv_cache_type.as_deref().unwrap_or(default_kv);
    args.push(OsString::from("--kv"));
    args.push(OsString::from(kv));

    if options.spec_type.as_deref() == Some("draft-mtp") {
        // On discrete GPUs with offloaded MoE experts, RustingStrata benchmarks show
        // `--mtp 1` gives the best net throughput without draft verification stall.
        let mtp_n = if vram_gib.is_some_and(|g| g < 22.0) {
            1
        } else {
            options.spec_draft_n_max.unwrap_or(1).clamp(1, 2)
        };
        args.push(OsString::from("--mtp"));
        args.push(OsString::from(mtp_n.to_string()));
    }

    let mut has_ple_rows = false;
    let mut has_cache_ram = false;
    let mut extras = options.extra_args.iter().peekable();
    while let Some(extra) = extras.next() {
        match extra.as_str() {
            "--ple" => {
                if let Some(val) = extras.next() {
                    args.push(OsString::from("--ple"));
                    args.push(OsString::from(val));
                }
            }
            "--ple-rows" => {
                if let Some(val) = extras.next() {
                    has_ple_rows = true;
                    args.push(OsString::from("--ple-rows"));
                    args.push(OsString::from(val));
                }
            }
            "--cache-ram" => {
                if let Some(val) = extras.next() {
                    has_cache_ram = true;
                    args.push(OsString::from("--cache-ram"));
                    args.push(OsString::from(val));
                }
            }
            "--reasoning-budget" | "--thinking-budget" => {
                if let Some(val) = extras.next() {
                    args.push(OsString::from("--reasoning-budget"));
                    args.push(OsString::from(val));
                }
            }
            "--backend" | "--chunk" => {
                if let Some(val) = extras.next() {
                    args.push(OsString::from(extra));
                    args.push(OsString::from(val));
                }
            }
            s if s.starts_with("--ple=")
                || s.starts_with("--ple-rows=")
                || s.starts_with("--cache-ram=")
                || s.starts_with("--reasoning-budget=")
                || s.starts_with("--backend=") =>
            {
                if s.starts_with("--ple-rows=") {
                    has_ple_rows = true;
                }
                if s.starts_with("--cache-ram=") {
                    has_cache_ram = true;
                }
                if let Some((flag, val)) = s.split_once('=') {
                    args.push(OsString::from(flag));
                    args.push(OsString::from(val));
                }
            }
            // Drop llama.cpp-only flags (`-ot per_layer_token_embd=CPU`, `--load-mode`, etc.).
            "-ot" | "--override-tensor" | "--load-mode" | "--lazy-mode" | "--reasoning"
            | "--flash-attn" | "-fa" | "--top-k" | "--n-gpu-layers" | "-ngl" => {
                let _ = extras.next();
            }
            _ => {}
        }
    }

    if !has_ple_rows {
        let ram_gb = host_ram_bytes.map(|b| b / crate::hardware::GIB);
        let mode = if cfg!(target_os = "linux") && ram_gb.is_some_and(|g| g <= 18) {
            "disk"
        } else {
            "auto"
        };
        args.push(OsString::from("--ple-rows"));
        args.push(OsString::from(mode));
    }

    if !has_cache_ram {
        let cache_mib = crate::hardware::qwen4_cache_ram_mib(host_ram_bytes);
        args.push(OsString::from("--cache-ram"));
        args.push(OsString::from(cache_mib.to_string()));
    }

    if let Some((path, scale)) = active_lora {
        args.push(OsString::from("--lora"));
        if (scale - 1.0).abs() < 1e-6 {
            args.push(path.as_os_str().to_owned());
        } else {
            let mut spec = path.as_os_str().to_owned();
            spec.push(format!(":{scale}"));
            args.push(spec);
        }
    }

    if let Some(nvrtc) = nvrtc_path {
        args.push(OsString::from("--nvrtc"));
        args.push(nvrtc.as_os_str().to_owned());
    }
    args
}

fn build_llama_args(
    port: u16,
    model_path: &Path,
    model_alias: &str,
    context_tokens: u32,
    adapter_files: &BTreeMap<String, PathBuf>,
    options: &LlamaOptions,
) -> Vec<OsString> {
    build_llama_args_for(
        port,
        model_path,
        model_alias,
        context_tokens,
        adapter_files,
        options,
        cfg!(windows),
    )
}

/// `engine_fits`: the engine splits the model between a graphics card and system
/// memory itself (llama.cpp `--fit`), as a card with its own memory needs. A layer
/// count or a tensor override turns that off, so neither is passed. llama.cpp
/// keeps the Engram table on the CPU without the override.
fn build_llama_args_for(
    port: u16,
    model_path: &Path,
    model_alias: &str,
    context_tokens: u32,
    adapter_files: &BTreeMap<String, PathBuf>,
    options: &LlamaOptions,
    engine_fits: bool,
) -> Vec<OsString> {
    // Each TurnQ process sharing the engine gets its own slot. Without a unified KV
    // cache llama-server splits --ctx-size evenly, so every slot keeps the full context.
    let slots = options.parallel_sessions.unwrap_or(1).max(1);
    let mut args = vec![
        OsString::from("--host"),
        OsString::from("127.0.0.1"),
        OsString::from("--port"),
        OsString::from(port.to_string()),
        OsString::from("--model"),
        model_path.as_os_str().to_owned(),
        OsString::from("--alias"),
        OsString::from(model_alias),
        OsString::from("--ctx-size"),
        OsString::from((u64::from(context_tokens) * u64::from(slots)).to_string()),
        OsString::from("--parallel"),
        OsString::from(slots.to_string()),
        OsString::from("--offline"),
        OsString::from("--no-webui"),
    ];
    if !engine_fits
        && !has_flag(&options.extra_args, "--n-gpu-layers")
        && !has_flag(&options.extra_args, "-ngl")
        && !has_flag(&options.extra_args, "--gpu-layers")
    {
        args.push(OsString::from("--n-gpu-layers"));
        args.push(OsString::from("99"));
    }
    if !has_flag(&options.extra_args, "--warmup") && !has_flag(&options.extra_args, "--no-warmup") {
        args.push(OsString::from("--no-warmup"));
    }
    if !options.cache_prompt {
        args.push(OsString::from("--no-cache-prompt"));
    }
    if let Some(kv_type) = &options.kv_cache_type {
        args.push(OsString::from("--cache-type-k"));
        args.push(OsString::from(kv_type));
        args.push(OsString::from("--cache-type-v"));
        args.push(OsString::from(kv_type));
        if !has_flag(&options.extra_args, "--flash-attn") && !has_flag(&options.extra_args, "-fa") {
            args.push(OsString::from("--flash-attn"));
            args.push(OsString::from("on"));
        }
    }
    if let Some(spec_type) = &options.spec_type {
        args.push(OsString::from("--spec-type"));
        args.push(OsString::from(spec_type));
        if let Some(draft_model) = &options.spec_draft_model {
            args.push(OsString::from("--model-draft"));
            args.push(draft_model.as_os_str().to_owned());
        }
        let n_max = if spec_type == "draft-mtp" {
            options.spec_draft_n_max
        } else {
            let default_n_max = if spec_type.starts_with("draft-dflash") {
                7
            } else {
                16
            };
            Some(options.spec_draft_n_max.unwrap_or(default_n_max))
        };
        if let Some(n) = n_max {
            args.push(OsString::from("--spec-draft-n-max"));
            args.push(OsString::from(n.to_string()));
        }
    }
    if !adapter_files.is_empty() {
        args.push(OsString::from("--lora-init-without-apply"));
        for path in adapter_files.values() {
            args.push(OsString::from("--lora"));
            args.push(path.as_os_str().to_owned());
        }
    }
    let mut extras = options.extra_args.iter().peekable();
    while let Some(extra) = extras.next() {
        if engine_fits
            && matches!(extra.as_str(), "-ot" | "--override-tensor")
            && extras.peek().is_some_and(|value| *value == ENGRAM_ON_CPU)
        {
            extras.next();
            continue;
        }
        args.push(OsString::from(extra));
    }
    args
}

/// The override TurnQ writes into Qwen4 profiles next to `--ple`.
const ENGRAM_ON_CPU: &str = "per_layer_token_embd=CPU";

fn is_port_race_error(err: &Error) -> bool {
    if err.code != "engine_start" {
        return false;
    }
    let lower = err.message.to_ascii_lowercase();
    lower.contains("authenticated slot endpoint") || lower.contains("address already in use")
}

fn is_unsupported_draft_error(err: &Error) -> bool {
    if err.code != "engine_start" {
        return false;
    }
    let lower = err.message.to_ascii_lowercase();
    lower.contains("invalid argument")
        || lower.contains("unknown argument")
        || lower.contains("spec-type")
        || lower.contains("dflash")
        || lower.contains("draft-mtp")
        || lower.contains("mtp")
        || lower.contains("model-draft")
}

fn has_lazy_load_args(extra_args: &[String]) -> bool {
    has_flag(extra_args, "--load-mode") || has_flag(extra_args, "--lazy-mode")
}

fn is_unsupported_lazy_load_error(err: &Error) -> bool {
    if err.code != "engine_start" {
        return false;
    }
    let lower = err.message.to_ascii_lowercase();
    lower.contains("load-mode") || lower.contains("lazy-mode")
}

fn strip_lazy_load_args(extra_args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(extra_args.len());
    let mut iter = extra_args.iter().peekable();
    while let Some(arg) = iter.next() {
        if arg == "--load-mode" || arg == "--lazy-mode" {
            let _ = iter.next();
            continue;
        }
        if arg.starts_with("--load-mode=") || arg.starts_with("--lazy-mode=") {
            continue;
        }
        out.push(arg.clone());
    }
    out
}

pub(super) fn isolate_engine_signals(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    // Without a console of its own the engine would end with the window of the
    // TurnQ that started it, also while another window still uses it.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
}

fn engine_key() -> Result<String, Error> {
    let mut secret = [0; 32];
    getrandom::fill(&mut secret)
        .map_err(|_| Error::new("engine_start", "Could not create a local engine API key."))?;
    let mut key = String::new();
    for byte in secret {
        write!(key, "{byte:02x}").expect("writing to a string cannot fail");
    }
    Ok(key)
}

async fn engine_json(mut response: reqwest::Response) -> Result<Value, Error> {
    let mut data = Vec::new();
    while let Some(bytes) = response
        .chunk()
        .await
        .map_err(|_| Error::protocol("Could not read llama-server adapter metadata."))?
    {
        if data.len() + bytes.len() > MAX_ENGINE_METADATA_BYTES {
            return Err(Error::protocol(
                "llama-server adapter metadata exceeded 1 MiB.",
            ));
        }
        data.extend_from_slice(&bytes);
    }
    serde_json::from_slice(&data)
        .map_err(|_| Error::protocol("llama-server adapter metadata was not valid JSON."))
}

fn map_adapters(
    entries: &Value,
    adapter_files: &BTreeMap<String, PathBuf>,
) -> Result<BTreeMap<String, u64>, Error> {
    let mismatch = || {
        Error::new(
            "adapter_incompatible",
            "llama-server loaded adapters do not match the configured LoRA files.",
        )
    };
    let entries = entries.as_array().ok_or_else(mismatch)?;
    if entries.len() != adapter_files.len() {
        return Err(mismatch());
    }
    let mut mapped = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for entry in entries {
        let id = entry
            .get("id")
            .and_then(Value::as_u64)
            .filter(|&id| ids.insert(id))
            .ok_or_else(mismatch)?;
        let path = entry["path"].as_str().ok_or_else(mismatch)?;
        let path = Path::new(path).canonical().map_err(|_| mismatch())?;
        let (alias, _) = adapter_files
            .iter()
            .find(|(_, configured)| **configured == path)
            .ok_or_else(mismatch)?;
        if mapped.insert(alias.clone(), id).is_some() {
            return Err(mismatch());
        }
    }
    Ok(mapped)
}

pub(super) fn validate_adapter(
    model_file: &Path,
    model_digest: Option<&str>,
    adapter: &LocalAdapter,
) -> Result<(), Error> {
    let cancel = AtomicBool::new(false);
    let mut noop = |_: &str| {};
    let (_, base_digest) = Artifact::load(
        model_file,
        model_digest,
        model_digest.is_some() || adapter.base_digest.is_some(),
        "model",
        &cancel,
        &mut noop,
    )?;
    check_base_digest(adapter, base_digest.as_deref())?;
    Artifact::load(
        &adapter.path,
        adapter.digest.as_deref(),
        adapter.digest.is_some(),
        "adapter",
        &cancel,
        &mut noop,
    )?;
    Ok(())
}

/// Record a freshly-verified GGUF artifact's kernel stamp + SHA-256 so the next
/// `llama-server` startup verifies integrity in <1 ms instead of re-hashing
/// multi-gigabyte weights synchronously before spawning.
pub(crate) fn record_verified_artifact(path: &Path, sha256: &str) {
    if cfg!(test) {
        return;
    }
    let Some(cache_path) = verified_cache_path() else {
        return;
    };
    let Ok(canonical) = path.canonical() else {
        return;
    };
    let Ok(metadata) = canonical.metadata() else {
        return;
    };
    if !metadata.is_file() {
        return;
    }
    let stamp = FileStamp::new(&metadata);
    store_cached_digest_at(&cache_path, &canonical, &stamp, sha256);
}

fn check_base_digest(adapter: &LocalAdapter, model_digest: Option<&str>) -> Result<(), Error> {
    if let Some(expected) = &adapter.base_digest {
        if !model_digest.is_some_and(|actual| digest_matches(expected, actual)) {
            return Err(Error::new(
                "adapter_incompatible",
                format!(
                    "Adapter '{}' declares a different base model digest.",
                    adapter.alias
                ),
            ));
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Artifact {
    configured: PathBuf,
    path: PathBuf,
    stamp: FileStamp,
}

impl Artifact {
    fn load(
        configured: &Path,
        expected_digest: Option<&str>,
        calculate_digest: bool,
        kind: &'static str,
        cancel: &AtomicBool,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<(Self, Option<String>), Error> {
        let artifact_error = |details: &str| {
            let code = if kind == "adapter" {
                "adapter_incompatible"
            } else {
                "artifact_invalid"
            };
            Error::new(
                code,
                format!("Invalid {kind} GGUF '{}': {details}.", configured.display()),
            )
        };
        check_cancel(cancel)?;
        let path = configured
            .canonical()
            .map_err(|_| artifact_error("could not resolve file"))?;
        let metadata = path
            .metadata()
            .map_err(|_| artifact_error("could not read metadata"))?;
        if !metadata.is_file() {
            return Err(artifact_error("requires a regular file"));
        }
        let file = File::open(&path).map_err(|_| artifact_error("could not open file"))?;
        let stamp = FileStamp::new(&metadata);
        let opened_stamp = file
            .metadata()
            .map_err(|_| artifact_error("could not read open file metadata"))?;
        if FileStamp::new(&opened_stamp) != stamp {
            return Err(artifact_error("file changed while opening"));
        }
        let mut reader = BufReader::new(file);
        let mut header = [0; 4];
        if reader.read_exact(&mut header).is_err() || &header != b"GGUF" {
            return Err(artifact_error("missing GGUF signature"));
        }
        let digest = if calculate_digest {
            let cache_path = (!cfg!(test)).then(verified_cache_path).flatten();
            let cached = cache_path
                .as_deref()
                .and_then(|cp| lookup_cached_digest_at(cp, &path, &stamp))
                .filter(|actual| {
                    expected_digest.is_none_or(|expected| digest_matches(expected, actual))
                });
            if let Some(actual) = cached {
                Some(actual)
            } else {
                let total_bytes = stamp.size;
                if total_bytes >= 32 * 1024 * 1024 {
                    on_status(&format!("Verifying {kind} integrity"));
                }
                let mut hasher = Sha256::new();
                hasher.update(header);
                let mut buffer = vec![0; 1024 * 1024];
                let mut read_bytes: u64 = header.len() as u64;
                let mut last_report = Instant::now();
                loop {
                    check_cancel(cancel)?;
                    let count = reader.read(&mut buffer).map_err(|_| {
                        artifact_error("could not read file for SHA-256 verification")
                    })?;
                    if count == 0 {
                        break;
                    }
                    hasher.update(&buffer[..count]);
                    read_bytes = read_bytes.saturating_add(count as u64);
                    if total_bytes >= 32 * 1024 * 1024
                        && last_report.elapsed() >= VERIFY_REPORT_INTERVAL
                    {
                        last_report = Instant::now();
                        on_status(&format_verify_progress(kind, read_bytes, total_bytes));
                    }
                }
                let actual = crate::hex::encode(&hasher.finalize());
                if expected_digest.is_some_and(|expected| !digest_matches(expected, &actual)) {
                    return Err(artifact_error(
                        "SHA-256 does not match the configured digest",
                    ));
                }
                if let Some(cp) = cache_path.as_deref() {
                    store_cached_digest_at(cp, &path, &stamp, &actual);
                }
                Some(actual)
            }
        } else {
            None
        };
        let artifact = Self {
            configured: configured.to_owned(),
            path,
            stamp,
        };
        artifact.check_unchanged()?;
        Ok((artifact, digest))
    }

    fn check_unchanged(&self) -> Result<(), Error> {
        if self
            .configured
            .metadata()
            .is_ok_and(|metadata| self.stamp == FileStamp::new(&metadata))
        {
            return Ok(());
        }
        Err(Error::new(
            "artifact_changed",
            format!(
                "GGUF file changed or became unavailable: '{}'.",
                self.configured.display()
            ),
        ))
    }
}

fn format_verify_progress(kind: &str, read_bytes: u64, total_bytes: u64) -> String {
    let pct = ((read_bytes as f64 / total_bytes.max(1) as f64) * 100.0).min(100.0);
    if total_bytes >= 1_073_741_824 {
        format!(
            "Verifying {kind} ({pct:.0}% · {:.1}/{:.1} GB)",
            read_bytes as f64 / 1_073_741_824.0,
            total_bytes as f64 / 1_073_741_824.0,
        )
    } else {
        format!(
            "Verifying {kind} ({pct:.0}% · {:.0}/{:.0} MB)",
            read_bytes as f64 / 1_048_576.0,
            total_bytes as f64 / 1_048_576.0,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CachedArtifactEntry {
    size: u64,
    modified_secs: Option<u64>,
    modified_nanos: Option<u32>,
    identity: (u64, u64, i64, i64),
    sha256: String,
}

impl CachedArtifactEntry {
    fn from_stamp(stamp: &FileStamp, sha256: &str) -> Self {
        let (modified_secs, modified_nanos) = stamp
            .modified
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or((None, None), |d| {
                (Some(d.as_secs()), Some(d.subsec_nanos()))
            });
        Self {
            size: stamp.size,
            modified_secs,
            modified_nanos,
            identity: stamp.identity,
            sha256: sha256.to_ascii_lowercase(),
        }
    }

    fn matches(&self, stamp: &FileStamp) -> bool {
        let (modified_secs, modified_nanos) = stamp
            .modified
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or((None, None), |d| {
                (Some(d.as_secs()), Some(d.subsec_nanos()))
            });
        self.size == stamp.size
            && self.modified_secs == modified_secs
            && self.modified_nanos == modified_nanos
            && self.identity == stamp.identity
    }
}

fn verified_cache_path() -> Option<PathBuf> {
    daemon::state_dir().map(|dir| dir.join("verified_artifacts.json"))
}

fn read_verified_cache(cache_path: &Path) -> BTreeMap<String, CachedArtifactEntry> {
    let Ok(bytes) = std::fs::read(cache_path) else {
        return BTreeMap::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

fn lookup_cached_digest_at(
    cache_path: &Path,
    canonical: &Path,
    stamp: &FileStamp,
) -> Option<String> {
    let key = canonical.to_string_lossy();
    let entries = read_verified_cache(cache_path);
    entries
        .get(key.as_ref())
        .filter(|entry| entry.matches(stamp))
        .map(|entry| entry.sha256.clone())
}

fn store_cached_digest_at(cache_path: &Path, canonical: &Path, stamp: &FileStamp, sha256: &str) {
    let Some(parent) = cache_path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let key = canonical.to_string_lossy().into_owned();
    let mut entries = read_verified_cache(cache_path);
    // Entries for deleted files would crowd out a model in use, and losing that
    // one costs a full hash of the weights at the next engine start.
    entries.retain(|path, _| Path::new(path).is_file());
    entries.insert(key.clone(), CachedArtifactEntry::from_stamp(stamp, sha256));
    while entries.len() > VERIFY_CACHE_LIMIT {
        let Some(other) = entries.keys().find(|path| **path != key).cloned() else {
            break;
        };
        entries.remove(&other);
    }
    let Ok(mut bytes) = serde_json::to_vec_pretty(&entries) else {
        return;
    };
    bytes.push(b'\n');
    let tmp = cache_path.with_extension("json.tmp");
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, cache_path);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn digest_matches(expected: &str, actual: &str) -> bool {
    expected
        .strip_prefix("sha256:")
        .unwrap_or(expected)
        .eq_ignore_ascii_case(actual)
}

#[derive(Clone, PartialEq, Eq)]
struct FileStamp {
    size: u64,
    modified: Option<std::time::SystemTime>,
    identity: (u64, u64, i64, i64),
}

impl FileStamp {
    fn new(metadata: &Metadata) -> Self {
        #[cfg(unix)]
        let identity = {
            use std::os::unix::fs::MetadataExt;
            (
                metadata.dev(),
                metadata.ino(),
                metadata.ctime(),
                metadata.ctime_nsec(),
            )
        };
        #[cfg(windows)]
        let identity = {
            use std::os::windows::fs::MetadataExt;
            (metadata.creation_time(), metadata.last_write_time(), 0, 0)
        };
        #[cfg(not(any(unix, windows)))]
        let identity = (0, 0, 0, 0);
        Self {
            size: metadata.len(),
            modified: metadata.modified().ok(),
            identity,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            let root =
                std::env::temp_dir().join(format!("turnq-artifacts-{}", engine_key().unwrap()));
            fs::create_dir(&root).unwrap();
            Self(root)
        }

        fn file(&self, name: &str, data: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, data).unwrap();
            path
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn verifies_configured_digests_and_detects_a_changed_open_artifact() {
        let fixture = Fixture::new();
        let base = fixture.file("base.gguf", b"GGUF base fixture");
        let adapter_contents = b"GGUF adapter fixture";
        let adapter = LocalAdapter {
            alias: "test".into(),
            path: fixture.file("adapter.gguf", adapter_contents),
            digest: Some(crate::hex::encode(&Sha256::digest(adapter_contents))),
            base_digest: Some(crate::hex::encode(&Sha256::digest(b"GGUF wrong base"))),
        };
        assert_eq!(
            validate_adapter(&base, None, &adapter).unwrap_err().code,
            "adapter_incompatible",
        );
        let mut noop = |_: &str| {};
        let (original, digest) = Artifact::load(
            &base,
            None,
            true,
            "model",
            &AtomicBool::new(false),
            &mut noop,
        )
        .unwrap();
        let adapter = LocalAdapter {
            base_digest: digest,
            ..adapter
        };
        validate_adapter(&base, None, &adapter).unwrap();

        fs::write(&base, b"GGUF a different base fixture").unwrap();
        assert_eq!(
            original.check_unchanged().unwrap_err().code,
            "artifact_changed"
        );
    }

    #[test]
    fn verified_artifact_cache_hits_unchanged_files_and_invalidates_on_edit() {
        let fixture = Fixture::new();
        let cache_path = fixture.0.join("verified_artifacts.json");
        let model = fixture.file("model.gguf", b"GGUF cached payload");
        let canonical = model.canonical().unwrap();
        let stamp = FileStamp::new(&canonical.metadata().unwrap());
        let expected_sha = crate::hex::encode(&Sha256::digest(b"GGUF cached payload"));

        assert_eq!(
            lookup_cached_digest_at(&cache_path, &canonical, &stamp),
            None
        );
        store_cached_digest_at(&cache_path, &canonical, &stamp, &expected_sha);
        assert_eq!(
            lookup_cached_digest_at(&cache_path, &canonical, &stamp).as_deref(),
            Some(expected_sha.as_str())
        );

        // Any content mutation changes the FileStamp and invalidates the cache entry.
        fs::write(&model, b"GGUF tampered payload!!").unwrap();
        let mutated_stamp = FileStamp::new(&canonical.metadata().unwrap());
        assert_eq!(
            lookup_cached_digest_at(&cache_path, &canonical, &mutated_stamp),
            None
        );
    }

    #[test]
    fn verified_artifact_cache_forgets_deleted_files_and_keeps_the_model_just_verified() {
        let fixture = Fixture::new();
        let cache_path = fixture.0.join("verified_artifacts.json");
        let store = |name: &str| {
            let path = fixture.file(name, b"GGUF payload").canonical().unwrap();
            let stamp = FileStamp::new(&path.metadata().unwrap());
            store_cached_digest_at(&cache_path, &path, &stamp, "aa");
            (path, stamp)
        };
        for index in 0..VERIFY_CACHE_LIMIT - 1 {
            store(&format!("z{index:02}.gguf"));
        }
        let (gone, _) = store("gone.gguf");
        fs::remove_file(&gone).unwrap();
        store("y.gguf");
        // The model sorts first, where a full cache used to evict.
        let (model, stamp) = store("a-model.gguf");

        assert_eq!(
            lookup_cached_digest_at(&cache_path, &model, &stamp).as_deref(),
            Some("aa")
        );
        let entries = read_verified_cache(&cache_path);
        assert_eq!(entries.len(), VERIFY_CACHE_LIMIT);
        assert!(!entries.contains_key(gone.to_string_lossy().as_ref()));
    }

    #[test]
    fn infers_loading_stages_from_llama_server_stderr() {
        assert_eq!(
            infer_engine_stage("ggml_metal_init: allocating"),
            Some("Initializing Metal GPU")
        );
        assert_eq!(
            infer_engine_stage("load_tensors: loading model tensors, this can take a while..."),
            Some("Loading model weights into GPU/RAM")
        );
        assert_eq!(
            infer_engine_stage("llm_load_tensors: offloaded 65/65 layers to GPU"),
            Some("Offloading layers to GPU")
        );
        assert_eq!(
            infer_engine_stage("llama_context: constructing llama_context"),
            Some("Allocating KV context cache")
        );
        assert_eq!(
            infer_engine_stage("llama_adapter_lora_init: loading lora adapter"),
            Some("Loading VELM LoRA adapter")
        );
        assert_eq!(
            infer_engine_stage("main: warming up the model with an empty run"),
            Some("Warming up model")
        );
        assert_eq!(
            infer_engine_stage("main: server is listening on http://127.0.0.1:8080"),
            Some("Connecting to local engine")
        );
        assert_eq!(infer_engine_stage("........"), None);
    }

    #[cfg(unix)]
    #[test]
    fn captures_stderr_when_llama_server_exits_during_startup() {
        use std::os::unix::fs::PermissionsExt;

        let fixture = Fixture::new();
        let model = fixture.file("model.gguf", b"GGUF dummy");
        let engine = fixture.file(
            "fake-llama-server",
            b"#!/bin/sh\necho 'ggml_metal_init: allocating' >&2\necho 'error: invalid argument: --spec-type' >&2\nexit 1\n",
        );
        fs::set_permissions(&engine, fs::Permissions::from_mode(0o755)).unwrap();
        let backend = Backend::Llama {
            engine,
            model_file: model,
            model_digest: None,
            context_tokens: 4096,
            adapters: Vec::new(),
            options: LlamaOptions::default(),
        };
        let transport = Transport::new().unwrap();
        let mut stages = Vec::new();
        let err = Managed::start(
            &backend,
            "kern-27b",
            &transport,
            &AtomicBool::new(false),
            &mut |s| stages.push(s.to_owned()),
        )
        .err()
        .expect("startup should fail");
        assert_eq!(err.code, "engine_start");
        assert!(
            err.message.contains("invalid argument: --spec-type"),
            "unexpected error: {}",
            err.message
        );
        assert!(stages.iter().any(|s| s == "Starting llama-server"));
    }

    #[test]
    fn maps_loaded_paths_to_runtime_ids_and_rejects_repeated_ids() {
        let fixture = Fixture::new();
        let frontend = fixture.file("frontend.gguf", b"GGUF frontend");
        let backend = fixture.file("backend.gguf", b"GGUF backend");
        let files = BTreeMap::from([
            ("frontend".to_owned(), frontend.canonical().unwrap()),
            ("backend".to_owned(), backend.canonical().unwrap()),
        ]);
        let entries = json!([
            { "id": 5, "path": frontend },
            { "id": 9, "path": backend }
        ]);
        let mapping = map_adapters(&entries, &files).unwrap();
        assert_eq!(mapping["frontend"], 5);
        assert_eq!(mapping["backend"], 9);

        let mut repeated_id = entries;
        repeated_id[1]["id"] = json!(5);
        assert_eq!(
            map_adapters(&repeated_id, &files).unwrap_err().code,
            "adapter_incompatible",
        );
    }

    #[test]
    fn leaves_the_gpu_split_to_an_engine_that_fits_the_model_itself() {
        let options = LlamaOptions {
            extra_args: [
                "--ple",
                "/models/engram.gguf",
                "-ot",
                "per_layer_token_embd=CPU",
                "-ot",
                "blk\\.0\\.=CPU",
                "--cache-ram",
                "2048",
            ]
            .map(String::from)
            .to_vec(),
            ..LlamaOptions::default()
        };
        let args = |engine_fits: bool| -> Vec<String> {
            build_llama_args_for(
                8192,
                Path::new("/models/core.gguf"),
                "kern",
                65_536,
                &BTreeMap::new(),
                &options,
                engine_fits,
            )
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
        };

        let fitted = args(true);
        assert!(!fitted.iter().any(|arg| arg == "--n-gpu-layers"));
        assert!(!fitted.iter().any(|arg| arg == "per_layer_token_embd=CPU"));
        assert!(fitted
            .windows(2)
            .any(|w| w == ["--ple", "/models/engram.gguf"]));
        // An override the user wrote is theirs to keep.
        assert!(fitted.windows(2).any(|w| w == ["-ot", "blk\\.0\\.=CPU"]));
        assert!(fitted.windows(2).any(|w| w == ["--cache-ram", "2048"]));

        let fixed = args(false);
        assert!(fixed.windows(2).any(|w| w == ["--n-gpu-layers", "99"]));
        assert!(fixed
            .windows(2)
            .any(|w| w == ["-ot", "per_layer_token_embd=CPU"]));
    }

    #[test]
    fn builds_kern_ready_llama_server_arguments() {
        let model = PathBuf::from("/models/kern-27b-q4.gguf");
        let adapters = BTreeMap::from([("nextjs16".into(), PathBuf::from("/mods/nextjs16.gguf"))]);
        let args: Vec<String> = build_llama_args(
            8192,
            &model,
            "kern-27b",
            32_768,
            &adapters,
            &LlamaOptions {
                cache_prompt: true,
                kv_cache_type: Some("q8_0".into()),
                spec_type: Some("ngram-simple".into()),
                spec_draft_model: None,
                spec_draft_sha256: None,
                spec_draft_n_max: Some(16),
                parallel_sessions: None,
                extra_args: vec![],
            },
        )
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        assert!(args.windows(2).any(|w| w == ["--ctx-size", "32768"]));
        assert!(args.windows(2).any(|w| w == ["--parallel", "1"]));
        assert!(!args.iter().any(|arg| arg == "--no-cache-prompt"));
        assert!(args.iter().any(|arg| arg == "--no-warmup"));
        assert_eq!(
            args.windows(2).any(|w| w == ["--n-gpu-layers", "99"]),
            !cfg!(windows)
        );
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-v", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--flash-attn", "on"]));
        // Thinking is switched per request, so toggling it never restarts the engine.
        assert!(!args.iter().any(|arg| arg.contains("reasoning")));
        assert!(args
            .windows(2)
            .any(|w| w == ["--spec-type", "ngram-simple"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "16"]));
        assert!(args.iter().any(|arg| arg == "--lora-init-without-apply"));

        let no_cache_args: Vec<String> = build_llama_args(
            8192,
            &model,
            "kern-27b",
            4096,
            &BTreeMap::new(),
            &LlamaOptions {
                cache_prompt: false,
                extra_args: vec!["--warmup".into()],
                ..LlamaOptions::default()
            },
        )
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        assert!(no_cache_args.iter().any(|arg| arg == "--no-cache-prompt"));
        assert!(!no_cache_args.iter().any(|arg| arg == "--no-warmup"));
        assert!(no_cache_args.iter().any(|arg| arg == "--warmup"));

        // The model's own MTP head drafts: no draft model, and the draft length the profile sets.
        let mtp = |n_max: Option<u32>| -> Vec<String> {
            build_llama_args(
                8192,
                &PathBuf::from("/models/Qwen3.5-9B-Q4_K_M.gguf"),
                "kern-9b",
                32_768,
                &adapters,
                &LlamaOptions {
                    cache_prompt: true,
                    kv_cache_type: Some("q8_0".into()),
                    spec_type: Some("draft-mtp".into()),
                    spec_draft_n_max: n_max,
                    ..LlamaOptions::default()
                },
            )
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
        };
        let mtp_args = mtp(Some(6));
        assert!(mtp_args
            .windows(2)
            .any(|w| w == ["--spec-type", "draft-mtp"]));
        assert!(mtp_args
            .windows(2)
            .any(|w| w == ["--spec-draft-n-max", "6"]));
        assert!(!mtp_args.iter().any(|arg| arg == "--model-draft"));
        assert!(mtp_args
            .iter()
            .any(|arg| arg == "--lora-init-without-apply"));
        assert!(!mtp(None).iter().any(|arg| arg == "--spec-draft-n-max"));

        let draft = PathBuf::from("/models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf");
        let dflash_args: Vec<String> = build_llama_args(
            8192,
            &model,
            "kern-27b",
            32_768,
            &adapters,
            &LlamaOptions {
                cache_prompt: true,
                kv_cache_type: Some("q8_0".into()),
                spec_type: Some("draft-dflash".into()),
                spec_draft_model: Some(draft),
                spec_draft_sha256: None,
                spec_draft_n_max: None,
                parallel_sessions: None,
                extra_args: vec![],
            },
        )
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        assert!(dflash_args
            .windows(2)
            .any(|w| w == ["--spec-type", "draft-dflash"]));
        assert!(dflash_args
            .windows(2)
            .any(|w| w == ["--model-draft", "/models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"]));
        assert!(dflash_args
            .windows(2)
            .any(|w| w == ["--spec-draft-n-max", "7"]));

        // Every slot keeps the whole context, so --ctx-size grows with the slots.
        let shared_args: Vec<String> = build_llama_args(
            8192,
            &model,
            "kern-35b",
            32_768,
            &BTreeMap::new(),
            &LlamaOptions {
                parallel_sessions: Some(3),
                ..LlamaOptions::default()
            },
        )
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        assert!(shared_args.windows(2).any(|w| w == ["--ctx-size", "98304"]));
        assert!(shared_args.windows(2).any(|w| w == ["--parallel", "3"]));
        assert!(!shared_args.iter().any(|arg| arg.contains("kv-unified")));
    }

    #[test]
    fn strips_lazy_mmap_flags_without_touching_engram_or_budget_args() {
        let args = vec![
            "--ple".into(),
            "/models/engram.gguf".into(),
            "-ot".into(),
            "per_layer_token_embd=CPU".into(),
            "--load-mode".into(),
            "mmap".into(),
            "--lazy-mode=on".into(),
            "--reasoning-budget".into(),
            "1024".into(),
        ];
        assert!(has_lazy_load_args(&args));
        let stripped = strip_lazy_load_args(&args);
        assert!(!has_lazy_load_args(&stripped));
        assert_eq!(
            stripped,
            vec![
                "--ple",
                "/models/engram.gguf",
                "-ot",
                "per_layer_token_embd=CPU",
                "--reasoning-budget",
                "1024",
            ]
        );
        // Lazy-load rejection is classified before generic invalid-argument draft errors.
        let lazy_err = Error::new("engine_start", "error: invalid argument: --lazy-mode");
        assert!(is_unsupported_lazy_load_error(&lazy_err));
        let lazy_val_err = Error::new("engine_start", "unsupported lazy-mode value");
        assert!(is_unsupported_lazy_load_error(&lazy_val_err));
        let mtp_err = Error::new(
            "engine_start",
            "error: invalid argument: --spec-type draft-mtp",
        );
        assert!(!is_unsupported_lazy_load_error(&mtp_err));
        assert!(is_unsupported_draft_error(&mtp_err));
    }

    #[test]
    fn builds_strata_args_for_6gb_vram_engram_mtp_nvrtc_and_strips_llama_flags() {
        let model = PathBuf::from("/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf");
        let nvrtc = PathBuf::from("/cache/nvrtc/nvrtc64_120_0.dll");
        let adapter = PathBuf::from("/adapters/nextjs16.gguf");
        let opts = LlamaOptions {
            cache_prompt: true,
            kv_cache_type: None,
            spec_type: Some("draft-mtp".into()),
            spec_draft_n_max: Some(2),
            extra_args: vec![
                "--ple".into(),
                "/models/engram.gguf".into(),
                "-ot".into(),
                "per_layer_token_embd=CPU".into(),
                "--load-mode".into(),
                "mmap".into(),
                "--lazy-mode".into(),
                "on".into(),
                "--reasoning-budget".into(),
                "1024".into(),
            ],
            ..LlamaOptions::default()
        };

        let args: Vec<String> = build_strata_args(
            18080,
            &model,
            "kern-qwen4",
            32_768,
            Some((&adapter, 1.0)),
            &opts,
            Some(&nvrtc),
            Some(16 * crate::hardware::GIB),
            Some(6 * crate::hardware::GIB),
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();

        assert!(args.windows(2).any(|w| w == ["--port", "18080"]));
        assert!(args.windows(2).any(|w| w == ["--ctx-size", "32768"]));
        assert!(args.windows(2).any(|w| w == ["--kv", "q4"]), "{args:?}");
        assert!(args.windows(2).any(|w| w == ["--mtp", "1"]), "{args:?}");
        assert!(args
            .windows(2)
            .any(|w| w == ["--ple", "/models/engram.gguf"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-budget", "1024"]));
        assert!(args
            .windows(2)
            .any(|w| w == ["--lora", "/adapters/nextjs16.gguf"]));
        assert!(args
            .windows(2)
            .any(|w| w == ["--nvrtc", "/cache/nvrtc/nvrtc64_120_0.dll"]));
        assert!(args.iter().any(|a| a == "--watchdog"));
        // llama.cpp-only overrides must not reach turnq-engine.
        assert!(!args
            .iter()
            .any(|a| a == "-ot" || a == "--load-mode" || a == "--lazy-mode"));

        // Scaled adapter appends `:scale`.
        let scaled_args: Vec<String> = build_strata_args(
            18082,
            &model,
            "kern-qwen4",
            32_768,
            Some((&adapter, 0.75)),
            &opts,
            None,
            Some(16 * crate::hardware::GIB),
            Some(6 * crate::hardware::GIB),
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
        assert!(scaled_args
            .windows(2)
            .any(|w| w == ["--lora", "/adapters/nextjs16.gguf:0.75"]));

        // 24 GB VRAM with no active adapter emits zero --lora flags (pure base weights),
        // keeps default q8 KV cache, and preserves MTP depth 2.
        let args_24g: Vec<String> = build_strata_args(
            18081,
            &model,
            "kern-qwen4",
            131_072,
            None,
            &opts,
            None,
            Some(32 * crate::hardware::GIB),
            Some(24 * crate::hardware::GIB),
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
        assert!(!args_24g.iter().any(|a| a == "--lora"));
        assert!(args_24g.windows(2).any(|w| w == ["--kv", "q8"]));
        assert!(args_24g.windows(2).any(|w| w == ["--mtp", "2"]));
    }
}
