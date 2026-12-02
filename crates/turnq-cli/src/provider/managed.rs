use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{File, Metadata};
use std::io::{BufReader, Read};
use std::net::{Ipv4Addr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError, Weak};
use std::time::{Duration, Instant};

use reqwest::Url;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    check_cancel, wait_or_cancel, Backend, Endpoint, Error, LlamaOptions, LocalAdapter, Transport,
};

const ENGINE_START_TIMEOUT: Duration = Duration::from_secs(180);
const ENGINE_START_REQUEST_TIMEOUT: Duration = Duration::from_secs(4);
const ENGINE_PROBE_TIMEOUT: Duration = Duration::from_millis(225);
const ENGINE_CANCEL_TIMEOUT: Duration = Duration::from_secs(1);
const ENGINE_PROBE_INTERVAL: Duration = Duration::from_millis(45);
const MAX_ENGINE_METADATA_BYTES: usize = 1024 * 1024;

/// Only live providers and accepted jobs keep a worker alive. The registry holds
/// weak references, so the final release reaps the process and its recovery task.
static WORKERS: Mutex<Vec<RegisteredWorker>> = Mutex::new(Vec::new());

struct RegisteredWorker {
    backend: Backend,
    model: String,
    connection: Weak<Mutex<super::Connection>>,
}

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

pub(super) struct Managed {
    child: Child,
    config: Backend,
    model: String,
    endpoint: Endpoint,
    origin: Url,
    key: String,
    artifacts: Vec<Artifact>,
    adapters: BTreeMap<String, u64>,
    cache_prompt: bool,
    last_lora_state: Option<Option<Value>>,
}

impl Managed {
    pub(super) fn start(
        config: &Backend,
        model: &str,
        transport: &Transport,
        cancel: &AtomicBool,
    ) -> Result<Self, Error> {
        let Backend::Llama {
            engine,
            model_file,
            model_digest,
            context_tokens,
            adapters,
            options,
        } = config
        else {
            unreachable!("called managed provider with an endpoint backend");
        };
        let calculate_base_digest =
            model_digest.is_some() || adapters.iter().any(|entry| entry.base_digest.is_some());
        let (base, base_digest) = Artifact::load(
            model_file,
            model_digest.as_deref(),
            calculate_base_digest,
            "model",
            cancel,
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
        check_cancel(cancel)?;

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
        let endpoint = Endpoint::new(&format!("http://127.0.0.1:{port}/v1"), true)?;
        let key = engine_key()?;
        let mut command = Command::new(engine);
        command.args(build_llama_args(
            port,
            &artifacts[0].path,
            model,
            *context_tokens,
            &adapter_files,
            options,
        ));
        command.env_clear();
        for name in [
            "PATH",
            "HOME",
            "SystemRoot",
            "USERPROFILE",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "GGML_VK_VISIBLE_DEVICES",
        ] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command
            .env("LLAMA_API_KEY", &key)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        isolate_engine_signals(&mut command);
        drop(listener);
        let child = command.spawn().map_err(|error| {
            Error::new(
                "engine_start",
                format!(
                    "Could not start llama-server at '{}': {error}.",
                    engine.display()
                ),
            )
        })?;
        let mut managed = Self {
            child,
            config: config.clone(),
            model: model.to_owned(),
            endpoint,
            origin,
            key,
            artifacts,
            adapters: BTreeMap::new(),
            cache_prompt: options.cache_prompt,
            last_lora_state: None,
        };
        let client = transport.client(&managed.endpoint);
        let mapping = transport.runtime.block_on(wait_or_cancel(
            managed.wait_for_ready(client, &adapter_files),
            cancel,
        ))?;
        managed.adapters = mapping;
        managed.check_files()?;
        Ok(managed)
    }

    async fn wait_for_ready(
        &mut self,
        client: &reqwest::Client,
        adapter_files: &BTreeMap<String, PathBuf>,
    ) -> Result<BTreeMap<String, u64>, Error> {
        let deadline = Instant::now() + ENGINE_START_TIMEOUT;
        let health_url = self.origin.join("health").expect("valid health URL");
        loop {
            self.check_running()?;
            if Instant::now() >= deadline {
                return Err(Error::new(
                    "engine_not_ready",
                    "llama-server did not become ready within three minutes.",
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
            return Err(Error::new(
                "engine_start",
                "llama-server did not provide an authenticated slot endpoint.",
            ));
        }
        if adapter_files.is_empty() {
            return Ok(BTreeMap::new());
        }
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
        match self.child.try_wait() {
            Ok(None) => Ok(()),
            Ok(Some(status)) => Err(Error::new(
                "engine_start",
                format!("llama-server exited during startup ({status}). Check the engine build and GGUF artifacts."),
            )),
            Err(_) => Err(Error::new("engine_start", "Could not inspect the llama-server process.")),
        }
    }

    pub(super) fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub(super) fn matches(&self, config: &Backend) -> bool {
        &self.config == config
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
        if self.adapters.is_empty() {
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

    pub(super) fn should_cache_prompt(&mut self, scales: &Option<Value>) -> bool {
        if !self.cache_prompt {
            return false;
        }
        let same_adapter = self
            .last_lora_state
            .as_ref()
            .is_some_and(|previous| previous == scales);
        self.last_lora_state = Some(scales.clone());
        same_adapter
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
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn build_llama_args(
    port: u16,
    model_path: &Path,
    model_alias: &str,
    context_tokens: u32,
    adapter_files: &BTreeMap<String, PathBuf>,
    options: &LlamaOptions,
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
        OsString::from("--parallel"),
        OsString::from("1"),
        OsString::from("--offline"),
        OsString::from("--no-webui"),
    ];
    if !options.cache_prompt {
        args.push(OsString::from("--no-cache-prompt"));
    }
    if let Some(kv_type) = &options.kv_cache_type {
        args.push(OsString::from("--cache-type-k"));
        args.push(OsString::from(kv_type));
        args.push(OsString::from("--cache-type-v"));
        args.push(OsString::from(kv_type));
    }
    match options.reasoning.as_deref() {
        Some("off") => {
            args.push(OsString::from("--reasoning"));
            args.push(OsString::from("off"));
            args.push(OsString::from("--reasoning-budget"));
            args.push(OsString::from("0"));
            args.push(OsString::from("--no-reasoning-preserve"));
        }
        Some("on") => {
            args.push(OsString::from("--reasoning"));
            args.push(OsString::from("on"));
        }
        _ => {}
    }
    if let Some(spec_type) = &options.spec_type {
        args.push(OsString::from("--spec-type"));
        args.push(OsString::from(spec_type));
        args.push(OsString::from("--spec-draft-n-max"));
        args.push(OsString::from(
            options.spec_draft_n_max.unwrap_or(16).to_string(),
        ));
    }
    if !adapter_files.is_empty() {
        args.push(OsString::from("--lora-init-without-apply"));
        for path in adapter_files.values() {
            args.push(OsString::from("--lora"));
            args.push(path.as_os_str().to_owned());
        }
    }
    for extra in &options.extra_args {
        args.push(OsString::from(extra));
    }
    args
}

fn isolate_engine_signals(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(CREATE_NEW_PROCESS_GROUP);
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
        let path = Path::new(path).canonicalize().map_err(|_| mismatch())?;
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
    let (_, base_digest) = Artifact::load(
        model_file,
        model_digest,
        model_digest.is_some() || adapter.base_digest.is_some(),
        "model",
        &cancel,
    )?;
    check_base_digest(adapter, base_digest.as_deref())?;
    Artifact::load(
        &adapter.path,
        adapter.digest.as_deref(),
        adapter.digest.is_some(),
        "adapter",
        &cancel,
    )?;
    Ok(())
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
            .canonicalize()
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
            let mut hasher = Sha256::new();
            hasher.update(header);
            let mut buffer = vec![0; 128 * 1024];
            loop {
                check_cancel(cancel)?;
                let count = reader
                    .read(&mut buffer)
                    .map_err(|_| artifact_error("could not read file for SHA-256 verification"))?;
                if count == 0 {
                    break;
                }
                hasher.update(&buffer[..count]);
            }
            let actual = format!("{:x}", hasher.finalize());
            if expected_digest.is_some_and(|expected| !digest_matches(expected, &actual)) {
                return Err(artifact_error(
                    "SHA-256 does not match the configured digest",
                ));
            }
            Some(actual)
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

fn digest_matches(expected: &str, actual: &str) -> bool {
    expected
        .strip_prefix("sha256:")
        .unwrap_or(expected)
        .eq_ignore_ascii_case(actual)
}

#[derive(PartialEq, Eq)]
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
            digest: Some(format!("{:x}", Sha256::digest(adapter_contents))),
            base_digest: Some(format!("{:x}", Sha256::digest(b"GGUF wrong base"))),
        };
        assert_eq!(
            validate_adapter(&base, None, &adapter).unwrap_err().code,
            "adapter_incompatible",
        );
        let (original, digest) =
            Artifact::load(&base, None, true, "model", &AtomicBool::new(false)).unwrap();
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
    fn maps_loaded_paths_to_runtime_ids_and_rejects_repeated_ids() {
        let fixture = Fixture::new();
        let frontend = fixture.file("frontend.gguf", b"GGUF frontend");
        let backend = fixture.file("backend.gguf", b"GGUF backend");
        let files = BTreeMap::from([
            ("frontend".to_owned(), frontend.canonicalize().unwrap()),
            ("backend".to_owned(), backend.canonicalize().unwrap()),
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
    fn builds_kern_ready_llama_server_arguments() {
        let model = PathBuf::from("/models/kern-27b-q4.gguf");
        let adapters = BTreeMap::from([("nextjs16".into(), PathBuf::from("/mods/nextjs16.gguf"))]);
        let args: Vec<String> = build_llama_args(
            8192,
            &model,
            "kern-27b",
            131_072,
            &adapters,
            &LlamaOptions {
                cache_prompt: true,
                kv_cache_type: Some("q8_0".into()),
                reasoning: Some("off".into()),
                spec_type: Some("ngram-simple".into()),
                spec_draft_n_max: Some(16),
                extra_args: vec!["--flash-attn".into(), "on".into()],
            },
        )
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        assert!(!args.iter().any(|arg| arg == "--no-cache-prompt"));
        assert!(args.windows(2).any(|w| w == ["--cache-type-k", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--cache-type-v", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning", "off"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-budget", "0"]));
        assert!(args.iter().any(|arg| arg == "--no-reasoning-preserve"));
        assert!(args
            .windows(2)
            .any(|w| w == ["--spec-type", "ngram-simple"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "16"]));
        assert!(args.iter().any(|arg| arg == "--lora-init-without-apply"));
        assert!(args.windows(2).any(|w| w == ["--flash-attn", "on"]));

        let no_cache_args: Vec<String> = build_llama_args(
            8192,
            &model,
            "kern-27b",
            4096,
            &BTreeMap::new(),
            &LlamaOptions {
                cache_prompt: false,
                ..LlamaOptions::default()
            },
        )
        .into_iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        assert!(no_cache_args.iter().any(|arg| arg == "--no-cache-prompt"));
    }
}
