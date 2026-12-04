//! Persistent local llama-server daemon registry, host RAM sizing, and idle reaper.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::LlamaOptions;

pub(crate) const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 1800; // 30 minutes
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_secs(20);
const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct DaemonRecord {
    pub pid: u32,
    pub port: u16,
    pub key: String,
    pub fingerprint: String,
    pub model: String,
    pub context_tokens: u32,
    pub started_at_unix: u64,
    pub last_used_unix: u64,
    pub idle_timeout_secs: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DaemonStatus {
    pub running: bool,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub model: Option<String>,
    pub context_tokens: Option<u32>,
    pub uptime_secs: Option<u64>,
    pub idle_secs: Option<u64>,
    pub idle_timeout_secs: Option<u64>,
    pub host_ram_gb: Option<u64>,
    pub recommended_context_tokens: u32,
    pub state_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StopResult {
    pub stopped: bool,
    pub pid: Option<u32>,
    pub message: String,
}

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn state_dir() -> Option<PathBuf> {
    if let Some(override_dir) = std::env::var_os("TURNQ_STATE_DIR") {
        if !override_dir.is_empty() {
            return Some(PathBuf::from(override_dir));
        }
    }
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))
    } else {
        std::env::var_os("HOME")
    }?;
    if home.is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(".turnq"))
}

pub(crate) fn daemon_file_path() -> Option<PathBuf> {
    state_dir().map(|dir| dir.join("daemon.json"))
}

pub(crate) fn kv_cache_dir() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    let dir = state_dir()?.join("kv_cache");
    if fs::create_dir_all(&dir).is_ok() {
        Some(dir)
    } else {
        None
    }
}

pub(crate) fn host_ram_bytes() -> Option<u64> {
    static CACHED: OnceLock<Option<u64>> = OnceLock::new();
    *CACHED.get_or_init(detect_host_ram_bytes)
}

fn detect_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()
    }
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read_to_string("/proc/meminfo").ok()?;
        parse_linux_meminfo_bytes(&raw)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_meminfo_bytes(raw: &str) -> Option<u64> {
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// Whether this host should automatically prefer the compact ~13.1 GB `Q3_K_M`
/// base quant (proven parity 54/135 vs BF16 53/135) over 16.7 GB `Q4_K_M`.
/// On 24-32 GB Apple Silicon Macs (wired GPU limit ~16-21.3 GB), Q3 leaves
/// ~4.6 GB of Metal headroom for 32K KV cache + LoRA + DFlash 2 with zero swap.
pub(crate) fn prefers_compact_q3_for_ram(ram_bytes: Option<u64>) -> bool {
    if std::env::var("TURNQ_PREFER_Q4").ok().as_deref() == Some("1") {
        return false;
    }
    if std::env::var("TURNQ_PREFER_Q3").ok().as_deref() == Some("1") {
        return true;
    }
    ram_bytes.is_some_and(|ram| (ram / GIB) <= 34)
}

pub(crate) fn prefers_compact_q3() -> bool {
    prefers_compact_q3_for_ram(host_ram_bytes())
}

/// Safe default context size based on physical host RAM and GGUF weight size.
/// Avoids macOS unified-memory wired GPU limit thrashing on 24-36 GB laptops.
pub(crate) fn recommended_context_tokens_for_ram(
    ram_bytes: Option<u64>,
    _model_size_bytes: Option<u64>,
) -> u32 {
    let Some(ram) = ram_bytes else {
        return 32_768;
    };
    let ram_gb = ram / GIB;
    if ram_gb <= 26 {
        16_384
    } else if ram_gb <= 40 {
        32_768
    } else {
        65_536
    }
}

pub(crate) fn recommended_context_tokens(model_size_bytes: Option<u64>) -> u32 {
    recommended_context_tokens_for_ram(host_ram_bytes(), model_size_bytes)
}

/// Whether the host has enough unified RAM headroom to run the ~1.1 GB DFlash 2
/// speculative drafter alongside the base GGUF model without causing swap.
/// - >= 35 GB RAM (36-64+ GB Macs): always fits cleanly alongside 27B Q4 or Q3.
/// - 27..=34 GB RAM (32 GB Macs, e.g. M1 Max 32 GB): fits cleanly alongside Q3 (< 14.5 GiB).
/// - <= 26 GB RAM (24 GB Macs): off by default to stay well below Metal wired limit.
/// - Override with `TURNQ_FORCE_DFLASH=1` or disable with `TURNQ_NO_DFLASH=1`.
pub(crate) fn should_use_dflash_for_ram(
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
) -> bool {
    if std::env::var("TURNQ_NO_DFLASH").ok().as_deref() == Some("1") {
        return false;
    }
    if std::env::var("TURNQ_FORCE_DFLASH").ok().as_deref() == Some("1") {
        return true;
    }
    let Some(ram) = ram_bytes else {
        return true;
    };
    let ram_gb = ram / GIB;
    if ram_gb >= 35 {
        return true;
    }
    if ram_gb >= 27 {
        return model_size_bytes.is_none_or(|sz| sz < 14 * GIB + (GIB / 2));
    }
    false
}

pub(crate) fn should_use_dflash(model_size_bytes: Option<u64>) -> bool {
    should_use_dflash_for_ram(host_ram_bytes(), model_size_bytes)
}

/// Clamp overly large configured contexts (e.g. legacy 131072 configs) on laptops
/// where pre-allocating a 128K KV cache + 16.6 GB weights triggers OS swap thrashing.
/// Set `TURNQ_ALLOW_UNSAFE_CTX=1` to bypass clamping explicitly.
pub(crate) fn effective_context_tokens(
    configured: u32,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
) -> u32 {
    if cfg!(test) || std::env::var("TURNQ_ALLOW_UNSAFE_CTX").ok().as_deref() == Some("1") {
        return configured;
    }
    let Some(ram) = ram_bytes else {
        return configured;
    };
    let ram_gb = ram / GIB;
    if ram_gb >= 57 {
        return configured;
    }
    let cap = recommended_context_tokens_for_ram(Some(ram), model_size_bytes);
    configured.min(cap)
}

pub(crate) fn idle_timeout_secs() -> u64 {
    std::env::var("TURNQ_ENGINE_IDLE_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&secs| secs >= 60)
        .unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS)
}

/// Persist real `llama-server` binaries as a per-user local daemon so reopening
/// `turnq` attaches in <50 ms instead of cold-loading 16+ GB from SSD.
/// Test fixtures (e.g. `mock-llama.py`) stay ephemeral unless `TURNQ_PERSIST_ENGINE=1`.
pub(crate) fn should_persist_engine(engine: &Path) -> bool {
    if cfg!(test) {
        return false;
    }
    if std::env::var("TURNQ_EPHEMERAL_ENGINE").ok().as_deref() == Some("1") {
        return false;
    }
    if std::env::var("TURNQ_PERSIST_ENGINE").ok().as_deref() == Some("1") {
        return true;
    }
    engine
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let lower = name.to_ascii_lowercase();
            lower == "llama-server" || lower == "llama-server.exe"
        })
}

pub(crate) fn compute_fingerprint(
    engine: &Path,
    model_path: &Path,
    model_alias: &str,
    effective_ctx: u32,
    adapter_files: &BTreeMap<String, PathBuf>,
    options: &LlamaOptions,
) -> String {
    let mut hasher = Sha256::new();
    let update = |h: &mut Sha256, label: &str, value: &str| {
        h.update(label.as_bytes());
        h.update(b"=");
        h.update(value.as_bytes());
        h.update(b"\n");
    };
    update(&mut hasher, "engine", &engine.to_string_lossy());
    update(&mut hasher, "model_path", &model_path.to_string_lossy());
    update(&mut hasher, "model_alias", model_alias);
    update(&mut hasher, "ctx", &effective_ctx.to_string());
    update(
        &mut hasher,
        "cache_prompt",
        &options.cache_prompt.to_string(),
    );
    update(
        &mut hasher,
        "kv_cache_type",
        options.kv_cache_type.as_deref().unwrap_or(""),
    );
    update(
        &mut hasher,
        "reasoning",
        options.reasoning.as_deref().unwrap_or(""),
    );
    update(
        &mut hasher,
        "spec_type",
        options.spec_type.as_deref().unwrap_or(""),
    );
    update(
        &mut hasher,
        "spec_draft_model",
        &options
            .spec_draft_model
            .as_ref()
            .map_or_else(String::new, |p| p.to_string_lossy().into_owned()),
    );
    update(
        &mut hasher,
        "spec_draft_n_max",
        &options
            .spec_draft_n_max
            .map_or_else(String::new, |n| n.to_string()),
    );
    for arg in &options.extra_args {
        update(&mut hasher, "extra", arg);
    }
    for (alias, path) in adapter_files {
        update(
            &mut hasher,
            "adapter",
            &format!("{alias}:{}", path.to_string_lossy()),
        );
    }
    format!("{:x}", hasher.finalize())
}

pub(crate) fn read_record() -> Option<DaemonRecord> {
    let path = daemon_file_path()?;
    read_record_at(&path)
}

fn read_record_at(path: &Path) -> Option<DaemonRecord> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub(crate) fn write_record(record: &DaemonRecord) -> Result<(), String> {
    let path = daemon_file_path().ok_or("Could not resolve ~/.turnq/daemon.json.")?;
    write_record_at(&path, record)
}

fn write_record_at(path: &Path, record: &DaemonRecord) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create daemon state dir {}: {e}.", parent.display()))?;
    }
    let mut bytes =
        serde_json::to_vec_pretty(record).map_err(|e| format!("Cannot serialize daemon: {e}."))?;
    bytes.push(b'\n');

    let tmp = path.with_extension("json.tmp");
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}.", tmp.display()))?;
    file.write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}.", tmp.display()))?;
    drop(file);
    #[cfg(windows)]
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot save {}: {e}.", path.display())
    })
}

pub(crate) fn touch_heartbeat(pid: u32) {
    let Some(path) = daemon_file_path() else {
        return;
    };
    let Some(mut record) = read_record_at(&path) else {
        return;
    };
    if record.pid != pid {
        return;
    }
    let now = now_unix();
    if now.saturating_sub(record.last_used_unix) < 10 {
        return;
    }
    record.last_used_unix = now;
    let _ = write_record_at(&path, &record);
}

pub(crate) fn remove_if_pid(pid: u32) {
    let Some(path) = daemon_file_path() else {
        return;
    };
    if read_record_at(&path).is_some_and(|record| record.pid == pid) {
        let _ = fs::remove_file(path);
    }
}

pub(crate) fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(windows)]
    {
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .is_ok_and(|out| {
                out.status.success()
                    && String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
            })
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

pub(crate) fn terminate_pid(pid: u32) -> bool {
    if !is_pid_alive(pid) {
        return false;
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        for _ in 0..20 {
            if !is_pid_alive(pid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        true
    }
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        true
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

pub(crate) fn spawn_idle_watchdog(pid: u32, port: u16, idle_secs: u64) {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let mut cmd = Command::new(exe);
    cmd.args([
        "__daemon-watch",
        "--pid",
        &pid.to_string(),
        "--port",
        &port.to_string(),
        "--idle-secs",
        &idle_secs.to_string(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    super::managed::isolate_engine_signals(&mut cmd);
    let _ = cmd.spawn();
}

/// Hidden idle-reaper process spawned alongside a persistent local `llama-server`.
/// Automatically terminates the daemon after `idle_secs` of inactivity so unified
/// RAM is freed when the developer walks away.
pub fn run_watchdog(pid: u32, port: u16, idle_secs: u64) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .ok();
    loop {
        std::thread::sleep(WATCHDOG_POLL_INTERVAL);
        if !is_pid_alive(pid) {
            remove_if_pid(pid);
            return;
        }
        let Some(record) = read_record() else {
            return;
        };
        if record.pid != pid {
            return;
        }
        let idle = now_unix().saturating_sub(record.last_used_unix);
        if idle < idle_secs {
            continue;
        }
        // Verify the engine is not actively generating a long response before reaping.
        if let (Some(rt), Some(http)) = (rt.as_ref(), client.as_ref()) {
            let url = format!("http://127.0.0.1:{port}/slots?fail_on_no_slot=1");
            let busy = rt.block_on(async {
                http.get(&url)
                    .bearer_auth(&record.key)
                    .send()
                    .await
                    .is_ok_and(|resp| resp.status() == reqwest::StatusCode::SERVICE_UNAVAILABLE)
            });
            if busy {
                touch_heartbeat(pid);
                continue;
            }
        }
        let _ = terminate_pid(pid);
        remove_if_pid(pid);
        return;
    }
}

pub fn status() -> DaemonStatus {
    let state_path = daemon_file_path().map(|p| p.display().to_string());
    let host_ram_gb = host_ram_bytes().map(|b| (b + (GIB / 2)) / GIB);
    let recommended_context_tokens = recommended_context_tokens(Some(16 * GIB));

    if let Some(record) = read_record() {
        if is_pid_alive(record.pid) {
            let now = now_unix();
            return DaemonStatus {
                running: true,
                pid: Some(record.pid),
                port: Some(record.port),
                model: Some(record.model),
                context_tokens: Some(record.context_tokens),
                uptime_secs: Some(now.saturating_sub(record.started_at_unix)),
                idle_secs: Some(now.saturating_sub(record.last_used_unix)),
                idle_timeout_secs: Some(record.idle_timeout_secs),
                host_ram_gb,
                recommended_context_tokens,
                state_path,
            };
        }
        remove_if_pid(record.pid);
    }

    DaemonStatus {
        running: false,
        pid: None,
        port: None,
        model: None,
        context_tokens: None,
        uptime_secs: None,
        idle_secs: None,
        idle_timeout_secs: None,
        host_ram_gb,
        recommended_context_tokens,
        state_path,
    }
}

pub fn stop() -> Result<StopResult, String> {
    let Some(record) = read_record() else {
        return Ok(StopResult {
            stopped: false,
            pid: None,
            message: "No persistent local llama-server daemon is running.".into(),
        });
    };
    let stopped = terminate_pid(record.pid);
    remove_if_pid(record.pid);
    if stopped {
        Ok(StopResult {
            stopped: true,
            pid: Some(record.pid),
            message: format!(
                "Stopped local llama-server daemon (pid {}, model '{}').",
                record.pid, record.model
            ),
        })
    } else {
        Ok(StopResult {
            stopped: false,
            pid: Some(record.pid),
            message: format!(
                "Cleaned up stale daemon state (pid {} was already stopped).",
                record.pid
            ),
        })
    }
}

pub fn render_status(st: &DaemonStatus) -> String {
    let mut out = String::new();
    if st.running {
        out.push_str("Local Engine Daemon: running\n");
        if let Some(model) = &st.model {
            out.push_str(&format!("  model:       {model}\n"));
        }
        if let Some(pid) = st.pid {
            out.push_str(&format!("  pid:         {pid}\n"));
        }
        if let Some(port) = st.port {
            out.push_str(&format!("  endpoint:    http://127.0.0.1:{port}\n"));
        }
        if let Some(ctx) = st.context_tokens {
            out.push_str(&format!("  context:     {ctx} tokens\n"));
        }
        if let Some(up) = st.uptime_secs {
            out.push_str(&format!("  uptime:      {up}s\n"));
        }
        if let (Some(idle), Some(limit)) = (st.idle_secs, st.idle_timeout_secs) {
            out.push_str(&format!("  idle:        {idle}s / {limit}s auto-stop\n"));
        }
    } else {
        out.push_str("Local Engine Daemon: stopped\n");
    }
    if let Some(ram) = st.host_ram_gb {
        let tier = if ram <= 34 {
            "kern-27b-q3 (13.1 GB)"
        } else {
            "kern-27b Q4 (16.7 GB)"
        };
        out.push_str(&format!(
            "  host_ram:    {ram} GB (recommended: {tier}, {} ctx)\n",
            st.recommended_context_tokens
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_ram_safe_context_tiers() {
        // Multi-quant auto-selection: <= 34 GB prefers compact Q3 (~13.1 GB), >= 35 GB prefers Q4 (~16.7 GB)
        assert!(prefers_compact_q3_for_ram(Some(24 * GIB)));
        assert!(prefers_compact_q3_for_ram(Some(32 * GIB)));
        assert!(!prefers_compact_q3_for_ram(Some(36 * GIB)));
        assert!(!prefers_compact_q3_for_ram(Some(64 * GIB)));

        // 24 GB Mac -> 16K so macOS never crosses Metal wired GPU limit
        assert_eq!(
            recommended_context_tokens_for_ram(Some(24 * GIB), Some(17 * GIB)),
            16_384
        );
        assert_eq!(
            recommended_context_tokens_for_ram(Some(24 * GIB), Some(13 * GIB)),
            16_384
        );
        // 32-36 GB Mac -> 32K (with auto-compaction well below 21.3 GB Metal ceiling)
        assert_eq!(
            recommended_context_tokens_for_ram(Some(32 * GIB), Some(13 * GIB)),
            32_768
        );
        assert_eq!(
            recommended_context_tokens_for_ram(Some(36 * GIB), Some(17 * GIB)),
            32_768
        );
        // 48-64 GB Mac -> 64K default
        assert_eq!(
            recommended_context_tokens_for_ram(Some(48 * GIB), Some(17 * GIB)),
            65_536
        );
        assert_eq!(
            recommended_context_tokens_for_ram(Some(64 * GIB), Some(17 * GIB)),
            65_536
        );
        // Unknown RAM -> safe 32K fallback
        assert_eq!(recommended_context_tokens_for_ram(None, None), 32_768);

        // DFlash 2 RAM gating:
        // - >= 35 GB (36-64+ GB Macs): always enabled
        // - 27..=34 GB (32 GB M1 Max): enabled with Q3 (< 14.5 GiB), disabled with Q4
        // - <= 26 GB (16-24 GB Macs): off by default
        assert!(should_use_dflash_for_ram(Some(36 * GIB), Some(17 * GIB)));
        assert!(should_use_dflash_for_ram(Some(32 * GIB), Some(13 * GIB)));
        assert!(!should_use_dflash_for_ram(Some(32 * GIB), Some(17 * GIB)));
        assert!(!should_use_dflash_for_ram(Some(24 * GIB), Some(13 * GIB)));
        assert!(!should_use_dflash_for_ram(Some(24 * GIB), Some(17 * GIB)));
        assert!(!should_use_dflash_for_ram(Some(16 * GIB), Some(9 * GIB)));
    }

    #[test]
    fn parses_linux_meminfo_and_computes_distinct_fingerprints() {
        let meminfo = "MemTotal:       32768000 kB\nMemFree:        123456 kB\n";
        assert_eq!(parse_linux_meminfo_bytes(meminfo), Some(32_768_000 * 1024));

        let opts = LlamaOptions::default();
        let adapters = BTreeMap::from([("nextjs16".into(), PathBuf::from("/mods/nextjs16.gguf"))]);
        let fp1 = compute_fingerprint(
            Path::new("llama-server"),
            Path::new("/models/kern-27b.gguf"),
            "kern-27b",
            32_768,
            &adapters,
            &opts,
        );
        let fp2 = compute_fingerprint(
            Path::new("llama-server"),
            Path::new("/models/kern-27b.gguf"),
            "kern-27b",
            16_384,
            &adapters,
            &opts,
        );
        assert_ne!(fp1, fp2);
    }

    #[test]
    fn writes_and_reads_daemon_record_atomically_with_0600_mode() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "turnq-daemon-test-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        let path = dir.join("daemon.json");
        let rec = DaemonRecord {
            pid: 99999,
            port: 12345,
            key: "deadbeef".into(),
            fingerprint: "abc123".into(),
            model: "kern-27b".into(),
            context_tokens: 32_768,
            started_at_unix: 1000,
            last_used_unix: 1050,
            idle_timeout_secs: 1800,
        };
        write_record_at(&path, &rec).unwrap();
        assert_eq!(read_record_at(&path).as_ref(), Some(&rec));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
