//! Persistent local llama-server daemon registry, host RAM sizing, and idle reaper.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::LlamaOptions;

pub(crate) const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 1800; // 30 minutes
                                                        // Also how long an engine may outlive a TurnQ that was killed.
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_secs(5);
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
    // Stays loaded after the last TurnQ using it is gone, until it has been idle.
    #[serde(default)]
    pub resident: bool,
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

pub(crate) fn engine_log_path() -> Option<PathBuf> {
    state_dir().map(|dir| dir.join("engine.log"))
}

/// A fresh log for a new engine: a handle for its stderr and one to read it back.
/// A persistent engine outlives the TurnQ that started it, so its output cannot
/// go to a pipe that TurnQ holds.
pub(crate) fn open_engine_log() -> Option<(fs::File, fs::File)> {
    let path = engine_log_path()?;
    fs::create_dir_all(path.parent()?).ok()?;
    // An engine that is still shutting down keeps its own, now unnamed, file.
    let _ = fs::remove_file(&path);
    let mut opts = OpenOptions::new();
    opts.append(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let writer = opts.open(&path).ok()?;
    let reader = fs::File::open(&path).ok()?;
    Some((writer, reader))
}

/// Whether the engine's GPU backend reported that it ran out of memory.
pub(crate) fn engine_logged_out_of_memory() -> bool {
    const TAIL: u64 = 16 * 1024;
    let Some(mut file) = engine_log_path().and_then(|path| fs::File::open(path).ok()) else {
        return false;
    };
    let length = file.metadata().map_or(0, |metadata| metadata.len());
    let mut tail = Vec::new();
    if file
        .seek(SeekFrom::Start(length.saturating_sub(TAIL)))
        .and_then(|_| file.take(TAIL).read_to_end(&mut tail))
        .is_err()
    {
        return false;
    }
    let tail = String::from_utf8_lossy(&tail).to_ascii_lowercase();
    ["insufficient memory", "out of memory", "outofmemory"]
        .iter()
        .any(|marker| tail.contains(marker))
}

pub(crate) fn host_ram_bytes() -> Option<u64> {
    static CACHED: OnceLock<Option<u64>> = OnceLock::new();
    *CACHED.get_or_init(detect_host_ram_bytes)
}

/// The memory models are sized by at runtime: system memory, and with it the
/// memory of a graphics card that has its own (allows explicit offload).
pub(crate) fn model_memory_bytes() -> Option<u64> {
    host_ram_bytes()
        .map(|ram| crate::hardware::model_memory_bytes(ram, crate::gpu::dedicated_vram_bytes()))
}

/// Memory budget used to size context for `family` (e.g., VRAM-only for `kern@9B`
/// on discrete GPUs so KV cache stays inside VRAM on 8-16 GB cards with 64 GB RAM).
pub(crate) fn context_memory_for_family(family: crate::hardware::ModelFamily) -> Option<u64> {
    context_memory_for_backend(false, family)
}

/// Memory budget used to size context for a specific managed backend (`Strata` uses
/// a 512 MiB VRAM margin vs llama.cpp's 1.5 GiB margin).
pub(crate) fn context_memory_for_backend(
    is_strata: bool,
    family: crate::hardware::ModelFamily,
) -> Option<u64> {
    if family == crate::hardware::ModelFamily::Kern9B {
        if let Some(vram) = crate::gpu::primary_vram_bytes() {
            return Some(vram);
        }
    }
    if is_strata {
        return host_ram_bytes().map(|ram| {
            crate::hardware::model_memory_bytes_for_strata(ram, crate::gpu::dedicated_vram_bytes())
        });
    }
    model_memory_bytes()
}

/// Default KERN recommendation for this machine: on discrete GPUs picks a model
/// that fits completely in the largest card's VRAM instead of spilling over PCIe.
pub(crate) fn recommended_hardware() -> crate::hardware::HardwareRecommendation {
    crate::hardware::recommend_for_hardware(host_ram_bytes(), crate::gpu::primary_vram_bytes())
}

/// "32 GB RAM", with the graphics cards that have memory of their own.
pub(crate) fn memory_summary() -> Option<String> {
    let ram_gb = host_ram_bytes().map(|bytes| (bytes + GIB / 2) / GIB)?;
    let mut summary = format!("{ram_gb} GB RAM");
    for gpu in crate::gpu::dedicated() {
        summary.push_str(&format!(
            " + {} ({} GB)",
            gpu.name,
            (gpu.vram_bytes + GIB / 2) / GIB
        ));
    }
    Some(summary)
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
        parse_linux_meminfo_bytes(&raw, "MemTotal:")
    }
    #[cfg(windows)]
    {
        windows_memory_status().map(|(total, _)| total)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

/// Installed and currently free physical memory in bytes.
#[cfg(windows)]
fn windows_memory_status() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a live MEMORYSTATUSEX whose `length` holds its own size,
    // which is all GlobalMemoryStatusEx requires of its out pointer.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some((status.total_phys, status.avail_phys))
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_meminfo_bytes(raw: &str, field: &str) -> Option<u64> {
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// Memory the system can hand out now without swapping. `None` when unknown.
pub(crate) fn available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("sysctl")
            .args(["-n", "kern.memorystatus_level"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        let percent = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|percent| *percent <= 100)?;
        Some(host_ram_bytes()? / 100 * percent)
    }
    #[cfg(target_os = "linux")]
    {
        let raw = fs::read_to_string("/proc/meminfo").ok()?;
        parse_linux_meminfo_bytes(&raw, "MemAvailable:")
    }
    #[cfg(windows)]
    {
        windows_memory_status().map(|(_, available)| available)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        None
    }
}

pub(crate) fn free_memory_note() -> Option<String> {
    let gib = |bytes: u64| bytes as f64 / GIB as f64;
    Some(format!(
        " About {:.1} GB of {:.0} GB memory is free right now.",
        gib(available_ram_bytes()?),
        gib(host_ram_bytes()?)
    ))
}

/// Whether this host should automatically prefer the compact ~13.1 GB `Q3_K_M`
/// base quant (proven parity 54/135 vs BF16 53/135) over 16.7 GB `Q4_K_M`.
pub(crate) fn prefers_compact_q3_for_ram(ram_bytes: Option<u64>) -> bool {
    crate::hardware::prefers_compact_q3(ram_bytes)
}

pub(crate) fn prefers_compact_q3() -> bool {
    prefers_compact_q3_for_ram(host_ram_bytes())
}

/// Safe default context size based on physical host RAM and GGUF weight size.
pub(crate) fn recommended_context_tokens_for_ram(
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
) -> u32 {
    let family = crate::hardware::ModelFamily::from_hint("", model_size_bytes);
    crate::hardware::recommended_context_tokens(ram_bytes, model_size_bytes, family)
}

pub(crate) fn recommended_context_tokens(model_size_bytes: Option<u64>) -> u32 {
    recommended_context_tokens_for_ram(model_memory_bytes(), model_size_bytes)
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

/// What `context_tokens = "auto"` resolves to for this model on this host.
pub(crate) fn auto_context_tokens_for_model(
    model_file: &Path,
    model_hint: &str,
    options: &LlamaOptions,
) -> u32 {
    auto_context_tokens_for_backend(
        crate::embedded_engine::supported_on_this_platform(),
        model_file,
        model_hint,
        options,
    )
}

pub(crate) fn auto_context_tokens_for_backend(
    is_strata: bool,
    model_file: &Path,
    model_hint: &str,
    options: &LlamaOptions,
) -> u32 {
    let model_bytes = model_file.metadata().ok().map(|m| m.len());
    let family = crate::hardware::ModelFamily::from_hint(model_hint, model_bytes);
    if is_strata {
        return crate::hardware::auto_context_tokens_for_strata(
            host_ram_bytes(),
            crate::gpu::primary_vram_bytes(),
            model_bytes,
            family,
            options.kv_cache_type.as_deref(),
            Some(1),
            options.spec_type.as_deref(),
        );
    }
    crate::hardware::auto_context_tokens_with_spec(
        context_memory_for_family(family),
        model_bytes,
        family,
        options.kv_cache_type.as_deref(),
        options.parallel_sessions,
        options.spec_type.as_deref(),
    )
}

/// Clamp overly large configured contexts (e.g. legacy 131072 or unscaled 64K 14B configs)
/// to hardware-safe and model-native limits. Set `TURNQ_ALLOW_UNSAFE_CTX=1` to bypass explicitly.
pub(crate) fn effective_context_tokens_for_model(
    configured: u32,
    ram_bytes: Option<u64>,
    model_size_bytes: Option<u64>,
    model_hint: &str,
    options: &LlamaOptions,
) -> u32 {
    let family = crate::hardware::ModelFamily::from_hint(model_hint, model_size_bytes);
    crate::hardware::effective_context_tokens_with_spec(
        configured,
        ram_bytes,
        model_size_bytes,
        family,
        options.kv_cache_type.as_deref(),
        options.parallel_sessions,
        options.spec_type.as_deref(),
    )
}

pub(crate) fn idle_timeout_secs() -> u64 {
    std::env::var("TURNQ_ENGINE_IDLE_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&secs| secs >= 60)
        .unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS)
}

/// `TURNQ_PERSIST_ENGINE=1` keeps the engine loaded after TurnQ closes, so the
/// next start attaches in <50 ms instead of cold-loading 16+ GB from SSD.
pub(crate) fn keeps_engine_resident() -> bool {
    std::env::var("TURNQ_PERSIST_ENGINE").ok().as_deref() == Some("1")
}

/// Run TurnQ's built-in RustingStrata engine as a per-user local daemon that
/// every TurnQ process shares.
pub(crate) fn should_persist_strata() -> bool {
    if cfg!(test) {
        return false;
    }
    if std::env::var("TURNQ_EPHEMERAL_ENGINE").ok().as_deref() == Some("1") {
        return false;
    }
    true
}

/// Run real `llama-server` binaries as a per-user local daemon that every
/// TurnQ process shares. It stops when the last of them is gone, unless it is
/// resident.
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
    update(
        &mut hasher,
        "parallel_sessions",
        &options
            .parallel_sessions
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
    crate::hex::encode(&hasher.finalize())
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
    crate::paths::replace_file(&tmp, path).map_err(|e| {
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

fn clients_dir() -> Option<PathBuf> {
    state_dir().map(|dir| dir.join("engine-clients"))
}

/// Marks this process as a user of the engine. Each process writes only its
/// own file, so processes that start together cannot lose each other's entry.
pub(crate) fn register_client(engine_pid: u32) {
    if let Some(dir) = clients_dir() {
        register_client_at(&dir, std::process::id(), engine_pid);
    }
}

fn register_client_at(dir: &Path, client: u32, engine_pid: u32) {
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    // Renamed into place: a half-written entry would read as no user at all.
    let tmp = dir.join(format!("{client}.tmp"));
    if fs::write(&tmp, engine_pid.to_string()).is_ok() {
        let _ = fs::rename(tmp, dir.join(client.to_string()));
    }
}

fn uses_engine(entry: &Path, engine_pid: u32) -> bool {
    fs::read_to_string(entry).is_ok_and(|text| text.trim() == engine_pid.to_string())
}

/// Whether a live process uses the engine. Forgets users that are gone.
fn has_clients_at(dir: &Path, engine_pid: u32) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let mut found = false;
    for entry in entries.flatten() {
        let path = entry.path();
        let client = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse().ok());
        let Some(client) = client else {
            continue;
        };
        if !is_pid_alive(client) {
            let _ = fs::remove_file(path);
        } else if uses_engine(&path, engine_pid) {
            found = true;
        }
    }
    found
}

/// This process no longer uses the engine. True when it was the last one and
/// the engine, not being resident, has to stop.
pub(crate) fn release_client(engine_pid: u32) -> bool {
    let Some(dir) = clients_dir() else {
        return false;
    };
    let own = dir.join(std::process::id().to_string());
    if !uses_engine(&own, engine_pid) {
        return false;
    }
    let _ = fs::remove_file(own);
    let resident = read_record().is_some_and(|record| record.pid == engine_pid && record.resident);
    !resident && !has_clients_at(&dir, engine_pid)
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
        // A system too short of memory to run `kill` says nothing about the engine.
        // Calling it dead would drop its record and let a second engine start.
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_or(true, |status| status.success())
    }
    #[cfg(windows)]
    {
        windows_pid_alive(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

/// Asks the system directly. The watchdog checks every client several times a
/// minute, which is too often to start `tasklist` for each.
#[cfg(windows)]
fn windows_pid_alive(pid: u32) -> bool {
    use std::ffi::c_void;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const STILL_ACTIVE: u32 = 259;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit_handle: i32, pid: u32) -> *mut c_void;
        fn GetExitCodeProcess(process: *mut c_void, exit_code: *mut u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }
    // SAFETY: OpenProcess takes plain values and returns null on failure. The
    // handle it returns is used for one query with a live out pointer and closed.
    unsafe {
        let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if process.is_null() {
            // A process this user may not open still exists.
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut exit_code = 0;
        let known = GetExitCodeProcess(process, &mut exit_code) != 0;
        CloseHandle(process);
        !known || exit_code == STILL_ACTIVE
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

/// Hidden reaper process spawned alongside a shared local `llama-server`.
/// Terminates the daemon once no TurnQ process uses it, also when they were
/// killed, and after `idle_secs` of inactivity so unified RAM is freed when
/// the developer walks away.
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
        let Some(record) = read_record().filter(|record| record.pid == pid) else {
            // No TurnQ can reach an engine the record no longer names.
            let _ = terminate_pid(pid);
            return;
        };
        let used = clients_dir().is_some_and(|dir| has_clients_at(&dir, pid));
        if !record.resident && !used {
            let _ = terminate_pid(pid);
            remove_if_pid(pid);
            return;
        }
        let idle = now_unix().saturating_sub(record.last_used_unix);
        if idle < idle_secs {
            continue;
        }
        // Verify the engine is not actively generating a long response before reaping.
        if let (Some(rt), Some(http)) = (rt.as_ref(), client.as_ref()) {
            // With several slots a free one does not mean that none is generating.
            let url = format!("http://127.0.0.1:{port}/slots");
            let busy = rt.block_on(async {
                let Ok(resp) = http.get(&url).bearer_auth(&record.key).send().await else {
                    return false;
                };
                resp.json::<Value>()
                    .await
                    .is_ok_and(|slots| any_slot_processing(&slots))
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

fn any_slot_processing(slots: &Value) -> bool {
    slots
        .as_array()
        .is_some_and(|slots| slots.iter().any(|slot| slot["is_processing"] == true))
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
            message: "No local engine daemon is running.".into(),
        });
    };
    let stopped = terminate_pid(record.pid);
    remove_if_pid(record.pid);
    if stopped {
        Ok(StopResult {
            stopped: true,
            pid: Some(record.pid),
            message: format!(
                "Stopped local engine daemon (pid {}, model '{}').",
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
        let rec = recommended_hardware();
        out.push_str(&format!(
            "  host_ram:    {ram} GB (recommended: {}, {} ctx)\n",
            rec.label, rec.default_context_tokens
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

        // 24 GB Mac -> Q4 (17 GB) stays at 16K; compact Q3 (13 GB) fits 32K safely
        assert_eq!(
            recommended_context_tokens_for_ram(Some(24 * GIB), Some(17 * GIB)),
            16_384
        );
        assert_eq!(
            recommended_context_tokens_for_ram(Some(24 * GIB), Some(13 * GIB)),
            32_768
        );
        // 32 GB Mac (M1/M2 Max) -> Q3 (13 GB) fits 64K (~15.8 GB total!); 36 GB Q4 fits 64K
        assert_eq!(
            recommended_context_tokens_for_ram(Some(32 * GIB), Some(13 * GIB)),
            65_536
        );
        assert_eq!(
            recommended_context_tokens_for_ram(Some(32 * GIB), Some(17 * GIB)),
            32_768
        );
        assert_eq!(
            recommended_context_tokens_for_ram(Some(36 * GIB), Some(17 * GIB)),
            65_536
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
        assert_eq!(
            parse_linux_meminfo_bytes(meminfo, "MemTotal:"),
            Some(32_768_000 * 1024)
        );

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
            resident: false,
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

    #[cfg(unix)]
    #[test]
    fn an_engine_is_in_use_while_a_live_process_names_it() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "turnq-clients-test-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        assert!(!has_clients_at(&dir, 4242));

        // A process that has exited no longer counts, and its entry goes.
        let mut gone = Command::new("true").spawn().unwrap();
        gone.wait().unwrap();
        register_client_at(&dir, gone.id(), 4242);
        assert!(!has_clients_at(&dir, 4243));
        assert!(!dir.join(gone.id().to_string()).exists());
        register_client_at(&dir, gone.id(), 4242);
        assert!(!has_clients_at(&dir, 4242));

        register_client_at(&dir, std::process::id(), 4242);
        assert!(has_clients_at(&dir, 4242));
        assert!(!has_clients_at(&dir, 4243));
        // A process uses one engine at a time.
        register_client_at(&dir, std::process::id(), 4243);
        assert!(!has_clients_at(&dir, 4242));
        assert!(has_clients_at(&dir, 4243));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_engine_is_busy_while_any_slot_processes() {
        use serde_json::json;
        let idle = json!({"id": 0, "is_processing": false});
        let working = json!({"id": 1, "is_processing": true});
        assert!(!any_slot_processing(&json!([idle.clone(), idle.clone()])));
        assert!(any_slot_processing(&json!([idle, working])));
        assert!(!any_slot_processing(&json!({"error": "unauthorized"})));
    }
}
