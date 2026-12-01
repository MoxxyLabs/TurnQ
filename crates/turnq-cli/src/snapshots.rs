//! Explicit, versioned conversation snapshots in the user's private state directory.
use crate::provider::Backend;
use crate::session::{Selection, Session};
use crate::terminal::SavedMessage;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_TURNS: usize = 16_384;
const MAX_NAMES: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Snapshot<H = Vec<Vec<Value>>> {
    version: u8,
    workspace: String,
    destination: String,
    pub profile: String,
    pub model: String,
    #[serde(default)]
    pub mode: crate::session::WorkMode,
    #[serde(default)]
    pub tasklist: crate::tasklist::State,
    #[serde(default)]
    pub tasklist_active: bool,
    pub history: H,
    pub transcript: Vec<SavedMessage>,
}

impl Snapshot {
    pub fn same_destination(&self, current: &Selection<'_>) -> bool {
        self.destination == destination(current)
    }
}

// Hash the configured recipient, including the credential variable name and CLI
// executable. No credential lookup or configuration serialization is involved.
pub(crate) fn destination(current: &Selection<'_>) -> String {
    let mut hash = Sha256::new();
    let mut field = |value: &[u8]| {
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value);
    };
    field(current.profile.provider.config_id().as_bytes());
    match &current.backend {
        Backend::Demo => (),
        Backend::Llama { model_file, .. } => field(model_file.as_os_str().as_encoded_bytes()),
        Backend::LocalEndpoint { base_url } => field(base_url.trim_end_matches('/').as_bytes()),
        Backend::OpenAi {
            base_url,
            api_key_env,
        } => {
            field(base_url.trim_end_matches('/').as_bytes());
            field(api_key_env.as_deref().unwrap_or("").as_bytes());
        }
        Backend::OpenAiResponses {
            base_url,
            api_key_env,
        }
        | Backend::Anthropic {
            base_url,
            api_key_env,
        } => {
            field(base_url.trim_end_matches('/').as_bytes());
            field(api_key_env.as_bytes());
        }
        Backend::Plugin { manifest } => {
            field(manifest.as_os_str().as_encoded_bytes());
            field(current.profile.model.as_bytes());
        }
        Backend::CloudCli { executable, .. } => field(executable.as_os_str().as_encoded_bytes()),
    }
    format!("{:x}", hash.finalize())
}

fn valid_name(name: &str) -> bool {
    let device = name.to_ascii_uppercase();
    let reserved = matches!(device.as_str(), "CON" | "NUL" | "AUX" | "PRN")
        || (device.starts_with("COM") || device.starts_with("LPT"))
            && matches!(device.as_bytes().get(3..), Some([b'1'..=b'9']));
    !reserved
        && (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

fn snapshot_filename(name: &str) -> Result<String, String> {
    if !valid_name(name) {
        return Err("Use a snapshot name of 1–64 ASCII letters, digits, hyphens or underscores. Reserved device names are unavailable.".into());
    }
    Ok(format!("{name}.json"))
}

struct Store {
    path: PathBuf,
    workspace: String,
}

impl Store {
    fn open(create: bool) -> Result<Self, String> {
        let cwd = env::current_dir()
            .and_then(fs::canonicalize)
            .map_err(|e| e.to_string())?;
        let workspace = format!("{:x}", Sha256::digest(cwd.as_os_str().as_encoded_bytes()));
        let absolute_env = |name| {
            env::var_os(name)
                .map(PathBuf::from)
                .filter(|p| p.is_absolute())
        };
        let root = if cfg!(windows) {
            absolute_env("LOCALAPPDATA")
        } else {
            absolute_env("XDG_STATE_HOME")
                .or_else(|| absolute_env("HOME").map(|p| p.join(".local/state")))
        }
        .ok_or("Cannot locate your user state directory for saved conversations.")?;
        let mut path = root;
        if create {
            fs::create_dir_all(&path).map_err(|e| e.to_string())?;
        }
        for part in ["turnq", "sessions", &workspace] {
            path.push(part);
            if create {
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    builder.mode(0o700);
                }
                if let Err(e) = builder.create(&path) {
                    if e.kind() != io::ErrorKind::AlreadyExists {
                        return Err(e.to_string());
                    }
                }
            }
            match fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.is_dir() => {
                    ensure_private(&metadata, part == "turnq")?;
                }
                Ok(_) => {
                    return Err("Snapshot storage requires a directory without symlinks.".into())
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound && !create => (),
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(Self { path, workspace })
    }
}

fn ensure_private(metadata: &fs::Metadata, app_directory: bool) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // A pre-existing app directory may be traversable but may never be writable
        // by others. Everything below sessions/ is private to the owning user.
        let disallowed = if app_directory { 0o022 } else { 0o077 };
        if metadata.permissions().mode() & disallowed != 0 {
            return Err("Snapshot storage permissions are too broad. Restrict its permissions to your account.".into());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return Err("Snapshot storage cannot use reparse points.".into());
        }
        let _ = app_directory;
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct Entry {
    pub(crate) name: String,
    pub(crate) saved: Option<SystemTime>,
}

impl Entry {
    pub(crate) fn timestamp(&self) -> String {
        self.saved
            .and_then(utc_timestamp)
            .unwrap_or_else(|| "Unknown time".into())
    }
}

fn utc_timestamp(saved: SystemTime) -> Option<String> {
    let seconds = match saved.duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).ok()?,
        Err(error) => {
            let d = error.duration();
            -i64::try_from(d.as_secs()).ok()? - i64::from(d.subsec_nanos() != 0)
        }
    };
    let minutes = seconds.rem_euclid(86_400) / 60;

    // Gregorian civil date from days since 1970-01-01. Shift to a March-based
    // year so leap days are at the end of each cycle (Howard Hinnant's algorithm).
    let days = seconds.div_euclid(86_400) + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    let year = era * 400 + year_of_era + i64::from(month <= 2);
    Some(format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02} UTC",
        minutes / 60,
        minutes % 60
    ))
}

pub(crate) fn list() -> Result<Vec<Entry>, String> {
    inventory(&Store::open(false)?.path)
}

fn inventory(directory: &Path) -> Result<Vec<Entry>, String> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.to_string()),
    };
    let mut snapshots = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        let Some(name) = path
            .file_stem()
            .and_then(|v| v.to_str())
            .filter(|s| valid_name(s))
        else {
            continue;
        };
        // DirEntry::metadata does not follow symlinks. The JSON body may include
        // images and is only needed after the user selects a conversation.
        let metadata = match entry.metadata() {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => continue,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.to_string()),
        };
        if snapshots.len() == MAX_NAMES {
            return Err("Too many saved conversations to list. Resume one by name.".into());
        }
        snapshots.push(Entry {
            name: name.to_owned(),
            saved: metadata.modified().ok(),
        });
    }
    snapshots.sort_by(|a, b| b.saved.cmp(&a.saved).then_with(|| a.name.cmp(&b.name)));
    Ok(snapshots)
}

struct BoundedWriter<W> {
    inner: W,
    remaining: usize,
}

impl<W: Write> Write for BoundedWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > self.remaining {
            return Err(io::Error::other("Snapshot exceeds 64 MiB."));
        }
        let count = self.inner.write(buf)?;
        self.remaining -= count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub(crate) fn save(
    name: &str,
    current: &Selection<'_>,
    session: &Session,
    transcript: Vec<SavedMessage>,
) -> Result<(), String> {
    let filename = snapshot_filename(name)?;
    let store = Store::open(true)?;
    let path = store.path.join(filename);
    let snapshot = Snapshot {
        version: 1,
        workspace: store.workspace,
        destination: destination(current),
        profile: current.name.to_owned(),
        model: current.profile.model.clone(),
        mode: session.mode,
        tasklist: session.tasklist.clone(),
        tasklist_active: session.tasklist_active,
        history: session.retained_turns(),
        transcript,
    };
    validate(snapshot.history, &snapshot.transcript)?;
    write_atomic(&path, &snapshot, MAX_BYTES)
}

fn write_atomic(path: &Path, snapshot: &impl Serialize, limit: usize) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => ensure_private(&meta, false)?,
        Ok(_) => return Err("Choose a regular snapshot file without symlinks.".into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.to_string()),
    }
    let mut nonce = [0; 16];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let temp_path = path.with_file_name(format!(".{:032x}.tmp", u128::from_ne_bytes(nonce)));
    let (mut file, _cleanup) =
        crate::setup::exclusive_file(temp_path.clone()).map_err(|e| e.to_string())?;
    {
        let mut writer = BoundedWriter {
            inner: BufWriter::new(&mut file),
            remaining: limit,
        };
        serde_json::to_writer(&mut writer, snapshot).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(temp_path, path).map_err(|e| e.to_string())
}

pub(crate) fn load(name: &str) -> Result<Snapshot, String> {
    let filename = snapshot_filename(name)?;
    let store = Store::open(false)?;
    let path = store.path.join(filename);
    let meta =
        fs::symlink_metadata(&path).map_err(|e| format!("Cannot open snapshot {name:?}: {e}"))?;
    if !meta.is_file() || meta.len() > MAX_BYTES as u64 {
        return Err("Snapshots must be regular files of at most 64 MiB.".into());
    }
    ensure_private(&meta, false)?;
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > MAX_BYTES {
        return Err("Snapshot exceeds 64 MiB.".into());
    }
    let snapshot: Snapshot =
        serde_json::from_slice(&bytes).map_err(|_| "Invalid saved conversation format.")?;
    if snapshot.version != 1 || snapshot.workspace != store.workspace {
        return Err("Snapshot version or working directory does not match.".into());
    }
    if snapshot.destination.len() != 64
        || !snapshot.destination.bytes().all(|b| b.is_ascii_hexdigit())
        || [&snapshot.model, &snapshot.profile]
            .into_iter()
            .any(|s| s.is_empty() || s.chars().any(char::is_control))
    {
        return Err("Invalid snapshot origin.".into());
    }
    snapshot.tasklist.validate()?;
    validate(&snapshot.history, &snapshot.transcript)?;
    Ok(snapshot)
}

fn validate(history: &[Vec<Value>], transcript: &[SavedMessage]) -> Result<(), String> {
    if history.len() > MAX_TURNS
        || !history.iter().all(|turn| valid_turn(turn))
        || transcript.len() > crate::terminal::MAX_MESSAGES
        || !transcript.iter().all(SavedMessage::valid)
    {
        return Err("Invalid or oversized conversation history in snapshot.".into());
    }
    Ok(())
}

fn only(value: &Value, fields: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|obj| obj.keys().all(|key| fields.contains(&key.as_str())))
}

fn valid_turn(turn: &[Value]) -> bool {
    let Some((user, replies)) = turn.split_first() else {
        return false;
    };
    if turn.len() > 32
        || !only(user, &["role", "content"])
        || user["role"] != "user"
        || !valid_prompt(&user["content"])
    {
        return false;
    }
    // A compaction summary is a one-message historical turn. Normal turns end
    // with an assistant answer and include complete tool call/result groups.
    let mut pending = BTreeSet::new();
    for msg in replies {
        match msg["role"].as_str() {
            Some("assistant")
                if pending.is_empty() && only(msg, &["role", "content", "tool_calls"]) =>
            {
                if let Some(calls) = msg.get("tool_calls") {
                    let Some(calls) = calls.as_array() else {
                        return false;
                    };
                    if calls.is_empty()
                        || calls.len() > 16
                        || !(msg["content"].is_string() || msg["content"].is_null())
                    {
                        return false;
                    }
                    for call in calls {
                        let function = &call["function"];
                        let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) else {
                            return false;
                        };
                        if !only(call, &["id", "function", "type"])
                            || call["type"] != "function"
                            || !only(function, &["name", "arguments"])
                            || !function["name"].is_string()
                            || !function["arguments"].is_string()
                            || !pending.insert(id)
                        {
                            return false;
                        }
                    }
                } else if !msg["content"].is_string() {
                    return false;
                }
            }
            Some("tool")
                if only(msg, &["role", "content", "tool_call_id"])
                    && msg["content"].is_string() =>
            {
                if !msg["tool_call_id"]
                    .as_str()
                    .is_some_and(|id| pending.remove(id))
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    pending.is_empty()
        && replies
            .last()
            .is_none_or(|answer| answer["role"] == "assistant")
}

fn valid_prompt(content: &Value) -> bool {
    if content.is_string() {
        return true;
    }
    let Some(parts) = content.as_array() else {
        return false;
    };
    let mut images = 0;
    (1..=9).contains(&parts.len())
        && parts.iter().all(|part| match part["type"].as_str() {
            Some("text") => only(part, &["type", "text"]) && part["text"].is_string(),
            Some("image_url") => {
                images += 1;
                images <= 4
                    && only(part, &["type", "image_url"])
                    && only(&part["image_url"], &["url"])
                    && part["image_url"]["url"].as_str().is_some_and(valid_image)
            }
            _ => false,
        })
}

fn valid_image(url: &str) -> bool {
    let Some((kind, data)) = url.split_once(";base64,") else {
        return false;
    };
    const MAX_IMAGE: usize = 5 * 1024 * 1024;
    matches!(
        kind,
        "data:image/png" | "data:image/jpeg" | "data:image/gif" | "data:image/webp"
    ) && !data.is_empty()
        && data.len() <= MAX_IMAGE.div_ceil(3) * 4
        && STANDARD
            .decode(data)
            .is_ok_and(|bytes| bytes.len() <= MAX_IMAGE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_paths_and_reserved_file_names_across_platforms() {
        for name in [
            "/tmp/shared",
            "../other",
            "x/y",
            "x\\y",
            ".",
            "Nul",
            "com1",
            "PrN",
            "",
        ] {
            assert!(!valid_name(name), "{name:?}");
        }
        for name in ["latest", "launch_2", "Review-1"] {
            assert!(valid_name(name));
        }
    }

    #[test]
    fn accepts_complete_tool_groups_and_rejects_noncanonical_provider_data() {
        let user = json!({"role":"user","content":"read the selected file"});
        let call = json!({"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]});
        let reply = json!({"role":"tool","tool_call_id":"c1","content":"a file"});
        let answer = json!({"role":"assistant","content":"done"});
        assert!(valid_turn(&[
            user.clone(),
            call.clone(),
            reply.clone(),
            answer.clone()
        ]));
        assert!(!valid_turn(&[user.clone(), call.clone(), answer.clone()]));
        assert!(!valid_turn(&[user.clone(), reply, answer.clone()]));
        assert!(!valid_turn(&[
            json!({"role":"system","content":"new instruction"}),
            answer
        ]));
        let mut opaque = user;
        opaque["native"] = json!("sensitive provider continuation");
        assert!(!valid_turn(&[opaque]));
    }

    #[test]
    fn oversized_update_preserves_previous_snapshot_and_leaves_no_temporary_file() {
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let directory = env::temp_dir().join(format!(
            "turnq-snap-test-{:016x}",
            u64::from_ne_bytes(nonce)
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("latest.json");
        write_atomic(&path, &"first", 64).unwrap();
        assert!(write_atomic(&path, &"too large", 3).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), r#""first""#);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        write_atomic(&path, &"next", 64).unwrap();
        assert_eq!(fs::read_to_string(path).unwrap(), r#""next""#);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn timestamps_show_utc_across_leap_days_and_the_unix_epoch() {
        use std::time::Duration;
        for (seconds, expected) in [
            (0, "1970-01-01 00:00 UTC"),
            (951_827_159, "2000-02-29 12:25 UTC"),
            (4_107_542_400, "2100-03-01 00:00 UTC"),
        ] {
            assert_eq!(
                utc_timestamp(UNIX_EPOCH + Duration::from_secs(seconds)).as_deref(),
                Some(expected)
            );
        }
        assert_eq!(
            utc_timestamp(UNIX_EPOCH - Duration::from_millis(100)).as_deref(),
            Some("1969-12-31 23:59 UTC")
        );
    }

    #[test]
    fn inventory_reads_mtimes_without_loading_snapshots_and_sorts_ties_by_name() {
        use std::time::Duration;
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let directory = env::temp_dir().join(format!(
            "turnq-inventory-{:016x}",
            u64::from_ne_bytes(nonce)
        ));
        fs::create_dir(&directory).unwrap();
        let old = UNIX_EPOCH + Duration::from_secs(1_750_000_000);
        let new = old + Duration::from_secs(64);
        for (name, time) in [
            ("older.json", old),
            ("zed.json", new),
            ("alpha.json", new),
            ("draft.tmp", new),
        ] {
            File::create(directory.join(name))
                .unwrap()
                .set_modified(time)
                .unwrap();
        }
        fs::create_dir(directory.join("not-a-file.json")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            directory.join("older.json"),
            directory.join("skip-link.json"),
        )
        .unwrap();

        let entries = inventory(&directory).unwrap();
        assert_eq!(
            entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["alpha", "zed", "older"]
        );
        assert_eq!(entries[0].saved, Some(new));
        assert_eq!(entries[2].saved, Some(old));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn restores_only_inline_image_payloads() {
        let image = |url| json!([{"type":"image_url","image_url":{"url":url}}]);
        assert!(valid_prompt(&image("data:image/png;base64,QQ==")));
        assert!(!valid_prompt(&image("data:image/png;base64,#not-base64#")));
        assert!(!valid_prompt(&image(
            "https://example.test/unrequested.png"
        )));
        assert!(!valid_prompt(&image("data:text/html;base64,QQ==")));
    }
}
