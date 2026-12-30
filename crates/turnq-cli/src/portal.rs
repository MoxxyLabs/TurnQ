//! MoxxyLabs Control Plane authentication (RFC 8628 Device Authorization Grant)
//! and private VELM Adapter Registry client (`turnq login`, `turnq logout`,
//! `turnq whoami`, `turnq adapter list`, `turnq adapter pull`).

use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine as _;
use ed25519_dalek::{Signature, VerifyingKey};
use reqwest::StatusCode;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_PORTAL_URL: &str = "https://app.moxxylabs.com";
const CLIENT_NAME: &str = "turnq-cli";
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_API_TIMEOUT: Duration = Duration::from_secs(30);
const LOGOUT_TIMEOUT: Duration = Duration::from_secs(5);
// A refresh can run inside a chat turn, so a portal that does not answer must
// not hold the turn for the full API timeout.
const REFRESH_TIMEOUT: Duration = Duration::from_secs(8);
const REFRESH_WINDOW_SECS: u64 = 120;
// A chat session checks Foundry access several times per turn. A failed refresh
// is reused for this long, so an unreachable portal or an ended session costs
// one request per minute, not one per check.
const REFRESH_RETRY_AFTER: Duration = Duration::from_secs(60);
static LAST_REFRESH_FAILURE: Mutex<Option<(Instant, RefreshError)>> = Mutex::new(None);

#[derive(Clone, Debug)]
pub struct LoginOptions {
    pub portal_override: Option<String>,
    pub no_open: bool,
    pub json: bool,
}

#[derive(Clone, Debug)]
pub struct PullOptions {
    pub spec: String,
    pub portal_override: Option<String>,
    pub dir: Option<PathBuf>,
    pub pull_base: bool,
    pub json: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Credentials {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub portal_url: String,
    #[serde(default = "default_token_type")]
    pub token_type: String,
    pub entitlement_jwt: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub expires_in: Option<u64>,
    #[serde(default)]
    pub expires_at_unix: Option<u64>,
    #[serde(default)]
    pub saved_at_unix: u64,
    #[serde(default)]
    pub kid: Option<String>,
    #[serde(default)]
    pub public_key_pem: Option<String>,
    #[serde(default)]
    pub org_slug: Option<String>,
    #[serde(default)]
    pub has_dev_seat: bool,
    #[serde(default)]
    pub has_foundry_access: bool,
}

fn default_schema_version() -> u32 {
    1
}

fn default_token_type() -> String {
    "Bearer".into()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct JwtClaims {
    #[serde(default)]
    pub sub: Option<String>,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default, alias = "orgSlug", alias = "org")]
    pub org_slug: Option<String>,
    #[serde(default, alias = "orgId")]
    pub org_id: Option<String>,
    #[serde(default, alias = "planTier", alias = "plan")]
    pub plan_tier: Option<String>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub roles: Vec<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default, alias = "hasDevSeat")]
    pub has_dev_seat: Option<bool>,
    #[serde(
        default,
        alias = "foundryAccess",
        alias = "hasFoundryAccess",
        alias = "has_foundry_access",
        alias = "foundry"
    )]
    pub foundry_access: Option<bool>,
    #[serde(
        default,
        alias = "features",
        alias = "scopes",
        deserialize_with = "deserialize_string_or_vec"
    )]
    pub entitlements: Vec<String>,
    #[serde(default)]
    pub exp: Option<u64>,
    #[serde(default)]
    pub iat: Option<u64>,
    #[serde(default)]
    pub iss: Option<String>,
}

impl JwtClaims {
    pub fn effective_roles(&self) -> Vec<String> {
        if !self.roles.is_empty() {
            self.roles.clone()
        } else if let Some(role) = &self.role {
            vec![role.clone()]
        } else {
            Vec::new()
        }
    }

    pub fn has_foundry_access(&self) -> bool {
        if let Some(flag) = self.foundry_access {
            return flag;
        }
        if self
            .entitlements
            .iter()
            .any(|item| item.eq_ignore_ascii_case("foundry"))
        {
            return true;
        }
        self.plan_tier.as_deref().is_some_and(|p| {
            p.eq_ignore_ascii_case("foundry") || p.eq_ignore_ascii_case("enterprise")
        })
    }
}

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s]),
        Some(Value::Array(items)) => Ok(items
            .into_iter()
            .filter_map(|item| item.as_str().map(str::to_owned))
            .collect()),
        _ => Ok(Vec::new()),
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct LoginResult {
    pub status: String,
    pub portal_url: String,
    pub credentials_path: String,
    pub email: Option<String>,
    pub org_slug: Option<String>,
    pub plan_tier: Option<String>,
    pub roles: Vec<String>,
    pub has_dev_seat: bool,
    pub has_foundry_access: bool,
    pub expires_at_unix: Option<u64>,
    pub expires_at: Option<String>,
    pub kid: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LogoutResult {
    pub logged_out: bool,
    pub was_logged_in: bool,
    pub credentials_path: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct WhoamiResult {
    pub authenticated: bool,
    pub expired: bool,
    pub portal_url: String,
    pub credentials_path: String,
    pub email: Option<String>,
    pub sub: Option<String>,
    pub org_slug: Option<String>,
    pub plan_tier: Option<String>,
    pub roles: Vec<String>,
    pub has_dev_seat: bool,
    pub has_foundry_access: bool,
    pub expires_at_unix: Option<u64>,
    pub expires_at: Option<String>,
    pub kid: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CatalogRelease {
    #[serde(default)]
    pub id: String,
    pub slug: String,
    #[serde(default)]
    pub name: String,
    pub version: String,
    #[serde(default, alias = "base_model", rename = "baseModel")]
    pub base_model: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default, alias = "size_mb", rename = "sizeMb")]
    pub size_mb: f64,
    #[serde(default)]
    pub scope: String,
    #[serde(default, alias = "artifact_kind", alias = "artifactKind")]
    pub kind: String,
    #[serde(default)]
    pub ecosystem: String,
    #[serde(default, alias = "semverRange")]
    pub semver_range: Option<String>,
    #[serde(default)]
    pub packages: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default, alias = "recommendedPacks")]
    pub recommended_packs: Vec<String>,
    #[serde(default, alias = "recommendedAdapters")]
    pub recommended_adapters: Vec<String>,
}

impl CatalogRelease {
    pub fn is_doc_pack(&self) -> bool {
        let kind_l = self.kind.trim().to_ascii_lowercase();
        let slug_l = self.slug.trim().to_ascii_lowercase();
        matches!(
            kind_l.as_str(),
            "pack" | "doc_pack" | "docpack" | "foundry_pack"
        ) || slug_l.starts_with("pack-")
            || slug_l.starts_with("docpack-")
    }

    pub fn pack_local_name(&self) -> String {
        let trimmed = self.slug.trim();
        let stripped = trimmed
            .strip_prefix("pack-")
            .or_else(|| trimmed.strip_prefix("docpack-"))
            .unwrap_or(trimmed);
        crate::foundry::normalize_index_name(stripped).unwrap_or_else(|_| stripped.to_owned())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogResponse {
    #[serde(default, alias = "org_slug", rename = "orgSlug")]
    pub org_slug: String,
    #[serde(default, alias = "plan_tier", rename = "planTier")]
    pub plan_tier: String,
    #[serde(default, alias = "has_dev_seat", rename = "hasDevSeat")]
    pub has_dev_seat: bool,
    #[serde(default)]
    pub releases: Vec<CatalogRelease>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedManifestPayload {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub release_id: String,
    pub slug: String,
    pub version: String,
    #[serde(default)]
    pub base_model: String,
    pub sha256: String,
    #[serde(default)]
    pub size_mb: f64,
    #[serde(default)]
    pub org_id: String,
    #[serde(default)]
    pub user_id: String,
    #[serde(default)]
    pub provenance_id: String,
    #[serde(default)]
    pub issued_at: String,
    #[serde(default)]
    pub expires_at: String,
    #[serde(default, alias = "recommendedPacks")]
    pub recommended_packs: Vec<String>,
    #[serde(default, alias = "recommendedAdapters")]
    pub recommended_adapters: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedManifest {
    #[serde(alias = "manifest")]
    pub payload: SignedManifestPayload,
    #[serde(default)]
    pub kid: String,
    #[serde(default)]
    pub signature_b64: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PullResult {
    pub slug: String,
    pub version: String,
    pub base_model: String,
    pub artifact_path: String,
    pub manifest_path: String,
    pub sha256: String,
    pub bytes: u64,
    pub provenance_id: String,
    pub downloaded_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model_pull: Option<Box<PullResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model_note: Option<String>,
    /// The second shard of a base model published as two releases.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_pull: Option<Box<PullResult>>,
    /// Recommended signed Foundry Doc Packs listed by a model release manifest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recommended_pack_pulls: Vec<PackPullResult>,
    /// Recommended signed VELM adapters listed by a model release manifest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recommended_adapter_pulls: Vec<PullResult>,
    /// Non-fatal notes from pulling recommended packs/adapters alongside a model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub companion_notes: Vec<String>,
}

#[derive(Serialize)]
struct DeviceStartRequest {
    client_name: String,
    client_version: String,
    hostname: String,
    os: String,
}

#[derive(Deserialize)]
struct DeviceStartResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    #[serde(default = "default_device_expires_in")]
    expires_in: u64,
    #[serde(default = "default_device_interval")]
    interval: u64,
}

fn default_device_expires_in() -> u64 {
    600
}

fn default_device_interval() -> u64 {
    5
}

#[derive(Serialize)]
struct DevicePollRequest<'a> {
    device_code: &'a str,
}

#[derive(Deserialize)]
struct DevicePollResponse {
    #[serde(default, alias = "error")]
    status: Option<String>,
    #[serde(default)]
    interval: Option<u64>,
    #[serde(default)]
    token_type: Option<String>,
    #[serde(default)]
    entitlement_jwt: Option<String>,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    public_key_pem: Option<String>,
    #[serde(default, alias = "orgSlug")]
    org_slug: Option<String>,
    #[serde(default, alias = "hasDevSeat")]
    has_dev_seat: Option<bool>,
    #[serde(
        default,
        alias = "foundryAccess",
        alias = "hasFoundryAccess",
        alias = "has_foundry_access",
        alias = "foundry"
    )]
    has_foundry_access: Option<bool>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(Serialize)]
struct SessionRequest<'a> {
    refresh_token: &'a str,
}

#[derive(Deserialize)]
struct SessionRefreshResponse {
    #[serde(default)]
    entitlement_jwt: Option<String>,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    public_key_pem: Option<String>,
    #[serde(default)]
    org_slug: Option<String>,
    #[serde(default)]
    has_dev_seat: Option<bool>,
    #[serde(default)]
    has_foundry_access: Option<bool>,
}

#[derive(Clone)]
enum RefreshError {
    /// The portal ended the session. The message is shown to the user as is.
    SessionEnded(String),
    /// The portal could not be asked or did not give a usable answer. Holds a
    /// short cause; the stored session may still be good.
    Transient(String),
}

#[derive(Serialize)]
struct DownloadRequest<'a> {
    slug: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<&'a str>,
}

pub fn resolve_portal_url(
    cli_override: Option<&str>,
    stored: Option<&str>,
) -> Result<String, String> {
    let env_override = env::var("TURNQ_PORTAL_URL").ok();
    resolve_portal_url_inner(cli_override, env_override.as_deref(), stored)
}

fn resolve_portal_url_inner(
    cli_override: Option<&str>,
    env_override: Option<&str>,
    stored: Option<&str>,
) -> Result<String, String> {
    let raw = cli_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env_override.map(str::trim).filter(|s| !s.is_empty()))
        .or_else(|| stored.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or(DEFAULT_PORTAL_URL);

    let normalized = raw.trim_end_matches('/').to_owned();
    let rest = normalized
        .strip_prefix("https://")
        .or_else(|| normalized.strip_prefix("http://"))
        .ok_or_else(|| {
            format!("Invalid portal URL {raw:?}: expected an http:// or https:// URL.")
        })?;
    if rest.is_empty() || rest.starts_with('/') {
        return Err(format!("Invalid portal URL {raw:?}: missing host."));
    }
    Ok(normalized)
}

pub fn credentials_path() -> Result<PathBuf, String> {
    if let Ok(custom) = env::var("TURNQ_CREDENTIALS_PATH") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    Ok(home_dir()?.join(".turnq").join("credentials.json"))
}

pub fn default_adapters_dir() -> Result<PathBuf, String> {
    Ok(home_dir()?.join(".turnq").join("adapters"))
}

pub(crate) fn home_dir() -> Result<PathBuf, String> {
    if cfg!(windows) {
        env::var_os("USERPROFILE")
            .or_else(|| env::var_os("HOME"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                "Cannot determine home directory (USERPROFILE/HOME unset); set TURNQ_CREDENTIALS_PATH or pass --dir.".into()
            })
    } else {
        env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| {
                "Cannot determine home directory (HOME unset); set TURNQ_CREDENTIALS_PATH or pass --dir.".into()
            })
    }
}

pub fn decode_jwt_claims(jwt: &str) -> Result<JwtClaims, String> {
    let mut parts = jwt.split('.');
    let _header = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or("Invalid JWT: missing header segment.")?;
    let payload_b64 = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or("Invalid JWT: missing payload segment.")?;
    let _signature = parts
        .next()
        .ok_or("Invalid JWT: missing signature segment.")?;
    if parts.next().is_some() {
        return Err("Invalid JWT: expected 3 dot-separated segments.".into());
    }
    let decoded = URL_SAFE_NO_PAD
        .decode(payload_b64.trim_end_matches('='))
        .map_err(|e| format!("Invalid JWT payload base64url encoding: {e}."))?;
    serde_json::from_slice::<JwtClaims>(&decoded)
        .map_err(|e| format!("Invalid JWT payload JSON: {e}."))
}

pub fn parse_adapter_spec(spec: &str) -> Result<(String, Option<String>), String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("Specify an adapter slug, e.g. `turnq adapter pull mod-nextjs16-v2` or `mod-nextjs16-v2@2.0.0`.".into());
    }
    let (slug, version) = match trimmed.split_once('@') {
        Some((s, v)) => {
            if v.contains('@') {
                return Err(format!(
                    "Invalid adapter spec {spec:?}: use `<slug>` or `<slug>@<version>`."
                ));
            }
            (s.trim(), Some(v.trim()))
        }
        None => (trimmed, None),
    };
    validate_path_segment(slug, "adapter slug")?;
    if let Some(v) = version {
        validate_path_segment(v, "adapter version")?;
    }
    Ok((slug.to_owned(), version.map(str::to_owned)))
}

fn validate_path_segment(segment: &str, label: &str) -> Result<(), String> {
    if segment.is_empty()
        || segment == "."
        || segment == ".."
        || segment.contains("..")
        || segment.contains('/')
        || segment.contains('\\')
        || segment.chars().any(char::is_control)
    {
        return Err(format!("Invalid {label} {segment:?}."));
    }
    Ok(())
}

pub fn infer_extension_from_url(url: &str) -> String {
    let before_query = url
        .split(['?', '#'])
        .next()
        .unwrap_or(url)
        .trim_end_matches('/');
    let filename = before_query.rsplit('/').next().unwrap_or("");
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".tar.gz") {
        return "tar.gz".into();
    }
    if lower.ends_with(".tar.zst") {
        return "tar.zst".into();
    }
    if let Some((_, ext)) = filename.rsplit_once('.') {
        let clean = ext.to_ascii_lowercase();
        if !clean.is_empty()
            && clean.len() <= 16
            && clean.chars().all(|c| c.is_ascii_alphanumeric())
        {
            return clean;
        }
    }
    "gguf".into()
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn format_unix_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let time_of_day = secs % 86_400;
    let hour = time_of_day / 3_600;
    let minute = (time_of_day % 3_600) / 60;
    let second = time_of_day % 60;

    // Howard Hinnant's civil_from_days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn get_hostname() -> String {
    for key in ["HOSTNAME", "COMPUTERNAME"] {
        if let Ok(val) = env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    if let Ok(output) = Command::new("hostname")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if output.status.success() {
            let host = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            if !host.is_empty() {
                return host;
            }
        }
    }
    "unknown".into()
}

pub(crate) fn open_browser(url: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let status = Command::new("open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    #[cfg(target_os = "linux")]
    let status = Command::new("xdg-open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    // `cmd /c start` would cut the URL at its first `&`.
    #[cfg(target_os = "windows")]
    let status = Command::new("rundll32")
        .args(["url.dll,FileProtocolHandler", url])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let status: io::Result<std::process::Child> = Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "unsupported platform",
    ));

    status
        .map(|_| ())
        .map_err(|e| format!("Could not open browser automatically ({e})."))
}

pub(crate) fn no_browser_env() -> bool {
    matches!(
        env::var("TURNQ_NO_BROWSER").ok().as_deref().map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

pub fn save_credentials(path: &Path, creds: &Credentials) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("Invalid credentials path {}.", path.display()))?;
    #[cfg(unix)]
    let parent_existed = parent.exists();
    fs::create_dir_all(parent).map_err(|e| {
        format!(
            "Cannot create credentials directory {}: {e}.",
            parent.display()
        )
    })?;

    #[cfg(unix)]
    if !parent_existed && parent.file_name().and_then(|n| n.to_str()) == Some(".turnq") {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }

    let mut rand_bytes = [0u8; 8];
    let _ = getrandom::fill(&mut rand_bytes);
    let tmp_name = format!(
        ".credentials.{}.{:016x}.tmp",
        std::process::id(),
        u64::from_ne_bytes(rand_bytes)
    );
    let tmp_path = parent.join(tmp_name);

    let mut bytes = serde_json::to_vec_pretty(creds)
        .map_err(|e| format!("Cannot serialize credentials: {e}."))?;
    bytes.push(b'\n');

    let write_res: Result<(), String> = (|| {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .map_err(|e| format!("Cannot create temporary credentials file: {e}."))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("Cannot set 0600 permissions on credentials file: {e}."))?;
        }

        file.write_all(&bytes)
            .map_err(|e| format!("Cannot write credentials file: {e}."))?;
        file.flush()
            .map_err(|e| format!("Cannot flush credentials file: {e}."))?;
        let _ = file.sync_all();
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    crate::paths::replace_file(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("Cannot save credentials to {}: {e}.", path.display())
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

pub fn load_credentials(path: &Path) -> Result<Credentials, String> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Err("Not logged in. Run `turnq login` to authenticate with MoxxyLabs.".into());
        }
        Err(err) => {
            return Err(format!(
                "Cannot read credentials at {}: {err}.",
                path.display()
            ));
        }
    };
    serde_json::from_str::<Credentials>(&raw).map_err(|e| {
        format!(
            "Credentials file {} is corrupted ({e}). Run `turnq login` to re-authenticate.",
            path.display()
        )
    })
}

fn load_valid_credentials() -> Result<(PathBuf, Credentials, Option<JwtClaims>), String> {
    let path = credentials_path()?;
    let creds = load_credentials(&path)?;
    if creds.entitlement_jwt.trim().is_empty() {
        return Err(
            "Stored credentials are missing an entitlement token. Run `turnq login`.".into(),
        );
    }
    let claims = decode_jwt_claims(&creds.entitlement_jwt).ok();
    let exp = claims
        .as_ref()
        .and_then(|c| c.exp)
        .or(creds.expires_at_unix);
    if exp.is_some_and(|e| now_unix().saturating_add(REFRESH_WINDOW_SECS) >= e) {
        match refresh_session(&path, &creds) {
            Some(Ok((fresh, fresh_claims))) => return Ok((path, fresh, Some(fresh_claims))),
            Some(Err(RefreshError::SessionEnded(message))) => return Err(message),
            Some(Err(RefreshError::Transient(cause))) if exp.is_some_and(|e| now_unix() >= e) => {
                return Err(format!(
                    "Could not refresh your MoxxyLabs session: {cause}. Check your connection or run `turnq login`."
                ));
            }
            Some(Err(RefreshError::Transient(_))) | None => {}
        }
    }
    if exp.is_some_and(|e| now_unix() >= e) {
        return Err(
            "Your MoxxyLabs session has expired. Run `turnq login` to re-authenticate.".into(),
        );
    }
    Ok((path, creds, claims))
}

/// The portal that issued the stored refresh token, and the token. The token
/// is sent nowhere else: `TURNQ_PORTAL_URL` and `--portal` do not apply here.
fn session_endpoint(creds: &Credentials) -> Option<(String, &str)> {
    // Unit tests read the developer's own credentials file. They must not send
    // its token anywhere or rewrite it.
    if cfg!(test) {
        return None;
    }
    let refresh_token = creds
        .refresh_token
        .as_deref()
        .filter(|token| !token.trim().is_empty())?;
    if creds.portal_url.trim().is_empty() {
        return None;
    }
    let portal_url = resolve_portal_url_inner(None, None, Some(&creds.portal_url)).ok()?;
    Some((portal_url, refresh_token))
}

/// Trades the stored refresh token for a new entitlement JWT and saves it.
/// `None` when the credentials hold nothing to refresh with.
fn refresh_session(
    path: &Path,
    creds: &Credentials,
) -> Option<Result<(Credentials, JwtClaims), RefreshError>> {
    let (portal_url, refresh_token) = session_endpoint(creds)?;
    if let Some(recent) = recent_refresh_failure() {
        return Some(Err(recent));
    }
    let refreshed = request_refresh(&portal_url, refresh_token)
        .and_then(|issued| save_refreshed(path, creds, issued, &portal_url));
    if let Err(error) = &refreshed {
        if let Ok(mut last) = LAST_REFRESH_FAILURE.lock() {
            *last = Some((Instant::now(), error.clone()));
        }
    }
    Some(refreshed)
}

fn recent_refresh_failure() -> Option<RefreshError> {
    let last = LAST_REFRESH_FAILURE.lock().ok()?;
    let (at, error) = last.as_ref()?;
    (at.elapsed() < REFRESH_RETRY_AFTER).then(|| error.clone())
}

fn request_refresh(
    portal_url: &str,
    refresh_token: &str,
) -> Result<SessionRefreshResponse, RefreshError> {
    let no_client = |_| RefreshError::Transient("cannot start the HTTP client".into());
    block_on_session(async {
        let client = build_session_client(REFRESH_TIMEOUT).map_err(no_client)?;
        let resp = client
            .post(format!("{portal_url}/api/registry/session/refresh"))
            .json(&SessionRequest { refresh_token })
            .send()
            .await
            .map_err(|e| {
                RefreshError::Transient(if e.is_timeout() {
                    format!("{portal_url} did not answer in time")
                } else {
                    format!("cannot reach {portal_url}")
                })
            })?;
        let status = resp.status();
        let body = resp.text().await.map_err(|_| unreadable(portal_url))?;
        if status == StatusCode::OK {
            return serde_json::from_str(&body).map_err(|_| unreadable(portal_url));
        }
        let code = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|v| v.get("code").and_then(Value::as_str).map(str::to_owned));
        Err(match (status, code.as_deref()) {
            (StatusCode::UNAUTHORIZED, Some("INVALID_REFRESH_TOKEN")) => {
                RefreshError::SessionEnded(
                    "Your MoxxyLabs session is no longer valid. Run `turnq login` to re-authenticate."
                        .into(),
                )
            }
            (StatusCode::FORBIDDEN, Some("NO_ORG_MEMBERSHIP")) => {
                RefreshError::SessionEnded(
                    "Your MoxxyLabs session is no longer valid: your workspace membership is not active. Ask your admin, then run `turnq login`."
                        .into(),
                )
            }
            // A 401 or 403 without the portal's own code may come from a
            // firewall or proxy in front of it, so it does not end the session.
            _ => RefreshError::Transient(format!(
                "{portal_url} answered HTTP {}",
                status.as_u16()
            )),
        })
    })
    .map_err(no_client)?
}

fn unreadable(portal_url: &str) -> RefreshError {
    RefreshError::Transient(format!("{portal_url} sent an unreadable response"))
}

fn save_refreshed(
    path: &Path,
    creds: &Credentials,
    issued: SessionRefreshResponse,
    portal_url: &str,
) -> Result<(Credentials, JwtClaims), RefreshError> {
    let jwt = issued
        .entitlement_jwt
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| unreadable(portal_url))?;
    let claims = decode_jwt_claims(&jwt).map_err(|_| unreadable(portal_url))?;
    let saved_at = now_unix();
    let fresh = Credentials {
        entitlement_jwt: jwt,
        refresh_token: issued
            .refresh_token
            .filter(|token| !token.trim().is_empty())
            .or_else(|| creds.refresh_token.clone()),
        expires_in: issued.expires_in,
        expires_at_unix: claims
            .exp
            .or_else(|| issued.expires_in.map(|d| saved_at.saturating_add(d))),
        saved_at_unix: saved_at,
        kid: issued.kid.or_else(|| creds.kid.clone()),
        public_key_pem: issued
            .public_key_pem
            .or_else(|| creds.public_key_pem.clone()),
        org_slug: issued.org_slug.or_else(|| creds.org_slug.clone()),
        has_dev_seat: issued.has_dev_seat.unwrap_or(creds.has_dev_seat),
        has_foundry_access: issued
            .has_foundry_access
            .unwrap_or(creds.has_foundry_access),
        ..creds.clone()
    };
    save_credentials(path, &fresh).map_err(|e| {
        RefreshError::Transient(format!(
            "the new session could not be saved ({})",
            e.trim_end_matches('.')
        ))
    })?;
    Ok((fresh, claims))
}

fn build_runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Cannot start HTTP runtime: {e}."))
}

fn build_api_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .timeout(HTTP_API_TIMEOUT)
        .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("Cannot build HTTP client: {e}."))
}

fn build_download_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("Cannot build download HTTP client: {e}."))
}

// The refresh token travels in the request body, which a followed redirect
// would resend to another host.
fn build_session_client(timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT.min(timeout))
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(concat!("turnq/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("Cannot build HTTP client: {e}."))
}

/// Runs one session request and returns when its own timeout allows. Dropping
/// the runtime instead would also wait for a DNS lookup still in flight.
fn block_on_session<T>(request: impl std::future::Future<Output = T>) -> Result<T, String> {
    let rt = build_runtime()?;
    let answer = rt.block_on(request);
    rt.shutdown_background();
    Ok(answer)
}

fn poll_delay(interval_secs: u64) -> Duration {
    match interval_secs {
        0 => Duration::from_millis(25),
        1 => Duration::from_millis(150),
        secs => Duration::from_secs(secs.min(30)),
    }
}

async fn sleep_interruptible(
    duration: Duration,
    deadline: Instant,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let target = Instant::now() + duration;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Login cancelled.".into());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(
                "Device authorization timed out. Run `turnq login` to start a new session.".into(),
            );
        }
        if now >= target {
            return Ok(());
        }
        let remaining = target.saturating_duration_since(now);
        let slice = remaining.min(Duration::from_millis(100));
        tokio::time::sleep(slice).await;
    }
}

pub fn login(opts: &LoginOptions, cancel: &AtomicBool) -> Result<LoginResult, String> {
    let portal_url = resolve_portal_url(opts.portal_override.as_deref(), None)?;
    let creds_path = credentials_path()?;
    let rt = build_runtime()?;

    rt.block_on(async {
        let client = build_api_client()?;
        let start_url = format!("{portal_url}/api/auth/device/start");
        let start_req = DeviceStartRequest {
            client_name: CLIENT_NAME.into(),
            client_version: env!("CARGO_PKG_VERSION").into(),
            hostname: get_hostname(),
            os: env::consts::OS.into(),
        };

        let resp = client
            .post(&start_url)
            .json(&start_req)
            .send()
            .await
            .map_err(|e| format!("Failed to reach MoxxyLabs Portal at {start_url}: {e}."))?;

        let status = resp.status();
        let body_text = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading device/start response: {e}."))?;
        if !status.is_success() {
            return Err(format!(
                "Portal rejected device login start (HTTP {}): {}",
                status.as_u16(),
                extract_error_detail(&body_text)
            ));
        }

        let start: DeviceStartResponse = serde_json::from_str(&body_text)
            .map_err(|e| format!("Invalid JSON from {start_url}: {e}."))?;
        if start.device_code.trim().is_empty() || start.user_code.trim().is_empty() {
            return Err("Portal returned an incomplete device authorization response.".into());
        }

        let open_url = start
            .verification_uri_complete
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&start.verification_uri);

        if opts.json {
            eprintln!("Enter code {} at {}", start.user_code, open_url);
        } else {
            println!("Authenticate TurnQ with MoxxyLabs Control Plane");
            println!("  Verification URL: {}", open_url);
            println!("  One-time code:    {}", start.user_code);
            println!("Waiting for approval...");
            let _ = io::stdout().flush();
        }

        if !opts.no_open && !no_browser_env() {
            if let Err(err) = open_browser(open_url) {
                eprintln!("{err} Open the URL above manually.");
            }
        }

        let poll_url = format!("{portal_url}/api/auth/device/poll");
        let deadline = Instant::now() + Duration::from_secs(start.expires_in.max(1));
        let mut interval_secs = start.interval;

        loop {
            sleep_interruptible(poll_delay(interval_secs), deadline, cancel).await?;

            let poll_resp = client
                .post(&poll_url)
                .json(&DevicePollRequest {
                    device_code: &start.device_code,
                })
                .send()
                .await
                .map_err(|e| format!("Failed polling {poll_url}: {e}."))?;

            let http_status = poll_resp.status();
            let poll_text = poll_resp
                .text()
                .await
                .map_err(|e| format!("Failed reading device/poll response: {e}."))?;

            let parsed: Option<DevicePollResponse> = serde_json::from_str(&poll_text).ok();
            let status_tag = parsed
                .as_ref()
                .and_then(|p| p.status.as_deref())
                .unwrap_or("");

            if status_tag == "access_denied" || http_status == StatusCode::FORBIDDEN {
                return Err("Device authorization was denied.".into());
            }
            if status_tag == "expired_token" || http_status == StatusCode::GONE {
                return Err(
                    "Device authorization code expired. Run `turnq login` to start a new session."
                        .into(),
                );
            }
            if status_tag == "slow_down" {
                interval_secs = parsed
                    .as_ref()
                    .and_then(|p| p.interval)
                    .unwrap_or(interval_secs.saturating_add(5))
                    .max(interval_secs.saturating_add(1));
                continue;
            }
            if status_tag == "authorization_pending"
                || http_status == StatusCode::ACCEPTED
                || http_status.as_u16() == 428
            {
                if let Some(next_interval) = parsed.as_ref().and_then(|p| p.interval) {
                    interval_secs = next_interval;
                }
                continue;
            }
            if http_status == StatusCode::OK && status_tag == "approved" {
                let approved = parsed.expect("parsed poll response");
                let jwt = approved
                    .entitlement_jwt
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("Portal approved device login but omitted entitlement_jwt.")?;
                let claims = decode_jwt_claims(&jwt).ok();
                let saved_at = now_unix();
                let expires_at_unix = claims
                    .as_ref()
                    .and_then(|c| c.exp)
                    .or_else(|| approved.expires_in.map(|d| saved_at.saturating_add(d)));
                let org_slug = approved
                    .org_slug
                    .or_else(|| claims.as_ref().and_then(|c| c.org_slug.clone()));
                let has_dev_seat = approved
                    .has_dev_seat
                    .or_else(|| claims.as_ref().and_then(|c| c.has_dev_seat))
                    .unwrap_or(false);
                let has_foundry_access = approved
                    .has_foundry_access
                    .unwrap_or_else(|| claims.as_ref().is_some_and(JwtClaims::has_foundry_access));

                let creds = Credentials {
                    schema_version: 1,
                    portal_url: portal_url.clone(),
                    token_type: approved.token_type.unwrap_or_else(default_token_type),
                    entitlement_jwt: jwt,
                    refresh_token: approved.refresh_token,
                    expires_in: approved.expires_in,
                    expires_at_unix,
                    saved_at_unix: saved_at,
                    kid: approved.kid.clone(),
                    public_key_pem: approved.public_key_pem,
                    org_slug: org_slug.clone(),
                    has_dev_seat,
                    has_foundry_access,
                };
                save_credentials(&creds_path, &creds)?;

                return Ok(LoginResult {
                    status: "approved".into(),
                    portal_url,
                    credentials_path: creds_path.display().to_string(),
                    email: claims.as_ref().and_then(|c| c.email.clone()),
                    org_slug,
                    plan_tier: claims.as_ref().and_then(|c| c.plan_tier.clone()),
                    roles: claims
                        .as_ref()
                        .map(JwtClaims::effective_roles)
                        .unwrap_or_default(),
                    has_dev_seat,
                    has_foundry_access,
                    expires_at_unix,
                    expires_at: expires_at_unix.map(format_unix_utc),
                    kid: approved.kid,
                });
            }

            let detail = parsed
                .and_then(|p| p.message)
                .unwrap_or_else(|| extract_error_detail(&poll_text));
            return Err(format!(
                "Unexpected response from device/poll (HTTP {}): {detail}",
                http_status.as_u16()
            ));
        }
    })
}

pub fn logout() -> Result<LogoutResult, String> {
    let path = credentials_path()?;
    if let Ok(creds) = load_credentials(&path) {
        revoke_session(&creds);
    }
    let was_logged_in = match fs::remove_file(&path) {
        Ok(()) => true,
        Err(err) if err.kind() == io::ErrorKind::NotFound => false,
        Err(err) => {
            return Err(format!(
                "Cannot remove credentials file {}: {err}.",
                path.display()
            ));
        }
    };
    Ok(LogoutResult {
        logged_out: true,
        was_logged_in,
        credentials_path: path.display().to_string(),
    })
}

/// Asks the portal to revoke the stored refresh token. Every failure is
/// ignored: logout has to work offline.
fn revoke_session(creds: &Credentials) {
    let Some((portal_url, refresh_token)) = session_endpoint(creds) else {
        return;
    };
    let _ = block_on_session(async {
        let Ok(client) = build_session_client(LOGOUT_TIMEOUT) else {
            return;
        };
        let _ = client
            .post(format!("{portal_url}/api/registry/session/logout"))
            .json(&SessionRequest { refresh_token })
            .send()
            .await;
    });
}

pub fn whoami() -> Result<WhoamiResult, String> {
    let path = credentials_path()?;
    let mut creds = load_credentials(&path)?;
    let mut claims = decode_jwt_claims(&creds.entitlement_jwt)?;
    let stored_exp = claims.exp.or(creds.expires_at_unix);
    if stored_exp.is_some_and(|exp| now_unix() >= exp) {
        if let Some(Ok(refreshed)) = refresh_session(&path, &creds) {
            (creds, claims) = refreshed;
        }
    }
    let expires_at_unix = claims.exp.or(creds.expires_at_unix);
    let expired = expires_at_unix.is_some_and(|exp| now_unix() >= exp);
    let org_slug = claims.org_slug.clone().or(creds.org_slug.clone());
    let has_dev_seat = claims.has_dev_seat.unwrap_or(creds.has_dev_seat);
    let has_foundry_access = claims.has_foundry_access() || creds.has_foundry_access;

    Ok(WhoamiResult {
        authenticated: !expired,
        expired,
        portal_url: creds.portal_url,
        credentials_path: path.display().to_string(),
        email: claims.email.clone(),
        sub: claims.sub.clone(),
        org_slug,
        plan_tier: claims.plan_tier.clone(),
        roles: claims.effective_roles(),
        has_dev_seat,
        has_foundry_access,
        expires_at_unix,
        expires_at: expires_at_unix.map(format_unix_utc),
        kid: creds.kid,
    })
}

/// Verifies that the signed-in MoxxyLabs account holds a valid, non-expired session
/// with Foundry access enabled. Used to gate `turnq foundry install` and Foundry usage.
pub fn require_foundry_access() -> Result<WhoamiResult, String> {
    let (_path, creds, claims) = load_valid_credentials()?;
    let claims = claims.ok_or_else(|| {
        "Stored credentials do not contain a readable entitlement token. Run `turnq login`."
            .to_owned()
    })?;
    let has_foundry_access = claims.has_foundry_access() || creds.has_foundry_access;
    if !has_foundry_access {
        let who = claims
            .email
            .as_deref()
            .or(creds.org_slug.as_deref())
            .unwrap_or("current account");
        return Err(format!(
            "TurnQ Foundry is not enabled for {who}. Enable Foundry access on your MoxxyLabs account at {} and re-run `turnq login`.",
            creds.portal_url
        ));
    }
    let expires_at_unix = claims.exp.or(creds.expires_at_unix);
    Ok(WhoamiResult {
        authenticated: true,
        expired: false,
        portal_url: creds.portal_url,
        credentials_path: credentials_path()?.display().to_string(),
        email: claims.email.clone(),
        sub: claims.sub.clone(),
        org_slug: claims.org_slug.clone().or(creds.org_slug),
        plan_tier: claims.plan_tier.clone(),
        roles: claims.effective_roles(),
        has_dev_seat: claims.has_dev_seat.unwrap_or(creds.has_dev_seat),
        has_foundry_access: true,
        expires_at_unix,
        expires_at: expires_at_unix.map(format_unix_utc),
        kid: creds.kid,
    })
}

pub fn adapter_list(portal_override: Option<&str>) -> Result<CatalogResponse, String> {
    let (_path, creds, _claims) = load_valid_credentials()?;
    let portal_url = resolve_portal_url(portal_override, Some(&creds.portal_url))?;
    let rt = build_runtime()?;

    rt.block_on(async {
        let client = build_api_client()?;
        let url = format!("{portal_url}/api/registry/catalog");
        let resp = client
            .get(&url)
            .bearer_auth(&creds.entitlement_jwt)
            .send()
            .await
            .map_err(|e| format!("Failed to reach registry catalog at {url}: {e}."))?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading catalog response: {e}."))?;

        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            return Err(format!(
                "Registry authentication failed (HTTP {}). Run `turnq login` to authenticate.",
                status.as_u16()
            ));
        }
        if !status.is_success() {
            return Err(format!(
                "Registry catalog request failed (HTTP {}): {}",
                status.as_u16(),
                extract_error_detail(&body)
            ));
        }

        serde_json::from_str::<CatalogResponse>(&body)
            .map_err(|e| format!("Invalid JSON from {url}: {e}."))
    })
}

pub fn is_base_model_slug(slug: &str) -> bool {
    let lower = slug.trim().to_ascii_lowercase();
    lower.starts_with("kern-27b")
        || lower.starts_with("kern-14b")
        || lower.starts_with("kern-9b")
        || lower.starts_with("kern-qwen4")
        || lower.starts_with("qwen")
        || lower.starts_with("base-")
}

/// The release holding the second shard of a split base model. The engine
/// cannot load `kern-qwen4-iq4xs-core` without `kern-qwen4-iq4xs-engram`.
/// Only Qwen4 is split: a `kern-9b-*-core` release is one whole file.
pub fn shard_slug(slug: &str) -> Option<String> {
    let lower = slug.trim().to_ascii_lowercase();
    if !lower.starts_with("kern-qwen4") {
        return None;
    }
    let stem = lower.strip_suffix("-core")?;
    Some(format!("{stem}-engram"))
}

/// Unsloth Qwen4-35B-A3B quants up through UD-Q4_K_XL all share the exact same
/// 10.73 GiB IQ4_NL Engram shard 2, so the registry need not store duplicate copies.
/// Higher quants (UD-Q5_K_M = 14.31 GiB, UD-Q6_K/Q8_0 = 20.27 GiB) need their own shard.
pub(crate) fn shares_iq4nl_engram(core_slug: &str) -> bool {
    let lower = core_slug.trim().to_ascii_lowercase();
    let Some(quant) = lower
        .strip_prefix("kern-qwen4-")
        .and_then(|rest| rest.strip_suffix("-core"))
    else {
        return false;
    };
    matches!(
        quant,
        "iq1s"
            | "iq1m"
            | "iq2xxs"
            | "iq2xs"
            | "iq2s"
            | "iq2m"
            | "q2xl"
            | "iq3xxs"
            | "iq3s"
            | "q3xl"
            | "iq4xs"
            | "iq4nl"
            | "q4ks"
            | "q4km"
            | "q4xl"
    )
}

/// Resolve the matching Engram shard in a catalog, falling back to a shared
/// IQ4_NL Engram shard (`kern-qwen4-iq4nl-engram` or `kern-qwen4-iq4xs-engram`)
/// for Qwen4 quants that use the identical 10.73 GiB shard 2.
fn resolve_shard_release<'a>(
    core_slug: &str,
    releases: &'a [CatalogRelease],
) -> Option<&'a CatalogRelease> {
    let exact = shard_slug(core_slug)?;
    if let Some(rel) = releases
        .iter()
        .find(|r| r.slug.eq_ignore_ascii_case(&exact))
    {
        return Some(rel);
    }
    if shares_iq4nl_engram(core_slug) {
        for fallback in ["kern-qwen4-iq4nl-engram", "kern-qwen4-iq4xs-engram"] {
            if let Some(rel) = releases
                .iter()
                .find(|r| r.slug.eq_ignore_ascii_case(fallback))
            {
                return Some(rel);
            }
        }
    }
    None
}

pub fn is_shard_slug(slug: &str) -> bool {
    slug.trim().to_ascii_lowercase().ends_with("-engram")
}

/// A patch cartridge. Mounting one builds its own copy of the base model file.
pub fn is_cartridge_slug(slug: &str) -> bool {
    slug.to_ascii_lowercase().contains("-esft-")
}

fn load_cached_pull(
    manifest_path: &Path,
    expected_slug: &str,
    expected_ver: &str,
) -> Option<PullResult> {
    let raw = fs::read_to_string(manifest_path).ok()?;
    let doc: Value = serde_json::from_str(&raw).ok()?;
    let artifact_file = doc.get("artifact_file").and_then(Value::as_str)?;
    let artifact_path = manifest_path.parent()?.join(artifact_file);
    if !artifact_path.is_file() {
        return None;
    }
    let sha256 = doc.get("sha256").and_then(Value::as_str)?.to_owned();
    let bytes = doc.get("bytes").and_then(Value::as_u64).unwrap_or(0);
    let base_model = doc
        .get("signedManifest")
        .and_then(|m| m.get("payload"))
        .and_then(|p| p.get("base_model"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let provenance_id = doc
        .get("provenanceId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let downloaded_at = doc
        .get("downloaded_at")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    Some(PullResult {
        slug: expected_slug.to_owned(),
        version: expected_ver.to_owned(),
        base_model,
        artifact_path: artifact_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        sha256,
        bytes,
        provenance_id,
        downloaded_at,
        base_model_pull: None,
        base_model_note: None,
        shard_pull: None,
        recommended_pack_pulls: Vec::new(),
        recommended_adapter_pulls: Vec::new(),
        companion_notes: Vec::new(),
    })
}

pub(crate) fn host_ram() -> Option<u64> {
    crate::provider::daemon::model_memory_bytes().filter(|_| !cfg!(test))
}

fn resolve_base_model_release<'a>(
    requested_slug: &str,
    base_model: &str,
    releases: &'a [CatalogRelease],
) -> Option<&'a CatalogRelease> {
    if base_model.to_ascii_lowercase().contains("qwen4") {
        if is_base_model_slug(requested_slug) {
            return None;
        }
        return qwen4_core_for_hardware(
            releases,
            crate::provider::daemon::host_ram_bytes().filter(|_| !cfg!(test)),
            crate::gpu::primary_vram_bytes().filter(|_| !cfg!(test)),
        );
    }
    let prefer_q3 = !cfg!(test) && crate::provider::daemon::prefers_compact_q3();
    resolve_base_model_release_for_ram(requested_slug, base_model, releases, prefer_q3)
}

/// The largest published Qwen4 core that runs in this much memory. A release
/// without a size, or a host whose memory is unknown, takes the largest.
pub(crate) fn qwen4_core_for_ram(
    releases: &[CatalogRelease],
    ram_bytes: Option<u64>,
) -> Option<&CatalogRelease> {
    let ram_gib = ram_bytes.map_or(f64::INFINITY, |ram| {
        ram as f64 / crate::hardware::GIB as f64
    });
    let mut cores = qwen4_cores(releases);
    cores.sort_by(|a, b| b.size_mb.total_cmp(&a.size_mb));
    cores
        .into_iter()
        .find(|core| core.size_mb <= 0.0 || qwen4_memory_needed(core) <= ram_gib)
}

/// The best published Qwen4 core for this host. Prefers the hardware tier's
/// recommended UD3.5 core when published and within host memory (preventing
/// larger legacy cores from shadowing UD3.5 in a mixed catalog). On platforms
/// with TurnQ's built-in Strata engine (Windows/Linux x64), hybrid VRAM+CPU MoE
/// lets 6-16 GB cards run their recommended Qwen4 core directly; on llama.cpp,
/// falls back to the largest VRAM-resident core before shared GPU + RAM.
pub(crate) fn qwen4_core_for_hardware(
    releases: &[CatalogRelease],
    ram_bytes: Option<u64>,
    vram_bytes: Option<u64>,
) -> Option<&CatalogRelease> {
    qwen4_core_for_hardware_with_engine(
        releases,
        ram_bytes,
        vram_bytes,
        crate::embedded_engine::supported_on_this_platform(),
    )
}

pub(crate) fn qwen4_core_for_hardware_with_engine(
    releases: &[CatalogRelease],
    ram_bytes: Option<u64>,
    vram_bytes: Option<u64>,
    strata_supported: bool,
) -> Option<&CatalogRelease> {
    let cores = qwen4_cores(releases);
    let strata_hybrid = strata_supported && vram_bytes.is_some();
    let preferred_slug = crate::hardware::recommended_qwen4_slug_with_engine(
        ram_bytes,
        vram_bytes,
        strata_supported,
    );
    if let Some(preferred_slug) = preferred_slug {
        if strata_hybrid {
            if let Some(preferred) = cores
                .iter()
                .copied()
                .find(|core| core.slug.eq_ignore_ascii_case(preferred_slug))
            {
                return Some(preferred);
            }
        }
        let budget_bytes = match (ram_bytes, vram_bytes) {
            (Some(ram), Some(vram)) => crate::hardware::on_card_memory_bytes(ram, vram)
                .or_else(|| Some(crate::hardware::model_memory_bytes(ram, Some(vram)))),
            _ => ram_bytes,
        };
        let budget_gib =
            budget_bytes.map_or(f64::INFINITY, |b| b as f64 / crate::hardware::GIB as f64);
        if let Some(preferred) = cores.iter().copied().find(|core| {
            core.slug.eq_ignore_ascii_case(preferred_slug)
                && (core.size_mb <= 0.0 || qwen4_memory_needed(core) <= budget_gib)
        }) {
            return Some(preferred);
        }
    }
    if let (Some(ram), Some(vram)) = (ram_bytes, vram_bytes) {
        if !strata_hybrid {
            if let Some(on_card) = crate::hardware::on_card_memory_bytes(ram, vram) {
                if let Some(core) = qwen4_core_for_ram(releases, Some(on_card)) {
                    return Some(core);
                }
            }
        }
        return qwen4_core_for_ram(
            releases,
            Some(crate::hardware::model_memory_bytes(ram, Some(vram))),
        );
    }
    qwen4_core_for_ram(releases, ram_bytes)
}

/// All published VELM LoRA adapters targeting Qwen4, sorted by slug.
pub(crate) fn qwen4_adapters(releases: &[CatalogRelease]) -> Vec<&CatalogRelease> {
    let mut adapters: Vec<&CatalogRelease> = releases
        .iter()
        .filter(|r| {
            !is_base_model_slug(&r.slug)
                && !is_shard_slug(&r.slug)
                && !is_cartridge_slug(&r.slug)
                && (r.base_model.to_ascii_lowercase().contains("qwen4")
                    || r.slug.to_ascii_lowercase().contains("qwen4"))
        })
        .collect();
    adapters.sort_by(|a, b| a.slug.cmp(&b.slug));
    adapters
}

fn qwen4_cores(releases: &[CatalogRelease]) -> Vec<&CatalogRelease> {
    releases
        .iter()
        .filter(|r| {
            let slug = r.slug.to_ascii_lowercase();
            slug.starts_with("kern-qwen4") && slug.ends_with("-core")
        })
        .collect()
}

fn qwen4_memory_needed(core: &CatalogRelease) -> f64 {
    crate::hardware::qwen4_memory_needed_gib((core.size_mb * 1024.0 * 1024.0) as u64)
}

/// Why no Qwen4 core was chosen, when the published ones are all too large.
pub(crate) fn qwen4_memory_note(
    releases: &[CatalogRelease],
    ram_bytes: Option<u64>,
) -> Option<String> {
    let ram = ram_bytes?;
    let smallest = qwen4_cores(releases)
        .into_iter()
        .min_by(|a, b| a.size_mb.total_cmp(&b.size_mb))?;
    let fits = crate::hardware::recommend_for_ram(Some(ram)).spec;
    Some(format!(
        "Qwen4 does not fit in this machine's memory: {} needs about {:.0} GB and this machine has {} GB. The base model was not downloaded. `turnq install {fits}` sets up a model that fits.",
        smallest.slug,
        qwen4_memory_needed(smallest).ceil(),
        ram / crate::hardware::GIB
    ))
}

fn pull_shard(
    slug: &str,
    version: &str,
    opts: &PullOptions,
    cancel: &AtomicBool,
) -> Result<PullResult, String> {
    if !opts.json {
        eprintln!("Pulling the second shard {slug}@{version} ...");
    }
    adapter_pull_single(
        &PullOptions {
            spec: format!("{slug}@{version}"),
            portal_override: opts.portal_override.clone(),
            dir: opts.dir.clone(),
            pull_base: false,
            json: opts.json,
        },
        cancel,
    )
}

fn resolve_base_model_release_for_ram<'a>(
    requested_slug: &str,
    base_model: &str,
    releases: &'a [CatalogRelease],
    prefer_q3: bool,
) -> Option<&'a CatalogRelease> {
    if is_base_model_slug(requested_slug) {
        return None;
    }
    let bm_lower = base_model.trim().to_ascii_lowercase();
    if bm_lower.is_empty() {
        return None;
    }

    let wants_27b = bm_lower.contains("27b");
    let wants_14b = bm_lower.contains("14b");

    // 1. RAM-aware match for official KERN base models:
    //    <= 34 GB RAM (24-32 GB Macs, e.g. M1 Max 32 GB) prefers `kern-27b-q3` (~13.1 GB)
    //    >= 35 GB RAM prefers `kern-27b-v0.1` / Q4_K_M (~16.7 GB)
    if wants_27b {
        let candidates: Vec<&CatalogRelease> = releases
            .iter()
            .filter(|r| {
                !r.slug.eq_ignore_ascii_case(requested_slug)
                    && r.slug.to_ascii_lowercase().starts_with("kern-27b")
            })
            .collect();
        if prefer_q3 {
            if let Some(q3) = candidates
                .iter()
                .find(|r| r.slug.to_ascii_lowercase().contains("q3"))
            {
                return Some(*q3);
            }
        } else if let Some(q4) = candidates
            .iter()
            .find(|r| !r.slug.to_ascii_lowercase().contains("q3"))
        {
            return Some(*q4);
        }
        if let Some(first) = candidates.first() {
            return Some(*first);
        }
    }
    if wants_14b {
        if let Some(found) = releases.iter().find(|r| {
            !r.slug.eq_ignore_ascii_case(requested_slug)
                && r.slug.to_ascii_lowercase().starts_with("kern-14b")
        }) {
            return Some(found);
        }
    }
    if crate::hardware::ModelFamily::from_hint(&bm_lower, None)
        == crate::hardware::ModelFamily::Kern9B
    {
        if let Some(found) = releases.iter().find(|r| {
            !r.slug.eq_ignore_ascii_case(requested_slug)
                && r.slug.to_ascii_lowercase().starts_with("kern-9b")
        }) {
            return Some(found);
        }
    }

    // 2. Fallback: any base-model slug matching the normalized base_model token
    let bm_norm: String = bm_lower
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    releases.iter().find(|r| {
        !r.slug.eq_ignore_ascii_case(requested_slug)
            && is_base_model_slug(&r.slug)
            && (r.slug.to_ascii_lowercase().contains(&bm_norm)
                || bm_norm.contains(&r.slug.to_ascii_lowercase()))
    })
}

pub fn adapter_pull(opts: &PullOptions, cancel: &AtomicBool) -> Result<PullResult, String> {
    let mut primary = adapter_pull_single(opts, cancel)?;

    if let Some(shard) = shard_slug(&primary.slug) {
        let pulled = match pull_shard(&shard, &primary.version, opts, cancel) {
            Ok(pulled) => pulled,
            Err(primary_err) => {
                let fallback_rel = shares_iq4nl_engram(&primary.slug)
                    .then(|| adapter_list(opts.portal_override.as_deref()).ok())
                    .flatten()
                    .and_then(|cat| {
                        resolve_shard_release(&primary.slug, &cat.releases)
                            .filter(|rel| !rel.slug.eq_ignore_ascii_case(&shard))
                            .map(|rel| (rel.slug.clone(), rel.version.clone()))
                    });
                match fallback_rel {
                    Some((fb_slug, fb_ver)) => {
                        pull_shard(&fb_slug, &fb_ver, opts, cancel).map_err(|err| {
                            format!(
                                "{}@{} cannot run without its second shard {shard} (or shared {fb_slug}): {err}",
                                primary.slug, primary.version
                            )
                        })?
                    }
                    None => {
                        return Err(format!(
                            "{}@{} cannot run without its second shard {shard}: {primary_err}",
                            primary.slug, primary.version
                        ));
                    }
                }
            }
        };
        primary.shard_pull = Some(Box::new(pulled));
        pull_recommended_companions(&mut primary, opts, None, cancel);
        return Ok(primary);
    }

    if is_base_model_slug(&primary.slug) {
        pull_recommended_companions(&mut primary, opts, None, cancel);
        return Ok(primary);
    }

    if !opts.pull_base || primary.base_model.trim().is_empty() {
        pull_adapter_packs(&mut primary, opts, None, cancel);
        return Ok(primary);
    }

    let out_dir = match &opts.dir {
        Some(dir) => dir.clone(),
        None => default_adapters_dir()?,
    };

    match adapter_list(opts.portal_override.as_deref()) {
        Ok(catalog) => {
            pull_adapter_packs(&mut primary, opts, Some(&catalog.releases), cancel);
            if let Some(base_rel) =
                resolve_base_model_release(&primary.slug, &primary.base_model, &catalog.releases)
            {
                let base_manifest = out_dir
                    .join(&base_rel.slug)
                    .join(&base_rel.version)
                    .join("manifest.json");
                if let Some(cached_base) =
                    load_cached_pull(&base_manifest, &base_rel.slug, &base_rel.version)
                {
                    primary.base_model_pull = Some(Box::new(cached_base));
                    primary.base_model_note = Some(format!(
                        "Base model {}@{} already cached locally ({})",
                        base_rel.slug,
                        base_rel.version,
                        base_manifest.parent().unwrap_or(&out_dir).display()
                    ));
                } else {
                    if !opts.json {
                        eprintln!(
                            "Auto-pulling required base model {}@{} ({:.1} MB) ...",
                            base_rel.slug, base_rel.version, base_rel.size_mb
                        );
                    }
                    let base_opts = PullOptions {
                        spec: format!("{}@{}", base_rel.slug, base_rel.version),
                        portal_override: opts.portal_override.clone(),
                        dir: opts.dir.clone(),
                        pull_base: false,
                        json: opts.json,
                    };
                    match adapter_pull_single(&base_opts, cancel) {
                        Ok(base_res) => {
                            primary.base_model_pull = Some(Box::new(base_res));
                        }
                        Err(err) => {
                            primary.base_model_note = Some(format!(
                                "Base model {}@{} could not be auto-pulled ({err}). Run `turnq install kern@27B` or pull it manually later.",
                                base_rel.slug, base_rel.version
                            ));
                        }
                    }
                }
                if let (Some(exact_shard), Some(mut base)) =
                    (shard_slug(&base_rel.slug), primary.base_model_pull.take())
                {
                    let (target_slug, target_ver) =
                        match resolve_shard_release(&base_rel.slug, &catalog.releases) {
                            Some(rel) => (rel.slug.clone(), rel.version.clone()),
                            None => (exact_shard.clone(), base.version.clone()),
                        };
                    match pull_shard(&target_slug, &target_ver, opts, cancel) {
                        Ok(pulled) => {
                            base.shard_pull = Some(Box::new(pulled));
                            primary.base_model_pull = Some(base);
                        }
                        Err(err) => {
                            primary.base_model_note = Some(format!(
                                "Base model {}@{} cannot run without its second shard {target_slug} ({err}). Run `turnq pull {}` to try again.",
                                base.slug, base.version, base.slug
                            ));
                        }
                    }
                }
                if let Some(mut base) = primary.base_model_pull.take() {
                    pull_recommended_companions(&mut base, opts, Some(&catalog.releases), cancel);
                    primary.base_model_pull = Some(base);
                }
            } else {
                let qwen4 = primary.base_model.to_ascii_lowercase().contains("qwen4");
                let too_large = qwen4
                    .then(|| qwen4_memory_note(&catalog.releases, host_ram()))
                    .flatten();
                primary.base_model_note = Some(too_large.unwrap_or_else(|| format!(
                    "No matching base model release for '{}' found in registry catalog. Run `turnq install kern@27B` if you don't have it locally.",
                    primary.base_model
                )));
            }
        }
        Err(err) => {
            pull_adapter_packs(&mut primary, opts, Some(&[]), cancel);
            primary.base_model_note = Some(format!("Skipped base model lookup ({err})."));
        }
    }

    Ok(primary)
}

fn adapter_pull_single(opts: &PullOptions, cancel: &AtomicBool) -> Result<PullResult, String> {
    let (req_slug, req_version) = parse_adapter_spec(&opts.spec)?;
    let (_path, creds, _claims) = load_valid_credentials()?;
    let portal_url = resolve_portal_url(opts.portal_override.as_deref(), Some(&creds.portal_url))?;
    let out_dir = match &opts.dir {
        Some(dir) => dir.clone(),
        None => default_adapters_dir()?,
    };
    let rt = build_runtime()?;

    rt.block_on(async {
        let api_client = build_api_client()?;
        let url = format!("{portal_url}/api/registry/download");
        let resp = api_client
            .post(&url)
            .bearer_auth(&creds.entitlement_jwt)
            .json(&DownloadRequest {
                slug: &req_slug,
                version: req_version.as_deref(),
            })
            .send()
            .await
            .map_err(|e| format!("Failed requesting adapter download from {url}: {e}."))?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading download response: {e}."))?;

        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            return Err(format!(
                "Registry download unauthorized (HTTP {}). Run `turnq login` or check your seat entitlement.",
                status.as_u16()
            ));
        }
        if status == StatusCode::NOT_FOUND {
            return Err(format!(
                "Adapter {:?} was not found in the VELM registry.",
                opts.spec
            ));
        }
        if !status.is_success() {
            return Err(format!(
                "Registry download request failed (HTTP {}): {}",
                status.as_u16(),
                extract_error_detail(&body)
            ));
        }

        let raw_json: Value = serde_json::from_str(&body)
            .map_err(|e| format!("Invalid JSON from {url}: {e}."))?;
        let download_url = raw_json
            .get("downloadUrl")
            .or_else(|| raw_json.get("download_url"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Registry response is missing downloadUrl.")?
            .to_owned();
        let provenance_id = raw_json
            .get("provenanceId")
            .or_else(|| raw_json.get("provenance_id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let public_key_pem = raw_json
            .get("publicKeyPem")
            .or_else(|| raw_json.get("public_key_pem"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let signed_manifest_raw = raw_json
            .get("signedManifest")
            .or_else(|| raw_json.get("signed_manifest"))
            .cloned()
            .ok_or("Registry response is missing signedManifest.")?;
        let signed_manifest: SignedManifest = serde_json::from_value(signed_manifest_raw.clone())
            .map_err(|e| format!("Invalid signedManifest in registry response: {e}."))?;

        let resolved_slug = if signed_manifest.payload.slug.trim().is_empty() {
            req_slug.clone()
        } else {
            signed_manifest.payload.slug.trim().to_owned()
        };
        let resolved_version = signed_manifest.payload.version.trim().to_owned();
        validate_path_segment(&resolved_slug, "manifest slug")?;
        validate_path_segment(&resolved_version, "manifest version")?;

        let expected_sha256 = signed_manifest.payload.sha256.trim().to_owned();
        if expected_sha256.is_empty() {
            return Err("Signed manifest is missing payload.sha256.".into());
        }

        let ext = infer_extension_from_url(&download_url);
        let final_filename = format!("adapter.{ext}");
        let target_dir = out_dir.join(&resolved_slug).join(&resolved_version);
        fs::create_dir_all(&target_dir).map_err(|e| {
            format!(
                "Cannot create adapter directory {}: {e}.",
                target_dir.display()
            )
        })?;

        let part_path = target_dir.join(format!("{final_filename}.part"));
        let final_path = target_dir.join(&final_filename);
        let manifest_path = target_dir.join("manifest.json");

        // Instant cache hit when the exact verified SHA-256 is already on disk
        if let Some(cached) = load_cached_pull(&manifest_path, &resolved_slug, &resolved_version) {
            if cached.sha256.eq_ignore_ascii_case(&expected_sha256) && final_path.is_file() {
                if !opts.json {
                    eprintln!(
                        "Using cached verified artifact {}@{} ({}).",
                        resolved_slug,
                        resolved_version,
                        final_path.display()
                    );
                }
                return Ok(cached);
            }
        }

        let initial_url = download_url.clone();
        let refresh_api = api_client.clone();
        let refresh_endpoint = url.clone();
        let refresh_jwt = creds.entitlement_jwt.clone();
        let refresh_slug = resolved_slug.clone();
        let refresh_version = resolved_version.clone();
        let label = format!("{resolved_slug}@{resolved_version}");

        let (actual_sha256, total_bytes, _part_lock) = crate::download::stream_resumable(
            move |refresh| {
                let initial = initial_url.clone();
                let api = refresh_api.clone();
                let endpoint = refresh_endpoint.clone();
                let jwt = refresh_jwt.clone();
                let slug = refresh_slug.clone();
                let ver = refresh_version.clone();
                async move {
                    if !refresh {
                        return Ok(initial);
                    }
                    let resp = api
                        .post(&endpoint)
                        .bearer_auth(&jwt)
                        .json(&DownloadRequest {
                            slug: &slug,
                            version: Some(ver.as_str()),
                        })
                        .send()
                        .await
                        .map_err(|e| format!("Failed refreshing download URL: {e}."))?;
                    if !resp.status().is_success() {
                        return Err(format!(
                            "Could not refresh download URL (HTTP {}).",
                            resp.status().as_u16()
                        ));
                    }
                    let json: Value = resp
                        .json()
                        .await
                        .map_err(|e| format!("Invalid refresh JSON: {e}."))?;
                    json.get("downloadUrl")
                        .or_else(|| json.get("download_url"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .ok_or_else(|| "Refresh response missing downloadUrl.".to_owned())
                }
            },
            &part_path,
            None,
            &label,
            !opts.json,
            cancel,
        )
        .await?;

        if !actual_sha256.eq_ignore_ascii_case(&expected_sha256) {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "SHA-256 verification failed for {resolved_slug}@{resolved_version}: expected {expected_sha256}, got {actual_sha256}. Partial download deleted."
            ));
        }

        let downloaded_at = format_unix_utc(now_unix());
        let effective_provenance = if provenance_id.is_empty() {
            signed_manifest.payload.provenance_id.clone()
        } else {
            provenance_id
        };

        let manifest_doc = serde_json::json!({
            "signedManifest": signed_manifest_raw,
            "provenanceId": effective_provenance,
            "publicKeyPem": public_key_pem,
            "downloaded_at": downloaded_at,
            "sha256": actual_sha256,
            "artifact_file": final_filename,
            "bytes": total_bytes,
        });
        let mut manifest_bytes = serde_json::to_vec_pretty(&manifest_doc)
            .map_err(|e| format!("Cannot serialize manifest.json: {e}."))?;
        manifest_bytes.push(b'\n');

        let manifest_tmp = target_dir.join("manifest.json.tmp");
        if let Err(e) = fs::write(&manifest_tmp, &manifest_bytes) {
            let _ = fs::remove_file(&part_path);
            let _ = fs::remove_file(&manifest_tmp);
            return Err(format!("Cannot write {}: {e}.", manifest_tmp.display()));
        }
        if let Err(e) = crate::paths::replace_file(&manifest_tmp, &manifest_path) {
            let _ = fs::remove_file(&part_path);
            let _ = fs::remove_file(&manifest_tmp);
            return Err(format!("Cannot save {}: {e}.", manifest_path.display()));
        }

        if let Err(e) = crate::paths::replace_file(&part_path, &final_path) {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "Cannot move verified adapter to {}: {e}.",
                final_path.display()
            ));
        }
        crate::provider::record_verified_artifact(&final_path, &actual_sha256);

        Ok(PullResult {
            slug: resolved_slug,
            version: resolved_version,
            base_model: signed_manifest.payload.base_model,
            artifact_path: final_path.display().to_string(),
            manifest_path: manifest_path.display().to_string(),
            sha256: actual_sha256,
            bytes: total_bytes,
            provenance_id: effective_provenance,
            downloaded_at,
            base_model_pull: None,
            base_model_note: None,
            shard_pull: None,
            recommended_pack_pulls: Vec::new(),
            recommended_adapter_pulls: Vec::new(),
            companion_notes: Vec::new(),
        })
    })
}

fn read_manifest_recommendations(manifest_path: &Path) -> (Vec<String>, Vec<String>) {
    let Ok(raw) = fs::read_to_string(manifest_path) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(doc) = serde_json::from_str::<Value>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let Some(sm_raw) = doc.get("signedManifest") else {
        return (Vec::new(), Vec::new());
    };
    let Ok(sm) = serde_json::from_value::<SignedManifest>(sm_raw.clone()) else {
        return (Vec::new(), Vec::new());
    };
    (
        sm.payload.recommended_packs,
        sm.payload.recommended_adapters,
    )
}

fn resolve_model_recommendations(
    slug: &str,
    version: &str,
    manifest_path: &Path,
    catalog_releases: Option<&[CatalogRelease]>,
) -> (Vec<String>, Vec<String>) {
    let (mut packs, mut adapters) = read_manifest_recommendations(manifest_path);
    if packs.is_empty() && adapters.is_empty() {
        if let Some(releases) = catalog_releases {
            if let Some(rel) = releases
                .iter()
                .find(|r| r.slug.eq_ignore_ascii_case(slug) && r.version == version)
                .or_else(|| releases.iter().find(|r| r.slug.eq_ignore_ascii_case(slug)))
            {
                packs = rel.recommended_packs.clone();
                adapters = rel.recommended_adapters.clone();
            }
        }
    }
    let dedup = |items: Vec<String>| -> Vec<String> {
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for item in items {
            let trimmed = item.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_ascii_lowercase()) {
                out.push(trimmed.to_owned());
            }
        }
        out
    };
    (dedup(packs), dedup(adapters))
}

fn pull_recommended_companions(
    model: &mut PullResult,
    opts: &PullOptions,
    catalog_hint: Option<&[CatalogRelease]>,
    cancel: &AtomicBool,
) {
    if is_shard_slug(&model.slug) {
        return;
    }
    let (rec_packs, rec_adapters) = companion_specs(model, opts, catalog_hint);
    if rec_packs.is_empty() && rec_adapters.is_empty() {
        return;
    }
    pull_recommended_packs(model, rec_packs, opts, cancel);

    let out_dir = match &opts.dir {
        Some(dir) => Some(dir.clone()),
        None => default_adapters_dir().ok(),
    };
    for adapter_spec in rec_adapters {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if let (Some(dir), Ok((a_slug, Some(a_ver)))) =
            (out_dir.as_ref(), parse_adapter_spec(&adapter_spec))
        {
            let cached_manifest = dir.join(&a_slug).join(&a_ver).join("manifest.json");
            if let Some(mut cached) = load_cached_pull(&cached_manifest, &a_slug, &a_ver) {
                pull_adapter_packs(&mut cached, opts, catalog_hint, cancel);
                model.recommended_adapter_pulls.push(cached);
                continue;
            }
        }
        let a_opts = PullOptions {
            spec: adapter_spec.clone(),
            portal_override: opts.portal_override.clone(),
            dir: opts.dir.clone(),
            pull_base: false,
            json: opts.json,
        };
        match adapter_pull_single(&a_opts, cancel) {
            Ok(mut pulled) => {
                pull_adapter_packs(&mut pulled, opts, catalog_hint, cancel);
                model.recommended_adapter_pulls.push(pulled);
            }
            Err(err) => model.companion_notes.push(format!(
                "Recommended adapter '{adapter_spec}' skipped ({err}); retry later with `turnq pull {adapter_spec}`."
            )),
        }
    }
}

/// The doc packs and adapters a pulled release recommends, from its manifest
/// or else from the catalog.
fn companion_specs(
    release: &PullResult,
    opts: &PullOptions,
    catalog_hint: Option<&[CatalogRelease]>,
) -> (Vec<String>, Vec<String>) {
    let manifest_p = Path::new(&release.manifest_path);
    let found =
        resolve_model_recommendations(&release.slug, &release.version, manifest_p, catalog_hint);
    if found.0.is_empty() && found.1.is_empty() && catalog_hint.is_none() {
        if let Ok(cat) = adapter_list(opts.portal_override.as_deref()) {
            return resolve_model_recommendations(
                &release.slug,
                &release.version,
                manifest_p,
                Some(&cat.releases),
            );
        }
    }
    found
}

fn pull_recommended_packs(
    release: &mut PullResult,
    rec_packs: Vec<String>,
    opts: &PullOptions,
    cancel: &AtomicBool,
) {
    for pack_spec in rec_packs {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let p_opts = PackPullOptions {
            spec: pack_spec.clone(),
            portal_override: opts.portal_override.clone(),
            with_lora: false,
            json: opts.json,
        };
        match pack_pull(&p_opts, cancel) {
            Ok(pulled) => release.recommended_pack_pulls.push(pulled),
            Err(err) => release.companion_notes.push(format!(
                "Recommended doc pack '{pack_spec}' skipped ({err}); retry later with `turnq pack pull {pack_spec}`."
            )),
        }
    }
}

/// Pulls the doc packs an adapter release recommends. A knowledge cartridge is
/// certified together with the packs of its domain, and those packs decide
/// which workspaces it is mounted in.
fn pull_adapter_packs(
    adapter: &mut PullResult,
    opts: &PullOptions,
    catalog_hint: Option<&[CatalogRelease]>,
    cancel: &AtomicBool,
) {
    if is_base_model_slug(&adapter.slug) || is_shard_slug(&adapter.slug) {
        return;
    }
    let (rec_packs, _) = companion_specs(adapter, opts, catalog_hint);
    pull_recommended_packs(adapter, rec_packs, opts, cancel);
}

#[derive(Clone, Debug, Serialize)]
pub struct VerifiedSignature {
    pub kid: String,
    pub key_fingerprint_sha256: String,
}

#[derive(Clone, Debug)]
pub struct PackPullOptions {
    pub spec: String,
    pub portal_override: Option<String>,
    pub with_lora: bool,
    pub json: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PackPullResult {
    pub slug: String,
    pub pack_name: String,
    pub version: String,
    pub ecosystem: String,
    pub cards_count: usize,
    pub pack_path: String,
    pub sig_path: String,
    pub sha256: String,
    pub bytes: u64,
    pub verified_ed25519: bool,
    pub kid: String,
    pub key_fingerprint_sha256: String,
    pub provenance_id: String,
    pub downloaded_at: String,
    pub cached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_lora: Option<crate::foundry_packs::RecommendedLora>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_pull: Option<Box<PullResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_note: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PackSyncResult {
    pub workspace: String,
    pub detected_deps_count: usize,
    pub matched_slugs: Vec<String>,
    pub pulled: Vec<PackPullResult>,
    pub errors: Vec<String>,
}

/// ASN.1 DER SubjectPublicKeyInfo prefix for a 32-byte Ed25519 public key (RFC 8410).
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];

/// Produces deterministic sorted-key compact UTF-8 JSON bytes matching
/// `moxxy.release.signature.v1` (`json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`).
pub fn canonical_json_bytes(value: &Value) -> Result<Vec<u8>, String> {
    let sorted = sort_json_value(value);
    serde_json::to_vec(&sorted).map_err(|e| format!("Failed canonicalizing manifest JSON: {e}."))
}

fn sort_json_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                out.insert(k.clone(), sort_json_value(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

fn decode_b64_flexible(raw: &str) -> Result<Vec<u8>, String> {
    let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    STANDARD
        .decode(&compact)
        .or_else(|_| STANDARD_NO_PAD.decode(&compact))
        .or_else(|_| URL_SAFE.decode(&compact))
        .or_else(|_| URL_SAFE_NO_PAD.decode(&compact))
        .map_err(|e| format!("Invalid base64 encoding: {e}."))
}

/// Parses an Ed25519 public key from SPKI PEM (`-----BEGIN PUBLIC KEY-----`)
/// or raw 32-byte base64.
pub fn parse_ed25519_public_key(pem_or_b64: &str) -> Result<VerifyingKey, String> {
    let trimmed = pem_or_b64.trim();
    if trimmed.is_empty() {
        return Err("Missing registry Ed25519 public key (publicKeyPem).".into());
    }
    let b64_body: String = if trimmed.contains("-----BEGIN") {
        trimmed
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .map(str::trim)
            .collect()
    } else {
        trimmed.to_owned()
    };
    let der = decode_b64_flexible(&b64_body)
        .map_err(|e| format!("Cannot decode Ed25519 public key: {e}"))?;
    let raw_key: [u8; 32] = if der.len() == 44 && der[..12] == ED25519_SPKI_PREFIX {
        der[12..44]
            .try_into()
            .map_err(|_| "Invalid Ed25519 SPKI key length.".to_owned())?
    } else if der.len() == 32 {
        der.as_slice()
            .try_into()
            .map_err(|_| "Invalid raw Ed25519 key length.".to_owned())?
    } else {
        return Err(format!(
            "Unsupported Ed25519 public key format ({} DER bytes; expected 44-byte SPKI or 32-byte raw key).",
            der.len()
        ));
    };
    VerifyingKey::from_bytes(&raw_key).map_err(|e| format!("Invalid Ed25519 verifying key: {e}."))
}

/// Verifies a `moxxy.release.signature.v1` Ed25519 signature over canonical
/// sorted-key JSON bytes of `signedManifest.payload`.
pub fn verify_ed25519_signed_manifest(
    signed_manifest_raw: &Value,
    public_key_pem: &str,
) -> Result<VerifiedSignature, String> {
    let payload = signed_manifest_raw
        .get("payload")
        .or_else(|| signed_manifest_raw.get("manifest"))
        .ok_or("Signed manifest is missing `payload`.")?;
    let sig_b64 = signed_manifest_raw
        .get("signature_b64")
        .or_else(|| signed_manifest_raw.get("signatureB64"))
        .or_else(|| signed_manifest_raw.get("signature"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("Signed manifest is missing `signature_b64`.")?;
    let kid = signed_manifest_raw
        .get("kid")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();

    let verifying_key = parse_ed25519_public_key(public_key_pem)?;
    let sig_bytes = decode_b64_flexible(sig_b64)
        .map_err(|e| format!("Cannot decode Ed25519 signature_b64: {e}"))?;
    let sig_arr: [u8; 64] = sig_bytes.as_slice().try_into().map_err(|_| {
        format!(
            "Invalid Ed25519 signature length: got {} bytes, expected 64.",
            sig_bytes.len()
        )
    })?;
    let signature = Signature::from_bytes(&sig_arr);
    let canonical = canonical_json_bytes(payload)?;

    verifying_key.verify_strict(&canonical, &signature).map_err(|_| {
        "Ed25519 signature verification failed for signedManifest: payload may have been tampered with or signed by an untrusted key.".to_owned()
    })?;

    let mut fp_hasher = Sha256::new();
    fp_hasher.update(verifying_key.as_bytes());
    let key_fingerprint_sha256 = crate::hex::encode(&fp_hasher.finalize());
    Ok(VerifiedSignature {
        kid,
        key_fingerprint_sha256,
    })
}

/// Lists Foundry Doc Packs published in the MoxxyLabs registry catalog.
pub fn pack_list(portal_override: Option<&str>) -> Result<Vec<CatalogRelease>, String> {
    let catalog = adapter_list(portal_override)?;
    Ok(catalog
        .releases
        .into_iter()
        .filter(CatalogRelease::is_doc_pack)
        .collect())
}

/// Downloads, cryptographically verifies (Ed25519 + SHA-256), validates as a
/// `DocPack`, and installs a signed Foundry Doc Pack into `~/.turnq/foundry/packs/`.
pub fn pack_pull(opts: &PackPullOptions, cancel: &AtomicBool) -> Result<PackPullResult, String> {
    let (req_slug, req_version) = parse_adapter_spec(&opts.spec)?;
    let (_path, creds, _claims) = load_valid_credentials()?;
    let portal_url = resolve_portal_url(opts.portal_override.as_deref(), Some(&creds.portal_url))?;
    let packs_dir = crate::foundry_packs::packs_dir()
        .ok_or("Cannot determine Foundry packs directory (~/.turnq/foundry/packs).")?;
    fs::create_dir_all(&packs_dir).map_err(|e| {
        format!(
            "Cannot create Foundry packs directory {}: {e}.",
            packs_dir.display()
        )
    })?;

    let rt = build_runtime()?;
    let mut res = rt.block_on(async {
        let api_client = build_api_client()?;
        let url = format!("{portal_url}/api/registry/download");
        let resp = api_client
            .post(&url)
            .bearer_auth(&creds.entitlement_jwt)
            .json(&DownloadRequest {
                slug: &req_slug,
                version: req_version.as_deref(),
            })
            .send()
            .await
            .map_err(|e| format!("Failed requesting pack download from {url}: {e}."))?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading pack download response: {e}."))?;

        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            return Err(format!(
                "Registry pack download unauthorized (HTTP {}). Run `turnq login` or check your seat entitlement.",
                status.as_u16()
            ));
        }
        if status == StatusCode::NOT_FOUND {
            return Err(format!(
                "Foundry pack {:?} was not found in the registry.",
                opts.spec
            ));
        }
        if !status.is_success() {
            return Err(format!(
                "Registry pack download failed (HTTP {}): {}",
                status.as_u16(),
                extract_error_detail(&body)
            ));
        }

        let raw_json: Value = serde_json::from_str(&body)
            .map_err(|e| format!("Invalid JSON from {url}: {e}."))?;
        let download_url = raw_json
            .get("downloadUrl")
            .or_else(|| raw_json.get("download_url"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Registry response is missing downloadUrl.")?
            .to_owned();
        let provenance_id = raw_json
            .get("provenanceId")
            .or_else(|| raw_json.get("provenance_id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let env_pub_key = env::var("TURNQ_REGISTRY_PUBLIC_KEY_PEM").ok();
        let public_key_pem = raw_json
            .get("publicKeyPem")
            .or_else(|| raw_json.get("public_key_pem"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                creds
                    .public_key_pem
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .or_else(|| {
                env_pub_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .ok_or("Registry response is missing publicKeyPem for Ed25519 signature verification.")?;
        let signed_manifest_raw = raw_json
            .get("signedManifest")
            .or_else(|| raw_json.get("signed_manifest"))
            .cloned()
            .ok_or("Registry response is missing signedManifest.")?;

        // Cryptographically verify the Ed25519 manifest signature BEFORE trusting
        // any field or downloading the artifact.
        let verified_sig = verify_ed25519_signed_manifest(&signed_manifest_raw, &public_key_pem)?;

        let signed_manifest: SignedManifest = serde_json::from_value(signed_manifest_raw.clone())
            .map_err(|e| format!("Invalid signedManifest in registry response: {e}."))?;
        let resolved_slug = if signed_manifest.payload.slug.trim().is_empty() {
            req_slug.clone()
        } else {
            signed_manifest.payload.slug.trim().to_owned()
        };
        let resolved_version = signed_manifest.payload.version.trim().to_owned();
        validate_path_segment(&resolved_slug, "manifest slug")?;
        validate_path_segment(&resolved_version, "manifest version")?;
        let expected_sha256 = signed_manifest.payload.sha256.trim().to_owned();
        if expected_sha256.is_empty() {
            return Err("Signed manifest is missing payload.sha256.".into());
        }

        let local_slug = resolved_slug
            .strip_prefix("pack-")
            .or_else(|| resolved_slug.strip_prefix("docpack-"))
            .unwrap_or(&resolved_slug);
        let local_name = crate::foundry::normalize_index_name(local_slug)?;
        let pack_path = packs_dir.join(format!("{local_name}.json"));
        let sig_path = packs_dir.join(format!("{local_name}.sig.json"));

        // Cache hit: exact SHA-256 already installed and valid on disk.
        if pack_path.is_file() && sig_path.is_file() {
            if let Ok(existing_bytes) = fs::read(&pack_path) {
                let mut h = Sha256::new();
                h.update(&existing_bytes);
                let local_sha = crate::hex::encode(&h.finalize());
                if local_sha.eq_ignore_ascii_case(&expected_sha256) {
                    if let Ok(existing_pack) =
                        serde_json::from_slice::<crate::foundry_packs::DocPack>(&existing_bytes)
                    {
                        let downloaded_at = format_unix_utc(now_unix());
                        return Ok(PackPullResult {
                            slug: resolved_slug,
                            pack_name: existing_pack.name,
                            version: resolved_version,
                            ecosystem: existing_pack.ecosystem,
                            cards_count: existing_pack.chunks.len(),
                            pack_path: pack_path.display().to_string(),
                            sig_path: sig_path.display().to_string(),
                            sha256: local_sha,
                            bytes: existing_bytes.len() as u64,
                            verified_ed25519: true,
                            kid: verified_sig.kid,
                            key_fingerprint_sha256: verified_sig.key_fingerprint_sha256,
                            provenance_id: if provenance_id.is_empty() {
                                signed_manifest.payload.provenance_id
                            } else {
                                provenance_id
                            },
                            downloaded_at,
                            cached: true,
                            recommended_lora: existing_pack.recommended_lora,
                            lora_pull: None,
                            lora_note: None,
                        });
                    }
                }
            }
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled.".into());
        }

        let dl_client = build_download_client()?;
        let mut dl_resp = dl_client
            .get(&download_url)
            .send()
            .await
            .map_err(|e| format!("Failed downloading pack artifact: {e}."))?;
        if !dl_resp.status().is_success() {
            return Err(format!(
                "Pack artifact download failed with HTTP {}.",
                dl_resp.status().as_u16()
            ));
        }

        const MAX_PACK_BYTES: usize = 32 * 1024 * 1024;
        let mut bytes: Vec<u8> = Vec::new();
        let mut hasher = Sha256::new();
        while let Some(chunk) = dl_resp
            .chunk()
            .await
            .map_err(|e| format!("Pack download interrupted: {e}."))?
        {
            if cancel.load(Ordering::Relaxed) {
                return Err("Download cancelled.".into());
            }
            if bytes.len().saturating_add(chunk.len()) > MAX_PACK_BYTES {
                return Err("Pack artifact exceeds 32 MiB safety limit.".into());
            }
            hasher.update(&chunk);
            bytes.extend_from_slice(&chunk);
        }
        let actual_sha256 = crate::hex::encode(&hasher.finalize());
        if !actual_sha256.eq_ignore_ascii_case(&expected_sha256) {
            return Err(format!(
                "SHA-256 verification failed for {resolved_slug}@{resolved_version}: expected {expected_sha256}, got {actual_sha256}."
            ));
        }

        let parsed_pack: crate::foundry_packs::DocPack = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Downloaded artifact is not a valid Foundry DocPack JSON: {e}."))?;
        if parsed_pack.chunks.is_empty() {
            return Err(format!(
                "Downloaded pack {resolved_slug}@{resolved_version} contains zero doc cards."
            ));
        }
        let pack_name = crate::foundry::normalize_index_name(&parsed_pack.name)?;
        let final_pack_path = packs_dir.join(format!("{pack_name}.json"));
        let final_sig_path = packs_dir.join(format!("{pack_name}.sig.json"));

        let downloaded_at = format_unix_utc(now_unix());
        let effective_provenance = if provenance_id.is_empty() {
            signed_manifest.payload.provenance_id.clone()
        } else {
            provenance_id
        };
        let sig_doc = serde_json::json!({
            "signedManifest": signed_manifest_raw,
            "provenanceId": effective_provenance,
            "publicKeyPem": public_key_pem,
            "verified_ed25519": true,
            "kid": verified_sig.kid,
            "key_fingerprint_sha256": verified_sig.key_fingerprint_sha256,
            "sha256": actual_sha256,
            "bytes": bytes.len(),
            "downloaded_at": downloaded_at,
        });
        let mut sig_bytes = serde_json::to_vec_pretty(&sig_doc)
            .map_err(|e| format!("Cannot serialize pack signature file: {e}."))?;
        sig_bytes.push(b'\n');

        let pack_tmp = packs_dir.join(format!("{pack_name}.json.tmp"));
        let sig_tmp = packs_dir.join(format!("{pack_name}.sig.json.tmp"));
        fs::write(&pack_tmp, &bytes)
            .map_err(|e| format!("Cannot write {}: {e}.", pack_tmp.display()))?;
        if let Err(e) = fs::write(&sig_tmp, &sig_bytes) {
            let _ = fs::remove_file(&pack_tmp);
            return Err(format!("Cannot write {}: {e}.", sig_tmp.display()));
        }
        if let Err(e) = crate::paths::replace_file(&pack_tmp, &final_pack_path) {
            let _ = fs::remove_file(&pack_tmp);
            let _ = fs::remove_file(&sig_tmp);
            return Err(format!("Cannot install {}: {e}.", final_pack_path.display()));
        }
        if let Err(e) = crate::paths::replace_file(&sig_tmp, &final_sig_path) {
            let _ = fs::remove_file(&sig_tmp);
            return Err(format!("Cannot install {}: {e}.", final_sig_path.display()));
        }

        Ok(PackPullResult {
            slug: resolved_slug,
            pack_name,
            version: resolved_version,
            ecosystem: parsed_pack.ecosystem,
            cards_count: parsed_pack.chunks.len(),
            pack_path: final_pack_path.display().to_string(),
            sig_path: final_sig_path.display().to_string(),
            sha256: actual_sha256,
            bytes: bytes.len() as u64,
            verified_ed25519: true,
            kid: verified_sig.kid,
            key_fingerprint_sha256: verified_sig.key_fingerprint_sha256,
            provenance_id: effective_provenance,
            downloaded_at,
            cached: false,
            recommended_lora: parsed_pack.recommended_lora,
            lora_pull: None,
            lora_note: None,
        })
    })?;

    if opts.with_lora {
        if let Some(lora) = &res.recommended_lora {
            let lora_opts = PullOptions {
                spec: lora.spec(),
                portal_override: opts.portal_override.clone(),
                dir: None,
                pull_base: false,
                json: opts.json,
            };
            match adapter_pull(&lora_opts, cancel) {
                Ok(pulled) => res.lora_pull = Some(Box::new(pulled)),
                Err(err) => {
                    res.lora_note = Some(format!(
                        "Paired LoRA {} could not be pulled ({err}).",
                        lora.spec()
                    ));
                }
            }
        }
    }

    Ok(res)
}

/// Scans `workspace` dependencies across npm, PyPI, Cargo, and Go, finds
/// matching signed Foundry Doc Packs in the MoxxyLabs registry catalog, and
/// pulls/verifies them into `~/.turnq/foundry/packs/`.
pub fn pack_sync(
    workspace: &Path,
    portal_override: Option<&str>,
    with_lora: bool,
    json: bool,
    cancel: &AtomicBool,
) -> Result<PackSyncResult, String> {
    let deps = crate::foundry_packs::collect_workspace_deps(workspace);
    let remote_packs = pack_list(portal_override)?;
    let mut matched_slugs: Vec<String> = Vec::new();
    for rel in &remote_packs {
        if catalog_pack_matches_deps(rel, &deps)
            || rel
                .files
                .iter()
                .any(|pat| crate::foundry_packs::workspace_matches_pattern(workspace, pat))
        {
            let spec = format!("{}@{}", rel.slug, rel.version);
            if !matched_slugs.contains(&spec) {
                matched_slugs.push(spec);
            }
        }
    }

    let mut pulled = Vec::new();
    let mut errors = Vec::new();
    for spec in &matched_slugs {
        if cancel.load(Ordering::Relaxed) {
            errors.push("Sync cancelled.".into());
            break;
        }
        let pull_opts = PackPullOptions {
            spec: spec.clone(),
            portal_override: portal_override.map(str::to_owned),
            with_lora,
            json,
        };
        match pack_pull(&pull_opts, cancel) {
            Ok(item) => pulled.push(item),
            Err(err) => errors.push(format!("{spec}: {err}")),
        }
    }

    Ok(PackSyncResult {
        workspace: workspace.display().to_string(),
        detected_deps_count: deps.len(),
        matched_slugs,
        pulled,
        errors,
    })
}

fn catalog_pack_matches_deps(
    rel: &CatalogRelease,
    deps: &[crate::foundry_packs::WorkspaceDep],
) -> bool {
    let rel_eco = rel.ecosystem.trim().to_ascii_lowercase();
    let candidate_pkgs: Vec<String> = if !rel.packages.is_empty() {
        rel.packages.clone()
    } else {
        vec![rel.pack_local_name()]
    };
    deps.iter().any(|dep| {
        let eco_ok = rel_eco.is_empty() || dep.ecosystem == rel_eco;
        if !eco_ok {
            return false;
        }
        let name_ok = candidate_pkgs.iter().any(|pkg| {
            dep.name.eq_ignore_ascii_case(pkg)
                || dep
                    .name
                    .replace('_', "-")
                    .eq_ignore_ascii_case(&pkg.replace('_', "-"))
        });
        if !name_ok {
            return false;
        }
        match rel.semver_range.as_deref().filter(|r| !r.trim().is_empty()) {
            Some(range) => {
                crate::foundry_packs::semver_spec_matches_range(&dep.version_spec, range)
            }
            None => true,
        }
    })
}

pub fn render_pack_pull_summary(res: &PackPullResult) -> String {
    let mut out = String::new();
    let state = if res.cached {
        "cached & verified"
    } else {
        "installed & verified"
    };
    out.push_str(&format!(
        "Pack {}@{} ({state}, Ed25519 + SHA-256)\n",
        res.slug, res.version
    ));
    out.push_str(&format!(
        "  Local name:  {} ({} cards, ecosystem: {})\n",
        res.pack_name,
        res.cards_count,
        if res.ecosystem.is_empty() {
            "any"
        } else {
            &res.ecosystem
        }
    ));
    out.push_str(&format!("  Pack file:   {}\n", res.pack_path));
    out.push_str(&format!(
        "  Signature:   {} (kid: {})\n",
        res.sig_path, res.kid
    ));
    out.push_str(&format!("  SHA-256:     {}\n", res.sha256));
    if let Some(lora) = &res.recommended_lora {
        out.push_str(&format!("  Paired LoRA: {}\n", lora.spec()));
    }
    if let Some(lp) = &res.lora_pull {
        out.push_str(&format!(
            "  Pulled LoRA: {}@{} -> {}\n",
            lp.slug, lp.version, lp.artifact_path
        ));
    }
    if let Some(note) = &res.lora_note {
        out.push_str(&format!("  LoRA note:   {note}\n"));
    }
    out
}

pub fn render_pack_sync_summary(res: &PackSyncResult) -> String {
    let mut out = format!(
        "Foundry Pack Sync ({} workspace dependencies scanned)\n",
        res.detected_deps_count
    );
    if res.matched_slugs.is_empty() {
        out.push_str("  No additional signed registry packs matched this workspace.\n");
        return out;
    }
    out.push_str(&format!(
        "  Matched: {} · Pulled: {} · Errors: {}\n",
        res.matched_slugs.len(),
        res.pulled.len(),
        res.errors.len()
    ));
    for item in &res.pulled {
        let tag = if item.cached { "cached" } else { "pulled" };
        out.push_str(&format!(
            "  - {:<18} {:<10} {} cards [{} · Ed25519 verified]\n",
            item.pack_name, item.version, item.cards_count, tag
        ));
    }
    for err in &res.errors {
        out.push_str(&format!("  ! {err}\n"));
    }
    out
}

pub fn render_login_summary(res: &LoginResult) -> String {
    let mut out = String::new();
    out.push_str("Logged in to MoxxyLabs Control Plane\n");
    if let Some(email) = &res.email {
        out.push_str(&format!("  email:        {email}\n"));
    }
    if let Some(org) = &res.org_slug {
        out.push_str(&format!("  org:          {org}\n"));
    }
    if let Some(plan) = &res.plan_tier {
        out.push_str(&format!("  plan:         {plan}\n"));
    }
    out.push_str(&format!("  dev_seat:     {}\n", res.has_dev_seat));
    out.push_str(&format!("  foundry:      {}\n", res.has_foundry_access));
    if let Some(exp) = &res.expires_at {
        out.push_str(&format!("  expires_at:   {exp}\n"));
    }
    out.push_str(&format!("  portal:       {}\n", res.portal_url));
    out.push_str(&format!("  credentials:  {}\n", res.credentials_path));
    if res.has_dev_seat {
        out.push_str(
            "\nNext steps:\n  1. Pull a verified model + VELM adapter (auto-configures TurnQ):\n       turnq pull mod-nextjs16-27b\n     (or see all available releases with: turnq adapter list)\n  2. Start coding locally:\n       turnq\n",
        );
    } else {
        out.push_str(&format!(
            "\nNote: Your account does not have a Paid Developer Seat in this workspace yet.\nAsk an Owner or Security Admin to assign a seat at {}/seats.\n",
            res.portal_url
        ));
    }
    out
}

pub fn render_whoami(res: &WhoamiResult) -> String {
    let mut out = String::new();
    let status_label = if res.expired {
        "expired (run `turnq login` to re-authenticate)"
    } else {
        "authenticated"
    };
    out.push_str(&format!("Status:       {status_label}\n"));
    out.push_str(&format!(
        "Email:        {}\n",
        res.email.as_deref().unwrap_or("-")
    ));
    out.push_str(&format!(
        "Org:          {}\n",
        res.org_slug.as_deref().unwrap_or("-")
    ));
    out.push_str(&format!(
        "Plan:         {}\n",
        res.plan_tier.as_deref().unwrap_or("-")
    ));
    out.push_str(&format!(
        "Roles:        {}\n",
        if res.roles.is_empty() {
            "-".to_owned()
        } else {
            res.roles.join(", ")
        }
    ));
    out.push_str(&format!("Dev seat:     {}\n", res.has_dev_seat));
    out.push_str(&format!("Foundry:      {}\n", res.has_foundry_access));
    out.push_str(&format!("Portal:       {}\n", res.portal_url));
    out.push_str(&format!(
        "Expires at:   {}\n",
        res.expires_at.as_deref().unwrap_or("-")
    ));
    out
}

pub fn render_catalog_table(catalog: &CatalogResponse) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "VELM Registry Catalog (org: {}, plan: {}, dev_seat: {})\n",
        if catalog.org_slug.is_empty() {
            "-"
        } else {
            &catalog.org_slug
        },
        if catalog.plan_tier.is_empty() {
            "-"
        } else {
            &catalog.plan_tier
        },
        catalog.has_dev_seat
    ));
    let rows: Vec<_> = catalog
        .releases
        .iter()
        .filter(|rel| !is_shard_slug(&rel.slug))
        .map(|rel| {
            let shard = resolve_shard_release(&rel.slug, &catalog.releases);
            let total_mb = rel.size_mb + shard.map_or(0.0, |s| s.size_mb);
            let size = format_catalog_size(total_mb);
            let name = if shard.is_some() {
                if rel.name.trim().is_empty() {
                    "2 shards (auto)".to_owned()
                } else {
                    format!("{} · 2 shards (auto)", rel.name)
                }
            } else {
                rel.name.clone()
            };
            (rel, size, name)
        })
        .collect();
    if rows.is_empty() {
        out.push_str("  (no adapter releases available)\n");
        return out;
    }

    let slug_w = rows
        .iter()
        .map(|(r, _, _)| r.slug.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let ver_w = rows
        .iter()
        .map(|(r, _, _)| r.version.len())
        .max()
        .unwrap_or(7)
        .max(7);
    let model_w = rows
        .iter()
        .map(|(r, _, _)| r.base_model.len())
        .max()
        .unwrap_or(10)
        .max(10);
    let size_w = rows
        .iter()
        .map(|(_, size, _)| size.len())
        .max()
        .unwrap_or(9)
        .max(9);
    let scope_w = rows
        .iter()
        .map(|(r, _, _)| r.scope.len())
        .max()
        .unwrap_or(5)
        .max(5);

    out.push_str(&format!(
        "\n{:<slug_w$}  {:<ver_w$}  {:<model_w$}  {:>size_w$}  {:<scope_w$}  {}\n",
        "SLUG", "VERSION", "BASE MODEL", "SIZE", "SCOPE", "NAME"
    ));
    for (rel, size, name) in rows {
        out.push_str(&format!(
            "{:<slug_w$}  {:<ver_w$}  {:<model_w$}  {:>size_w$}  {:<scope_w$}  {}\n",
            rel.slug, rel.version, rel.base_model, size, rel.scope, name
        ));
    }
    out
}

fn format_catalog_size(size_mb: f64) -> String {
    if size_mb >= 1024.0 {
        format!("{:.1} GB", size_mb / 1024.0)
    } else {
        format!("{:.1} MB", size_mb)
    }
}

pub fn render_pull_summary(res: &PullResult) -> String {
    let mut out = format!(
        "Pulled VELM artifact '{}@{}'\n  base_model:  {}\n  file:        {}\n  manifest:    {}\n  sha256:      {}\n  bytes:       {}\n  provenance:  {}\n",
        res.slug,
        res.version,
        if res.base_model.is_empty() {
            "-"
        } else {
            &res.base_model
        },
        res.artifact_path,
        res.manifest_path,
        res.sha256,
        res.bytes,
        if res.provenance_id.is_empty() {
            "-"
        } else {
            &res.provenance_id
        }
    );
    if let Some(base) = &res.base_model_pull {
        out.push_str(&format!(
            "\nAuto-pulled base model '{}@{}'\n  file:        {}\n  sha256:      {}\n  bytes:       {}\n",
            base.slug, base.version, base.artifact_path, base.sha256, base.bytes
        ));
    } else if let Some(note) = &res.base_model_note {
        out.push_str(&format!("\nBase model note: {note}\n"));
    }
    if let Some(shard) = res
        .shard_pull
        .as_deref()
        .or_else(|| res.base_model_pull.as_deref()?.shard_pull.as_deref())
    {
        out.push_str(&format!(
            "\nSecond shard '{}@{}'\n  file:        {}\n  sha256:      {}\n  bytes:       {}\n",
            shard.slug, shard.version, shard.artifact_path, shard.sha256, shard.bytes
        ));
    }
    let rec_packs = if !res.recommended_pack_pulls.is_empty() {
        &res.recommended_pack_pulls
    } else if let Some(base) = res.base_model_pull.as_deref() {
        &base.recommended_pack_pulls
    } else {
        &res.recommended_pack_pulls
    };
    if !rec_packs.is_empty() {
        let names: Vec<String> = rec_packs
            .iter()
            .map(|p| format!("{}@{}", p.pack_name, p.version))
            .collect();
        out.push_str(&format!(
            "\nRecommended Foundry Doc Packs cached ({}): {}\n",
            rec_packs.len(),
            names.join(", ")
        ));
    }
    let rec_adapters = if !res.recommended_adapter_pulls.is_empty() {
        &res.recommended_adapter_pulls
    } else if let Some(base) = res.base_model_pull.as_deref() {
        &base.recommended_adapter_pulls
    } else {
        &res.recommended_adapter_pulls
    };
    if !rec_adapters.is_empty() {
        let names: Vec<String> = rec_adapters
            .iter()
            .map(|a| format!("{}@{}", a.slug, a.version))
            .collect();
        out.push_str(&format!(
            "\nRecommended adapters pulled ({}): {}\n",
            rec_adapters.len(),
            names.join(", ")
        ));
    }
    for note in res.companion_notes.iter().chain(
        res.base_model_pull
            .as_deref()
            .into_iter()
            .flat_map(|b| b.companion_notes.iter()),
    ) {
        out.push_str(&format!("Note: {note}\n"));
    }
    out
}

fn extract_error_detail(body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(body) {
        for key in ["error", "message", "detail", "status"] {
            if let Some(msg) = val.get(key).and_then(Value::as_str) {
                if !msg.trim().is_empty() {
                    return msg.trim().to_owned();
                }
            }
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "empty response".into()
    } else if trimmed.len() > 240 {
        let mut end = 240;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &trimmed[..end])
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_portal_url_with_precedence_and_validation() {
        assert_eq!(
            resolve_portal_url_inner(
                Some("https://portal.example.com/"),
                Some("https://env.example.com"),
                Some("https://old.example.com"),
            )
            .unwrap(),
            "https://portal.example.com"
        );
        assert_eq!(
            resolve_portal_url_inner(
                None,
                Some("https://env.example.com/"),
                Some("https://old.example.com"),
            )
            .unwrap(),
            "https://env.example.com"
        );
        assert_eq!(
            resolve_portal_url_inner(None, None, Some("http://127.0.0.1:8080/")).unwrap(),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            resolve_portal_url_inner(None, None, None).unwrap(),
            DEFAULT_PORTAL_URL
        );
        assert!(resolve_portal_url_inner(Some("ftp://bad.example.com"), None, None).is_err());
        assert!(resolve_portal_url_inner(Some("https://"), None, None).is_err());
    }

    #[test]
    fn parses_adapter_specs_and_rejects_traversal() {
        assert_eq!(
            parse_adapter_spec("mod-nextjs16-v2").unwrap(),
            ("mod-nextjs16-v2".into(), None)
        );
        assert_eq!(
            parse_adapter_spec("mod-nextjs16-v2@2.0.0").unwrap(),
            ("mod-nextjs16-v2".into(), Some("2.0.0".into()))
        );
        assert!(parse_adapter_spec("").is_err());
        assert!(parse_adapter_spec("mod-nextjs16-v2@").is_err());
        assert!(parse_adapter_spec("../escape@1.0.0").is_err());
        assert!(parse_adapter_spec("slug@1.0/../../bad").is_err());
    }

    #[test]
    fn infers_artifact_extension_from_presigned_urls() {
        assert_eq!(
            infer_extension_from_url(
                "https://r2.example.com/adapters/mod.gguf?X-Amz-Signature=abc"
            ),
            "gguf"
        );
        assert_eq!(
            infer_extension_from_url("https://r2.example.com/adapters/lora.safetensors?token=xyz"),
            "safetensors"
        );
        assert_eq!(
            infer_extension_from_url("https://r2.example.com/adapters/bundle.tar.gz?sig=1"),
            "tar.gz"
        );
        assert_eq!(
            infer_extension_from_url("https://r2.example.com/download/blob?sig=1"),
            "gguf"
        );
    }

    #[test]
    fn decodes_base64url_jwt_claims() {
        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"EdDSA","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(
            r#"{"sub":"usr_123","email":"dev@moxxylabs.com","org_slug":"acme","plan_tier":"pro","roles":["admin","dev"],"has_dev_seat":true,"exp":1900000000}"#,
        );
        let jwt = format!("{header}.{payload}.fakesig");
        let claims = decode_jwt_claims(&jwt).unwrap();
        assert_eq!(claims.email.as_deref(), Some("dev@moxxylabs.com"));
        assert_eq!(claims.org_slug.as_deref(), Some("acme"));
        assert_eq!(claims.plan_tier.as_deref(), Some("pro"));
        assert_eq!(claims.effective_roles(), vec!["admin", "dev"]);
        assert_eq!(claims.has_dev_seat, Some(true));
        assert_eq!(claims.exp, Some(1_900_000_000));
    }

    #[test]
    fn formats_unix_timestamps_as_iso8601_utc() {
        assert_eq!(format_unix_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_utc(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_unix_utc(1_796_311_637), "2026-12-03T15:27:17Z");
    }

    #[test]
    fn saves_credentials_atomically_with_0600_permissions() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let root = env::temp_dir().join(format!(
            "turnq-portal-cred-test-{:016x}",
            u64::from_ne_bytes(rand)
        ));
        let path = root.join(".turnq").join("credentials.json");
        let creds = Credentials {
            schema_version: 1,
            portal_url: DEFAULT_PORTAL_URL.into(),
            token_type: "Bearer".into(),
            entitlement_jwt: "a.b.c".into(),
            refresh_token: Some("rt_123".into()),
            expires_in: Some(3600),
            expires_at_unix: Some(1_900_000_000),
            saved_at_unix: 1_899_996_400,
            kid: Some("k1".into()),
            public_key_pem: None,
            org_slug: Some("acme".into()),
            has_dev_seat: true,
            has_foundry_access: false,
        };
        save_credentials(&path, &creds).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "credentials.json must have 0600 permissions");
        }

        let loaded = load_credentials(&path).unwrap();
        assert_eq!(loaded.entitlement_jwt, "a.b.c");
        assert_eq!(loaded.org_slug.as_deref(), Some("acme"));
        assert!(loaded.has_dev_seat);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolves_matching_base_model_for_adapter_and_skips_for_base() {
        let releases = vec![
            CatalogRelease {
                id: "1".into(),
                slug: "kern-27b-v0.1".into(),
                name: "KERN-27B Base".into(),
                version: "0.1.0".into(),
                base_model: "Qwen3.8-27B".into(),
                sha256: "a".into(),
                size_mb: 16560.0,
                scope: "global".into(),
                ..Default::default()
            },
            CatalogRelease {
                id: "1b".into(),
                slug: "kern-27b-q3".into(),
                name: "KERN-27B Base (Q3_K_M)".into(),
                version: "0.2.0".into(),
                base_model: "Qwen3.8-27B".into(),
                sha256: "a3".into(),
                size_mb: 13100.0,
                scope: "global".into(),
                ..Default::default()
            },
            CatalogRelease {
                id: "2".into(),
                slug: "kern-14b-compact".into(),
                name: "KERN-14B Compact".into(),
                version: "0.1.0".into(),
                base_model: "Qwen3-14B".into(),
                sha256: "b".into(),
                size_mb: 8584.0,
                scope: "global".into(),
                ..Default::default()
            },
            CatalogRelease {
                id: "3".into(),
                slug: "mod-nextjs16-v2".into(),
                name: "Next.js 16".into(),
                version: "2.0.0".into(),
                base_model: "Qwen3.8-27B".into(),
                sha256: "c".into(),
                size_mb: 342.0,
                scope: "global".into(),
                ..Default::default()
            },
        ];

        // >= 35 GB RAM prefers Q4_K_M; <= 34 GB RAM prefers compact Q3_K_M
        let base_27_q4 =
            resolve_base_model_release_for_ram("mod-nextjs16-v2", "Qwen3.8-27B", &releases, false);
        assert_eq!(base_27_q4.map(|r| r.slug.as_str()), Some("kern-27b-v0.1"));

        let base_27_q3 =
            resolve_base_model_release_for_ram("mod-nextjs16-v2", "Qwen3.8-27B", &releases, true);
        assert_eq!(base_27_q3.map(|r| r.slug.as_str()), Some("kern-27b-q3"));

        let base_14 = resolve_base_model_release("mod-nextjs16-14b", "Qwen3-14B", &releases);
        assert_eq!(base_14.map(|r| r.slug.as_str()), Some("kern-14b-compact"));

        // Pulling a base model itself must never recurse into another base pull
        assert!(resolve_base_model_release("kern-27b-v0.1", "Qwen3.8-27B", &releases).is_none());
        assert!(resolve_base_model_release("kern-27b-q3", "Qwen3.8-27B", &releases).is_none());
    }

    #[test]
    fn a_qwen4_adapter_resolves_to_the_core_this_host_can_run() {
        const GIB: u64 = crate::hardware::GIB;
        let release = |slug: &str| CatalogRelease {
            id: slug.into(),
            slug: slug.into(),
            name: slug.into(),
            version: "0.1.0".into(),
            base_model: "Qwen/Qwen4-35B-A3B (Apache-2.0)".into(),
            sha256: "a".into(),
            size_mb: 1.0,
            scope: "global".into(),
            ..Default::default()
        };
        let adapter = "Qwen/Qwen4-35B-A3B (UD-IQ4_XS)";
        let today = vec![
            release("kern-27b-q3"),
            release("kern-qwen4-iq4xs-engram"),
            release("kern-qwen4-iq4xs-core"),
            release("mod-nextjs16-jsts-qwen4"),
        ];
        let resolved = resolve_base_model_release("mod-nextjs16-jsts-qwen4", adapter, &today);
        assert_eq!(
            resolved.map(|r| r.slug.as_str()),
            Some("kern-qwen4-iq4xs-core")
        );
        assert!(resolve_base_model_release("kern-qwen4-iq4xs-core", adapter, &today).is_none());

        // Sizes of the unsloth UD cores in MiB.
        let sized = |slug: &str, size_mb: f64| CatalogRelease {
            size_mb,
            ..release(slug)
        };
        let mut all = vec![
            sized("kern-qwen4-q2xl-core", 15_413.0),
            sized("kern-qwen4-iq4xs-core", 19_566.0),
            sized("kern-qwen4-q3xl-core", 18_464.0),
            release("kern-qwen4-iq4xs-engram"),
        ];
        for ram_gb in [32, 64] {
            let core = qwen4_core_for_ram(&all, Some(ram_gb * GIB)).unwrap();
            assert_eq!(core.slug, "kern-qwen4-iq4xs-core", "{ram_gb} GB");
        }
        // Between the needs of the largest and the next one.
        let core = qwen4_core_for_ram(&all, Some(28 * GIB)).unwrap();
        assert_eq!(core.slug, "kern-qwen4-q3xl-core");
        // A 24 GB machine takes the 24 GB tier core.
        let core = qwen4_core_for_ram(&all, Some(24 * GIB)).unwrap();
        assert_eq!(core.slug, "kern-qwen4-q2xl-core");
        assert!(qwen4_core_for_ram(&all, Some(16 * GIB)).is_none());
        let note = qwen4_memory_note(&all, Some(16 * GIB)).unwrap();
        assert!(
            note.contains("kern-qwen4-q2xl-core needs about 24 GB and this machine has 16 GB"),
            "{note}"
        );
        assert!(note.contains("`turnq install kern@9B`"), "{note}");
        // Without a size a core is taken as fitting.
        all.push(sized("kern-qwen4-mystery-core", 0.0));
        let core = qwen4_core_for_ram(&all, Some(16 * GIB)).unwrap();
        assert_eq!(core.slug, "kern-qwen4-mystery-core");

        assert_eq!(
            shard_slug("kern-qwen4-iq4xs-core").as_deref(),
            Some("kern-qwen4-iq4xs-engram")
        );
        // Shared IQ4_NL Engram fallback avoids duplicating 10.73 GiB across <= Q4_K_XL cores,
        // while Q5_K_M (14.31 GiB Engram) still requires its own dedicated shard.
        assert_eq!(
            resolve_shard_release("kern-qwen4-q4km-core", &today).map(|r| r.slug.as_str()),
            Some("kern-qwen4-iq4xs-engram")
        );
        assert_eq!(
            resolve_shard_release("kern-qwen4-iq2m-core", &today).map(|r| r.slug.as_str()),
            Some("kern-qwen4-iq4xs-engram")
        );
        assert!(resolve_shard_release("kern-qwen4-q5km-core", &today).is_none());
        assert_eq!(shard_slug("kern-27b-q3"), None);
        assert!(is_base_model_slug("kern-qwen4-iq4xs-core"));
        assert!(is_shard_slug("kern-qwen4-iq4xs-engram"));
        // The small model is one file: it is a base model and has no second shard.
        assert!(is_base_model_slug("kern-9b-q4km-mtp-core"));
        assert_eq!(shard_slug("kern-9b-q4km-mtp-core"), None);
        let small = vec![
            release("kern-qwen4-iq4xs-core"),
            release("kern-9b-q4km-mtp-core"),
        ];
        assert_eq!(
            resolve_base_model_release("mod-kern9b-domain-a", "Qwen/Qwen3.5-9B (Q4_K_M)", &small)
                .map(|r| r.slug.as_str()),
            Some("kern-9b-q4km-mtp-core")
        );
    }

    #[test]
    fn catalog_table_hides_engram_shards_and_merges_their_size_into_core() {
        let catalog = CatalogResponse {
            org_slug: "moxxy".into(),
            plan_tier: "pro".into(),
            has_dev_seat: true,
            releases: vec![
                CatalogRelease {
                    id: "1".into(),
                    slug: "kern-qwen4-iq4xs-core".into(),
                    name: "KERN Qwen4-35B-A3B (IQ4_XS)".into(),
                    version: "0.1.0".into(),
                    base_model: "Qwen/Qwen4-35B-A3B".into(),
                    sha256: "a".into(),
                    size_mb: 19_566.0,
                    scope: "global".into(),
                    ..Default::default()
                },
                CatalogRelease {
                    id: "2".into(),
                    slug: "kern-qwen4-iq4xs-engram".into(),
                    name: "KERN Qwen4 Engram Shard".into(),
                    version: "0.1.0".into(),
                    base_model: "Qwen/Qwen4-35B-A3B".into(),
                    sha256: "b".into(),
                    size_mb: 10_987.0,
                    scope: "global".into(),
                    ..Default::default()
                },
                CatalogRelease {
                    id: "3".into(),
                    slug: "kern-qwen4-q4km-core".into(),
                    name: "KERN Qwen4-35B-A3B (Q4_K_M)".into(),
                    version: "0.1.0".into(),
                    base_model: "Qwen/Qwen4-35B-A3B".into(),
                    sha256: "c".into(),
                    size_mb: 22_568.0,
                    scope: "global".into(),
                    ..Default::default()
                },
                CatalogRelease {
                    id: "4".into(),
                    slug: "mod-nextjs16-jsts-qwen4".into(),
                    name: "Next.js 16".into(),
                    version: "0.2.0".into(),
                    base_model: "Qwen/Qwen4-35B-A3B".into(),
                    sha256: "d".into(),
                    size_mb: 342.4,
                    scope: "global".into(),
                    ..Default::default()
                },
            ],
        };
        let table = render_catalog_table(&catalog);
        assert!(!table.contains("kern-qwen4-iq4xs-engram"), "{table}");
        assert!(!table.contains("Engram Shard"), "{table}");
        assert!(table.contains("kern-qwen4-iq4xs-core"), "{table}");
        assert!(table.contains("29.8 GB"), "{table}");
        assert!(table.contains("32.8 GB"), "{table}");
        assert!(table.contains("2 shards (auto)"), "{table}");
        assert!(table.contains("mod-nextjs16-jsts-qwen4"), "{table}");
        assert!(table.contains("342.4 MB"), "{table}");
    }

    #[test]
    fn extract_error_detail_truncates_on_utf8_boundary() {
        // 239 ASCII bytes followed by a 2-byte 'ż' puts byte 240 inside 'ż'.
        let body = format!("{}żółć", "a".repeat(239));
        let detail = extract_error_detail(&body);
        assert_eq!(detail, format!("{}...", "a".repeat(239)));
    }

    #[test]
    fn ed25519_signed_manifest_verifies_canonical_payload_and_rejects_tampering() {
        use ed25519_dalek::{Signer, SigningKey};

        let secret = [0x42u8; 32];
        let signing_key = SigningKey::from_bytes(&secret);
        let verifying_key = signing_key.verifying_key();

        let mut spki_der = Vec::with_capacity(44);
        spki_der.extend_from_slice(&ED25519_SPKI_PREFIX);
        spki_der.extend_from_slice(verifying_key.as_bytes());
        let pub_pem = format!(
            "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
            STANDARD.encode(&spki_der)
        );

        // Intentionally supply unsorted keys to verify canonicalization matches
        // `moxxy.release.signature.v1` sorted-key compact JSON.
        let payload = serde_json::json!({
            "version": "1.0.0",
            "slug": "pack-better-auth",
            "schema": "moxxy.release.signature.v1",
            "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "size_mb": 0.04
        });
        let canonical = canonical_json_bytes(&payload).unwrap();
        let sig = signing_key.sign(&canonical);
        let sig_b64 = STANDARD.encode(sig.to_bytes());

        let signed_manifest = serde_json::json!({
            "payload": payload,
            "kid": "moxxy-test-key-1",
            "signature_b64": sig_b64,
        });

        let verified = verify_ed25519_signed_manifest(&signed_manifest, &pub_pem)
            .expect("valid Ed25519 signature must pass");
        assert_eq!(verified.kid, "moxxy-test-key-1");
        assert_eq!(verified.key_fingerprint_sha256.len(), 64);

        // Tamper with payload sha256 -> MUST fail.
        let mut tampered = signed_manifest.clone();
        tampered["payload"]["sha256"] =
            serde_json::json!("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        assert!(verify_ed25519_signed_manifest(&tampered, &pub_pem).is_err());

        // Wrong public key -> MUST fail.
        let wrong_key = SigningKey::from_bytes(&[0x99u8; 32]).verifying_key();
        let mut wrong_der = Vec::with_capacity(44);
        wrong_der.extend_from_slice(&ED25519_SPKI_PREFIX);
        wrong_der.extend_from_slice(wrong_key.as_bytes());
        let wrong_pem = format!(
            "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
            STANDARD.encode(&wrong_der)
        );
        assert!(verify_ed25519_signed_manifest(&signed_manifest, &wrong_pem).is_err());
    }

    #[test]
    fn catalog_pack_matching_respects_ecosystem_and_semver_range() {
        let rel = CatalogRelease {
            slug: "pack-pydantic2".into(),
            version: "2.10.0".into(),
            kind: "pack".into(),
            ecosystem: "pypi".into(),
            semver_range: Some(">=2.0.0 <3.0.0".into()),
            packages: vec!["pydantic".into()],
            ..Default::default()
        };
        assert!(rel.is_doc_pack());
        assert_eq!(rel.pack_local_name(), "pydantic2");

        let v2_deps = vec![crate::foundry_packs::WorkspaceDep {
            ecosystem: "pypi".into(),
            name: "pydantic".into(),
            version_spec: ">=2.7,<3.0".into(),
        }];
        let v1_deps = vec![crate::foundry_packs::WorkspaceDep {
            ecosystem: "pypi".into(),
            name: "pydantic".into(),
            version_spec: "==1.10.14".into(),
        }];
        assert!(catalog_pack_matches_deps(&rel, &v2_deps));
        assert!(!catalog_pack_matches_deps(&rel, &v1_deps));
    }

    #[test]
    fn model_manifest_and_catalog_resolve_recommended_packs_and_adapters() {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).unwrap();
        let dir =
            std::env::temp_dir().join(format!("turnq-portal-rec-{}", u64::from_ne_bytes(rand)));
        fs::create_dir_all(&dir).unwrap();
        let manifest_path = dir.join("manifest.json");

        // 1. Signed manifest directly carrying recommended_packs & recommended_adapters.
        let doc = serde_json::json!({
            "signedManifest": {
                "payload": {
                    "slug": "kern-qwen4-iq4xs-core",
                    "version": "0.1.0",
                    "sha256": "abc123",
                    "recommended_packs": ["pack-valibot1@1.6.0", "pack-django6@6.1.4", "pack-valibot1@1.6.0"],
                    "recommended_adapters": ["mod-nextjs16-jsts-qwen4@0.2.0"]
                },
                "kid": "k1",
                "signature_b64": "sig"
            }
        });
        fs::write(&manifest_path, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        let (packs, adapters) =
            resolve_model_recommendations("kern-qwen4-iq4xs-core", "0.1.0", &manifest_path, None);
        assert_eq!(packs, vec!["pack-valibot1@1.6.0", "pack-django6@6.1.4"]);
        assert_eq!(adapters, vec!["mod-nextjs16-jsts-qwen4@0.2.0"]);

        // 2. Older signed manifest without recommendation fields falls back to catalog release.
        let legacy_doc = serde_json::json!({
            "signedManifest": {
                "payload": {
                    "slug": "kern-qwen4-iq4xs-core",
                    "version": "0.1.0",
                    "sha256": "abc123"
                },
                "kid": "k1",
                "signature_b64": "sig"
            }
        });
        fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&legacy_doc).unwrap(),
        )
        .unwrap();
        let catalog = vec![CatalogRelease {
            slug: "kern-qwen4-iq4xs-core".into(),
            version: "0.1.0".into(),
            recommended_packs: vec!["pack-vitest3".into(), "pack-zod4".into()],
            recommended_adapters: vec!["mod-nextjs16-jsts-qwen4@0.2.0".into()],
            ..Default::default()
        }];
        let (fb_packs, fb_adapters) = resolve_model_recommendations(
            "kern-qwen4-iq4xs-core",
            "0.1.0",
            &manifest_path,
            Some(&catalog),
        );
        assert_eq!(fb_packs, vec!["pack-vitest3", "pack-zod4"]);
        assert_eq!(fb_adapters, vec!["mod-nextjs16-jsts-qwen4@0.2.0"]);
        let _ = fs::remove_dir_all(&dir);
    }
}
