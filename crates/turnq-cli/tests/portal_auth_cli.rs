use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

fn turnq_bin() -> &'static str {
    env!("CARGO_BIN_EXE_turnq")
}

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-{prefix}-{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[derive(Clone, Debug)]
struct CapturedRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

struct MockResponse {
    status: String,
    content_type: String,
    body: Vec<u8>,
}

impl MockResponse {
    fn json(status: &str, value: &Value) -> Self {
        Self {
            status: status.to_owned(),
            content_type: "application/json".to_owned(),
            body: serde_json::to_vec(value).unwrap(),
        }
    }

    fn bytes(status: &str, content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status: status.to_owned(),
            content_type: content_type.to_owned(),
            body,
        }
    }

    fn redirect(location: &str) -> Self {
        Self {
            status: format!("307 Temporary Redirect\r\nLocation: {location}"),
            content_type: "application/json".to_owned(),
            body: b"{}".to_vec(),
        }
    }
}

struct MockServer {
    base_url: String,
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&CapturedRequest) -> MockResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener
            .set_nonblocking(true)
            .expect("set listener nonblocking");
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let reqs_clone = Arc::clone(&requests);
        let stop_clone = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !stop_clone.load(Ordering::Relaxed) && Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        stream
                            .set_read_timeout(Some(Duration::from_secs(5)))
                            .unwrap();
                        if let Some(req) = read_http_request(&mut stream) {
                            let resp = handler(&req);
                            reqs_clone.lock().unwrap().push(req);
                            let header = format!(
                                "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                resp.status,
                                resp.content_type,
                                resp.body.len()
                            );
                            let _ = stream.write_all(header.as_bytes());
                            let _ = stream.write_all(&resp.body);
                            let _ = stream.flush();
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            requests,
            stop,
            handle: Some(handle),
        }
    }

    fn captured(&self) -> Vec<CapturedRequest> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<CapturedRequest> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();

    let mut headers = HashMap::new();
    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some(CapturedRequest {
        method,
        path,
        headers,
        body,
    })
}

fn make_test_jwt(payload: &Value) -> String {
    let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"EdDSA","typ":"JWT","kid":"kid-test-1"}"#);
    let body = URL_SAFE_NO_PAD.encode(serde_json::to_vec(payload).unwrap());
    format!("{header}.{body}.mock_ed25519_sig")
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn portal_device_login_whoami_logout_catalog_and_verified_adapter_pull() {
    let tmp = TempDir::new("portal-e2e");
    let creds_path = tmp.root.join(".turnq").join("credentials.json");
    let adapters_dir = tmp.root.join("adapters");

    let exp = now_unix() + 3600;
    let jwt = make_test_jwt(&json!({
        "sub": "usr_42",
        "email": "ada@moxxylabs.com",
        "org_slug": "moxxy-eng",
        "plan_tier": "enterprise",
        "roles": ["owner", "developer"],
        "has_dev_seat": true,
        "exp": exp,
        "iat": now_unix()
    }));

    let good_bytes = b"GGUF-mock-velm-nextjs16-adapter-payload-v2.0.0".to_vec();
    let good_sha256 = sha256_hex(&good_bytes);
    let bad_bytes = b"GGUF-CORRUPTED-adapter-bytes".to_vec();

    // Separate mock R2 binary endpoint
    let r2_good = good_bytes.clone();
    let r2_bad = bad_bytes.clone();
    let r2_server = MockServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("GET", p) if p.starts_with("/r2/mod-nextjs16-v2.gguf") => {
            MockResponse::bytes("200 OK", "application/octet-stream", r2_good.clone())
        }
        ("GET", p) if p.starts_with("/r2/corrupted.gguf") => {
            MockResponse::bytes("200 OK", "application/octet-stream", r2_bad.clone())
        }
        _ => MockResponse::json("404 Not Found", &json!({"error": "not found"})),
    });

    let r2_base = r2_server.base_url.clone();
    let poll_calls = Arc::new(AtomicUsize::new(0));
    let poll_calls_srv = Arc::clone(&poll_calls);
    let jwt_srv = jwt.clone();
    let good_sha_srv = good_sha256.clone();

    let portal = MockServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/api/auth/device/start") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(body["client_name"], "turnq-cli");
            assert!(body["client_version"].as_str().is_some());
            assert!(body["hostname"].as_str().is_some());
            assert!(body["os"].as_str().is_some());
            MockResponse::json(
                "200 OK",
                &json!({
                    "device_code": "dev-code-xyz",
                    "user_code": "ABCD-EFGH",
                    "verification_uri": "https://app.moxxylabs.com/device",
                    "verification_uri_complete": "https://app.moxxylabs.com/device?user_code=ABCD-EFGH",
                    "expires_in": 600,
                    "interval": 0
                }),
            )
        }
        ("POST", "/api/auth/device/poll") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(body["device_code"], "dev-code-xyz");
            let attempt = poll_calls_srv.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                MockResponse::json(
                    "202 Accepted",
                    &json!({
                        "status": "authorization_pending",
                        "interval": 0
                    }),
                )
            } else {
                MockResponse::json(
                    "200 OK",
                    &json!({
                        "status": "approved",
                        "token_type": "Bearer",
                        "entitlement_jwt": jwt_srv,
                        "refresh_token": "rt_mock_999",
                        "expires_in": 3600,
                        "kid": "kid-test-1",
                        "public_key_pem": "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEAtest\n-----END PUBLIC KEY-----\n",
                        "org_slug": "moxxy-eng",
                        "has_dev_seat": true
                    }),
                )
            }
        }
        ("GET", "/api/registry/catalog") => {
            let auth = req.headers.get("authorization").map(String::as_str);
            if auth != Some(&format!("Bearer {jwt_srv}")) {
                return MockResponse::json("401 Unauthorized", &json!({"error": "invalid token"}));
            }
            MockResponse::json(
                "200 OK",
                &json!({
                    "orgSlug": "moxxy-eng",
                    "planTier": "enterprise",
                    "hasDevSeat": true,
                    "releases": [
                        {
                            "id": "rel_1",
                            "slug": "mod-nextjs16-v2",
                            "name": "Next.js 16 App Router Expert",
                            "version": "2.0.0",
                            "baseModel": "Qwen3.8-27B",
                            "sha256": good_sha_srv,
                            "sizeMb": 342.4,
                            "scope": "official"
                        }
                    ]
                }),
            )
        }
        ("POST", "/api/registry/download") => {
            let auth = req.headers.get("authorization").map(String::as_str);
            if auth != Some(&format!("Bearer {jwt_srv}")) {
                return MockResponse::json("401 Unauthorized", &json!({"error": "invalid token"}));
            }
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let slug = body["slug"].as_str().unwrap_or("");
            let version = body["version"].as_str().unwrap_or("2.0.0");
            let dl_url = if slug == "mod-corrupted" {
                format!("{r2_base}/r2/corrupted.gguf?X-Amz-Signature=deadbeef")
            } else {
                format!("{r2_base}/r2/mod-nextjs16-v2.gguf?X-Amz-Signature=cafebabe")
            };
            MockResponse::json(
                "200 OK",
                &json!({
                    "downloadUrl": dl_url,
                    "provenanceId": "prov_001",
                    "publicKeyPem": "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEAtest\n-----END PUBLIC KEY-----\n",
                    "signedManifest": {
                        "payload": {
                            "schema": "moxxy.adapter.manifest.v1",
                            "release_id": "rel_1",
                            "slug": slug,
                            "version": version,
                            "base_model": "Qwen3.8-27B",
                            "sha256": good_sha_srv.to_uppercase(),
                            "size_mb": 342.4,
                            "org_id": "org_1",
                            "user_id": "usr_42",
                            "provenance_id": "prov_001",
                            "issued_at": "2026-12-03T15:27:00Z",
                            "expires_at": "2026-12-03T15:32:00Z"
                        },
                        "kid": "kid-test-1",
                        "signature_b64": "mock_sig_b64"
                    }
                }),
            )
        }
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });

    // 1. Login via RFC 8628 device flow (pending -> approved)
    let login = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .env_remove("TURNQ_PORTAL_URL")
        .args(["login", "--portal", &portal.base_url, "--no-open"])
        .output()
        .unwrap();
    assert!(
        login.status.success(),
        "login failed: stderr={}",
        String::from_utf8_lossy(&login.stderr)
    );
    let login_stdout = String::from_utf8_lossy(&login.stdout);
    assert!(login_stdout.contains("ABCD-EFGH"), "stdout={login_stdout}");
    assert!(
        login_stdout.contains("ada@moxxylabs.com"),
        "stdout={login_stdout}"
    );
    assert!(login_stdout.contains("moxxy-eng"), "stdout={login_stdout}");
    assert_eq!(poll_calls.load(Ordering::SeqCst), 2);
    assert!(creds_path.is_file());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&creds_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "credentials.json must have 0600 permissions");
    }

    // 2. Whoami (--json and plain)
    let whoami = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["whoami", "--json"])
        .output()
        .unwrap();
    assert!(
        whoami.status.success(),
        "whoami failed: {}",
        String::from_utf8_lossy(&whoami.stderr)
    );
    let whoami_json: Value = serde_json::from_slice(&whoami.stdout).unwrap();
    assert_eq!(whoami_json["authenticated"], true);
    assert_eq!(whoami_json["expired"], false);
    assert_eq!(whoami_json["email"], "ada@moxxylabs.com");
    assert_eq!(whoami_json["org_slug"], "moxxy-eng");
    assert_eq!(whoami_json["plan_tier"], "enterprise");
    assert_eq!(whoami_json["has_dev_seat"], true);
    assert_eq!(whoami_json["roles"], json!(["owner", "developer"]));
    assert_eq!(whoami_json["portal_url"], portal.base_url);

    // 3. Adapter list (uses stored portal_url from credentials.json)
    let list = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .env_remove("TURNQ_PORTAL_URL")
        .args(["adapter", "list"])
        .output()
        .unwrap();
    assert!(
        list.status.success(),
        "adapter list failed: {}",
        String::from_utf8_lossy(&list.stderr)
    );
    let list_stdout = String::from_utf8_lossy(&list.stdout);
    assert!(
        list_stdout.contains("mod-nextjs16-v2"),
        "list stdout={list_stdout}"
    );
    assert!(list_stdout.contains("2.0.0"), "list stdout={list_stdout}");
    assert!(
        list_stdout.contains("Qwen3.8-27B"),
        "list stdout={list_stdout}"
    );

    // 4. Adapter pull with exact SHA-256 verification (case-insensitive check!)
    let pull = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .env_remove("TURNQ_PORTAL_URL")
        .args([
            "adapter",
            "pull",
            "mod-nextjs16-v2@2.0.0",
            "--dir",
            adapters_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        pull.status.success(),
        "adapter pull failed: {}",
        String::from_utf8_lossy(&pull.stderr)
    );
    let pull_json: Value = serde_json::from_slice(&pull.stdout).unwrap();
    assert_eq!(pull_json["slug"], "mod-nextjs16-v2");
    assert_eq!(pull_json["version"], "2.0.0");
    assert_eq!(pull_json["sha256"], good_sha256);
    assert_eq!(pull_json["bytes"], good_bytes.len() as u64);

    let version_dir = adapters_dir.join("mod-nextjs16-v2").join("2.0.0");
    let artifact_path = version_dir.join("adapter.gguf");
    let part_path = version_dir.join("adapter.gguf.part");
    let manifest_path = version_dir.join("manifest.json");
    assert!(artifact_path.is_file());
    assert!(!part_path.exists());
    assert!(manifest_path.is_file());
    assert_eq!(fs::read(&artifact_path).unwrap(), good_bytes);

    let manifest: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["provenanceId"], "prov_001");
    assert_eq!(manifest["sha256"], good_sha256);
    assert!(manifest["downloaded_at"].as_str().unwrap().ends_with('Z'));
    assert_eq!(
        manifest["signedManifest"]["payload"]["schema"],
        "moxxy.adapter.manifest.v1"
    );
    assert_eq!(manifest["signedManifest"]["signature_b64"], "mock_sig_b64");

    // Verify R2 presigned request did NOT receive the portal Authorization header
    let r2_reqs = r2_server.captured();
    assert_eq!(r2_reqs.len(), 1);
    assert!(
        !r2_reqs[0].headers.contains_key("authorization"),
        "presigned R2 request must not include portal Authorization header"
    );

    // 5. Corrupted adapter pull MUST fail cleanly and delete .part
    let bad_pull = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args([
            "adapter",
            "pull",
            "mod-corrupted@1.0.0",
            "--dir",
            adapters_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !bad_pull.status.success(),
        "corrupted pull must fail SHA-256 verification"
    );
    let bad_stderr = String::from_utf8_lossy(&bad_pull.stderr);
    assert!(
        bad_stderr.contains("SHA-256 verification failed"),
        "stderr={bad_stderr}"
    );
    let bad_dir = adapters_dir.join("mod-corrupted").join("1.0.0");
    assert!(!bad_dir.join("adapter.gguf.part").exists());
    assert!(!bad_dir.join("adapter.gguf").exists());
    assert!(!bad_dir.join("manifest.json").exists());

    // 6. Logout removes credentials.json cleanly and is idempotent
    let logout1 = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["logout", "--json"])
        .output()
        .unwrap();
    assert!(logout1.status.success());
    let logout1_json: Value = serde_json::from_slice(&logout1.stdout).unwrap();
    assert_eq!(logout1_json["logged_out"], true);
    assert_eq!(logout1_json["was_logged_in"], true);
    assert!(!creds_path.exists());

    let logout2 = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["logout", "--json"])
        .output()
        .unwrap();
    assert!(logout2.status.success());
    let logout2_json: Value = serde_json::from_slice(&logout2.stdout).unwrap();
    assert_eq!(logout2_json["logged_out"], true);
    assert_eq!(logout2_json["was_logged_in"], false);

    // 7. Whoami and adapter pull after logout fail with clear guidance to run `turnq login`
    let whoami_after = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["whoami"])
        .output()
        .unwrap();
    assert!(!whoami_after.status.success());
    assert!(String::from_utf8_lossy(&whoami_after.stderr).contains("turnq login"));

    let pull_after = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["adapter", "pull", "mod-nextjs16-v2@2.0.0"])
        .output()
        .unwrap();
    assert!(!pull_after.status.success());
    assert!(String::from_utf8_lossy(&pull_after.stderr).contains("turnq login"));
}

#[test]
fn portal_login_handles_access_denied_and_expired_token() {
    let tmp = TempDir::new("portal-errors");
    let creds_path = tmp.root.join("credentials.json");

    let denied_server = MockServer::start(|req| match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/api/auth/device/start") => MockResponse::json(
            "200 OK",
            &json!({
                "device_code": "dc-deny",
                "user_code": "DENY-1234",
                "verification_uri": "https://app.moxxylabs.com/device",
                "expires_in": 60,
                "interval": 0
            }),
        ),
        ("POST", "/api/auth/device/poll") => {
            MockResponse::json("403 Forbidden", &json!({ "status": "access_denied" }))
        }
        _ => MockResponse::json("404 Not Found", &json!({})),
    });

    let deny = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .env("TURNQ_PORTAL_URL", &denied_server.base_url)
        .args(["login", "--no-open"])
        .output()
        .unwrap();
    assert!(!deny.status.success());
    assert!(String::from_utf8_lossy(&deny.stderr).contains("denied"));
    assert!(!creds_path.exists());

    let expired_server = MockServer::start(|req| match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/api/auth/device/start") => MockResponse::json(
            "200 OK",
            &json!({
                "device_code": "dc-exp",
                "user_code": "EXPD-1234",
                "verification_uri": "https://app.moxxylabs.com/device",
                "expires_in": 60,
                "interval": 0
            }),
        ),
        ("POST", "/api/auth/device/poll") => {
            MockResponse::json("410 Gone", &json!({ "status": "expired_token" }))
        }
        _ => MockResponse::json("404 Not Found", &json!({})),
    });

    let exp = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["login", "--portal", &expired_server.base_url, "--no-open"])
        .output()
        .unwrap();
    assert!(!exp.status.success());
    assert!(String::from_utf8_lossy(&exp.stderr).contains("expired"));
    assert!(!creds_path.exists());
}

#[test]
fn portal_expired_jwt_and_latest_version_pull() {
    let tmp = TempDir::new("portal-expiry-latest");
    let creds_path = tmp.root.join("credentials.json");
    let adapters_dir = tmp.root.join("adapters");

    // 1. Expired JWT is reported cleanly by whoami and rejected by adapter commands
    let expired_jwt = make_test_jwt(&json!({
        "sub": "usr_old",
        "email": "old@moxxylabs.com",
        "org_slug": "legacy-org",
        "plan_tier": "pro",
        "roles": ["developer"],
        "has_dev_seat": true,
        "exp": 1_000_000
    }));
    fs::write(
        &creds_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "portal_url": "https://app.moxxylabs.com",
            "token_type": "Bearer",
            "entitlement_jwt": expired_jwt,
            "expires_at_unix": 1_000_000,
            "saved_at_unix": 999_000,
            "org_slug": "legacy-org",
            "has_dev_seat": true
        }))
        .unwrap(),
    )
    .unwrap();

    let whoami = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["whoami", "--json"])
        .output()
        .unwrap();
    assert!(whoami.status.success());
    let whoami_json: Value = serde_json::from_slice(&whoami.stdout).unwrap();
    assert_eq!(whoami_json["authenticated"], false);
    assert_eq!(whoami_json["expired"], true);
    assert_eq!(whoami_json["email"], "old@moxxylabs.com");

    let list_expired = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args(["adapter", "list"])
        .output()
        .unwrap();
    assert!(!list_expired.status.success());
    let stderr = String::from_utf8_lossy(&list_expired.stderr);
    assert!(stderr.contains("expired") && stderr.contains("turnq login"));

    // 2. Pull without @version omits `version` in POST body and resolves from signedManifest
    let fresh_jwt = make_test_jwt(&json!({
        "sub": "usr_ok",
        "email": "dev@moxxylabs.com",
        "org_slug": "moxxy",
        "exp": now_unix() + 3600
    }));
    let payload_bytes = b"safetensors-adapter-weights-v3.1.0".to_vec();
    let payload_sha = sha256_hex(&payload_bytes);
    let r2_bytes = payload_bytes.clone();
    let r2 = MockServer::start(move |_req| {
        MockResponse::bytes("200 OK", "application/octet-stream", r2_bytes.clone())
    });
    let r2_url = format!("{}/weights/adapter.safetensors?sig=1", r2.base_url);
    let sha_srv = payload_sha.clone();
    let portal = MockServer::start(move |req| {
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/registry/download");
        let body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(body["slug"], "mod-nextjs16-v2");
        assert!(
            body.get("version").is_none(),
            "version must be omitted when not specified"
        );
        MockResponse::json(
            "200 OK",
            &json!({
                "downloadUrl": r2_url,
                "provenanceId": "prov_latest",
                "publicKeyPem": "",
                "signedManifest": {
                    "payload": {
                        "schema": "moxxy.adapter.manifest.v1",
                        "release_id": "rel_310",
                        "slug": "mod-nextjs16-v2",
                        "version": "3.1.0",
                        "base_model": "Qwen3.8-27B",
                        "sha256": sha_srv,
                        "size_mb": 128.0,
                        "org_id": "org_1",
                        "user_id": "usr_ok",
                        "provenance_id": "prov_latest",
                        "issued_at": "2026-12-03T15:27:00Z",
                        "expires_at": "2026-12-03T15:32:00Z"
                    },
                    "kid": "kid-1",
                    "signature_b64": "sig-latest"
                }
            }),
        )
    });

    fs::write(
        &creds_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "portal_url": portal.base_url,
            "token_type": "Bearer",
            "entitlement_jwt": fresh_jwt,
            "expires_at_unix": now_unix() + 3600,
            "saved_at_unix": now_unix(),
            "org_slug": "moxxy",
            "has_dev_seat": true
        }))
        .unwrap(),
    )
    .unwrap();

    let pull = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .args([
            "adapter",
            "pull",
            "mod-nextjs16-v2",
            "--dir",
            adapters_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pull.status.success(),
        "pull latest failed: {}",
        String::from_utf8_lossy(&pull.stderr)
    );
    let expected_file = adapters_dir
        .join("mod-nextjs16-v2")
        .join("3.1.0")
        .join("adapter.safetensors");
    assert!(expected_file.is_file());
    assert_eq!(fs::read(&expected_file).unwrap(), payload_bytes);
}

#[test]
fn a_qwen4_adapter_pull_brings_both_base_shards_and_a_ready_profile() {
    let tmp = TempDir::new("portal-qwen4");
    let creds_path = tmp.root.join("credentials.json");
    let jwt = make_test_jwt(&json!({
        "sub": "usr_ok",
        "email": "dev@moxxylabs.com",
        "org_slug": "moxxy",
        "exp": now_unix() + 3600
    }));

    // slug, version, base model, bytes
    let releases = [
        (
            "kern-qwen4-iq4xs-engram",
            "0.1.0",
            "Qwen/Qwen4-35B-A3B (Apache-2.0)",
            b"GGUF engram shard".to_vec(),
        ),
        (
            "kern-qwen4-iq4xs-core",
            "0.1.0",
            "Qwen/Qwen4-35B-A3B (Apache-2.0)",
            b"GGUF core shard".to_vec(),
        ),
        (
            "mod-nextjs16-jsts-qwen4",
            "0.2.0",
            "Qwen/Qwen4-35B-A3B (UD-IQ4_XS)",
            b"GGUF qwen4 lora".to_vec(),
        ),
        (
            "kern-27b-q3",
            "0.2.0",
            "Qwen3.8-27B",
            b"GGUF another base".to_vec(),
        ),
    ];

    let stored = releases.clone();
    let r2 = MockServer::start(move |req| {
        let found = stored
            .iter()
            .find(|(slug, ..)| req.path.starts_with(&format!("/r2/{slug}.gguf")));
        match found {
            Some((.., bytes)) => {
                MockResponse::bytes("200 OK", "application/octet-stream", bytes.clone())
            }
            None => MockResponse::json("404 Not Found", &json!({"error": "not found"})),
        }
    });
    let r2_base = r2.base_url.clone();
    let listed = releases.clone();
    let engram_gone = Arc::new(AtomicBool::new(false));
    let gone = Arc::clone(&engram_gone);
    let core_too_large = Arc::new(AtomicBool::new(false));
    let too_large = Arc::clone(&core_too_large);
    let portal = MockServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/registry/catalog") => {
            let releases: Vec<Value> = listed
                .iter()
                .map(|(slug, version, base_model, bytes)| {
                    // A core of unknown size is taken whatever memory the host has.
                    let size_mb = match slug.ends_with("-core") {
                        true if too_large.load(Ordering::Relaxed) => 1e9,
                        true => 0.0,
                        false => 1.0,
                    };
                    json!({
                        "id": slug, "slug": slug, "name": slug, "version": version,
                        "baseModel": base_model, "sha256": sha256_hex(bytes),
                        "sizeMb": size_mb, "scope": "global"
                    })
                })
                .collect();
            MockResponse::json("200 OK", &json!({"orgSlug": "moxxy", "releases": releases}))
        }
        ("POST", "/api/registry/download") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let wanted = body["slug"].as_str().unwrap_or("");
            let found = listed
                .iter()
                .find(|(slug, version, ..)| *slug == wanted && body["version"] == *version)
                .filter(|_| !(wanted.ends_with("-engram") && gone.load(Ordering::Relaxed)));
            let Some((slug, version, base_model, bytes)) = found else {
                return MockResponse::json("404 Not Found", &json!({"error": "no release"}));
            };
            MockResponse::json(
                "200 OK",
                &json!({
                    "downloadUrl": format!("{r2_base}/r2/{slug}.gguf?sig=1"),
                    "provenanceId": "prov",
                    "publicKeyPem": "",
                    "signedManifest": {
                        "payload": {
                            "schema": "moxxy.adapter.manifest.v1",
                            "release_id": slug,
                            "slug": slug,
                            "version": version,
                            "base_model": base_model,
                            "sha256": sha256_hex(bytes),
                            "size_mb": 1.0
                        },
                        "kid": "kid-1",
                        "signature_b64": "sig"
                    }
                }),
            )
        }
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });

    fs::write(
        &creds_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "portal_url": portal.base_url,
            "token_type": "Bearer",
            "entitlement_jwt": jwt,
            "expires_at_unix": now_unix() + 3600,
            "saved_at_unix": now_unix(),
            "org_slug": "moxxy",
            "has_dev_seat": true
        }))
        .unwrap(),
    )
    .unwrap();

    let pull = |spec: &str, dir: &std::path::Path, config: &std::path::Path| {
        Command::new(turnq_bin())
            .env("TURNQ_CREDENTIALS_PATH", &creds_path)
            .env("TURNQ_STATE_DIR", &tmp.root)
            .env("TURNQ_CONFIG", config)
            .args(["pull", spec, "--json", "--dir", dir.to_str().unwrap()])
            .output()
            .unwrap()
    };
    let downloads = |server: &MockServer| -> Vec<String> {
        server
            .captured()
            .iter()
            .filter(|req| req.path == "/api/registry/download")
            .map(|req| {
                let body: Value = serde_json::from_slice(&req.body).unwrap();
                format!(
                    "{}@{}",
                    body["slug"].as_str().unwrap(),
                    body["version"].as_str().unwrap()
                )
            })
            .collect()
    };

    // One command brings the adapter and both shards of its base.
    let adapters_dir = tmp.root.join("adapters");
    let config = tmp.root.join("config.toml");
    let first = pull("mod-nextjs16-jsts-qwen4@0.2.0", &adapters_dir, &config);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let result: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(result["slug"], "mod-nextjs16-jsts-qwen4");
    assert_eq!(result["base_model_pull"]["slug"], "kern-qwen4-iq4xs-core");
    assert_eq!(
        result["base_model_pull"]["shard_pull"]["slug"],
        "kern-qwen4-iq4xs-engram"
    );
    assert_eq!(
        downloads(&portal),
        [
            "mod-nextjs16-jsts-qwen4@0.2.0",
            "kern-qwen4-iq4xs-core@0.1.0",
            "kern-qwen4-iq4xs-engram@0.1.0"
        ]
    );
    let stored_as =
        |slug: &str, version: &str| adapters_dir.join(slug).join(version).join("adapter.gguf");
    let core = stored_as("kern-qwen4-iq4xs-core", "0.1.0");
    let engram = stored_as("kern-qwen4-iq4xs-engram", "0.1.0");
    assert_eq!(fs::read(&core).unwrap(), b"GGUF core shard");
    assert_eq!(fs::read(&engram).unwrap(), b"GGUF engram shard");
    assert!(!adapters_dir.join("kern-27b-q3").exists());

    // The profile starts the engine with the second shard kept out of GPU memory.
    let written: toml::Value = toml::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
    assert_eq!(written["default_profile"].as_str(), Some("kern-qwen4"));
    assert_eq!(
        written["models"]["kern-qwen4"]["file"].as_str(),
        core.to_str()
    );
    let profile = &written["profiles"]["kern-qwen4"];
    assert_eq!(profile["reasoning"].as_str(), Some("on"));
    let args: Vec<_> = profile["extra_args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|arg| arg.as_str().unwrap())
        .collect();
    assert_eq!(
        &args[..10],
        [
            "--ple",
            engram.to_str().unwrap(),
            "-ot",
            "per_layer_token_embd=CPU",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "--reasoning-budget",
            "1024",
        ]
    );
    assert_eq!(args.len(), 12);
    assert_eq!(args[10], "--cache-ram");
    assert!(
        matches!(args[11], "1024" | "2048" | "4096"),
        "unexpected --cache-ram cap: {}",
        args[11]
    );
    assert_eq!(
        profile["adapters"].as_array().unwrap()[0].as_str(),
        Some("nextjs16-qwen4")
    );
    assert_eq!(
        written["adapters"]["nextjs16-qwen4"]["base"].as_str(),
        Some("kern-qwen4")
    );

    // A second pull finds all three files on disk.
    let fetched = r2.captured().len();
    assert_eq!(fetched, 3);
    let again = pull("mod-nextjs16-jsts-qwen4@0.2.0", &adapters_dir, &config);
    assert!(again.status.success());
    assert_eq!(r2.captured().len(), fetched);

    // Without the second shard there is no model to run: no profile is written
    // for the adapter, and pulling the core itself fails.
    engram_gone.store(true, Ordering::Relaxed);
    let other_dir = tmp.root.join("adapters-2");
    let other_config = tmp.root.join("config-2.toml");
    let partial = pull("mod-nextjs16-jsts-qwen4@0.2.0", &other_dir, &other_config);
    assert!(partial.status.success());
    let result: Value = serde_json::from_slice(&partial.stdout).unwrap();
    assert!(result.get("base_model_pull").is_none());
    assert!(result["base_model_note"]
        .as_str()
        .unwrap()
        .contains("second shard kern-qwen4-iq4xs-engram"));
    assert!(!other_config.exists());
    let core_only = pull("kern-qwen4-iq4xs-core@0.1.0", &other_dir, &other_config);
    assert!(!core_only.status.success());
    assert!(String::from_utf8_lossy(&core_only.stderr)
        .contains("cannot run without its second shard kern-qwen4-iq4xs-engram"));
    assert!(!other_config.exists());

    // A core larger than this host can run is not downloaded. TurnQ reads the
    // memory size on macOS and Linux.
    if cfg!(any(target_os = "macos", target_os = "linux")) {
        core_too_large.store(true, Ordering::Relaxed);
        let small_dir = tmp.root.join("adapters-small");
        let small_config = tmp.root.join("config-small.toml");
        let small = pull("mod-nextjs16-jsts-qwen4@0.2.0", &small_dir, &small_config);
        core_too_large.store(false, Ordering::Relaxed);
        assert!(small.status.success());
        let result: Value = serde_json::from_slice(&small.stdout).unwrap();
        assert!(result.get("base_model_pull").is_none());
        let note = result["base_model_note"].as_str().unwrap();
        assert!(
            note.contains(
                "Qwen4 does not fit in this machine's memory: kern-qwen4-iq4xs-core needs about"
            ),
            "{note}"
        );
        assert!(!small_dir.join("kern-qwen4-iq4xs-core").exists());
        assert!(!small_config.exists());
        assert_eq!(
            downloads(&portal).last().map(String::as_str),
            Some("mod-nextjs16-jsts-qwen4@0.2.0")
        );
    }
}

#[test]
fn install_kern_35b_pulls_fitting_core_engram_and_all_qwen4_adapters() {
    let tmp = TempDir::new("install-qwen4-bundle");
    let creds_path = tmp.root.join("credentials.json");
    let jwt = make_test_jwt(&json!({
        "sub": "usr_ok",
        "email": "dev@moxxylabs.com",
        "org_slug": "moxxy",
        "exp": now_unix() + 3600
    }));

    let releases = [
        (
            "kern-qwen4-iq4xs-engram",
            "0.1.0",
            "Qwen/Qwen4-35B-A3B (Apache-2.0)",
            b"GGUF engram shard".to_vec(),
        ),
        (
            "kern-qwen4-iq4xs-core",
            "0.1.0",
            "Qwen/Qwen4-35B-A3B (Apache-2.0)",
            b"GGUF core shard".to_vec(),
        ),
        (
            "mod-nextjs16-jsts-qwen4",
            "0.2.0",
            "Qwen/Qwen4-35B-A3B (UD-IQ4_XS)",
            b"GGUF nextjs16 qwen4 lora".to_vec(),
        ),
        (
            "mod-python-qwen4",
            "0.1.0",
            "Qwen/Qwen4-35B-A3B (UD-IQ4_XS)",
            b"GGUF python qwen4 lora".to_vec(),
        ),
        (
            "mod-legacy-27b",
            "1.0.0",
            "Qwen3.8-27B",
            b"GGUF legacy 27b lora".to_vec(),
        ),
    ];

    let stored = releases.clone();
    let r2 = MockServer::start(move |req| {
        let found = stored
            .iter()
            .find(|(slug, ..)| req.path.starts_with(&format!("/r2/{slug}.gguf")));
        match found {
            Some((.., bytes)) => {
                MockResponse::bytes("200 OK", "application/octet-stream", bytes.clone())
            }
            None => MockResponse::json("404 Not Found", &json!({"error": "not found"})),
        }
    });
    let r2_base = r2.base_url.clone();
    let listed = releases.clone();
    let core_too_large = Arc::new(AtomicBool::new(false));
    let too_large = Arc::clone(&core_too_large);
    let portal = MockServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/registry/catalog") => {
            let releases: Vec<Value> = listed
                .iter()
                .map(|(slug, version, base_model, bytes)| {
                    let size_mb = match slug.ends_with("-core") {
                        true if too_large.load(Ordering::Relaxed) => 1e9,
                        true => 0.0,
                        false => 1.0,
                    };
                    json!({
                        "id": slug, "slug": slug, "name": slug, "version": version,
                        "baseModel": base_model, "sha256": sha256_hex(bytes),
                        "sizeMb": size_mb, "scope": "global"
                    })
                })
                .collect();
            MockResponse::json("200 OK", &json!({"orgSlug": "moxxy", "releases": releases}))
        }
        ("POST", "/api/registry/download") => {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let wanted = body["slug"].as_str().unwrap_or("");
            let found = listed
                .iter()
                .find(|(slug, version, ..)| *slug == wanted && body["version"] == *version);
            let Some((slug, version, base_model, bytes)) = found else {
                return MockResponse::json("404 Not Found", &json!({"error": "no release"}));
            };
            MockResponse::json(
                "200 OK",
                &json!({
                    "downloadUrl": format!("{r2_base}/r2/{slug}.gguf?sig=1"),
                    "provenanceId": "prov",
                    "publicKeyPem": "",
                    "signedManifest": {
                        "payload": {
                            "schema": "moxxy.adapter.manifest.v1",
                            "release_id": slug,
                            "slug": slug,
                            "version": version,
                            "base_model": base_model,
                            "sha256": sha256_hex(bytes),
                            "size_mb": 1.0
                        },
                        "kid": "kid-1",
                        "signature_b64": "sig"
                    }
                }),
            )
        }
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });

    fs::write(
        &creds_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "portal_url": portal.base_url,
            "token_type": "Bearer",
            "entitlement_jwt": jwt,
            "expires_at_unix": now_unix() + 3600,
            "saved_at_unix": now_unix(),
            "org_slug": "moxxy",
            "has_dev_seat": true
        }))
        .unwrap(),
    )
    .unwrap();

    let bundle_dir = tmp.root.join("bundle");
    let config = tmp.root.join("config.toml");
    let run_install = |dir: &std::path::Path, cfg: &std::path::Path| {
        Command::new(turnq_bin())
            .env("TURNQ_CREDENTIALS_PATH", &creds_path)
            .env("TURNQ_STATE_DIR", &tmp.root)
            .env("TURNQ_CONFIG", cfg)
            .args([
                "install",
                "kern@35B",
                "--dir",
                dir.to_str().unwrap(),
                "--config",
                cfg.to_str().unwrap(),
            ])
            .output()
            .unwrap()
    };

    let first = run_install(&bundle_dir, &config);
    assert!(
        first.status.success(),
        "bundle install failed: stdout={} stderr={}",
        String::from_utf8_lossy(&first.stdout),
        String::from_utf8_lossy(&first.stderr)
    );
    let stdout = String::from_utf8_lossy(&first.stdout);
    assert!(stdout.contains("Installed bundle 'kern-qwen4'"), "{stdout}");
    assert!(stdout.contains("nextjs16-qwen4"), "{stdout}");
    assert!(stdout.contains("polyglot-py-qwen4"), "{stdout}");

    let downloaded: Vec<String> = portal
        .captured()
        .iter()
        .filter(|req| req.path == "/api/registry/download")
        .map(|req| {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            body["slug"].as_str().unwrap().to_owned()
        })
        .collect();
    assert_eq!(
        downloaded,
        [
            "kern-qwen4-iq4xs-core",
            "kern-qwen4-iq4xs-engram",
            "mod-nextjs16-jsts-qwen4",
            "mod-python-qwen4",
        ]
    );

    let written: toml::Value = toml::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
    assert_eq!(written["default_profile"].as_str(), Some("kern-qwen4"));
    let profile = &written["profiles"]["kern-qwen4"];
    assert!((profile["temperature"].as_float().unwrap() - 0.2).abs() < 1e-6);
    let adapters: Vec<&str> = profile["adapters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect();
    assert_eq!(adapters, ["nextjs16-qwen4", "polyglot-py-qwen4"]);
    assert_eq!(
        written["adapters"]["nextjs16-qwen4"]["base"].as_str(),
        Some("kern-qwen4")
    );
    assert_eq!(
        written["adapters"]["polyglot-py-qwen4"]["base"].as_str(),
        Some("kern-qwen4")
    );
    let engram = bundle_dir
        .join("kern-qwen4-iq4xs-engram")
        .join("0.1.0")
        .join("adapter.gguf");
    let extra: Vec<&str> = profile["extra_args"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect();
    assert_eq!(extra[0], "--ple");
    assert_eq!(extra[1], engram.to_str().unwrap());
    assert_eq!(extra[2], "-ot");
    assert_eq!(extra[3], "per_layer_token_embd=CPU");

    // Re-running reuses all 4 cached artifacts without re-downloading from R2.
    let fetched = r2.captured().len();
    assert_eq!(fetched, 4);
    let again = run_install(&bundle_dir, &config);
    assert!(again.status.success());
    assert_eq!(r2.captured().len(), fetched);

    // Plain `adapter list` hides the technical `-engram` shard and merges its size into `-core`,
    // while `--json` preserves all raw catalog releases for programmatic pulls.
    let list_plain = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", &tmp.root)
        .env("TURNQ_CONFIG", &config)
        .env_remove("TURNQ_PORTAL_URL")
        .args(["adapter", "list"])
        .output()
        .unwrap();
    assert!(list_plain.status.success());
    let list_plain_out = String::from_utf8_lossy(&list_plain.stdout);
    assert!(list_plain_out.contains("kern-qwen4-iq4xs-core"));
    assert!(list_plain_out.contains("2 shards (auto)"));
    assert!(!list_plain_out.contains("kern-qwen4-iq4xs-engram"));

    let list_json = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_STATE_DIR", &tmp.root)
        .env("TURNQ_CONFIG", &config)
        .env_remove("TURNQ_PORTAL_URL")
        .args(["adapter", "list", "--json"])
        .output()
        .unwrap();
    assert!(list_json.status.success());
    let json_val: Value = serde_json::from_slice(&list_json.stdout).unwrap();
    let slugs: Vec<&str> = json_val["releases"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["slug"].as_str())
        .collect();
    assert!(slugs.contains(&"kern-qwen4-iq4xs-core"));
    assert!(slugs.contains(&"kern-qwen4-iq4xs-engram"));

    // When no published Qwen4 core fits host RAM, install fails clearly without writing config.
    if cfg!(any(target_os = "macos", target_os = "linux")) {
        core_too_large.store(true, Ordering::Relaxed);
        let small_dir = tmp.root.join("bundle-small");
        let small_cfg = tmp.root.join("config-small.toml");
        let small = run_install(&small_dir, &small_cfg);
        core_too_large.store(false, Ordering::Relaxed);
        assert!(!small.status.success());
        assert!(String::from_utf8_lossy(&small.stderr)
            .contains("Qwen4 does not fit in this machine's memory"));
        assert!(!small_cfg.exists());
    }
}

#[test]
fn pack_pull_and_sync_verify_ed25519_signature_and_reject_tampering() {
    use base64::engine::general_purpose::STANDARD;
    use ed25519_dalek::{Signer, SigningKey};

    let tmp = TempDir::new("pack-pull-sync");
    let foundry_dir = tmp.root.join("foundry");
    let creds_path = tmp.root.join("credentials.json");
    let ws = tmp.root.join("py-workspace");
    fs::create_dir_all(&ws).unwrap();
    fs::write(
        ws.join("pyproject.toml"),
        "[project]\nname = \"demo\"\ndependencies = [\"pydantic>=2.8,<3\"]\n",
    )
    .unwrap();

    let signing_key = SigningKey::from_bytes(&[0x5au8; 32]);
    let verifying_key = signing_key.verifying_key();
    let spki_prefix: [u8; 12] = [
        0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
    ];
    let mut spki_der = Vec::with_capacity(44);
    spki_der.extend_from_slice(&spki_prefix);
    spki_der.extend_from_slice(verifying_key.as_bytes());
    let pub_pem = format!(
        "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
        STANDARD.encode(&spki_der)
    );

    let pack_json = json!({
        "name": "pydantic2",
        "title": "Pydantic v2",
        "version": "2.10.0",
        "ecosystem": "pypi",
        "semver_range": ">=2.0.0 <3.0.0",
        "packages": ["pydantic"],
        "files": [],
        "chunks": [
            {
                "path": "packs/pydantic2/card-a.md",
                "kind": "doc",
                "symbol": "model_validate and model_dump (replaces parse_obj and dict)",
                "start_line": 0,
                "end_line": 0,
                "content": "In Pydantic v2 use Model.model_validate(data) and instance.model_dump() instead of parse_obj() and dict()."
            }
        ]
    });
    let pack_bytes = serde_json::to_vec_pretty(&pack_json).unwrap();
    let pack_sha = sha256_hex(&pack_bytes);

    let r2_bytes = pack_bytes.clone();
    let r2 = MockServer::start(move |req| {
        if req.path == "/packs/pydantic2.json" {
            MockResponse::bytes("200 OK", "application/json", r2_bytes.clone())
        } else {
            MockResponse::json("404 Not Found", &json!({"error": "missing"}))
        }
    });

    let r2_url = r2.base_url.clone();
    let pub_pem_srv = pub_pem.clone();
    let sha_srv = pack_sha.clone();
    let tamper_sig = Arc::new(AtomicBool::new(false));
    let tamper_flag = Arc::clone(&tamper_sig);

    let portal = MockServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/registry/catalog") => MockResponse::json(
            "200 OK",
            &json!({
                "orgSlug": "moxxy",
                "planTier": "pro",
                "hasDevSeat": true,
                "releases": [
                    {
                        "id": "rel-pydantic2",
                        "slug": "pack-pydantic2",
                        "name": "Pydantic v2 Doc Pack",
                        "version": "2.10.0",
                        "kind": "pack",
                        "ecosystem": "pypi",
                        "semver_range": ">=2.0.0 <3.0.0",
                        "packages": ["pydantic"],
                        "sha256": sha_srv,
                        "sizeMb": 0.01,
                        "scope": "global"
                    },
                    {
                        "id": "rel-pydantic1",
                        "slug": "pack-pydantic1",
                        "name": "Pydantic v1 Doc Pack",
                        "version": "1.10.0",
                        "kind": "pack",
                        "ecosystem": "pypi",
                        "semver_range": ">=1.0.0 <2.0.0",
                        "packages": ["pydantic"],
                        "sha256": sha_srv,
                        "sizeMb": 0.01,
                        "scope": "global"
                    }
                ]
            }),
        ),
        ("POST", "/api/registry/download") => {
            let payload = json!({
                "base_model": "",
                "provenance_id": "prov-pydantic2",
                "schema": "moxxy.release.signature.v1",
                "sha256": sha_srv,
                "size_mb": 0.01,
                "slug": "pack-pydantic2",
                "version": "2.10.0"
            });
            // Canonical sorted-key compact JSON bytes (serde_json Map is BTreeMap).
            let canonical = serde_json::to_vec(&payload).unwrap();
            let sig = signing_key.sign(&canonical);
            let mut sig_bytes = sig.to_bytes();
            if tamper_flag.load(Ordering::Relaxed) {
                sig_bytes[0] ^= 0xff;
            }
            MockResponse::json(
                "200 OK",
                &json!({
                    "downloadUrl": format!("{r2_url}/packs/pydantic2.json"),
                    "provenanceId": "prov-pydantic2",
                    "publicKeyPem": pub_pem_srv,
                    "signedManifest": {
                        "payload": payload,
                        "kid": "moxxy-pack-k1",
                        "signature_b64": STANDARD.encode(sig_bytes),
                    }
                }),
            )
        }
        _ => MockResponse::json("404 Not Found", &json!({"error": "not found"})),
    });

    let exp = now_unix() + 3600;
    let jwt = make_test_jwt(&json!({
        "sub": "user-pack",
        "email": "dev@moxxylabs.com",
        "orgSlug": "moxxy",
        "planTier": "pro",
        "hasDevSeat": true,
        "exp": exp
    }));
    fs::write(
        &creds_path,
        serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "portal_url": portal.base_url,
            "token_type": "Bearer",
            "entitlement_jwt": jwt,
            "expires_at_unix": exp,
            "saved_at_unix": now_unix(),
            "has_dev_seat": true,
            "public_key_pem": pub_pem,
        }))
        .unwrap(),
    )
    .unwrap();

    // 1. Tampered Ed25519 signature MUST fail and install nothing.
    tamper_sig.store(true, Ordering::Relaxed);
    let bad = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_FOUNDRY_DIR", &foundry_dir)
        .args(["pack", "pull", "pack-pydantic2@2.10.0", "--json"])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "tampered signature must be rejected");
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("Ed25519 signature verification failed"),
        "{}",
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(!foundry_dir.join("packs/pydantic2.json").exists());
    tamper_sig.store(false, Ordering::Relaxed);

    // 2. `turnq pack sync` scans pyproject.toml, matches pydantic2 (>=2.8,<3) while skipping pydantic1,
    //    verifies Ed25519 + SHA-256, and installs pydantic2.json + pydantic2.sig.json.
    let sync = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_FOUNDRY_DIR", &foundry_dir)
        .args(["pack", "sync", ws.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        sync.status.success(),
        "pack sync failed: {}",
        String::from_utf8_lossy(&sync.stderr)
    );
    let sync_json: Value = serde_json::from_slice(&sync.stdout).unwrap();
    assert_eq!(sync_json["matched_slugs"], json!(["pack-pydantic2@2.10.0"]));
    assert_eq!(sync_json["pulled"][0]["pack_name"], "pydantic2");
    assert_eq!(sync_json["pulled"][0]["verified_ed25519"], true);
    assert_eq!(sync_json["pulled"][0]["cached"], false);
    assert!(foundry_dir.join("packs/pydantic2.json").is_file());
    assert!(foundry_dir.join("packs/pydantic2.sig.json").is_file());

    // 3. Installed pack is immediately searchable via `turnq pack search` and second pull hits cache.
    let search = Command::new(turnq_bin())
        .env("TURNQ_FOUNDRY_DIR", &foundry_dir)
        .args([
            "pack",
            "search",
            "model_validate model_dump parse_obj",
            "--pack",
            "pydantic2",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(search.status.success());
    let hits: Value = serde_json::from_slice(&search.stdout).unwrap();
    assert_eq!(hits[0]["index"], "pydantic2");

    let cached_pull = Command::new(turnq_bin())
        .env("TURNQ_CREDENTIALS_PATH", &creds_path)
        .env("TURNQ_FOUNDRY_DIR", &foundry_dir)
        .args(["pack", "pull", "pack-pydantic2@2.10.0", "--json"])
        .output()
        .unwrap();
    assert!(cached_pull.status.success());
    let cached_json: Value = serde_json::from_slice(&cached_pull.stdout).unwrap();
    assert_eq!(cached_json["cached"], true);
    assert_eq!(cached_json["verified_ed25519"], true);
}

const REFRESH_PATH: &str = "/api/registry/session/refresh";
const LOGOUT_PATH: &str = "/api/registry/session/logout";
// Nothing listens on the tcpmux port, so a connection is refused at once.
const UNREACHABLE_PORTAL: &str = "http://127.0.0.1:1";

fn session_jwt(email: &str, exp: u64) -> String {
    make_test_jwt(&json!({
        "sub": "usr_session",
        "email": email,
        "org_slug": "moxxy",
        "has_dev_seat": true,
        "foundry_access": true,
        "exp": exp
    }))
}

/// Writes credentials as `turnq login` leaves them and returns the file's bytes.
fn write_session(
    creds_path: &Path,
    portal_url: &str,
    jwt: &str,
    refresh_token: Option<&str>,
) -> Vec<u8> {
    let mut creds = json!({
        "schema_version": 1,
        "portal_url": portal_url,
        "token_type": "Bearer",
        "entitlement_jwt": jwt,
        "saved_at_unix": 1_700_000_000u64,
        "kid": "kid-1",
        "org_slug": "moxxy",
        "has_dev_seat": true
    });
    if let Some(token) = refresh_token {
        creds["refresh_token"] = json!(token);
    }
    let bytes = serde_json::to_vec_pretty(&creds).unwrap();
    fs::write(creds_path, &bytes).unwrap();
    bytes
}

fn stored_session(creds_path: &Path) -> Value {
    serde_json::from_slice(&fs::read(creds_path).unwrap()).unwrap()
}

fn turnq(creds_path: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(turnq_bin());
    command
        .env("TURNQ_CREDENTIALS_PATH", creds_path)
        .env("TURNQ_STATE_DIR", creds_path.parent().unwrap())
        .env("TURNQ_CONFIG", creds_path.with_file_name("config.toml"))
        .env("TURNQ_FOUNDRY_DIR", creds_path.with_file_name("foundry"))
        .env_remove("TURNQ_PORTAL_URL")
        .args(args);
    command
}

fn refreshed_session(jwt: &str) -> MockResponse {
    MockResponse::json(
        "200 OK",
        &json!({
            "token_type": "Bearer",
            "entitlement_jwt": jwt,
            "expires_in": 3600,
            "kid": "kid-2",
            "public_key_pem": "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEAtest\n-----END PUBLIC KEY-----\n",
            "org_slug": "moxxy",
            "has_dev_seat": true,
            "has_foundry_access": true,
            "refresh_expires_in": 2_592_000
        }),
    )
}

fn empty_catalog_for(jwt: &str, req: &CapturedRequest) -> MockResponse {
    let auth = req.headers.get("authorization").map(String::as_str);
    if auth != Some(&format!("Bearer {jwt}")) {
        return MockResponse::json("401 Unauthorized", &json!({"error": "invalid token"}));
    }
    MockResponse::json("200 OK", &json!({"orgSlug": "moxxy", "releases": []}))
}

fn paths(server: &MockServer) -> Vec<String> {
    server.captured().into_iter().map(|req| req.path).collect()
}

#[test]
fn an_expired_session_is_refreshed_before_a_registry_call() {
    let tmp = TempDir::new("session-refresh");
    let creds_path = tmp.root.join("credentials.json");
    let old_jwt = session_jwt("old@moxxylabs.com", now_unix() - 60);
    let new_exp = now_unix() + 3600;
    let new_jwt = session_jwt("new@moxxylabs.com", new_exp);

    let issued = new_jwt.clone();
    let portal = MockServer::start(move |req| match (req.method.as_str(), req.path.as_str()) {
        ("POST", REFRESH_PATH) => refreshed_session(&issued),
        ("GET", "/api/registry/catalog") => empty_catalog_for(&issued, req),
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });
    write_session(&creds_path, &portal.base_url, &old_jwt, Some("rt_keep_me"));

    let list = turnq(&creds_path, &["adapter", "list", "--json"])
        .output()
        .unwrap();
    assert!(
        list.status.success(),
        "adapter list failed: {}",
        String::from_utf8_lossy(&list.stderr)
    );
    let printed = format!(
        "{}{}",
        String::from_utf8_lossy(&list.stdout),
        String::from_utf8_lossy(&list.stderr)
    );
    for secret in ["rt_keep_me", old_jwt.as_str(), new_jwt.as_str()] {
        assert!(!printed.contains(secret), "a token was printed: {printed}");
    }

    let stored = stored_session(&creds_path);
    assert_eq!(stored["entitlement_jwt"], new_jwt);
    assert_eq!(stored["refresh_token"], "rt_keep_me");
    assert_eq!(stored["expires_at_unix"], new_exp);
    assert_eq!(stored["expires_in"], 3600);
    assert_eq!(stored["kid"], "kid-2");
    assert_eq!(stored["has_foundry_access"], true);
    assert_eq!(stored["portal_url"], portal.base_url);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&creds_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "credentials.json must have 0600 permissions");
    }

    let captured = portal.captured();
    assert_eq!(paths(&portal), [REFRESH_PATH, "/api/registry/catalog"]);
    assert_eq!(captured[0].method, "POST");
    let sent: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(sent, json!({"refresh_token": "rt_keep_me"}));

    // The refreshed session is used as is by the next command.
    let again = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(again.status.success());
    assert_eq!(
        paths(&portal),
        [
            REFRESH_PATH,
            "/api/registry/catalog",
            "/api/registry/catalog"
        ]
    );
}

#[test]
fn a_rotated_refresh_token_replaces_the_stored_one() {
    let tmp = TempDir::new("session-rotate");
    let creds_path = tmp.root.join("credentials.json");
    let old_jwt = session_jwt("old@moxxylabs.com", now_unix() - 60);
    let new_jwt = session_jwt("new@moxxylabs.com", now_unix() + 3600);

    let issued = new_jwt.clone();
    let portal = MockServer::start(move |_req| {
        MockResponse::json(
            "200 OK",
            &json!({"entitlement_jwt": issued, "refresh_token": "rt_rotated"}),
        )
    });
    write_session(&creds_path, &portal.base_url, &old_jwt, Some("rt_first"));

    let whoami = turnq(&creds_path, &["whoami", "--json"]).output().unwrap();
    assert!(whoami.status.success());
    let stored = stored_session(&creds_path);
    assert_eq!(stored["entitlement_jwt"], new_jwt);
    assert_eq!(stored["refresh_token"], "rt_rotated");
    // Fields the answer leaves out keep their stored values.
    assert_eq!(stored["kid"], "kid-1");
    assert_eq!(stored["org_slug"], "moxxy");
    assert_eq!(stored["has_dev_seat"], true);
}

#[test]
fn an_ended_session_asks_for_a_new_login_and_keeps_the_file() {
    let tmp = TempDir::new("session-ended");
    let creds_path = tmp.root.join("credentials.json");
    let old_jwt = session_jwt("old@moxxylabs.com", now_unix() - 60);

    let portal = MockServer::start(|req| {
        let sent: Value = serde_json::from_slice(&req.body).unwrap_or_default();
        match (req.path.as_str(), sent["refresh_token"].as_str()) {
            (REFRESH_PATH, Some("rt_revoked")) => MockResponse::json(
                "401 Unauthorized",
                &json!({"error": "Refresh token is not valid.", "code": "INVALID_REFRESH_TOKEN"}),
            ),
            (REFRESH_PATH, Some("rt_no_org")) => MockResponse::json(
                "403 Forbidden",
                &json!({
                    "error": "This account is not a member of any organization.",
                    "code": "NO_ORG_MEMBERSHIP"
                }),
            ),
            _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
        }
    });

    let before = write_session(&creds_path, &portal.base_url, &old_jwt, Some("rt_revoked"));
    let revoked = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(!revoked.status.success());
    let stderr = String::from_utf8_lossy(&revoked.stderr);
    assert!(
        stderr.contains("session is no longer valid") && stderr.contains("turnq login"),
        "stderr={stderr}"
    );
    assert!(!stderr.contains("rt_revoked"), "stderr={stderr}");
    assert_eq!(fs::read(&creds_path).unwrap(), before);

    // The portal's answer is final even while the stored token has a minute left.
    let closing = session_jwt("old@moxxylabs.com", now_unix() + 60);
    let before = write_session(&creds_path, &portal.base_url, &closing, Some("rt_revoked"));
    let early = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(!early.status.success());
    let stderr = String::from_utf8_lossy(&early.stderr);
    assert!(stderr.contains("turnq login"), "stderr={stderr}");
    assert_eq!(fs::read(&creds_path).unwrap(), before);

    let before = write_session(&creds_path, &portal.base_url, &old_jwt, Some("rt_no_org"));
    let no_org = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(!no_org.status.success());
    let stderr = String::from_utf8_lossy(&no_org.stderr);
    assert!(
        stderr.contains("workspace membership is not active") && stderr.contains("turnq login"),
        "stderr={stderr}"
    );
    assert_eq!(fs::read(&creds_path).unwrap(), before);

    assert_eq!(paths(&portal), [REFRESH_PATH, REFRESH_PATH, REFRESH_PATH]);
}

#[test]
fn a_refusal_without_the_portal_code_does_not_end_the_session() {
    let tmp = TempDir::new("session-firewall");
    let creds_path = tmp.root.join("credentials.json");
    // Still valid, but inside the refresh window.
    let jwt = session_jwt("dev@moxxylabs.com", now_unix() + 60);

    let accepted = jwt.clone();
    let portal = MockServer::start(move |req| match req.path.as_str() {
        REFRESH_PATH => MockResponse::bytes(
            "403 Forbidden",
            "text/html",
            b"<html>Checking your browser</html>".to_vec(),
        ),
        "/api/registry/catalog" => empty_catalog_for(&accepted, req),
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });
    let before = write_session(&creds_path, &portal.base_url, &jwt, Some("rt_live"));

    let list = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(
        list.status.success(),
        "adapter list failed: {}",
        String::from_utf8_lossy(&list.stderr)
    );
    assert_eq!(fs::read(&creds_path).unwrap(), before);
}

#[test]
fn a_refresh_that_cannot_reach_the_portal_fails_only_once_the_session_expired() {
    let tmp = TempDir::new("session-offline");
    let creds_path = tmp.root.join("credentials.json");

    let expired = session_jwt("dev@moxxylabs.com", now_unix() - 60);
    let before = write_session(&creds_path, UNREACHABLE_PORTAL, &expired, Some("rt_live"));
    let list = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(!list.status.success());
    let stderr = String::from_utf8_lossy(&list.stderr);
    assert!(
        stderr.contains("Could not refresh your MoxxyLabs session"),
        "stderr={stderr}"
    );
    assert!(stderr.contains("turnq login"), "stderr={stderr}");
    assert!(!stderr.contains("rt_live"), "stderr={stderr}");
    assert_eq!(fs::read(&creds_path).unwrap(), before);

    // Inside the refresh window the stored token still works.
    let closing = session_jwt("dev@moxxylabs.com", now_unix() + 60);
    let before = write_session(&creds_path, UNREACHABLE_PORTAL, &closing, Some("rt_live"));
    let status = turnq(&creds_path, &["foundry", "status", "--json"])
        .output()
        .unwrap();
    assert!(status.status.success(), "{status:?}");
    let status: Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["has_access"], true, "{status}");
    assert_eq!(fs::read(&creds_path).unwrap(), before);
}

#[test]
fn a_failed_refresh_is_not_repeated_within_one_command() {
    let tmp = TempDir::new("session-backoff");
    let creds_path = tmp.root.join("credentials.json");
    let adapters_dir = tmp.root.join("adapters");
    // Still valid, but inside the refresh window.
    let jwt = session_jwt("dev@moxxylabs.com", now_unix() + 60);

    let payload = b"GGUF adapter weights".to_vec();
    let payload_sha = sha256_hex(&payload);
    let r2 = MockServer::start(move |_req| {
        MockResponse::bytes("200 OK", "application/octet-stream", payload.clone())
    });
    let r2_url = format!("{}/weights/adapter.gguf?sig=1", r2.base_url);
    let accepted = jwt.clone();
    let portal = MockServer::start(move |req| match req.path.as_str() {
        REFRESH_PATH => {
            MockResponse::json("503 Service Unavailable", &json!({"error": "try later"}))
        }
        "/api/registry/download" => MockResponse::json(
            "200 OK",
            &json!({
                "downloadUrl": r2_url,
                "provenanceId": "prov",
                "publicKeyPem": "",
                "signedManifest": {
                    "payload": {
                        "schema": "moxxy.adapter.manifest.v1",
                        "release_id": "rel",
                        "slug": "mod-demo",
                        "version": "1.0.0",
                        "base_model": "Qwen3.8-27B",
                        "sha256": payload_sha,
                        "size_mb": 1.0
                    },
                    "kid": "kid-1",
                    "signature_b64": "sig"
                }
            }),
        ),
        "/api/registry/catalog" => empty_catalog_for(&accepted, req),
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });
    write_session(&creds_path, &portal.base_url, &jwt, Some("rt_live"));

    // The pull reads the credentials for the download and again for the base model lookup.
    let pull = turnq(
        &creds_path,
        &[
            "pull",
            "mod-demo@1.0.0",
            "--json",
            "--dir",
            adapters_dir.to_str().unwrap(),
        ],
    )
    .output()
    .unwrap();
    assert!(
        pull.status.success(),
        "pull failed: {}",
        String::from_utf8_lossy(&pull.stderr)
    );
    assert_eq!(
        paths(&portal),
        [
            REFRESH_PATH,
            "/api/registry/download",
            "/api/registry/catalog"
        ]
    );
}

#[test]
fn a_session_that_is_still_valid_is_not_refreshed() {
    let tmp = TempDir::new("session-valid");
    let creds_path = tmp.root.join("credentials.json");
    let jwt = session_jwt("dev@moxxylabs.com", now_unix() + 3600);

    let accepted = jwt.clone();
    let portal = MockServer::start(move |req| match req.path.as_str() {
        "/api/registry/catalog" => empty_catalog_for(&accepted, req),
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });
    let before = write_session(&creds_path, &portal.base_url, &jwt, Some("rt_live"));

    let list = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(list.status.success());
    let status = turnq(&creds_path, &["foundry", "status", "--json"])
        .output()
        .unwrap();
    assert!(status.status.success());
    let whoami = turnq(&creds_path, &["whoami"]).output().unwrap();
    assert!(whoami.status.success());

    assert_eq!(paths(&portal), ["/api/registry/catalog"]);
    assert_eq!(fs::read(&creds_path).unwrap(), before);
}

#[test]
fn a_session_without_a_refresh_token_expires_as_before() {
    let tmp = TempDir::new("session-no-refresh-token");
    let creds_path = tmp.root.join("credentials.json");
    let expired = session_jwt("dev@moxxylabs.com", now_unix() - 60);
    let portal = MockServer::start(|_req| MockResponse::json("200 OK", &json!({})));

    // A token with no stored portal to send it to is not sent to the default one.
    for (portal_url, refresh_token) in [
        (portal.base_url.as_str(), None),
        (portal.base_url.as_str(), Some("")),
        ("", Some("rt_live")),
    ] {
        let before = write_session(&creds_path, portal_url, &expired, refresh_token);
        let list = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
        assert!(!list.status.success());
        let stderr = String::from_utf8_lossy(&list.stderr);
        assert!(
            stderr.contains("Your MoxxyLabs session has expired. Run `turnq login`"),
            "stderr={stderr}"
        );
        let whoami = turnq(&creds_path, &["whoami", "--json"]).output().unwrap();
        assert!(whoami.status.success());
        let whoami: Value = serde_json::from_slice(&whoami.stdout).unwrap();
        assert_eq!(whoami["expired"], true);
        assert_eq!(fs::read(&creds_path).unwrap(), before);
    }
    assert!(portal.captured().is_empty());
}

#[test]
fn whoami_refreshes_an_expired_session_and_reports_expired_when_it_cannot() {
    let tmp = TempDir::new("session-whoami");
    let creds_path = tmp.root.join("credentials.json");
    let old_jwt = session_jwt("old@moxxylabs.com", now_unix() - 60);
    let new_jwt = session_jwt("new@moxxylabs.com", now_unix() + 3600);

    let issued = new_jwt.clone();
    let portal = MockServer::start(move |req| {
        let sent: Value = serde_json::from_slice(&req.body).unwrap_or_default();
        match (req.path.as_str(), sent["refresh_token"].as_str()) {
            (REFRESH_PATH, Some("rt_live")) => refreshed_session(&issued),
            _ => MockResponse::json(
                "401 Unauthorized",
                &json!({"error": "Refresh token is not valid.", "code": "INVALID_REFRESH_TOKEN"}),
            ),
        }
    });
    // The refresh token goes to the portal that issued it, whatever the environment says.
    let other_portal = MockServer::start(|_req| MockResponse::json("200 OK", &json!({})));

    write_session(&creds_path, &portal.base_url, &old_jwt, Some("rt_live"));
    let refreshed = turnq(&creds_path, &["whoami", "--json"])
        .env("TURNQ_PORTAL_URL", &other_portal.base_url)
        .output()
        .unwrap();
    assert!(refreshed.status.success());
    let who: Value = serde_json::from_slice(&refreshed.stdout).unwrap();
    assert_eq!(who["authenticated"], true);
    assert_eq!(who["expired"], false);
    assert_eq!(who["email"], "new@moxxylabs.com");
    assert_eq!(who["kid"], "kid-2");
    assert_eq!(stored_session(&creds_path)["entitlement_jwt"], new_jwt);
    assert!(other_portal.captured().is_empty());

    for portal_url in [portal.base_url.as_str(), UNREACHABLE_PORTAL] {
        let before = write_session(&creds_path, portal_url, &old_jwt, Some("rt_revoked"));
        let failed = turnq(&creds_path, &["whoami", "--json"]).output().unwrap();
        assert!(
            failed.status.success(),
            "whoami failed: {}",
            String::from_utf8_lossy(&failed.stderr)
        );
        let who: Value = serde_json::from_slice(&failed.stdout).unwrap();
        assert_eq!(who["authenticated"], false);
        assert_eq!(who["expired"], true);
        assert_eq!(who["email"], "old@moxxylabs.com");
        assert_eq!(fs::read(&creds_path).unwrap(), before);
    }
}

#[test]
fn logout_revokes_the_session_and_works_offline() {
    let tmp = TempDir::new("session-logout");
    let creds_path = tmp.root.join("credentials.json");
    let jwt = session_jwt("dev@moxxylabs.com", now_unix() + 3600);
    let portal = MockServer::start(|req| match (req.method.as_str(), req.path.as_str()) {
        ("POST", LOGOUT_PATH) => MockResponse::json("200 OK", &json!({"revoked": true})),
        _ => MockResponse::json("404 Not Found", &json!({"error": "unknown route"})),
    });

    for portal_url in [portal.base_url.as_str(), UNREACHABLE_PORTAL] {
        write_session(&creds_path, portal_url, &jwt, Some("rt_bye"));
        let logout = turnq(&creds_path, &["logout", "--json"]).output().unwrap();
        assert!(
            logout.status.success(),
            "logout failed: {}",
            String::from_utf8_lossy(&logout.stderr)
        );
        let result: Value = serde_json::from_slice(&logout.stdout).unwrap();
        assert_eq!(result["logged_out"], true);
        assert_eq!(result["was_logged_in"], true);
        assert!(!creds_path.exists());
    }

    let captured = portal.captured();
    assert_eq!(paths(&portal), [LOGOUT_PATH]);
    let sent: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(sent, json!({"refresh_token": "rt_bye"}));

    // Nothing is sent when there is no session to revoke.
    write_session(&creds_path, &portal.base_url, &jwt, None);
    let logout = turnq(&creds_path, &["logout"]).output().unwrap();
    assert!(logout.status.success());
    assert!(!creds_path.exists());
    assert_eq!(paths(&portal), [LOGOUT_PATH]);
}

#[test]
fn the_refresh_token_does_not_follow_a_redirect() {
    let tmp = TempDir::new("session-redirect");
    let creds_path = tmp.root.join("credentials.json");
    let expired = session_jwt("dev@moxxylabs.com", now_unix() - 60);
    let elsewhere = MockServer::start(|_req| MockResponse::json("200 OK", &json!({})));
    let target = format!("{}{REFRESH_PATH}", elsewhere.base_url);
    let logout_target = format!("{}{LOGOUT_PATH}", elsewhere.base_url);
    let portal = MockServer::start(move |req| match req.path.as_str() {
        REFRESH_PATH => MockResponse::redirect(&target),
        _ => MockResponse::redirect(&logout_target),
    });
    let before = write_session(&creds_path, &portal.base_url, &expired, Some("rt_live"));

    let list = turnq(&creds_path, &["adapter", "list"]).output().unwrap();
    assert!(!list.status.success());
    let stderr = String::from_utf8_lossy(&list.stderr);
    assert!(
        stderr.contains("Could not refresh your MoxxyLabs session"),
        "stderr={stderr}"
    );
    assert_eq!(fs::read(&creds_path).unwrap(), before);

    let logout = turnq(&creds_path, &["logout"]).output().unwrap();
    assert!(logout.status.success());
    assert_eq!(paths(&portal), [REFRESH_PATH, LOGOUT_PATH]);
    assert!(elsewhere.captured().is_empty());
}
