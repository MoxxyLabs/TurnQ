//! OAuth sign-in for remote MCP servers: discovery, client registration,
//! authorization code with PKCE through a loopback redirect, and stored tokens.
use super::ServerConfig;
use crate::config_store;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::future::Future;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(50);
/// Refresh a token this long before the server would reject it.
const EXPIRY_MARGIN_SECS: u64 = 60;

#[derive(Default, Serialize, Deserialize)]
struct Store {
    #[serde(default)]
    servers: BTreeMap<String, Grant>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Grant {
    url: String,
    client_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    client_secret: Option<String>,
    token_endpoint: String,
    resource: String,
    access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expires_at: Option<u64>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn store_path() -> Result<PathBuf, String> {
    Ok(crate::local_env::credentials_path()?.with_file_name("mcp-oauth.json"))
}

fn load() -> Result<(PathBuf, Option<String>, Store), String> {
    let path = store_path()?;
    let original = config_store::read_regular(&path)
        .map_err(|error| format!("Cannot read {}: {error}.", path.display()))?;
    let store = match &original {
        Some(text) => serde_json::from_str(text).map_err(|_| {
            format!(
                "{} is not valid JSON. Delete it and sign in again.",
                path.display()
            )
        })?,
        None => Store::default(),
    };
    Ok((path, original, store))
}

fn save(update: impl FnOnce(&mut Store)) -> Result<(), String> {
    let (path, original, mut store) = load()?;
    update(&mut store);
    let mut text = serde_json::to_string_pretty(&store).expect("token store is JSON");
    text.push('\n');
    config_store::write_atomic(&path, original.as_deref(), &text)
}

/// The access token saved for this server, refreshed first when it is about to expire.
pub(crate) fn token(name: &str, url: &str) -> Option<String> {
    let (_, _, store) = load().ok()?;
    let grant = store.servers.get(name).filter(|grant| grant.url == url)?;
    if grant
        .expires_at
        .is_none_or(|expires| now() + EXPIRY_MARGIN_SECS < expires)
    {
        return Some(grant.access_token.clone());
    }
    let refresh_token = grant.refresh_token.clone()?;
    let mut form = vec![
        ("grant_type", "refresh_token".to_owned()),
        ("refresh_token", refresh_token.clone()),
        ("client_id", grant.client_id.clone()),
        ("resource", grant.resource.clone()),
    ];
    if let Some(secret) = &grant.client_secret {
        form.push(("client_secret", secret.clone()));
    }
    let http = Http::new().ok()?;
    let issued = http
        .run(
            None,
            request_token(&http.client, &grant.token_endpoint, &form),
        )
        .ok()?;
    let mut refreshed = grant.clone();
    refreshed.apply(issued);
    refreshed.refresh_token.get_or_insert(refresh_token);
    let token = refreshed.access_token.clone();
    let _ = save(|store| {
        store.servers.insert(name.to_owned(), refreshed);
    });
    Some(token)
}

/// Delete the saved sign-in. False when there was none.
pub(crate) fn forget(name: &str) -> Result<bool, String> {
    let (_, _, store) = load()?;
    if !store.servers.contains_key(name) {
        return Ok(false);
    }
    save(|store| {
        store.servers.remove(name);
    })?;
    Ok(true)
}

impl Grant {
    fn apply(&mut self, issued: Value) {
        if let Some(access) = issued["access_token"].as_str() {
            self.access_token = access.to_owned();
        }
        if let Some(refresh) = issued["refresh_token"].as_str() {
            self.refresh_token = Some(refresh.to_owned());
        }
        self.expires_at = issued["expires_in"]
            .as_u64()
            .map(|seconds| now().saturating_add(seconds));
    }
}

struct Http {
    runtime: tokio::runtime::Runtime,
    client: reqwest::Client,
}

impl Http {
    fn new() -> Result<Self, String> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|_| "Cannot start the HTTP runtime.".to_owned())?;
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(HTTP_TIMEOUT)
            .build()
            .map_err(|_| "Cannot configure the HTTP client.".to_owned())?;
        Ok(Self { runtime, client })
    }

    fn run<T>(
        &self,
        cancel: Option<&AtomicBool>,
        task: impl Future<Output = Result<T, String>>,
    ) -> Result<T, String> {
        self.runtime.block_on(async {
            tokio::select! {
                biased;
                () = async {
                    while !cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed)) {
                        tokio::time::sleep(POLL).await;
                    }
                } => Err("Sign-in cancelled.".to_owned()),
                result = task => result,
            }
        })
    }
}

/// A sign-in waiting for the browser to come back to TurnQ.
pub(crate) struct Pending {
    name: String,
    server_url: String,
    authorize_url: String,
    state: String,
    verifier: String,
    redirect: String,
    listener: TcpListener,
    client_id: String,
    client_secret: Option<String>,
    token_endpoint: String,
    resource: String,
}

/// Find the server's authorization server, register TurnQ with it unless
/// the config names a client, and build the sign-in link.
pub(crate) fn begin(
    name: &str,
    config: &ServerConfig,
    cancel: &AtomicBool,
) -> Result<Pending, String> {
    let server_url = config
        .url
        .as_deref()
        .ok_or("Only servers with a url sign in.")?;
    let oauth = config.oauth.as_ref();
    let fixed_port = oauth.and_then(|oauth| oauth.callback_port);
    let listener = TcpListener::bind(("127.0.0.1", fixed_port.unwrap_or(0)))
        .and_then(|listener| listener.set_nonblocking(true).map(|()| listener))
        .map_err(|error| match fixed_port {
            Some(port) => format!("Cannot listen on port {port} for the sign-in redirect ({error}). Close what uses it or change oauth.callback_port."),
            None => format!("Cannot listen for the sign-in redirect ({error})."),
        })?;
    let port = listener
        .local_addr()
        .map_err(|error| format!("Cannot listen for the sign-in redirect ({error})."))?
        .port();
    let redirect = format!("http://127.0.0.1:{port}/callback");
    let configured = match oauth.and_then(|oauth| oauth.client_id.as_ref()) {
        Some(client_id) => {
            let secret = match oauth.and_then(|oauth| oauth.client_secret_env_var.as_ref()) {
                Some(variable) => Some(
                    std::env::var(variable)
                        .ok()
                        .filter(|secret| !secret.is_empty())
                        .ok_or_else(|| format!("Set {variable} to the OAuth client secret."))?,
                ),
                None => None,
            };
            Some((client_id.clone(), secret))
        }
        None => None,
    };
    let server = Url::parse(server_url).map_err(|_| "The server url is invalid.".to_owned())?;
    let http = Http::new()?;
    let client = &http.client;
    let discovered = http.run(Some(cancel), async {
        let challenge = probe(client, &server).await?;
        let resource_metadata = match &challenge.resource_metadata {
            Some(url) => get_json(client, url).await,
            None => {
                let mut found = None;
                for url in well_known(&server, "oauth-protected-resource", false) {
                    found = get_json(client, &url).await;
                    if found.is_some() {
                        break;
                    }
                }
                found
            }
        };
        let issuer = resource_metadata
            .as_ref()
            .and_then(|metadata| metadata["authorization_servers"][0].as_str())
            .and_then(|issuer| Url::parse(issuer).ok())
            .unwrap_or_else(|| origin(&server));
        let resource = resource_metadata
            .as_ref()
            .and_then(|metadata| metadata["resource"].as_str())
            .unwrap_or(server_url)
            .to_owned();
        let scope = challenge.scope.or_else(|| {
            let scopes: Vec<_> = resource_metadata.as_ref()?["scopes_supported"]
                .as_array()?
                .iter()
                .filter_map(Value::as_str)
                .collect();
            (!scopes.is_empty()).then(|| scopes.join(" "))
        });
        let mut metadata = None;
        for url in authorization_metadata_urls(&issuer) {
            metadata = get_json(client, &url).await;
            if metadata.is_some() {
                break;
            }
        }
        let endpoint = |key: &str, fallback: &str| -> Option<String> {
            match &metadata {
                Some(metadata) => metadata[key].as_str().map(str::to_owned),
                None => origin(&issuer).join(fallback).ok().map(String::from),
            }
        };
        let authorization_endpoint = endpoint("authorization_endpoint", "/authorize")
            .ok_or("The authorization server lists no authorization endpoint.")?;
        let token_endpoint = endpoint("token_endpoint", "/token")
            .ok_or("The authorization server lists no token endpoint.")?;
        if let Some((client_id, client_secret)) = configured {
            return Ok((authorization_endpoint, token_endpoint, resource, scope, client_id, client_secret));
        }
        let registration_endpoint = endpoint("registration_endpoint", "/register").ok_or_else(|| format!(
            "The authorization server does not let TurnQ register itself. Register an OAuth app with it, with the redirect URL http://127.0.0.1:PORT/callback, then set client_id and callback_port under [mcp_servers.{name}.oauth]. Or use a token with bearer_token_env_var."
        ))?;
        let registered = post_json(
            client,
            &registration_endpoint,
            &json!({
                "client_name": "TurnQ",
                "redirect_uris": [redirect],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            }),
        )
        .await
        .map_err(|error| format!("Registering TurnQ with the authorization server failed: {error}"))?;
        let client_id = registered["client_id"]
            .as_str()
            .ok_or("The authorization server registered TurnQ without a client_id.")?
            .to_owned();
        let client_secret = registered["client_secret"].as_str().map(str::to_owned);
        Ok((authorization_endpoint, token_endpoint, resource, scope, client_id, client_secret))
    })?;
    let (authorization_endpoint, token_endpoint, resource, scope, client_id, client_secret) =
        discovered;
    let verifier = random_token(32)?;
    let state = random_token(16)?;
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    let mut authorize = Url::parse(&authorization_endpoint)
        .map_err(|_| "The authorization endpoint is not a valid URL.".to_owned())?;
    {
        let mut query = authorize.query_pairs_mut();
        query
            .append_pair("response_type", "code")
            .append_pair("client_id", &client_id)
            .append_pair("redirect_uri", &redirect)
            .append_pair("code_challenge", &challenge)
            .append_pair("code_challenge_method", "S256")
            .append_pair("state", &state)
            .append_pair("resource", &resource);
        if let Some(scope) = &scope {
            query.append_pair("scope", scope);
        }
    }
    Ok(Pending {
        name: name.to_owned(),
        server_url: server_url.to_owned(),
        authorize_url: authorize.into(),
        state,
        verifier,
        redirect,
        listener,
        client_id,
        client_secret,
        token_endpoint,
        resource,
    })
}

impl Pending {
    pub(crate) fn url(&self) -> &str {
        &self.authorize_url
    }

    /// Wait for the browser's redirect, trade the code for tokens and save them.
    pub(crate) fn finish(self, cancel: &AtomicBool) -> Result<(), String> {
        let code = self.wait_for_code(cancel)?;
        let mut form = vec![
            ("grant_type", "authorization_code".to_owned()),
            ("code", code),
            ("redirect_uri", self.redirect.clone()),
            ("client_id", self.client_id.clone()),
            ("code_verifier", self.verifier.clone()),
            ("resource", self.resource.clone()),
        ];
        if let Some(secret) = &self.client_secret {
            form.push(("client_secret", secret.clone()));
        }
        let http = Http::new()?;
        let issued = http.run(
            Some(cancel),
            request_token(&http.client, &self.token_endpoint, &form),
        )?;
        if issued["access_token"].as_str().is_none_or(str::is_empty) {
            return Err("The authorization server returned no access token.".into());
        }
        let mut grant = Grant {
            url: self.server_url,
            client_id: self.client_id,
            client_secret: self.client_secret,
            token_endpoint: self.token_endpoint,
            resource: self.resource,
            access_token: String::new(),
            refresh_token: None,
            expires_at: None,
        };
        grant.apply(issued);
        save(|store| {
            store.servers.insert(self.name, grant);
        })
    }

    fn wait_for_code(&self, cancel: &AtomicBool) -> Result<String, String> {
        let deadline = Instant::now() + LOGIN_TIMEOUT;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("Sign-in cancelled.".into());
            }
            if Instant::now() >= deadline {
                return Err("The sign-in was not finished within 5 minutes.".into());
            }
            let connection = match self.listener.accept() {
                Ok((connection, _)) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(POLL);
                    continue;
                }
                Err(error) => return Err(format!("The sign-in redirect failed ({error}).")),
            };
            if let Some(outcome) = self.callback(connection) {
                return outcome;
            }
        }
    }

    /// Answer one browser request. `None` when it was not the redirect.
    fn callback(&self, mut connection: TcpStream) -> Option<Result<String, String>> {
        let _ = connection.set_nonblocking(false);
        let _ = connection.set_read_timeout(Some(Duration::from_secs(5)));
        let mut reader = BufReader::new(&connection);
        let mut request_line = String::new();
        reader.read_line(&mut request_line).ok()?;
        let mut header = String::new();
        while reader.read_line(&mut header).is_ok_and(|read| read > 2) {
            header.clear();
        }
        let target = request_line.split_whitespace().nth(1)?;
        let url = Url::parse(&format!("http://127.0.0.1{target}")).ok()?;
        if url.path() != "/callback" {
            respond(&mut connection, "404 Not Found", "Not found.");
            return None;
        }
        let pairs: BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        if pairs.get("state") != Some(&self.state) {
            respond(
                &mut connection,
                "400 Bad Request",
                "This sign-in link does not belong to the running TurnQ. Start the sign-in again.",
            );
            return None;
        }
        if let Some(error) = pairs.get("error") {
            let detail = pairs.get("error_description").unwrap_or(error);
            respond(
                &mut connection,
                "200 OK",
                "The sign-in was refused. You can close this tab.",
            );
            return Some(Err(format!("The sign-in was refused: {detail}.")));
        }
        let code = pairs.get("code").filter(|code| !code.is_empty())?;
        respond(
            &mut connection,
            "200 OK",
            "TurnQ is signed in. You can close this tab and return to the terminal.",
        );
        Some(Ok(code.clone()))
    }
}

fn respond(connection: &mut TcpStream, status: &str, message: &str) {
    let body = format!(
        "<!doctype html><meta charset=\"utf-8\"><title>TurnQ</title><p style=\"font-family:system-ui;margin:3em\">{message}</p>"
    );
    let _ = write!(
        connection,
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

fn random_token(bytes: usize) -> Result<String, String> {
    let mut random = vec![0; bytes];
    getrandom::fill(&mut random).map_err(|_| "Cannot generate a random value.".to_owned())?;
    Ok(URL_SAFE_NO_PAD.encode(random))
}

#[derive(Default)]
struct Challenge {
    resource_metadata: Option<String>,
    scope: Option<String>,
}

/// Ask the server without a token. One that wants a login answers 401 and
/// says where its authorization details are.
async fn probe(client: &reqwest::Client, server: &Url) -> Result<Challenge, String> {
    let mut response = client
        .post(server.clone())
        .header("accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "turnq", "version": env!("CARGO_PKG_VERSION")}}
        }))
        .send()
        .await
        .map_err(|_| "Cannot connect to the server.".to_owned())?;
    // A server from before streamable HTTP refuses the POST and guards a GET instead.
    if matches!(response.status().as_u16(), 400 | 404 | 405) {
        response = client
            .get(server.clone())
            .header("accept", "text/event-stream")
            .send()
            .await
            .map_err(|_| "Cannot connect to the server.".to_owned())?;
    }
    if response.status().is_success() {
        return Err("This server does not ask for a login.".into());
    }
    if response.status().as_u16() == 404 {
        return Err("No MCP server answers at this url (HTTP 404).".into());
    }
    let header = response
        .headers()
        .get_all(reqwest::header::WWW_AUTHENTICATE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .collect::<Vec<_>>()
        .join(", ");
    Ok(Challenge {
        resource_metadata: auth_parameter(&header, "resource_metadata"),
        scope: auth_parameter(&header, "scope"),
    })
}

/// A quoted or bare parameter of a WWW-Authenticate header.
fn auth_parameter(header: &str, name: &str) -> Option<String> {
    let mut rest = header;
    while let Some(index) = rest.find(name) {
        let before = rest[..index].chars().next_back();
        let after = rest[index + name.len()..].trim_start();
        rest = &rest[index + name.len()..];
        if before.is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_') {
            continue;
        }
        let Some(value) = after.strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        let parsed = match value.strip_prefix('"') {
            Some(quoted) => quoted.split('"').next().unwrap_or_default(),
            None => value.split([',', ' ']).next().unwrap_or_default(),
        };
        return (!parsed.is_empty()).then(|| parsed.to_owned());
    }
    None
}

fn origin(url: &Url) -> Url {
    let mut origin = url.clone();
    origin.set_path("/");
    origin.set_query(None);
    origin.set_fragment(None);
    origin
}

/// `/.well-known/NAME` for a URL, with its path inserted after the suffix,
/// and, when `only_path` is false, also at the root.
fn well_known(url: &Url, name: &str, only_path: bool) -> Vec<String> {
    let path = url.path().trim_end_matches('/');
    let base = origin(url);
    let mut urls = Vec::new();
    if !path.is_empty() {
        urls.extend(base.join(&format!("/.well-known/{name}{path}")).ok());
    }
    if path.is_empty() || !only_path {
        urls.extend(base.join(&format!("/.well-known/{name}")).ok());
    }
    urls.into_iter().map(String::from).collect()
}

fn authorization_metadata_urls(issuer: &Url) -> Vec<String> {
    let mut urls = well_known(issuer, "oauth-authorization-server", true);
    urls.extend(well_known(issuer, "openid-configuration", true));
    let path = issuer.path().trim_end_matches('/');
    if !path.is_empty() {
        urls.extend(
            origin(issuer)
                .join(&format!("{path}/.well-known/openid-configuration"))
                .ok()
                .map(String::from),
        );
    }
    urls
}

async fn get_json(client: &reqwest::Client, url: &str) -> Option<Value> {
    let response = client
        .get(url)
        .header("accept", "application/json")
        .header("mcp-protocol-version", "2025-06-18")
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json::<Value>().await.ok().filter(Value::is_object)
}

async fn post_json(client: &reqwest::Client, url: &str, body: &Value) -> Result<Value, String> {
    let response = client
        .post(url)
        .header("accept", "application/json")
        .json(body)
        .send()
        .await
        .map_err(|_| "cannot reach it.".to_owned())?;
    read_json(response).await
}

async fn request_token(
    client: &reqwest::Client,
    url: &str,
    form: &[(&str, String)],
) -> Result<Value, String> {
    let response = client
        .post(url)
        .header("accept", "application/json")
        .form(form)
        .send()
        .await
        .map_err(|_| "Cannot reach the token endpoint.".to_owned())?;
    read_json(response)
        .await
        .map_err(|error| format!("The token request failed: {error}"))
}

async fn read_json(response: reqwest::Response) -> Result<Value, String> {
    let status = response.status();
    let body: Value = response.json().await.unwrap_or(Value::Null);
    if status.is_success() && body.is_object() {
        return Ok(body);
    }
    let detail = body["error_description"]
        .as_str()
        .or(body["error"].as_str())
        .map_or_else(
            || format!("HTTP {status}"),
            |error| format!("{error} (HTTP {status})"),
        );
    Err(format!("{detail}."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_parameters_from_a_bearer_challenge() {
        let header = r#"Bearer error="invalid_token", resource_metadata="https://mcp.example.com/.well-known/oauth-protected-resource/mcp", scope="files:read files:write""#;
        assert_eq!(
            auth_parameter(header, "resource_metadata").as_deref(),
            Some("https://mcp.example.com/.well-known/oauth-protected-resource/mcp")
        );
        assert_eq!(
            auth_parameter(header, "scope").as_deref(),
            Some("files:read files:write")
        );
        assert_eq!(auth_parameter("Bearer realm=mcp", "scope"), None);
        assert_eq!(
            auth_parameter("Bearer xscope=\"a\", scope=b", "scope").as_deref(),
            Some("b")
        );
    }

    #[test]
    fn metadata_urls_follow_the_issuer_path() {
        let tenant = Url::parse("https://auth.example.com/tenant1").unwrap();
        assert_eq!(
            authorization_metadata_urls(&tenant),
            [
                "https://auth.example.com/.well-known/oauth-authorization-server/tenant1",
                "https://auth.example.com/.well-known/openid-configuration/tenant1",
                "https://auth.example.com/tenant1/.well-known/openid-configuration",
            ]
        );
        let root = Url::parse("https://auth.example.com").unwrap();
        assert_eq!(
            authorization_metadata_urls(&root),
            [
                "https://auth.example.com/.well-known/oauth-authorization-server",
                "https://auth.example.com/.well-known/openid-configuration",
            ]
        );
        let server = Url::parse("https://mcp.example.com/v1/mcp").unwrap();
        assert_eq!(
            well_known(&server, "oauth-protected-resource", false),
            [
                "https://mcp.example.com/.well-known/oauth-protected-resource/v1/mcp",
                "https://mcp.example.com/.well-known/oauth-protected-resource",
            ]
        );
    }
}
