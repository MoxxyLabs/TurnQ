//! An Ollama server already running on this computer: the chat models it holds,
//! and a variant of one with the context window TurnQ works in.

use serde::Deserialize;
use serde_json::{json, Value};
use std::env;
use std::time::Duration;

const DEFAULT_PORT: &str = "11434";
const VARIANT_SUFFIX: &str = "-turnq";
const CONNECT_TIMEOUT: Duration = Duration::from_millis(300);
const LIST_TIMEOUT: Duration = Duration::from_secs(3);
const CREATE_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Model {
    pub(crate) name: String,
    pub(crate) size_bytes: u64,
    /// The longest context the weights take, when Ollama reports it.
    pub(crate) max_context: Option<u32>,
    pub(crate) loaded: bool,
    pub(crate) tools: bool,
}

#[derive(Deserialize)]
struct Running {
    #[serde(default)]
    models: Vec<RunningModel>,
}

#[derive(Deserialize)]
struct RunningModel {
    name: String,
}

#[derive(Deserialize)]
struct Tags {
    #[serde(default)]
    models: Vec<Tag>,
}

#[derive(Deserialize)]
struct Tag {
    name: String,
    #[serde(default)]
    size: u64,
    remote_host: Option<String>,
    #[serde(default)]
    details: Details,
    capabilities: Option<Vec<String>>,
}

#[derive(Deserialize, Default)]
struct Details {
    context_length: Option<u32>,
}

/// Where Ollama listens, read from `OLLAMA_HOST` the way Ollama reads it.
pub(crate) fn server_url() -> String {
    server_url_from(env::var("OLLAMA_HOST").ok().as_deref())
}

fn server_url_from(host: Option<&str>) -> String {
    let host = host.map(str::trim).unwrap_or_default();
    let (scheme, rest) = host.split_once("://").unwrap_or(("http", host));
    let rest = rest.trim_end_matches('/');
    let (name, port) = match rest.rsplit_once(':') {
        Some((name, port)) if port.parse::<u16>().is_ok() => (name, port),
        _ => (rest, DEFAULT_PORT),
    };
    // A server bound to every interface is reached on loopback.
    let name = match name {
        "" | "0.0.0.0" | "[::]" => "127.0.0.1",
        name => name,
    };
    format!("{scheme}://{name}:{port}")
}

/// The chat models held by the Ollama at `server`, best choice first. Empty when
/// no server answers there.
#[cfg(test)]
pub(crate) fn chat_models(server: &str) -> Vec<Model> {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return Vec::new();
    };
    runtime.block_on(chat_models_async(server))
}

/// Async version of `chat_models` for concurrent multi-server discovery.
pub(crate) async fn chat_models_async(server: &str) -> Vec<Model> {
    let Ok(client) = client(LIST_TIMEOUT) else {
        return Vec::new();
    };
    let Some(tags) = get_json::<Tags>(&client, &format!("{server}/api/tags")).await else {
        return Vec::new();
    };
    let loaded_names: std::collections::HashSet<String> =
        get_json::<Running>(&client, &format!("{server}/api/ps"))
            .await
            .map(|r| r.models.into_iter().map(|m| m.name).collect())
            .unwrap_or_default();
    let mut models = Vec::new();
    for tag in tags.models {
        // A model with a remote host answers from Ollama's cloud.
        if tag
            .remote_host
            .as_deref()
            .is_some_and(|host| !host.is_empty())
            || is_variant(&tag.name)
        {
            continue;
        }
        let (capabilities, max_context) = match tag.capabilities {
            Some(capabilities) => (capabilities, tag.details.context_length),
            // Before Ollama listed capabilities with the tags.
            None => match shown(&client, server, &tag.name).await {
                Some(shown) => shown,
                None => continue,
            },
        };
        if !capabilities.iter().any(|name| name == "completion") {
            continue;
        }
        let loaded = loaded_names.contains(&tag.name);
        models.push(Model {
            tools: capabilities.iter().any(|name| name == "tools"),
            name: tag.name,
            size_bytes: tag.size,
            max_context: max_context.filter(|tokens| *tokens > 0),
            loaded,
        });
    }
    rank(&mut models);
    models
}

/// Models that call tools come first, then the larger ones.
fn rank(models: &mut [Model]) {
    models.sort_by(|a, b| {
        b.tools
            .cmp(&a.tools)
            .then(b.size_bytes.cmp(&a.size_bytes))
            .then(a.name.cmp(&b.name))
    });
}

async fn shown(
    client: &reqwest::Client,
    server: &str,
    model: &str,
) -> Option<(Vec<String>, Option<u32>)> {
    let shown: Value = client
        .post(format!("{server}/api/show"))
        .json(&json!({ "model": model }))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;
    let capabilities = shown["capabilities"]
        .as_array()?
        .iter()
        .filter_map(|name| name.as_str().map(str::to_owned))
        .collect();
    let info = &shown["model_info"];
    let max_context = info["general.architecture"]
        .as_str()
        .and_then(|architecture| info[format!("{architecture}.context_length")].as_u64())
        .and_then(|tokens| u32::try_from(tokens).ok());
    Some((capabilities, max_context))
}

/// Makes the variant of `model` that runs with a context of `tokens` and returns
/// its name. Ollama sizes the context per model, and a request through its
/// OpenAI-compatible API cannot change it: without the variant a long prompt is
/// cut to the server default with no error. The variant shares the model's files.
pub(crate) fn with_context(server: &str, model: &str, tokens: u32) -> Result<String, String> {
    let variant = variant_name(model);
    let failed = |reason: String| format!("Ollama could not prepare {variant}: {reason}");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| failed(error.to_string()))?;
    runtime.block_on(async {
        let response = client(CREATE_TIMEOUT)
            .map_err(|error| failed(error.to_string()))?
            .post(format!("{server}/api/create"))
            .json(&json!({
                "model": variant,
                "from": model,
                "parameters": { "num_ctx": tokens },
                "stream": false,
            }))
            .send()
            .await
            .map_err(|error| failed(error.to_string()))?;
        if response.status().is_success() {
            return Ok(());
        }
        let status = response.status().as_u16();
        let reason = response
            .json::<Value>()
            .await
            .ok()
            .and_then(|body| body["error"].as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("HTTP {status}"));
        Err(failed(reason))
    })?;
    Ok(variant)
}

fn client(timeout: Duration) -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(timeout)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
}

async fn get_json<T: serde::de::DeserializeOwned>(
    client: &reqwest::Client,
    url: &str,
) -> Option<T> {
    client
        .get(url)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()
}

fn split_tag(model: &str) -> (&str, Option<&str>) {
    match model.rsplit_once(':') {
        Some((name, tag)) if !tag.contains('/') => (name, Some(tag)),
        _ => (model, None),
    }
}

fn variant_name(model: &str) -> String {
    match split_tag(model) {
        (name, _) if name.ends_with(VARIANT_SUFFIX) => model.to_owned(),
        (name, Some(tag)) => format!("{name}{VARIANT_SUFFIX}:{tag}"),
        (name, None) => format!("{name}{VARIANT_SUFFIX}"),
    }
}

fn is_variant(model: &str) -> bool {
    split_tag(model).0.ends_with(VARIANT_SUFFIX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    /// Answers each request in turn with the next body, and returns the requests.
    fn serve(replies: Vec<(u16, String)>) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = format!("http://{}", listener.local_addr().unwrap());
        let handle = thread::spawn(move || {
            let mut requests = Vec::new();
            for (status, body) in replies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = Vec::new();
                let mut chunk = [0; 4096];
                loop {
                    let read = stream.read(&mut chunk).unwrap();
                    request.extend_from_slice(&chunk[..read]);
                    let text = String::from_utf8_lossy(&request);
                    let Some(head_end) = text.find("\r\n\r\n") else {
                        continue;
                    };
                    let length = text
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|value| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if request.len() >= head_end + 4 + length {
                        break;
                    }
                }
                requests.push(String::from_utf8(request).unwrap());
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
            requests
        });
        (server, handle)
    }

    #[test]
    fn reads_the_host_the_way_ollama_does() {
        assert_eq!(server_url_from(None), "http://127.0.0.1:11434");
        assert_eq!(server_url_from(Some("")), "http://127.0.0.1:11434");
        assert_eq!(server_url_from(Some("0.0.0.0")), "http://127.0.0.1:11434");
        assert_eq!(server_url_from(Some(":8080")), "http://127.0.0.1:8080");
        assert_eq!(
            server_url_from(Some("192.168.1.20:11435")),
            "http://192.168.1.20:11435"
        );
        assert_eq!(
            server_url_from(Some("http://macbook.local/")),
            "http://macbook.local:11434"
        );
        assert_eq!(server_url_from(Some("[::1]")), "http://[::1]:11434");
        assert_eq!(server_url_from(Some("[::]:9000")), "http://127.0.0.1:9000");
    }

    #[test]
    fn names_a_variant_next_to_its_model() {
        assert_eq!(variant_name("qwen3:14b"), "qwen3-turnq:14b");
        assert_eq!(variant_name("qwen3"), "qwen3-turnq");
        assert_eq!(
            variant_name("hf.co/Org/Model-GGUF:Q4_K_M"),
            "hf.co/Org/Model-GGUF-turnq:Q4_K_M"
        );
        assert_eq!(
            variant_name("localhost:5000/team/model"),
            "localhost:5000/team/model-turnq"
        );
        assert_eq!(variant_name("qwen3-turnq:14b"), "qwen3-turnq:14b");
        assert!(is_variant("qwen3-turnq:14b"));
        assert!(!is_variant("qwen3:14b-turnq"));
    }

    #[test]
    fn lists_local_chat_models_with_tool_callers_first() {
        let tags = json!({ "models": [
            { "name": "small:1b", "size": 1, "details": { "context_length": 8192 },
              "capabilities": ["completion"] },
            { "name": "embed:latest", "size": 9, "capabilities": ["embedding"] },
            { "name": "cloud:120b", "size": 0, "remote_host": "https://ollama.com",
              "capabilities": ["completion", "tools"] },
            { "name": "coder:14b", "size": 5, "details": { "context_length": 40960 },
              "capabilities": ["completion", "tools", "thinking"] },
            { "name": "coder-turnq:14b", "size": 5, "capabilities": ["completion", "tools"] },
            { "name": "coder:32b", "size": 7, "details": { "context_length": 0 },
              "capabilities": ["completion", "tools"] },
        ]});
        let (server, handle) = serve(vec![
            (200, tags.to_string()),
            (200, json!({ "models": [] }).to_string()),
        ]);
        let models = chat_models(&server);
        handle.join().unwrap();
        assert_eq!(
            models,
            [
                Model {
                    name: "coder:32b".into(),
                    size_bytes: 7,
                    max_context: None,
                    loaded: false,
                    tools: true
                },
                Model {
                    name: "coder:14b".into(),
                    size_bytes: 5,
                    max_context: Some(40960),
                    loaded: false,
                    tools: true
                },
                Model {
                    name: "small:1b".into(),
                    size_bytes: 1,
                    max_context: Some(8192),
                    loaded: false,
                    tools: false
                },
            ]
        );
    }

    #[test]
    fn asks_an_older_server_about_each_model() {
        let tags = json!({ "models": [
            { "name": "coder:14b", "size": 5 },
            { "name": "gone:1b", "size": 1 },
        ]});
        let shown = json!({
            "capabilities": ["completion", "tools"],
            "model_info": { "general.architecture": "qwen3", "qwen3.context_length": 40960 },
        });
        let (server, handle) = serve(vec![
            (200, tags.to_string()),
            (200, json!({ "models": [] }).to_string()),
            (200, shown.to_string()),
            (
                404,
                json!({ "error": "model 'gone:1b' not found" }).to_string(),
            ),
        ]);
        let models = chat_models(&server);
        let requests = handle.join().unwrap();
        assert!(requests[2].starts_with("POST /api/show "));
        assert!(requests[2].ends_with(r#"{"model":"coder:14b"}"#));
        assert_eq!(
            models,
            [Model {
                name: "coder:14b".into(),
                size_bytes: 5,
                max_context: Some(40960),
                loaded: false,
                tools: true
            }]
        );
    }

    #[test]
    fn finds_nothing_where_no_server_listens() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let server = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        assert!(chat_models(&server).is_empty());
    }

    #[test]
    fn creates_the_variant_with_the_context_asked_for() {
        let (server, handle) = serve(vec![(200, json!({ "status": "success" }).to_string())]);
        assert_eq!(
            with_context(&server, "coder:14b", 32768).as_deref(),
            Ok("coder-turnq:14b")
        );
        let requests = handle.join().unwrap();
        assert!(requests[0].starts_with("POST /api/create "));
        let body: Value =
            serde_json::from_str(requests[0].split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(
            body,
            json!({
                "model": "coder-turnq:14b",
                "from": "coder:14b",
                "parameters": { "num_ctx": 32768 },
                "stream": false,
            })
        );
    }

    #[test]
    fn reports_why_ollama_refused_the_variant() {
        let (server, handle) = serve(vec![(
            500,
            json!({ "error": "pull model manifest: file does not exist" }).to_string(),
        )]);
        assert_eq!(
            with_context(&server, "coder:14b", 32768).unwrap_err(),
            "Ollama could not prepare coder-turnq:14b: pull model manifest: file does not exist"
        );
        handle.join().unwrap();
    }
}
