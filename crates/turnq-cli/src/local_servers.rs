//! Fast concurrent discovery of local inference servers already running on this
//! computer (Ollama, LM Studio, and local `llama-server`), plus `/v1/models`
//! probing for manual Local/LAN server setup.

use crate::ollama;
use crate::provider::{self, Backend};
use serde::Deserialize;
use serde_json::Value;
use std::env;
use std::time::Duration;

const LMSTUDIO_DEFAULT_PORT: &str = "1234";
const LLAMA_SERVER_DEFAULT_PORT: &str = "8080";
const CONNECT_TIMEOUT: Duration = Duration::from_millis(300);
const DISCOVER_TIMEOUT: Duration = Duration::from_millis(1_500);
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServerKind {
    Ollama,
    LmStudio,
    LlamaServer,
}

impl ServerKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Ollama => "Ollama",
            Self::LmStudio => "LM Studio",
            Self::LlamaServer => "llama-server",
        }
    }

    pub(crate) fn profile_base(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::LmStudio => "lmstudio",
            Self::LlamaServer => "llama-server",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiscoveredModel {
    pub(crate) kind: ServerKind,
    /// OpenAI-compatible `/v1` base URL written to `config.toml`.
    pub(crate) base_url: String,
    /// Model ID as exposed by the server.
    pub(crate) name: String,
    pub(crate) size_bytes: Option<u64>,
    pub(crate) max_context: Option<u32>,
    /// Context actually active on the server right now, when reported.
    pub(crate) loaded_context: Option<u32>,
    pub(crate) loaded: bool,
    pub(crate) tools: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ServerProbe {
    Models(Vec<String>),
    NeedsAuth,
    Unavailable,
}

#[derive(Deserialize)]
struct OpenAiModels {
    data: Vec<OpenAiModel>,
}

#[derive(Deserialize)]
struct OpenAiModel {
    id: String,
}

#[derive(Deserialize)]
struct LmStudioV0Models {
    data: Vec<LmStudioV0Model>,
}

#[derive(Deserialize)]
struct LmStudioV0Model {
    id: String,
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    state: String,
    #[serde(default)]
    max_context_length: Option<u32>,
    #[serde(default)]
    loaded_context_length: Option<u32>,
}

fn server_url_from_env(var: &str, default_port: &str) -> String {
    server_url_from(env::var(var).ok().as_deref(), default_port)
}

fn server_url_from(host: Option<&str>, default_port: &str) -> String {
    let host = host.map(str::trim).unwrap_or_default();
    let (scheme, rest) = host.split_once("://").unwrap_or(("http", host));
    let rest = rest.trim_end_matches('/');
    let (name, port) = match rest.rsplit_once(':') {
        Some((name, port)) if port.parse::<u16>().is_ok() => (name, port),
        _ => (rest, default_port),
    };
    let name = match name {
        "" | "0.0.0.0" | "[::]" => "127.0.0.1",
        name => name,
    };
    format!("{scheme}://{name}:{port}")
}

fn is_allowed_local_url(base_url: &str) -> bool {
    provider::validate_backend(&Backend::LocalEndpoint {
        base_url: base_url.to_owned(),
        api_key_env: None,
        reasoning_effort: false,
        vision: None,
        allow_remote: false,
        adapters: Vec::new(),
    })
    .is_ok()
}

pub(crate) fn is_non_chat_model_id(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    [
        "embed",
        "bge-",
        "e5-",
        "rerank",
        "whisper",
        "kokoro",
        "all-minilm",
        "text-embedding",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
        || lower.ends_with("-tts")
        || lower.contains("/tts")
}

/// Probes Ollama (`11434`), LM Studio (`1234`), and local `llama-server` (`8080`)
/// concurrently and returns discovered chat models ranked ready-first.
pub(crate) fn discover_local() -> Vec<DiscoveredModel> {
    let ollama_root = ollama::server_url();
    let lmstudio_root = server_url_from_env("LMSTUDIO_HOST", LMSTUDIO_DEFAULT_PORT);
    let llama_root = server_url_from_env("LLAMA_SERVER_HOST", LLAMA_SERVER_DEFAULT_PORT);
    // Avoid listing TurnQ's own managed llama-server daemon as an external server.
    let daemon_status = provider::daemon::status();
    let managed_port = daemon_status
        .running
        .then_some(daemon_status.port)
        .flatten();
    let skip_llama = managed_port.is_some_and(|port| llama_root.ends_with(&format!(":{port}")));
    discover_roots(
        is_allowed_local_url(&format!("{ollama_root}/v1")).then_some(ollama_root.as_str()),
        is_allowed_local_url(&format!("{lmstudio_root}/v1")).then_some(lmstudio_root.as_str()),
        (!skip_llama && is_allowed_local_url(&format!("{llama_root}/v1")))
            .then_some(llama_root.as_str()),
    )
}

pub(crate) fn discover_roots(
    ollama_root: Option<&str>,
    lmstudio_root: Option<&str>,
    llama_root: Option<&str>,
) -> Vec<DiscoveredModel> {
    discover_roots_for_memory(
        ollama_root,
        lmstudio_root,
        llama_root,
        provider::daemon::model_memory_bytes(),
    )
}

pub(crate) fn discover_roots_for_memory(
    ollama_root: Option<&str>,
    lmstudio_root: Option<&str>,
    llama_root: Option<&str>,
    memory_bytes: Option<u64>,
) -> Vec<DiscoveredModel> {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return Vec::new();
    };
    runtime.block_on(async {
        let ollama_fut = async {
            let Some(root) = ollama_root else {
                return Vec::new();
            };
            ollama::chat_models_async(root)
                .await
                .into_iter()
                .map(|m| DiscoveredModel {
                    kind: ServerKind::Ollama,
                    base_url: format!("{root}/v1"),
                    name: m.name,
                    size_bytes: Some(m.size_bytes).filter(|&s| s > 0),
                    max_context: m.max_context,
                    loaded_context: None,
                    loaded: m.loaded,
                    tools: m.tools,
                })
                .collect::<Vec<_>>()
        };
        let lmstudio_fut = async {
            let Some(root) = lmstudio_root else {
                return Vec::new();
            };
            discover_lmstudio(root).await
        };
        let llama_fut = async {
            let Some(root) = llama_root else {
                return Vec::new();
            };
            discover_llama_server(root).await
        };

        let (mut ollama_models, lmstudio_models, llama_models) =
            tokio::join!(ollama_fut, lmstudio_fut, llama_fut);
        ollama_models.extend(lmstudio_models);
        ollama_models.extend(llama_models);
        rank(&mut ollama_models, memory_bytes);
        ollama_models
    })
}

fn fits_memory(model: &DiscoveredModel, memory_bytes: Option<u64>) -> bool {
    match (model.size_bytes, memory_bytes) {
        // Leave headroom for KV cache + OS; a model bigger than 85% of total memory won't fit well.
        (Some(size), Some(mem)) if mem > 0 => size <= (mem as f64 * 0.85) as u64,
        _ => true,
    }
}

fn rank(models: &mut [DiscoveredModel], memory_bytes: Option<u64>) {
    models.sort_by(|a, b| {
        fits_memory(b, memory_bytes)
            .cmp(&fits_memory(a, memory_bytes))
            .then(b.loaded.cmp(&a.loaded))
            .then(b.tools.cmp(&a.tools))
            .then(b.size_bytes.unwrap_or(0).cmp(&a.size_bytes.unwrap_or(0)))
            .then(a.name.cmp(&b.name))
    });
}

/// Picks up to `limit` models while guaranteeing at least one slot for each
/// responding server kind, so many Ollama models never hide a loaded LM Studio
/// or `llama-server` model.
pub(crate) fn select_top_models(
    models: Vec<DiscoveredModel>,
    limit: usize,
) -> Vec<DiscoveredModel> {
    if models.len() <= limit {
        return models;
    }
    let mut picked_indices = Vec::with_capacity(limit);
    let mut seen_kinds = Vec::new();
    for (idx, model) in models.iter().enumerate() {
        if picked_indices.len() >= limit {
            break;
        }
        if !seen_kinds.contains(&model.kind) {
            seen_kinds.push(model.kind);
            picked_indices.push(idx);
        }
    }
    for idx in 0..models.len() {
        if picked_indices.len() >= limit {
            break;
        }
        if !picked_indices.contains(&idx) {
            picked_indices.push(idx);
        }
    }
    picked_indices.sort_unstable();
    picked_indices
        .into_iter()
        .map(|i| models[i].clone())
        .collect()
}

fn client(timeout: Duration) -> Option<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(timeout)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()
}

async fn discover_lmstudio(root: &str) -> Vec<DiscoveredModel> {
    let Some(http) = client(DISCOVER_TIMEOUT) else {
        return Vec::new();
    };
    // LM Studio's native v0 API reports model type (llm/vlm/embeddings), loaded state,
    // and loaded context length.
    if let Ok(resp) = http.get(format!("{root}/api/v0/models")).send().await {
        if resp.status().is_success() {
            if let Ok(list) = resp.json::<LmStudioV0Models>().await {
                let mut models: Vec<DiscoveredModel> = list
                    .data
                    .into_iter()
                    .filter(|m| {
                        let kind = m.kind.to_ascii_lowercase();
                        (kind.is_empty() || kind == "llm" || kind == "vlm")
                            && !is_non_chat_model_id(&m.id)
                    })
                    .map(|m| DiscoveredModel {
                        kind: ServerKind::LmStudio,
                        base_url: format!("{root}/v1"),
                        name: m.id,
                        size_bytes: None,
                        max_context: m.max_context_length.filter(|&c| c > 0),
                        loaded_context: m.loaded_context_length.filter(|&c| c > 0),
                        loaded: m.state.eq_ignore_ascii_case("loaded"),
                        tools: true,
                    })
                    .collect();
                rank(&mut models, None);
                return models;
            }
        }
    }

    // Fallback for older LM Studio builds that expose only /v1/models.
    let Ok(resp) = http.get(format!("{root}/v1/models")).send().await else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(list) = resp.json::<OpenAiModels>().await else {
        return Vec::new();
    };
    list.data
        .into_iter()
        .filter(|m| !m.id.trim().is_empty() && !is_non_chat_model_id(&m.id))
        .map(|m| DiscoveredModel {
            kind: ServerKind::LmStudio,
            base_url: format!("{root}/v1"),
            name: m.id,
            size_bytes: None,
            max_context: None,
            loaded_context: None,
            loaded: true,
            tools: true,
        })
        .collect()
}

/// Validates that a server on `root` (default port 8080) is actually `llama-server`
/// by checking `/props` for `default_generation_settings` before reading `/v1/models`,
/// so unrelated local web servers on port 8080 are ignored.
async fn discover_llama_server(root: &str) -> Vec<DiscoveredModel> {
    let Some(http) = client(DISCOVER_TIMEOUT) else {
        return Vec::new();
    };
    let Ok(props_resp) = http.get(format!("{root}/props")).send().await else {
        return Vec::new();
    };
    if !props_resp.status().is_success() {
        return Vec::new();
    }
    let Ok(props) = props_resp.json::<Value>().await else {
        return Vec::new();
    };
    let Some(gen_settings) = props
        .get("default_generation_settings")
        .and_then(Value::as_object)
    else {
        return Vec::new();
    };
    let loaded_context = gen_settings
        .get("n_ctx")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&c| c > 0);

    let Ok(resp) = http.get(format!("{root}/v1/models")).send().await else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(list) = resp.json::<OpenAiModels>().await else {
        return Vec::new();
    };
    list.data
        .into_iter()
        .filter(|m| !m.id.trim().is_empty() && !is_non_chat_model_id(&m.id))
        .map(|m| DiscoveredModel {
            kind: ServerKind::LlamaServer,
            base_url: format!("{root}/v1"),
            name: m.id,
            size_bytes: None,
            max_context: loaded_context,
            loaded_context,
            loaded: true,
            tools: true,
        })
        .collect()
}

/// Queries `<base_url>/models` on a manually entered OpenAI-compatible server so
/// setup can offer a model picker and skip API key entry unless auth is required.
pub(crate) fn probe_openai_models(base_url: &str) -> ServerProbe {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return ServerProbe::Unavailable;
    };
    runtime.block_on(async {
        let Some(http) = client(PROBE_TIMEOUT) else {
            return ServerProbe::Unavailable;
        };
        let url = format!("{}/models", base_url.trim_end_matches('/'));
        let Ok(resp) = http.get(&url).send().await else {
            return ServerProbe::Unavailable;
        };
        let status = resp.status();
        if status.as_u16() == 401 || status.as_u16() == 403 {
            return ServerProbe::NeedsAuth;
        }
        if !status.is_success() {
            return ServerProbe::Unavailable;
        }
        let Ok(list) = resp.json::<OpenAiModels>().await else {
            return ServerProbe::Unavailable;
        };
        let models: Vec<String> = list
            .data
            .into_iter()
            .map(|m| m.id)
            .filter(|id| !id.trim().is_empty() && !is_non_chat_model_id(id))
            .collect();
        if models.is_empty() {
            ServerProbe::Unavailable
        } else {
            ServerProbe::Models(models)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn serve_routes(
        routes: Vec<(&'static str, u16, String)>,
        max_requests: usize,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let root = format!("http://{}", listener.local_addr().unwrap());
        let handle = thread::spawn(move || {
            for _ in 0..max_requests {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (status, body) = routes
                    .iter()
                    .find(|(p, _, _)| *p == path)
                    .map(|(_, s, b)| (*s, b.clone()))
                    .unwrap_or((404, "{}".into()));
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (root, handle)
    }

    #[test]
    fn discovers_lm_studio_v0_models_loaded_first_and_filters_embeddings() {
        let v0 = json!({
            "data": [
                { "id": "text-embedding-nomic", "type": "embeddings", "state": "loaded" },
                { "id": "qwen3-coder-30b", "type": "llm", "state": "not-loaded", "max_context_length": 65536 },
                { "id": "qwen3.5-9b", "type": "llm", "state": "loaded", "max_context_length": 131072, "loaded_context_length": 32768 }
            ]
        });
        let (root, handle) = serve_routes(vec![("/api/v0/models", 200, v0.to_string())], 1);
        let found = discover_roots(None, Some(&root), None);
        handle.join().unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].kind, ServerKind::LmStudio);
        assert_eq!(found[0].name, "qwen3.5-9b");
        assert!(found[0].loaded);
        assert_eq!(found[0].loaded_context, Some(32768));
        assert_eq!(found[0].base_url, format!("{root}/v1"));
        assert_eq!(found[1].name, "qwen3-coder-30b");
        assert!(!found[1].loaded);
    }

    #[test]
    fn validates_llama_server_props_and_ignores_unrelated_web_servers_on_8080() {
        let props = json!({ "default_generation_settings": { "n_ctx": 65536 } });
        let models = json!({ "data": [{ "id": "kern-35b.gguf" }] });
        let (llama_root, llama_handle) = serve_routes(
            vec![
                ("/props", 200, props.to_string()),
                ("/v1/models", 200, models.to_string()),
            ],
            2,
        );
        let found = discover_roots(None, None, Some(&llama_root));
        llama_handle.join().unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, ServerKind::LlamaServer);
        assert_eq!(found[0].name, "kern-35b.gguf");
        assert_eq!(found[0].loaded_context, Some(65536));

        // An unrelated JSON app on port 8080 without llama-server /props is ignored.
        let (web_root, web_handle) =
            serve_routes(vec![("/props", 200, json!({"ok": true}).to_string())], 1);
        let ignored = discover_roots(None, None, Some(&web_root));
        web_handle.join().unwrap();
        assert!(ignored.is_empty());
    }

    #[test]
    fn probes_manual_openai_server_for_models_or_auth_requirement() {
        let models = json!({
            "data": [
                { "id": "nomic-embed-text" },
                { "id": "qwen3:14b" }
            ]
        });
        let (ok_root, ok_handle) = serve_routes(vec![("/v1/models", 200, models.to_string())], 1);
        assert_eq!(
            probe_openai_models(&format!("{ok_root}/v1")),
            ServerProbe::Models(vec!["qwen3:14b".into()])
        );
        ok_handle.join().unwrap();

        let (auth_root, auth_handle) = serve_routes(vec![("/v1/models", 401, "{}".into())], 1);
        assert_eq!(
            probe_openai_models(&format!("{auth_root}/v1")),
            ServerProbe::NeedsAuth
        );
        auth_handle.join().unwrap();
    }

    #[test]
    fn six_ollama_models_never_hide_a_loaded_lm_studio_model_and_oversized_models_rank_last() {
        let mut models = Vec::new();
        for i in 1..=6 {
            models.push(DiscoveredModel {
                kind: ServerKind::Ollama,
                base_url: "http://127.0.0.1:11434/v1".into(),
                name: format!("ollama-model-{i}"),
                size_bytes: Some(i * 2 * crate::hardware::GIB),
                max_context: Some(32_768),
                loaded_context: None,
                loaded: false,
                tools: true,
            });
        }
        models.push(DiscoveredModel {
            kind: ServerKind::Ollama,
            base_url: "http://127.0.0.1:11434/v1".into(),
            name: "too-big-40b".into(),
            size_bytes: Some(40 * crate::hardware::GIB),
            max_context: Some(32_768),
            loaded_context: None,
            loaded: true,
            tools: true,
        });
        models.push(DiscoveredModel {
            kind: ServerKind::LmStudio,
            base_url: "http://127.0.0.1:1234/v1".into(),
            name: "lmstudio-loaded-9b".into(),
            size_bytes: None,
            max_context: Some(65_536),
            loaded_context: Some(32_768),
            loaded: true,
            tools: true,
        });
        rank(&mut models, Some(16 * crate::hardware::GIB));
        let top = select_top_models(models, 5);
        assert_eq!(top.len(), 5);
        assert_eq!(top[0].name, "lmstudio-loaded-9b");
        assert!(top.iter().any(|m| m.kind == ServerKind::Ollama));
        assert!(!top.iter().any(|m| m.name == "too-big-40b"));
    }
}
