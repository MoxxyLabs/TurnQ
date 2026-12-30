//! RustingStrata model loader and inference runner (GPU CUDA/Vulkan + CPU fallback).
//!
//! Uses RustingStrata by Vasyl Trefilov (RustingStrata License 1.0).

use std::io::Write;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rusting_strata::backend;
use rusting_strata::chat::{Hold, Jinja, Template, Think};
use rusting_strata::gguf::{Gguf, MoeOptions, PleRows};
use rusting_strata::gpu_model::{GpuModel, gpu_weight_types};
use rusting_strata::memory;
use rusting_strata::model::{Model, State};
use rusting_strata::ops::{self, Sampler};
use rusting_strata::sampling::Sampling;
use rusting_strata::serve::{self, ChatRequest};
use rusting_strata::tokenizer::Tokenizer;
use serde_json::{Value, json};

use crate::config::{PleRowsMode, ServeConfig};

const STREAM_KEEPALIVE: Duration = Duration::from_secs(15);

/// Typed completion error so HTTP distinguishes 400 client/context errors from 500 server errors.
#[derive(Debug)]
pub enum RequestError {
    BadRequest(String),
    ContextOverflow(String),
    Internal(anyhow::Error),
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest(msg) | Self::ContextOverflow(msg) => f.write_str(msg),
            Self::Internal(err) => write!(f, "{err:#}"),
        }
    }
}

impl From<anyhow::Error> for RequestError {
    fn from(err: anyhow::Error) -> Self {
        Self::Internal(err)
    }
}

impl From<std::io::Error> for RequestError {
    fn from(err: std::io::Error) -> Self {
        Self::Internal(err.into())
    }
}

/// Read-only tokenizer + chat template bundle safe to invoke concurrently with generation.
pub struct PromptTools {
    tokenizer: Tokenizer,
    template: Template,
    jinja: Option<Jinja>,
    preserve_thinking_default: bool,
}

impl PromptTools {
    /// Renders an OpenAI-style chat body with the GGUF chat template (`POST /apply-template`).
    pub fn apply_template(&self, body: &[u8]) -> Result<String> {
        let req = parse_turnq_chat_request(body)?;
        let (tpl, think_eff) = self
            .template
            .with_effort(req.reasoning_effort.as_deref(), req.think);
        let think = think_eff.unwrap_or(true);
        let preserve = req
            .preserve_thinking
            .unwrap_or(self.preserve_thinking_default);
        let (_, prompt) = tpl.generation_prompt(
            self.jinja.as_ref(),
            &req.messages,
            &req.tools,
            think,
            preserve,
        )?;
        Ok(prompt)
    }

    /// Tokenizes raw text using the loaded GGUF tokenizer (`POST /tokenize`).
    pub fn tokenize(&self, content: &str, add_special: bool) -> Result<Vec<u32>> {
        self.tokenizer.encode_special(content, add_special)
    }
}

/// Live RustingStrata execution backend holding either GPU (`GpuModel`) or CPU (`State`) state.
enum Execution<'m> {
    Gpu(Box<GpuModel<'m>>),
    Cpu(State),
}

/// Complete loaded model + tokenizer + chat template + execution state.
pub struct LoadedEngine<'m> {
    model: &'m Model<'m>,
    prompt_tools: Arc<PromptTools>,
    defaults: rusting_strata::sampling::Defaults,
    dry_breakers: Arc<Vec<bool>>,
    tool_tags: Option<(usize, usize)>,
    execution: Execution<'m>,
    alias: String,
    context_tokens: usize,
    mtp_drafts: usize,
    reasoning_budget_default: usize,
    cache_prompt_default: bool,
    backend_label: String,
}

/// Sets KV cache and NVRTC process environment variables before GPU init.
fn configure_process_env(cfg: &ServeConfig) {
    let kv = cfg.kv_cache_type.as_str();
    // SAFETY: called once on the main thread before spawning worker threads or loading backends.
    unsafe {
        std::env::set_var("STRATA_KV_K", kv);
        std::env::set_var("STRATA_KV_V", kv);
        std::env::set_var("STRATA_KV", kv);
        if kv == "q8" {
            std::env::set_var("STRATA_KV_Q8", "1");
        } else {
            std::env::remove_var("STRATA_KV_Q8");
        }
        if let Some(nvrtc) = &cfg.nvrtc_path
            && std::env::var_os("STRATA_NVRTC").is_none()
        {
            std::env::set_var("STRATA_NVRTC", nvrtc);
        }
    }
}

fn to_ple_rows(mode: PleRowsMode) -> PleRows {
    match mode {
        PleRowsMode::Auto => PleRows::Auto,
        PleRowsMode::Ram => PleRows::Ram,
        PleRowsMode::Disk => PleRows::Disk,
    }
}

fn is_vram_short_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("out of memory")
        || msg.contains("vram")
        || msg.contains("not enough memory")
        || msg.contains("margin")
        || msg.contains("allocation failed")
}

fn load_jinja(gguf: &Gguf, tok: &Tokenizer) -> (Template, Option<Jinja>) {
    let own = gguf
        .meta
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str());
    let tpl = Template::detect(own);
    let Some(src) = own else {
        return (tpl, None);
    };
    let token_str = |key: &str| -> String {
        gguf.meta
            .get(key)
            .and_then(|v| v.as_u64())
            .map(|id| String::from_utf8_lossy(tok.token_bytes(id as u32)).into_owned())
            .unwrap_or_default()
    };
    let add_bos = gguf
        .meta
        .get("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.as_u64())
        == Some(1);
    let jinja = Jinja::new(
        "gguf",
        src.to_owned(),
        &token_str("tokenizer.ggml.bos_token_id"),
        &token_str("tokenizer.ggml.eos_token_id"),
        add_bos,
    )
    .ok();
    (tpl, jinja)
}

/// Loads the GGUF model, initializes CUDA/Vulkan (or CPU fallback), and returns a live engine.
pub fn open_and_run_with_engine<R>(
    cfg: &ServeConfig,
    f: impl FnOnce(LoadedEngine<'_>) -> Result<R>,
) -> Result<R> {
    configure_process_env(cfg);
    if cfg.watchdog {
        spawn_ram_floor_watchdog();
    }

    eprintln!(
        "turnq-engine: loading model weights into GPU/RAM ({})",
        cfg.model.display()
    );
    let moe = MoeOptions {
        defer_preload: true,
        ple_rows: Some(to_ple_rows(cfg.ple_rows)),
        ..MoeOptions::default()
    };
    let gguf = Gguf::open_with_ple(&cfg.model, moe, cfg.ple.clone())
        .with_context(|| format!("failed to open GGUF {}", cfg.model.display()))?;
    let tokenizer = Tokenizer::from_gguf(&gguf).context("failed to load tokenizer from GGUF")?;
    let (template, jinja) = load_jinja(&gguf, &tokenizer);
    let gguf_sampling = Sampling::from_meta(&gguf.meta);
    let defaults = Sampling::default().resolve(&gguf_sampling).defaults;
    let dry_breakers = ops::dry_breakers(&tokenizer, &cfg.alias);
    let tool_tags = tokenizer
        .token_id("<tool_call>")
        .zip(tokenizer.token_id("</tool_call>"))
        .map(|(a, b)| (a as usize, b as usize));

    let force_cpu = cfg.backend.as_deref() == Some("cpu");
    let model = Model::load_with_matvec(&gguf, None, &cfg.loras, force_cpu)
        .context("failed to initialize model weights")?;

    let trained_ctx = gguf
        .meta
        .get(&format!("{}.context_length", model.cfg.arch))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .filter(|&v| v >= 128)
        .unwrap_or(cfg.context_tokens);
    let effective_ctx = cfg.context_tokens.min(trained_ctx).max(128);
    let requested_mtp = if model.cfg.n_nextn > 0 {
        cfg.mtp_drafts
    } else {
        0
    };

    let prompt_tools = Arc::new(PromptTools {
        tokenizer,
        template,
        jinja,
        preserve_thinking_default: cfg.preserve_thinking,
    });

    if !force_cpu {
        match try_load_gpu(cfg, &gguf, &model, effective_ctx, requested_mtp) {
            Ok((gpu, backend_label, effective_mtp)) => {
                gguf.start_deferred_preload();
                eprintln!(
                    "turnq-engine: model ready (backend={backend_label}, ctx={effective_ctx}, kv={}, mtp={effective_mtp})",
                    cfg.kv_cache_type
                );
                let engine = LoadedEngine {
                    model: &model,
                    prompt_tools,
                    defaults,
                    dry_breakers,
                    tool_tags,
                    execution: Execution::Gpu(Box::new(gpu)),
                    alias: cfg.alias.clone(),
                    context_tokens: effective_ctx,
                    mtp_drafts: effective_mtp,
                    reasoning_budget_default: cfg.reasoning_budget,
                    cache_prompt_default: cfg.cache_prompt,
                    backend_label,
                };
                return f(engine);
            }
            Err(err) => {
                if cfg.backend.is_some() {
                    return Err(err);
                }
                eprintln!("turnq-engine: GPU unavailable ({err:#}); falling back to CPU execution");
            }
        }
    }

    let cpu_model = if force_cpu {
        model
    } else {
        drop(model);
        Model::load_with_matvec(&gguf, None, &cfg.loras, true)
            .context("failed to initialize CPU model weights")?
    };
    gguf.start_deferred_preload();
    eprintln!(
        "turnq-engine: model ready (backend=cpu, ctx={effective_ctx}, kv={}, mtp=0)",
        cfg.kv_cache_type
    );
    let engine = LoadedEngine {
        model: &cpu_model,
        prompt_tools,
        defaults,
        dry_breakers,
        tool_tags,
        execution: Execution::Cpu(State::new(&cpu_model.cfg)),
        alias: cfg.alias.clone(),
        context_tokens: effective_ctx,
        mtp_drafts: 0,
        reasoning_budget_default: cfg.reasoning_budget,
        cache_prompt_default: cfg.cache_prompt,
        backend_label: "cpu".to_owned(),
    };
    f(engine)
}

fn try_load_gpu<'m>(
    cfg: &ServeConfig,
    gguf: &Gguf,
    model: &'m Model<'m>,
    ctx: usize,
    mtp: usize,
) -> Result<(GpuModel<'m>, String, usize)> {
    // RustingStrata's `open(None)` only falls back from CUDA to Vulkan on `"CUDA init"`
    // driver errors, not when NVRTC is absent offline. Try explicit CUDA then Vulkan so
    // offline NVIDIA GPUs seamlessly accelerate on Vulkan instead of dropping to CPU.
    let explicit_storage: [&str; 1];
    let candidates: &[&str] = match cfg.backend.as_deref() {
        Some(explicit) => {
            explicit_storage = [explicit];
            &explicit_storage
        }
        None => &["cuda", "vulkan"],
    };

    let mut last_err: Option<anyhow::Error> = None;
    for (idx, &backend_kind) in candidates.iter().enumerate() {
        match try_load_gpu_backend(cfg, gguf, model, ctx, mtp, backend_kind) {
            Ok(loaded) => return Ok(loaded),
            Err(err) => {
                if idx + 1 < candidates.len() {
                    eprintln!(
                        "turnq-engine: {backend_kind} unavailable ({err:#}); trying {} fallback",
                        candidates[idx + 1]
                    );
                }
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("no GPU backend available")))
}

fn try_load_gpu_backend<'m>(
    cfg: &ServeConfig,
    gguf: &Gguf,
    model: &'m Model<'m>,
    ctx: usize,
    mtp: usize,
    backend_kind: &str,
) -> Result<(GpuModel<'m>, String, usize)> {
    match backend_kind {
        "cuda" => eprintln!("turnq-engine: initializing CUDA GPU"),
        "vulkan" => eprintln!("turnq-engine: initializing Vulkan GPU"),
        "hip" => eprintln!("turnq-engine: initializing HIP GPU"),
        other => eprintln!("turnq-engine: initializing {other} GPU"),
    }

    let weight_types = gpu_weight_types(gguf);
    let initial_chunk = cfg.chunk.unwrap_or_else(|| ctx.min(2048).max(512));
    let mut chunk = initial_chunk;
    let margin_bytes = cfg.vram_margin_mib << 20;

    loop {
        let mut cards = backend::open_all(Some(backend_kind), &[0])?;
        let label = cards
            .first()
            .map(|c| c.name().to_owned())
            .unwrap_or_else(|| backend_kind.to_owned());
        for card in &cards {
            card.preflight(&weight_types, false)?;
        }
        eprintln!(
            "turnq-engine: allocating KV context cache (ctx={ctx}, kv={}, chunk={chunk}, margin={} MiB)",
            cfg.kv_cache_type, cfg.vram_margin_mib
        );
        let margins = [margin_bytes];
        match GpuModel::load_split_from(
            model,
            std::mem::take(&mut cards),
            ctx,
            chunk,
            &margins,
            None,
            mtp,
            1,
            None,
            0,
        ) {
            Ok(mut gpu) => {
                // Adaptive hot-expert caching tuned for 6-16 GB consumer GPUs.
                gpu.short = 32;
                gpu.cache_ram = cfg.cache_ram_mib << 20;
                gpu.adapt_every = 32;
                gpu.adapt_swaps = 64;
                gpu.keep_decode_set = true;
                let active_mtp = if mtp > 0 && gpu.k > 0 { gpu.k } else { 0 };
                return Ok((gpu, label, active_mtp));
            }
            Err(err) if cfg.chunk.is_none() && chunk > 512 && is_vram_short_error(&err) => {
                let next_chunk = (chunk / 2).max(512);
                eprintln!(
                    "turnq-engine: tightening prefill chunk {chunk} -> {next_chunk} for tight VRAM"
                );
                chunk = next_chunk;
            }
            Err(err) => return Err(err),
        }
    }
}

impl LoadedEngine<'_> {
    pub fn alias(&self) -> &str {
        &self.alias
    }

    pub fn context_tokens(&self) -> usize {
        self.context_tokens
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn prompt_tools(&self) -> Arc<PromptTools> {
        Arc::clone(&self.prompt_tools)
    }

    /// Renders an OpenAI-style chat body with the GGUF chat template (`POST /apply-template`).
    pub fn apply_template(&self, body: &[u8]) -> Result<String> {
        self.prompt_tools.apply_template(body)
    }

    /// Tokenizes raw text using the loaded GGUF tokenizer (`POST /tokenize`).
    pub fn tokenize(&self, content: &str, add_special: bool) -> Result<Vec<u32>> {
        self.prompt_tools.tokenize(content, add_special)
    }

    /// Executes one `/v1/chat/completions` request, streaming SSE or writing one JSON reply.
    pub fn handle_chat_completion(
        &mut self,
        stream: &mut TcpStream,
        body: &[u8],
        request_id: u64,
    ) -> std::result::Result<(), RequestError> {
        let raw_json: Value = serde_json::from_slice(body)
            .map_err(|err| RequestError::BadRequest(format!("invalid JSON body: {err}")))?;
        let req = parse_turnq_chat_request(body)
            .map_err(|err| RequestError::BadRequest(format!("{err:#}")))?;
        let cache_prompt = raw_json["cache_prompt"]
            .as_bool()
            .unwrap_or(self.cache_prompt_default);

        let (tpl, think_eff) = self
            .prompt_tools
            .template
            .with_effort(req.reasoning_effort.as_deref(), req.think);
        let think = think_eff.unwrap_or(true);
        let preserve = req
            .preserve_thinking
            .unwrap_or(self.prompt_tools.preserve_thinking_default);

        let (open_assistant, prompt) = tpl
            .generation_prompt(
                self.prompt_tools.jinja.as_ref(),
                &req.messages,
                &req.tools,
                think,
                preserve,
            )
            .map_err(|err| RequestError::BadRequest(format!("{err:#}")))?;
        let ids = self
            .prompt_tools
            .tokenizer
            .encode(&prompt)
            .map_err(|err| RequestError::BadRequest(format!("{err:#}")))?;
        if ids.is_empty() {
            return Err(RequestError::BadRequest(
                "rendered prompt produced zero tokens".into(),
            ));
        }
        if ids.len() >= self.context_tokens {
            return Err(RequestError::ContextOverflow(format!(
                "prompt ({} tokens) exceeds context window ({} tokens)",
                ids.len(),
                self.context_tokens
            )));
        }

        let n_hist = req
            .messages
            .len()
            .saturating_sub(usize::from(open_assistant));
        let n_sys = req
            .messages
            .iter()
            .take_while(|m| m.role == "system")
            .count();
        let sys_tokens = if cache_prompt && n_sys > 0 {
            tpl.prompt(
                self.prompt_tools.jinja.as_ref(),
                &req.messages[..n_sys],
                &req.tools,
                think,
                preserve,
                false,
            )
            .ok()
            .and_then(|s| self.prompt_tools.tokenizer.encode(&s).ok())
            .map_or(0, |v| v.len().min(ids.len()))
        } else {
            0
        };
        let hist_tokens = if cache_prompt && n_hist > 0 {
            tpl.prompt(
                self.prompt_tools.jinja.as_ref(),
                &req.messages[..n_hist],
                &req.tools,
                think,
                preserve,
                false,
            )
            .ok()
            .and_then(|s| self.prompt_tools.tokenizer.encode(&s).ok())
            .map_or(0, |v| v.len().min(ids.len()))
        } else {
            0
        };

        let room = self.context_tokens.saturating_sub(ids.len());
        let max_tokens = req.max_tokens.unwrap_or(room).min(room).max(1);
        let think_open = prompt.trim_end().ends_with("<think>");
        let mut sampler = self.build_sampler(&req);

        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let completion_id = format!("chatcmpl-turnq-{request_id}");
        let alias = self.alias.clone();

        let make_chunk = |delta: Value, finish: Option<&str>| -> Value {
            json!({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": alias,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                }],
            })
        };

        if req.stream {
            stream.write_all(serve::sse_head(stream).as_bytes())?;
            stream.flush()?;
        }

        let t_prefill_start = Instant::now();
        let prefill_res = {
            let execution = &mut self.execution;
            let model = self.model;
            serve::alive(stream, req.stream, || -> Result<(Vec<f32>, usize)> {
                match execution {
                    Execution::Gpu(gpu) => {
                        if !cache_prompt {
                            gpu.reset()?;
                            let l = gpu.prefill(&ids)?;
                            Ok((l, 0))
                        } else {
                            gpu.prefill_cached(&ids, sys_tokens, hist_tokens)
                        }
                    }
                    Execution::Cpu(state) => {
                        *state = State::new(&model.cfg);
                        let mut progress = |_done: usize| {};
                        let l = model.prefill(state, &ids, &mut progress);
                        Ok((l, 0))
                    }
                }
            })
        };
        let (logits, cached) = match prefill_res {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("turnq-engine: prefill error: {err:#}");
                if serve::gone(stream) {
                    return Ok(());
                }
                if req.stream {
                    let msg = serve::error_reply(stream, true, &err);
                    let _ = stream.write_all(msg.as_bytes());
                    let _ = stream.flush();
                    return Ok(());
                }
                return Err(RequestError::Internal(err));
            }
        };
        let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1e3;

        if serve::gone(stream) {
            return Ok(());
        }

        let t_decode_start = Instant::now();
        let tools_active = req.tool_calls && !req.tools.is_empty();
        let mut hold = Hold::new(tools_active, req.stop.clone()).tagged(tpl.call_tag());
        let mut think_split = Think::new(think_open);
        let mut streamed_calls: Vec<String> = Vec::new();
        let mut last_activity = Instant::now();

        if req.stream {
            write!(
                stream,
                "data: {}\n\n",
                make_chunk(json!({"role": "assistant", "content": ""}), None)
            )?;
            stream.flush()?;
        }

        let budget = req.thinking_budget.unwrap_or(self.reasoning_budget_default);
        let think_cap = Some((think_open, budget, tpl.think_close_newlines()));
        let draft_before = match &self.execution {
            Execution::Gpu(g) => Some(g.drafts),
            Execution::Cpu(_) => None,
        };

        let mut token_count = 0usize;
        let decode_res =
            self.decode_tokens(&mut sampler, logits, max_tokens, think_cap, &mut |piece| {
                token_count += 1;
                if token_count.is_multiple_of(16) && serve::gone(stream) {
                    bail!("client closed the connection");
                }
                let visible = hold.push(piece);
                if req.stream {
                    if !visible.is_empty() {
                        send_split(stream, &make_chunk, think_split.feed(visible))?;
                        stream.flush()?;
                        last_activity = Instant::now();
                    } else if last_activity.elapsed() >= STREAM_KEEPALIVE {
                        stream.write_all(b": keep-alive\n\n")?;
                        stream.flush()?;
                        last_activity = Instant::now();
                    }
                    if tools_active {
                        // Only parse partial tool calls in visible answer text outside `<think>`,
                        // never on `<tool_call>` mentions inside reasoning traces.
                        let partials =
                            partial_calls_after_think(&tpl, &hold.text, &req.tools, think_open);
                        for delta in call_deltas(&partials, &mut streamed_calls) {
                            write!(
                                stream,
                                "data: {}\n\n",
                                make_chunk(json!({"tool_calls": [delta]}), None)
                            )?;
                            stream.flush()?;
                            last_activity = Instant::now();
                        }
                    }
                }
                Ok(hold.stopped)
            });

        let (out_tokens, stopped) = match decode_res {
            Ok(pair) => pair,
            Err(err) => {
                if serve::gone(stream) {
                    return Ok(());
                }
                eprintln!("turnq-engine: decode error: {err:#}");
                if req.stream {
                    let msg = serve::error_reply(stream, true, &err);
                    let _ = stream.write_all(msg.as_bytes());
                    let _ = stream.flush();
                    return Ok(());
                }
                return Err(RequestError::Internal(err));
            }
        };

        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1e3;
        let draft_delta = match (draft_before, &self.execution) {
            (Some((p0, a0)), Execution::Gpu(g)) if g.drafts.0 > p0 => {
                Some((g.drafts.0 - p0, g.drafts.1.saturating_sub(a0)))
            }
            _ => None,
        };
        let timings = serve::timings(
            ids.len(),
            cached,
            out_tokens.len(),
            prefill_ms,
            decode_ms,
            draft_delta,
        );
        let usage = json!({
            "prompt_tokens": ids.len(),
            "completion_tokens": out_tokens.len(),
            "total_tokens": ids.len() + out_tokens.len(),
            "prompt_tokens_details": { "cached_tokens": cached },
        });

        let calls = if tools_active {
            parse_calls_after_think(&tpl, &hold.text, &req.tools, think_open)
        } else {
            None
        };
        let called = calls.as_ref().is_some_and(|(_, c)| !c.is_empty());
        let finish_reason = if called {
            "tool_calls"
        } else if stopped {
            "stop"
        } else {
            "length"
        };

        if req.stream {
            let remaining = if called { None } else { Some(hold.rest()) };
            if let Some(rest) = remaining {
                send_split(stream, &make_chunk, think_split.feed(rest))?;
            }
            send_split(stream, &make_chunk, think_split.finish())?;
            if let Some((_, list)) = &calls {
                for delta in call_deltas(list, &mut streamed_calls) {
                    write!(
                        stream,
                        "data: {}\n\n",
                        make_chunk(json!({"tool_calls": [delta]}), None)
                    )?;
                }
            }
            let mut final_chunk = make_chunk(json!({}), Some(finish_reason));
            final_chunk["usage"] = usage;
            final_chunk["timings"] = timings;
            write!(stream, "data: {final_chunk}\n\ndata: [DONE]\n\n")?;
            stream.flush()?;
        } else {
            let message = build_non_stream_message(think_open, &hold.text, calls.as_ref());
            let payload = json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": self.alias,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }],
                "usage": usage,
                "timings": timings,
            })
            .to_string();
            serve::send(stream, "200 OK", "application/json", &payload);
        }
        Ok(())
    }

    fn build_sampler(&self, req: &ChatRequest) -> Sampler {
        let mut s = Sampler::greedy();
        s.temp = req.temperature.unwrap_or(self.defaults.temp);
        s.top_k = req.top_k.unwrap_or(self.defaults.top_k);
        s.top_p = req.top_p.unwrap_or(self.defaults.top_p);
        s.min_p = req.min_p.unwrap_or(self.defaults.min_p);
        s.repeat = req.repeat_penalty.unwrap_or(self.defaults.repeat);
        s.last_n = req.penalty_last_n.unwrap_or(self.defaults.last_n);
        s.presence = req.presence_penalty.unwrap_or(0.0);
        s.frequency = req.frequency_penalty.unwrap_or(0.0);
        s.dry_mult = req.dry_multiplier.unwrap_or(0.0);
        s.dry_base = req.dry_base.unwrap_or(1.75);
        s.dry_allowed = req.dry_allowed_length.unwrap_or(2);
        s.dry_breakers = Arc::clone(&self.dry_breakers);
        s.tool_tags = self.tool_tags;
        s.rng = ops::seed(req.seed);
        s.think_temp = req.think_temperature;
        s.answer_temp = req.answer_temperature;
        s
    }

    fn decode_tokens(
        &mut self,
        smp: &mut Sampler,
        mut logits: Vec<f32>,
        max_tokens: usize,
        think_cap: Option<(bool, usize, bool)>,
        emit: &mut dyn FnMut(&str) -> Result<bool>,
    ) -> Result<(Vec<u32>, bool)> {
        let eos = self.prompt_tools.tokenizer.eos_ids();
        let mtp = self.mtp_drafts > 0;
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut row = 0usize;
        let mut ahead: Option<u32> = None;
        let mut stopped = false;
        let mut fed_eos = false;
        let mut fed = Vec::new();

        let (mut in_think, budget, close_nl) = think_cap.unwrap_or((false, 0, true));
        let mut saw_close = false;
        let mut tail = String::new();
        let base_temp = smp.temp;
        let track_think = budget > 0 || smp.think_temp.is_some() || smp.answer_temp.is_some();
        smp.temp = smp.phase_temp(in_think, base_temp);
        let free = smp.limit.is_none();

        let res = (|| -> Result<(Vec<u32>, bool)> {
            'outer: while out.len() < max_tokens {
                let next = match ahead.take() {
                    Some(t) => t,
                    None => smp.pick(&logits)? as u32,
                };
                if eos.contains(&next) {
                    stopped = true;
                    break;
                }
                let first = out.is_empty();
                if first {
                    out.push(next);
                    if emit_buffered(
                        &self.prompt_tools.tokenizer,
                        &out,
                        &mut start,
                        track_think,
                        &mut in_think,
                        &mut saw_close,
                        &mut tail,
                        smp,
                        base_temp,
                        emit,
                    )? {
                        stopped = true;
                        break;
                    }
                }

                let toks = match &mut self.execution {
                    Execution::Gpu(gpu) if free && mtp && gpu.k > 0 => {
                        let remaining = max_tokens
                            .saturating_sub(out.len())
                            .saturating_sub(usize::from(!first));
                        let cap = gpu.k.min(remaining);
                        if cap == 0 {
                            if !first {
                                out.push(next);
                                if emit_buffered(
                                    &self.prompt_tools.tokenizer,
                                    &out,
                                    &mut start,
                                    track_think,
                                    &mut in_think,
                                    &mut saw_close,
                                    &mut tail,
                                    smp,
                                    base_temp,
                                    emit,
                                )? {
                                    stopped = true;
                                }
                            }
                            break 'outer;
                        }
                        let orig_k = std::mem::replace(&mut gpu.k, cap);
                        let step_res = gpu.spec_step(next, row, smp);
                        gpu.k = orig_k;
                        let (accepted, nx, rw) = step_res?;
                        ahead = Some(nx);
                        row = rw;
                        accepted
                    }
                    Execution::Gpu(gpu) if free && smp.is_raw_greedy() => {
                        ahead = Some(gpu.step_greedy(next)?);
                        vec![next]
                    }
                    Execution::Gpu(gpu) => {
                        logits = gpu.step(next)?;
                        vec![next]
                    }
                    Execution::Cpu(state) => {
                        logits = self.model.step(state, next);
                        vec![next]
                    }
                };

                fed.extend_from_slice(&toks);
                for t in toks.into_iter().skip(usize::from(first)) {
                    if out.len() == max_tokens {
                        break;
                    }
                    if eos.contains(&t) {
                        fed_eos = true;
                        stopped = true;
                        break 'outer;
                    }
                    out.push(t);
                    if emit_buffered(
                        &self.prompt_tools.tokenizer,
                        &out,
                        &mut start,
                        track_think,
                        &mut in_think,
                        &mut saw_close,
                        &mut tail,
                        smp,
                        base_temp,
                        emit,
                    )? {
                        stopped = true;
                        break 'outer;
                    }
                }

                if budget > 0
                    && in_think
                    && !saw_close
                    && out.len() >= budget
                    && out.len() < max_tokens
                {
                    let close_str = think_close_str(close_nl, &tail);
                    let mut close_ids = self.prompt_tools.tokenizer.encode(close_str)?;
                    close_ids.truncate(max_tokens - out.len());
                    if !close_ids.is_empty() {
                        ahead = None;
                        match &mut self.execution {
                            Execution::Gpu(gpu) => {
                                logits = gpu.force_tokens(&close_ids, &mut row)?;
                                fed.extend_from_slice(&close_ids);
                            }
                            Execution::Cpu(state) => {
                                for &ct in &close_ids {
                                    logits = self.model.step(state, ct);
                                }
                            }
                        }
                        for ct in close_ids {
                            out.push(ct);
                            let decoded = self.prompt_tools.tokenizer.decode(&out[start..])?;
                            if !decoded.ends_with('\u{fffd}') {
                                if emit(&decoded)? {
                                    stopped = true;
                                    break 'outer;
                                }
                                start = out.len();
                            }
                        }
                    }
                    in_think = false;
                    saw_close = true;
                    smp.temp = smp.phase_temp(false, base_temp);
                }
            }

            if let Execution::Gpu(gpu) = &mut self.execution {
                let keep = reply_keep_len(&fed, out.len(), fed_eos, |slice| {
                    Ok(self
                        .prompt_tools
                        .tokenizer
                        .decode(slice)?
                        .ends_with(char::is_whitespace))
                })?;
                let drop_n = fed.len().saturating_sub(keep);
                let _ = gpu.keep_reply(&fed, row, drop_n);
            }
            Ok((out, stopped))
        })();

        smp.temp = base_temp;
        res
    }
}

/// Exits cleanly with code 3 if available host RAM collapses below the safety floor
/// for three consecutive checks so tight-RAM laptops never lock up or thrash the pagefile.
fn spawn_ram_floor_watchdog() {
    let floor_mb = std::env::var("STRATA_RAM_FLOOR_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(512)
        .clamp(256, 8192);
    let floor_bytes = floor_mb << 20;
    let _ = std::thread::Builder::new()
        .name("turnq-ram-watchdog".into())
        .spawn(move || {
            let mut consecutive_low = 0u8;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let Some(avail) = memory::available_ram() else {
                    return;
                };
                if avail < floor_bytes {
                    consecutive_low = consecutive_low.saturating_add(1);
                    if consecutive_low >= 3 {
                        eprintln!(
                            "turnq-engine: available RAM dropped to {} MiB (below {} MiB safety floor); exiting to prevent swap thrash",
                            avail >> 20,
                            floor_mb
                        );
                        std::process::exit(3);
                    }
                } else {
                    consecutive_low = 0;
                }
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn emit_buffered(
    tok: &Tokenizer,
    out: &[u32],
    start: &mut usize,
    track_think: bool,
    in_think: &mut bool,
    saw_close: &mut bool,
    tail: &mut String,
    smp: &mut Sampler,
    base_temp: f32,
    emit: &mut dyn FnMut(&str) -> Result<bool>,
) -> Result<bool> {
    let s = tok.decode(&out[*start..])?;
    if s.ends_with('\u{fffd}') {
        return Ok(false);
    }
    if track_think && !*saw_close {
        tail.push_str(&s);
        while tail.len() > 64 {
            let cut = tail.char_indices().nth(1).map_or(tail.len(), |(i, _)| i);
            tail.drain(..cut);
        }
        let was = *in_think;
        if !*in_think && tail.contains("<think>") {
            *in_think = true;
        }
        if *in_think && tail.contains("</think>") {
            *in_think = false;
            *saw_close = true;
        }
        if was != *in_think {
            smp.temp = smp.phase_temp(*in_think, base_temp);
        }
    }
    let stop = emit(&s)?;
    *start = out.len();
    Ok(stop)
}

fn reply_keep_len(
    fed: &[u32],
    out_len: usize,
    fed_eos: bool,
    ends_ws: impl Fn(&[u32]) -> Result<bool>,
) -> Result<usize> {
    if fed_eos {
        return Ok((out_len + 1).min(fed.len()));
    }
    let mut k = out_len.min(fed.len());
    while k > 0 && ends_ws(&fed[..k])? {
        k -= 1;
    }
    Ok(k)
}

fn think_close_str(close_nl: bool, tail: &str) -> &'static str {
    if !close_nl {
        "</think>"
    } else if tail.ends_with('\n') {
        "</think>\n\n"
    } else {
        "\n</think>\n\n"
    }
}

/// Parses OpenAI chat completions JSON and maps llama.cpp's `reasoning_budget_tokens`
/// onto RustingStrata's `thinking_budget`.
pub fn parse_turnq_chat_request(body: &[u8]) -> Result<ChatRequest> {
    let mut req = serve::chat_request(body)?;
    if let Ok(v) = serde_json::from_slice::<Value>(body)
        && let Some(budget) = v["reasoning_budget_tokens"].as_i64()
    {
        if budget == 0 {
            req.think = Some(false);
            req.thinking_budget = Some(0);
        } else if budget < 0 && req.thinking_budget.is_none() {
            // llama.cpp uses -1 for unlimited thinking; override any default cap.
            req.thinking_budget = Some(0);
        } else if budget > 0 && req.thinking_budget.is_none() {
            req.thinking_budget = Some(budget as usize);
        }
    }
    Ok(req)
}

/// Parses partial streaming tool calls strictly in the answer portion outside `<think>`.
pub fn partial_calls_after_think(
    tpl: &Template,
    full_text: &str,
    tools: &[rusting_strata::chat::Json],
    think_open: bool,
) -> Vec<(String, String)> {
    let (_, answer) = split_think(think_open, full_text);
    let Some(at) = answer.find(tpl.call_tag()) else {
        return Vec::new();
    };
    tpl.partial_calls(&answer[at..], tools)
}

/// Splits reasoning and visible text, then parses tool calls only outside `<think>`.
pub fn parse_calls_after_think(
    tpl: &Template,
    full_text: &str,
    tools: &[rusting_strata::chat::Json],
    think_open: bool,
) -> Option<(String, Vec<(String, String)>)> {
    let (reasoning, answer) = split_think(think_open, full_text);
    let parsed = tpl
        .parse_calls(&answer, tools)
        .or_else(|| tpl.finished_calls(&answer, tools))?;
    if reasoning.is_empty() {
        Some(parsed)
    } else {
        Some((parsed.0, parsed.1))
    }
}

pub fn split_think(open: bool, text: &str) -> (String, String) {
    let mut th = Think::new(open);
    let (mut r, mut a) = th.feed(text);
    let (r2, a2) = th.finish();
    r.push_str(&r2);
    a.push_str(&a2);
    (r, a)
}

pub fn send_split(
    w: &mut impl Write,
    chunk: &impl Fn(Value, Option<&str>) -> Value,
    (reasoning, answer): (String, String),
) -> Result<()> {
    if !reasoning.is_empty() {
        write!(
            w,
            "data: {}\n\n",
            chunk(json!({"reasoning_content": reasoning}), None)
        )?;
    }
    if !answer.is_empty() {
        write!(w, "data: {}\n\n", chunk(json!({"content": answer}), None))?;
    }
    Ok(())
}

pub fn call_deltas(calls: &[(String, String)], sent: &mut Vec<String>) -> Vec<Value> {
    let mut out = Vec::new();
    for (idx, (name, args)) in calls.iter().enumerate() {
        if idx == sent.len() {
            out.push(json!({
                "index": idx,
                "id": serve::call_id(),
                "type": "function",
                "function": { "name": name, "arguments": "" }
            }));
            sent.push(String::new());
        }
        if args.len() > sent[idx].len() && args.starts_with(sent[idx].as_str()) {
            out.push(json!({
                "index": idx,
                "function": { "arguments": &args[sent[idx].len()..] }
            }));
            sent[idx] = args.clone();
        }
    }
    out
}

fn build_non_stream_message(
    think_open: bool,
    text: &str,
    calls: Option<&(String, Vec<(String, String)>)>,
) -> Value {
    let (reasoning, answer) = split_think(think_open, text);
    let mut msg = json!({
        "role": "assistant",
        "content": calls.map_or(answer.as_str(), |(visible, _)| visible.as_str()),
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = json!(reasoning);
    }
    if let Some((_, list)) = calls
        && !list.is_empty()
    {
        let items: Vec<Value> = list
            .iter()
            .map(|(name, args)| {
                json!({
                    "id": serve::call_id(),
                    "type": "function",
                    "function": { "name": name, "arguments": args }
                })
            })
            .collect();
        msg["tool_calls"] = Value::Array(items);
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_reasoning_budget_tokens_to_thinking_budget() {
        let body = br#"{
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 1024
        }"#;
        let req = parse_turnq_chat_request(body).unwrap();
        assert_eq!(req.thinking_budget, Some(1024));

        let off = br#"{
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 0
        }"#;
        let req_off = parse_turnq_chat_request(off).unwrap();
        assert_eq!(req_off.think, Some(false));
        assert_eq!(req_off.thinking_budget, Some(0));

        let unlimited = br#"{
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": -1
        }"#;
        let req_unlim = parse_turnq_chat_request(unlimited).unwrap();
        assert_eq!(req_unlim.think, None);
        assert_eq!(req_unlim.thinking_budget, Some(0));
    }

    #[test]
    fn parses_qwen4_tool_calls_after_think_block() {
        let tpl = Template::Qwen4 { effort: None };
        let reply = "Checking file first.\n</think><tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_calls_after_think(&tpl, reply, &[], true).unwrap();
        assert_eq!(parsed.0, "");
        assert_eq!(parsed.1.len(), 1);
        assert_eq!(parsed.1[0].0, "read_file");
        let args: Value = serde_json::from_str(&parsed.1[0].1).unwrap();
        assert_eq!(args["path"], "src/main.rs");
    }

    #[test]
    fn streaming_call_deltas_emit_header_and_incremental_arguments() {
        let mut sent = Vec::new();
        let d1 = call_deltas(&[("read_file".into(), "{\"path\":\"a".into())], &mut sent);
        assert_eq!(d1.len(), 2);
        assert_eq!(d1[0]["function"]["name"], "read_file");
        assert_eq!(d1[1]["function"]["arguments"], "{\"path\":\"a");

        let d2 = call_deltas(
            &[("read_file".into(), "{\"path\":\"a.rs\"}".into())],
            &mut sent,
        );
        assert_eq!(d2.len(), 1);
        assert_eq!(d2[0]["function"]["arguments"], ".rs\"}");
    }

    #[test]
    fn ignores_tool_call_tags_inside_reasoning_and_streams_real_call_after_think() {
        let tpl = Template::Qwen4 { effort: None };
        let thinking_only = "I should call <tool_call>\n<function=wrong_tool>\n<parameter=path>\nwrong.rs\n</parameter>\n</function>\n</tool_call> next.";
        assert!(partial_calls_after_think(&tpl, thinking_only, &[], true).is_empty());

        let with_real_call = format!(
            "{thinking_only}\n</think><tool_call>\n<function=read_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call>"
        );
        let partials = partial_calls_after_think(&tpl, &with_real_call, &[], true);
        assert_eq!(partials.len(), 1);
        assert_eq!(partials[0].0, "read_file");
        let args: Value = serde_json::from_str(&partials[0].1).unwrap();
        assert_eq!(args["path"], "src/lib.rs");
    }
}
