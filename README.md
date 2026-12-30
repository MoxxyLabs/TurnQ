<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
    <img src="assets/turnq-on-light.svg" alt="TurnQ" width="272">
  </picture>

  <p>TurnQ is a local coding terminal with a built-in inference engine for KERN models on macOS, Windows, and Linux. On Windows and Linux x64 it runs flagship <code>KERN-35B</code> on GPUs from 6 GB VRAM without Ollama, LM Studio, or <code>llama.cpp</code>; on macOS Apple Silicon it runs natively with Metal. Nothing you type leaves the computer.</p>

  <p>
    <a href="https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml">
      <img src="https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml/badge.svg?branch=main" alt="Public checks">
    </a>
  </p>
</div>

![TurnQ with a KERN model: the model reads cart.py, fixes the discount bug and runs the tests](docs/media/turnq-demo.gif)

Recorded on an M4 Mac with 24 GB. The model's work is shown 6x faster; the timer on screen counts real time.

## Built-in inference engine

TurnQ manages local inference directly instead of asking you to install and tune a separate model server:

- **Single binary on Windows x64 and Linux x64:** `crates/turnq-engine` compiles the [RustingStrata](THIRD_PARTY_LICENSES.md) engine directly into `turnq` (`provider = "strata"`). No Ollama, LM Studio, `llama-server`, or CUDA Toolkit install is required.
- **6 GB+ VRAM hybrid MoE:** For `KERN-35B` (`Qwen4-35B-A3B`), TurnQ keeps attention layers, quantized KV cache (`q4`/`q8`), and hot MoE experts resident in VRAM while executing overflow experts in parallel on the CPU. Qwen4's Engram table (`--ple` / `--ple-rows`) stays out of VRAM, and built-in MTP speculative decoding enables automatically when draft tensors are present.
- **Automatic GPU setup with Vulkan fallback:** On NVIDIA cards without a local CUDA Toolkit, TurnQ automatically fetches NVIDIA's official CUDA 12.9 NVRTC runtime (~76 MB on Windows, ~90 MB on Linux, SHA-256 verified) on first start and caches compiled kernels locally. Offline NVIDIA machines, AMD, and Intel GPUs run automatically on built-in Vulkan with zero extra downloads.
- **Native Metal on macOS Apple Silicon (and Linux ARM64):** Uses a pinned `llama-server` build from [llama.cpp](https://github.com/ggml-org/llama.cpp) (`17 MB` on macOS, downloaded automatically if needed) with Metal acceleration, lazy mmap, and MTP decoding.
- **Ready-to-run KERN models:** `turnq install kern@35B` and `turnq install kern@9B` download ready-to-chat weights sized to your GPU VRAM or unified RAM with HTTP Range resume. No local cartridge builds or patching wait times.
- **Works with existing servers too:** Still connects to local or LAN Ollama, LM Studio, `llama-server`, or any OpenAI-compatible endpoint.

Uses RustingStrata by Vasyl Trefilov ([third-party licenses](THIRD_PARTY_LICENSES.md)).

## Install

**Homebrew (macOS and Linux)**

```sh
brew install moxxylabs/tap/turnq
```

**Windows (PowerShell or Command Prompt)**

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/MoxxyLabs/TurnQ/main/install.ps1 | iex"
```

Linux and macOS shell installers, manual verification steps, and optional `llama.cpp` setup are in the [installation guide](docs/install.md).

## Start

```sh
turnq
```

The first run opens a one-screen setup. When Ollama, LM Studio, or a local `llama-server` is already running, its models come first and one Enter opens the chat with no account and no download. Otherwise pick the recommended **KERN** model (sized to your GPU VRAM on PCs or unified RAM on Macs), **GGUF file** to run a local model file, or **Local or LAN server** to connect another endpoint. [Setup guide](docs/setup.md)

The same steps from the shell:

```sh
turnq login
turnq install kern@35B        # flagship · 6 GB+ VRAM GPUs (Win/Linux) & 24-64 GB Macs
turnq install kern@9B         # 5.5 GB · 16 GB laptops without a 6 GB+ GPU
```

### Hardware tiers

| Hardware | Engine | Recommended model | Default context |
| --- | --- | --- | --- |
| 16 GB laptop (no 6 GB+ GPU) | Built-in Strata (Win/Linux) / Metal (Mac) | `kern@9B` `Q4_K_M` (5.5 GB) | 32K |
| 6-12 GB GPU + 16 GB+ RAM (Win/Linux) | Built-in TurnQ Engine (CUDA/Vulkan hybrid MoE) | `kern@35B` `UD-IQ2_XS` (12.1 GB + 10.7 GB Engram) | 32K-64K |
| 24 GB Apple Silicon Mac | Metal `llama.cpp` | `kern@35B` `UD-IQ2_XS` | 128K |
| 16 GB GPU + 24 GB+ RAM (Win/Linux) | Built-in TurnQ Engine (CUDA/Vulkan hybrid MoE) | `kern@35B` `UD-Q3_K_XL` (18.0 GB + 10.7 GB Engram) | 64K |
| 32-36 GB Apple Silicon Mac | Metal `llama.cpp` | `kern@35B` `UD-Q3_K_XL` | 128K |
| 24-32 GB+ GPU (Win/Linux) or 48 GB+ Mac | Built-in TurnQ Engine / Metal `llama.cpp` | `kern@35B` `UD-Q4_K_XL` (23.4 GB + 10.7 GB Engram) | 128K |

## Chat and coding tools

Enter sends. Alt+Enter adds a line (Shift+Enter on Windows). Type `/` to see grouped commands.

| To | Do this |
| --- | --- |
| Set how much the model thinks | Ctrl+T or `/think [off\|low\|medium\|high]`. Saved in the profile without restarting the engine. |
| Read the reasoning behind a reply | Ctrl+R or `/reasoning`. |
| See model, engine, context use, and speed | `/status`. The header shows context use; the footer shows thinking mode and tokens per second. |
| Switch or add a model | `/model`. |
| Pick a LoRA adapter | `/adapter NAME [SCALE]`, `/adapter off`, or `/adapter auto` for [automatic routing](docs/lora.md). |
| Free up context | `/compact`. TurnQ also compacts older turns automatically before a request overflows context. |
| Start over | `/new` starts a fresh conversation. `/clear` clears the screen and keeps context. |
| Stop a reply | Ctrl+C. |
| Scroll and copy | Mouse wheel scrolls; drag over text to copy it. |
| Free memory | `/engine stop`, or `turnq engine stop` from the shell. |

KERN profiles enable local coding tools in your current workspace (`coding_tools = true`): reading, searching, and editing files, plus running shell commands with approval controls. Built-in offline Foundry Doc Packs inject up-to-date framework docs via local BM25 search at zero GPU cost, `turnq goal` runs autonomous verify-until-passing loops, and `turnq mcp add` connects MCP servers (`/mcp` inspects them in chat). [Usage guide](docs/usage.md)

## Engine lifecycle and diagnostics

TurnQ runs its inference daemon strictly on loopback (`127.0.0.1`) with a per-launch bearer token and starts warming the model while you type. Only one engine runs at a time; it stops when the last TurnQ window closes or after 30 minutes of idle time.

```sh
turnq engine status
turnq engine stop
turnq engine install nvrtc    # pre-fetch NVIDIA CUDA 12.9 NVRTC on Windows/Linux x64
turnq engine licenses         # print embedded third-party engine licenses
turnq doctor
```

`turnq doctor` checks your `config.toml`, model file, engine backend, GPU VRAM / RAM headroom vs context size, and saved registry auth offline.

## Scripts and automation

```sh
turnq run 'Explain this code'
turnq run --think on --jsonl - < prompt.txt
turnq goal 'Fix failing tests in src/cart.ts and keep typecheck green'
```

`turnq run` answers one prompt and exits (`--jsonl` streams structured events: text, reasoning, tool calls, and token counts). Add `--profile NAME` to choose a profile and `--adapter NAME` to pin a LoRA for the turn.

## Build and contribute

```sh
cargo build --release --locked
./target/release/turnq
```

Build with Rust 1.95 or newer from the TurnQ checkout. The workspace splits the CLI (`crates/turnq-cli`) from the embedded RustingStrata daemon (`crates/turnq-engine`, linked automatically on Windows x64 and Linux x64). Desktop control on Linux is an optional feature so headless servers do not need GUI libraries: run `scripts/install-linux-computer-control-deps.sh`, then build with `--features linux-computer-control`. On Windows the executable is `target\release\turnq.exe`. The public build and tests run independently of the private `toolkit/` submodule.

Uses RustingStrata by Vasyl Trefilov. [Contributing](CONTRIBUTING.md) · [Releases](https://github.com/MoxxyLabs/TurnQ/releases) · [MIT license](LICENSE) · [Third-party licenses](THIRD_PARTY_LICENSES.md)
