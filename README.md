<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
    <img src="assets/turnq-on-light.svg" alt="TurnQ" width="272">
  </picture>

  <p>TurnQ is a local chat and coding terminal for KERN models on macOS, Windows, and Linux. On Windows and Linux x64 it ships with a built-in RustingStrata inference engine (CUDA/Vulkan hybrid MoE, running KERN-35B on 6 GB+ VRAM); on macOS Apple Silicon it runs natively with Metal llama.cpp. Nothing you type leaves the computer.</p>

  <p>
    <a href="https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml">
      <img src="https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml/badge.svg?branch=main" alt="Public checks">
    </a>
  </p>
</div>

![TurnQ with a KERN model: the model reads cart.py, fixes the discount bug and runs the tests](docs/media/turnq-demo.gif)

Recorded on an M4 Mac with 24 GB. The model's work is shown 6x faster; the timer on screen counts real time.

## Install

**Homebrew (macOS and Linux)**

```sh
brew install moxxylabs/tap/turnq
```

**Windows (PowerShell or Command Prompt)**

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/MoxxyLabs/TurnQ/main/install.ps1 | iex"
```

On **Windows x64** and **Linux x64**, the inference engine is **built directly into the `turnq` binary** (no external Ollama, LM Studio, or llama.cpp install required). It uses adaptive VRAM expert caching and parallel CPU MoE execution so flagship `KERN-35B` runs even on **6 GB VRAM + 16 GB RAM** GPUs. On Windows/Linux NVIDIA cards without the CUDA Toolkit, TurnQ automatically downloads NVIDIA's official CUDA 12.9 NVRTC runtime (~76 MB on Windows, SHA-256 verified) and falls back to built-in Vulkan if offline or on AMD/Intel GPUs. On **macOS Apple Silicon** and **Linux ARM64**, TurnQ uses a pinned Metal/Vulkan `llama-server` build from [llama.cpp](https://github.com/ggml-org/llama.cpp) (`17 MB` on macOS, downloaded automatically if needed). You can also connect any running OpenAI-compatible local or LAN server. See the [installation guide](docs/install.md) for details. Uses RustingStrata by Vasyl Trefilov ([third-party licenses](THIRD_PARTY_LICENSES.md)).

## Start

```sh
turnq
```

The first run opens a one-screen setup. When Ollama, LM Studio, or a local `llama-server` is running, its models come first and one Enter opens the chat with no account and no download. Otherwise pick the recommended **KERN** model (sized to fit your GPU VRAM on PCs or unified RAM on Macs, with resumable downloads and no per-cartridge builds), **GGUF file** to use a local file, or **Local or LAN server** to connect another server. [Setup guide](docs/setup.md)

The same steps from the shell:

```sh
turnq login
turnq install kern@35B        # flagship · 6 GB+ VRAM GPUs (Win/Linux) & 24-64 GB Macs
turnq install kern@9B         # 5.5 GB · 16 GB laptops without a 6 GB+ GPU
```

`turnq install kern@9B` and `turnq install kern@35B` download the model sized for your GPU VRAM or unified RAM without building patch cartridges locally. The [setup guide](docs/setup.md) shows which model each memory tier gets.

## Chat

Enter sends. Alt+Enter adds a line (Shift+Enter on Windows). Type `/` to see the commands.

| To | Do this |
| --- | --- |
| Set how much the model thinks | Ctrl+T or `/think [off\|low\|medium\|high]`. The choice is saved in the profile and never restarts the engine. |
| Read the reasoning behind a reply | Ctrl+R or `/reasoning`. |
| See the model, engine, context use and speed | `/status`. The header shows context use, the footer shows thinking and tokens per second. |
| Change the model | `/model` lists the installed models and can add one. |
| Pick a LoRA adapter | `/adapter NAME [SCALE]`, `/adapter off`, or `/adapter auto` for [automatic routing](docs/lora.md). |
| Free up context | `/compact`. TurnQ also compacts older turns on its own when the next request would not fit. |
| Start over | `/new` starts an empty conversation. `/clear` clears the screen and keeps the context. |
| Stop a reply | Ctrl+C. |
| Scroll and copy | The mouse wheel scrolls. Drag over text to copy it. |
| Free the memory | `/engine stop`, or `turnq engine stop` from the shell. |

KERN profiles let the model read, search and edit files in the directory where you started TurnQ and run commands there (`coding_tools = true`). `turnq mcp add` connects MCP servers for more tools, and `/mcp` shows them in the chat. [Usage guide](docs/usage.md)

## Speed and memory

TurnQ starts its local inference daemon when the chat opens, so the model loads while you type. The engine stops when the last TurnQ window closes, and on its own after 30 minutes without use. Only one engine runs at a time.

```sh
turnq engine status
turnq engine stop
turnq doctor
```

`turnq doctor` checks the configuration, the model file, the engine and whether the context size fits this machine's memory.

## Scripts

```sh
turnq run 'Explain this code'
turnq run --think on --jsonl - < prompt.txt
```

`turnq run` answers one prompt and exits. `--jsonl` prints one event per line: text, reasoning, tool calls and the final token counts. Add `--profile NAME` to choose a model and `--adapter NAME` to pin a LoRA for the turn.

## Build and contribute

```sh
cargo build --release --locked
./target/release/turnq
```

Build with Rust 1.95 or newer from the TurnQ checkout. Desktop control on Linux is an optional feature, because it links desktop libraries that servers do not have: run `scripts/install-linux-computer-control-deps.sh`, then build with `--features linux-computer-control`. On Windows the executable is `target\release\turnq.exe`. The public build and tests run independently of the private `toolkit/` submodule. Uses RustingStrata by Vasyl Trefilov. [Contributing](CONTRIBUTING.md) · [Releases](https://github.com/MoxxyLabs/TurnQ/releases) · [MIT license](LICENSE) · [Third-party licenses](THIRD_PARTY_LICENSES.md)
