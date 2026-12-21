<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
    <img src="assets/turnq-on-light.svg" alt="TurnQ" width="272">
  </picture>

  <p>TurnQ is a local chat and coding terminal for KERN models. It installs the KERN model that fits your machine from the MoxxyLabs registry, runs it with llama.cpp, and keeps the engine warm between sessions. Nothing you type leaves the computer.</p>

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

**Windows PowerShell**

```powershell
$version = (curl.exe -fsSL 'https://api.github.com/repos/MoxxyLabs/TurnQ/releases?per_page=1' | Out-String | ConvertFrom-Json)[0].tag_name
curl.exe -q --proto '=https' --proto-redir '=https' -fL -o install.ps1 "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.ps1"
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\install.ps1 -Version $version
```

TurnQ runs models with `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp). Homebrew installs it together with TurnQ. On Windows, the first run downloads the build for your graphics card (NVIDIA, AMD, Intel or none), and `turnq engine install` does the same from the shell. See the [installation guide](docs/install.md) for executable locations and release selection.

## Start

```sh
turnq
```

The first run opens a short setup. Choose **KERN** to sign in and download the model that fits this machine's memory, **GGUF file** to use a model you already have, or **Local or LAN server** for Ollama, LM Studio or another OpenAI-compatible server on this computer or your network. The chat opens when setup is saved. [Setup guide](docs/setup.md)

The same steps from the shell:

```sh
turnq login
turnq install kern@35B        # turnq install --list shows everything
```

`turnq install kern@35B` picks the largest KERN model that fits this machine's memory and adds all of its LoRA adapters. On a PC with a graphics card it counts the card's memory too. The context size is set from the memory that is left. The [setup guide](docs/setup.md) shows which model each memory size gets.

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

TurnQ starts `llama-server` when the chat opens, so the model loads while you type. The engine stops when the last TurnQ window closes, and on its own after 30 minutes without use. Only one engine runs at a time.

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

Build with Rust 1.85 or newer from the TurnQ checkout. Desktop control on Linux is an optional feature, because it links desktop libraries that servers do not have: run `scripts/install-linux-computer-control-deps.sh`, then build with `--features linux-computer-control`. On Windows the executable is `target\release\turnq.exe`. The public build and tests run independently of the private `toolkit/` submodule. [Contributing](CONTRIBUTING.md) · [Releases](https://github.com/MoxxyLabs/TurnQ/releases) · [MIT license](LICENSE)
