<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
  <img src="assets/turnq-on-light.svg" alt="TurnQ" width="272">
</picture>

# TurnQ

TurnQ connects local and cloud language models from one terminal, including OpenAI-compatible endpoints and executable provider plugins. Profiles can match a compatible LoRA to each turn automatically. Use the slash command palette to change models or providers and override the adapter. The same profiles work in scripts, with JSON Lines for structured output.

[![Public checks](https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml)

## See it in action

![TurnQ opening its setup wizard, streaming local model output, and opening the slash command palette](docs/media/turnq-demo.gif)

This recording follows setup into a live Qwen3 0.6B conversation on CPU and opens the slash command palette. [Setup](docs/media/turnq-setup.png) · [Review](docs/media/turnq-review.png) · [Welcome](docs/media/turnq-welcome.png) · [Conversation](docs/media/turnq-terminal.png) · [Slash commands](docs/media/turnq-palette.png)

## Install

The installers verify each archive against the checksums published with the release. Use the full tag to install a prerelease.

**macOS and Linux**

```sh
version=v0.1.0-alpha.2
curl -q --proto '=https' --proto-redir '=https' -fL -o install.sh "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.sh"
sh install.sh --version "$version"
```

**Windows PowerShell**

```powershell
$version = 'v0.1.0-alpha.2'
curl.exe -q --proto '=https' --proto-redir '=https' -fL -o install.ps1 "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.ps1"
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\install.ps1 -Version $version
```

See the [installation guide](docs/install.md) for executable locations, platform packages, and release selection.

## Start a session

Launch `turnq` in a terminal to start setup on the first run, or run `turnq setup` to set up a profile explicitly. Choose Offline demo to explore the interface without model weights, a local GGUF model with `llama-server`, or a local or cloud OpenAI-compatible endpoint. [Setup guide](docs/setup.md)

```sh
turnq
```

Send with Enter and insert a newline with Alt+Enter. Type `/` or press Ctrl+P to open commands. Move with the arrow keys, use Tab to complete a command, and press Esc to close the palette. Use `/provider` to switch profiles, `/adapter` to choose a registered LoRA, and Ctrl+C to cancel a generation. Managed llama.cpp profiles keep their engine running across turns. [Usage guide](docs/usage.md)

Managed profiles can select a compatible LoRA per turn using configured rules, a default, or an optional model decision. [Automatic LoRA routing](docs/lora.md) · [Live rule-based routing example](docs/media/turnq-lora.png)

## Script turns and extend providers

```sh
turnq run 'Explain this code'
turnq run --jsonl - < prompt.txt
```

For an explicit selection, add `--profile NAME`. TurnQ can use configured OpenAI-compatible endpoints and executable provider plugins. Profiles can expose approved tools from executable plugins and local MCP servers to models with tool-calling support. Prompt skills add reusable instructions to a turn. [Extensions](docs/extensions.md) · [MCP tools](docs/mcp.md) · [Prompt skills](docs/skills.md) · [Provider plugins](docs/provider-plugins.md)

Try the read-only Echo tool from a source checkout with Python 3.11 or newer.

```sh
turnq tool call --plugin examples/echo/turnq-plugin.toml echo '{"text":"Hello"}'
```

## Build and contribute

```sh
cargo build --release --locked
./target/release/turnq --version
```

Build with Rust 1.85 or newer. On Windows the executable is `target\release\turnq.exe`. [Contributing](CONTRIBUTING.md) · [Releases](https://github.com/MoxxyLabs/TurnQ/releases) · [MIT license](LICENSE)
