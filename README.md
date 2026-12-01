<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
  <img src="assets/turnq-on-light.svg" alt="TurnQ" width="272">
</picture>

# TurnQ

TurnQ connects local and cloud language models from one terminal, using provider CLIs, APIs, OpenAI-compatible endpoints, or executable provider plugins. Profiles can match a compatible LoRA to each turn automatically. Use the slash command palette to change models or providers and override the adapter. The same profiles work in scripts, with JSON Lines for structured output.

[![Public checks](https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml)

## See it in action

![TurnQ opening the Local and Cloud setup groups, streaming a local reply, and opening the slash palette](docs/media/turnq-demo.gif)

The recording shows both setup groups and a local setup, then a separate live chat with Qwen3 0.6B running on CPU. The final view has statusline mode enabled. [Local connections](docs/media/turnq-local.png) · [Cloud connections](docs/media/turnq-cloud.png) · [Setup review](docs/media/turnq-review.png) · [Slash palette](docs/media/turnq-palette.png)

A scripted loopback provider supplies the response and reasoning in these captures. The bundled Prompt Style extension supplies the rail and modal. [Extension views](docs/extensions.md) · [Collapsed reasoning and plugin rail](docs/media/turnq-thinking.png) · [Plugin modal](docs/media/turnq-plugins.png)

## Install

The installers verify each archive against the checksums published with the release. Use the full tag to install a prerelease.

**macOS and Linux**

```sh
version=v0.1.0-alpha.4
curl -q --proto '=https' --proto-redir '=https' -fL -o install.sh "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.sh"
sh install.sh --version "$version"
```

**Windows PowerShell**

```powershell
$version = 'v0.1.0-alpha.4'
curl.exe -q --proto '=https' --proto-redir '=https' -fL -o install.ps1 "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.ps1"
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\install.ps1 -Version $version
```

See the [installation guide](docs/install.md) for executable locations, platform packages, and release selection.

## Start a session

Launch `turnq` in a terminal to start setup on the first run, or run `turnq setup` to set up a profile explicitly. Choose Local or Cloud. Local setup offers a managed GGUF model with `llama-server`, a running local endpoint, and an Offline demo that needs no model weights. Cloud setup offers official provider CLIs, APIs, and custom OpenAI-compatible endpoints. [Setup guide](docs/setup.md) · [Official cloud CLIs](docs/cloud-cli.md) · [Native APIs](docs/native-apis.md)

```sh
turnq
```

Send with Enter and insert a newline with Alt+Enter. Type `/` or press Ctrl+P to open commands. Move with the arrow keys, use Tab to complete a command, and press Esc to close the palette. Use `/provider` to switch profiles, `/adapter` to choose a registered LoRA, and Ctrl+C to cancel a generation. Managed llama.cpp profiles keep their engine running across turns. [Usage guide](docs/usage.md)

The header shows the model and provider beside a ten-pipe context meter. The percentage shows how much of the context budget the conversation uses. A `~` in the statusline marks an estimate. Completed replies show elapsed time. The footer shows shortcut hints by default. Use `/statusline on` to show status fields, `/statusline off` to restore shortcuts, and `/statusline` to choose fields. Ctrl+R opens available provider reasoning, and Ctrl+F focuses an open plugin rail. [Keyboard hints](docs/media/turnq-terminal.png) · [Statusline on](docs/media/turnq-footer.png) · [Footer settings](docs/media/turnq-statusline.png)

On a tool-capable chat profile, ask “Show my Git branch and pull request in the footer” to save a custom statusline. A vision-capable profile can receive screenshots pasted directly into the composer. Use `/clear` to clear the view, `/new` to start a fresh conversation, or `/compact` to condense older messages. TurnQ also compacts history automatically when it needs room for a reply. [Chat commands and image paste](docs/usage.md#interactive-commands) · [Compaction plugin contract](docs/protocol.md#conversation-compaction)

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
