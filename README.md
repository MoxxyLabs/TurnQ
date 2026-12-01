<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
  <img src="assets/turnq-on-light.svg" alt="TurnQ" width="255">
</picture>

# TurnQ

TurnQ is a command-line harness for language models on your machine. Run interactive or scripted prompts with llama.cpp, apply compatible GGUF LoRA adapters, and call executable tool plugins. TurnQ can stream JSON Lines for automation and connect to configured OpenAI-compatible providers.

[![Public checks](https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml)

## Local session

![Terminal recording of TurnQ selecting a LoRA adapter and streaming a response from a local model](docs/media/turnq-demo.gif)

In this CPU-only session, TurnQ selects the Shakespeare LoRA adapter, streams a response from the Stories15M_MOE GGUF model through llama.cpp, and switches back to the base model. [View the static screenshot](docs/media/turnq-terminal.png).

## Install

The first release is a prerelease. Pin `v0.1.0-alpha.1` to install it. The installers verify archive checksums from [GitHub Releases](https://github.com/MoxxyLabs/TurnQ/releases) before installing the CLI.

**macOS and Linux**

```sh
curl -q --proto '=https' --proto-redir '=https' -fL -o install.sh https://raw.githubusercontent.com/MoxxyLabs/TurnQ/v0.1.0-alpha.1/install.sh
sh install.sh --version v0.1.0-alpha.1
```

**Windows PowerShell**

```powershell
curl.exe -q --proto '=https' --proto-redir '=https' -fL -o install.ps1 https://raw.githubusercontent.com/MoxxyLabs/TurnQ/v0.1.0-alpha.1/install.ps1
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\install.ps1 -Version v0.1.0-alpha.1
```

For the stable channel, run `sh install.sh` or `powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\install.ps1` once a stable release is available. See the [installation guide](docs/install.md) for platform support and configurable install paths.

## Quick start

Run these commands after adding the install directory to your `PATH`. The defaults are `~/.local/bin` on macOS and Linux and `%LOCALAPPDATA%\TurnQ\bin` on Windows.

```sh
turnq --version
turnq --help
```

For a local session, put `llama-server` on your `PATH` and save [the example configuration](examples/config.toml) as `config.toml` beside your GGUF model. Set `file` to the model filename, then try a question and start an interactive session.

```sh
turnq --config ./config.toml run --profile local "Hello"
turnq --config ./config.toml --profile local
```

In a session, use `/help` for commands, `/model` for model choices, and `/exit` to leave. Tab completes a slash command or inserts a highlighted suggestion, including recent prompts. Select menu items with the arrow keys and Enter, or return to the prompt with Esc. See the [usage guide](docs/usage.md) for provider configuration, scripted turns, and session controls.

## Tool plugins

From a source checkout on macOS or Linux with Python 3.11 or newer, try the [echo plugin](examples/echo/) directly.

```sh
turnq tool call --plugin examples/echo/turnq-plugin.toml echo '{"text":"Hello"}'
```

See the [protocol reference](docs/protocol.md) for executable plugins and JSON Lines events.

## Build and run

Build from the repository root with Rust 1.85 or newer.

```sh
cargo build --release --locked
./target/release/turnq --version
```

On Windows the executable is `target\release\turnq.exe`.

## Releases

GitHub Releases provides `.tar.gz` archives for Linux and macOS on x86-64 and ARM64, and a `.zip` for Windows on x86-64. Each archive contains one executable at its root. `SHA256SUMS` lists a SHA-256 checksum for every archive. Use the GitHub CLI to read the release notes and download all assets for a specific tag.

```sh
gh release view v0.1.0-alpha.1 --repo MoxxyLabs/TurnQ
gh release download v0.1.0-alpha.1 --repo MoxxyLabs/TurnQ --dir turnq-release
```

Maintainers can publish by pushing a `v<version>` tag on a commit from `main`, changing [the release selector](.github/release-version) on `main`, or running **CLI release** on `main` with repository write access. The tag must match the Cargo workspace version. With manual dispatch, `tag` defaults to the current Cargo version. An explicit existing tag selects that tagged commit for a retry. The workflow publishes a draft after it verifies all five assets. SemVer prereleases stay outside the latest stable channel.

## Project

See [contributing](CONTRIBUTING.md) and the [MIT license](LICENSE).
