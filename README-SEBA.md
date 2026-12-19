# TurnQ-Seba

TurnQ-Seba is a local and LAN-oriented fork of [TurnQ](https://github.com/MoxxyLabs/TurnQ). It connects the TurnQ chat and coding terminal to OpenAI-compatible servers you run locally or on your private network, or to a GGUF model managed by `llama-server`.

This fork does not require a MoxxyLabs account or model registry. Foundry indexing and Doc Packs remain local and work offline. For upstream TurnQ documentation, see [README.md](README.md); this file describes the Seba fork's differences and setup.

## What changed in this fork

- Local and private-LAN endpoints are allowed by default, including `.local` hostnames.
- Remote endpoints require an explicit `allow_remote = true` profile setting and HTTPS.
- MoxxyLabs registry commands and the KERN setup/login flow have been removed.
- Foundry index and Doc Pack features remain available locally.

## Build

From the repository root, with Rust installed:

```sh
cargo build --release --locked
./target/release/turnq --help
```

Linux builds include native desktop-control support. On Debian or Ubuntu, check and install the required development libraries with:

```sh
./scripts/install-linux-computer-control-deps.sh
```

The script reports missing packages and asks before using `sudo`. Wayland may also request screen-capture and input access through the desktop portal at runtime.

## Configure a local or LAN model

Run the guided setup:

```sh
turnq setup
```

Or copy the sample configuration and edit it:

```sh
mkdir -p ~/.config/turnq
cp examples/config.toml ~/.config/turnq/config.toml
```

The sample's default profile is for LM Studio at `http://127.0.0.1:1234/v1`. In WSL2, this address works with mirrored networking when LM Studio is running on Windows. Set `model` to an ID served by your LM Studio instance.

The same configuration file includes commented examples for:

- A Mac on the LAN running `llama-server` at a `.local` hostname.
- A locally managed `llama-server` with a GGUF model and optional LoRA adapter.
- A remote HTTPS endpoint, enabled explicitly with `allow_remote = true`.

For example, a remote profile looks like this:

```toml
[profiles.remote]
provider = "openai-compatible"
base_url = "https://api.example.com/v1"
api_key_env = "REMOTE_API_KEY"
allow_remote = true
model = "model-name"
```

Without `allow_remote`, TurnQ accepts loopback, private LAN, link-local, ULA, and `.local` endpoints. Non-LAN HTTP endpoints are rejected. Tailscale addresses are not specially allowed by default.

Check the selected profile and server connection with:

```sh
turnq doctor
turnq models list
```

Use `--config FILE` or `TURNQ_CONFIG` to select a configuration file elsewhere, and `--profile NAME` or `TURNQ_PROFILE` to select a profile.

## Use

Start the interactive chat:

```sh
turnq
```

Or send a single prompt:

```sh
turnq run 'Explain this code'
```

When `coding_tools = true` is enabled for a profile, TurnQ can use its coding tools in the current working directory. Tool access may require approval; `--yolo` automatically approves tool and app access.

Useful commands:

```sh
turnq foundry status
turnq foundry packs
turnq foundry index .
turnq foundry search 'query'
turnq pack list
turnq engine status
turnq engine stop
```

`turnq mcp login NAME` is still available for OAuth sign-in to a configured MCP server; it is unrelated to the removed MoxxyLabs account login.
