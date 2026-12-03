<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
    <img src="assets/turnq-on-light.svg" alt="TurnQ" width="272">
  </picture>

  <p>TurnQ connects local and cloud language models from one terminal, using provider CLIs, APIs, OpenAI-compatible endpoints, or executable provider plugins. Profiles can match a compatible LoRA to each turn automatically. Use the slash command palette to change models or providers and override the adapter. The same profiles work in scripts, with JSON Lines for structured output.</p>

  <p>
    <a href="https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml">
      <img src="https://github.com/MoxxyLabs/TurnQ/actions/workflows/ci.yml/badge.svg?branch=main" alt="Public checks">
    </a>
  </p>
</div>

## See it in action

![A chart is pasted as Image #1, then /compact reduces estimated context from 1777 to 223 tokens](docs/media/turnq-conversation.gif)

A user pastes a chart into a question, then runs `/compact`. The footer shows the Git branch and estimated context use dropping from 1777 to 223 tokens. This recording uses the running terminal app and a local test endpoint that receives the PNG and returns a scripted answer. To try these controls, build this checkout. [Build from source](#build-and-contribute) · [Chat commands](docs/usage.md#interactive-commands)

For a walkthrough of first-run setup and local inference, the alpha.4 recording shows the Local and Cloud setup groups followed by a conversation with Qwen3 0.6B running on CPU. [Watch the setup and local chat recording](docs/media/turnq-demo.gif) · [Local connections](docs/media/turnq-local.png) · [Cloud connections](docs/media/turnq-cloud.png) · [Setup review](docs/media/turnq-review.png)

## Install

**Homebrew (macOS and Linux)**

```sh
brew install moxxylabs/tap/turnq
```

To install the latest `main` build (including `turnq eval` and `turnq foundry` before the next tagged release):

```sh
brew install --HEAD moxxylabs/tap/turnq
```

**Shell installer (macOS and Linux)**

The commands below install a published prerelease and verify each archive against `SHA256SUMS`.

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

Launch `turnq` in a terminal to start setup on the first run, or run `turnq setup` to set up a profile explicitly. Choose **KERN** to install and configure `KERN-27B` or `KERN-14B` locally with one guided flow (or run `turnq install kern@27B` directly from the shell). Local setup also supports custom GGUF models with `llama-server`, running local endpoints, and an Offline demo. Cloud setup offers official provider CLIs, APIs, and custom OpenAI-compatible endpoints. [Setup guide](docs/setup.md) · [Local KERN workflow & verification](docs/kern-verify.md) · [Official cloud CLIs](docs/cloud-cli.md) · [Native APIs](docs/native-apis.md)

```sh
turnq
```

Send with Enter and insert a newline with Alt+Enter. Type `/` or press Ctrl+P to open commands. Move with the arrow keys, use Tab to complete a command, and press Esc to close the palette. Use `/provider` to switch profiles, `/adapter` to choose a registered LoRA, and Ctrl+C to cancel a generation. Managed llama.cpp profiles keep their engine running across turns. [Usage guide](docs/usage.md)

### During a conversation

| To | In TurnQ |
| --- | --- |
| Start fresh or clear the screen | `/new` starts an empty conversation on the same profile. `/clear` clears the view and keeps the model's history. |
| Plan work and track progress | Use `/mode plan PROMPT` to investigate and outline the work. Review `/tasks`, then use `/mode build` to proceed. Enter `/mode` to see the active mode and available choices. [Modes and checklist commands](docs/tasklist.md) |
| Limit a session to approved resources | Select a policy on the profile and enter `/mode managed`. Its grants also apply to delegated workers. [Managed policies](docs/managed.md) |
| Answer a question or enter a credential | In Plan or Build mode the model can ask for clarification. Use the separate masked vault field to supply a credential for the active profile. [Interactive input and vault](docs/interactive-input.md) |
| Return to a conversation later | Save with `/save review`. From the same directory, run `turnq resume review` to continue. Use `turnq resume` at the shell or `/resume` in chat to search saves by name and see when each was last saved. |
| Edit a failed question | After a failed or cancelled turn, press ↑ in an empty composer to recall your question and its images. To retry on another model, switch profiles before recalling the question. Press Enter to submit your edit. |
| Free up context | `/compact` condenses older turns. TurnQ also runs the bundled offline compactor when the estimated input would leave too little room for the reply. An automatic compaction reports the estimated token counts before and after and whether any images need to be attached again. A profile can select a replacement plugin. |
| Ask about a screenshot | Paste an image at the cursor with Ctrl+V in the full-screen chat. Type around its `[Image#1]` marker or delete the marker to remove the attachment. Cmd+V also works in macOS terminals that forward the paste. Use a vision-capable model. |
| Open a link or image in a reply | Use your terminal’s open-link gesture on a web link or local image path. In terminals with OSC 8 support this is often Cmd+click or Ctrl+click. |
| Customize the footer | Try `/statusline set Branch {branch}`. On a tool-capable profile with `tools = true`, ask “Show my branch and pull request number in the footer.” The setting persists across restarts. PR lookup uses the GitHub CLI. |
| Check token usage | The header estimates context use. Extensions can show live host values, including provider-reported token counts when available. Ctrl+F focuses an open extension rail. |

![TurnQ switches from Plan to Build and updates a two-item checklist while drafting a release note.](docs/media/turnq-workflows.gif)

The recording follows a release note from planning through drafting. Active tasks appear on the right in a wide terminal. The checklist closes when the work is done, and its completion summary stays in the conversation. A scripted local provider supplies the checklist updates and final text. [Plan and checklist commands](docs/tasklist.md)

The screenshots show a running TurnQ session with a scripted local provider. The Prompt Style extension displays the same context estimate as the header. [Command palette](docs/media/turnq-palette.png) · [Footer settings](docs/media/turnq-statusline.png) · [Live extension rail](docs/media/turnq-thinking.png)

[Image paste and keyboard shortcuts](docs/usage.md#paste-an-image) · [Statusline configuration](docs/usage.md#configure-the-statusline) · [Extension fields](docs/extensions.md#action-presentations) · [Compaction plugin contract](docs/protocol.md#conversation-compaction)

Managed profiles can select a compatible LoRA per turn using prompt rules, workspace file patterns (`files = ["next.config.*"]`), a default, or an optional model decision, and support adapter-aware KV prefix caching, quantized KV (`kv_cache_type = "q8_0"`), lossless speculative decoding (`spec_type = "ngram-simple"`), built-in workspace coding tools, and deterministic best-of-`k` patch verification (`turnq verify`). [Automatic LoRA routing](docs/lora.md) · [Local KERN workflow & verification](docs/kern-verify.md) · [Live rule-based routing example](docs/media/turnq-lora.png)

## Script turns and extend providers

```sh
turnq run 'Explain this code'
turnq run --jsonl - < prompt.txt
```

For an explicit selection, add `--profile NAME`. TurnQ can use configured OpenAI-compatible endpoints and executable provider plugins. Profiles can expose approved tools from executable plugins and local MCP servers to models with tool-calling support. Prompt skills add reusable instructions to a turn. [Extensions](docs/extensions.md) · [MCP tools](docs/mcp.md) · [Prompt skills](docs/skills.md) · [Provider plugins](docs/provider-plugins.md)

Enable subagents to ask the main model to delegate research and synthesize the workers’ results. When you leave the choice open, the model can check capacity and reuse matching work already underway. [Subagent configuration and commands](docs/subagents.md)

Try the read-only Echo tool from a source checkout with Python 3.11 or newer.

```sh
turnq tool call --plugin examples/echo/turnq-plugin.toml echo '{"text":"Hello"}'
```

## Evaluation & On-Demand LoRA Foundry

TurnQ includes a zero-Python benchmark evaluator (`turnq eval`) and a thin Rust orchestrator (`turnq foundry`) for an isolated, on-demand LoRA training plugin (`plugins/kern-foundry`, supporting Apple Silicon `mlx-lm` and CUDA `cuda-trl`) plus first-class `SGLang` / `SGLang-MLX` backend registration.

No system Python is required: `turnq foundry install --bootstrap-python` (and `turnq foundry train`) automatically installs standalone `uv` if missing and runs `uv run --python 3.12`, which downloads and isolates a managed Python 3.12 runtime automatically.

```sh
# 1. Register SGLang-MLX (RadixAttention shared-prefix KV cache) or MLX backend
turnq foundry register-backend --backend sglang-mlx --profile kern-sglang-mlx

# 2. Run a paired benchmark suite (Wilson 95% CI, McNemar p-value) and export passing traces
turnq eval --suite tasks.jsonl --k 4 --out eval_base.json --export-traces traces.jsonl

# 3. Install the isolated training plugin (auto-provisions uv + Python 3.12 if absent) and train LoRA r=32
turnq foundry install --from-dir plugins/kern-foundry --bootstrap-python
turnq foundry init --dir .turnq/foundry/run-01 --backend mlx-lm --model Qwen/Qwen3.8-27B --rank 32
turnq foundry train --recipe .turnq/foundry/run-01/foundry.yaml --traces traces.jsonl --out .turnq/foundry/run-01/out

# 4. Enforce mandatory SHA-256 + non-regression eval gate before activating hot-swap routing
turnq foundry promote --run-dir .turnq/foundry/run-01/out --eval-report eval_cand.json --baseline eval_base.json --min-net 1 --no-regressions --adapter-name mod-custom --workspace-file "next.config.*"
```

## Build and contribute

```sh
cargo build --release --locked
./target/release/turnq
```

Build with Rust 1.85 or newer from the TurnQ checkout. On Windows the executable is `target\release\turnq.exe`. The public build and tests run independently of the private `toolkit/` submodule. With repository access, use `git submodule update --init toolkit` to check out its pinned revision. [MoxxyLabs/turnq-toolkit](https://github.com/MoxxyLabs/turnq-toolkit) · [Contributing](CONTRIBUTING.md) · [Releases](https://github.com/MoxxyLabs/TurnQ/releases) · [MIT license](LICENSE)
