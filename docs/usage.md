# Use TurnQ

## First local session

1. Install TurnQ and put `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12870) on your `PATH`. TurnQ's managed backend was exercised with build `b12870`.
2. Save [the example configuration](../examples/config.toml) as `config.toml` beside your GGUF model. Set `file` to the actual model filename. TurnQ resolves relative files against the configuration directory.
3. Try a question, then start a session.

   ```sh
   turnq --config ./config.toml run --profile local "Hello"
   turnq --config ./config.toml --profile local
   ```

TurnQ starts the configured engine on loopback at the first prompt and closes it when the session ends. The model stays loaded across turns. You can also use an existing local server. Start it with `llama-server -m /path/to/model.gguf --alias local-model --host 127.0.0.1 --port 8080`, then enable the `loopback` profile from the example. Supply the server's model ID as `model`. Managed mode is required for LoRA.

The default configuration path is `$XDG_CONFIG_HOME/turnq/config.toml` or `~/.config/turnq/config.toml` on macOS and Linux, and `%APPDATA%\TurnQ\config.toml` on Windows. Use `--config FILE` or `TURNQ_CONFIG` to load a different file. TurnQ chooses the active profile using `--profile NAME`, `TURNQ_PROFILE`, then `default_profile`, in that order. A bare engine name is resolved on `PATH`. Use an absolute path or a path beginning with `./` for an engine file.

## Interactive commands

| Command | Action |
| --- | --- |
| `/help` | Show session commands. |
| `/status` | Show the profile, model, source, adapter, context setting and message count. |
| `/model [MODEL]` | Choose a model from profiles at the current destination. |
| `/provider [PROFILE]` | Choose a profile. Use `/provider PROFILE new` to switch and start with empty history. |
| `/adapter [NAME [SCALE]\|off]` | Choose a registered LoRA adapter or switch to base weights. |
| `/tools` | Show tools available for model calls. |
| `/skills` | List the skills configured for the current profile. |
| `/skill NAME PROMPT` | Run one turn with a selected skill. |
| `/exit` | End the session and close the managed engine. |

Use the arrow keys to navigate a picker, Enter to confirm and Escape to close it. At the prompt, Tab completes commands and aliases. Use Ctrl+C during generation to cancel the active turn and return to the prompt. TurnQ drops incomplete turns from conversation history. The context estimate uses UTF-8 bytes and reserves `max_output_tokens` for generation. When history exceeds the estimate, TurnQ drops the oldest complete turns before its next request. Configure `context_tokens` to fit the model and backend. Ctrl+C closes a remote stream on the client. The remote service controls its own cancellation and billing behavior.

## LoRA

Register each compatible adapter under `[adapters.ALIAS]` with its `file` and the base model alias in `base`. Add the alias to `adapters` in the managed profile. If you have published or otherwise trusted hashes, set `sha256` for the file and `base_sha256` for the exact base weights. TurnQ checks provided hashes and the engine checks the loaded GGUF artifacts. Register adapters built for the same base weights and revision.

Use `/adapter frontend 0.8` in a session, then send a new prompt. `/adapter off` returns to the base model. The adapter scale defaults to `1` and accepts finite values from `0` to `2`. Select an adapter for one scripted turn with `--adapter frontend --scale 0.8`. TurnQ disables prompt-cache reuse for managed requests to keep generations isolated when an adapter or its scale changes.

## Remote profiles and history

For an OpenAI-compatible provider, configure `base_url` ending in the service's API prefix, typically `/v1`, and set `model` to the exact deployment ID. If authentication is required, set `api_key_env` to the name of an environment variable that contains the key. Remote endpoints use HTTPS. HTTP is accepted for loopback testing. TurnQ never switches to a remote profile automatically.

When switching to a new remote destination from a session, TurnQ displays the profile and destination. Choose `new` for an empty session, `carry` to take the displayed conversation history to that destination with the next request, or `cancel` to keep the current profile. A non-interactive switch to a new remote destination requires `/provider PROFILE new`. A profile with the same base URL and key variable shares the destination. Use an explicit `--profile NAME` when sending stdin to a remote profile or starting that profile with piped input. TurnQ keeps conversation history in memory for the session.

## Scripted turns

```sh
turnq run --profile local "Explain this code"
turnq run --profile local --jsonl - < prompt.txt
```

Plain output contains the streamed response text. Errors go to stderr. With `--jsonl`, stdout contains one event per line. A turn starts at sequence `0` with `turn.started` and ends with `turn.completed`, `turn.cancelled`, or `turn.failed`. `text.delta` carries response chunks. `tool.started` and `tool.completed` record model-requested tool activity. `turn.failed` includes a `code` and `message`. When requested with `include_usage = true` and returned by the provider, `turn.completed` includes a `usage` object. See the [event format](protocol.md#turn-event-format) for an example.

| Exit status | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | Generation or plugin failure. |
| `2` | Command or configuration error. |
| `130` | User cancelled the turn. |

## Tool plugins

Run a trusted plugin directly with its manifest path.

```sh
turnq plugin list --plugin examples/echo/turnq-plugin.toml
turnq tool list --plugin examples/echo/turnq-plugin.toml
turnq tool call --plugin examples/echo/turnq-plugin.toml echo '{"text":"hello"}'
```

For model calls, use a profile whose model and chat template support tools. Set `tools = true` and add approved manifest paths with `plugins = ["/path/to/turnq-plugin.toml"]`. TurnQ offers tools declared as `read_only = true` and bounds a turn to four model responses and eight tool calls. Plugin processes run under your account. Only select packages you trust. See the [plugin protocol](protocol.md) and [Echo example](../examples/echo/).

## Provider plugins

Install a trusted provider plugin and point a profile at its manifest.

```toml
[profiles.external]
provider = "plugin"
manifest = "./my-provider/turnq-plugin.toml"
model = "provider-model-id"
```

Use `turnq run --profile external "Hello"` or choose the profile interactively. Provider plugins stream text and may supply usage. TurnQ treats a provider plugin as a remote destination for history consent because the process decides where its input goes. See the [provider plugin protocol](provider-plugins.md) for wire details.

## Skills and extensions

Add trusted `SKILL.md` files, skill directories or collections to a profile and use `/skill NAME PROMPT` or `turnq run --skill NAME PROMPT`. Tool-capable profiles can let the model load a configured skill on demand. See the [skills guide](skills.md).

Trusted process extensions can register additional slash actions or transform the current prompt when explicitly enabled in the profile. See the [extension guide](extensions.md).
