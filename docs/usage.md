# Use TurnQ

Run `turnq` in a terminal to start chat. On first launch, setup offers local and cloud connections and an offline demo. See the [setup guide](setup.md) for provider and authentication options.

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
| `/status` | Show the profile, model, destination, adapter, estimated context use and message count. |
| `/statusline [on\|off\|FIELD [on\|off\|toggle]]` | Choose the footer mode or configure a field. Fields are `model`, `provider`, `adapter`, `context`, and `duration`. |
| `/model [MODEL]` | Choose a model from profiles at the current destination. |
| `/provider [PROFILE [new]]` | Open the grouped provider picker or switch to a named profile. Add `new` to start with empty history. |
| `/provider add local` or `/provider add cloud` | Open setup for the selected group and return to the conversation. |
| `/adapter [NAME [SCALE]\|off\|auto]` | Pin a registered LoRA adapter, pin the base weights, or resume automatic routing on a profile that configures it. |
| `/tools` | Show tools available for model calls. |
| `/mcp` | List configured MCP servers and allowed tools. |
| `/skills` | List the skills configured for the current profile. |
| `/skill NAME PROMPT` | Run one turn with a selected skill. |
| `/reasoning` or Ctrl+R | Expand or collapse provider reasoning for a response. Choose a response when several contain reasoning. |
| `/exit` | End the session and close the managed engine. |

Type `/` or press Ctrl+P to open the command palette. Use the arrow keys to navigate, Tab to complete commands and aliases, Enter to confirm, and Esc to dismiss. In the composer, Enter sends the message, Alt+Enter inserts a newline, and the up arrow recalls recent prompts. Use Page Up and Page Down to scroll the transcript. Ctrl+D exits from an empty composer.

Use Ctrl+C during generation to cancel the active turn and return to the prompt. TurnQ leaves incomplete turns out of conversation history. Ctrl+C closes a remote stream on the client. The remote service controls its own cancellation and billing behavior.

Set `NO_COLOR` for a monochrome terminal view. Set `TURNQ_PLAIN=1` for the linear interface. TurnQ also uses the linear interface with piped input or output, or when `TERM=dumb`.

### Context and turn time

The header shows the model, provider, and context meter, for example `qwen3 · llama.cpp | |||||||||| 20%`. Each of the ten bars represents one tenth of the profile's `context_tokens`. Orange shows estimated use, rounded to the nearest bar. The remaining bars are muted. The percentage uses a UTF-8 byte-based count, which can differ from the provider's tokenizer. The meter starts at zero in an empty conversation. In monochrome terminals, read the percentage for the fill level. `/status` gives the estimated token count and the configured capacity.

Before a request, TurnQ reserves `max_output_tokens` for generation and can drop the oldest complete turns to fit the input budget. Configure both settings for the model and backend you use.

A completed response shows the elapsed wall time at the right edge of its assistant heading. The time covers the turn, including any tool calls and subsequent model requests. Cancelled or failed responses have no completion time.

The single footer row starts with composer keybindings. Open `/statusline` to select keybindings or the statusline and edit its fields. `/statusline on` displays the selected fields, which initially include the model and adapter. `/statusline off` restores keybindings and keeps your field choices. Enabling a field, for example with `/statusline duration on`, also displays the statusline. A field name alone toggles that field. Removing the last selected field restores keybindings.

TurnQ saves the footer mode and fields in the top-level `[statusline]` table of the active configuration file. An older table with saved fields retains its statusline when at least one field is selected. Set `enabled = false` to start with keybindings. The header and per-response completion time remain visible in either mode.

### Provider reasoning

When a provider reports reasoning activity, the terminal shows **Thinking**. Reasoning text or summaries, when supplied, start collapsed. Use `/reasoning` or Ctrl+R to view or hide them for a particular response. Some providers report activity without readable reasoning. See [native API settings](native-apis.md), the [CLI provider guide](cloud-cli.md), and the [reasoning event reference](protocol.md#reasoning-events).

## LoRA

Register each compatible adapter under `[adapters.ALIAS]` with its `file` and the base model alias in `base`. Add the alias to `adapters` in the managed profile. If you have published or otherwise trusted hashes, set `sha256` for the file and `base_sha256` for the exact base weights. TurnQ checks provided hashes and the engine checks the loaded GGUF artifacts. Register adapters built for the same base weights and revision.

Use `/adapter frontend 0.8` in a session, then send a new prompt. `/adapter off` pins the base weights. `/adapter auto` releases the manual pin on a profile with [automatic routing](lora.md). The adapter scale defaults to `1` and accepts finite values from `0` to `2`. Select an adapter for one scripted turn with `--adapter frontend --scale 0.8`. TurnQ disables prompt-cache reuse for managed requests to keep generations isolated when an adapter or its scale changes.

## Remote profiles and history

For an OpenAI-compatible provider, configure `base_url` ending in the service's API prefix, typically `/v1`, and set `model` to the exact deployment ID. If authentication is required, set `api_key_env` to the name of an environment variable that contains the key. Remote endpoints use HTTPS. HTTP is accepted for loopback testing. TurnQ never switches to a remote profile automatically.

The `/provider` picker groups configured profiles under **Local**, **Cloud** and, when present, **Other**. Choose **Add local provider…** or **Add cloud provider…** to open setup from the session. Exiting setup returns to your conversation. The cloud group offers Codex CLI, Claude Code, OpenAI and Claude API keys, and a custom OpenAI-compatible endpoint. See the [provider setup guide](setup.md).

When switching to a new remote destination, TurnQ displays the profile and destination. Choose **New session** for empty history, **Carry** to send up to the displayed number of history messages with the next request, or **Cancel** to keep the current profile. In the linear terminal, enter `new`, `carry` or `cancel`. HTTP profiles of the same provider kind share a destination when their base URL and API-key variable match. A non-interactive switch to a new remote destination requires `/provider PROFILE new`. Use an explicit `--profile NAME` when sending stdin to a remote profile or starting that profile with piped input. TurnQ keeps conversation history in memory for the session.

For ChatGPT or Claude subscription authentication through the official executables, see the [Codex CLI and Claude Code provider guide](cloud-cli.md).

## Scripted turns

```sh
turnq run --profile local "Explain this code"
turnq run --profile local --jsonl - < prompt.txt
```

Plain output contains the streamed answer text. Errors go to stderr. With `--jsonl`, stdout contains one event per line. A turn starts at sequence `0` with `turn.started` and ends with `turn.completed`, `turn.cancelled`, or `turn.failed`. Read `text.delta` for answer chunks and the optional `reasoning.*` events for separate provider reasoning. `tool.started` and `tool.completed` record model-requested tool activity. `turn.failed` includes a `code` and `message`. When requested with `include_usage = true` and returned by the provider, `turn.completed` includes a `usage` object. See the [event format](protocol.md#turn-event-format) for examples.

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

A slash action can return a context rail or a modal. Wide terminals show the rail beside the conversation. Press Ctrl+F to focus it and Esc to return to the composer. Press Esc again from the composer to close the rail when the command palette is closed. Narrow terminals show the rail in an overlay. Esc closes it and Ctrl+F reopens it. Use the arrow keys or Page Up and Page Down to scroll a focused rail, overlay or modal. Esc closes a modal and restores the composer draft. Linear sessions print the same panel content as text.
