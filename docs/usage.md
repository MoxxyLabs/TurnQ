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
| `/mode` | Show the active mode and the available choices. |
| `/mode plan [PROMPT]`, `/mode build [PROMPT]` | Choose Plan or Build mode and optionally submit a prompt. [Modes and tool access](tasklist.md) |
| `/mode managed [PROMPT]` | Apply the active profile’s capability policy and optionally submit a prompt. [Managed policy configuration](managed.md) |
| `/tasks [ACTION]` | Show the checklist and summary, or update individual tasks. [Checklist commands](tasklist.md#work-with-the-checklist) |
| `/vault set NAME`, `/vault list`, `/vault forget NAME` | Enter, inspect or remove a private credential in the active profile’s scope. [Clarifying questions and private credentials](interactive-input.md) |
| `/new` | Start an empty conversation on the current profile. The model stays loaded. The terminal clears the transcript, panels and recalled prompts. |
| `/save [NAME]` | Save the current conversation in this working directory. The default name is `latest`. |
| `/resume [NAME]` | Open the named local save, or search this directory’s saved conversations by name. |
| `/clear` | Clear the transcript view and panels. The model retains conversation history for follow-up questions. In a pipe or dumb terminal, the command prints a separator notice. |
| `/compact` | Compress earlier turns into a summary for the model. The transcript stays visible. |
| `/status` | Show the profile, model, destination, adapter, estimated context use and message count. |
| `/statusline [on\|off\|FIELD [on\|off\|toggle]]` | Choose the footer mode or configure a field. Fields are `model`, `provider`, `adapter`, `context`, and `duration`. |
| `/statusline add TEMPLATE`, `remove TEMPLATE`, or `set TEMPLATE` | Append a custom segment, remove a matching one, or replace the line. |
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

### Recall a failed message

After a generation error or cancellation, press ↑ in an empty composer to recall the failed message. In the full-screen chat this brings back the original text, any `/skill` invocation and the attached images. Edit the text or remove an image, then press Enter to submit. ↑ also recalls the failed input at an empty prompt in an interactive linear terminal. With piped input, supply a replacement message or use `/send` to resubmit the failed input.

Each submission starts a new turn. If a tool started before the error, TurnQ tells you because another submission can repeat its actions. You can switch profiles before recalling the draft. A successful turn, `/new` or resuming a saved conversation clears the recovery copy from memory.

### Save and resume a conversation

Use `/save review` in chat. Later, from the same directory, run `turnq resume review` at the shell or enter `/resume review` in an open chat. TurnQ restores the saved profile, visible transcript and retained model context, including images still in that context. Older visible messages survive context compaction. If you cleared the display before saving, the restored display also starts at that point.

To find a save, use `turnq resume` or `/resume` without a name. The picker shows names and UTC save times, newest first. Type part of a name to filter the list. Use ↑ and ↓ to choose a match, Enter to open it, Ctrl+U to clear the filter and Esc to cancel.

In an interactive linear terminal, type part of a name and press Enter to filter. Enter a row number to open that match, or press Enter on an empty line to open the first match. Use `/find 12` to search names containing digits, `/all` to reset the filter, or `/cancel` to leave the picker. With piped input, an unnamed resume opens a sole save or lists the dated choices when several exist. Use a name in scripts to select a specific save.

`/save` uses the name `latest`. Reusing a name updates that snapshot and its timestamp. Names support up to 64 ASCII letters, digits, underscores or hyphens. A terminal asks before replacing an active conversation. When the saved remote profile points to a different destination or model, review the destination and confirm sending the saved history on the next turn. Piped input cannot confirm this transfer. When restoring the same saved remote destination from a pipe, start with `--profile NAME` for that destination.

Snapshots are local JSON files, including the saved conversation content. TurnQ groups them by working directory in the user's state directory. On Linux and macOS this defaults to `~/.local/state/turnq/sessions` and follows `XDG_STATE_HOME`. On Windows TurnQ uses the local application data directory. Each saved session requires its original profile name in the active configuration.

### Paste an image

Copy an image, put the cursor where it belongs in the message, and press Ctrl+V in the full-screen composer. Cmd+V also works when the terminal forwards that shortcut or pastes an absolute image path. If your macOS terminal consumes Cmd+V without sending input for an image, use Ctrl+V or bind Cmd+V to send Ctrl+V (hex `16`). On Linux, native clipboard reads use `wl-paste` on Wayland or `xclip` on X11. Over SSH, the clipboard helper runs on the TurnQ host.

Each paste inserts a marker such as `[Image#1]` at the cursor. To compare two screenshots, paste them where the markers appear in `Compare [Image#1] with [Image#2]`. A marker typed by hand is ordinary text. Use Backspace or Delete next to an attachment marker to remove its image. Each draft can contain four images of up to 5 MiB each. You can also paste a single absolute path to an existing PNG, JPEG, GIF, or WebP file. Image attachments go to the active model when you send the message. A text-only profile reports an error in the conversation.

### Open a link or image in a reply

TurnQ makes HTTP and HTTPS links and local image paths in terminal replies clickable, including Markdown links and images. Use your terminal’s open-link gesture (often Cmd+click on macOS or Ctrl+click on Linux and Windows). Relative image paths resolve from TurnQ’s working directory. Opening links requires a terminal with OSC 8 hyperlink support. The text and destination remain visible for copying.

### Context and turn time

The header shows the model, provider, and context meter, for example `qwen3 · llama.cpp | |||||||||| 20%`. Each of the ten bars represents one tenth of the profile's `context_tokens`. Orange shows estimated use, rounded to the nearest bar. The remaining bars are muted. The percentage uses a UTF-8 byte-based count, which can differ from the provider's tokenizer. The meter starts at zero in an empty conversation. In monochrome terminals, read the percentage for the fill level. `/status` gives the estimated token count and the configured capacity.

Before each model request, TurnQ reserves `max_output_tokens` for generation. When history exceeds the estimated input budget, TurnQ asks the profile’s compaction plugin to compress older complete turns, keeping recent turns verbatim when space permits. The default plugin is `turnq/compact`. The bundled plugin makes local text excerpts without calling a model. After a successful turn, a notice shows the estimated history size before and after automatic compaction. If compaction removed earlier image attachments from model context, the notice lists how many. Attach the image again to ask about its pixels. The linear chat writes the notice to stderr. Use `/compact` to free space earlier. A failed compaction preserves history and displays an error. If the current prompt, instructions and tools alone exceed the budget, shorten the input or adjust the profile's context and output limits. [Compaction plugin configuration and protocol](protocol.md#conversation-compaction)

A completed response shows the elapsed wall time at the right edge of its assistant heading. The time covers the turn, including any tool calls and subsequent model requests. Cancelled or failed responses have no completion time.

### Configure the statusline

The single footer row starts with composer keybindings. Open `/statusline` to select keybindings or the statusline and edit its fields. `/statusline on` displays the selected fields, which initially include the model and adapter. `/statusline off` restores keybindings and keeps your field choices. Enabling a field, for example with `/statusline duration on`, also displays the statusline. A field name alone toggles that field. Removing the last selected field restores keybindings.

Build an ordered custom line with `/statusline set Branch {branch}`, then `/statusline add PR #{pr}`. Use `/statusline remove PR #{pr}` to remove that segment. Opening `/statusline` also lets you add and remove segments. On chat profiles with `tools = true` and a tool-capable model, ask “Add my Git branch and pull request number to my statusline”. The model can call the built-in `configure_statusline` tool. Changes take effect in the current chat and persist across restarts.

Each segment is a single line of text with optional variables. Use `{model}`, `{provider}`, `{adapter}`, `{context.used}`, `{context.limit}`, `{context.percent}`, `{usage.input}`, `{usage.output}`, `{usage.total}`, `{duration}`, `{directory}`, `{branch}`, and `{pr}`. `{context.used}` estimates input tokens and `{context.percent}` expresses that estimate as a whole percentage of the profile’s `{context.limit}`. Add a literal percent sign to a template such as `Context {context.percent}%`. The usage fields use counts from the provider. `{duration}` shows the elapsed time for the last completed turn. Use `{rail.LABEL}` for a field published by the current extension rail, for example `Build {rail.Build status}`. Missing values display as `—`. Git fields refer to the current working directory. When displayed, they refresh in the background about every 30 seconds. Branch lookup uses Git. PR lookup also requires a configured GitHub CLI (`gh pr view`) and a PR for the current branch.

Custom segments are saved as ordered strings, for example `segments = ["Branch {branch}", "PR #{pr}"]`. The built-in fields appear first when enabled. The `set` operation replaces them with the supplied segments. The model tool accepts `{"operation":"add","segments":["PR #{pr}"]}` and supports `set` and `remove` with the same argument shape.

TurnQ saves the footer mode and fields in the top-level `[statusline]` table of the active configuration file. An older table with saved fields retains its statusline when at least one field is selected. Set `enabled = false` to start with keybindings. The header and per-response completion time remain visible in either mode.

### Provider reasoning

When a provider reports reasoning activity, the terminal shows **Thinking**. Reasoning text or summaries, when supplied, start collapsed. Use `/reasoning` or Ctrl+R to view or hide them for a particular response. Some providers report activity without readable reasoning. See [native API settings](native-apis.md), the [CLI provider guide](cloud-cli.md), and the [reasoning event reference](protocol.md#reasoning-events).

## LoRA

Register each compatible adapter under `[adapters.ALIAS]` with its `file` and the base model alias in `base`. Add the alias to `adapters` in the managed profile. If you have published or otherwise trusted hashes, set `sha256` for the file and `base_sha256` for the exact base weights. TurnQ checks provided hashes and the engine checks the loaded GGUF artifacts. Register adapters built for the same base weights and revision.

Use `/adapter frontend 0.8` in a session, then send a new prompt. `/adapter off` pins the base weights. `/adapter auto` releases the manual pin on a profile with [automatic routing](lora.md). The adapter scale defaults to `1` and accepts finite values from `0` to `2`. Select an adapter for one scripted turn with `--adapter frontend --scale 0.8`. TurnQ disables prompt-cache reuse for managed requests to keep generations isolated when an adapter or its scale changes.

## Remote profiles and history

For an OpenAI-compatible provider, configure `base_url` ending in the service's API prefix, typically `/v1`, and set `model` to the exact deployment ID. If authentication is required, set `api_key_env` to the name of an environment variable that contains the key. Remote endpoints use HTTPS. HTTP is accepted for loopback testing. TurnQ never switches to a remote profile automatically.

The `/provider` picker groups configured profiles under **Local**, **Cloud** and, when present, **Other**. Choose **Add local provider…** or **Add cloud provider…** to open setup from the session. Exiting setup returns to your conversation. The cloud group offers Codex CLI, Claude Code, OpenAI and Claude API keys, and a custom OpenAI-compatible endpoint. See the [provider setup guide](setup.md).

When switching to a new remote destination, TurnQ displays the profile and destination. Choose **New session** for empty history, **Carry** to send up to the displayed number of history messages with the next request, or **Cancel** to keep the current profile. In the linear terminal, enter `new`, `carry` or `cancel`. HTTP profiles of the same provider kind share a destination when their base URL and API-key variable match. A non-interactive switch to a new remote destination requires `/provider PROFILE new`. Use an explicit `--profile NAME` when sending stdin to a remote profile or starting that profile with piped input. TurnQ keeps conversation history in memory until you explicitly save a local snapshot with `/save`.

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

## Failed turns

An interactive session prints the failure beside the conversation and stays open for the next command. In JSONL mode, a failed turn ends with a `turn.failed` record carrying a stable `code` and a short `message`. `insufficient_credits` means the provider reported exhausted credit or billing quota. Check billing or switch profiles. For `rate_limited`, wait for the quota window to reset. A provider-supplied retry delay appears when available. `endpoint_or_model`, `auth` and `provider_configuration` identify settings to check on the active profile. Unrecognized provider rejections show a generic diagnostic and the HTTP status when available.
