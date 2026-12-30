# Use TurnQ

Run `turnq` in a terminal to open the chat. The first run sets up a model. See the [setup guide](setup.md).

## The chat screen

The header shows the model, the engine and how full the context is, for example `◆ TurnQ  kern-qwen4 · strata` on the left and `context ━━┄┄┄┄┄┄┄┄ 20%` on the right. The meter turns from green to gold to red as the context fills. While the model loads or answers, the header says what is happening next to the meter. The footer shows the thinking setting, the speed of the last reply in tokens per second and the active LoRA adapter.

Your messages sit on a panel with a bar on the left. A reply starts with `◆ TurnQ` and the time it took. Session notices are dimmed behind a thin bar.

Replies are shown as Markdown. Headings and bold text are bold, inline code is tinted, list items get a bullet, and a fenced code block sits on its own panel under the name of its language. Links can be opened from the terminal.

| Key | Action |
| --- | --- |
| Enter | Send the message. |
| Alt+Enter | Add a line. On Windows: Shift+Enter. |
| `/` or Ctrl+P | Open the commands. Arrow keys choose, Tab completes, Esc closes. |
| Ctrl+T | Switch thinking between `off` and `medium`. |
| Ctrl+R | Show or hide the reasoning behind a reply. |
| Ctrl+C | Stop the reply. At the prompt it clears the input. |
| Up | In an empty input, bring back the last message that failed or was stopped. |
| Page Up, Page Down, End | Scroll the conversation and return to the latest message. |
| Mouse wheel | Scroll the conversation. |
| Drag with the mouse | Select text. It is copied to the clipboard when you let go. |
| Ctrl+L | Redraw the screen. |
| Ctrl+D | Leave TurnQ from an empty input. |

Copied text leaves out the bars and margins of the screen, so code comes out as it was written. A line that the screen wrapped is copied as the rows you see. Any key puts the selection away.

On Windows, Ctrl+V pastes text through the terminal and Alt+V attaches an image from the clipboard. Pasted text keeps its line breaks and is never sent on its own.

TurnQ reads the mouse for this. The terminal's own selection still works while you hold its modifier key: Fn in Terminal.app, Option in iTerm2, Shift in most other terminals. `TURNQ_MOUSE=0` leaves the mouse to the terminal.

## Commands

| Command | Action |
| --- | --- |
| `/help` | Show the commands and keys. |
| `/status` | Show the model, engine, thinking setting, adapter, context use and speed. |
| `/think [off\|low\|medium\|high]` | Set how much the model thinks. Without a word it switches between `off` and `medium`. |
| `/reasoning` | Show or hide the reasoning behind a reply. |
| `/model [NAME]` | Switch to another installed model, or add one. The conversation is kept. |
| `/adapter [NAME [SCALE]\|off\|auto]` | Pin a LoRA adapter, use the base weights, or return to automatic routing. |
| `/engine [status\|stop]` | Show or stop the local managed engine (`TurnQ Engine` or `llama-server`). |
| `/logs [engine\|clear]` | Show recent lines from `~/.turnq/turnq.log` (or `engine.log`), or clear TurnQ's log. |
| `/tools` | List the tools the model can call. |
| `/mcp [load NAME \| unload NAME \| login NAME \| reload]` | Show MCP servers, connect or disconnect one on demand, sign in, or reload after editing the config. |
| `/file [PATH\|list\|rm N\|clear]` | Attach a local text file to your next message (up to 256 KiB a file, 512 KiB a message). |
| `/compact` | Summarize earlier turns to free context. |
| `/rewind [N] [both\|chat\|code]` | Go back to the state after an earlier turn. `chat` drops the last N turns from the conversation, also turns a compaction has summarized since, `code` puts back the files those turns changed with `edit_file` and `write_file`, `both` does both. Without a word TurnQ asks when the turns changed files. Changes made by `run_command` are not tracked. Snapshots are kept with the session, so a resumed session can rewind too. |
| `/context [SIZE\|auto] [--session]` | View or resize the context window (for example `/context 32k`, or `/context auto` for the largest that fits this machine). Saves to the profile unless `--session` is passed. |
| `/resume [ID\|last\|rm ID]` | Pick or resume a saved conversation session (alias `/sessions`). |
| `/new` | Start an empty conversation. The model stays loaded and the previous session stays saved. |
| `/clear` | Clear the screen. The model keeps the conversation. |
| `/update` | Check for a newer TurnQ release. |
| `/exit` | Close TurnQ. |

## Thinking

KERN models can reason before they answer. Thinking is slower and helps on hard tasks. `/think` takes one of these words and saves it in the profile as `reasoning`:

| Setting | Meaning |
| --- | --- |
| `off` | The model answers directly. |
| `low` | A short plan before the answer. |
| `medium` | More reasoning, for tasks with several steps. |
| `high` | The most reasoning. This is the effort KERN uses when none is named. |
| `on` | Thinking with the effort the model's chat template picks. |
| `auto` | The chat template decides whether to think at all. |

Ctrl+T and `/think` without a word switch between `off` and `medium`. Profiles installed with `turnq install` start with thinking off. Models whose template has no effort setting treat `low`, `medium` and `high` as `on`.

The setting is sent with each request, so changing it never reloads the model. KERN's chat template puts a line about the effort at the start of the prompt when the effort changes (for example switching between `off`, `low`, and `high`; on Qwen4/KERN-35B `medium` uses the template's `high` effort with a 2,048-token cap). While the model reasons the chat shows the reasoning as it arrives. After the reply it is folded away. Press Ctrl+R to read it. With `provider = "strata"` or `provider = "llama.cpp"` TurnQ sends the reasoning of earlier replies back to the model, so a plan made before a tool call is still there after it. On KERN-35B / Qwen4 profiles, `preserve_thinking` defaults to `true` so multi-turn reasoning stays intact across follow-up prompts until compaction strips the oldest thoughts first when context fills (set `preserve_thinking = false` in `config.toml` to disable).

For one scripted turn use `turnq run --think low PROMPT`.

## Context

`context_tokens` in the profile is the size of the model's context window. The header meter and `/status` show how much of it the conversation uses. After the first reply the numbers come from the engine's own token count. Before that they are an estimate.

You can resize the window on the fly with `/context` (opens a size picker) or `/context 32k` in the chat, or override it for one launch with `--context 32k` (alias `--ctx`) on `turnq`, `turnq run`, and `turnq eval`. `/context SIZE` updates the active profile in `config.toml` (add `--session` to change only the current chat). For a managed local engine (`strata` or `llama.cpp`), changing the active size restarts the engine with the new `--ctx-size` while keeping the conversation history.

## Sessions

Every chat with at least one turn is saved automatically under `~/.turnq/sessions/` (keeping up to the 100 most recent sessions as lightweight metadata plus append-only JSONL turns). Long sessions load in newest-first chunks so resuming opens immediately, and scrolling up in the chat lazily loads earlier chunks from disk. Resume where you left off from the shell or inside the chat:

```sh
turnq --continue             # or turnq -c: resume the latest session in this directory
turnq resume                 # open the session picker in the terminal
turnq resume ID              # resume by full ID or unique prefix/suffix
turnq sessions               # list saved sessions (--all for every directory, --json)
turnq sessions rm ID         # delete one saved session
turnq sessions clear         # delete all saved sessions
```

Inside the chat, `/resume` opens the session picker, `/resume last` switches to the most recent other session, and `/new` starts a fresh session while keeping the previous one saved.

TurnQ keeps room for the reply (`max_output_tokens`). When the conversation no longer fits, it asks the model for a short summary of the oldest turns, puts the summary in their place and tells you after the reply. Each summary carries the one before it. What is left takes about a quarter of the window: the engine reads a compacted conversation again from the start, so TurnQ compacts rarely and deeply. If the model cannot write the summary, TurnQ builds one from excerpts. `/compact` does the same on request.

During a turn that uses tools, TurnQ first drops the oldest tool results of that turn. The model sees a one-line note in their place and can call the tool again. A turn that fails after a tool ran stays in the conversation with a note on why it stopped, so the next message can go on from it.

When a reply stops at the output limit, TurnQ says so. Send `continue` to get the rest, or raise `max_output_tokens`.

Before it sends a request that might not fit, TurnQ has the engine count its tokens with the model's own template and tokenizer, which takes milliseconds and leaves the model alone. It compacts only when that count says the conversation is full. A message that leaves no room for the reply is not sent: TurnQ reports how many tokens it takes. Shorten the message or raise `context_tokens`.

## The engine

TurnQ manages its local engine automatically on a loopback port with a private per-launch key, starting it when the chat opens so the model loads while you type the first message:

- **Windows x64 & Linux x64 (`provider = "strata"`):** TurnQ's built-in RustingStrata engine runs directly inside TurnQ (`turnq __engine-serve`) with CUDA, Vulkan, and CPU support plus adaptive hybrid VRAM+CPU expert caching for MoE models (`KERN-35B` runs from 6 GB VRAM + 16 GB RAM).
- **macOS Apple Silicon & ARM64 (`provider = "llama.cpp"`):** TurnQ manages `llama-server` with Metal acceleration (or CPU on Intel/ARM64 Linux). You can also use `provider = "llama.cpp"` on Windows or Linux x64 whenever you prefer an external `llama-server`.

TurnQ windows share one local engine daemon. It stops when the last of them closes, and within a few seconds when TurnQ was killed. It also stops after 30 minutes without use. Set `TURNQ_ENGINE_IDLE_SECS` to change that. With `TURNQ_PERSIST_ENGINE=1` the engine stays in memory after TurnQ closes, and the next start reuses it, including the prompt it has already processed. Only one engine runs at a time: switching to a different model stops the previous one first.

The engine writes its own messages to `~/.turnq/engine.log`. Each start replaces the file. TurnQ itself writes diagnostic events, errors and crash backtraces to `~/.turnq/turnq.log` (rotated at 5 MiB). Read either log with `turnq logs` (`turnq logs --engine` for the inference engine) or `/logs` inside the chat.

On Windows and Linux x64, the built-in engine splits MoE experts between your GPU and system RAM automatically, adapting the VRAM cache to hot experts while running overflow experts in parallel on the CPU. See the [installation guide](install.md#the-built-in-engine-on-windows-and-linux-x64).

If the GPU runs out of memory during a reply, TurnQ says how much memory is free, stops the engine and starts it again with the next message. Close other apps that hold a lot of memory, or choose a smaller model with `/model`.

```sh
turnq engine status
turnq engine stop
```

`turnq install` writes `context_tokens = "auto"` for KERN-35B: each start picks the largest context that fits the machine's memory, the model core and its KV cache, up to 128K. On a 32 GB Mac that is 128K for one session at a time; the second engine slot is kept only where 128K fits twice. Profiles installed earlier keep their number until you run `/context auto` once. A larger `context_tokens` in the configuration is reduced to what fits. `turnq doctor` shows the value in use.

## Coding tools

With `coding_tools = true` the model can work in the directory where you started TurnQ. It can read files, list and search them (with a parallel `.gitignore`-aware ripgrep-backed engine), edit or write them and run commands. When `rtk` is on `PATH` (installed automatically with Homebrew), shell commands are transparently rewritten through `rtk rewrite` to keep noisy command output compact; set `TURNQ_NO_RTK=1` to disable it. Profiles installed with `turnq install` have this on. `/tools` lists what the model can call, and each call appears in the conversation with its target and how long it took.

A turn has no fixed step or tool-call limit while the model makes progress. If the model keeps repeating the same tool calls or fails repeatedly without progress, TurnQ steers it once and stops with `tool_loop` if it continues looping. A single `turnq run` gets two more tries after such a stop before the turn ends. `max_tool_output_bytes` limits how much of a tool's output the model receives.

A command has 30 seconds unless the model asks for more, up to 300. At that limit TurnQ stops it together with every process it started. A process the command leaves running in the background, such as a dev server, keeps running, and TurnQ does not wait for it.

### Completion check

When a turn changes files in a TypeScript project, TurnQ runs the project's checks itself before it accepts the answer, so the result does not depend on the model remembering to run them or on how it read their output. It does not matter how the files changed: with the file tools, with a shell command or with an MCP tool.

| Check | Command |
| --- | --- |
| `typecheck` | The `typecheck` script from `package.json` (also `type-check`, `check-types`, `types:check`, `tsc` and similar names). Without one, `node_modules/.bin/tsc --noEmit -p tsconfig.json`. |
| `lint` | The `lint` script. It is skipped when it rewrites files (`--fix`, `--write`). |
| `test` | The `test` script. |

A project is the nearest directory above a changed file that has a `tsconfig.json` or a type check script. Every project changed in the turn gets its own checks, up to eight; more are named in the report as not checked. Scripts run with the package manager whose lockfile is there (pnpm, yarn, bun, otherwise npm) and with `CI=1`.

Each check runs when the model gives its answer. To tell what the turn broke from what was already broken, TurnQ also runs it before the first change to its project, as far as time allows, and compares the two:

- A type error that was not there before, a lint or test run that passed before and fails now, or a check that ended before and no longer ends, goes back to the model with the output. The answer is marked as not accepted, and the model gets up to two rounds to repair it.
- Errors that were already there are reported and not sent back.

"Before" is measured ahead of every edit with the file tools, and ahead of a command that reads like one that changes files (`sed -i`, a redirect into a file, `git apply`, an install, `--fix`). The model waits while that runs, so a turn spends at most 30 seconds on it, shared by all its checks and projects. A check that does not end in the time it gets is stopped, and is not started before an edit again in that session. `completion_check_before_secs` sets another time, and `0` means nothing runs before an edit.

What a command or MCP tool really changed is read from git afterwards. Outside a git repository only the command's text is used.

When there is no "before" for a check, because it was too slow or because the change was not expected, a failure goes back to the model once, marked as possibly older. After that only what is new returns.

The answer ends with a line per check: passed, failed with the exit code, or not run and why. The same results are in the `checks.completed` event.

- Changes to `.md`, `.txt`, `.rst` and `.adoc` files do not start a check.
- At the answer a type check has 180 seconds, lint 120 and tests 300. `completion_check_timeout_secs` sets one limit for all three. A check with no "before" that does not end within its limit is reported as not run to the end, and is not started again in that session until the limit is higher.
- In a git repository, results measured on an unchanged workspace are reused as "before".

`completion_check = false` turns it off. `completion_check = ["typecheck", "lint"]` runs only the checks named. It is on for every profile with `coding_tools = true`.

## MCP servers

[Model Context Protocol](https://modelcontextprotocol.io) servers give the model more tools. By default, servers load **on demand**: at chat startup TurnQ does not start them and gives the model only a compact catalog (each server's name and short description) plus two fixed tools, `mcp_load` and `mcp_call`. When your request needs a server, the model calls `mcp_load` to connect and inspect its schemas (without invalidating the prompt KV cache), then calls `mcp_call`. Set `eager = true` (or pass `--eager`) on a server if you want it connected at startup with direct `mcp__SERVER__TOOL` definitions.

```sh
# A server that runs on this machine. Its own options go after --.
turnq mcp add fs --description "Read and search local notes" -- npx -y @modelcontextprotocol/server-filesystem ~/notes
turnq mcp add search --env API_KEY=... -- uvx some-mcp-server
turnq mcp add git --approval auto -- uvx mcp-server-git   # its tools run without asking

# A remote server, over streamable HTTP or the older HTTP with SSE.
turnq mcp add notes --url https://mcp.example.com/mcp
turnq mcp add github --url https://api.githubcopilot.com/mcp/ --bearer-token-env-var GITHUB_TOKEN
turnq mcp add wiki --url https://wiki.example.com/sse --client-id turnq-app --callback-port 8765

turnq mcp list           # connect to each server and show its status
turnq mcp get fs         # one server, its tools and the context they take
turnq mcp login notes    # sign in to a remote server in the browser
turnq mcp logout notes
turnq mcp remove fs
```

A remote server that asks for a sign-in shows `needs a sign-in` in `turnq mcp list` and `/mcp`. `turnq mcp login NAME`, or `/mcp login NAME` in the chat, opens the browser on the server's sign-in page and prints the link as well. TurnQ registers itself with the server's authorization server, receives the token on a local redirect, saves it in `~/.turnq/mcp-oauth.json` (readable only by you) and refreshes it when it expires. `turnq mcp add` starts the sign-in right away when a new server needs one. A server with `--bearer-token-env-var` sends the token from that variable instead.

Some authorization servers do not register clients on their own. Register an OAuth app with the provider, with the redirect URL `http://127.0.0.1:PORT/callback`, and pass its client ID and port with `--client-id` and `--callback-port`. A confidential app also takes `--client-secret-env-var VAR`: the secret is read from that variable at sign-in and saved with the token.

TurnQ asks before the model calls an MCP tool: allow it once, allow that tool for the rest of the chat, always allow the server, or decline (the model is told no). Esc stops the turn. Always allowing a server, or adding it with `--approval auto`, saves `approval = "auto"` in its entry in config.toml, so its tools run without asking from then on; delete the line to be asked again. Tools the server marks read-only run without asking. `turnq run` asks on the terminal, and without one it declines those calls and says how to allow them.

The model reads text only. Images, audio and binary resources a tool returns are saved under `~/.turnq/mcp-files/`, and the model gets their path. Files there are deleted after a week.

Lazy servers stay idle until the model calls `mcp_load` (or `mcp_call`), or until you run `/mcp load NAME` in the chat; `/mcp unload NAME` disconnects a running server. Catalog summaries come from `description` in `config.toml`, or automatically from metadata cached in `~/.turnq/mcp-catalog.json` when you run `turnq mcp add`, `list`, `get`, or load the server. Only servers with `eager = true` connect in the background at chat start and inject their full schemas into every request. `/mcp` shows each server's state, and `/mcp reload` reloads `config.toml` without leaving the chat. `enabled_tools` offers only the tools you name.

```toml
[mcp_servers.fs]
description = "Read and search local notes"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/notes"]
env = { LOG_LEVEL = "warn" }
# eager = true
# Names as turnq mcp get fs lists them.
enabled_tools = ["read_text_file", "search_files"]

[mcp_servers.notes]
url = "https://mcp.example.com/mcp"
# bearer_token_env_var = "NOTES_TOKEN"
# http_headers = { "X-Team" = "core" }
# enabled = false
# startup_timeout_sec = 30
# tool_timeout_sec = 120
# approval = "auto"
# oauth = { client_id = "turnq-app", client_secret_env_var = "NOTES_SECRET", callback_port = 8765 }
```

## LoRA adapters

`turnq install kern@27B:nextjs16` downloads a VELM adapter and attaches it to the model's profile. The engine keeps the adapters loaded and applies them per request, so switching takes no reload.

`/adapter nextjs16 0.8` pins an adapter and scale for the session. `/adapter off` uses the base weights. `/adapter auto` returns to [automatic routing](lora.md), which can choose an adapter from the files in the working directory, the npm packages the project depends on, or the words in the prompt. A Next.js adapter installed this way turns on only in projects that depend on `next`.

## Scripts

```sh
turnq run 'Explain this code'
turnq run --profile kern-14b --think off - < prompt.txt
turnq run --jsonl 'List the files here'
turnq run --file notes.md 'Summarize these notes'
```

`turnq run` answers one prompt and exits. Pass `-` to read the prompt from standard input. `--file FILE` puts a text file in front of the prompt and can be repeated. The reply goes to standard output and errors go to standard error. The exit code is 0 on success, 1 when the turn failed, 2 for a wrong option or configuration and 130 when it was interrupted.

`--jsonl` prints one JSON object per line. Every event has `v`, `turn_id`, `seq` and `type`.

| Type | Fields |
| --- | --- |
| `turn.started` | |
| `text.delta` | `text` |
| `reasoning.delta` | `text` |
| `adapter.selected` | `alias`, `scale`, `reason` |
| `tool.started` | `name`, `detail`. `harness: true` when TurnQ started it, as in a [completion check](#completion-check). |
| `tool.completed` | `name`, `detail`, `ok`, `duration_ms`, `summary`, and `harness` as above |
| `checks.failed` | `repair_round` and `checks` as below, when an answer goes back to the model |
| `checks.completed` | `repair_rounds` and `checks`: one entry per check with `project`, `kind`, `status` (`passed`, `failed` or `not_run`), `summary`, and for a check that ran `command`, `exit_code`, `duration_ms` and `broken_by_the_turn` |
| `context.compacted` | `before_estimated_tokens`, `after_estimated_tokens` |
| `turn.completed` | `usage` and `tokens_per_second` when the engine reports them |
| `turn.failed` | `code`, `message` |
| `turn.cancelled` | |

Piping text into `turnq` without `run` starts a plain conversation: each line is a message, replies go to standard output and notices to standard error. Slash commands work there too. After a failed message, `/send` sends it again.

## Evaluation

`turnq eval` runs a JSON or JSONL task suite against a local git repository. Each attempt runs inside an isolated detached `git worktree` at `HEAD`, keeping your working tree untouched, and reuses one warm local engine across the suite.

Each line in a JSONL suite defines a task:

```json
{"id": "fix-auth", "prompt": "Fix token expiry check in src/auth.ts", "checks": ["npm test"]}
```

You can compare base weights against a LoRA adapter on the same repository and export verified passing diffs as training traces:

```sh
turnq eval --suite tasks.jsonl --repo ./my-app --adapter off --out base.json
turnq eval --suite tasks.jsonl --repo ./my-app --adapter nextjs16 \
  --baseline base.json --min-net 1 --no-regressions \
  --out cand.json --export-traces traces.jsonl
```

By default, attempts with an empty diff, modified test files (unless `--allow-test-edits` is passed), or a failing check are rejected. Pass `--k 2..8` to run multiple isolated attempts per task and keep the smallest passing diff.

## Configuration

The file is `$XDG_CONFIG_HOME/turnq/config.toml` or `~/.config/turnq/config.toml` on macOS and Linux and `%APPDATA%\TurnQ\config.toml` on Windows. `--config FILE` or `TURNQ_CONFIG` selects another file. Where this guide says `~/.turnq`, Windows uses `%USERPROFILE%\.turnq`. Models and the engine TurnQ installs are under `%LOCALAPPDATA%\TurnQ`. In a configuration file, write Windows paths in single quotes: `file = 'C:\models\kern.gguf'`. The active profile comes from `--profile NAME`, then `TURNQ_PROFILE`, then `default_profile`.

```toml
schema = 1
default_profile = "kern-27b"

[models.kern-27b-q3]
file = "/path/to/KERN-27B-Q3_K_M.gguf"

[profiles.kern-27b]
provider = "llama.cpp"
engine = "llama-server"
model = "kern-27b-q3"
context_tokens = 32768
max_output_tokens = 8192
reasoning = "off"
coding_tools = true
```

| Profile option | Meaning |
| --- | --- |
| `provider` | `strata` for TurnQ's built-in RustingStrata engine (Windows/Linux x64), `llama.cpp` for a managed or external `llama-server` (macOS Metal default, optional on Windows/Linux), or `local-openai-compatible` for another server on this machine or your network. |
| `model` | A name from `[models]`, or the model name a server expects. |
| `engine` | Optional with `provider = "strata"`; for `provider = "llama.cpp"`, the `llama-server` command or path (a bare name is found on `PATH`). |
| `base_url` | The URL of a server that is already running on this machine or your private network (loopback, private and link-local addresses, `.local` hostnames). Use it in place of `engine`. |
| `allow_remote` | Set `true` to allow a `base_url` on any other host. It must use `https://`. |
| `api_key_env` | The name of an environment variable that holds the server's key. |
| `vision` | Profiles with `base_url`: `true` or `false` to say whether the server takes images. Unset, TurnQ asks a `llama-server` (`GET /props`, again once the answer is 10 seconds old) and assumes `true` if the server does not say. With `false`, `read_file` on an image tells the model the image was left out. |
| `context_tokens`, `max_output_tokens` | Context window (a token count, or `"auto"` to size it for the machine) and the room kept for a reply. |
| `reasoning` | `off`, `low`, `medium`, `high`, `on` or `auto`. See [Thinking](#thinking). |
| `include_reasoning` | Set `false` to never show reasoning text. |
| `escape_control_tags` | `true` or `false` to override bijective `U+2060` escaping of Qwen4/ChatML control tags on wire payloads and unescaping on replies. Unset, defaults to `true` for local/managed `strata` and `llama.cpp` Qwen4/KERN-35B profiles (`allow_remote = false`) and `false` elsewhere. |
| `system_prompt`, `temperature`, `seed` | Passed to the model with each request. |
| `coding_tools`, `max_tool_output_bytes` | See [Coding tools](#coding-tools). |
| `environment_preamble` | Set `false` to omit the short host OS, workspace, and `PATH` tool summary appended to the system prompt when `coding_tools` is enabled (default `true`). |
| `completion_check`, `completion_check_timeout_secs`, `completion_check_before_secs` | `true`, `false` or a list of `typecheck`, `lint` and `test`, the seconds one check may take, and the seconds a turn may spend on checks before an edit. See [Completion check](#completion-check). |
| `adapters`, `lora_routing` | See [automatic LoRA routing](lora.md). |
| `[mcp_servers.NAME]` | A top-level table per MCP server. See [MCP servers](#mcp-servers). |
| `kv_cache_type` | Quantized KV cache such as `q8_0` (`q8`) or `q4_0` (`q4`), which lowers memory use. Automatically set to `q4_0` on <= 6 GB VRAM GPUs under `strata`. |
| `parallel_sessions` | How many TurnQ sessions the shared `llama-server` serves at once, 1 to 8. Each one keeps the full `context_tokens` and its own KV cache. Defaults to 2 for KERN-35B, or 1 when the context does not fit twice, and 1 for other models. A session over the limit waits for a free one. |
| `spec_type`, `spec_draft_model`, `spec_draft_n_max` | Speculative decoding. A KERN-35B install leaves it off. `turnq engine dflash` attaches the DFlash 2 drafter to a KERN-27B profile. |
| `extra_args` | More arguments for `llama-server`. |

Options from earlier versions that no longer exist are reported by name when the file is loaded.

## Environment

| Variable | Effect |
| --- | --- |
| `NO_COLOR` | Monochrome screen. |
| `TURNQ_PLAIN=1` | Line-by-line chat without the full screen. Also used with pipes and `TERM=dumb`. |
| `TURNQ_ASCII=1` | ASCII in place of Unicode symbols. |
| `TURNQ_MOUSE=0` | Leave the mouse to the terminal: no wheel scrolling or drag to copy in TurnQ. |
| `TURNQ_ENGINE_IDLE_SECS` | Seconds before an unused engine stops. At least 60. |
| `TURNQ_PERSIST_ENGINE=1` | Keep the engine in memory after TurnQ closes. It then stops only after the idle time above. |
| `TURNQ_EPHEMERAL_ENGINE=1` | Give each TurnQ its own engine instead of a shared one. |
| `TURNQ_NO_UPDATE_CHECK=1` | Skip the check for a newer release. |
| `TURNQ_NO_RTK=1` | Run shell commands directly without `rtk rewrite` output compaction. |
| `TURNQ_SOFT_LOOP=0` | End a single `turnq run` at the first loop stop, without the two extra tries (`TURNQ_SOFT_LOOP=1` enables the same recovery in interactive chat). |
| `TURNQ_SHELL=cmd` | Windows: run the model's commands in `cmd.exe` even when Git Bash is installed. |
| `TURNQ_LOG=off` | Disable writing to `~/.turnq/turnq.log`. |
| `TURNQ_LOG_FILE` | Override the path of TurnQ's diagnostic log file. |
