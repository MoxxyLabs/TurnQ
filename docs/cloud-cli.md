# Codex CLI and Claude Code providers

TurnQ can send conversations with text and pasted images through the official Codex and Claude Code executables. Install a current version of the vendor CLI and authenticate outside TurnQ. Then add a profile with `turnq setup` or edit your configuration.

```toml
schema = 1

[profiles.codex]
provider = "codex"
model = "default"
include_reasoning = true

[profiles.claude-code]
provider = "claude-code"
model = "default"
include_reasoning = true
```

`model = "default"` lets the official CLI choose its model. You can also set a model accepted by that CLI. The executable defaults to `codex` or `claude` on `PATH`. Use `engine` to specify another path. On Windows, point it to the native `.exe` if the installation exposes a shell wrapper on `PATH`.

```sh
turnq run --profile codex "Draft a short message"
turnq run --profile claude-code --jsonl "Draft a short message"
```

## Sign in with the vendor CLI

- **Codex.** Run `codex login` and sign in with ChatGPT. Use the vendor device-code flow when appropriate. The Codex executable manages its own OAuth session in its normal auth location, including an absolute `CODEX_HOME` if set. [Codex authentication](https://developers.openai.com/codex/auth/)
- **Claude Code.** Run `claude setup-token` and provide `CLAUDE_CODE_OAUTH_TOKEN` through the environment that launches TurnQ. The official Claude executable consumes the token. [Claude Code authentication](https://code.claude.com/docs/en/authentication)

TurnQ launches the vendor CLI directly. It keeps secrets out of configuration, process arguments and terminal events. Upstream authentication, model and rate-limit failures are shown as short diagnostics.

## Execution and output

Each turn starts a fresh process in an isolated temporary working directory and supplies the conversation on stdin. TurnQ retains the conversation in memory and applies its remote-history consent rules when switching profiles. The native CLI controls authentication, model availability and any upstream usage. Ctrl+C cancels the local process and closes the turn.

TurnQ checks `codex login status` before a turn. Codex runs with `exec --json`, a read-only sandbox, ephemeral sessions and user configuration disabled. TurnQ requests that Codex disable shell tools, cloud apps, collaboration tools, hooks and web search. The native CLI may retain read-only capabilities. Select the Codex provider only when you want to use that vendor CLI. [Codex non-interactive mode](https://developers.openai.com/codex/noninteractive/)

Claude Code runs in restricted print mode with an isolated configuration directory, an empty MCP configuration and tool-deny settings. It uses `stream-json` partial messages for text deltas. Restricted mode requires Claude Code 2.1.248 or later. Use a current version for the full set of flags. [Claude Code CLI flags](https://code.claude.com/docs/en/cli-reference)

For a conversation with images, Codex receives numbered local images from the temporary directory through its native `--image` option. Claude Code receives base64 image blocks on stdin. TurnQ removes the temporary directory when the turn ends. TurnQ tool grants and LoRA adapters are outside the native CLI interface. The vendor CLI controls sampling and generation length. When available, `include_usage = true` returns the provider's numeric token counts. `include_reasoning = true` shows a reasoning phase when the CLI reports one. Codex can also display its published reasoning summaries. Claude Code's thinking text and signatures stay outside TurnQ's terminal events. [Codex JSON event types](https://github.com/openai/codex/blob/main/codex-rs/exec/src/exec_events.rs)

Credential-free Linux checks used Codex CLI `0.172.0-alpha.2` and Claude Code `2.1.333`. Protocol fixtures exercise streamed text, reasoning signals, auth errors and cancellation.
