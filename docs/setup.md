# Set up TurnQ

Run `turnq` from a terminal after installing. When the configuration file is missing, TurnQ opens guided setup. Choose **Local** or **Cloud**, then select a connection. Review the destination, model, and authentication method before choosing **Save and start chat**. Setup itself sends no prompts to the provider.

Use the arrow keys to select an option, Enter to confirm, Esc to go back, and Ctrl+C to cancel. In a plain terminal, enter the option number or type `:back` or `:cancel`. The wizard writes configuration after confirmation.

## Local connections

### Offline demo

Choose **Offline demo**, save, and enter a prompt. The built-in profile uses deterministic replies to demonstrate streaming, conversation history, and session commands. It needs no model download, engine, or account. Use `/help` in chat to see the available commands.

### Managed GGUF model

Put a compatible `llama-server` binary on `PATH` or enter its executable path. Then enter the path to a GGUF chat model you already have. Setup checks the executable and the model file header. If you have a GGUF LoRA built for those exact base weights, enter its path to select it automatically for the profile. Press Enter to skip, or enter `-` to clear a previously entered path. TurnQ starts the server on loopback at the first prompt and shuts it down when you leave the session. See the [usage guide](usage.md) for engine details and LoRA routing.

### Existing local server

Start the server and choose **Existing local server**. Use its loopback API base URL and exact model ID. An LM Studio instance may use `http://127.0.0.1:1234/v1`. An Ollama instance may use `http://127.0.0.1:11434/v1`.

## Cloud connections

Cloud prompts go to the selected provider. The provider applies its plan rules, rate limits, and charges. TurnQ records an API key's environment variable name in the profile and reads the key at generation time.

| Preset | Sign-in or credential |
| --- | --- |
| **Claude Code** | Install the official `claude` CLI. Run `claude setup-token` outside TurnQ and set `CLAUDE_CODE_OAUTH_TOKEN` in the shell that launches TurnQ. The official CLI uses the token under your eligible Claude plan. [Claude Code authentication](https://code.claude.com/docs/en/authentication) |
| **Codex** | Install the official `codex` CLI and run `codex login` with ChatGPT. Use `codex login --device-auth` when the browser callback is unavailable and your account allows device login. Codex manages its own OAuth session. TurnQ runs it in an isolated working directory with a read-only sandbox. Native read-only capabilities may remain. [Codex authentication](https://developers.openai.com/codex/auth) |
| **ChatGPT / OpenAI** | Set an OpenAI API key in `OPENAI_API_KEY` before starting setup, or enter another set variable name. This preset uses the Responses API and suggests `gpt-6-luna`. Choose a model your API account supports. API billing is separate from ChatGPT billing. [OpenAI billing](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform) |
| **Claude** | Set a Claude API key in `ANTHROPIC_API_KEY` before starting setup, or enter another set variable name. This preset uses the Messages API and suggests `claude-haiku-5-5`. Choose a model your API account supports. [Claude API models](https://platform.claude.com/docs/en/claude_api_primer#models) |
| **Custom remote** | Enter a compatible HTTPS base URL and its exact deployment ID. Supply an environment variable name if the service requires an API key. |

For **Codex** and **Claude Code**, leave the model at `default` to let the official CLI choose it. See [supported CLI versions and execution settings](cloud-cli.md). Enter only variable names into Setup. For unauthenticated custom or existing local endpoints, leave the field blank. Enter `-` to clear a previously entered optional variable.

## Reasoning summaries

New managed GGUF, OpenAI-compatible, and Codex profiles display reasoning summaries when the provider supplies them. New Claude Code profiles can show reasoning activity when the CLI reports it. The OpenAI and Claude API presets offer a separate opt-in because requesting summaries may use additional billable tokens. Existing configurations keep their settings. To enable reasoning in a manually configured profile, set `include_reasoning = true` where supported. See [native API settings](native-apis.md).

[Native provider plugins](provider-plugins.md) can be configured manually.

## Add a profile or choose a configuration file

```sh
turnq setup
turnq setup --config ./office.toml --profile office
```

Use `/provider` in chat to add a local or cloud connection. Setup adds a new default profile and preserves existing profiles and parameters. Use `--profile` to choose an unused name. The destination comes from `--config`, then `TURNQ_CONFIG`, then the user configuration directory. The defaults are `$XDG_CONFIG_HOME/turnq/config.toml` or `~/.config/turnq/config.toml` on macOS and Linux, and `%APPDATA%\TurnQ\config.toml` on Windows.

For a script, prepare a TOML file using the [example configuration](../examples/config.toml) and start TurnQ with `--config`. Piped or redirected sessions use the existing configuration and return an error if it is missing.
