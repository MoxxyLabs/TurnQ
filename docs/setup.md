# Set up TurnQ

Run `turnq` from a terminal after installing. When the configuration file is missing, TurnQ opens guided setup. Choose an offline demo, a local GGUF model, or a local or cloud API endpoint. Review the profile and select **Save and start chat** to open a session with it.

Use the arrow keys to select an option, Enter to confirm, Esc to go back, and Ctrl+C to cancel. In a plain terminal, enter the option number or type `:back` or `:cancel`. The wizard writes configuration after confirmation.

## Offline demo

Choose **Offline demo**, save, and enter a prompt. The built-in profile uses deterministic replies to demonstrate streaming, conversation history, and session commands. It needs no model download, engine, or account. Use `/help` in chat to see the available commands.

## Local GGUF model

Put a compatible `llama-server` binary on `PATH` or enter its executable path. Then enter the path to a GGUF chat model you already have. Setup checks the executable and the model file header. If you have a GGUF LoRA built for those exact base weights, enter its path to select it automatically for the profile. Press Enter to skip, or enter `-` to clear a previously entered path. TurnQ starts the server on loopback at the first prompt and shuts it down when you leave the session. See the [usage guide](usage.md) for engine details and LoRA routing.

## Local or cloud API endpoint

Choose **Cloud or local endpoint** for a running OpenAI-compatible service. Supply its API base URL and exact model or deployment ID. For example, an LM Studio instance may use `http://127.0.0.1:1234/v1`. An Ollama instance may use `http://127.0.0.1:11434/v1`. Cloud destinations require HTTPS.

For an authenticated endpoint, set an API key in an environment variable before launching setup. Enter the variable name, such as `OPENAI_API_KEY`, when prompted. TurnQ records the name in the profile and reads the key from the environment at generation time. Leave the field blank for an unauthenticated service. Enter `-` to clear a previously entered name when backing through the wizard.

[Native provider plugins](provider-plugins.md) can be configured manually.

## Add a profile or choose a configuration file

```sh
turnq setup
turnq setup --config ./office.toml --profile office
```

Setup adds a new default profile and preserves existing profiles and parameters. Use `--profile` to choose an unused name. The destination comes from `--config`, then `TURNQ_CONFIG`, then the user configuration directory. The defaults are `$XDG_CONFIG_HOME/turnq/config.toml` or `~/.config/turnq/config.toml` on macOS and Linux, and `%APPDATA%\TurnQ\config.toml` on Windows.

For a script, prepare a TOML file using the [example configuration](../examples/config.toml) and start TurnQ with `--config`. Piped or redirected sessions use the existing configuration and return an error if it is missing.
