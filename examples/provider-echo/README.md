# Echo process provider

This example implements TurnQ's [process provider protocol](../../docs/provider-plugins.md) with Python 3.8 or later and its standard library. The synthetic `echo` model echoes the latest user message in up to two text deltas. It uses `max_tokens` as a Unicode character limit. There is no model inference, training, or network access in the example.

Run this command from the TurnQ repository.

```sh
turnq run --config examples/provider-echo/config.toml --profile echo --jsonl "Hello from a provider"
```

Keep `echo.py` executable on macOS and Linux. On Windows, make Python 3 available on `PATH`. The example configuration uses a manifest path relative to `config.toml`. You can copy the directory to a separate repository and point TurnQ at its configuration there.
