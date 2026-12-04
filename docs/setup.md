# Set up TurnQ

Run `turnq` in a terminal. When there is no configuration yet, TurnQ opens setup, saves a profile and opens the chat. Run `turnq setup` to add another model later, or choose **Add a model…** under `/model` in the chat.

Use the arrow keys to choose, Enter to continue, Esc to go back and Ctrl+C to cancel. Nothing is written until you confirm the review screen.

## KERN

Choose **KERN**, then KERN-27B or KERN-14B. Setup shows the memory it detected and recommends the model and context size that fit.

| Model | Download | Context |
| --- | --- | --- |
| KERN-27B Q3_K_M | 13.1 GB | up to 64K, picked for machines with 34 GB of memory or less |
| KERN-27B Q4_K_M | 16.7 GB | up to 64K, picked for machines with more than 34 GB |
| KERN-27B Q6_K | 22.1 GB | on request with `--quant Q6_K` |
| KERN-14B Q4_K_M | 8.4 GB | up to 32K, for 16 to 24 GB of memory |
| KERN-14B Q6_K | 11.5 GB | on request with `--quant Q6_K` |

**Download from MoxxyLabs Registry** opens a browser sign-in once and downloads the model. TurnQ checks the file against its published SHA-256 before using it. **Use a GGUF file already saved on this computer** registers a copy you already have.

The same from the shell:

```sh
turnq login
turnq install kern@27B
turnq install kern@14B --quant Q6_K
turnq install kern@27B --from-file ./KERN-27B-Q3_K_M.gguf
turnq install kern@27B:nextjs16
```

`turnq install --list` shows the models and the VELM LoRA adapters. `turnq pull SLUG[@VERSION]` downloads any signed model or adapter from the registry by its name. Pulling an adapter also downloads the base model it needs and adds a profile for it. A base published in two parts, such as Qwen4, comes with both. `turnq whoami` shows the signed-in account and `turnq logout` removes the saved sign-in.

## GGUF file

Choose **GGUF file** and enter the path to a GGUF chat model. TurnQ uses `llama-server` from `PATH`. If it is missing, setup asks for its location. Install it with `brew install llama.cpp` or from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases).

## Local server

Choose **Local server** to use a server that is already running on this computer. Enter its URL and the model name it uses. Ollama listens on `http://127.0.0.1:11434/v1` and LM Studio on `http://127.0.0.1:1234/v1`. TurnQ accepts loopback addresses only.

Most local servers need no key. If yours does, enter the name of an environment variable that holds it. The key itself is never written to the configuration.

## Where the configuration lives

```sh
turnq setup --config ./office.toml --profile office
```

Setup adds a profile, makes it the default and keeps the existing ones. The file comes from `--config`, then `TURNQ_CONFIG`, then `$XDG_CONFIG_HOME/turnq/config.toml` or `~/.config/turnq/config.toml` on macOS and Linux and `%APPDATA%\TurnQ\config.toml` on Windows.

To write the file by hand, start from the [example configuration](../examples/config.toml). Piped or redirected sessions use the existing configuration and stop with an error when it is missing.

## Check and clean up

```sh
turnq doctor
turnq models
turnq models rm NAME
turnq models prune
```

`turnq doctor` checks the configuration, model file, engine, context size against memory and the saved sign-in. `turnq models` lists installed models and adapters with their size on disk. `rm` removes one and `prune` deletes files no profile refers to, including partial downloads.
