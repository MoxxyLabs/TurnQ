# Set up TurnQ

Run `turnq` in a terminal. When there is no configuration yet, TurnQ opens setup, saves a profile and opens the chat. Run `turnq setup` to add another model later, or choose **Add a model…** under `/model` in the chat.

Use the arrow keys to choose, Enter to continue, Esc to go back and Ctrl+C to cancel. Picking a detected local server model saves the profile and opens the chat right away; all other paths show a review screen before writing anything.

## Running local servers (Ollama, LM Studio, llama-server)

When Ollama (`127.0.0.1:11434`), LM Studio (`127.0.0.1:1234`), or a local `llama-server` (`127.0.0.1:8080`) is already running, setup lists its chat models first. Choose one and the chat opens immediately, with no account, no download, and no engine to install.

- **Ollama:** discovered through `OLLAMA_HOST` (default `127.0.0.1:11434`). Because Ollama defaults to a 4K context on machines below 24 GiB VRAM and cuts longer prompts silently, setup creates a zero-copy `-turnq` variant sized to your machine's memory (up to 32K). `ollama rm <model>-turnq` removes it.
- **LM Studio:** discovered through `LMSTUDIO_HOST` (default `127.0.0.1:1234`), prioritizing loaded models and preserving their loaded context length.
- **llama-server:** discovered through `LLAMA_SERVER_HOST` (default `127.0.0.1:8080`) after validating `/props`.

## KERN

If you do not already have a model running, pick the recommended **KERN** option right on the first screen. Setup sizes the default recommendation to your **GPU VRAM** on PCs (Windows and Linux) or **unified RAM** on Apple Silicon:

| Hardware | Recommended Model | Size | Default Context |
| --- | --- | --- | --- |
| 8-12 GB GPU or 16 GB laptop | `kern@9B` `Q4_K_M` (MTP) | 5.5 GB, no Engram | 32K |
| 16 GB GPU (e.g. RTX 4070 Ti Super / 4080) or 24 GB Mac | `kern@35B` `UD-IQ2_XS` (MTP) | 12.1 GB + 10.7 GB CPU Engram | 64K-128K |
| 24 GB GPU (e.g. RTX 3090 / 4090) or 32-36 GB Mac | `kern@35B` `UD-Q3_K_XL` (MTP) | 18.0 GB + 10.7 GB CPU Engram | 128K |
| 32 GB+ GPU or 48 GB+ Mac | `kern@35B` `UD-Q4_K_XL` (MTP) | 23.4 GB + 10.7 GB CPU Engram | 128K |

Downloads resume automatically with HTTP `Range` if interrupted and never build per-cartridge model copies during install. When a KERN GGUF carries built-in Multi-Token Prediction (`.nextn.`) tensors, TurnQ enables `--spec-type draft-mtp` automatically (depth `2` on KERN-35B, depth `6` on KERN-9B) and uses lazy mmap (`--load-mode mmap --lazy-mode on`) for Qwen4's CPU Engram shard. On Windows, macOS (Apple Silicon), and Linux (x64/arm64), TurnQ downloads a pinned `llama.cpp` build automatically if `llama-server` is not already on `PATH`.

The same from the shell:

```sh
turnq install kern@9B
turnq install kern@35B
turnq install kern@35B --quant UD-Q4_K_XL
turnq engine install
```

`turnq install --list` shows the available KERN models. Patch cartridges are not pulled or built during install; if a project explicitly needs one, pull it by name with `turnq pull SLUG`.

## GGUF file

Choose **GGUF file** and enter the path to a GGUF chat model. TurnQ uses `llama-server` from `PATH`, or downloads a pinned `llama.cpp` build automatically on Windows, macOS (Apple Silicon), and Linux.

## Local or LAN server

Choose **Local or LAN server** to use a server that is already running on this computer or on another machine in your network. Enter its URL and the model name it uses. Ollama listens on `http://127.0.0.1:11434/v1` and LM Studio on `http://127.0.0.1:1234/v1`. A `llama-server` on another machine is reached at an address such as `http://192.168.1.20:8080/v1` or `http://macbook.local:8080/v1`. TurnQ accepts loopback and private network addresses and `.local` hostnames. Any other host needs `allow_remote = true` in the profile and an `https://` URL.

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
