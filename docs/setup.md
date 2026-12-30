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

| Hardware | Engine | Recommended Model | Size | Default Context |
| --- | --- | --- | --- | --- |
| 16 GB laptop (no 6 GB+ GPU) | Built-in Strata (Win/Linux) / Metal (Mac) | `kern@9B` `Q4_K_M` (MTP) | 5.5 GB, no Engram | 32K |
| 6-12 GB GPU + 16 GB+ RAM (Win/Linux) | Built-in TurnQ Engine (CUDA/Vulkan hybrid MoE) | `kern@35B` `UD-IQ2_XS` (MTP) | 12.1 GB + 10.7 GB Engram | 32K-64K |
| 24 GB Mac (Apple Silicon) | Metal `llama.cpp` | `kern@35B` `UD-IQ2_XS` (MTP) | 12.1 GB + 10.7 GB Engram | 128K |
| 16 GB GPU + 24 GB+ RAM (Win/Linux) | Built-in TurnQ Engine (CUDA/Vulkan hybrid MoE) | `kern@35B` `UD-Q3_K_XL` (MTP) | 18.0 GB + 10.7 GB Engram | 64K |
| 32-36 GB Mac (Apple Silicon) | Metal `llama.cpp` | `kern@35B` `UD-Q3_K_XL` (MTP) | 18.0 GB + 10.7 GB Engram | 128K |
| 24-32 GB+ GPU (Win/Linux) or 48 GB+ Mac | Built-in TurnQ Engine / Metal `llama.cpp` | `kern@35B` `UD-Q4_K_XL` (MTP) | 23.4 GB + 10.7 GB Engram | 128K |

Downloads resume automatically with HTTP `Range` if interrupted and never build per-cartridge model copies during install. On **Windows x64** and **Linux x64**, TurnQ's built-in RustingStrata engine (Uses RustingStrata by Vasyl Trefilov) is compiled straight into `turnq` — no external Ollama or `llama-server` install is needed. Hot MoE experts stay resident in VRAM while overflow experts execute in parallel on CPU, Qwen4's Engram table stays out of VRAM (`--ple` / `--ple-rows`), and built-in MTP drafting runs automatically when `.nextn.` tensors are present. On NVIDIA GPUs without a local CUDA Toolkit, TurnQ automatically fetches NVIDIA's official CUDA 12.9 NVRTC runtime (~76 MB on Windows, SHA-256 verified) and seamlessly falls back to built-in Vulkan if offline. On **macOS Apple Silicon** and **Linux ARM64**, TurnQ automatically downloads a pinned Metal/Vulkan `llama.cpp` build if `llama-server` is not already on `PATH`.

The same from the shell:

```sh
turnq install kern@9B
turnq install kern@35B
turnq install kern@35B --quant UD-Q4_K_XL
turnq engine install
```

`turnq install --list` shows the available KERN models. Patch cartridges are not pulled or built during install; if a project explicitly needs one, pull it by name with `turnq pull SLUG`.

## GGUF file

Choose **GGUF file** and enter the path to a GGUF chat model. On Windows x64 and Linux x64, TurnQ runs supported GGUF models directly with its built-in RustingStrata engine (`provider = "strata"`). On macOS Apple Silicon and Linux ARM64 (or when you pass `--engine llama-server`), TurnQ uses `llama-server` from `PATH` or downloads a pinned `llama.cpp` build automatically.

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
