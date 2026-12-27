# Set up TurnQ

Run `turnq` in a terminal. When there is no configuration yet, TurnQ opens setup, saves a profile and opens the chat. Run `turnq setup` to add another model later, or choose **Add a model…** under `/model` in the chat.

Use the arrow keys to choose, Enter to continue, Esc to go back and Ctrl+C to cancel. Nothing is written until you confirm the review screen.

## KERN

Choose **KERN**, then pick the `Qwen4-35B-A3B` quant sized for your machine's unified memory (or the small `KERN-9B` on 16 GB machines). Setup shows the memory it detected and recommends the model and context size that fit.

| Host RAM | Model & Quant | Core + Engram (CPU `--ple`) | Default Context | Notes |
| --- | --- | --- | --- | --- |
| 48 GB+ | `kern@35B` `UD-Q5_K_M` | 25.2 GB + 14.3 GB | 64K | Bounded thinking (`1024`), `--cache-ram 4096` |
| 36 GB | `kern@35B` `UD-Q4_K_M` | 22.0 GB + 10.7 GB | 64K | Bounded thinking (`1024`), `--cache-ram 4096` |
| 32 GB | `kern@35B` `UD-IQ4_XS` | 19.1 GB + 10.7 GB | 64K | Verified flagship; `UD-Q3_K_XL` (18.0 GB) adds +1 GB headroom |
| 24 GB | `kern@35B` `UD-Q2_K_XL` | 15.1 GB + 10.7 GB | 32K | Tight on memory: one session, `--cache-ram 1024` |
| 16 GB | `kern@9B` `Q4_K_M` | 5.5 GB, no Engram | 32K | Small `Qwen3.5-9B` with its MTP head for faster decoding, `--cache-ram 1024` |

The table is for Apple silicon, where the graphics processor shares the system memory. On a PC with a graphics card that has its own memory, TurnQ counts both:

- A model that fits the card entirely runs on the card. A 24 GB card gets `UD-IQ4_XS` with 16 GB of RAM or more, and a 32 GB card holds the larger models.
- When no model fits the card, `UD-IQ4_XS` is shared between the card and system memory. That takes about 24 GB of RAM with an 8 or 12 GB card, and 16 GB of RAM with a 16 GB card. The part outside the card runs on the processor, so replies are slower than on a card that holds the model.
- Without a graphics card the table applies as it is, and the model runs on the processor.

TurnQ detects NVIDIA cards and AMD or Intel cards with their own memory on Windows. On Linux it sizes by system memory. `--quant` picks a model yourself, and `turnq doctor` shows what TurnQ detected.

**Download from MoxxyLabs Registry** opens a browser sign-in once and downloads the model. TurnQ checks the file against its published SHA-256 before using it. **Use a GGUF file already saved on this computer** registers a copy you already have.

The same from the shell:

```sh
turnq login
turnq install kern@35B
turnq install kern@35B --quant UD-Q4_K_M
turnq install kern@35B:nextjs16
turnq install kern@35B --from-file ./Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

`turnq install kern@35B` is a one-line bundle installer: it picks the largest published Qwen4 core that fits your machine's memory, pulls its CPU Engram shard, and installs all available Qwen4 VELM adapters onto the profile. Re-running it reuses verified cached weights and pulls any newly published adapters. Patch cartridges are not part of it, because each builds its own copy of the model file. Add one with `turnq pull SLUG` when a project needs it.

`turnq install --list` shows the models and the VELM LoRA adapters. `turnq pull SLUG[@VERSION]` downloads any signed model or adapter from the registry by its name. Pulling an adapter also downloads the base model it needs and adds a profile for it. A base published in two parts, such as Qwen4, comes with both. Of the Qwen4 variants TurnQ takes the largest that fits the machine's memory. When none fits, it downloads only the adapter and says how much memory the base needs. `turnq whoami` shows the signed-in account and `turnq logout` removes the saved sign-in.

## GGUF file

Choose **GGUF file** and enter the path to a GGUF chat model. TurnQ uses `llama-server` from `PATH`. If it is missing, setup on Windows downloads it, and on macOS and Linux setup asks for its location. Install it there with `brew install llama.cpp` or from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases).

## A running Ollama

When Ollama is running, setup lists its chat models first. Choose one and the chat opens, with no account, no download and no engine to install. TurnQ finds the server through `OLLAMA_HOST`, the way Ollama does.

Ollama sizes the context per model, and a request through its OpenAI-compatible API cannot change it. With less than 24 GiB of graphics memory its default is 4,096 tokens, and a longer prompt is cut without an error. So setup adds a variant of the model to Ollama with a context sized to this machine's memory, up to 32K. The variant is named with `-turnq` (`qwen3:14b` becomes `qwen3-turnq:14b`), shares the model's files and takes no extra disk space. `ollama rm qwen3-turnq:14b` removes it.

A model that Ollama reports as able to call tools gets TurnQ's coding tools. Any other opens as a plain chat.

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
