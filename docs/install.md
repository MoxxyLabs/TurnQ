# Install TurnQ

TurnQ's release installers put a single executable in your user directory. They verify the release archive against `SHA256SUMS` before replacing a previous installation. You can run them without administrator privileges.

The shell installer looks up the latest stable release when you omit the version; for a prerelease, pass the full tag, including the leading `v`. The Windows installer does the same and takes the newest prerelease while there is no stable release. The examples that set `version` look up the newest release tag and download the installer from the matching source tag. To install another release, set `version` to its tag.

After installing, run `turnq` in a terminal to [set up a model](setup.md). On Windows x64 and Linux x64, TurnQ ships with its own built-in inference engine (powered by RustingStrata, with CUDA, Vulkan, and CPU support) so you do not need to install Ollama or llama.cpp separately. On macOS (Apple Silicon and Intel) and ARM64 Linux, TurnQ runs models with Metal/CPU `llama-server` from llama.cpp. TurnQ also uses `rtk` (when installed) to compact noisy shell output. Homebrew installs both `llama.cpp` and `rtk` together with TurnQ. With the shell installer on macOS, install `llama.cpp` (`brew install llama.cpp`) and optionally install `rtk`. To try changes made after the last release, [build the current checkout](../README.md#build-and-contribute).

## Homebrew (macOS and Linux)

Install TurnQ directly from the official MoxxyLabs Homebrew tap (pre-built binaries for Apple Silicon, Intel macOS, ARM64 Linux, and x86-64 Linux):

```sh
brew install moxxylabs/tap/turnq
```

To build the latest `main` branch:

```sh
brew install --HEAD moxxylabs/tap/turnq
```

Upgrade later with `brew upgrade moxxylabs/tap/turnq` and uninstall with `brew uninstall turnq`.

## Linux and macOS (shell installer)

TurnQ provides binaries for x86-64 and ARM64 macOS and glibc-based Linux. The installer uses `curl`, `tar`, and either `sha256sum` or `shasum`.

```sh
version=$(curl -q --proto '=https' --proto-redir '=https' --fail --silent --show-error --location \
  'https://api.github.com/repos/MoxxyLabs/TurnQ/releases?per_page=1' \
  | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')
curl -q --proto '=https' --proto-redir '=https' --fail --location \
  --output install.sh "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.sh"
```

Review `install.sh`, then run it.

```sh
sh ./install.sh --version "$version"
"$HOME/.local/bin/turnq" --version
```

To choose a different location, add `--install-dir "path/to/bin"`. Add your install directory to your shell's `PATH` to run `turnq` by name.

## Windows

TurnQ provides an x64 Windows binary. Paste this into PowerShell or the Command Prompt:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/MoxxyLabs/TurnQ/main/install.ps1 | iex"
```

It installs the newest release into `%LOCALAPPDATA%\TurnQ\bin` and adds that directory to your user `Path`, so `turnq` works by name in a new terminal. It needs no administrator rights, writes nothing to the current folder, and uses `curl.exe`, which Windows 10 and 11 include.

To review the installer first, or to pick the release or the directory, download it to your temporary folder and run it from there.

```powershell
$version = (curl.exe -fsSL 'https://api.github.com/repos/MoxxyLabs/TurnQ/releases?per_page=1' | Out-String | ConvertFrom-Json)[0].tag_name
curl.exe -q --proto '=https' --proto-redir '=https' --fail --location --output "$env:TEMP\turnq-install.ps1" "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.ps1"
powershell -NoProfile -ExecutionPolicy RemoteSigned -File "$env:TEMP\turnq-install.ps1" -Version $version
& "$env:LOCALAPPDATA\TurnQ\bin\turnq.exe" --version
```

To choose a different location, add `-InstallDir 'path\to\bin'`. `-NoPathUpdate` leaves `Path` alone.

### The built-in engine on Windows and Linux x64

On Windows x64 and Linux x64, TurnQ compiles its own local inference engine (powered by RustingStrata by Vasyl Trefilov) directly into the `turnq` executable. No separate server installation is required.

- **NVIDIA GPUs:** On the first run, TurnQ downloads NVIDIA's official CUDA 12.9 NVRTC runtime (~76 MB on Windows, ~90 MB on Linux, SHA-256 verified) if no local CUDA Toolkit is installed, and caches compiled kernels locally. If you are offline, TurnQ automatically falls back to Vulkan. You can also pre-fetch it anytime with `turnq engine install nvrtc`.
- **AMD and Intel GPUs:** TurnQ uses its built-in Vulkan backend automatically with no extra runtime downloads.
- **6 GB+ VRAM hybrid MoE:** For `KERN-35B` (`Qwen4-35B-A3B`), TurnQ keeps hot experts and KV cache on your GPU and runs overflow experts in parallel on the CPU, so cards from 6 GB VRAM (with 16 GB+ system RAM) up to 24–32 GB+ run `KERN-35B` directly.
- **Optional external `llama.cpp`:** Profiles that explicitly set `provider = "llama.cpp"` and `engine = "llama-server"` are still supported. On Windows, `turnq engine install cuda`, `turnq engine install vulkan`, or `turnq engine install cpu` downloads a pinned `llama.cpp` build into `%LOCALAPPDATA%\TurnQ\engine`.

### Git for Windows

Install [Git for Windows](https://git-scm.com/download/win) before you let a model work on code. Models write POSIX commands (`ls`, `grep`, `sed`), and TurnQ runs them in Git Bash when it is installed. Without it commands run in `cmd.exe` and many of them fail. `turnq doctor` shows which shell is in use.

### Terminal

Use Windows Terminal, the default on Windows 11, or the terminal in VS Code. The classic console window works with plain symbols. Shift+Enter adds a line, because Windows terminals keep Alt+Enter for full screen. Pasted text keeps its line breaks and is never sent on its own. Alt+V attaches an image from the clipboard.

## Upgrade or uninstall

`turnq update` installs the newest release in place, on Windows too. With Homebrew it runs `brew upgrade`. You can also rerun the same installer: use the same install directory and choose the desired release tag, or omit the version to install the default release. If you use an optional `llama.cpp` profile on Windows, `turnq doctor` says when `turnq engine install` has a newer `llama.cpp` build to fetch.

To uninstall, delete `turnq` or `turnq.exe` from that directory. On Windows also delete `%LOCALAPPDATA%\TurnQ` (engine and models), `%APPDATA%\TurnQ` (configuration) and `%USERPROFILE%\.turnq` (sessions and logs).
