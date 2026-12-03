# Install TurnQ

TurnQ's release installers put a single executable in your user directory. They verify the release archive against `SHA256SUMS` before replacing a previous installation. You can run them without administrator privileges.

The installers look up the latest stable release when you omit the version. For a prerelease, pass the full tag, including the leading `v`. The examples pin `v0.1.0-alpha.4` and download the installer from the matching source tag.

After installing, run `turnq` in a terminal to [set up a profile](setup.md). To try features added after alpha.4, such as image paste, custom statusline segments and `/compact`, [build the current checkout](../README.md#build-and-contribute).

## Homebrew (macOS and Linux)

Install TurnQ directly from the official MoxxyLabs Homebrew tap (pre-built binaries for Apple Silicon, Intel macOS, ARM64 Linux, and x86-64 Linux):

```sh
brew install moxxylabs/tap/turnq
```

To build the latest `main` branch (including `turnq eval` and `turnq foundry`):

```sh
brew install --HEAD moxxylabs/tap/turnq
```

Upgrade later with `brew upgrade moxxylabs/tap/turnq` and uninstall with `brew uninstall turnq`.

## Linux and macOS (shell installer)

TurnQ provides binaries for x86-64 and ARM64 macOS and glibc-based Linux. The installer uses `curl`, `tar`, and either `sha256sum` or `shasum`.

```sh
version=v0.1.0-alpha.4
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

TurnQ provides an x64 Windows binary. Run the installer in PowerShell with `curl.exe` available.

```powershell
$version = 'v0.1.0-alpha.4'
curl.exe -q --proto '=https' --proto-redir '=https' --fail --location --output install.ps1 "https://raw.githubusercontent.com/MoxxyLabs/TurnQ/$version/install.ps1"
```

Review `install.ps1`, then run it.

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\install.ps1 -Version $version
& "$env:LOCALAPPDATA\TurnQ\bin\turnq.exe" --version
```

To choose a different location, add `-InstallDir 'path\to\bin'`. Add your install directory to your Windows user `Path` to run `turnq` by name.

## Upgrade or uninstall

Rerun the same installer to upgrade. Use the same install directory and choose the desired release tag, or omit the version to install the latest stable release. To uninstall, delete `turnq` or `turnq.exe` from that directory.
