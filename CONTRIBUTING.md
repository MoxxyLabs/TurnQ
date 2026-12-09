# Contributing to TurnQ

For a CLI change, describe the user-visible behaviour and how to reproduce it.

Run the public checks from a fresh checkout. They require Rust 1.85 or newer with rustfmt and Python 3.11 or newer.

```sh
cargo fmt --all -- --check
cargo fetch --locked
cargo check --workspace --all-targets --locked --offline
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
TURNQ_BIN="$PWD/target/release/turnq" python3 -m unittest discover -s tests -p test_terminal_pty.py
```

## Releasing

Run the **CLI release** workflow on `main` from the Actions tab, or from a terminal:

```sh
gh workflow run release.yml -R MoxxyLabs/TurnQ -f bump=alpha   # 0.1.0-alpha.52 -> 0.1.0-alpha.53
```

`bump` is `alpha` (the default), `patch`, `minor` or `major`. The workflow writes the new version to `Cargo.toml` and `Cargo.lock`, commits `release vX` to `main`, then tests, builds, tags and publishes it. Optional release notes go in `.github/release-notes/vX.md` before you start; without them GitHub generates notes.

To release by hand instead, bump `[workspace.package] version` in `Cargo.toml` and the `turnq-cli` entry in `Cargo.lock`, commit to `main`, then push a matching tag: `git tag -a vX -m "TurnQ vX" && git push origin vX`. With `bump=none`, the workflow releases the version already in `Cargo.toml`.
