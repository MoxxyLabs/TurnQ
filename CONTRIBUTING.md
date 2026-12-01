# Contributing to TurnQ

For a CLI change, describe the user-visible behaviour and how to reproduce it. For a tool-plugin change, include a request and its expected response.

Run the public checks from a fresh checkout. They require Rust 1.85 or newer with rustfmt and Python 3.11 or newer.

```sh
cargo fmt --all -- --check
cargo fetch --locked
cargo check --workspace --all-targets --locked --offline
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
python3 -m unittest discover -s examples/echo -p 'test_*.py'
```
