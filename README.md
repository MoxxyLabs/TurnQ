<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/turnq-on-dark.svg">
  <img src="assets/turnq-on-light.svg" alt="TurnQ" width="210">
</picture>

# TurnQ

TurnQ is a lightweight command-line harness for on-device language models. This starter provides a Rust CLI with help and version commands, plus a standalone example for tool-plugin authors. Model inference and interactive sessions are not available in this release.

## Build and run

Use Rust 1.85 or newer. From the repository root, run:

```sh
cargo build --release --locked --offline
./target/release/turnq
./target/release/turnq --help
./target/release/turnq --version
```

On Windows the executable is `target\release\turnq.exe`. The current workspace has no external Rust crates.

## Try a tool plugin

The [echo example](examples/echo/) can be started directly and tested with Python 3.11 or newer. The [plugin protocol](docs/protocol.md) specifies how to initialize a plugin, discover its tools and call one.

## Project

See [contributing](CONTRIBUTING.md) and the [MIT license](LICENSE).
