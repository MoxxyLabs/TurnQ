# Copilot instructions

## Project shape

TurnQ-Seba is a Rust CLI fork for local and LAN model servers and locally managed GGUF models. Use `README-SEBA.md` for fork-specific setup and endpoint policy; upstream `README.md` and `CONTRIBUTING.md` may describe removed registry/KERN flows.

The Cargo workspace builds one binary crate, `crates/turnq-cli`; `toolkit/` is excluded. `main.rs` owns command dispatch and argument parsing, while `cli_help.rs` contains the user-facing help strings. The CLI parser is hand-written rather than derive-based.

## Architecture

- `config.rs` parses strict TOML (`deny_unknown_fields`), resolves profile/model/adapter paths relative to the config file, and converts profiles into `provider::Backend`.
- `provider.rs` owns backend validation, OpenAI-compatible requests, endpoint URL policy, and the connection to the managed `llama-server` lifecycle in `provider/`.
- `session.rs` coordinates generation, conversation history, context compaction, tools, and session state. `repl.rs` provides the interactive chat; `main.rs` wires one-shot, goal, and evaluation runs into the same session machinery.
- `events.rs` centralizes terminal/plain/JSONL output and tool-approval decisions. MCP servers are managed in `mcp.rs`; built-in coding tools live in `coding_tools.rs`.
- `foundry.rs` handles local repository indexing and `foundry_packs.rs` handles bundled/local Doc Packs. `config_store.rs` is the shared persistence layer for configuration changes.

## Contracts to preserve

- Route config mutations through `config_store::update`: it locks the file, parses and validates the candidate configuration before writing atomically. Do not write `config.toml` directly from a feature.
- Keep endpoint allow/deny decisions centralized in `provider::Endpoint::new_with_policy`, with profile mapping in `config.rs`. If changing this policy, update provider tests and `examples/config.toml`; see `README-SEBA.md` for the intended defaults.
- Preserve the separation between MCP read-only permission and approval settings: `approval = "auto"` or YOLO must not bypass read-only restrictions in batch/eval/candidate sessions.
- Built-in coding-tool paths are confined to the active workspace. CLI integration tests set a temporary working directory and invoke the compiled binary through `CARGO_BIN_EXE_turnq`.
- When changing a command, keep `main.rs` dispatch/parsing, `cli_help.rs` help text, and CLI integration tests in sync.

## Build and verification

CI uses Rust 1.85.1 with `rustfmt` and Python 3.12. Run the same Cargo checks from the repository root:

```sh
cargo fmt --all -- --check
cargo fetch --locked
cargo check --workspace --all-targets --locked --offline
cargo test --workspace --locked --offline
cargo build --workspace --release --locked --offline
```

Run one integration test by target and exact test name:

```sh
cargo test -p turnq-cli --test foundry_cli foundry_works_locally_without_login -- --exact
```

Linux CI also exercises terminal startup, release scripts, and the POSIX installer:

```sh
TURNQ_BIN="$PWD/target/release/turnq" python3 -m unittest discover -s tests -p test_terminal_pty.py
python3 -m unittest discover -s tests -p test_release.py
python3 -m unittest discover -s tests -p test_install_sh.py
```

The PowerShell installer test runs on Windows with `./tests/test_install_ps1.ps1`.
