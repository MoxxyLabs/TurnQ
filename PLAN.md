# Plan: TurnQ-Seba (lokalny i LAN fork TurnQ)

Bazowy commit upstream: `MoxxyLabs/TurnQ` `v0.1.0-alpha.68` (`1fc782f`)
Stan `development`: `d561069` (zmergowane PR #1 `feat/linux-computer-control`, PR #2 `feat/seba-local-lan`, PR #4 `chore/ci-review`)
Branch roboczy: `feat/local-file-access` (wcześniej `feat/seba-local-lan`)
Remoty: `origin` = `https://github.com/SuperJaba/TurnQ.git`, `upstream` = `https://github.com/MoxxyLabs/TurnQ.git`

## Decyzje projektowe
1. **Foundry / Doc Packs:** zostawiamy w 100% lokalnie (offline BM25 indexer + 18 wbudowanych doc packów) — wycinamy wyłącznie gate `portal::require_foundry_access()` oraz chmurowe `pack pull`/`pack sync`/`list --remote`.
2. **Polityka URL (bez Tailscale na razie):**
   - Domyślnie dozwolone: **loopback** (`localhost`, `127.0.0.0/8`, `::1`), **prywatny LAN** (RFC1918: `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, IPv6 ULA `fc00::/7`, link-local `fe80::/10`, IPv4-mapped) oraz **mDNS `.local`** (np. `macbook-pro.local`).
   - Opcjonalne `allow_remote = true` w profilu dopuszcza zdalne hosty **wyłącznie po `https://`**.
   - Brak specjalnej obsługi Tailscale (`100.64.0.0/10`, `*.ts.net`) na tym etapie.
3. **Środowisko WSL:** `rustup` (stable) zainstalowany w `~/.cargo` (`rustc 1.100.1`).

## Kroki realizacji

- [x] **1. Branch i toolchain**
  - Utworzenie gałęzi `feat/seba-local-lan`.
  - Instalacja Rust stable (`~/.cargo/bin/rustc`, `cargo`).
- [x] **2. Mapowanie zależności rejestru i loopbacka**
  - Loopback sprawdzany w jednym miejscu: `crates/turnq-cli/src/provider.rs` (`Endpoint::new`).
  - Zidentyfikowano 6 współdzielonych helperów z `portal.rs` / `install.rs` używanych przez `mcp`, `models`, `setup`, `doctor`, `repl`.
  - Zidentyfikowano, że `ed25519-dalek` był używany wyłącznie w `portal.rs`.
- [x] **3. Zdjęcie blokady na loopback (LAN + opcjonalne `allow_remote`)**
  - `crates/turnq-cli/src/provider.rs`: `is_private_lan_ip`, `is_local_or_lan_host`, `Endpoint::new_with_policy`, pole `allow_remote: bool` w `Backend::LocalEndpoint`.
  - `crates/turnq-cli/src/config.rs`: pole `allow_remote` (domyślnie `false`) na `Profile`.
  - `crates/turnq-cli/src/setup.rs`: zaktualizowane podpowiedzi URL i walidacja LAN.
  - `crates/turnq-cli/src/provider/tests.rs` & `crates/turnq-cli/src/session.rs`: zaktualizowane testy URL i literały `Backend::LocalEndpoint`.
- [x] **4. Wydzielenie lokalnych helperów**
  - Nowy moduł `crates/turnq-cli/src/local_env.rs`: `home_dir`, `credentials_path`, `default_adapters_dir`, `default_models_dir`, `is_engine_on_path`, `open_browser`, `no_browser_env`.
  - Przepięte importy w `mcp.rs`, `mcp/cli.rs`, `mcp/oauth.rs`, `models.rs`, `doctor.rs`, `setup.rs`, `repl.rs`.
- [x] **5. Wycięcie MoxxyLabs Registry, `login`, `update` i gate'a Foundry**
  - Usunięte pliki: `install.rs`, `update.rs`, `tests/portal_auth_cli.rs` (`portal.rs` przywrócony w PR #1 jako opcjonalny za featurem `portal`).
  - `foundry.rs`: usunięte wywołania `portal::require_foundry_access()` — działa w pełni lokalnie.
  - `main.rs`, `repl.rs`, `setup.rs`, `doctor.rs`, `cli_help.rs`: usunięte komendy `install`, `login`, `logout`, `whoami`, `pull`, `adapter`, `update`, `engine dflash`, `pack pull`, `pack sync`, `pack list --remote` oraz krok KERN w kreatorze `setup`.
  - `crates/turnq-cli/tests/cli.rs` & `foundry_cli.rs`: dostosowane do nowej powierzchni CLI.
- [x] **6. Konfiguracja i zależności**
  - `crates/turnq-cli/Cargo.toml`: `ed25519-dalek` oznaczony jako opcjonalna zależność pod featurem `portal` (`portal = ["dep:ed25519-dalek"]`, domyślnie wyłączony), zaktualizowany opis.
  - `examples/config.toml`: szablony profili pod:
    - `lmstudio` (`http://127.0.0.1:1234/v1` — LM Studio Vulkan przez WSL2 `mirrored`),
    - `macbook` (`http://macbook-pro.local:8080/v1` + `api_key_env` — `llama-server` Metal na M4 Pro 48 GB),
    - `local-gguf` (zarządzany `llama-server` z lokalnym GGUF + opcjonalną LoRA),
    - `remote` (zakomentowany przykład `allow_remote = true` po `https://`).
- [x] **7. Weryfikacja**
  - `cargo test --no-fail-fast` — wszystkie testy jednostkowe i integracyjne zielone (po poprawce 2 asercji na nowe teksty pomocy/błędów w `cli.rs` i `foundry_cli.rs`).
  - `cargo build --release --locked` — binarka `target/release/turnq` (16 MB bez zależności Linux computer control; ~22 MB po PR #1).
  - Smoke test `turnq doctor` (`lmstudio` + `macbook-lan`), `turnq foundry status` (`enabled locally`), usunięte komendy `login`/`install` zwracają `Unknown command`.

## TODO

- [x] **Dostęp do lokalnych plików przez TurnQ**
  - Dodać sposób jawnego udostępniania wybranych plików aplikacji TurnQ i przekazywania ich treści do modelu. Samą ścieżkę model widzi tylko jako tekst; nie ma bezpośredniego dostępu do systemu plików hosta.
  - Zaimplementowane przez `/file` w REPL oraz powtarzalny `--file` dla `turnq run` / `turnq goal` (`crates/turnq-cli/src/attachments.rs`).

## Przydatne komendy

```bash
# Uruchomienie testów
~/.cargo/bin/cargo test --no-fail-fast

# Build release
~/.cargo/bin/cargo build --release --locked

# Szybka diagnostyka po konfiguracji ~/.config/turnq/config.toml
./target/release/turnq doctor
```
