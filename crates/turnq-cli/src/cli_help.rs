//! Top-level CLI help and per-command `--help` pages.

pub const PRIMARY_HELP: &str = "\
TurnQ | Local chat and coding terminal for KERN models

Chat:
  turnq                              Start a chat (the first run sets up a model)
  turnq run PROMPT                   Answer one prompt and exit (pass - to read stdin)
  turnq eval --suite FILE            Evaluate a suite in isolated git worktrees

Models:
  turnq setup                        Add a model with the guided setup
  turnq install kern@35B             Install the KERN Qwen4 bundle for this machine (--list shows all)
  turnq pull SLUG[@VERSION]          Download a signed model or adapter from the registry
  turnq adapter list                 List VELM adapters in the registry
  turnq models [list | rm NAME | prune]

Account:
  turnq login | logout | whoami      Sign in to the MoxxyLabs registry

Engine:
  turnq engine status | stop         Inspect or stop the local llama-server
  turnq doctor                       Check the config, model file, engine and memory
  turnq update                       Install a newer TurnQ release

Options:
  --config FILE       Configuration path (or TURNQ_CONFIG)
  --profile NAME      Model profile (or TURNQ_PROFILE, or default_profile)
  -h, --help          Show this help (turnq COMMAND --help for one command,
                      turnq --help-all for every option)
  -V, --version       Print the version

In the chat, type / to see the commands. /think switches model thinking.";

pub const FULL_HELP: &str = "\
TurnQ | Local chat and coding terminal for KERN models (all commands)

Chat:
  turnq [--config FILE] [--profile NAME]
  turnq run [--config FILE] [--profile NAME] [--think off|low|medium|high|on|auto] [--adapter NAME [--scale N]] [--jsonl] PROMPT
  turnq eval --suite FILE [--repo DIR] [--k 1..8] [--check CMD] [--allow-test-edits] [--adapter NAME [--scale N]] [--think MODE] [--baseline FILE] [--min-net N] [--no-regressions] [--out FILE] [--export-traces FILE] [--json | --jsonl]

Models:
  turnq setup [--config FILE] [--profile NAME]
  turnq install [--list] [SPEC] [--quant Q] [--from-file FILE] [--dir DIR] [--engine PATH] [--no-default]
  turnq pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
  turnq adapter list [--portal URL] [--json]
  turnq adapter pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
  turnq models [list] [--config FILE] [--json]
  turnq models rm|delete NAME [--keep-files] [--config FILE] [--json]
  turnq models prune [--dry-run] [--yes] [--config FILE] [--json]

Account:
  turnq login [--portal URL] [--no-open] [--json]
  turnq logout [--json]
  turnq whoami [--json]

Engine:
  turnq engine status | stop [--json]
  turnq engine dflash [--profile NAME] [--dir PATH] [--json]
  turnq doctor [--config FILE] [--profile NAME] [--json]
  turnq update [check] [--check-only] [--json]

Use `turnq <command> --help` for the options of one command.";

pub fn command_help(command: &str) -> Option<&'static str> {
    match command {
        "setup" => Some(
            "\
Usage: turnq setup [--config FILE] [--profile NAME]

Guided setup for a KERN model sized for this machine's memory, a GGUF file
you already have, or a local OpenAI-compatible server.

Options:
  --config FILE       Configuration file path (or TURNQ_CONFIG)
  --profile NAME      Name for the created profile",
        ),
        "install" => Some(
            "\
Usage: turnq install [--list] [SPEC] [OPTIONS]

Install the recommended KERN bundle (`turnq install kern@35B`: largest published
Qwen4 core that fits this machine's RAM, its CPU Engram shard, and all available
Qwen4 VELM adapters), an individual VELM LoRA adapter, or a custom
`hf:<org>/<repo>:<file.gguf>` artifact and register it atomically in config.toml.

Options:
  --list              Show built-in KERN bundles, models, and VELM adapters
  --quant NAME        Override quant (e.g. UD-IQ4_XS, UD-Q4_K_M, UD-Q5_K_M)
  --from-file PATH    Register a local GGUF file without downloading
  --dir PATH          Target directory for downloaded weights
  --engine PATH       Path to llama-server binary (default: llama-server)
  --profile NAME      Custom profile name
  --no-default        Do not change default_profile
  --config FILE       Configuration file path",
        ),
        "run" => Some(
            "\
Usage: turnq run [OPTIONS] PROMPT

Answer one prompt and exit. Pass `-` to read PROMPT from stdin.

Options:
  --config FILE       Configuration file path
  --profile NAME      Profile name
  --think MODE        off, low, medium, high, on or auto. Overrides the
                      profile for this run
  --adapter NAME      Activate a registered LoRA adapter for this turn
  --scale N           Adapter scale (0..2, default 1)
  --jsonl             Emit versioned JSONL event stream",
        ),
        "eval" => Some(
            "\
Usage: turnq eval --suite FILE [OPTIONS]
       turnq eval FILE [OPTIONS]

Run a JSON or JSONL task suite against a local git repository. Each attempt runs
in an isolated detached git worktree at HEAD so your working tree is never modified.

Options:
  --suite FILE          JSONL or JSON array of tasks ({id, prompt, checks?, allow_test_edits?, repo?})
  --repo DIR            Target git repository path (default: current directory)
  --k N                 Attempts per task (1..8, default 1); picks smallest passing diff
  --check CMD           Extra shell check command to run after each attempt (repeatable)
  --allow-test-edits    Allow patches that modify test files
  --check-timeout SECS  Timeout per check command in seconds (default 180)
  --config FILE         Configuration file path
  --profile NAME        Profile name
  --think MODE          off, low, medium, high, on or auto
  --adapter NAME        Pin a LoRA adapter or `off` for base-only evaluation
  --scale N             Adapter scale (0..2, default 1)
  --baseline FILE       Previous EvalReport JSON for paired McNemar comparison
  --min-net N           Fail if paired net delta (wins - losses) is below N
  --no-regressions      Fail if any task passed in --baseline fails here
  --out FILE            Write full JSON EvalReport to FILE
  --export-traces FILE  Export verified passing patches as chat JSONL for adapter training
  --max-trace-chars N   Max prompt+diff chars per exported trace (default 48000)
  --json                Print full EvalReport JSON to stdout
  --jsonl               Stream one EvalTaskOutcome JSON line per task",
        ),
        "engine" => Some(
            "\
Usage: turnq engine <status|stop|dflash> [OPTIONS]

Inspect or control the persistent local llama-server daemon.

Subcommands:
  status [--json]                     Show live PID, port, context, and RAM recommendation
  stop [--json]                       Stop the resident daemon cleanly
  dflash [--profile NAME] [--dir DIR] Opt-in: attach Apache-2.0 DFlash 2 drafter (1.06 GB)",
        ),
        "doctor" => Some(
            "\
Usage: turnq doctor [--config FILE] [--profile NAME] [--json]

Run read-only, offline diagnostics on config.toml, active profile backend, host RAM
vs context sizing, GGUF/MTP capabilities, llama-server binary, daemon PID, and cached auth.

Options:
  --config FILE       Configuration file path (or TURNQ_CONFIG)
  --profile NAME      Specific profile to inspect
  --json              Emit structured versioned JSON report",
        ),
        "models" => Some(
            "\
Usage: turnq models [list] [--config FILE] [--json]
       turnq models rm|delete NAME [--keep-files] [--config FILE] [--json]
       turnq models prune [--dry-run] [--yes] [--config FILE] [--json]

Inspect disk usage of local GGUF models, VELM LoRA adapters, and drafters,
remove installed models/adapters cleanly from config.toml and managed storage,
or prune unreferenced old versions and partial downloads (*.part).

Safety:
  - `rm` only deletes files inside TurnQ's managed storage (~/.turnq/adapters
    and ~/.local/share/turnq/models); external `--from-file` paths are preserved.
  - `prune` never touches any file referenced by config.toml and refuses to run
    if config.toml is invalid.

Options:
  --keep-files        For `rm`: remove config entries but leave weight files on disk
  --dry-run           For `prune`: show files and space to reclaim without deleting
  -y, --yes           For `prune`: delete without interactive confirmation
  --config FILE       Configuration file path (or TURNQ_CONFIG)
  --json              Emit structured versioned JSON report",
        ),
        "login" | "logout" | "whoami" => Some(
            "\
Usage: turnq login [--portal URL] [--no-open] [--json]
       turnq logout [--json]
       turnq whoami [--json]

Authenticate with MoxxyLabs Portal via RFC 8628 Device Flow.
Local inference never phones home once artifacts are downloaded.",
        ),
        "pull" | "adapter" => Some(
            "\
Usage: turnq pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
       turnq adapter list [--portal URL] [--json]
       turnq adapter pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]

Pull signed KERN base models or VELM LoRA adapters from MoxxyLabs Registry
and register them automatically in config.toml.",
        ),
        "update" => Some(
            "\
Usage: turnq update [check] [--check-only] [--json]

Check for or install a newer TurnQ release.",
        ),
        _ => None,
    }
}
