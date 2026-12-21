//! Top-level CLI help and per-command `--help` pages.

pub const PRIMARY_HELP: &str = "\
TurnQ | Local chat and coding terminal for KERN models

Chat:
  turnq                              Start a chat (the first run sets up a model)
  turnq --continue (-c)              Continue the most recent saved session
  turnq resume [ID | --last]         Pick or resume a saved session
  turnq sessions [list | rm | clear] List or clean up saved sessions
  turnq run PROMPT                   Answer one prompt and exit (pass - to read stdin)
  turnq goal OBJECTIVE               Run autonomous Goal Mode until verified completion
  turnq eval --suite FILE            Evaluate a suite in isolated git worktrees

Models:
  turnq setup                        Add a model with the guided setup
  turnq install kern@35B             Install the KERN Qwen4 bundle for this machine (--list shows all)
  turnq pull SLUG[@VERSION]          Download a signed model or adapter from the registry
  turnq adapter list                 List VELM adapters in the registry
  turnq models [list | rm NAME | prune]

Tools:
  turnq mcp add NAME -- COMMAND      Connect an MCP server (--url URL for a remote one)
  turnq mcp [list | get | login]     Check MCP servers or sign in to one
  turnq foundry [status | packs | install | index | search]
                                     Local BM25 RAG indexer & curated Doc Packs (0 GPU)
  turnq pack [list | pull | sync | search]
                                     Manage signed Foundry Doc Packs (0 GPU)

Account:
  turnq login | logout | whoami      Sign in to the MoxxyLabs registry

Engine:
  turnq engine status | stop         Inspect or stop the local llama-server
  turnq engine install               Download llama.cpp for this machine (Windows)
  turnq logs [--engine] [-n N]       Show TurnQ or engine diagnostic logs
  turnq doctor                       Check the config, model file, engine and memory
  turnq update                       Install a newer TurnQ release

Options:
  --config FILE       Configuration path (or TURNQ_CONFIG)
  --profile NAME      Model profile (or TURNQ_PROFILE, or default_profile)
  --context TOKENS    Override context window size for this run (e.g. 16k, 32768)
  --yolo              Auto-approve all tool and app access prompts (alias --auto-approve;
                      always enabled in Goal Mode)
  -h, --help          Show this help (turnq COMMAND --help for one command,
                      turnq --help-all for every option)
  -V, --version       Print the version

In the chat, type / to see the commands. /think switches model thinking, /context resizes the context window.";

pub const FULL_HELP: &str = "\
TurnQ | Local chat and coding terminal for KERN models (all commands)

Chat:
  turnq [--config FILE] [--profile NAME] [--context TOKENS] [--yolo] [--continue|-c]
  turnq resume [ID | --last] [--config FILE] [--profile NAME] [--context TOKENS] [--yolo]
  turnq sessions [list | rm ID | clear] [--all] [--json]
  turnq run [--config FILE] [--profile NAME] [--context TOKENS] [--think off|low|medium|high|on|auto] [--adapter NAME [--scale N]] [--candidates 1..8] [--file FILE]... [--yolo] [--goal] [--verify CMD] [--max-iters N] [--max-mins M] [--review] [--jsonl] PROMPT
  turnq goal [--config FILE] [--profile NAME] [--context TOKENS] [--think MODE] [--candidates 1..8] [--verify CMD]... [--max-iters N] [--max-mins M] [--persistent] [--review] [--no-auto-check] [--jsonl] OBJECTIVE
  turnq eval --suite FILE [--repo DIR] [--k 1..8] [--check CMD] [--allow-test-edits] [--context TOKENS] [--adapter NAME [--scale N]] [--think MODE] [--baseline FILE] [--min-net N] [--no-regressions] [--out FILE] [--export-traces FILE] [--json | --jsonl]

Models:
  turnq setup [--config FILE] [--profile NAME]
  turnq install [--list] [SPEC] [--quant Q] [--from-file FILE] [--dir DIR] [--engine PATH] [--no-default]
  turnq pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
  turnq adapter list [--portal URL] [--json]
  turnq adapter pull SLUG[@VERSION] [--portal URL] [--dir PATH] [--no-base] [--json]
  turnq models [list] [--config FILE] [--json]
  turnq models rm|delete NAME [--keep-files] [--config FILE] [--json]
  turnq models prune [--dry-run] [--yes] [--config FILE] [--json]

Tools:
  turnq mcp add NAME [--description TEXT] [--eager] [--env KEY=VALUE]... [--approval auto|prompt] [--config FILE] -- COMMAND [ARGS...]
  turnq mcp add NAME --url URL [--description TEXT] [--eager] [--bearer-token-env-var VAR] [--header \"Name: value\"]... [--client-id ID] [--client-secret-env-var VAR] [--callback-port PORT] [--approval auto|prompt] [--config FILE]
  turnq mcp [list] [--config FILE] [--json]
  turnq mcp get NAME [--config FILE] [--json]
  turnq mcp login | logout NAME [--config FILE]
  turnq mcp remove NAME [--config FILE]
  turnq foundry status | packs [search <QUERY>] | install | uninstall [--purge] [--json]
  turnq foundry index [PATH] [--name NAME] [--no-git] [--json]
  turnq foundry search <QUERY> [--index NAME] [--top-k N] [--json]
  turnq foundry list | remove NAME [--json]
  turnq pack [list [--remote]] | pull SLUG[@VERSION] [--with-lora] | sync [PATH] [--with-lora] | search <QUERY> [--pack NAME] [--json]

Account:
  turnq login [--portal URL] [--no-open] [--json]
  turnq logout [--json]
  turnq whoami [--json]

Engine:
  turnq engine status | stop [--json]
  turnq engine dflash [--profile NAME] [--dir PATH] [--json]
  turnq logs [--engine] [--lines N] [--path] [--clear]
  turnq doctor [--config FILE] [--profile NAME] [--json]
  turnq update [check] [--check-only] [--json]

Use `turnq <command> --help` for the options of one command.";

pub fn command_help(command: &str) -> Option<&'static str> {
    match command {
        "mcp" => Some(
            "\
Usage: turnq mcp add NAME [--description TEXT] [--eager] [--env KEY=VALUE]... [--approval auto|prompt] -- COMMAND [ARGS...]
       turnq mcp add NAME --url URL [--description TEXT] [--eager] [--bearer-token-env-var VAR] [--header \"Name: value\"]...
                     [--client-id ID] [--client-secret-env-var VAR] [--callback-port PORT]
                     [--approval auto|prompt]
       turnq mcp [list] [--json]
       turnq mcp get NAME [--json]
       turnq mcp login | logout NAME
       turnq mcp remove NAME

Connect Model Context Protocol servers. By default, servers load on demand so
unused tool schemas do not consume context or slow down chat startup: the model
sees only each server's name and short description, calls mcp_load when a task
needs that server, and invokes its tools through mcp_call. Set eager = true (or
pass --eager) to connect at startup and expose mcp__NAME__TOOL directly.
Servers are kept under [mcp_servers] in config.toml, where enabled = false turns
one off, description = \"...\" sets the catalog summary, and enabled_tools = [...]
offers only some of its tools. After editing it, /mcp reload applies it to an
open chat; /mcp load NAME and /mcp unload NAME connect or disconnect a server.

TurnQ asks before the model calls a tool, unless the server marks the tool
read-only. Choosing to always allow a server, or adding it with --approval
auto, saves approval = \"auto\" in its entry, and its tools run without asking
from then on. A run without a terminal
cannot ask, so it declines those calls.

list and get start each server, report whether it connected, and show its
tools with the context they take. In a chat, /mcp shows each server's state.

login opens the browser to sign in to a remote server that asks for it
(OAuth), and prints the link too. The token is saved in
~/.turnq/mcp-oauth.json and refreshed on its own. In a chat: /mcp login NAME.
When the server's authorization server does not register clients on its own,
register an OAuth app with it for http://127.0.0.1:PORT/callback and pass
--client-id and --callback-port.

Options:
  --description TEXT               Short summary shown to the model before loading the server
  --eager                          Connect at startup and expose mcp__NAME__TOOL directly
  -e, --env KEY=VALUE              Environment variable for a local server
  --url URL                        URL of a remote server (streamable HTTP, or the older HTTP with SSE)
  --bearer-token-env-var VAR       Send the token in VAR as Authorization: Bearer
  -H, --header \"Name: value\"       Extra HTTP header for a remote server
  --client-id ID                   OAuth client registered for TurnQ
  --client-secret-env-var VAR      That client's secret, read from VAR at sign-in
  --callback-port PORT             Port of the sign-in redirect to 127.0.0.1
  --approval auto|prompt           auto runs the server's tools without asking (default: prompt)
  --config FILE                    Configuration file path (or TURNQ_CONFIG)
  --json                           Machine-readable output for list and get",
        ),
        "foundry" => Some(crate::foundry::help_text()),
        "pack" => Some(
            "\
Usage: turnq pack [list] [--remote] [--portal URL] [--json]
       turnq pack pull SLUG[@VERSION] [--portal URL] [--with-lora] [--json]
       turnq pack sync [PATH] [--portal URL] [--with-lora] [--json]
       turnq pack search <QUERY> [--pack NAME] [--top-k N] [--json]

Manage zero-GPU Foundry Doc Packs (Ed25519-signed registry and local offline cache packs).
Packs auto-match workspace dependencies across package.json, pyproject.toml,
requirements.txt, Cargo.toml, and go.mod with semver awareness.

Options:
  --remote            For `list`: query signed Doc Packs published in the registry
  --with-lora         For `pull` / `sync`: also pull each pack's recommended LoRA adapter
  --pack NAME         For `search`: restrict search to one pack
  --top-k N           For `search`: maximum cards to return (default 5)
  --portal URL        Override MoxxyLabs Registry portal URL
  --json              Machine-readable JSON output",
        ),
        "setup" => Some(
            "\
Usage: turnq setup [--config FILE] [--profile NAME]

Guided setup for a KERN model sized for this machine's memory, a GGUF file
you already have, or an OpenAI-compatible server on this machine or your LAN.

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
  --context TOKENS    Override context window size (e.g. 16k, 32768; alias --ctx)
  --think MODE        off, low, medium, high, on or auto. Overrides the
                      profile for this run
  --adapter NAME      Activate a registered LoRA adapter for this turn
  --scale N           Adapter scale (0..2, default 1)
  --doc-packs MODE    Foundry Doc Packs: auto, off, or comma-separated names (e.g. vitest3,zod4)
  --nav-mode MODE     Code navigation mode for read_file/grep_files: smart (default) or legacy
  --candidates N      Run N isolated git-worktree candidates (1..8, default 1) and pick the
                      winner with Verifier v2 (4,096/256 sanitized pairwise judge)
  --file FILE         Attach a local text file to the prompt (repeatable)
  --goal              Run in autonomous Goal Mode until verified completion (YOLO auto-approve always on)
  --yolo              Auto-approve all tool and app access prompts (alias --auto-approve)
  --verify CMD        Shell check command that must exit 0 before finishing (repeatable)
  --max-iters N       Maximum autonomous iterations (default 100, 0 = unlimited)
  --max-mins M        Wall-clock time limit in minutes (default 240, 0 = unlimited)
  --review            Enable optional independent fresh-context diff review pass
  --no-auto-check     Skip auto-detected project checks
  --jsonl             Emit versioned JSONL event stream",
        ),
        "goal" => Some(
            "\
Usage: turnq goal [OPTIONS] OBJECTIVE

Run an autonomous long-horizon goal until every criterion is verified complete.
YOLO mode (auto-approve for all tool and app access prompts) is always enabled
while Goal Mode is running. Use `-` to read OBJECTIVE from stdin.

Options:
  --config FILE       Configuration file path
  --profile NAME      Profile name
  --context TOKENS    Override context window size (e.g. 32k, 131072; alias --ctx)
  --think MODE        off, low, medium, high, on or auto
  --adapter NAME      Activate a registered LoRA adapter
  --scale N           Adapter scale (0..2, default 1)
  --candidates N      Run N isolated git-worktree candidates (1..8, default 1) and pick the
                      winner with Verifier v2 (4,096/256 sanitized pairwise judge)
  --verify CMD        Shell command that must exit 0 before completion (repeatable)
  --max-iters N       Maximum autonomous iterations (default 100, 0 = unlimited)
  --max-mins M        Wall-clock time limit in minutes (default 240, 0 = unlimited)
  --persistent        Run without budgets, for work that takes days: engine errors are
                      retried, an iteration ends after 150 model steps, and a stall is
                      rewound (files and conversation) before it stops the goal.
                      --max-iters and --max-mins still apply when given
  --review            Enable optional independent fresh-context diff review pass
  --no-auto-check     Disable auto-detected workspace checks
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
  --check-timeout SECS        Timeout per check command in seconds (default 180)
  --max-steps N               Cumulative model-step cap per attempt (1..500)
  --max-generated-tokens N    Cumulative generated-token cap per attempt
  --doc-packs MODE            Foundry Doc Packs: off (eval default), auto, or comma-separated names
  --nav-mode MODE             Code navigation mode: smart (default) or legacy (AST outlines + symbol reads)
  --paired ARM_A,ARM_B        Run counterbalanced paired ABBA evaluation (LoRA aliases, docpacks:off,docpacks:auto, or nav:legacy,nav:smart)
  --order abba|baab           Interleaving schedule for --paired (default abba)
  --require-complete-pairs    Fail if task sets differ or any paired attempt hits an infra error
  --config FILE               Configuration file path
  --profile NAME              Profile name
  --context TOKENS            Override context window size (e.g. 16k, 32768; alias --ctx)
  --think MODE                off, low, medium, high, on or auto
  --adapter NAME              Pin a LoRA adapter or `off` for base-only evaluation
  --scale N                   Adapter scale (0..2, default 1)
  --baseline FILE             Previous EvalReport JSON for paired McNemar comparison
  --min-net N                 Fail if paired net delta (wins - losses) is below N
  --no-regressions            Fail if any task passed in --baseline fails here
  --out FILE                  Write full JSON EvalReport to FILE
  --attempts-out FILE         Write every attempt outcome (pass and fail) as JSONL
  --export-traces FILE        Export verified passing multi-turn traces as JSONL
  --export-trajectories FILE  Export ALL attempts (pass and fail) with full multi-turn messages
  --max-trace-chars N         Max serialized chars per exported trace (default 48000)
  --json                      Print full EvalReport JSON to stdout
  --jsonl                     Stream one EvalTaskOutcome JSON line per task",
        ),
        "engine" => Some(
            "\
Usage: turnq engine <status|stop|install|dflash> [OPTIONS]

Inspect or control the persistent local llama-server daemon.

Subcommands:
  status [--json]                     Show live PID, port, context, and RAM recommendation
  stop [--json]                       Stop the resident daemon cleanly
  install [cuda|vulkan|cpu] [--json]  Windows: download llama.cpp and use it as the engine.
                                      Without a build, picks the one for the graphics card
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
        "logs" => Some(
            "\
Usage: turnq logs [--engine] [--lines N] [--path] [--clear]

Read TurnQ's diagnostic and crash log (~/.turnq/turnq.log, rotated at 5 MiB)
or the local llama-server log (~/.turnq/engine.log).

Options:
  --engine            Read llama-server's engine.log instead of turnq.log
  -n, --lines N       Number of trailing lines to show (default 100)
  --path              Print the resolved log file path and exit
  --clear             Delete turnq.log and its rotated backup",
        ),
        "resume" => Some(
            "\
Usage: turnq resume [ID | --last] [--config FILE] [--profile NAME] [--context TOKENS] [--yolo]
       turnq --continue (-c) [--config FILE] [--profile NAME] [--context TOKENS] [--yolo]

Resume a saved conversation from ~/.turnq/sessions/. With no ID in a terminal,
opens the session picker. Pass an ID (or unique prefix/suffix) or --last to
resume directly.",
        ),
        "sessions" => Some(
            "\
Usage: turnq sessions [list] [--all] [--json]
       turnq sessions rm|delete ID [--json]
       turnq sessions clear [--json]

Inspect or delete saved TurnQ chat sessions (~/.turnq/sessions/).

Options:
  -a, --all           Show sessions from every directory (default: current directory first)
  --json              Emit machine-readable JSON",
        ),
        _ => None,
    }
}
