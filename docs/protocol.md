# Public plugin protocol 1.0

A TurnQ plugin is an executable with a UTF-8 TOML manifest. Authors can use any language. The [Echo example](../examples/echo/README.md) implements the tool protocol.

## Manifest

Place the executable and `turnq-plugin.toml` in the same plugin package:

```toml
schema = 1
id = "turnq/echo"
version = "0.1.0"
protocol_major = 1
protocol_minor = 0
entrypoint = "./echo.py"
kinds = ["tool"]
```

Use a lowercase `publisher/name` identifier with letters, digits, dots and dashes. Each segment starts and ends with a letter or digit. Supply a semantic package version and a relative entry point within the package directory. The optional `args` field is an array of literal argument strings. TurnQ resolves the entry point within the package and sets the process working directory to the package directory. Manifests may be up to 64 KiB. On macOS and Linux, TurnQ invokes the executable directly. On Windows, TurnQ supports native `.exe` files and uses Python 3 from trusted absolute `PATH` entries for `.py` files.

Select a trusted manifest explicitly to list or call its tools. Loading a manifest for `turnq plugin list` verifies the manifest without starting its executable. Each tool command opens its own process. Plugins run with the operating-system permissions of the TurnQ user. TurnQ passes the absolute entries from `PATH` and, on Windows, `SystemRoot`. The plugin can access files and the network with the user's permissions.

## Transport

Read stdin and write protocol messages to stdout. Flush each reply. Send human-readable logs to stderr when testing a plugin directly. Each line contains one UTF-8 JSON-RPC 2.0 object followed by LF. Escape embedded newlines inside strings. A call has a string or integer `id`, which the response echoes. A response carries one of `result` or `error`. Unknown notifications can be ignored without a reply. This profile does not use batch requests. TurnQ accepts frames up to 1 MiB before the trailing LF and discards plugin stderr. Initialization has a 5-second deadline. Listing tools and calling a tool each have a 30-second deadline. TurnQ closes the process when the command finishes or the invocation fails. Process EOF closes the session.

## Tool calls

The host first negotiates a common major version. The plugin returns the highest mutually supported minor for that major. An incompatible major is an error. Verify that the returned plugin ID and kinds match the manifest.

| Method | Request `params` | Success `result` |
| --- | --- | --- |
| `initialize` | `{"protocol_major":1,"protocol_minor":0}` | `{"protocol_major":1,"protocol_minor":0,"plugin_id":"turnq/echo","kinds":["tool"]}` |
| `tools/list` | `{}` | `{"tools":[{"name":"echo","description":"Return the supplied text.","read_only":true,"input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}}]}` |
| `tools/call` | `{"name":"echo","arguments":{"text":"hello"}}` | `{"content":[{"type":"text","text":"hello"}]}` |

Set the optional `read_only` field to `true` for a tool that performs no writes or other side effects. TurnQ offers read-only tools from explicitly enabled plugins to models that support tool calls. Other tools can be called explicitly with `turnq tool call`. The plugin validates the arguments before execution. An invalid argument response can look like this.

```json
{"jsonrpc":"2.0","id":3,"error":{"code":-32602,"message":"Expected arguments with one text string"}}
```

The example uses `-32700` for parse errors, `-32600` for invalid requests, `-32601` for unknown methods and `-32602` for invalid parameters. Its application errors are `-32000` for missing initialization, `-32001` for an incompatible protocol, `-32002` for a repeated handshake and `-32003` for an oversized result. A failed initialization may be retried on the same connection.

## Provider plugins

A provider plugin uses the same manifest, process and JSON-RPC framing conventions with `kinds = ["provider"]`. The provider API also streams notifications. See the [provider plugin protocol](provider-plugins.md) for methods, event order and configuration.

## Extension plugins

An extension plugin declares `extension` in its manifest kinds and uses the same handshake. It can add custom commands and transform prompts when enabled for a profile. See the [slash action and prompt hook protocol](extensions.md).

Profiles can replace the bundled subagent planner, task checklist extension and vault request policy. Their methods use the same handshake. [Subagent planner RPC](subagents.md#replace-the-bundled-plugin) · [Task checklist RPC and update event](tasklist.md#model-and-plugin-interfaces) · [Vault request policy](interactive-input.md#configuration-and-model-interfaces)

## Conversation compaction

The profile plugin inventory (`turnq plugin list`) marks the built-in with `bundled: true` and a null manifest path. By default, profiles use the bundled offline extension `turnq/compact` for manual and automatic compaction. Select a replacement by setting `compaction_plugin = "plugins/my-compact/turnq-plugin.toml"` inside the profile table. Paths resolve from the configuration file. The selected extension receives earlier conversation content when the user runs `/compact` or when a request would overflow the profile budget.

The host negotiates the ordinary `extension` handshake and invokes `context/compact` once. The request contains chronological excerpts of completed messages, with role and text. Tool calls contribute their names, and image blocks become text markers. For large inputs the host bounds each excerpt and retains the first and most recent messages (up to 512 total). A plugin returns a nonempty plain-text summary. Fit the summary within `max_summary_bytes`, measured as UTF-8 bytes after JSON string escaping, excluding the enclosing quotes. The host checks the size again against the actual model input budget.

```jsonl
{"jsonrpc":"2.0","id":2,"method":"context/compact","params":{"messages":[{"role":"user","text":"Use SQLite for the prototype."},{"role":"assistant","text":"I will use a local SQLite database."}],"max_summary_bytes":120}}
{"jsonrpc":"2.0","id":2,"result":{"summary":"Use a local SQLite database for the prototype."}}
```

The host inserts the summary as user-level historical context, retains whole recent turns and sends the current turn intact. After a successful turn that shortened history, the host emits one `context.compacted` event immediately before `turn.completed`. The two estimates count retained conversation history immediately before and after compaction, excluding the current turn, system instructions, tool definitions and output reserve. `images_removed` counts image blocks from older turns replaced by the summary. Failed and cancelled turns keep their original history. Manual `/compact` reports its result directly in chat.

```jsonl
{"v":1,"turn_id":"t9","seq":5,"type":"context.compacted","before_estimated_tokens":6820,"after_estimated_tokens":3110,"images_removed":1}
```

The REPL reports a failed plugin invocation or invalid reply as `compaction_error`.

## Turn event format

Clients consuming TurnQ's CLI JSON Lines format can validate these events separately from plugin RPC. Every event has `v`, `turn_id`, `seq` and `type`. For one turn, `seq` starts at zero and increases by one. `turn.started` opens the turn. Exactly one terminal event closes it, either `turn.completed`, `turn.cancelled` or `turn.failed`. Consumers should tolerate additional event types and optional fields.

```jsonl
{"v":1,"turn_id":"t1","seq":0,"type":"turn.started"}
{"v":1,"turn_id":"t1","seq":1,"type":"text.delta","text":"Hello"}
{"v":1,"turn_id":"t1","seq":2,"type":"turn.completed"}
```

### Reasoning events

When a profile enables `include_reasoning` and the provider supplies reasoning, TurnQ can emit these optional events in the same sequence as the rest of the turn.

| Event | Additional fields | Meaning |
| --- | --- | --- |
| `reasoning.started` | None | The provider reported a reasoning phase. A phase can have no readable text. |
| `reasoning.delta` | `text` string | A chunk from a structured, readable reasoning field on a compatible backend. |
| `reasoning.summary` | `text` string | A chunk of the provider's published reasoning summary or summarized thinking. |

Managed llama.cpp and generic OpenAI-compatible endpoints can expose structured `reasoning_content` or `reasoning` text as `reasoning.delta`. This can arrive without a `reasoning.started` event. OpenAI Responses and the Claude API can emit a reasoning phase and summary chunks on supported models. Codex CLI can emit a phase and a published summary. Claude Code reports reasoning activity only. Demo and process provider plugins currently stream without reasoning events. Availability depends on the configured provider and model. See [native API settings](native-apis.md) and the [CLI provider guide](cloud-cli.md).

```jsonl
{"v":1,"turn_id":"t1","seq":0,"type":"turn.started"}
{"v":1,"turn_id":"t1","seq":1,"type":"reasoning.started"}
{"v":1,"turn_id":"t1","seq":2,"type":"reasoning.summary","text":"I compared both options."}
{"v":1,"turn_id":"t1","seq":3,"type":"text.delta","text":"Use the first option."}
{"v":1,"turn_id":"t1","seq":4,"type":"turn.completed"}
```

Build the answer by concatenating `text.delta` chunks in sequence. Render `reasoning.delta` and `reasoning.summary` in their own view. Plain output contains the answer, and terminal chat keeps reasoning collapsed until opened. TurnQ leaves these reasoning events out of ordinary conversation history.
