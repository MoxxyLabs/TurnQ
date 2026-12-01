# Public plugin protocol 1.0

A tool plugin is an executable with a UTF-8 TOML manifest. Authors can use any language. The [standalone example](../examples/echo/README.md) implements this protocol. The starter CLI currently ships the example separately from the executable.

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

Use a publisher/name identifier, a semantic package version and a relative entry point within the package directory. The optional `args` field is an array of literal argument strings. A host invokes the executable directly and sets the process working directory to the package directory.

## Transport

Read stdin and write protocol messages to stdout. Flush each reply. Send human-readable logs to stderr. Each line contains one UTF-8 JSON-RPC 2.0 object followed by LF. Escape embedded newlines inside strings. A call has a string or integer `id`; the response echoes it. A response carries one of `result` or `error`. Unknown notifications can be ignored without a reply. This profile does not use batch requests. The example accepts frames up to 1 MiB before the trailing LF. Process EOF closes the session.

## Tool calls

The host first negotiates a common major version. The plugin returns the highest mutually supported minor for that major. An incompatible major is an error. Verify that the returned plugin ID and kinds match the manifest.

| Method | Request `params` | Success `result` |
| --- | --- | --- |
| `initialize` | `{"protocol_major":1,"protocol_minor":0}` | `{"protocol_major":1,"protocol_minor":0,"plugin_id":"turnq/echo","kinds":["tool"]}` |
| `tools/list` | `{}` | `{"tools":[{"name":"echo","description":"Return the supplied text.","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}}]}` |
| `tools/call` | `{"name":"echo","arguments":{"text":"hello"}}` | `{"content":[{"type":"text","text":"hello"}]}` |

A plugin validates arguments before execution. Example error reply:

```json
{"jsonrpc":"2.0","id":3,"error":{"code":-32602,"message":"Expected arguments with one text string"}}
```

The example uses `-32700` for parse errors, `-32600` for invalid requests, `-32601` for unknown methods and `-32602` for invalid parameters. Its application errors are `-32000` for missing initialization, `-32001` for an incompatible protocol, `-32002` for a repeated handshake and `-32003` for an oversized result. A failed initialization may be retried on the same connection.

## Turn event format

Clients consuming TurnQ's specified CLI JSON Lines format can validate these events separately from plugin RPC. The starter binary does not emit turn events yet. Every event has `v`, `turn_id`, `seq` and `type`. For one turn, `seq` starts at zero and increases by one. A `turn.started` event precedes text. Exactly one terminal event closes the turn: `turn.completed`, `turn.cancelled` or `turn.failed`. Consumers should recognize new optional fields.

```jsonl
{"v":1,"turn_id":"t1","seq":0,"type":"turn.started"}
{"v":1,"turn_id":"t1","seq":1,"type":"text.delta","text":"Hello"}
{"v":1,"turn_id":"t1","seq":2,"type":"turn.completed"}
```
