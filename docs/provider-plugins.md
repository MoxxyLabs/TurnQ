# Process provider plugins

TurnQ supports separately distributed text providers over JSON-RPC 2.0 on stdio. A provider author can implement the protocol in any language and ship a `turnq-plugin.toml` manifest with the executable. Adding a provider requires a profile and an installed plugin package. The [Echo provider](../examples/provider-echo/) is a working diagnostic example.

## Configure a provider

```toml
schema = 1

[profiles.example]
provider = "plugin"
manifest = "/path/to/provider/turnq-plugin.toml"
model = "deployment-id"
```

Relative manifest paths resolve from the configuration file's directory. The profile model must match an ID returned by `provider/models`. Set `context_tokens` and `max_output_tokens` for the deployment. Set `temperature`, `seed` or `include_usage` only when the selected model advertises support.

```sh
turnq run --config ./config.toml --profile example --jsonl "Hello"
```

Configure packages you trust. The entrypoint runs with your OS permissions and determines where it sends messages. TurnQ treats its destination as remote for history consent. The default profile and standard profile selection rules still apply. Use an explicit profile for a provider plugin when reading a prompt from stdin.

## Manifest and session

Follow the [shared manifest and stdio transport](protocol.md) with `kinds = ["provider"]`. The host launches one process per generation and completes `initialize` before discovery. `initialize` returns the negotiated version, the manifest's `plugin_id`, and `kinds = ["provider"]` in JSON array form.

| Method | Request `params` | Success `result` |
| --- | --- | --- |
| `provider/models` | `{}` | `{"models":[{"id":"deployment-id"}]}` |
| `provider/capabilities` | `{"model":"deployment-id"}` | `{"stream_text":true,"temperature":false,"seed":false,"usage":false}` |
| `provider/start` | See the request below. | `{"accepted":true,"turn_id":"t1"}` |
| `provider/cancel` | `{"turn_id":"t1"}` | `{"cancelled":true}` |

Model IDs are nonempty unique strings. `stream_text` is required. The optional boolean capabilities default to `false`. Protocol 1.0 supports text messages and generation settings. Provide a JSON-RPC error with an integer `code` and string `message` if you reject a request.

### Generation request

```json
{"jsonrpc":"2.0","id":4,"method":"provider/start","params":{"turn_id":"t1","model":"deployment-id","messages":[{"role":"user","content":"Hello"}],"max_tokens":256,"include_usage":false}}
```

`messages` is the ordered text conversation with `system`, `user` and `assistant` roles and string `content`. `turn_id` identifies the turn. Respect `max_tokens` when supplied. The current CLI supplies a positive maximum from the profile. Optional `temperature` and `seed` appear only when requested. A provider may add usage statistics to `turn.completed` when `include_usage` is `true`. Tool calls, adapters and multimodal messages are outside the 1.0 provider interface.

### Stream and cancellation

Write and flush the `provider/start` acknowledgement before the first event. Emit events as `provider/event` notifications without an `id`. Repeat the start request's `turn_id` and start `seq` at `0`. Increment `seq` by one on each notification.

```jsonl
{"jsonrpc":"2.0","id":4,"result":{"accepted":true,"turn_id":"t1"}}
{"jsonrpc":"2.0","method":"provider/event","params":{"turn_id":"t1","seq":0,"type":"text.delta","text":"Hel"}}
{"jsonrpc":"2.0","method":"provider/event","params":{"turn_id":"t1","seq":1,"type":"text.delta","text":"lo"}}
{"jsonrpc":"2.0","method":"provider/event","params":{"turn_id":"t1","seq":2,"type":"turn.completed"}}
```

Send exactly one terminal event. `turn.completed` may include a `usage` object when requested. `turn.failed` reports a generation failure and `turn.cancelled` reports cancellation. The host generates its own CLI `turn.started` event, maps the streamed text and terminal result to its own CLI sequence numbers, and closes the process on termination. An invalid frame, a missing terminal event, or an unexpected turn ID or sequence number fails the turn.

Keep reading stdin while generating so `provider/cancel` can interrupt an active turn. For the matching active turn, stop generation, emit `turn.cancelled`, and respond with `{"cancelled":true}`. Reply `{"cancelled":false}` if that turn has already ended. On local cancellation TurnQ gives the provider up to 200 ms to reply, then terminates the process.

The host limits frames to 1 MiB, each discovery call and start acknowledgement to five seconds, text output to 16 MiB, an idle stream to 120 seconds, and a stream as a whole to five minutes. Flush each frame promptly and keep human diagnostics on stderr. TurnQ uses a bounded queue and can block a provider that writes faster than the CLI can consume output.
