# Echo tool plugin

Install Python 3.11 or newer and add it to `PATH`. Run these commands from the repository root.

```sh
turnq plugin list --plugin examples/echo/turnq-plugin.toml
turnq tool list --plugin examples/echo/turnq-plugin.toml
turnq tool call --plugin examples/echo/turnq-plugin.toml echo '{"text":"Hello from TurnQ"}'
```

Echo returns the string it is given and performs no file writes or network requests. To exercise the protocol directly on any platform with Python, start the example and send these three requests in the same process.

```sh
python3 examples/echo/echo.py <<'JSONL'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocol_major":1,"protocol_minor":0}}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"text":"Hello from TurnQ"}}}
JSONL
```

The third reply contains `{"content":[{"type":"text","text":"Hello from TurnQ"}]}` in its `result` field.

To run the example's protocol tests:

```sh
python3 -m unittest discover -s examples/echo -p 'test_*.py'
```
