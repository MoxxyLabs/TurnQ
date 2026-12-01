# Echo tool plugin

Use Python 3.11 or newer. From the repository root, start the example and send three requests in the same process:

```sh
python3 examples/echo/echo.py <<'JSONL'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocol_major":1,"protocol_minor":0}}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"text":"Hello from TurnQ"}}}
JSONL
```

The third reply contains `{"content":[{"type":"text","text":"Hello from TurnQ"}]}` in its `result` field. On POSIX, the executable `./examples/echo/echo.py` works directly. The starter CLI does not launch plugins yet.

To run the example's protocol tests:

```sh
python3 -m unittest discover -s examples/echo -p 'test_*.py'
```
