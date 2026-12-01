# MCP echo

This example runs a local server with the [official MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk).

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'mcp==1.29.0'
```

Run those commands in this example directory. Add the following to a configured model profile named `local` with `tools = true`. In `command`, use the absolute path to the virtual environment's Python executable. On Windows, that path ends in `Scripts/python.exe`. In `args`, use the absolute path to `server.py`.

```toml
[profiles.local.mcp.echo]
command = "/path/to/mcp-echo/.venv/bin/python"
args = ["/path/to/mcp-echo/server.py"]

[profiles.local.mcp.echo.allow_tools]
echo_text = "echo"
```

Start TurnQ with `turnq --profile local`. Use `/tools` to check that `echo_text` is available. Ask the model to call `echo_text` with the text `hello from MCP`. TurnQ sends the model's arguments to the server and gives the result back to the model. The selected model and chat template must support tool calls.

See the [MCP configuration guide](../../docs/mcp.md) for tool permissions, environment variables, and compatibility.
