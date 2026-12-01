# MCP tools

TurnQ can run a trusted Model Context Protocol (MCP) server as a local stdio process. This lets a model use the server's tools during a turn. In the model profile, set `tools = true`, configure the executable and arguments, and explicitly map each tool you want to expose.

```toml
[profiles.local]
provider = "llama.cpp"
base_url = "http://127.0.0.1:8080/v1"
model = "your-tool-capable-model"
tools = true

[profiles.local.mcp.echo]
command = "python3"
args = ["/absolute/path/to/your/server.py"]

[profiles.local.mcp.echo.allow_tools]
echo_text = "echo"
```

The left side of `allow_tools` is the function name the model sees. It must use at most 64 ASCII letters, numbers, underscores, or hyphens, and must be unique among enabled tools. The right side is the exact name returned by the MCP server. TurnQ checks the allowlist against the server's published tool list. An empty allowlist leaves the server inactive for that profile. Use `/mcp` to inspect configured server aliases and allowed tools without launching a server. Use `/tools` to see the model's available tools. [Run the SDK echo example](../examples/mcp-echo/).

## Process and authorization

The server runs under your operating-system account, with access to resources available to that process. Use a command you trust and enable only tools you authorize the model to invoke automatically. A tool may read or change local files, make network requests, or perform other actions. TurnQ ignores server annotations for authorization. The current model may receive enabled tool descriptions, input schemas, and tool results, so consider the destination when enabling MCP tools on a remote model profile. Use a tool-capable model and template.

A bare command is resolved on `PATH`. Relative command paths containing a directory component use the configuration directory. The working directory defaults to the configuration directory. Set `cwd` under the server to choose another working directory. Arguments are passed directly to the executable. A relative path in `args` is interpreted by the executable in its working directory. On Windows, invoke the executable directly, for example `python.exe` or `node.exe` with a script path.

TurnQ passes basic operating-system variables and a `PATH` that contains absolute directories. Set `env = ["VARIABLE_NAME"]` under the server to pass other variables by name from the parent environment. A missing named variable is a configuration error. Keep secrets in the environment and pass each only to the server that needs it.

## Protocol compatibility

TurnQ requests the MCP `2025-11-25` handshake and accepts a server choice of `2025-06-18`, `2025-03-26`, or `2024-11-05`. It starts the server on demand, exchanges `initialize` and `notifications/initialized`, then discovers tools with paginated `tools/list` and invokes them with `tools/call`. The stdio server receives one UTF-8 JSON-RPC message per line. [Lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) · [Stdio transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#stdio) · [Pagination](https://modelcontextprotocol.io/specification/2025-11-25/server/utilities/pagination)

The feature covers local stdio tools. TurnQ can use current SDKs that still offer the 2025 handshake. Streamable HTTP, resources, prompts, sampling, elicitation, and task-augmented calls are outside this client. It forwards tool text, structured JSON, and the MCP tool error flag to the model. It omits binary and resource content blocks. [Tool messages and annotations](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

Each turn uses a fresh process for each enabled server, reused for that turn's listing and calls. The client closes stdin and gives the server a short time to exit. There is a 5-second initialization deadline, a 10-second deadline for listing across up to 32 pages, and a 30-second tool call deadline. TurnQ accepts up to eight configured servers per profile, 512 catalog entries and 2 MiB of catalog data per server, 1 MiB per stdio message, and 32 KiB of output per call. Ctrl+C cancels the turn and sends a cancellation notification for an active listing or tool call when the server can still be reached. [Cancellation](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/cancellation)
