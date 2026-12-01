"""A stdio echo tool using the official MCP Python SDK."""

from mcp.server.fastmcp import FastMCP

server = FastMCP("TurnQ MCP echo")


@server.tool()
def echo(text: str) -> str:
    """Return text without changing it."""
    return text


if __name__ == "__main__":
    server.run(transport="stdio")
