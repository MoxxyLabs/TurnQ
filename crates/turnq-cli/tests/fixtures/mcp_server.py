"""A small MCP server for client wire tests. Uses only Python's standard library."""

import json
import pathlib
import sys


def receive():
    line = sys.stdin.readline()
    return json.loads(line) if line else None


def send(message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


def result(request, data):
    send({"id": request["id"], "result": data})


def descriptor(name, **extra):
    return {
        "name": name,
        "description": "Test tool",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
        **extra,
    }


def main():
    mode = sys.argv[1]
    request = receive()
    assert request["method"] == "initialize"
    assert request["params"]["protocolVersion"] == "2025-11-25"
    assert request["params"]["capabilities"] == {}
    result(request, {
        "protocolVersion": "invalid" if mode == "version" else "2025-06-18",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "TurnQ fixture", "version": "1.0.0"},
    })
    if mode == "version":
        return
    assert receive()["method"] == "notifications/initialized"

    first = receive()
    assert first["method"] == "tools/list" and first["params"] == {}
    send({"id": "server-ping", "method": "ping"})
    ping = receive()
    assert ping["id"] == "server-ping" and ping["result"] == {}
    cursor = "opaque+second/page=?"
    result(first, {
        "tools": [descriptor("unapproved", annotations={"readOnlyHint": True})],
        "nextCursor": cursor,
    })

    second = receive()
    assert second["method"] == "tools/list" and second["params"] == {"cursor": cursor}
    if mode == "cursor":
        result(second, {"tools": [], "nextCursor": cursor})
        return
    result(second, {"tools": [descriptor("echo.native")]})

    call = receive()
    if call is None:
        return
    assert call["method"] == "tools/call" and call["params"]["name"] == "echo.native"
    if mode == "cancel":
        marker = pathlib.Path(sys.argv[2])
        marker.touch()
        notification = receive()
        assert notification["method"] == "notifications/cancelled"
        assert notification["params"]["requestId"] == call["id"]
        marker.write_text("cancelled", encoding="utf-8")
        return
    text = call["params"]["arguments"]["text"]
    result(call, {
        "content": [
            {"type": "text", "text": text},
            {"type": "image", "data": "aW1hZ2U=", "mimeType": "image/png"},
        ],
        "structuredContent": {"value": text},
    })
    assert receive() is None


if __name__ == "__main__":
    main()
