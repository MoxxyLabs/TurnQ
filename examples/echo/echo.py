#!/usr/bin/env python3
"""Minimal TurnQ stdio plugin. Reads and writes UTF-8 JSON Lines."""

import json
import sys

PLUGIN_ID = "turnq/echo"
MAX_FRAME = 1_048_576
TOOL = {
    "name": "echo",
    "description": "Return the supplied text.",
    "read_only": True,
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
}


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def error_response(request_id, code, message):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


class Plugin:
    def __init__(self):
        self.initialized = False

    def call(self, method, params):
        if not isinstance(params, dict):
            raise RpcError(-32602, "Expected params to be an object")
        if method == "initialize":
            major = params.get("protocol_major")
            minor = params.get("protocol_minor")
            if type(major) is not int or type(minor) is not int or minor < 0:
                raise RpcError(-32602, "Invalid protocol version")
            if major != 1:
                raise RpcError(-32001, "Incompatible protocol major")
            if self.initialized:
                raise RpcError(-32002, "Already initialized")
            self.initialized = True
            return {
                "protocol_major": 1,
                "protocol_minor": 0,
                "plugin_id": PLUGIN_ID,
                "kinds": ["tool"],
            }
        if not self.initialized:
            raise RpcError(-32000, "Initialize before calling tools")
        if method == "tools/list":
            return {"tools": [TOOL]}
        if method == "tools/call":
            if params.get("name") != "echo":
                raise RpcError(-32602, "Unknown tool")
            args = params.get("arguments")
            if (
                not isinstance(args, dict)
                or set(args) != {"text"}
                or not isinstance(args["text"], str)
            ):
                raise RpcError(-32602, "Expected arguments with one text string")
            return {"content": [{"type": "text", "text": args["text"]}]}
        raise RpcError(-32601, "Method not found")

    def handle(self, request):
        if not isinstance(request, dict):
            return error_response(None, -32600, "Expected one request object")
        request_id = request.get("id")
        valid_id = type(request_id) in (str, int)
        if (
            request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
            or ("id" in request and not valid_id)
        ):
            return error_response(None, -32600, "Invalid request")
        if "id" not in request:
            # Protocol 1.0 plugins may ignore unrecognized notifications.
            return None
        try:
            result = self.call(request["method"], request.get("params", {}))
        except RpcError as exc:
            return error_response(request_id, exc.code, str(exc))
        return {"jsonrpc": "2.0", "id": request_id, "result": result}


def send(response):
    payload = json.dumps(response, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME:
        error = error_response(response["id"], -32003, "Result exceeds frame limit")
        payload = json.dumps(error).encode("utf-8")
        if len(payload) > MAX_FRAME:
            error["id"] = None
            payload = json.dumps(error).encode("utf-8")
    sys.stdout.buffer.write(payload + b"\n")
    sys.stdout.buffer.flush()


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def main():
    plugin = Plugin()
    source = sys.stdin.buffer
    while frame := source.readline(MAX_FRAME + 2):
        payload = frame.removesuffix(b"\n")
        if len(payload) > MAX_FRAME:
            while frame and not frame.endswith(b"\n"):
                frame = source.readline(MAX_FRAME + 2)
            send(error_response(None, -32600, "Frame exceeds limit"))
            continue
        try:
            request = json.loads(payload.decode("utf-8"), parse_constant=reject_constant)
        except (ValueError, RecursionError):
            send(error_response(None, -32700, "Invalid UTF-8 JSON"))
            continue
        response = plugin.handle(request)
        if response is not None:
            send(response)


if __name__ == "__main__":
    main()
