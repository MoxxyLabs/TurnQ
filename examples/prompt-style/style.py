#!/usr/bin/env python3
"""TurnQ extension example with a slash action and a prompt hook."""

import json
import sys


MAX_FRAME = 1 << 20
PREFIX = "Answer concisely."


class Rejected(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def serve():
    initialized = False
    while True:
        frame = sys.stdin.buffer.readline(MAX_FRAME + 2)
        if not frame or not frame.endswith(b"\n") or len(frame) > MAX_FRAME + 1:
            return
        request_id = None
        try:
            try:
                request = json.loads(frame.decode("utf-8"))
            except (UnicodeError, ValueError, RecursionError) as error:
                raise Rejected(-32700, "Invalid JSON frame") from error
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                raise Rejected(-32600, "Expected a JSON-RPC request")
            if "id" not in request:
                continue
            request_id = request["id"]
            method = request.get("method")
            params = request.get("params", {})
            if type(request_id) not in (str, int) or not isinstance(method, str):
                request_id = None
                raise Rejected(-32600, "Expected an ID and method")
            if not isinstance(params, dict):
                raise Rejected(-32602, "Expected object parameters")
            if method == "initialize":
                major, minor = params.get("protocol_major"), params.get("protocol_minor")
                if type(major) is not int or major != 1 or type(minor) is not int or minor < 0:
                    raise Rejected(-32001, "Unsupported protocol")
                result = {
                    "protocol_major": 1,
                    "protocol_minor": 0,
                    "plugin_id": "turnq/prompt-style",
                    "kinds": ["extension"],
                }
                initialized = True
            elif not initialized:
                raise Rejected(-32000, "Initialize the session first")
            elif method == "actions/list":
                result = {"actions": [{"name": "style", "description": "Show the concise style and preview text."}]}
            elif method == "actions/call":
                if params.get("name") != "style" or not isinstance(params.get("text"), str):
                    raise Rejected(-32602, "Expected the style action and a text string")
                text = params["text"]
                result = {"text": f"{PREFIX} Preview: {text}" if text else PREFIX}
            elif method == "hooks/prompt":
                prompt = params.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise Rejected(-32602, "Expected a nonempty prompt string")
                result = {"prompt": f"{PREFIX}\n\n{prompt}"}
            else:
                raise Rejected(-32601, "Unknown method")
            reply = {"result": result}
        except Rejected as error:
            reply = {"error": {"code": error.code, "message": str(error)}}
        response = json.dumps({"jsonrpc": "2.0", "id": request_id, **reply})
        sys.stdout.buffer.write(response.encode("ascii") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    serve()
