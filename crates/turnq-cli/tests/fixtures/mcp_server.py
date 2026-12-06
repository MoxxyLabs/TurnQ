#!/usr/bin/env python3
"""MCP servers for the CLI tests: `stdio`, `sse` (the HTTP with SSE transport
of 2024-11-05), or `http` behind an OAuth authorization server. `http static`
has no client registration and takes the client `static-client` with the
secret `shh`."""

import base64
import hashlib
import json
import queue
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

TOOLS = [
    {
        "name": "echo",
        "description": "Repeat the text back.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object"}},
]


def answer(message):
    method = message.get("method")
    if method == "initialize":
        return {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fixture", "version": "1.0.0"},
            "instructions": "Echo fixture server for testing.",
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name = message["params"]["name"]
        arguments = message["params"]["arguments"]
        if name == "echo":
            return {"content": [{"type": "text", "text": "echo: " + arguments["text"]}]}
        return {"content": [{"type": "text", "text": "it broke"}], "isError": True}
    raise ValueError(method)


def stdio():
    print("fixture starting", file=sys.stderr, flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer(message)}), flush=True)


def sse():
    sessions = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if urlparse(self.path).path != "/sse":
                self.send_response(404)
                self.end_headers()
                return
            session = "s%d" % (len(sessions) + 1)
            replies = sessions[session] = queue.Queue()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(("event: endpoint\r\ndata: /messages?session=" + session + "\r\n\r\n").encode())
            self.wfile.flush()
            while True:
                try:
                    reply = replies.get(timeout=0.5)
                except queue.Empty:
                    reply = None
                try:
                    if reply is None:
                        self.wfile.write(b": keep-alive\r\n\r\n")
                    else:
                        self.wfile.write(("event: message\r\ndata: " + reply + "\r\n\r\n").encode())
                    self.wfile.flush()
                except OSError:
                    return

        def do_POST(self):
            url = urlparse(self.path)
            replies = sessions.get(parse_qs(url.query).get("session", [""])[0])
            if url.path != "/messages" or replies is None:
                self.send_response(405)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "id" in message:
                replies.put(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer(message)}))
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print(server.server_address[1], flush=True)
    server.serve_forever()


def http(mode=None):
    static = mode == "static"
    registered = {"static-client": None} if static else {}
    grants = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def base(self):
            return "http://127.0.0.1:%d" % self.server.server_address[1]

        def send(self, status, body=b"", content_type="application/json", headers=()):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200, headers=()):
            self.send(status, json.dumps(value).encode(), headers=headers)

        def body(self):
            return self.rfile.read(int(self.headers.get("Content-Length", "0")))

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/.well-known/oauth-protected-resource/mcp":
                self.send_json({
                    "resource": self.base() + "/mcp",
                    "authorization_servers": [self.base() + "/auth"],
                    "scopes_supported": ["tools"],
                })
            elif url.path == "/.well-known/oauth-authorization-server/auth":
                metadata = {
                    "issuer": self.base() + "/auth",
                    "authorization_endpoint": self.base() + "/auth/authorize",
                    "token_endpoint": self.base() + "/auth/token",
                    "code_challenge_methods_supported": ["S256"],
                }
                if not static:
                    metadata["registration_endpoint"] = self.base() + "/auth/register"
                self.send_json(metadata)
            elif url.path == "/auth/authorize":
                query = {key: values[0] for key, values in parse_qs(url.query).items()}
                assert query["client_id"] in registered, query
                assert static or query["redirect_uri"] in registered[query["client_id"]], query
                assert query["code_challenge_method"] == "S256", query
                assert query["resource"] == self.base() + "/mcp", query
                assert query["scope"] == "tools", query
                grants["code-1"] = query
                location = query["redirect_uri"] + "?" + urlencode({"code": "code-1", "state": query["state"]})
                self.send(302, headers=[("Location", location)])
            else:
                self.send(404)

        def do_POST(self):
            url = urlparse(self.path)
            if url.path == "/auth/register":
                request = json.loads(self.body())
                registered["client-1"] = request["redirect_uris"]
                self.send_json({"client_id": "client-1"}, status=201)
            elif url.path == "/auth/token":
                form = {key: values[0] for key, values in parse_qs(self.body().decode()).items()}
                grant = grants.pop(form.get("code"), None)
                verifier = form.get("code_verifier", "").encode()
                challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier).digest()).rstrip(b"=").decode()
                if (
                    form.get("grant_type") != "authorization_code"
                    or grant is None
                    or form.get("client_id") != grant["client_id"]
                    or (static and form.get("client_secret") != "shh")
                    or grant["code_challenge"] != challenge
                    or form.get("redirect_uri") != grant["redirect_uri"]
                ):
                    self.send_json({"error": "invalid_grant"}, status=400)
                    return
                self.send_json({
                    "access_token": "token-1",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                    "refresh_token": "refresh-1",
                })
            elif url.path == "/mcp":
                if self.headers.get("Authorization") != "Bearer token-1":
                    metadata = self.base() + "/.well-known/oauth-protected-resource/mcp"
                    challenge = 'Bearer resource_metadata="%s"' % metadata
                    self.send_json({"error": "unauthorized"}, status=401, headers=[("WWW-Authenticate", challenge)])
                    return
                message = json.loads(self.body())
                if "id" not in message:
                    self.send(202)
                    return
                if message["method"] != "initialize":
                    assert self.headers.get("Mcp-Session-Id") == "session-1"
                reply = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": answer(message)})
                if message["method"] == "tools/call":
                    event = ("event: message\r\ndata: " + reply + "\r\n\r\n").encode()
                    self.send(200, event, content_type="text/event-stream")
                else:
                    self.send(200, reply.encode(), headers=[("Mcp-Session-Id", "session-1")])
            else:
                self.send(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print(server.server_address[1], flush=True)
    server.serve_forever()


if __name__ == "__main__":
    {"stdio": stdio, "sse": sse, "http": http}[sys.argv[1]](*sys.argv[2:])
