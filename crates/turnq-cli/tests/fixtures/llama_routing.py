#!/usr/bin/env python3
"""The managed llama-server contract used by routing integration tests."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import time


parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--port", type=int)
parser.add_argument("--lora", action="append", default=[])
args, _ = parser.parse_known_args()
key = os.environ["LLAMA_API_KEY"]
log = Path(__file__).with_name("requests.jsonl")
adapters = [{"id": 13 + i * 7, "path": path, "scale": 0.0} for i, path in enumerate(args.lora)]


class Server(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def send_data(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_data(status, "application/json", json.dumps(data).encode())

    def authorized(self):
        return self.headers.get("Authorization") == "Bearer " + key

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
        elif not self.authorized():
            self.send_json(401, {})
        elif self.path.startswith("/slots"):
            delay = log.with_name("slow-slots")
            if delay.is_file():
                delay.unlink()
                time.sleep(0.35)
            self.send_json(200, [{"id": 0, "is_processing": False}])
        elif self.path == "/lora-adapters":
            self.send_json(200, adapters)
        else:
            self.send_json(404, {})

    def do_POST(self):
        if self.path != "/v1/chat/completions" or not self.authorized():
            self.send_json(404, {})
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert isinstance(body["cache_prompt"], bool)
        with log.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"pid": os.getpid(), "body": body, "adapters": adapters}) + "\n")
        names = {tool["function"]["name"] for tool in body.get("tools", [])}
        offers_selection = "select_adapter" in names
        user_index = max(i for i, msg in enumerate(body["messages"]) if msg["role"] == "user")
        user = body["messages"][user_index]["content"]
        first_step = not any(msg["role"] == "tool" for msg in body["messages"][user_index:])
        if offers_selection and user == "Decide with model":
            delta = {"tool_calls": [{
                "index": 0, "id": "routing-call", "type": "function",
                "function": {"name": "select_adapter", "arguments": '{"adapter":"frontend","scale":0.6}'}
            }]}
            reason = "tool_calls"
        elif offers_selection and user == "Choose twice":
            delta = {"tool_calls": [
                {"index": i, "id": f"routing-call-{i}", "type": "function",
                 "function": {"name": "select_adapter", "arguments": json.dumps({"adapter": name})}}
                for i, name in enumerate(["frontend", "documentation"])
            ]}
            reason = "tool_calls"
        elif first_step and "load_skill" in names and user in (
            "Load skill", "Load skill first", "Select adapter first",
        ):
            skill = {"id": "skill-call", "type": "function", "function": {
                "name": "load_skill", "arguments": '{"name":"write-docs"}',
            }}
            adapter = {"id": "adapter-call", "type": "function", "function": {
                "name": "select_adapter", "arguments": '{"adapter":"frontend","scale":0.6}',
            }}
            calls = [skill]
            if user == "Load skill first" and offers_selection:
                calls = [skill, adapter]
            if user == "Select adapter first" and offers_selection:
                calls = [adapter, skill]
            delta = {"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}
            reason = "tool_calls"
        else:
            delta = {"content": "route complete"}
            reason = "stop"
        frame = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
        self.send_data(200, "text/event-stream", f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n".encode())


HTTPServer((args.host, args.port), Server).serve_forever()
