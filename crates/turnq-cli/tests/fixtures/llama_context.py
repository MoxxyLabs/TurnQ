#!/usr/bin/env python3
"""A managed llama-server that counts prompt tokens and enforces its context size.

With --counts it also renders and counts a prompt without generating, as
llama-server does with /apply-template and /tokenize.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading


parser = argparse.ArgumentParser()
parser.add_argument("--host")
parser.add_argument("--port", type=int)
parser.add_argument("--ctx-size", type=int)
parser.add_argument("--counts", action="store_true")
args, _ = parser.parse_known_args()
key = os.environ["LLAMA_API_KEY"]
log = Path(__file__).with_name("requests.jsonl")
log_lock = threading.Lock()
REPLY = "word " * 150


def size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def tokens(body):
    """Prose runs at 3.5 bytes a token. A message marked DENSE runs at one."""
    total = size(body.get("tools", [])) / 3.5
    for message in body["messages"]:
        dense = "DENSE" in (message.get("content") or "")
        total += size(message) / (1.0 if dense else 3.5)
    return int(total) + 1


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
            self.send_json(200, [{"id": 0, "is_processing": False}])
        elif self.path == "/lora-adapters":
            self.send_json(200, [])
        else:
            self.send_json(404, {})

    def record(self, body, prompt, outcome):
        with log_lock, log.open("a", encoding="utf-8") as file:
            file.write(json.dumps({
                "body": body,
                "prompt_tokens": prompt,
                "outcome": outcome,
                "ctx_size": args.ctx_size,
                "pid": os.getpid(),
            }) + "\n")

    def do_POST(self):
        counting = args.counts and self.path in ("/apply-template", "/tokenize")
        if not (counting or self.path == "/v1/chat/completions") or not self.authorized():
            self.send_json(404, {})
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.send_json(200, {"prompt": json.dumps(body)})
            return
        if self.path == "/tokenize":
            counted = tokens(json.loads(body["content"]))
            with log_lock, log.with_name("counts.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"tokens": counted}) + "\n")
            self.send_json(200, {"tokens": [0] * counted})
            return
        messages = body["messages"]
        prompt = tokens(body)
        if prompt >= args.ctx_size:
            self.record(body, prompt, "rejected")
            self.send_json(400, {"error": {
                "code": 400,
                "type": "exceed_context_size_error",
                "message": f"request ({prompt} tokens) exceeds the available context size ({args.ctx_size} tokens), try increasing it",
                "n_prompt_tokens": prompt,
                "n_ctx": args.ctx_size,
            }})
            return
        asked = max(i for i, message in enumerate(messages) if message["role"] == "user")
        user = messages[asked]["content"]
        ran = sum(1 for message in messages[asked:] if message["role"] == "tool")
        files = user.split()[1:] if user.startswith("READ ") else []
        edits = user.startswith("EDITLOOP")
        if user.startswith("LOOP") or edits:
            files = ["f1.txt"] * (ran + 1)
        delta = {"content": REPLY}
        reason = "stop"
        if user.startswith("The conversation above is about to be removed"):
            earlier = " ".join(message.get("content") or "" for message in messages[:asked])
            ports = sorted(set(re.findall(r"port \d+", earlier)))
            delta = {"content": "Model summary. The user chose " + ", ".join(ports) + "."}
        elif ran < len(files):
            call = {"name": "read_file", "arguments": json.dumps({"path": files[ran]})}
            if edits:
                call = {"name": "edit_file", "arguments": json.dumps({
                    "path": files[ran], "old_string": "the", "new_string": "the same",
                })}
            delta = {"tool_calls": [{
                "index": 0, "id": f"call-{ran}", "type": "function", "function": call,
            }]}
            reason = "tool_calls"
        elif files:
            delta = {"content": "All files read."}
        completion = int(size(delta) / 3.5) + 1
        usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
        frames = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]},
            {"choices": [], "usage": usage},
        ]
        self.record(body, prompt, reason)
        data = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        self.send_data(200, "text/event-stream", data.encode())


ThreadingHTTPServer((args.host, args.port), Server).serve_forever()
