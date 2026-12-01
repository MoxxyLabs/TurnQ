#!/usr/bin/env python3
"""Deterministic TurnQ process provider for exercising the streaming wire."""

import json
import sys
import threading
from dataclasses import dataclass

MAX_FRAME = 1 << 20
PLUGIN_ID = "turnq/provider-echo"
MODEL = "echo"


def write_frame(**fields):
    frame = json.dumps({"jsonrpc": "2.0", **fields}, ensure_ascii=False).encode()
    if len(frame) > MAX_FRAME:
        raise ValueError("Outgoing frame exceeds 1 MiB")
    sys.stdout.buffer.write(frame + b"\n")
    sys.stdout.buffer.flush()


def error(request_id, code, message):
    write_frame(id=request_id, error={"code": code, "message": message})


@dataclass
class Turn:
    id: str
    seq: int = 0

    def event(self, kind, **fields):
        write_frame(
            method="provider/event",
            params={"turn_id": self.id, "seq": self.seq, "type": kind, **fields},
        )
        self.seq += 1


class Provider:
    def __init__(self):
        self.lock = threading.Lock()
        self.initialized = False
        self.turn = None

    def request(self, request_id, method, params):
        with self.lock:
            if method == "initialize":
                self.initialize(request_id, params)
            elif not self.initialized:
                error(request_id, -32000, "Initialize the session first")
            elif method == "provider/models":
                write_frame(id=request_id, result={"models": [{"id": MODEL}]})
            elif method == "provider/capabilities":
                if params.get("model") != MODEL:
                    error(request_id, -32602, "Unknown model")
                else:
                    write_frame(
                        id=request_id,
                        result={"stream_text": True, "temperature": False, "seed": False, "usage": False},
                    )
            elif method == "provider/start":
                self.start(request_id, params)
            elif method == "provider/cancel":
                self.cancel(request_id, params)
            else:
                error(request_id, -32601, "Unknown method")

    def initialize(self, request_id, params):
        major = params.get("protocol_major")
        minor = params.get("protocol_minor")
        if type(major) is not int or major != 1 or type(minor) is not int or minor < 0:
            error(request_id, -32001, "Unsupported protocol")
        elif self.initialized:
            error(request_id, -32002, "Already initialized")
        else:
            self.initialized = True
            write_frame(
                id=request_id,
                result={"protocol_major": 1, "protocol_minor": 0, "plugin_id": PLUGIN_ID, "kinds": ["provider"]},
            )

    def start(self, request_id, params):
        turn_id = params.get("turn_id")
        limit = params.get("max_tokens", MAX_FRAME)
        messages = params.get("messages")
        if (
            params.get("model") != MODEL
            or not isinstance(turn_id, str)
            or not turn_id
            or type(limit) is not int
            or not 1 <= limit <= 0xFFFFFFFF
            or params.get("include_usage", False) is not False
            or "temperature" in params
            or "seed" in params
            or not isinstance(messages, list)
            or any(
                not isinstance(message, dict)
                or message.get("role") not in ("system", "user", "assistant")
                or not isinstance(message.get("content"), str)
                for message in messages
            )
        ):
            error(request_id, -32602, "Expected an echo turn with text messages")
            return
        text = next((message["content"] for message in reversed(messages) if message["role"] == "user"), None)
        if text is None:
            error(request_id, -32602, "Expected a user message")
            return
        if self.turn is not None:
            error(request_id, -32003, "A turn is already active")
            return
        turn = Turn(turn_id)
        self.turn = turn
        write_frame(id=request_id, result={"accepted": True, "turn_id": turn_id})
        threading.Thread(target=self.complete, args=(turn, text[:limit])).start()

    def complete(self, turn, text):
        midpoint = (len(text) + 1) // 2
        for chunk in (text[:midpoint], text[midpoint:]):
            with self.lock:
                if self.turn is not turn:
                    return
                if chunk:
                    turn.event("text.delta", text=chunk)
        with self.lock:
            if self.turn is turn:
                turn.event("turn.completed")
                self.turn = None

    def cancel(self, request_id, params):
        turn_id = params.get("turn_id")
        if not isinstance(turn_id, str) or not turn_id:
            error(request_id, -32602, "Expected a turn ID")
            return
        cancelled = self.turn is not None and self.turn.id == turn_id
        if cancelled:
            self.turn.event("turn.cancelled")
            self.turn = None
        write_frame(id=request_id, result={"cancelled": cancelled})


def main():
    provider = Provider()
    while frame := sys.stdin.buffer.readline(MAX_FRAME + 2):
        if not frame.endswith(b"\n") or len(frame) > MAX_FRAME + 1:
            error(None, -32700, "Expected a complete frame of up to 1 MiB")
            return
        try:
            message = json.loads(frame.decode("utf-8"))
        except (UnicodeError, ValueError, RecursionError):
            error(None, -32700, "Invalid JSON frame")
            continue
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            error(None, -32600, "Expected a JSON-RPC request")
            continue
        if "id" not in message:
            continue  # Notifications do not have responses.
        request_id = message["id"]
        params = message.get("params", {})
        if type(request_id) not in (int, str):
            error(None, -32600, "Expected a string or integer ID")
        elif not isinstance(params, dict):
            error(request_id, -32602, "Expected object parameters")
        else:
            provider.request(request_id, message["method"], params)


if __name__ == "__main__":
    main()
