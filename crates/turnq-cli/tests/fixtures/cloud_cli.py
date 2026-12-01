#!/usr/bin/env python3
"""A deterministic fixture for the two native CLI stdout protocols."""

import json
import os
from pathlib import Path
import sys
import time


def send(**event):
    print(json.dumps(event), flush=True)


flavor = Path(sys.argv[0]).name
arguments = sys.argv[1:]
assert Path.cwd().name.startswith("turnq-cli-")
assert Path.cwd().stat().st_mode & 0o777 == 0o700
assert "OPENAI_API_KEY" not in os.environ and "ANTHROPIC_API_KEY" not in os.environ
assert "NOT_FOR_PROVIDER" not in os.environ
provider_token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
if flavor == "codex" and arguments[:2] == ["login", "status"]:
    assert provider_token is None
    assert 'forced_login_method="chatgpt"' in arguments
    if Path(__file__).with_name("no-login").exists():
        print("Not logged in", file=sys.stderr)
        raise SystemExit(1)
    if Path(__file__).with_name("api-only").exists():
        print("API key configured - fixture private marker", file=sys.stderr)
    else:
        print("Logged in using ChatGPT", file=sys.stderr)
    raise SystemExit(0)
assert "--model=fixture-model" in arguments
if flavor == "codex":
    assert arguments[0] == "exec" and arguments[-1] == "-"
    assert "--json" in arguments and "--ephemeral" in arguments
    assert "--ignore-user-config" in arguments and "--skip-git-repo-check" in arguments
    assert arguments[arguments.index("--sandbox") + 1] == "read-only"
    assert 'forced_login_method="chatgpt"' in arguments and "features.shell_tool=false" in arguments
    assert provider_token is None
else:
    assert flavor == "claude"
    assert "--print" in arguments and "--include-partial-messages" in arguments
    assert "--restricted" in arguments and "--no-session-persistence" in arguments
    assert "--bare" not in arguments and "--strict-mcp-config" in arguments
    assert arguments[arguments.index("--tools") + 1] == ""
    assert arguments[arguments.index("--output-format") + 1] == "stream-json"
    assert provider_token == "synthetic-fixture-token"

header, messages = sys.stdin.read().split("\n\n", 1)
assert "without calling tools" in header
messages = json.loads(messages)
assert messages[0] == {"role": "system", "content": "fixture instructions"}
assert messages[-1]["role"] == "user"
prompt = messages[-1]["content"]

if prompt == "auth-failure":
    print("401 Unauthorized, sensitive provider diagnostic marker", file=sys.stderr, flush=True)
    raise SystemExit(1)

usage = {"input_tokens": 9, "output_tokens": 3, "ignored_value": "not usage"}
if flavor == "codex":
    if prompt == "tool-failure":
        send(type="item.started", item={"type": "command_execution", "command": "sensitive marker"})
        raise SystemExit(1)
    if prompt == "cancel":
        # The test expects the parent to kill and reap this process.
        Path(__file__).with_name("child.pid").write_text(str(os.getpid()), encoding="ascii")
    send(type="thread.started", thread_id="codex-fixture")
    send(type="item.started", item={"type": "reasoning", "text": ""})
    send(type="item.completed", item={"type": "reasoning", "text": "Provider summary"})
    send(type="item.completed", item={"type": "agent_message", "text": "Codex response"})
    if prompt == "cancel":
        time.sleep(60)
    send(type="turn.completed", usage=usage)
else:
    send(type="system", subtype="init", tools=[])
    send(type="stream_event", event={"type": "content_block_delta", "delta": {
        "type": "thinking_delta", "thinking": "Raw thinking should be hidden",
    }})
    send(type="stream_event", event={"type": "content_block_delta", "delta": {
        "type": "signature_delta", "signature": "Provider-only signature",
    }})
    for delta in ["Claude ", "response"]:
        send(type="stream_event", event={"type": "content_block_delta", "delta": {
            "type": "text_delta", "text": delta,
        }})
    send(type="assistant", message={"content": [{"type": "text", "text": "Claude response"}]})
    send(type="result", subtype="success", is_error=False, result="Claude response", usage=usage)
