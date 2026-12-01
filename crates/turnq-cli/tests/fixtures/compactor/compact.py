#!/usr/bin/env python3
"""Protocol fixture that produces a valid summary for follow-up prompts."""
import json
import sys

for line in sys.stdin:
    call = json.loads(line)
    if call["method"] == "initialize":
        result = {
            "protocol_major": 1,
            "protocol_minor": 0,
            "kinds": ["extension"],
            "plugin_id": "test/compactor",
        }
    else:
        assert call["method"] == "context/compact"
        messages = call["params"]["messages"]
        assert messages[0]["role"] == "user"
        has_followup = any(message["text"].startswith("follow up") for message in messages)
        result = {"summary": "Keep goal"} if has_followup else {"summary": ""}
    response = {"jsonrpc": "2.0", "id": call["id"], "result": result}
    print(json.dumps(response), flush=True)
