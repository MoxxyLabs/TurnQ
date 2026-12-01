import json
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest

ROOT = Path(__file__).parent
MANIFEST = tomllib.loads((ROOT / "turnq-plugin.toml").read_text())
ENTRYPOINT = ROOT / MANIFEST["entrypoint"]


def request(request_id, method, params):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def wire(request):
    return json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n"


def exchange(frames):
    process = subprocess.run(
        [sys.executable, str(ENTRYPOINT)],
        input=b"".join(frames),
        capture_output=True,
        check=True,
        timeout=5,
    )
    if process.stderr:
        raise AssertionError(process.stderr)
    return [json.loads(line) for line in process.stdout.splitlines()]


class EchoPluginTests(unittest.TestCase):
    def test_negotiation_discovery_and_tool_call(self):
        message = "Line 1\nŁódź 🦀"
        incompatible = {"protocol_major": 9, "protocol_minor": 1}
        compatible = {"protocol_major": 1, "protocol_minor": 1}
        frames = [
            wire(request(1, "initialize", incompatible)),
            wire(request(2, "tools/list", {})),
            wire(request(3, "initialize", compatible)),
            wire(request("discover", "tools/list", {})),
            wire(request(5, "tools/call", {"name": "echo", "arguments": {"text": message}})),
        ]
        failed, premature, init, listed, called = exchange(frames)
        self.assertEqual(failed["error"]["code"], -32001)
        self.assertEqual(premature["error"]["code"], -32000)
        self.assertEqual(init["result"]["plugin_id"], MANIFEST["id"])
        self.assertEqual(init["result"]["kinds"], MANIFEST["kinds"])
        self.assertEqual(init["result"]["protocol_minor"], MANIFEST["protocol_minor"])
        self.assertEqual(listed["id"], "discover")
        self.assertEqual(listed["result"]["tools"][0]["input_schema"]["required"], ["text"])
        self.assertEqual(called["result"]["content"], [{"type": "text", "text": message}])

    def test_invalid_input_isolated_and_plugin_recovers(self):
        frames = [
            b"{bad\n",
            b"x" * (1_048_576 + 100) + b"\n",
            wire({"jsonrpc": "2.0", "method": "future/notification"}),
            wire(request(1, "initialize", {"protocol_major": 1, "protocol_minor": 0})),
            wire(request(2, "tools/call", {"name": "echo", "arguments": {"text": 1}})),
            wire(request(3, "missing", {})),
            wire(request(4, "tools/list", {})),
        ]
        bad_json, oversized, init, bad_args, unknown, listed = exchange(frames)
        self.assertEqual(bad_json["error"]["code"], -32700)
        self.assertEqual(oversized["error"]["code"], -32600)
        self.assertIn("result", init)
        self.assertEqual(bad_args["error"]["code"], -32602)
        self.assertEqual(unknown["error"]["code"], -32601)
        self.assertIn("tools", listed["result"])


if __name__ == "__main__":
    unittest.main()
