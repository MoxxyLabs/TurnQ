"""Exercise first-run setup and the chat screen in a pseudo-terminal with a built TurnQ binary."""

import base64
import codecs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest

if os.name == "posix":
    import pty
    import termios


ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 8
ESCAPE = re.compile(
    rb"\x1b(?:\[([0-?]*)[ -/]*([@-~])|\][^\x07\x1b]*(?:\x07|\x1b\\)|[ -/]*[0-Z\\^-~])"
)
DEMO = 'schema = 1\ndefault_profile = "demo"\n[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n'


def binary():
    requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
    return Path(shutil.which(requested)).resolve()


class Screen:
    """The few terminal controls TurnQ draws with, enough to read the rows back.

    TurnQ repaints only the rows that changed, so the tests read a screen and
    never the order of the bytes.
    """

    def __init__(self, rows, cols):
        self.size = (rows, cols)
        self.cells = [[" "] * cols for _ in range(rows)]
        self.row = self.col = 0
        self.pending = b""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, data):
        data = self.pending + data
        self.pending = b""
        index = 0
        while index < len(data):
            escape = data.find(b"\x1b", index)
            if escape != index:
                stop = len(data) if escape < 0 else escape
                self.write(self.decoder.decode(data[index:stop]))
                index = stop
                continue
            match = ESCAPE.match(data, index)
            if not match:
                # The rest of this sequence arrives with the next read.
                self.pending = data[index:]
                return
            if match[2]:
                self.control(match[1].decode(), match[2].decode())
            index = match.end()

    def write(self, text):
        rows, cols = self.size
        for char in text:
            if char == "\r":
                self.col = 0
            elif char == "\n":
                self.row = min(self.row + 1, rows - 1)
            elif char >= " ":
                if self.row < rows and self.col < cols:
                    self.cells[self.row][self.col] = char
                self.col += 1

    def control(self, parameters, final):
        rows, cols = self.size
        numbers = [int(part) if part.isdigit() else 0 for part in parameters.split(";")]
        if final == "H":
            self.row = max(numbers[0], 1) - 1
            self.col = max(numbers[1] if len(numbers) > 1 else 1, 1) - 1
        elif final == "G":
            self.col = max(numbers[0], 1) - 1
        elif final == "J" or (final == "h" and parameters == "?1049"):
            self.cells = [[" "] * cols for _ in range(rows)]
        elif final == "K" and self.row < rows:
            start = 0 if numbers[0] == 2 else self.col
            self.cells[self.row][start:] = [" "] * (cols - start)

    def lines(self):
        return ["".join(row).rstrip() for row in self.cells]

    def text(self):
        return "\n".join(self.lines())


class Terminal:
    def __init__(self, root, *, args=(), cols=100, rows=30, env=None):
        self.root = root
        self.args = args
        self.env = env or {}
        self.size = (rows, cols)
        self.screen = Screen(rows, cols)
        self.raw = bytearray()

    def __enter__(self):
        self.master, self.slave = pty.openpty()
        try:
            termios.tcsetwinsize(self.slave, self.size)
            env = {
                key: value for key, value in os.environ.items() if not key.startswith("TURNQ_")
            }
            # No local servers answer here, whatever runs on the machine under test.
            env["OLLAMA_HOST"] = "127.0.0.1:1"
            env["LMSTUDIO_HOST"] = "127.0.0.1:1"
            env["LLAMA_SERVER_HOST"] = "127.0.0.1:1"
            env.update(
                HOME=str(self.root),
                XDG_CONFIG_HOME=str(self.root / "config"),
                TERM="xterm-256color",
                LC_ALL="C.UTF-8",
                NO_COLOR="1",
                TURNQ_NO_UPDATE_CHECK="1",
                # As in a remote session, copied text goes to the terminal only and
                # never to the clipboard of the machine that runs the tests.
                SSH_TTY="/dev/null",
                **self.env,
            )
            self.process = subprocess.Popen(
                [str(binary()), *self.args],
                stdin=self.slave,
                stdout=self.slave,
                stderr=self.slave,
                cwd=self.root,
                env=env,
            )
        except BaseException:
            os.close(self.master)
            os.close(self.slave)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=TIMEOUT)
        finally:
            os.close(self.master)
            os.close(self.slave)

    def send(self, keys):
        os.write(self.master, keys if isinstance(keys, bytes) else keys.encode())

    def read(self, timeout):
        if not select.select([self.master], [], [], timeout)[0]:
            return False
        data = os.read(self.master, 65536)
        self.raw.extend(data)
        self.screen.feed(data)
        return bool(data)

    def expect(self, *markers, absent=()):
        """Wait until the screen shows every marker and none of the absent ones."""
        deadline = time.monotonic() + TIMEOUT
        while True:
            text = self.screen.text()
            if all(marker in text for marker in markers) and not any(
                marker in text for marker in absent
            ):
                return text
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.process.poll() is not None:
                break
            self.read(min(0.05, remaining))
        raise AssertionError(
            f"Expected {markers!r} without {absent!r}, exit code {self.process.poll()}, "
            f"screen:\n{self.screen.text()}"
        )

    def line(self, marker):
        """The screen row that shows the marker."""
        return next(line for line in self.screen.lines() if marker in line)

    def wait_for_exit(self):
        # A terminal keeps reading during shutdown. Otherwise the renderer can
        # fill the PTY buffer before it processes the last input event.
        deadline = time.monotonic() + TIMEOUT
        while self.process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("TurnQ did not exit after its final input")
            self.read(min(0.05, remaining))
        return self.process.returncode


class Model:
    """A local OpenAI-compatible server that streams one scripted reply per request.

    With `ollama_models` it also answers as an Ollama that holds those models.
    """

    def __init__(self, *replies, usage=None, ollama_models=(), lmstudio_models=()):
        self.requests = []
        self.created = []
        pending = list(replies)
        requests = self.requests
        created = self.created

        class Handler(BaseHTTPRequestHandler):
            def reply(self, body):
                payload = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/api/v0/models" and lmstudio_models:
                    return self.reply({"data": list(lmstudio_models)})
                self.reply({"models": list(ollama_models)})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/create":
                    created.append(body)
                    return self.reply({"status": "success"})
                requests.append(body)
                deltas = pending.pop(0)
                frames = [
                    {"choices": [{"index": 0, "delta": delta}]} for delta in deltas
                ]
                finish = (
                    "tool_calls"
                    if any("tool_calls" in delta for delta in deltas)
                    else "stop"
                )
                frames.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
                if usage:
                    frames.append({"choices": [], **usage})
                stream = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
                payload = (stream + "data: [DONE]\n\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = f"127.0.0.1:{self.server.server_port}"
        self.url = f"http://{self.host}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()


def write_config(root, contents):
    path = root / "config/turnq/config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(contents)
    return path


@unittest.skipUnless(os.name == "posix", "needs a POSIX pseudo-terminal")
class TerminalTests(unittest.TestCase):
    def test_first_run_setup_connects_a_local_server_and_opens_the_chat(self):
        with Model([{"content": "Hello from "}, {"content": "the model."}]) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-setup-") as temporary:
            root = Path(temporary)
            with Terminal(root) as terminal:
                terminal.expect("1 · Choose a model", "Local or LAN server", "Enter continue")
                self.assertIn("›  KERN", terminal.screen.text())
                terminal.send(b"\x1b[B\x1b[B\x1b[B")
                terminal.expect("›  Local or LAN server")
                terminal.send(b"\r")
                terminal.expect("2 · Server URL")
                terminal.send("https://models.example.com/v1\r")
                terminal.expect("2 · Server URL", "Only loopback and private LAN URLs")
                terminal.send(model.url + "\r")
                terminal.expect("3 · Model name")
                terminal.send("fixture\r")
                terminal.expect("Review setup", f"Server: {model.url}", "Model: fixture")
                terminal.send(b"\r")
                terminal.expect("fixture is ready", "Message TurnQ", "Enter send")
                terminal.send("Hi\r")
                terminal.expect("▌ Hi", "◆ TurnQ", "Hello from the model.", "Enter send")
                self.assertEqual(terminal.line("Hello from").index("Hello"),
                                 terminal.line("▌ Hi").index("Hi"))
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            config = tomllib.loads((root / "config/turnq/config.toml").read_text())
            profile = config["profiles"][config["default_profile"]]
            self.assertEqual(profile["provider"], "local-openai-compatible")
            self.assertEqual(profile["base_url"], model.url)
            self.assertEqual(model.requests[0]["model"], "fixture")
            self.assertEqual(model.requests[0]["messages"], [{"role": "user", "content": "Hi"}])

    def test_first_run_starts_on_a_model_a_running_ollama_already_holds(self):
        models = [
            {"name": "embed:latest", "size": 600_000_000, "capabilities": ["embedding"]},
            {
                "name": "coder:14b",
                "size": 9_300_000_000,
                "details": {"context_length": 8192},
                "capabilities": ["completion", "tools"],
            },
        ]
        with Model([{"content": "Hello from Ollama."}], ollama_models=models) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-setup-") as temporary:
            root = Path(temporary)
            with Terminal(root, env={"OLLAMA_HOST": model.host}) as terminal:
                text = terminal.expect("1 · Choose a model", "Local server detected", "KERN")
                self.assertIn("›  Ollama · coder:14b · 9.3 GB, ready now", text)
                self.assertNotIn("embed", text)
                terminal.send(b"\r")
                terminal.expect("coder-turnq:14b is ready", "Message TurnQ", "Enter send")
                terminal.send("Hi\r")
                terminal.expect("▌ Hi", "Hello from Ollama.", "Enter send")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            self.assertEqual(model.created, [{
                "model": "coder-turnq:14b",
                "from": "coder:14b",
                "parameters": {"num_ctx": 8192},
                "stream": False,
            }])
            config = tomllib.loads((root / "config/turnq/config.toml").read_text())
            self.assertEqual(config["default_profile"], "ollama")
            profile = config["profiles"]["ollama"]
            self.assertEqual(profile["provider"], "local-openai-compatible")
            self.assertEqual(profile["base_url"], model.url)
            self.assertEqual(profile["model"], "coder-turnq:14b")
            self.assertEqual(profile["context_tokens"], 8192)
            self.assertTrue(profile["coding_tools"])
            self.assertEqual(model.requests[0]["model"], "coder-turnq:14b")
            self.assertIn("read_file", [
                tool["function"]["name"] for tool in model.requests[0]["tools"]
            ])

    def test_first_run_starts_on_a_running_lm_studio_model(self):
        models = [
            {"id": "text-embedding-nomic", "type": "embeddings", "state": "loaded"},
            {
                "id": "qwen3.5-9b",
                "type": "llm",
                "state": "loaded",
                "max_context_length": 131072,
                "loaded_context_length": 32768,
            },
        ]
        with Model([{"content": "Hello from LM Studio."}], lmstudio_models=models) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-lmstudio-") as temporary:
            root = Path(temporary)
            with Terminal(root, env={"LMSTUDIO_HOST": model.host}) as terminal:
                text = terminal.expect("1 · Choose a model", "Local server detected", "KERN")
                self.assertIn("›  LM Studio · qwen3.5-9b · 32K ctx, loaded, ready now", text)
                self.assertNotIn("embedding", text)
                terminal.send(b"\r")
                terminal.expect("qwen3.5-9b is ready", "Message TurnQ", "Enter send")
                terminal.send("Hi\r")
                terminal.expect("▌ Hi", "Hello from LM Studio.", "Enter send")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            config = tomllib.loads((root / "config/turnq/config.toml").read_text())
            self.assertEqual(config["default_profile"], "lmstudio")
            profile = config["profiles"]["lmstudio"]
            self.assertEqual(profile["provider"], "local-openai-compatible")
            self.assertEqual(profile["base_url"], model.url)
            self.assertEqual(profile["model"], "qwen3.5-9b")
            self.assertEqual(profile["context_tokens"], 32768)
            self.assertTrue(profile["coding_tools"])

    def test_thinking_switch_reaches_the_model_shows_reasoning_and_is_saved(self):
        reply = [
            {"reasoning_content": "Weighing "},
            {"reasoning_content": "the options."},
            {"content": "Because it is."},
        ]
        usage = {
            "usage": {"prompt_tokens": 295, "completion_tokens": 5, "total_tokens": 300},
            "timings": {"predicted_per_second": 41.6},
        }
        with Model(reply, [{"content": "Direct answer."}], usage=usage) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-think-") as temporary:
            root = Path(temporary)
            config = write_config(
                root,
                'schema = 1\ndefault_profile = "local"\n[profiles.local]\nprovider = "llama.cpp"\n'
                f'base_url = "{model.url}"\nmodel = "fixture"\ncontext_tokens = 1000\n',
            )
            with Terminal(root) as terminal:
                terminal.expect("Thinking auto", "Ctrl+T thinking", "context ┄┄┄┄┄┄┄┄┄┄ 0%")
                terminal.send("/think low\r")
                terminal.expect("Thinking low. The model reasons briefly before it answers.")
                self.assertIn("Thinking low", terminal.line("Enter send"))
                terminal.send("Why?\r")
                terminal.expect("Ctrl+R reasoning", "Because it is.", "Enter send")
                # Folded reasoning is a note beside the time of the reply.
                self.assertRegex(
                    terminal.line("Ctrl+R reasoning"), r"^\s*◆ TurnQ\s+Ctrl\+R reasoning · .*s$"
                )
                self.assertNotIn("Weighing", terminal.screen.text())
                header = terminal.line("context")
                self.assertIn("◆ TurnQ  fixture · llama.cpp", header)
                self.assertIn("context ━━━┄┄┄┄┄┄┄ 30%", header)
                self.assertIn("Thinking low · 42 tok/s", terminal.line("Enter send"))
                terminal.send(b"\x12")
                terminal.expect("Reasoning", "Weighing the options.", absent=["Ctrl+R reasoning"])
                terminal.send(b"\x14")
                terminal.expect("Thinking", "off", "low", "medium", "high", "on", "auto")
                terminal.send(b"\x1b[A\r")
                terminal.expect("Thinking off. The model answers directly.")
                terminal.send("And now?\r")
                terminal.expect("Direct answer.", "Enter send")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            self.assertEqual(
                model.requests[0]["chat_template_kwargs"],
                {"enable_thinking": True, "reasoning_effort": "low"},
            )
            self.assertEqual(model.requests[1]["chat_template_kwargs"], {"enable_thinking": False})
            earlier = model.requests[1]["messages"][-2]
            self.assertEqual(earlier["content"], "Because it is.")
            self.assertNotIn("reasoning_content", earlier)
            saved = tomllib.loads(config.read_text())
            self.assertEqual(saved["profiles"]["local"]["reasoning"], "off")

    def test_command_menu_filters_and_runs_the_chosen_command(self):
        with tempfile.TemporaryDirectory(prefix="turnq-menu-") as temporary:
            root = Path(temporary)
            write_config(root, DEMO)
            with Terminal(root) as terminal:
                terminal.expect("offline-demo is ready", "Message TurnQ")
                terminal.send("/")
                terminal.expect(
                    "Commands",
                    "/help",
                    "Choose reasoning mode:",
                    "Tab complete",
                )
                terminal.send("sta")
                terminal.expect(
                    "›  /status",
                    absent=["Choose reasoning mode:"],
                )
                terminal.send(b"\r")
                terminal.expect("demo (demo)", "Model    offline-demo", "Context  0/4096 tokens")
                terminal.send("/nonsense\r")
                terminal.expect("Unknown command /nonsense")
                terminal.send(b"\x04")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_answer_contains_activatable_web_and_local_file_links(self):
        with tempfile.TemporaryDirectory(prefix="turnq-links-") as temporary:
            root = Path(temporary).resolve()
            config = write_config(root, DEMO)
            web = b"https://example.org/details"
            local = (root / "figure.png").as_uri().encode()
            prompt = b"See [docs](" + web + b") and ![plot](figure.png)"
            with Terminal(root) as terminal:
                terminal.expect("Message TurnQ")
                terminal.send(prompt + b"\r")
                terminal.expect("You wrote:", "Enter send")
                self.assertIn(b"\x1b]8;;" + web + b"\x1b\\", terminal.raw)
                self.assertIn(b"\x1b]8;;" + local + b"\x1b\\", terminal.raw)
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            for options in [[], ["--jsonl"]]:
                result = subprocess.run(
                    [binary(), "--config", config, "run", *options, prompt.decode()],
                    cwd=root, capture_output=True, check=True,
                )
                if options:
                    events = [json.loads(record) for record in result.stdout.splitlines()]
                    answer = "".join(event["text"] for event in events if event["type"] == "text.delta")
                    self.assertIn(web.decode(), answer)
                else:
                    self.assertIn(web, result.stdout)
                self.assertNotIn(b"\x1b", result.stdout)

    def test_reply_markdown_becomes_bold_text_and_an_indented_code_block(self):
        reply = [
            {"content": "## Fix\nRun **cargo "},
            {"content": "test** first.\n```rust\nfn main() {\n    run();\n}\n"},
            {"content": "```\nThen read `main.rs`."},
        ]
        with Model(reply) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-markdown-") as temporary:
            root = Path(temporary)
            write_config(
                root,
                'schema = 1\ndefault_profile = "local"\n[profiles.local]\nprovider = "llama.cpp"\n'
                f'base_url = "{model.url}"\nmodel = "fixture"\ncontext_tokens = 1000\n',
            )
            with Terminal(root) as terminal:
                terminal.expect("Message TurnQ")
                terminal.send("Fix it\r")
                terminal.expect("Then read `main.rs`.", "Enter send", absent=["```", "**", "#"])
                shown = [line.strip() for line in terminal.screen.lines()]
                first = shown.index("Fix")
                # An empty row sets the code panel apart from the text around it,
                # and the panel ends with an empty row of its own.
                self.assertEqual(
                    shown[first:first + 10],
                    ["Fix", "Run cargo test first.", "", "rust", "fn main() {", "run();", "}",
                     "", "", "Then read `main.rs`."],
                )
                margin = terminal.line("Run cargo test").index("Run")
                self.assertEqual(terminal.line("fn main()").index("fn"), margin + 2)
                self.assertEqual(terminal.line("run();").index("run"), margin + 6)
                self.assertRegex(terminal.raw, rb"\x1b\[1m(\x1b\[[0-9;]*m)*cargo test")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_auto_compaction_notice_follows_successful_answer(self):
        with tempfile.TemporaryDirectory(prefix="turnq-compact-") as temporary:
            root = Path(temporary)
            write_config(
                root,
                'schema=1\ndefault_profile="demo"\n[profiles.demo]\nprovider="demo"\n'
                'model="offline-demo"\ncontext_tokens=177\nmax_output_tokens=50\n',
            )
            with Terminal(root) as terminal:
                terminal.expect("Message TurnQ")
                terminal.send(b"SQLite " + b"A" * 140 + b"\r")
                terminal.expect("1 prompt in this session.", "Enter send")
                terminal.send("Follow up\r")
                terminal.expect("You wrote: Follow up", "Automatically compacted conversation history from",
                                "estimated tokens.", "Enter send")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_narrow_and_short_terminals_keep_the_composer_and_the_meter(self):
        with tempfile.TemporaryDirectory(prefix="turnq-narrow-") as temporary:
            root = Path(temporary)
            write_config(root, DEMO)
            for cols, rows in [(40, 12), (24, 8)]:
                with self.subTest(cols=cols, rows=rows), Terminal(root, cols=cols, rows=rows) as terminal:
                    terminal.expect("Message TurnQ", "◆ TurnQ", "┄┄┄┄┄┄┄┄┄┄ 0%")
                    self.assertTrue(all(len(line) <= cols for line in terminal.screen.lines()))
                    terminal.send("Hello\r")
                    # A short screen shows the end of the reply. Ctrl+D is ignored
                    # until the turn is over and the footer stops offering to cancel.
                    terminal.expect("session.", "Message TurnQ", absent=["cancel"])
                    terminal.send(b"\x04")
                    self.assertEqual(terminal.wait_for_exit(), 0)

    def test_the_wheel_scrolls_and_a_drag_copies_the_text_under_it(self):
        def mouse(button, column, row, final="M"):
            return f"\x1b[<{button};{column + 1};{row + 1}{final}"

        with tempfile.TemporaryDirectory(prefix="turnq-mouse-") as temporary:
            root = Path(temporary)
            write_config(root, DEMO)
            with Terminal(root, rows=16) as terminal:
                terminal.expect("Message TurnQ")
                self.assertIn(b"\x1b[?1006h", terminal.raw)
                for prompt in ["First", "Second"]:
                    terminal.send(prompt + "\r")
                    terminal.expect(f"You wrote: {prompt}", "Enter send")
                terminal.send(mouse(64, 10, 6) * 3)
                terminal.expect("▌ First", "End latest", absent=["You wrote: Second"])
                terminal.send(mouse(65, 10, 6) * 3)
                terminal.expect("You wrote: Second", "Enter send", absent=["▌ First"])

                reply = terminal.line("You wrote: Second")
                row = terminal.screen.lines().index(reply)
                start = reply.index("Offline")
                end = start + len("Offline demo") - 1
                terminal.send(mouse(0, start, row) + mouse(32, end, row))
                terminal.send(mouse(0, end, row, "m"))
                terminal.expect("Copied to clipboard")
                copied = base64.b64encode(b"Offline demo")
                self.assertIn(b"\x1b]52;c;" + copied + b"\x07", terminal.raw)
                self.assertIn(b"\x1b[7mOffline demo\x1b[", terminal.raw)
                # Any key puts the selection away.
                terminal.send("x")
                terminal.expect("Enter send", absent=["Copied to clipboard"])
                terminal.send("\x7f/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
                while terminal.read(0.1):
                    pass
                self.assertIn(b"\x1b[?1006l", terminal.raw)
            with Terminal(root, env={"TURNQ_MOUSE": "0"}) as terminal:
                terminal.expect("Message TurnQ")
                self.assertNotIn(b"\x1b[?1006h", terminal.raw)
                terminal.send(b"\x04")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_tool_calls_group_in_one_line_and_expand_via_ctrl_o_and_click(self):
        def mouse(button, column, row, final="M"):
            return f"\x1b[<{button};{column + 1};{row + 1}{final}"

        call_a = [{
            "tool_calls": [{
                "index": 0,
                "id": "call_a",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'},
            }]
        }]
        call_b = [{
            "tool_calls": [{
                "index": 0,
                "id": "call_b",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"b.txt"}'},
            }]
        }]
        final = [{"content": "Both files checked."}]
        with Model(call_a, call_b, final) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-tools-ui-") as temporary:
            root = Path(temporary)
            (root / "a.txt").write_text("alpha content\n")
            (root / "b.txt").write_text("beta content\n")
            write_config(
                root,
                'schema = 1\ndefault_profile = "local"\n[profiles.local]\n'
                'provider = "local-openai-compatible"\n'
                f'base_url = "{model.url}"\nmodel = "fixture"\ncoding_tools = true\n',
            )
            with Terminal(root, cols=100, rows=28) as terminal:
                terminal.expect("fixture is ready", "Message TurnQ")
                terminal.send("Check both files\r")
                # Level 0: single collapsed rotating row showing the latest call (b.txt).
                terminal.expect("▸ 2 tools", "read_file b.txt", "Ctrl+O", "Both files checked.", "Enter send")
                self.assertNotIn("a.txt", terminal.screen.text())
                self.assertNotIn("alpha content", terminal.screen.text())

                # Level 1: Ctrl+O expands the group to list all tool calls without cluttering with payloads.
                terminal.send(b"\x0f")
                terminal.expect("▾ 2 tools", "read_file a.txt", "read_file b.txt", absent=["alpha content"])

                # Level 2: Ctrl+O again opens the picker; Down selects read_file a.txt and Enter expands it.
                terminal.send(b"\x0f")
                terminal.expect("Tool calls", "Collapse tool calls", "read_file a.txt")
                terminal.send(b"\x1b[B\r")
                terminal.expect("args", '"path": "a.txt"', "output", "alpha content")
                self.assertNotIn("beta content", terminal.screen.text())

                # Clicking the group header collapses the whole section back to 1 line.
                header_line = terminal.line("▾ 2 tools")
                header_row = terminal.screen.lines().index(header_line)
                col = header_line.index("▾")
                terminal.send(mouse(0, col, header_row) + mouse(0, col, header_row, "m"))
                terminal.expect("▸ 2 tools", "read_file b.txt", absent=["alpha content", "read_file a.txt"])

                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_project_agents_md_shows_on_welcome_status_and_reaches_model(self):
        with Model([{"content": "Understood."}]) as model, \
                tempfile.TemporaryDirectory(prefix="turnq-agents-") as temporary:
            root = Path(temporary)
            (root / "AGENTS.md").write_text("Always check styles.css before editing.\n")
            write_config(
                root,
                'schema = 1\ndefault_profile = "local"\n[profiles.local]\n'
                'provider = "local-openai-compatible"\n'
                f'base_url = "{model.url}"\nmodel = "fixture"\n',
            )
            with Terminal(root, cols=100, rows=28) as terminal:
                terminal.expect("fixture is ready", "Instructions: AGENTS.md", "Message TurnQ")
                terminal.send("/status\r")
                terminal.expect("Project  AGENTS.md")
                terminal.send("Fix layout\r")
                terminal.expect("Understood.", "Enter send")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            messages = model.requests[0]["messages"]
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("Always check styles.css before editing.", messages[0]["content"])
            self.assertEqual(messages[1], {"role": "user", "content": "Fix layout"})

    def test_slash_context_picker_and_cli_override_in_tui(self):
        with tempfile.TemporaryDirectory(prefix="turnq-ctx-tui-") as temporary:
            root = Path(temporary)
            cfg_path = write_config(root, DEMO)
            with Terminal(root, args=("--context", "16k"), cols=100, rows=28) as terminal:
                terminal.expect("offline-demo", "Message TurnQ")
                terminal.send("/status\r")
                terminal.expect("Context  0/16384 tokens")
                # Open the /context picker; initial selection is 16K, Down picks 32K.
                terminal.send("/context\r")
                terminal.expect("Context", "16K", "active", "32K")
                terminal.send(b"\x1b[B\r")
                terminal.expect("Context set to 32K (32768 tokens).")
                terminal.send("/status\r")
                terminal.expect("Context  0/32768 tokens")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            saved = tomllib.loads(cfg_path.read_text())
            self.assertEqual(saved["profiles"]["demo"]["context_tokens"], 32768)

    def test_continue_and_slash_resume_restore_session_in_tui(self):
        with tempfile.TemporaryDirectory(prefix="turnq-resume-tui-") as temporary:
            root = Path(temporary)
            write_config(root, DEMO)
            with Terminal(root, cols=100, rows=28) as terminal:
                terminal.expect("offline-demo", "Message TurnQ")
                terminal.send("Remember secret zebra\r")
                terminal.expect("You wrote: Remember secret zebra", "Enter send")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

            with Terminal(root, args=("--continue",), cols=100, rows=28) as terminal:
                terminal.expect(
                    "▌ Remember secret zebra",
                    "You wrote: Remember secret zebra",
                    "Resumed session",
                )
                terminal.send("/resume\r")
                terminal.expect("Sessions", "Remember secret zebra", "current")
                terminal.send(b"\x1b")
                terminal.expect("Message TurnQ", absent=["Sessions"])
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_long_session_resumes_newest_chunk_and_loads_older_on_scroll_up(self):
        with tempfile.TemporaryDirectory(prefix="turnq-chunk-tui-") as temporary:
            root = Path(temporary)
            write_config(root, DEMO)
            # Pre-seed an 18-turn JSONL session directly under ~/.turnq/sessions.
            sessions_dir = root / ".turnq" / "sessions"
            sessions_dir.mkdir(parents=True, exist_ok=True)
            sid = "20261206-210000-abcdef"
            turns = [
                [
                    {"role": "user", "content": f"marker-turn-{i:02d}"},
                    {"role": "assistant", "content": f"answer-turn-{i:02d}"},
                ]
                for i in range(18)
            ]
            (sessions_dir / f"{sid}.jsonl").write_text(
                "\n".join(json.dumps(t) for t in turns) + "\n",
                encoding="utf-8",
            )
            (sessions_dir / f"{sid}.meta.json").write_text(
                json.dumps({
                    "version": 1,
                    "id": sid,
                    "title": "marker-turn-00",
                    "created_at_ms": 1796587200000,
                    "updated_at_ms": 1796587200000,
                    "cwd": str(root.resolve()),
                    "profile": "demo",
                    "model": "offline-demo",
                    "turns": 18,
                    "messages": 36,
                }) + "\n",
                encoding="utf-8",
            )
            with Terminal(root, args=("--continue",), cols=100, rows=28) as terminal:
                # Immediately shows the newest turn without loading turn-00 yet.
                terminal.expect("marker-turn-17", "answer-turn-17", "Resumed session")
                # Page Up repeatedly until we hit the top and lazily pull the older chunk.
                for _ in range(10):
                    terminal.send(b"\x1b[5~")
                terminal.expect("marker-turn-00", "answer-turn-00")
                terminal.send("/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)


if __name__ == "__main__":
    unittest.main()
