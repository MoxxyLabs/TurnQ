"""Exercise the Linux first-run terminal flow using a built TurnQ binary."""

import base64
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from unittest.mock import patch

if sys.platform == "linux":
    import pty
    import termios


ROOT = Path(__file__).resolve().parents[1]
CSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
POSITION = re.compile(rb"\x1b\[(\d+);(\d+)H")
TIMEOUT = 8


class Terminal:
    def __init__(self, binary, root, *, args=(), cols=104, rows=30, color=False, plain=False):
        self.binary = str(binary)
        self.args = args
        self.root = root
        self.size = (rows, cols)
        self.plain = plain
        self.color = color

    def __enter__(self):
        self.master, self.slave = pty.openpty()
        try:
            termios.tcsetwinsize(self.slave, self.size)
            self.original_modes = termios.tcgetattr(self.slave)
            env = {
                key: value for key, value in os.environ.items() if not key.startswith("TURNQ_")
            }
            env.update(
                XDG_CONFIG_HOME=str(self.root / "config"),
                TERM="xterm-256color",
                LC_ALL="C.UTF-8",
                NO_COLOR="1",
            )
            if self.plain:
                env["TURNQ_PLAIN"] = "1"
            if self.color:
                env.pop("NO_COLOR")
            self.process = subprocess.Popen(
                [self.binary, *self.args],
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

    def wait_for_exit(self):
        # A terminal keeps reading during shutdown. Otherwise the renderer can
        # fill the PTY buffer before it processes the last input event.
        deadline = time.monotonic() + TIMEOUT
        while self.process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("TurnQ did not exit after its final input")
            if select.select([self.master], [], [], min(0.05, remaining))[0]:
                os.read(self.master, 65536)
        return self.process.returncode

    def send(self, keys):
        os.write(self.master, keys)

    def resize(self, cols, rows):
        self.size = (rows, cols)
        termios.tcsetwinsize(self.slave, self.size)
        # This test PTY has no foreground process group to notify automatically.
        self.process.send_signal(signal.SIGWINCH)

    def expect(self, *markers, raw=False):
        """Wait for ordered output markers after the preceding input step."""
        expected = [marker if isinstance(marker, bytes) else marker.encode() for marker in markers]
        deadline = time.monotonic() + TIMEOUT
        received = bytearray()
        while (remaining := deadline - time.monotonic()) > 0:
            if not select.select([self.master], [], [], remaining)[0]:
                break
            data = os.read(self.master, 65536)
            if not data:
                break
            received.extend(data)
            visible = received if raw else CSI.sub(b"", received)
            offset = 0
            for marker in expected:
                position = visible.find(marker, offset)
                if position < 0:
                    break
                offset = position + len(marker)
            else:
                return bytes(received)
        tail = CSI.sub(b"", received).decode("utf-8", errors="replace")[-1600:]
        raise AssertionError(
            f"Expected {markers!r}, exit code {self.process.poll()}, output tail {tail!r}"
        )

    def layouts(self):
        """Yield positioned text from complete, editable chat frames."""
        deadline = time.monotonic() + TIMEOUT
        pending = bytearray()
        while (remaining := deadline - time.monotonic()) > 0:
            if not select.select([self.master], [], [], remaining)[0]:
                break
            data = os.read(self.master, 65536)
            if not data:
                break
            pending.extend(data)
            while b"\x1b[?25h" in pending:
                complete, _, pending = pending.partition(b"\x1b[?25h")
                _, cleared, frame = complete.rpartition(b"\x1b[2J")
                if not cleared:
                    continue
                positions = list(POSITION.finditer(frame))
                cells = []
                for index, position in enumerate(positions):
                    stop = positions[index + 1].start() if index + 1 < len(positions) else len(frame)
                    content = CSI.sub(b"", frame[position.end():stop]).decode("utf-8", errors="replace")
                    cells.append((int(position[1]), int(position[2]), content))
                yield cells

    def expect_footer(self, expected, hidden):
        """Check the two bottom rows of a complete composer frame."""
        last_row = self.size[0]
        footer = ""
        for cells in self.layouts():
            footer = "".join(text for row, _, text in cells if row == last_row)
            if expected in footer:
                adjacent = "".join(text for row, _, text in cells if row == last_row - 1)
                if hidden in footer or hidden in adjacent:
                    raise AssertionError(f"Both footer modes are visible: {adjacent!r}, {footer!r}")
                return
        raise AssertionError(f"Expected footer {expected!r}, last footer {footer!r}")

    def expect_regions(self, *, left=(), right=(), without_right=()):
        """Match markers by starting column within one settled composer frame."""
        last = []
        for last in self.layouts():
            if not any("Message TurnQ" in text for _, _, text in last):
                continue
            middle = self.size[1] // 2
            if any(marker in text for marker in without_right for _, col, text in last if col > middle):
                continue
            if all(any(marker in text and ((col > middle) == on_right) for _, col, text in last)
                   for markers, on_right in ((left, False), (right, True)) for marker in markers):
                return last
        raise AssertionError(f"Expected left={left!r}, right={right!r}, absent={without_right!r}, last frame={last!r}")


@unittest.skipUnless(sys.platform == "linux", "Linux PTY regression")
class TerminalTests(unittest.TestCase):
    def test_answer_contains_activatable_web_and_local_image_links(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        with tempfile.TemporaryDirectory(prefix="turnq-links-") as temporary:
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema = 1\ndefault_profile = "demo"\n'
                '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n'
            )
            web = b"https://example.org/details"
            local = (root / "figure.png").as_uri().encode()
            prompt = b"See [docs](" + web + b") and ![plot](figure.png)"
            for plain in [False, True]:
                with self.subTest(plain=plain), Terminal(binary, root, plain=plain) as terminal:
                    terminal.expect("/help for commands" if plain else "Message TurnQ")
                    terminal.send(prompt + b"\r")
                    terminal.expect(b"\x1b]8;;" + web + b"\x1b\\",
                                    b"\x1b]8;;" + local + b"\x1b\\", raw=True)
                    terminal.send(b"/exit\r")
                    self.assertEqual(terminal.wait_for_exit(), 0)
            for options in [[], ["--jsonl"]]:
                result = subprocess.run(
                    [binary, "--config", config, "run", *options, prompt.decode()],
                    cwd=root, capture_output=True, check=True,
                )
                if options:
                    events = [json.loads(record) for record in result.stdout.splitlines()]
                    answer = "".join(event["text"] for event in events if event["type"] == "text.delta")
                    self.assertIn(web.decode(), answer)
                else:
                    self.assertIn(web, result.stdout)
                self.assertNotIn(b"\x1b", result.stdout)

    def test_auto_compaction_notice_follows_successful_answer(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        with tempfile.TemporaryDirectory(prefix="turnq-compact-") as temporary:
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema=1\ndefault_profile="demo"\n[profiles.demo]\nprovider="demo"\n'
                'model="offline-demo"\ncontext_tokens=430\nmax_output_tokens=50\n'
            )
            with Terminal(binary, root) as terminal:
                terminal.expect("Message TurnQ")
                terminal.send(b"SQLite " + b"A" * 140 + b"\r")
                terminal.expect("1 prompt in this session.", "Enter send")
                terminal.send(b"Follow up\r")
                terminal.expect("You wrote: Follow up", "Automatically compacted conversation history from",
                                "estimated tokens.", "Enter send")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_inline_image_paste_delete_and_text_only_error(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        requests = []

        class Capture(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"Image received"},'
                                 b'"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        with tempfile.TemporaryDirectory(prefix="turnq-images-") as temporary, HTTPServer(
            ("127.0.0.1", 0), Capture
        ) as server:
            server.timeout = TIMEOUT
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema = 1\ndefault_profile = "demo"\n'
                '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n'
                '[profiles.vision]\nprovider = "local-openai-compatible"\nmodel = "image-fixture"\n'
                f'base_url = "http://127.0.0.1:{server.server_port}/v1"\n'
            )
            image = root / "pixel.png"
            image.write_bytes(base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
                "/x8AAwMCAO+aWHkAAAAASUVORK5CYII="
            ))
            clipboard = root / "wl-paste"
            clipboard.write_text(
                '#!/bin/sh\nif [ "$1" = "--list-types" ]; then echo image/png; '
                'else cat pixel.png; fi\n'
            )
            clipboard.chmod(0o755)
            with patch.dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", WAYLAND_DISPLAY="fixture"):
                with Terminal(binary, root) as terminal:
                    terminal.expect("Message TurnQ")
                    terminal.send(b"Look " + b"\x16")
                    terminal.expect("Look [Image#1]")
                    terminal.send(b"\x7fhere\r")
                    terminal.expect("You wrote: Look here", "Enter send")
                    terminal.send(b"\x1b[200~" + os.fsencode(image) + b"\x1b[201~")
                    terminal.expect("[Image#1]", "Enter send")
                    terminal.send(b"\r")
                    terminal.expect("does not support image input", "Message TurnQ", "Enter send")
                    encoded = base64.b64encode(image.read_bytes()).decode()
                    image.unlink()
                    terminal.send(b"/provider vision new\r")
                    terminal.expect("image-fixture", "Message TurnQ", "Enter send")
                    terminal.send(b"\x1b[A")
                    terminal.expect("[Image#1]Enter send")
                    self.assertFalse(select.select([server], [], [], 0)[0],
                                     "Recalling a failed draft sent a model request")
                    request = threading.Thread(target=server.handle_request, daemon=True)
                    request.start()
                    terminal.send(b" describe it\r")
                    terminal.expect("Image received", "Enter send")
                    request.join(timeout=TIMEOUT)
                    self.assertEqual(len(requests), 1)
                    messages = requests[0]["messages"]
                    self.assertNotIn("Look here", json.dumps(messages))
                    expected_parts = [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
                        {"type": "text", "text": " describe it"},
                    ]
                    self.assertEqual(
                        [msg for msg in messages if msg["role"] != "system"],
                        [{"role": "user", "content": expected_parts}],
                    )
                    terminal.send(b"/exit\r")
                    self.assertEqual(terminal.wait_for_exit(), 0)

    def test_model_question_and_masked_secret_only_return_an_opaque_reference(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        secret = b"SYNTHETIC_pty_vault_9031"
        incoming = []

        class Model(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                incoming.append(request)
                last = request["messages"][-1]
                content = last["content"]
                if content == "Ask and store":
                    operation = ("question", "ask_user", {"question": "Which milestone?"})
                elif last.get("tool_call_id") == "question" or content == "Headless probe":
                    operation = ("credential", "request_secret", {
                        "name": "TURNQ_QA_KEY", "reason": "Authorize the fixture"})
                elif content == "Decline another credential":
                    operation = ("decline", "request_secret", {
                        "name": "TURNQ_DECLINED_KEY", "reason": "Test refusal"})
                else:
                    operation = None
                if operation:
                    call_id, name, args = operation
                    delta = {"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                             "function": {"name": name, "arguments": json.dumps(args)}}]}
                    finish = "tool_calls"
                else:
                    delta = {"content": "Credential declined" if last.get("tool_call_id") == "decline"
                             else "Receipt recorded"}
                    finish = "stop"
                chunk = json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})
                body = f"data: {chunk}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory(prefix="turnq-secure-prompt-") as directory, HTTPServer(
            ("127.0.0.1", 0), Model
        ) as server:
            root = Path(directory)
            state = root / "state"
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema=1\ndefault_profile="qa"\n[profiles.qa]\n'
                'provider="local-openai-compatible"\nmodel="fixture"\ntools=true\nvault=true\n'
                f'base_url="http://127.0.0.1:{server.server_port}/v1"\n',
                encoding="utf-8",
            )
            captured = bytearray()
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with patch.dict(os.environ, XDG_STATE_HOME=str(state)):
                    with Terminal(binary, root) as terminal:
                        def see(*markers):
                            frame = terminal.expect(*markers)
                            captured.extend(frame)
                            return frame

                        see("Message TurnQ")
                        terminal.send(b"Ask and store\r")
                        see("Which milestone?", "Enter submit")
                        terminal.send(b"Milestone Alpha\r")
                        see("TURNQ_QA_KEY", "Authorize the fixture", "Enter submit")
                        terminal.send(b"\x1b[200~" + secret + b"\x1b[201~")
                        see("********", "Enter submit")
                        terminal.send(b"\r")
                        see("Receipt recorded", "Enter send")
                        self.assertEqual(len(incoming), 3)
                        answer = json.loads(incoming[1]["messages"][-1]["content"])
                        self.assertEqual(answer, {"answer": "Milestone Alpha"})
                        receipt = json.loads(incoming[2]["messages"][-1]["content"])
                        self.assertRegex(receipt["reference"], r"^vault://[0-9a-f]{32}$")
                        terminal.send(b"Decline another credential\r")
                        see("TURNQ_DECLINED_KEY", "Enter submit")
                        terminal.send(b"\x1b[200~" + secret + b"\x1b[201~")
                        see("********", "Enter submit")
                        terminal.send(b"\x1b")
                        see("Credential declined", "Enter send")
                        decline = json.loads(incoming[-1]["messages"][-1]["content"])
                        self.assertEqual(decline.get("status"), "declined")
                        self.assertNotIn("reference", decline)
                        terminal.send(b"/save receipt\r")
                        see("Saved receipt", "Enter send")
                        terminal.send(b"/clear\r")
                        see("Conversation context kept.", "Enter send")
                        terminal.send(b"/vault list\r")
                        frame = see("TURNQ_QA_KEY", "Enter send")
                        self.assertNotIn(b"TURNQ_DECLINED_KEY", frame.rsplit(b"\x1b[2J", 1)[-1])
                        terminal.send(b"/exit\r")
                        self.assertEqual(terminal.wait_for_exit(), 0)
                    snapshots = list(state.rglob("receipt.json"))
                    self.assertEqual(len(snapshots), 1)
                    self.assertNotIn(secret, snapshots[0].read_bytes())
                    piped = subprocess.run(
                        [binary, "--config", config, "--profile", "qa", "run", "--jsonl", "Headless probe"],
                        input=secret + b"\n", capture_output=True, timeout=TIMEOUT, cwd=root,
                    )
                    events = [json.loads(line) for line in piped.stdout.splitlines()]
                    self.assertEqual(events[-1]["type"], "turn.failed")
                    self.assertEqual(events[-1]["code"], "tool_unavailable")
                    self.assertNotIn(secret, piped.stdout + piped.stderr)
            finally:
                server.shutdown()
                worker.join(timeout=TIMEOUT)
            self.assertNotIn(secret, captured)
            self.assertNotIn(secret.decode(), json.dumps(incoming))

    def test_search_saved_sessions_from_chat_and_startup(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        with tempfile.TemporaryDirectory(prefix="turnq-session-search-") as directory:
            root = Path(directory)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema = 1\ndefault_profile = "demo"\n'
                '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n',
                encoding="utf-8",
            )
            state = root / "state"
            with patch.dict(os.environ, XDG_STATE_HOME=str(state)):
                seeded = subprocess.run(
                    [binary, "--config", config, "--profile", "demo"], cwd=root,
                    input="Amber history marker\n/save amber-review\n/new\n"
                          "Zircon history marker\n/save zircon-draft\n/exit\n",
                    text=True, capture_output=True, timeout=TIMEOUT, check=True,
                )
                for name, minute in [("amber-review", 10), ("zircon-draft", 45)]:
                    self.assertIn(f"Saved {name}", seeded.stderr)
                    snapshot, = state.rglob(f"{name}.json")
                    saved = datetime(2024, 3, 5, 15, minute, tzinfo=timezone.utc).timestamp()
                    os.utime(snapshot, (saved, saved))

                with Terminal(binary, root) as terminal:
                    terminal.expect("Message TurnQ")
                    terminal.send(b"Current thread marker\r")
                    terminal.expect("You wrote: Current thread marker", "Enter send")
                    terminal.send(b"unfinished draft")
                    terminal.expect("unfinished draft", "Enter send")
                    terminal.send(b"\x10resume\r")  # Ctrl+P keeps the composer draft.
                    terminal.expect("Resume session", "Search", "Saved (UTC)",
                                    "zircon-draft", "2024-03-05 15:45",
                                    "amber-review", "2024-03-05 15:10")
                    terminal.send(b"missing")
                    terminal.expect("missing", "No matching sessions")
                    terminal.send(b"\x1b")
                    terminal.expect("You wrote: Current thread marker", "unfinished draft", "Enter send")
                    terminal.send(b"\x03/exit\r")
                    self.assertEqual(terminal.wait_for_exit(), 0)

                with Terminal(binary, root, args=("resume",)) as terminal:
                    terminal.expect("Resume session", "zircon-draft", "amber-review")
                    terminal.send(b"\x1b[200~REVIEW\x1b[201~")
                    frame = terminal.expect("1 / 2", "Search  REVIEW", "amber-review",
                                            "2024-03-05 15:10", "Enter resume")
                    self.assertNotIn(b"zircon-draft", frame.rsplit(b"\x1b[2J", 1)[-1])
                    terminal.send(b"\r")
                    terminal.expect("You wrote: Amber history marker", "Resumed amber-review", "Enter send")
                    terminal.send(b"Continue the saved thread\r")
                    terminal.expect("You wrote: Continue the saved thread",
                                    "You’ve sent 2 prompts in this session.", "Enter send")
                    terminal.send(b"/exit\r")
                    self.assertEqual(terminal.wait_for_exit(), 0)

    def test_saved_image_survives_restart_and_respects_directory_and_destination(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        requests = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body["messages"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"Fixture reply"},"finish_reason":"stop"}]}\n\n'
                    b'data: [DONE]\n\n'
                )

        with tempfile.TemporaryDirectory(prefix="turnq-image-session-") as directory, HTTPServer(
            ("127.0.0.1", 0), Endpoint
        ) as server:
            root = Path(directory)
            work = root / "project"
            other = root / "other-project"
            other.mkdir()
            config = work / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            server_url = f"http://127.0.0.1:{server.server_port}"
            settings = (
                'schema=1\ndefault_profile="vision"\n[profiles.vision]\n'
                'provider="local-openai-compatible"\nmodel="vision"\n'
                f'base_url="{server_url}/original"\n'
            )
            config.write_text(settings, encoding="utf-8")
            state = root / "state"
            image = work / "pixel.png"
            encoded = (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
                "/x8AAwMCAO+aWHkAAAAASUVORK5CYII="
            )
            image.write_bytes(base64.b64decode(encoded))
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                with patch.dict(os.environ, XDG_STATE_HOME=str(state)):
                    with Terminal(binary, work) as terminal:
                        terminal.expect("Message TurnQ")
                        terminal.send(b"Before " + b"\x1b[200~" + os.fsencode(image) + b"\x1b[201~")
                        terminal.expect("Before [Image#1]")
                        terminal.send(b" after\r")
                        terminal.expect("Fixture reply", "Enter send")
                        terminal.send(b"/save screenshot\r")
                        terminal.expect("Saved screenshot", "Enter send")
                        terminal.send(b"/exit\r")
                        self.assertEqual(terminal.wait_for_exit(), 0)
                    # The saved conversation owns the bytes even after the
                    # clipboard and original file are gone.
                    image.unlink()
                    snapshots = [path for path in state.rglob("*.json") if encoded in path.read_text()]
                    self.assertEqual(len(snapshots), 1)
                    self.assertEqual(snapshots[0].stat().st_mode & 0o077, 0)
                    self.assertEqual(snapshots[0].parent.stat().st_mode & 0o077, 0)

                    def resume_and_ask(cwd, question):
                        return subprocess.run(
                            [binary, "--profile", "vision", "--config", config],
                            input=f"/resume screenshot\n{question}\n/exit\n",
                            text=True, cwd=cwd, timeout=TIMEOUT, capture_output=True, check=True,
                        )

                    resumed = resume_and_ask(work, "same project")
                    self.assertIn("Before [Image#1] after", resumed.stderr)
                    self.assertNotIn(encoded, resumed.stdout + resumed.stderr)
                    unrelated = resume_and_ask(other, "another project")
                    self.assertNotIn("Before [Image#1] after", unrelated.stderr)
                    # An edited profile can retain its name while pointing to
                    # a different deployment. Headless input cannot grant consent.
                    settings = settings.replace("local-openai-compatible", "openai-compatible")
                    config.write_text(settings.replace("/original", "/changed"), encoding="utf-8")
                    changed = resume_and_ask(work, "changed endpoint")
                    self.assertIn("confirm", changed.stderr)
                    self.assertNotIn("Before [Image#1] after", changed.stderr)
            finally:
                server.shutdown()
                thread.join(timeout=TIMEOUT)

            self.assertEqual(len(requests), 4)
            # Interactive transport instructions are specific to the first turn.
            saved_user, = [msg for msg in requests[0][1] if msg["role"] != "system"]
            self.assertEqual(saved_user["content"], [
                {"type": "text", "text": "Before "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
                {"type": "text", "text": " after"},
            ])
            self.assertEqual(requests[1][1], [
                saved_user, {"role": "assistant", "content": "Fixture reply"},
                {"role": "user", "content": "same project"},
            ])
            self.assertEqual(requests[2][1], [{"role": "user", "content": "another project"}])
            self.assertEqual(requests[3], (
                "/changed/chat/completions", [{"role": "user", "content": "changed endpoint"}]
            ))

    def test_footer_switches_modes_on_one_row_at_wide_and_narrow_widths(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = shutil.which(requested)
        self.assertIsNotNone(binary, "Build TurnQ or set TURNQ_BIN to an installed executable.")
        with tempfile.TemporaryDirectory(prefix="turnq-footer-") as temporary:
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema = 1\ndefault_profile = "demo"\n'
                '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n',
                encoding="utf-8",
            )
            with Terminal(Path(binary).resolve(), root, cols=104, rows=28) as terminal:
                terminal.expect_footer("Enter send", "Model offline-demo")
                terminal.send(b"/statusline on\r")
                terminal.expect_footer("Model offline-demo", "Enter send")
                terminal.send(b"/statusline\r")
                terminal.expect("Footer display", "Keybindings", "Statusline [Active]", "Model", "Enter select")
                terminal.send(b"\x1b")
                terminal.expect_footer("Model offline-demo", "Enter send")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)
            with Terminal(Path(binary).resolve(), root, cols=40, rows=21) as terminal:
                terminal.expect_footer("Model offline-demo", "Enter send")
                terminal.send(b"/statusline off\r")
                terminal.expect_footer("Enter send", "Model offline-demo")
                terminal.send(b"/statusline model off\r/statusline adapter off\r/statusline duration on\r")
                terminal.expect_footer("No completed turn", "Enter send")
                terminal.send(b"/statusline duration off\r")
                terminal.expect_footer("Enter send", "No completed turn")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_custom_statusline_shows_branch_and_pull_request_in_the_working_tree(self):
        binary = Path(os.environ.get("TURNQ_BIN", ROOT / "target/release/turnq")).resolve()
        with tempfile.TemporaryDirectory(prefix="turnq-repo-footer-") as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q", "-b", "feature/footer"], cwd=root, check=True)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema = 1\ndefault_profile = "demo"\n'
                '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n'
                '[statusline]\nmodel = false\nadapter = false\n'
                'segments = ["Branch {branch}", "PR #{pr}"]\n',
                encoding="utf-8",
            )
            gh = root / "gh"
            gh.write_text("#!/bin/sh\n[ \"$*\" = 'pr view --json number --jq .number' ] && echo 73\n")
            gh.chmod(0o755)
            with patch.dict(os.environ, PATH=f"{root}:{os.environ['PATH']}"), Terminal(binary, root) as terminal:
                terminal.expect_footer("Branch feature/footer  ·  PR #73", "Enter send")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_chat_context_meter_keeps_ten_contiguous_colored_cells_at_narrow_and_wide_sizes(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = shutil.which(requested)
        self.assertIsNotNone(binary, "Build TurnQ or set TURNQ_BIN to an installed executable.")
        muted = b"\x1b[38;2;154;138;121m"
        orange = b"\x1b[38;2;255;133;71m"
        soft = b"\x1b[38;2;190;174;158m"
        with tempfile.TemporaryDirectory(prefix="turnq-context-meter-") as temporary:
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema = 1\ndefault_profile = "demo"\n'
                '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n'
                'context_tokens = 500\nmax_output_tokens = 64\n',
                encoding="utf-8",
            )
            # The estimator charges the serialized message bytes plus eight.
            overhead = len(json.dumps({"role": "user", "content": ""}, separators=(",", ":"))) + 8
            prompt = b"x" * (100 - overhead)
            for cols in (104, 40):
                with self.subTest(cols=cols), Terminal(Path(binary).resolve(), root, cols=cols, color=True) as terminal:
                    empty = terminal.expect(muted + b"||||||||||" + soft + b" 0%", raw=True)
                    self.assertIn("offline-demo · demo | |||||||||| 0%".encode(), CSI.sub(b"", empty))
                    terminal.send(prompt + b"\r")
                    active = terminal.expect(orange + b"||" + muted + b"||||||||" + soft + b" 20%", raw=True)
                    self.assertIn("offline-demo · demo | |||||||||| 20%".encode(), CSI.sub(b"", active))
                    terminal.expect("You wrote:", "Enter send")
                    terminal.send(b"/exit\r")
                    self.assertEqual(terminal.wait_for_exit(), 0)
            with Terminal(Path(binary).resolve(), root, cols=40) as terminal:
                mono = terminal.expect("offline-demo · demo | |||||||||| 0%", "Message TurnQ")
                self.assertNotIn(b"\x1b[38;2;", mono)
                self.assertNotIn(b"\x1b[48;2;", mono)
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_mode_palette_selects_plan_and_invalid_selection_keeps_it_active(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        with tempfile.TemporaryDirectory(prefix="turnq-mode-palette-") as temporary:
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text("schema=1\ndefault_profile='demo'\n[profiles.demo]\nprovider='demo'\nmodel='test'\n")
            with Terminal(binary, root) as terminal:
                terminal.expect("Message TurnQ")
                terminal.send(b"/mode ")
                frame = terminal.expect("Commands", "/mode managed", "Tab complete")
                for choice in (b"/mode plan", b"/mode build", b"/mode managed"):
                    self.assertIn(choice, CSI.sub(b"", frame))
                terminal.send(b"p")
                terminal.expect("Commands", "/mode plan", "Tab complete")
                terminal.send(b"\r")
                terminal.expect("Mode: Plan", "Enter send")
                terminal.send(b"/mode typo Ignore this prompt\r")
                terminal.expect("Choose a mode", "Current mode: Plan", "Enter send")
                terminal.send(b"/mode\r")
                terminal.expect("Mode: Plan", "/mode plan|build|managed [PROMPT]", "Enter send")
                terminal.send(b"First actual prompt\r")
                terminal.expect("You wrote: First actual prompt", "1 prompt in this session.", "Enter send")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_adding_profile_without_policy_keeps_managed_conversation(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        with tempfile.TemporaryDirectory(prefix="turnq-managed-add-") as temporary:
            root = Path(temporary)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                "schema=1\ndefault_profile='main'\n[profiles.main]\n"
                "provider='demo'\nmodel='original-model'\nmanaged_policy='policy.toml'\n"
            )
            (config.parent / "policy.toml").write_text("schema=1\ntools=[]\n")
            with Terminal(binary, root) as terminal:
                terminal.expect("Message TurnQ")
                terminal.send(b"/mode managed\r")
                terminal.expect("Mode: Managed", "Enter send")
                terminal.send(b"Keep this conversation\r")
                terminal.expect("You wrote: Keep this conversation", "Enter send")
                terminal.send(b"/provider add local\r")
                terminal.expect("Local connections", "Offline demo")
                terminal.send(b"\x1b[B\x1b[B\x1b[B\r")
                terminal.expect("Review setup")
                terminal.send(b"\r")
                terminal.expect('Cannot switch to profile "demo"', "Enter send")
                self.assertIn("demo", tomllib.loads(config.read_text())["profiles"])
                terminal.send(b"/mode\r")
                terminal.expect("Mode: Managed", "Enter send")
                terminal.send(b"Continue in the original profile\r")
                terminal.expect("You’ve sent 2 prompts in this session.", "Enter send")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_cloud_presets_offer_official_and_api_connections_in_order(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = shutil.which(requested)
        self.assertIsNotNone(binary, "Build TurnQ or set TURNQ_BIN to an installed executable.")
        with tempfile.TemporaryDirectory(prefix="turnq-terminal-") as temporary:
            root = Path(temporary)
            with Terminal(Path(binary).resolve(), root) as terminal:
                terminal.expect("Choose a connection")
                terminal.send(b"\x1b[B\r")
                terminal.expect("Cloud connections", "Claude Code", "Codex", "ChatGPT / OpenAI", "Claude · API key", "Custom remote")
                terminal.send(b"\x03")
                terminal.expect("Setup cancelled")
                self.assertEqual(terminal.wait_for_exit(), 0)
                self.assertFalse((root / "config/turnq/config.toml").exists())
                self.assertEqual(termios.tcgetattr(terminal.slave), terminal.original_modes)

    def test_first_run_demo_can_chat_and_exit_by_slash_completion(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = shutil.which(requested)
        self.assertIsNotNone(binary, "Build TurnQ or set TURNQ_BIN to an installed executable.")
        with tempfile.TemporaryDirectory(prefix="turnq-terminal-") as temporary:
            root = Path(temporary)
            with Terminal(Path(binary).resolve(), root) as terminal:
                terminal.expect("Choose a connection")
                terminal.send(b"\r")
                terminal.expect("Local connections", "Offline demo")
                terminal.send(b"\x1b[B\x1b[B\x1b[B\r")
                terminal.expect("Review setup", "Save and start chat")
                terminal.send(b"\r")
                terminal.expect('Saved profile "demo"', "offline-demo", "Message TurnQ")

                config_path = root / "config/turnq/config.toml"
                config = tomllib.loads(config_path.read_text(encoding="utf-8"))
                self.assertEqual(config["default_profile"], "demo")
                self.assertEqual(config["profiles"]["demo"]["provider"], "demo")

                terminal.send(b"PTY smoke check\r")
                terminal.expect(
                    "You wrote: PTY smoke check",
                    "You’ve sent 1 prompt in this session.",
                    "Enter send",
                )

                terminal.send(b"/clear\r")
                frame = terminal.expect("Conversation context kept.", "Enter send")
                self.assertNotIn(b"PTY smoke check", frame.rsplit(b"\x1b[2J", 1)[-1])
                terminal.send(b"follow up\r")
                terminal.expect("You wrote: follow up", "You’ve sent 2 prompts in this session.", "Enter send")

                terminal.send(b"/new\r")
                frame = terminal.expect("New conversation started", "Enter send")
                self.assertNotIn(b"follow up", frame.rsplit(b"\x1b[2J", 1)[-1])
                terminal.send(b"fresh question\r")
                terminal.expect("You wrote: fresh question", "You’ve sent 1 prompt in this session.", "Enter send")

                terminal.send(b"/ex")
                terminal.expect("Commands", "/exit", "Tab complete")
                # Close the palette after Tab. Enter then submits the completed
                # draft, so a selected menu entry cannot mask broken completion.
                terminal.send(b"\t")
                terminal.expect("/exit", "Tab complete", "/exit", "Enter send")
                terminal.send(b"\x1b")
                # The bottom prompt alone also appears in frames with the palette
                # open. Wait for the redraw triggered by Esc before sending Enter.
                terminal.expect(b"\x1b[2J", b"/exit", b"Enter send", b"\x1b[?25h", raw=True)
                terminal.send(b"\r")
                terminal.expect(b"\x1b[?2004l", b"\x1b[?1049l", raw=True)
                self.assertEqual(terminal.wait_for_exit(), 0)
                self.assertEqual(termios.tcgetattr(terminal.slave), terminal.original_modes)

    def test_active_task_rail_resizes_and_releases_transcript_width_on_completion_or_clear(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = Path(shutil.which(requested)).resolve()
        # This answer wraps in the split view and fits on one line in the full transcript.
        answer = "Reviewed the current project and recorded every finding for the next implementation pass."

        class Model(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                message = request["messages"][-1]["content"]
                updates = {
                    "Begin the project": {"op": "create", "tasks": ["Read source", "Verify output"]},
                    "Finish the project": {"op": "set", "ids": [1, 2], "status": "done"},
                }
                reply = "TURNQ_TASKLIST\n" + json.dumps(updates[message]) if message in updates else answer
                chunk = json.dumps({"choices": [{"delta": {"content": reply}, "finish_reason": "stop"}]})
                payload = f"data: {chunk}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with tempfile.TemporaryDirectory(prefix="turnq-task-rail-") as directory, HTTPServer(
            ("127.0.0.1", 0), Model
        ) as server:
            root = Path(directory)
            config = root / "config/turnq/config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                'schema=1\ndefault_profile="qa"\n[profiles.qa]\nprovider="local-openai-compatible"\n'
                f'model="task-fixture"\ntasklist=true\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
            )
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with Terminal(binary, root, cols=108, rows=32) as terminal:
                    terminal.expect("Message TurnQ")
                    terminal.send(b"Begin the project\r")
                    frame = terminal.expect_regions(
                        left=("Reviewed the current project",), right=("Tasks", "0/2 done", "Read source")
                    )
                    self.assertFalse(any(answer in text for _, _, text in frame))
                    terminal.send(b"/tasks start 2\r")
                    terminal.expect_regions(right=("[~] 2. Verify output", "[ ] 1. Read source"))
                    terminal.resize(60, 22)
                    frame = terminal.expect_regions(left=("Tasks 0/2", "Verify output"))
                    compact_row = next(row for row, _, text in frame if "Tasks 0/2" in text)
                    compact = "".join(text for row, _, text in frame if row == compact_row)
                    self.assertIn("[~] Verify output", compact)
                    self.assertFalse(any("0/2 done" in text and col > 30 for _, col, text in frame))
                    terminal.resize(108, 32)
                    terminal.expect_regions(left=("Reviewed the current project",), right=("0/2 done", "Verify output"))

                    terminal.send(b"Finish the project\r")
                    frame = terminal.expect_regions(left=(answer, "Tasks · 2/2 done"), without_right=("Tasks",))
                    self.assertEqual(sum("Tasks · 2/2 done" in text for _, _, text in frame), 1)
                    terminal.send(b"/tasks\r")
                    terminal.expect_regions(left=("[x] 1. Read source", "[x] 2. Verify output"))
                    terminal.send(b"/tasks reopen 2\r")
                    terminal.expect_regions(right=("1/2 done", "Verify output"))
                    terminal.send(b"/tasks clear\r")
                    terminal.expect_regions(left=(answer,), without_right=("Tasks",))
                    terminal.send(b"/exit\r")
                    self.assertEqual(terminal.wait_for_exit(), 0)
            finally:
                server.shutdown()
                worker.join(timeout=TIMEOUT)

    def test_custom_segment_can_bind_to_an_extension_rail_field(self):
        with tempfile.TemporaryDirectory(prefix="turnq-extension-footer-") as temporary:
            with self.extension_terminal(Path(temporary), cols=128) as terminal:
                terminal.expect("Message TurnQ", "Enter send")
                terminal.send(b"/statusline set Pinned {rail.Context estimate}\r")
                terminal.expect_footer("Pinned —", "Enter send")
                terminal.send(b"/style-panel\r")
                terminal.expect_footer("Pinned 0%", "Enter send")
                terminal.send(b"/exit\r")
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_extension_rail_and_modal_return_to_the_wide_composer(self):
        with tempfile.TemporaryDirectory(prefix="turnq-extension-wide-") as temporary:
            with self.extension_terminal(Path(temporary), cols=128) as terminal:
                terminal.expect("Message TurnQ", "Enter send")
                terminal.send(b"/style-panel Rail context\r")
                terminal.expect("Plugin context", "Prompt style", "Rail context")
                terminal.send(b"/tasks add Verify plugin\r")
                terminal.expect_regions(right=("0/1 done", "Verify plugin", "Prompt style", "Rail context"))
                terminal.send(b"\x06")  # Ctrl+F focuses the rail.
                terminal.expect("Plugin context", "Rail context", "Esc back")
                terminal.send(b"\x1b")
                terminal.expect("Message TurnQ", "Enter send")
                terminal.send(b"/tasks clear\r")
                terminal.expect_regions(right=("Prompt style", "Rail context"), without_right=("Tasks",))

                terminal.send(b"Draft survives")
                terminal.expect("Draft survives")
                terminal.send(b"\x10style-details Modal context\r")  # Ctrl+P preserves the draft.
                terminal.expect("Prompt style details", "Modal context", "Prompt prefix", "Esc back")
                terminal.send(b"\x1b")
                terminal.expect("Draft survives", "Enter send")
                terminal.send(b"\r")
                terminal.expect("You wrote: Draft survives")

                terminal.send(b"/exit\r")
                terminal.expect(b"\x1b[?1049l", raw=True)
                self.assertEqual(terminal.wait_for_exit(), 0)

    def test_extension_rail_opens_a_dismissible_narrow_overlay(self):
        with tempfile.TemporaryDirectory(prefix="turnq-extension-narrow-") as temporary:
            with self.extension_terminal(Path(temporary), cols=55) as terminal:
                terminal.expect("Message TurnQ", "Enter send")
                terminal.send(b"/style-panel Narrow context\r")
                terminal.expect("Prompt style", "Narrow context", "Prefix")
                terminal.send(b"\x1b")
                terminal.expect("Message TurnQ", "Enter send")
                terminal.send(b"After dismissing rail\r")
                terminal.expect("You wrote: After dismissing rail")

                terminal.send(b"/exit\r")
                terminal.expect(b"\x1b[?1049l", raw=True)
                self.assertEqual(terminal.wait_for_exit(), 0)

    def extension_terminal(self, root, *, cols):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = shutil.which(requested)
        self.assertIsNotNone(binary, "Build TurnQ or set TURNQ_BIN to an installed executable.")
        config = root / "config/turnq/config.toml"
        config.parent.mkdir(parents=True)
        manifest = ROOT / "examples/prompt-style/turnq-plugin.toml"
        config.write_text(
            'schema = 1\ndefault_profile = "demo"\n'
            '[profiles.demo]\nprovider = "demo"\nmodel = "offline-demo"\n'
            '[[profiles.demo.extensions]]\n'
            f'manifest = {json.dumps(str(manifest))}\nactions = true\n',
            encoding="utf-8",
        )
        return Terminal(Path(binary).resolve(), root, cols=cols)
