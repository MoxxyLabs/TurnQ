"""Exercise the Linux first-run terminal flow using a built TurnQ binary."""

import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest

if sys.platform == "linux":
    import pty
    import termios


ROOT = Path(__file__).resolve().parents[1]
CSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
TIMEOUT = 8


class Terminal:
    def __init__(self, binary, root, *, cols=104, rows=30):
        self.binary = str(binary)
        self.root = root
        self.size = (rows, cols)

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
            self.process = subprocess.Popen(
                [self.binary],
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
        os.write(self.master, keys)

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
                return
        tail = CSI.sub(b"", received).decode("utf-8", errors="replace")[-1600:]
        raise AssertionError(
            f"Expected {markers!r}, exit code {self.process.poll()}, output tail {tail!r}"
        )


@unittest.skipUnless(sys.platform == "linux", "Linux PTY regression")
class TerminalTests(unittest.TestCase):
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
                self.assertEqual(terminal.process.wait(timeout=TIMEOUT), 0)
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
                terminal.send(b"\x1b[B\x1b[B\r")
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

                terminal.send(b"/ex")
                terminal.expect("Commands", "/exit", "Tab complete")
                # Close the palette after Tab. Enter then submits the completed
                # draft, so a selected menu entry cannot mask broken completion.
                terminal.send(b"\t\x1b")
                terminal.expect("Enter send")
                terminal.send(b"\r")
                terminal.expect(b"\x1b[?2004l", b"\x1b[?1049l", raw=True)
                self.assertEqual(terminal.process.wait(timeout=TIMEOUT), 0)
                self.assertEqual(termios.tcgetattr(terminal.slave), terminal.original_modes)

    def test_extension_rail_and_modal_return_to_the_wide_composer(self):
        with tempfile.TemporaryDirectory(prefix="turnq-extension-wide-") as temporary:
            with self.extension_terminal(Path(temporary), cols=128) as terminal:
                terminal.expect("Message TurnQ", "Enter send")
                terminal.send(b"/style-panel Rail context\r")
                terminal.expect("Plugin context", "Prompt style", "Rail context")
                terminal.send(b"\x06")  # Ctrl+F focuses the rail.
                terminal.expect("Plugin context", "Rail context", "Esc back")
                terminal.send(b"\x1b")
                terminal.expect("Message TurnQ", "Enter send")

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
                self.assertEqual(terminal.process.wait(timeout=TIMEOUT), 0)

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
                self.assertEqual(terminal.process.wait(timeout=TIMEOUT), 0)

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
