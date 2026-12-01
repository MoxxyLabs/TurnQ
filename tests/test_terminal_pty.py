"""Exercise the Linux first-run terminal flow using a built TurnQ binary."""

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
    def __init__(self, binary, root):
        self.binary = str(binary)
        self.root = root

    def __enter__(self):
        self.master, self.slave = pty.openpty()
        try:
            termios.tcsetwinsize(self.slave, (30, 104))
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
    def test_first_run_demo_can_chat_and_exit_by_slash_completion(self):
        requested = os.environ.get("TURNQ_BIN", str(ROOT / "target/release/turnq"))
        binary = shutil.which(requested)
        self.assertIsNotNone(binary, "Build TurnQ or set TURNQ_BIN to an installed executable.")
        with tempfile.TemporaryDirectory(prefix="turnq-terminal-") as temporary:
            root = Path(temporary)
            with Terminal(Path(binary).resolve(), root) as terminal:
                terminal.expect("Choose a provider", "Offline demo")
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
