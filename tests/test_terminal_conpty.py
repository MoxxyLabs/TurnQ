"""Exercise the chat screen in a Windows pseudo-console with a built TurnQ binary.

Needs the pywinpty package, which the POSIX terminal tests do not.
"""

import os
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest

from test_terminal_pty import DEMO, TIMEOUT, Screen, binary

if os.name == "nt":
    from winpty import PtyProcess


class ConsoleScreen(Screen):
    """The pseudo-console redraws with a few more controls than TurnQ writes itself."""

    def control(self, parameters, final):
        rows, cols = self.size
        count = max(int(parameters) if parameters.isdigit() else 1, 1)
        if final == "A":
            self.row = max(self.row - count, 0)
        elif final == "B":
            self.row = min(self.row + count, rows - 1)
        elif final == "C":
            self.col = min(self.col + count, cols - 1)
        elif final == "D":
            self.col = max(self.col - count, 0)
        elif final == "d":
            self.row = min(count, rows) - 1
        elif final == "X" and self.row < rows:
            stop = min(self.col + count, cols)
            self.cells[self.row][self.col:stop] = [" "] * (stop - self.col)
        else:
            super().control(parameters, final)


class Console:
    def __init__(self, root, config, cols=100, rows=30):
        self.root = root
        self.config = config
        self.size = (rows, cols)
        self.screen = ConsoleScreen(rows, cols)
        self.output = queue.Queue()

    def __enter__(self):
        env = {key: value for key, value in os.environ.items() if not key.startswith("TURNQ_")}
        env.update(
            TURNQ_CONFIG=str(self.config),
            TURNQ_STATE_DIR=str(self.root / "state"),
            TURNQ_NO_UPDATE_CHECK="1",
            NO_COLOR="1",
            # Windows Terminal sets this. TurnQ then draws the symbols the tests read.
            WT_SESSION="turnq-console-test",
        )
        self.process = PtyProcess.spawn(
            [str(binary())], cwd=str(self.root), env=env, dimensions=self.size
        )
        threading.Thread(target=self.pump, daemon=True).start()
        return self

    def __exit__(self, *_):
        if self.process.isalive():
            self.process.terminate(force=True)

    def pump(self):
        while True:
            try:
                data = self.process.read(65536)
            except EOFError:
                return
            if data:
                self.output.put(data)

    def type(self, text):
        """Keys with the pauses of a keyboard. Without them the console reports a paste."""
        for key in text:
            self.process.write(key)
            time.sleep(0.06)

    def paste(self, text):
        self.process.write(text)

    def read(self, timeout):
        try:
            data = self.output.get(timeout=timeout)
        except queue.Empty:
            return False
        self.screen.feed(data.encode())
        return True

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
            if remaining <= 0:
                break
            self.read(min(0.05, remaining))
        raise AssertionError(
            f"Expected {markers!r} without {absent!r}, running: {self.process.isalive()}, "
            f"screen:\n{self.screen.text()}"
        )

    def settle(self, seconds):
        """Read for a while, so a late redraw reaches the screen."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.read(0.05)

    def wait_for_exit(self):
        deadline = time.monotonic() + TIMEOUT
        while self.process.isalive():
            if time.monotonic() > deadline:
                raise AssertionError("TurnQ did not exit after its final input")
            self.read(0.05)


@unittest.skipUnless(os.name == "nt", "needs a Windows pseudo-console")
class ConsoleTests(unittest.TestCase):
    def test_typed_text_is_sent_and_pasted_lines_stay_in_the_composer(self):
        with tempfile.TemporaryDirectory(prefix="turnq-console-") as temporary:
            root = Path(temporary)
            config = root / "config.toml"
            config.write_text(DEMO)
            with Console(root, config) as console:
                console.expect("offline-demo is ready", "Message TurnQ")
                console.type("Hello\r")
                console.expect("You wrote: Hello", "Enter send")

                # The console reports pasted text as key presses. Its line breaks
                # must not send the message.
                console.paste("first pasted\rsecond pasted\r")
                console.expect("first pasted", "second pasted")
                console.settle(1.0)
                self.assertNotIn("You wrote: first pasted", console.screen.text())

                console.type("\r")
                console.expect("You wrote: first pasted")
                console.type("/exit\r")
                console.wait_for_exit()


if __name__ == "__main__":
    unittest.main()
