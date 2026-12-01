import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"
TARGET = "x86_64-unknown-linux-gnu"
PRERELEASE = "v0.1.0-alpha.1"

CURL_FIXTURE = """#!/usr/bin/env python3
import os
from pathlib import Path
import shutil
import sys

args = sys.argv[1:]
assert args[0] == "-q"
for option in ("--proto", "--proto-redir"):
    assert args[args.index(option) + 1] == "=https"
root = "https://github.com/MoxxyLabs/TurnQ/releases"
url = args[-1]
if url == root + "/latest":
    assert args[args.index("--write-out") + 1] == "%{url_effective}"
    latest = os.environ.get("TURNQ_TEST_LATEST")
    print(root + "/tag/" + latest if latest else root)
else:
    assert url.startswith(root + "/download/"), url
    version, filename = url.removeprefix(root + "/download/").split("/")
    source = Path(os.environ["TURNQ_TEST_FIXTURES"], version, filename)
    if not source.is_file():
        sys.exit(22)
    shutil.copyfile(source, args[args.index("--output") + 1])
"""

UNAME_FIXTURE = """#!/bin/sh
case "$1" in
    -s) printf '%s\\n' "$TURNQ_TEST_OS" ;;
    -m) printf '%s\\n' "$TURNQ_TEST_ARCH" ;;
    *) exit 1 ;;
esac
"""


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        bin_dir = self.root / "test bin"
        bin_dir.mkdir()
        for name, script in {"curl": CURL_FIXTURE, "uname": UNAME_FIXTURE}.items():
            executable = bin_dir / name
            executable.write_text(script)
            executable.chmod(0o755)
        self.assets = self.root / "assets"
        self.home = self.root / "test home"
        self.destination = self.root / "custom bin"
        self.environment = {
            **os.environ,
            "HOME": str(self.home),
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "TURNQ_TEST_FIXTURES": str(self.assets),
            "TURNQ_TEST_LATEST": "",
            "TURNQ_TEST_OS": "Linux",
            "TURNQ_TEST_ARCH": "x86_64",
        }

    def write_release(self, version=PRERELEASE, target=TARGET, contents=b"new binary", *, entries=None):
        directory = self.assets / version
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / f"turnq-{version}-{target}.tar.gz"
        if entries is None:
            entries = [(tarfile.TarInfo("turnq"), contents)]
        with tarfile.open(archive, "w:gz") as payload:
            for entry, data in entries:
                entry.size = len(data)
                payload.addfile(entry, io.BytesIO(data) if data else None)
        manifest = directory / "SHA256SUMS"
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        manifest.write_text(f"{digest}  {archive.name}\n")
        return archive, manifest

    def install(self, *arguments):
        return subprocess.run(
            ["sh", str(INSTALLER), *arguments],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def install_prerelease(self):
        return self.install("--version", PRERELEASE, "--install-dir", str(self.destination))

    def assert_install_failed(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertEqual(list(self.destination.iterdir()), [self.destination / "turnq"])
        self.assertEqual((self.destination / "turnq").read_bytes(), b"previous binary")

    def write_previous_installation(self):
        self.destination.mkdir()
        previous = self.destination / "turnq"
        previous.write_bytes(b"previous binary")
        previous.chmod(0o755)

    def test_latest_uses_user_home_and_executable_install(self):
        version = "v1.2.3+build.1"
        self.environment["TURNQ_TEST_LATEST"] = "v1.2.3%2Bbuild.1"
        self.write_release(version, contents=b"#!/bin/sh\nprintf 'fixture version\\n'\n")
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        binary = self.home / ".local" / "bin" / "turnq"
        self.assertEqual(list(binary.parent.iterdir()), [binary])
        self.assertEqual(binary.stat().st_mode & 0o777, 0o755)
        self.assertEqual(subprocess.check_output([binary], text=True), "fixture version\n")

    def test_platform_asset_selection_and_custom_path(self):
        for os_name, architecture, expected_target in (
            ("Linux", "x86_64", TARGET),
            ("Linux", "aarch64", "aarch64-unknown-linux-gnu"),
            ("Darwin", "x86_64", "x86_64-apple-darwin"),
            ("Darwin", "arm64", "aarch64-apple-darwin"),
        ):
            with self.subTest(os_name=os_name, architecture=architecture):
                self.environment["TURNQ_TEST_OS"] = os_name
                self.environment["TURNQ_TEST_ARCH"] = architecture
                contents = expected_target.encode()
                self.write_release(target=expected_target, contents=contents)
                result = self.install("--version", PRERELEASE, "--install-dir", self.destination.name)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((self.destination / "turnq").read_bytes(), contents)

    def test_upgrade_replaces_installed_binary(self):
        self.write_previous_installation()
        self.write_release()
        result = self.install_prerelease()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.destination.iterdir()), [self.destination / "turnq"])
        self.assertEqual((self.destination / "turnq").read_bytes(), b"new binary")

    def test_failed_checksum_keeps_installed_binary(self):
        self.write_previous_installation()
        archive, _ = self.write_release()
        archive.write_bytes(b"changed payload")
        self.assert_install_failed(self.install_prerelease(), "SHA-256 mismatch")

    def test_missing_duplicate_or_malformed_checksum_keeps_installed_binary(self):
        self.write_previous_installation()
        _, manifest = self.write_release()
        matching = manifest.read_text()
        for invalid in ("", matching + matching, matching.replace("  ", " ")):
            with self.subTest(manifest=invalid):
                manifest.write_text(invalid)
                self.assert_install_failed(self.install_prerelease(), "exactly one valid SHA-256 entry")

    def test_unexpected_or_nonregular_archive_entries_keep_installed_binary(self):
        self.write_previous_installation()
        symlink = tarfile.TarInfo("turnq")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "../outside"
        for entries, error in (
            ([(tarfile.TarInfo("../outside"), b"wrong path")], "exactly one file named turnq"),
            ([(tarfile.TarInfo("turnq"), b"one"), (tarfile.TarInfo("turnq"), b"two")], "exactly one file named turnq"),
            ([(symlink, b"")], "regular file named turnq"),
            ([(tarfile.TarInfo("turnq"), b"")], "empty turnq"),
        ):
            with self.subTest(entries=entries):
                self.write_release(entries=entries)
                self.assert_install_failed(self.install_prerelease(), error)
                self.assertFalse((self.root / "outside").exists())

    def test_latest_does_not_fall_back_to_prerelease(self):
        for latest in ("", PRERELEASE):
            self.environment["TURNQ_TEST_LATEST"] = latest
            result = self.install()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("pass --version TAG", result.stderr)
            self.assertFalse(self.home.exists())

    def test_help_and_invalid_cli(self):
        help_result = self.install("--help")
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("Usage:", help_result.stdout)
        for arguments in (
            ("--version",),
            ("--version", "v1.2.3\ninvalid"),
            ("--version", "v1.2.3-alpha.01"),
            ("--version", "../../other"),
            ("--install-dir",),
            ("--unsupported-option",),
        ):
            with self.subTest(arguments=arguments):
                self.assertNotEqual(self.install(*arguments).returncode, 0)
        self.environment["TURNQ_TEST_ARCH"] = "riscv64"
        self.assertIn("unsupported host", self.install().stderr)


if __name__ == "__main__":
    unittest.main()
