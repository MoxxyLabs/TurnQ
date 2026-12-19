#!/usr/bin/env python3
"""Check that a TurnQ tree still installs and updates from the canonical repository.

Usage: provenance.py [TREE]

Fails when an installer, the updater or a doc points at another repository's
releases, or when a command that release users are told to run is no longer
compiled into the default build.
"""

import re
import subprocess
import sys
from pathlib import Path

REPO = "MoxxyLabs/TurnQ"

# Each file must contain its line exactly. A missing file fails too.
PINS = {
    "install.sh": f"releases=https://github.com/{REPO}/releases",
    "install.ps1": f"$releases = 'https://github.com/{REPO}/releases'",
    "crates/turnq-cli/Cargo.toml": f'repository = "https://github.com/{REPO}"',
    "crates/turnq-cli/src/update.rs": f'pub const GITHUB_REPO: &str = "{REPO}";',
}

# Modules behind `turnq install`, `turnq login|pull|adapter` and `turnq update`.
# They must be declared in main.rs without a cfg gate.
MAIN_RS = "crates/turnq-cli/src/main.rs"
RELEASE_MODULES = ("install", "portal", "update")

OWNER, NAME = REPO.split("/")
# Owners that test fixtures use as a stand-in.
ALLOWED_OWNERS = {OWNER.lower(), "example"}
REPO_REFERENCE = re.compile(
    r"(?:github\.com|githubusercontent\.com|api\.github\.com/repos)[/:]"
    rf"([A-Za-z0-9_.-]+)/{re.escape(NAME)}(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)


def tracked_files(tree):
    listing = subprocess.run(
        ["git", "-C", str(tree), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    return [name for name in listing.decode().split("\0") if name]


def read_text(path):
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def check(tree):
    problems = []

    for name, line in PINS.items():
        text = read_text(tree / name)
        if text is None:
            problems.append(f"{name}: file is missing")
        elif line not in text.splitlines():
            problems.append(f"{name}: expected the line `{line}`")

    main_rs = read_text(tree / MAIN_RS)
    if main_rs is None:
        problems.append(f"{MAIN_RS}: file is missing")
    else:
        lines = main_rs.splitlines()
        for module in RELEASE_MODULES:
            declaration = f"mod {module};"
            if declaration not in lines:
                problems.append(f"{MAIN_RS}: expected `{declaration}`")
                continue
            before = lines[lines.index(declaration) - 1].strip()
            if before.startswith("#[cfg"):
                problems.append(
                    f"{MAIN_RS}: `{declaration}` is behind `{before}`, "
                    "so release builds lose its commands"
                )

    for name in tracked_files(tree):
        text = read_text(tree / name)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for match in REPO_REFERENCE.finditer(line):
                if match.group(1).lower() not in ALLOWED_OWNERS:
                    problems.append(
                        f"{name}:{number}: points at {match.group(1)}/{NAME}, "
                        f"expected {REPO}"
                    )

    return problems


def main():
    tree = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    problems = check(tree)
    if problems:
        print(f"Provenance check failed ({len(problems)}):", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"Provenance check passed: releases and updates come from {REPO}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
