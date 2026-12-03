#!/usr/bin/env python3
"""Render Formula/turnq.rb from a TurnQ GitHub release tag and SHA256SUMS."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.request import urlopen


TARGETS = {
    "mac_arm": "aarch64-apple-darwin",
    "mac_intel": "x86_64-apple-darwin",
    "linux_arm": "aarch64-unknown-linux-gnu",
    "linux_intel": "x86_64-unknown-linux-gnu",
}

TEMPLATE = '''class Turnq < Formula
  desc "Terminal for local and cloud language models with LoRA routing, evals, and foundry"
  homepage "https://github.com/MoxxyLabs/TurnQ"
  version "{version}"
  license "MIT"

  head do
    url "https://github.com/MoxxyLabs/TurnQ.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/{tag}/turnq-{tag}-aarch64-apple-darwin.tar.gz"
      sha256 "{mac_arm}"
    end
    on_intel do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/{tag}/turnq-{tag}-x86_64-apple-darwin.tar.gz"
      sha256 "{mac_intel}"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/{tag}/turnq-{tag}-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "{linux_arm}"
    end
    on_intel do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/{tag}/turnq-{tag}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "{linux_intel}"
    end
  end

  def install
    if build.head?
      system "cargo", "install", *std_cargo_args(path: "crates/turnq-cli")
    else
      bin.install "turnq"
    end
  end

  test do
    assert_match "turnq", shell_output("#{{bin}}/turnq --version")
  end
end
'''


def parse_sums(raw: str) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in raw.splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})\s+(\S+)", line.strip())
        if m:
            sums[m.group(2)] = m.group(1)
    return sums


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="Release tag, e.g. v0.1.0-alpha.4")
    ap.add_argument("--sums-file", help="Local SHA256SUMS file (defaults to downloading from GitHub release)")
    ap.add_argument("--out", default="Formula/turnq.rb", help="Output formula path")
    args = ap.parse_args()

    tag = args.tag if args.tag.startswith("v") else f"v{args.tag}"
    version = tag.removeprefix("v")
    if args.sums_file:
        raw = Path(args.sums_file).read_text(encoding="utf-8")
    else:
        url = f"https://github.com/MoxxyLabs/TurnQ/releases/download/{tag}/SHA256SUMS"
        with urlopen(url, timeout=30) as resp:
            raw = resp.read().decode("ascii")

    sums = parse_sums(raw)
    values = {"tag": tag, "version": version}
    for key, triple in TARGETS.items():
        asset = f"turnq-{tag}-{triple}.tar.gz"
        if asset not in sums:
            raise SystemExit(f"Missing {asset} in SHA256SUMS")
        values[key] = sums[asset]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.format(**values), encoding="utf-8")
    print(f"Wrote {out} for {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
