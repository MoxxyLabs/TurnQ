"""Select a TurnQ release commit, package its binaries, and publish verified assets."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile


PROMOTION_FILE = ".github/release-version"
TARGETS = {
    "x86_64-unknown-linux-gnu": b"\x3e\x00",
    "aarch64-unknown-linux-gnu": b"\xb7\x00",
    "x86_64-apple-darwin": b"\x07\x00\x00\x01",
    "aarch64-apple-darwin": b"\x0c\x00\x00\x01",
    "x86_64-pc-windows-msvc": b"\x64\x86",
}
NUMBER = r"(?:0|[1-9][0-9]*)"
PRE_ID = rf"(?:{NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
BUILD_ID = r"[0-9A-Za-z-]+"
TAG_PATTERN = re.compile(
    rf"v{NUMBER}\.{NUMBER}\.{NUMBER}(?:-({PRE_ID}(?:\.{PRE_ID})*))?"
    rf"(?:\+{BUILD_ID}(?:\.{BUILD_ID})*)?"
)
DIST = Path("dist")
MANIFEST = "SHA256SUMS"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def output(*args):
    return subprocess.check_output(args, text=True).rstrip("\n")


def parse_tag(tag):
    match = TAG_PATTERN.fullmatch(tag)
    require(match, f"Expected a v-prefixed SemVer tag, got {tag!r}")
    return match.group(1) is not None


def cargo_tag(commit):
    manifest = tomllib.loads(output("git", "show", f"{commit}:Cargo.toml"))
    return f"v{manifest['workspace']['package']['version']}"


def local_tag_commit(ref):
    result = subprocess.run(["git", "show-ref", "--verify", "--quiet", ref])
    if result.returncode == 1:
        return None
    result.check_returncode()
    return output("git", "rev-parse", "--verify", f"{ref}^{{commit}}")


def select_release():
    ref = os.environ["GITHUB_REF"]
    event = os.environ["GITHUB_EVENT_NAME"]
    event_commit = output("git", "rev-parse", "HEAD")
    requested_tag = os.environ.get("REQUESTED_TAG", "")
    create_tag = False
    if event == "push" and ref.startswith("refs/tags/"):
        tag = ref.removeprefix("refs/tags/")
    elif event == "push" and ref == "refs/heads/main":
        before = os.environ["PUSH_BEFORE"]
        if before != "0" * 40:
            changed_path = output("git", "diff", "--name-only", before, event_commit, "--", PROMOTION_FILE)
            require(changed_path == PROMOTION_FILE, f"Push must change {PROMOTION_FILE}")
        tag = output("git", "show", f"{event_commit}:{PROMOTION_FILE}")
        create_tag = True
    elif event == "workflow_dispatch" and ref == "refs/heads/main":
        tag = requested_tag or cargo_tag(event_commit)
        create_tag = True
    else:
        raise SystemExit(f"Release event {event!r} is unsupported on {ref!r}")

    parse_tag(tag)
    commit = event_commit
    tagged_commit = local_tag_commit(f"refs/tags/{tag}")
    if event == "workflow_dispatch" and requested_tag and tagged_commit:
        commit = tagged_commit
    if tagged_commit:
        require(tagged_commit == commit, f"{tag} already points to {tagged_commit}, expected {commit}")
        create_tag = False
    else:
        require(create_tag, f"Tag {tag} is missing")

    actual_tag = cargo_tag(commit)
    require(tag == actual_tag, f"Tag {tag} does not match Cargo version {actual_tag} at {commit}")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], check=True)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as outputs:
        print(f"tag={tag}", file=outputs)
        print(f"commit={commit}", file=outputs)
        print(f"create_tag={str(create_tag).lower()}", file=outputs)


def asset_names(tag, target):
    if "windows" in target:
        return f"turnq-{tag}-{target}.zip", "turnq.exe"
    return f"turnq-{tag}-{target}.tar.gz", "turnq"


def check_architecture(data, target):
    machine = TARGETS[target]
    if "linux" in target:
        valid = data.startswith(b"\x7fELF\x02\x01") and data[18:20] == machine
    elif "darwin" in target:
        valid = data.startswith(b"\xcf\xfa\xed\xfe") and data[4:8] == machine
    else:
        offset = int.from_bytes(data[60:64], "little")
        valid = data.startswith(b"MZ") and offset >= 64 and data[offset:offset + 6] == b"PE\0\0" + machine
    require(valid, f"The executable does not match {target}")


def read_binary(path, binary, target):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            require(archive.namelist() == [binary], f"{path} must contain only {binary} at its root")
            mode = archive.getinfo(binary).external_attr >> 16
            require(mode & 0o170000 == 0o100000, f"{path} must contain a regular file")
            data = archive.read(binary)
    else:
        with tarfile.open(path, "r:gz") as archive:
            members = archive.getmembers()
            require(len(members) == 1, f"{path} must contain one entry")
            member = members[0]
            require(member.name == binary and member.isfile(), f"{path} must contain only {binary} at its root")
            require(member.mode & 0o111 == 0o111, f"{path} must contain an executable binary")
            with archive.extractfile(member) as extracted:
                data = extracted.read()
    check_architecture(data, target)
    return data


def package(tag, target):
    filename, binary = asset_names(tag, target)
    data = (Path("target") / target / "release" / binary).read_bytes()
    DIST.mkdir(exist_ok=True)
    path = DIST / filename
    if path.suffix == ".zip":
        entry = zipfile.ZipInfo(binary)
        entry.create_system = 3  # Store the regular-file mode independently of the packaging host.
        entry.external_attr = 0o100755 << 16
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    else:
        entry = tarfile.TarInfo(binary)
        entry.mode = 0o755
        entry.size = len(data)
        with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                archive.addfile(entry, io.BytesIO(data))

    with tempfile.TemporaryDirectory() as directory:
        executable = Path(directory).resolve() / binary
        executable.write_bytes(read_binary(path, binary, target))
        executable.chmod(0o755)
        version = output(executable, "--version")
        require(version == f"turnq {tag[1:]}", f"{filename} reports unexpected version {version!r}")


def digest(path):
    with path.open("rb") as asset:
        return hashlib.file_digest(asset, "sha256").hexdigest()


def verify_dist(tag, write_manifest=False):
    filenames = {asset_names(tag, target)[0] for target in TARGETS}
    expected_names = filenames if write_manifest else filenames | {MANIFEST}
    require({asset.name for asset in DIST.iterdir()} == expected_names, "Unexpected release artifact set")
    for target in TARGETS:
        filename, binary = asset_names(tag, target)
        read_binary(DIST / filename, binary, target)
    hashes = {name: digest(DIST / name) for name in sorted(filenames)}
    manifest = "".join(f"{checksum}  {name}\n" for name, checksum in hashes.items()).encode("ascii")
    if write_manifest:
        (DIST / MANIFEST).write_bytes(manifest)
    else:
        require((DIST / MANIFEST).read_bytes() == manifest, "Release SHA256SUMS differs from the archives")
    return hashes | {MANIFEST: digest(DIST / MANIFEST)}


def api(repo, path, *args):
    return output("gh", "api", f"repos/{repo}/{path}", *args)


def api_pages(repo, path):
    pages = json.loads(api(repo, f"{path}?per_page=100", "--paginate", "--slurp"))
    return [entry for page in pages for entry in page]


def release_for_tag(repo, tag):
    matching = [release for release in api_pages(repo, "releases") if release["tag_name"] == tag]
    require(len(matching) <= 1, f"Multiple releases already use {tag}")
    return next(iter(matching), None)


def remote_tag_commit(tag):
    ref = f"refs/tags/{tag}"
    peeled_ref = ref + "^{}"
    entries = output("git", "ls-remote", "--tags", "origin", ref, peeled_ref).splitlines()
    refs = {name: sha for sha, name in (entry.split("\t") for entry in entries)}
    return refs.get(peeled_ref, refs.get(ref))


def release_assets(repo, release):
    assets = api_pages(repo, f"releases/{release['id']}/assets")
    require(len({asset["name"] for asset in assets}) == len(assets), "Duplicate release asset names")
    return {asset["name"]: asset for asset in assets}


def matches(asset, checksum):
    return asset.get("state") == "uploaded" and asset.get("digest") == f"sha256:{checksum}"


def verify_remote_assets(assets, hashes):
    require(assets.keys() == hashes.keys(), "GitHub does not have the expected release asset set")
    for name, checksum in hashes.items():
        require(matches(assets[name], checksum), f"GitHub asset {name} has an unexpected digest or state")


def verify_existing_release(repo, tag, release, hashes):
    # A different runner image may rebuild different bytes. Check the original release against its own manifest.
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(["gh", "release", "download", tag, "--repo", repo, "--dir", directory,
                        "--pattern", MANIFEST], check=True)
        manifest_path = Path(directory) / MANIFEST
        lines = manifest_path.read_text(encoding="ascii").splitlines()
        names = sorted(hashes.keys() - {MANIFEST})
        require(len(lines) == len(names), "Published manifest has an unexpected number of lines")
        published_hashes = {}
        for line, name in zip(lines, names):
            match = re.fullmatch(r"([0-9a-f]{64})  " + re.escape(name), line)
            require(match, f"Published manifest has an invalid entry for {name}")
            published_hashes[name] = match.group(1)
        published_hashes[MANIFEST] = digest(manifest_path)
    verify_remote_assets(release_assets(repo, release), published_hashes)


def publish(tag, commit, create_tag):
    hashes = verify_dist(tag)
    prerelease = parse_tag(tag)
    repo = os.environ["GITHUB_REPOSITORY"]
    marker = f"<!-- TurnQ release commit: {commit} -->"
    release = release_for_tag(repo, tag)

    if remote_tag_commit(tag) is None:
        require(create_tag and release is None, f"Refusing to recreate missing tag {tag}")
        api(repo, "git/refs", "--method", "POST", "-f", f"ref=refs/tags/{tag}", "-f", f"sha={commit}")
    require(remote_tag_commit(tag) == commit, f"Remote tag {tag} does not point to {commit}")

    if release is None:
        notes = f"{marker}\n\nSee the [installation guide](https://github.com/{repo}/blob/{commit}/docs/install.md)."
        subprocess.run([
            "gh", "release", "create", tag, "--repo", repo, "--verify-tag", "--draft", "--latest=false",
            f"--prerelease={str(prerelease).lower()}", "--title", f"TurnQ {tag}",
            "--notes", notes, "--generate-notes",
        ], check=True)
        release = release_for_tag(repo, tag)
        require(release is not None, f"Could not find draft release {tag}")

    require(release["prerelease"] == prerelease, f"Release {tag} has the wrong prerelease setting")
    require(marker in (release["body"] or ""), f"Release {tag} does not record {commit} as its source")
    if not release["draft"]:
        verify_existing_release(repo, tag, release, hashes)
        print(f"Release {tag} is already published: {release['html_url']}")
        return

    uploaded = release_assets(repo, release)
    require(uploaded.keys() <= hashes.keys(), f"Draft {tag} contains unexpected assets")
    pending = [str(DIST / name) for name, checksum in hashes.items()
               if not matches(uploaded.get(name, {}), checksum)]
    if pending:
        subprocess.run(["gh", "release", "upload", tag, "--repo", repo, "--clobber", *pending], check=True)
    verify_remote_assets(release_assets(repo, release), hashes)
    require(remote_tag_commit(tag) == commit, f"Remote tag {tag} changed during upload")

    latest = "false" if prerelease else "legacy"  # GitHub considers the release date and higher SemVer.
    published = json.loads(api(repo, f"releases/{release['id']}", "--method", "PATCH", "-F", "draft=false",
                               "-f", f"make_latest={latest}"))
    require(not published["draft"] and published["prerelease"] == prerelease, "Unexpected release state")
    print(published["html_url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("select")
    package_parser = commands.add_parser("package")
    package_parser.add_argument("tag")
    package_parser.add_argument("target", choices=TARGETS)
    commands.add_parser("manifest").add_argument("tag")
    publish_parser = commands.add_parser("publish")
    publish_parser.add_argument("tag")
    publish_parser.add_argument("commit")
    publish_parser.add_argument("create_tag", choices=("true", "false"))
    args = parser.parse_args()
    if args.command == "select":
        select_release()
        return
    parse_tag(args.tag)
    if args.command == "package":
        package(args.tag, args.target)
    elif args.command == "manifest":
        verify_dist(args.tag, write_manifest=True)
    else:
        require(re.fullmatch(r"[0-9a-f]{40}", args.commit), "Invalid source commit")
        publish(args.tag, args.commit, args.create_tag == "true")


if __name__ == "__main__":
    main()
