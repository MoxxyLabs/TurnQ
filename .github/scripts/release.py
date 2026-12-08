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
import time
import tomllib
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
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
RELEASE_NOTES = Path(__file__).resolve().parents[1] / "release-notes"
PROPAGATION_DELAYS = (0, 1, 2, 4, 8)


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


BUMP_KINDS = ("alpha", "patch", "minor", "major")
VERSION_LINE = re.compile(r'(?m)^(\[workspace\.package\]\n(?:(?!\[)[^\n]*\n)*?version = ")([^"]+)(")')


def next_version(current, kind):
    """Return the version that follows ``current`` for a bump of the given kind.

    ``alpha`` advances ``X.Y.Z-alpha.N`` to ``alpha.N+1`` and starts ``alpha.1`` on the next patch
    after a stable version. ``patch`` turns a prerelease into its stable version, otherwise it
    increments Z. ``minor`` and ``major`` reset the lower fields and drop any prerelease.
    """
    require(kind in BUMP_KINDS, f"Unknown bump kind {kind!r}")
    match = re.fullmatch(rf"({NUMBER})\.({NUMBER})\.({NUMBER})(?:-(.+))?", current)
    require(match, f"Cargo version {current!r} is not plain SemVer")
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    pre = match.group(4)
    if kind == "alpha":
        if pre is None:
            return f"{major}.{minor}.{patch + 1}-alpha.1"
        alpha = re.fullmatch(rf"alpha\.({NUMBER})", pre)
        require(alpha, f"Cannot advance prerelease {pre!r} as alpha")
        return f"{major}.{minor}.{patch}-alpha.{int(alpha.group(1)) + 1}"
    if kind == "patch":
        return f"{major}.{minor}.{patch if pre else patch + 1}"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major + 1}.0.0"


def bump_manifests(root, kind):
    """Write the next workspace version into Cargo.toml and the local Cargo.lock entries."""
    cargo_toml = root / "Cargo.toml"
    cargo_lock = root / "Cargo.lock"
    manifest = cargo_toml.read_text(encoding="utf-8")
    current = tomllib.loads(manifest)["workspace"]["package"]["version"]
    new = next_version(current, kind)
    manifest, count = VERSION_LINE.subn(lambda m: f"{m.group(1)}{new}{m.group(3)}", manifest, count=1)
    require(count == 1, "Could not find version under [workspace.package] in Cargo.toml")
    require(tomllib.loads(manifest)["workspace"]["package"]["version"] == new, "Cargo.toml bump failed")

    # Local workspace packages are the lock entries without a `source`; bump those that
    # carried the old workspace version and leave registry dependencies alone.
    blocks = cargo_lock.read_text(encoding="utf-8").split("\n[[package]]\n")
    bumped = 0
    for index, block in enumerate(blocks):
        if index == 0 or "\nsource = " in block:
            continue
        old_line = f'\nversion = "{current}"\n'
        if old_line in block:
            blocks[index] = block.replace(old_line, f'\nversion = "{new}"\n', 1)
            bumped += 1
    require(bumped > 0, f"No local Cargo.lock package carries version {current}")
    cargo_toml.write_text(manifest, encoding="utf-8")
    cargo_lock.write_text("\n[[package]]\n".join(blocks), encoding="utf-8")
    return current, new


def bump(kind):
    current, new = bump_manifests(Path.cwd(), kind)
    print(f"Bumped v{current} -> v{new}")
    outputs = os.environ.get("GITHUB_OUTPUT")
    if outputs:
        with open(outputs, "a", encoding="utf-8") as handle:
            print(f"tag=v{new}", file=handle)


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


def upload_asset(repo, release, name):
    endpoint = release["upload_url"].partition("{")[0]
    expected_endpoint = f"https://uploads.github.com/repos/{repo}/releases/{release['id']}/assets"
    require(endpoint == expected_endpoint, "Unexpected GitHub release asset upload URL")
    request = Request(
        f"{endpoint}?{urlencode({'name': name})}",
        data=(DIST / name).read_bytes(),
        headers={"Accept": "application/vnd.github+json", "Content-Type": "application/octet-stream"},
        method="POST",
    )
    request.add_unredirected_header("Authorization", f"Bearer {os.environ['GH_TOKEN']}")
    for delay in PROPAGATION_DELAYS:
        if delay:
            time.sleep(delay)
        try:
            with urlopen(request, timeout=60) as response:
                require(response.status == 201, f"Unexpected response uploading {name}")
                return
        except HTTPError as error:
            if error.code != 404 or delay == PROPAGATION_DELAYS[-1]:
                raise


def wait_for_assets(repo, release, hashes):
    for delay in PROPAGATION_DELAYS:
        if delay:
            time.sleep(delay)
        assets = release_assets(repo, release)
        require(assets.keys() <= hashes.keys(), "GitHub has unexpected release assets")
        if assets.keys() == hashes.keys() and all(matches(assets[name], checksum) for name, checksum in hashes.items()):
            return
    verify_remote_assets(assets, hashes)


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


def draft_notes(repo, tag, commit, marker):
    notes_file = RELEASE_NOTES / f"{tag}.md"
    try:
        notes = notes_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return f"{marker}\n\nSee the [installation guide](https://github.com/{repo}/blob/{commit}/docs/install.md).", True
    require(notes, f"Release notes for {tag} are empty")
    return f"{marker}\n\n{notes}", False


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

    new_draft = release is None
    if new_draft:
        notes, generate_notes = draft_notes(repo, tag, commit, marker)
        release = json.loads(api(repo, "releases", "--method", "POST", "-f", f"tag_name={tag}",
                                 "-f", f"target_commitish={commit}", "-f", f"name=TurnQ {tag}",
                                 "-f", f"body={notes}", "-F", "draft=true", "-f", "make_latest=false",
                                 "-F", f"prerelease={str(prerelease).lower()}", "-F",
                                 f"generate_release_notes={str(generate_notes).lower()}"))
        require(release["draft"], f"GitHub did not create a draft for {tag}")

    require(release["tag_name"] == tag, f"GitHub returned an unexpected release for {tag}")
    require(release["prerelease"] == prerelease, f"Release {tag} has the wrong prerelease setting")
    require(marker in (release["body"] or ""), f"Release {tag} does not record {commit} as its source")
    if not release["draft"]:
        verify_existing_release(repo, tag, release, hashes)
        print(f"Release {tag} is already published: {release['html_url']}")
        return

    uploaded = {} if new_draft else release_assets(repo, release)
    require(uploaded.keys() <= hashes.keys(), f"Draft {tag} contains unexpected assets")
    for name, checksum in hashes.items():
        asset = uploaded.get(name, {})
        if matches(asset, checksum):
            continue
        if asset:
            current = json.loads(api(repo, f"releases/{release['id']}"))
            require(current["draft"] and current["tag_name"] == tag and marker in (current["body"] or ""),
                    f"Draft {tag} changed before replacing {name}")
            api(repo, f"releases/assets/{asset['id']}", "--method", "DELETE")
        upload_asset(repo, release, name)
    wait_for_assets(repo, release, hashes)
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
    commands.add_parser("bump").add_argument("kind", choices=BUMP_KINDS)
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
    if args.command == "bump":
        bump(args.kind)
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
