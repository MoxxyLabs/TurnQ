from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/release.py"
SPEC = importlib.util.spec_from_file_location("turnq_release", SCRIPT)
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


class ReleasePublicationTests(unittest.TestCase):
    def test_publishes_by_returned_id_when_draft_tag_listing_is_stale(self):
        repo = "example/TurnQ"
        tag = "v0.1.0-alpha.2"
        commit = "1" * 40
        marker = f"<!-- TurnQ release commit: {commit} -->"
        release_id = 724
        release_path = f"releases/{release_id}"
        releases_path = "releases?per_page=100"
        assets_path = f"{release_path}/assets?per_page=100"
        upload_url = f"https://uploads.github.com/repos/{repo}/{release_path}/assets"
        published_url = f"https://github.com/{repo}/releases/tag/{tag}"
        draft = {
            "id": release_id,
            "tag_name": tag,
            "draft": True,
            "prerelease": True,
            "body": marker,
            "upload_url": upload_url + "{?name,label}",
        }
        published = {**draft, "draft": False, "html_url": published_url}
        payload = b"verified asset contents"
        digest = sha256(payload).hexdigest()
        asset = {"name": "SHA256SUMS", "state": "uploaded", "digest": f"sha256:{digest}"}
        asset_reads = iter(([], [{**asset, "digest": None}], [asset]))

        def fake_api(_repo, path, *args):
            if path == releases_path:
                return "[[]]"  # GitHub has not indexed the draft under its tag yet.
            if path == "releases" and "POST" in args:
                curated = (release.RELEASE_NOTES / f"{tag}.md").read_text(encoding="utf-8").strip()
                self.assertIn(f"body={marker}\n\n{curated}", args)
                self.assertIn("generate_release_notes=false", args)
                return json.dumps({**draft, "body": f"{marker}\n\n{curated}"})
            if path == assets_path:
                return json.dumps([next(asset_reads)])
            if path == release_path and "PATCH" in args:
                return json.dumps(published)
            self.fail(f"Unexpected API request: {path} {args}")

        with (
            tempfile.TemporaryDirectory() as dist,
            patch.dict(os.environ, GITHUB_REPOSITORY=repo, GH_TOKEN="test-token"),
            patch.object(release, "DIST", Path(dist)),
            patch.object(release, "verify_dist", return_value={asset["name"]: digest}),
            patch.object(release, "remote_tag_commit", return_value=commit),
            patch.object(release, "api", side_effect=fake_api) as api,
            patch.object(release.subprocess, "run", side_effect=AssertionError("Unexpected command")),
            patch.object(release, "urlopen", return_value=nullcontext(SimpleNamespace(status=201))) as upload,
            patch.object(release.time, "sleep") as sleep,
            redirect_stdout(io.StringIO()) as output,
        ):
            (Path(dist) / asset["name"]).write_bytes(payload)
            release.publish(tag, commit, create_tag=False)

        request = upload.call_args.args[0]
        self.assertEqual(request.full_url, upload_url + "?name=SHA256SUMS")
        self.assertEqual(request.data, payload)
        self.assertEqual(
            [call.args[1] for call in api.call_args_list],
            [releases_path, "releases", assets_path, assets_path, assets_path, release_path],
        )
        self.assertEqual([call.args for call in sleep.call_args_list], [(1,), (2,)])
        self.assertEqual(output.getvalue().strip(), published_url)

    def test_unlisted_tag_uses_generated_notes_and_commit_pinned_guide(self):
        commit = "2" * 40
        marker = f"<!-- TurnQ release commit: {commit} -->"
        notes, generated = release.draft_notes("example/TurnQ", "v9.9.9", commit, marker)
        self.assertTrue(generated)
        self.assertTrue(notes.startswith(marker + "\n\n"))
        self.assertIn(f"https://github.com/example/TurnQ/blob/{commit}/docs/install.md", notes)


class ReleaseBumpTests(unittest.TestCase):
    def test_next_version(self):
        cases = [
            ("0.1.0-alpha.51", "alpha", "0.1.0-alpha.52"),
            ("0.1.0-alpha.9", "alpha", "0.1.0-alpha.10"),
            ("0.1.0", "alpha", "0.1.1-alpha.1"),
            ("0.1.0-alpha.51", "patch", "0.1.0"),
            ("0.1.0", "patch", "0.1.1"),
            ("0.1.3-alpha.2", "minor", "0.2.0"),
            ("1.4.2", "major", "2.0.0"),
        ]
        for current, kind, expected in cases:
            with self.subTest(current=current, kind=kind):
                self.assertEqual(release.next_version(current, kind), expected)

    def test_alpha_rejects_other_prereleases(self):
        with self.assertRaises(SystemExit):
            release.next_version("0.1.0-beta.1", "alpha")

    def test_bump_manifests_touches_only_workspace_versions(self):
        toml = (
            '[workspace]\nmembers = ["crates/turnq-cli"]\n\n'
            '[workspace.package]\nversion = "0.1.0-alpha.51"\nedition = "2021"\n\n'
            '[workspace.dependencies]\nserde = { version = "0.1.0-alpha.51" }\n'
        )
        lock = (
            "# This file is automatically @generated by Cargo.\nversion = 4\n\n"
            '[[package]]\nname = "dep"\nversion = "0.1.0-alpha.51"\n'
            'source = "registry+https://github.com/rust-lang/crates.io-index"\n\n'
            '[[package]]\nname = "turnq-cli"\nversion = "0.1.0-alpha.51"\ndependencies = [\n "dep",\n]\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Cargo.toml").write_text(toml, encoding="utf-8")
            (root / "Cargo.lock").write_text(lock, encoding="utf-8")
            self.assertEqual(release.bump_manifests(root, "alpha"), ("0.1.0-alpha.51", "0.1.0-alpha.52"))
            new_toml = (root / "Cargo.toml").read_text(encoding="utf-8")
            new_lock = (root / "Cargo.lock").read_text(encoding="utf-8")
        self.assertEqual(new_toml, toml.replace('version = "0.1.0-alpha.51"\nedition', 'version = "0.1.0-alpha.52"\nedition'))
        self.assertEqual(new_lock, lock.replace(
            'name = "turnq-cli"\nversion = "0.1.0-alpha.51"', 'name = "turnq-cli"\nversion = "0.1.0-alpha.52"'))
