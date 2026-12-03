import json
import tempfile
import unittest
from pathlib import Path

from kern_foundry.cli import main, sha256_file, validate_and_split_traces


class TestKernFoundryPlugin(unittest.TestCase):
    def test_validate_split_and_mock_train_produces_verified_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "foundry.yaml"
            recipe.write_text(
                "base_model: Qwen/Qwen3.8-27B\nbackend: mock\nrank: 32\nmax_trace_chars: 1000\n",
                encoding="utf-8",
            )
            traces = root / "traces.jsonl"
            traces.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "t1",
                                "messages": [
                                    {"role": "system", "content": "You are KERN."},
                                    {"role": "user", "content": "Fix bug 1"},
                                    {"role": "assistant", "content": "```diff\n+fix1\n```"},
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "id": "t2",
                                "messages": [
                                    {"role": "user", "content": "Fix bug 2"},
                                    {"role": "assistant", "content": "```diff\n+fix2\n```"},
                                ],
                            }
                        ),
                        # Too long -> must be filtered
                        json.dumps(
                            {
                                "id": "t3_long",
                                "messages": [
                                    {"role": "user", "content": "x" * 1200},
                                    {"role": "assistant", "content": "y"},
                                ],
                            }
                        ),
                        # Invalid (no assistant turn) -> must be filtered
                        json.dumps({"id": "t4_bad", "messages": [{"role": "user", "content": "hello"}]}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            stats = validate_and_split_traces(traces, root / "split", max_trace_chars=1000)
            self.assertEqual(stats["valid_traces"], 2)
            self.assertEqual(stats["skipped_long"], 1)
            self.assertEqual(stats["skipped_invalid"], 1)

            out_dir = root / "out"
            rc = main(["train", "--recipe", str(recipe), "--traces", str(traces), "--out", str(out_dir)])
            self.assertEqual(rc, 0)

            manifest_path = out_dir / "adapter_manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            adapter_path = Path(manifest["adapter_path"])
            self.assertTrue(adapter_path.exists())
            self.assertEqual(manifest["adapter_sha256"], sha256_file(adapter_path))
            self.assertTrue(adapter_path.read_bytes().startswith(b"GGUF"))
            self.assertEqual(manifest["rank"], 32)
            self.assertEqual(manifest["trace_count"], 2)


if __name__ == "__main__":
    unittest.main()
