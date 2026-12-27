from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import build_wemm_pinpoint as builder
import v10_replay


class NotebookTest(unittest.TestCase):
    def test_replay_preserves_shortlist_order_and_omits_known_pairs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for name in "abcd":
                (root / f"images/{name}.jpg").touch()
            (root / "index_signatures.txt").write_text("a\nb\nc\nd\n")
            (root / "gallery_ids.json").write_text('["d", "a", "b"]')
            (root / "run.json").write_text(json.dumps(dict(complete=True, queries=1, gallery=3, gallery_missing=["c"],
                                                           source_sha256="test", new_pairs=2)))
            (root / "p_yes_new.jsonl").write_text('["q", "b", 0.382]\n["q", "d", 0.9]\n')
            (root / "wemm_stage1.jsonl").write_text(json.dumps(dict(query_id="q", canonical_text="red",
                                                                   reference_ids=["a"], candidate_ids=["d", "a", "b"])))
            raw = builder.replay_data(root)
            self.assertNotIn(b"0.382", raw)
            with mock.patch.object(builder, "peft_wheel", return_value=""):
                report = builder.build_replay("someone", root, root / "build")
            folder = Path(report["folder"])
            meta = json.loads((folder / "kernel-metadata.json").read_bytes())
            notebook = json.loads((folder / meta["code_file"]).read_bytes())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            settings = "".join(notebook["cells"][1]["source"])
            self.assertIn("Qwen/Qwen3-VL-Reranker-2B", settings)
            self.assertNotIn("Qwen/Qwen3-VL-Embedding-2B", settings)
            self.assertIn("from v10_replay import replay", "".join(notebook["cells"][-1]["source"]))
            self.assertNotIn("someone/cs419-wemm-model", meta["kernel_sources"])
            registry = root / "registry.json"
            with mock.patch.dict(os.environ, CS419_EVAL_REGISTRY=str(registry)):
                record, = v10_replay.replay_records(root, json.loads(raw))
                self.assertTrue(registry.is_file())
                self.assertTrue((root / ".cs419_eval_only").is_file())
            self.assertEqual(record.candidate_ids, ["d", "b"])
            self.assertEqual(record.reference_paths, [str(root / "images/a.jpg")])
            (root / "index_signatures.txt").write_text("a\nb\nc\ne\n")
            with self.assertRaisesRegex(ValueError, "gallery ID mismatch"):
                v10_replay.replay_records(root, json.loads(raw))


if __name__ == "__main__":
    unittest.main()
