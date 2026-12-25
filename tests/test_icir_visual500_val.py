from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.merge_icir_visual500_val import merge


def write_source(root: Path, source: str | None, image: str, query: str) -> Path:
    root.mkdir()
    row = dict(query_id=query, reference_ids=[f"ref-{image}"], reference_paths=["images/ref.webp"],
               modification_text="in red", positive_ids=[image], hard_negative_ids=[])
    if source:
        row["source"] = source
    manifests = {
        "corpus_val": [dict(image_id=image, image_path=f"images/{image}.webp", metadata={})],
        "queries_val": [row],
        "summary": {"dataset": root.name},
    }
    for name, value in manifests.items():
        (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    return root


class TestMergeICIR(unittest.TestCase):
    def test_icir_rows_are_appended_with_paths_from_the_sibling_folder(self) -> None:
        with TemporaryDirectory() as tmp:
            visual = write_source(Path(tmp) / "visual", "CIRR", "a", "q1")
            icir = write_source(Path(tmp) / "icir", None, "b", "q2")
            merged = merge(visual, icir)
        self.assertEqual([row["image_path"] for row in merged["corpus_val"]], ["images/a.webp", "../icir/images/b.webp"])
        first, added = merged["queries_val"]
        self.assertEqual(first["reference_paths"], ["images/ref.webp"])
        self.assertEqual(added["reference_paths"], ["../icir/images/ref.webp"])
        self.assertEqual((added["source"], added["train_eligible"], added["valid_for_submission"]), ("i-CIR", False, False))
        summary = merged["summary"]
        self.assertEqual((summary["query_count"], summary["gallery_count"], summary["reference_only_count"]), (2, 2, 2))
        self.assertEqual(summary["query_counts_by_source"], {"CIRR": 1, "i-CIR": 1})
        self.assertFalse(summary["train_eligible"])

    def test_shared_image_ids_are_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            visual = write_source(Path(tmp) / "visual", "CIRR", "a", "q1")
            icir = write_source(Path(tmp) / "icir", None, "a", "q2")
            with self.assertRaisesRegex(ValueError, "share image or query IDs"):
                merge(visual, icir)


if __name__ == "__main__":
    unittest.main()
