from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import ExifTags, Image

from app.cirr_review import _candidate_pixel_keys, _deduplicate_candidates, _load_rejudgments


class CIRRReviewDeduplicationTests(unittest.TestCase):
    def test_identical_pixels_across_encodings_resolve_disagreements_per_query(self) -> None:
        negative = self.candidate("negative", 1, "negative")
        uncertain = self.candidate("uncertain", 2, "uncertain")
        different = self.candidate("different", 3, "positive")
        ranked = [negative, uncertain, different]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGB", (2, 3), "white")
            image.save(root / "negative.png")
            # The rotated copy displays with the original dimensions after EXIF correction.
            rotated = image.transpose(Image.Transpose.ROTATE_90)
            rotated.getexif()[ExifTags.Base.Orientation] = 6
            rotated.save(root / "uncertain.png", exif=rotated.getexif())
            image.putpixel((1, 2), (0, 0, 0))
            image.save(root / "different.png")
            keys = _candidate_pixel_keys({"query": ranked}, {path.stem: str(path) for path in root.iterdir()})

        merged = _deduplicate_candidates(ranked, keys)
        self.assertEqual([(row["id"], row["proposed_label"]) for row in merged],
                         [("negative", "uncertain"), ("different", "positive")])
        self.assertEqual(merged[0]["duplicates"][0]["id"], "uncertain")
        self.assertEqual(_deduplicate_candidates([negative], keys)[0]["proposed_label"], "negative")

    def test_positive_wins_and_official_target_is_kept_at_its_original_rank(self) -> None:
        negative = self.candidate("negative", 1, "hard_negative")
        pending = self.candidate("pending", 2, None)
        positive = self.candidate("positive", 3, "positive", is_target=True)
        keys = {
            "negative": ((2, 3), b"matching"),
            "positive": ((2, 3), b"matching"),
            "pending": ((3, 2), b"matching"),
        }
        merged = _deduplicate_candidates([negative, pending, positive], keys)
        self.assertEqual([(row["id"], row["proposed_label"]) for row in merged],
                         [("pending", None), ("positive", "positive")])
        self.assertEqual(merged[1]["duplicates"][0]["source_proposed_label"], "hard_negative")

        positive["is_target"] = False
        merged = _deduplicate_candidates([negative, positive], keys)
        self.assertEqual((merged[0]["id"], merged[0]["proposed_label"]), ("negative", "positive"))

    @staticmethod
    def candidate(
        image_id: str, rank: int, label: str | None, *, is_target: bool = False,
    ) -> dict[str, object]:
        return {
            "id": image_id, "rerank_rank": rank, "pair_id": image_id + "-pair",
            "source_proposed_label": label, "is_target": is_target,
        }


class CIRRReviewRejudgmentTests(unittest.TestCase):
    def test_direct_first_follows_checklist_and_retains_the_proposal_mask(self) -> None:
        query_id = "cirr:train:1"
        pairs = {str(index): (query_id, f"image{index}", "Change the color") for index in range(8)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = (
                ("checklist_retry", "Checklist retry", root / "checklist"),
                ("direct_first", "Direct-first", root / "direct"),
            )
            for (stage, _, location), anchor_label in zip(sources, ("uncertain", "positive"), strict=True):
                location.mkdir()
                rows = [
                    {
                        "pair_id": pair_id, "query_id": query_id, "candidate_id": image_id,
                        "modification": text, "is_official_anchor": pair_id == "0",
                        "visual_label": anchor_label if pair_id == "0" else "negative",
                        "proposed_label": "positive" if pair_id == "0" else "uncertain",
                        "observation": None, "manual_review": True,
                    }
                    for pair_id, (_, image_id, text) in pairs.items()
                ]
                files = {
                    "run_config.json": json.dumps({"mining_sha256": "locked"}),
                    "queries.jsonl": json.dumps({"query_id": query_id, "anchor_pair_id": "0",
                                                  "anchor_final_label": anchor_label}),
                    "proposals.jsonl": "\n".join(map(json.dumps, rows)),
                }
                manifest = {
                    "status": "complete", "query_count": 1, "pair_count": 8, "run_id": stage,
                    "train_eligible": False, "valid_for_submission": False,
                    "artifact_hashes": {name: sha256(data.encode()).hexdigest() for name, data in files.items()},
                }
                with ZipFile(location / "cirr-anchor-rejudge.zip", "w") as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    for name, data in files.items():
                        archive.writestr(name, data)

            with patch("app.cirr_review.REJUDGE_SOURCES", sources):
                history = _load_rejudgments("locked", pairs, {query_id: "0"})
                self.assertEqual(_load_rejudgments("different-cohort", pairs, {query_id: "0"}), {})
                with self.assertRaisesRegex(ValueError, "Invalid rejudge pair"):
                    _load_rejudgments("locked", pairs, {query_id: "1"})

        self.assertEqual([(row["stage"], row["label"]) for row in history["0"]],
                         [("checklist_retry", "uncertain"), ("direct_first", "positive")])
        self.assertEqual(history["1"][-1]["label"], "negative")
        self.assertEqual(history["1"][-1]["proposed_label"], "uncertain")
