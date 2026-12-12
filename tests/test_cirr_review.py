from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import ExifTags, Image

from app.cirr_review import _candidate_pixel_keys, _deduplicate_candidates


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
