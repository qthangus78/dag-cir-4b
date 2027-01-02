from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from embed_teacher import candidates_for, check_manifest
from scripts.pick_embed_images import (
    EXPANSION, SecondPass, excluded_photos, gather, label_queries, near_copies, photo_sketch, relabel, shared_photos,
)
from scripts.prepare_embed_train import MIX, RULES, apply_rewrites, assign_styles, gate_query, shares
from src.data.embed_labels import ImageRules, choose_images, keep_best
from src.data.query_rewrite import (
    STYLES, fashion_faults, merit_faults, merit_text, parse_fashion, parse_merit, rewrite_fashion, rewrite_merit,
)


def released(category: str, first: str, second: str, detail: str) -> str:
    return (f"Find a product of {category} that has the same {first} as in <Product 1> <image>\nSome red title </Product 1> "
            f"and the same {second} as in <Product 2> <image>\nOther title </Product 2> {detail}.")


class OfflineSentenceTest(unittest.TestCase):
    def test_only_matching_sentences_with_ordered_tags_are_used(self) -> None:
        rows = [{"query_id": q, "source": "MERIT", "reference_ids": ["a", "b"], "source_text": "s", "text": "rule"} for q in "xy"]
        written = {"writer": "w", "queries": {"x": {"source_text": "s", "text": "A chair like [REF1] in the color of [REF2]."}}}
        kept = apply_rewrites(rows, written)
        self.assertEqual([(r["query_id"], r["rewrite"]) for r in kept], [("x", "w")])
        anonymous = apply_rewrites(rows, {"queries": written["queries"]})
        self.assertEqual(anonymous, [{**kept[0], "rewrite": "offline"}])
        self.assertEqual(rows[0]["text"], "rule")
        for change in ({"source_text": "other"}, {"text": "A chair like [REF2] in the color of [REF1]."}):
            broken = {"writer": "w", "queries": {"x": {**written["queries"]["x"], **change}}}
            with self.assertRaises(ValueError):
                apply_rewrites(rows, broken)


class GatherTest(unittest.TestCase):
    def test_one_folder_holds_exactly_the_used_photos(self) -> None:
        with TemporaryDirectory() as name:
            root = Path(name)
            for folder in ("old", "new"):
                (root / folder).mkdir()
                (root / folder / "1.JPG").write_bytes(folder.encode() * 2)
            paths = {"merit:1": root / "old/1.JPG", "fashioniq:1": root / "new/1.JPG"}
            self.assertEqual(gather(paths, root / "images"), {"merit:1": "images/merit_1.jpg", "fashioniq:1": "images/fashioniq_1.jpg"})
            self.assertEqual((root / "images/fashioniq_1.jpg").read_bytes(), b"newnew")
            gather({"merit:1": paths["merit:1"]}, root / "images")
            self.assertEqual([p.name for p in (root / "images").iterdir()], ["merit_1.jpg"])
            self.assertTrue(paths["fashioniq:1"].is_file())
            with self.assertRaises(ValueError):
                gather({"a:1": paths["merit:1"], "a_1": paths["fashioniq:1"]}, root / "images")


class VisualOverlapTest(unittest.TestCase):
    def test_visual_photos_are_found_by_name_and_by_content(self) -> None:
        self.assertEqual(shared_photos({"a": "1", "b": "2", "c": "3"}, {"a"}, {"2"}), {"a", "b"})

    def test_photos_of_excluded_sources_are_found(self) -> None:
        ids = ["oacirr:fashion:val:1", "coco2017:2", "fashioniq:B00", "merit:3", "dev-1-0-img0"]
        self.assertEqual(excluded_photos(ids), set(ids[:2]))

    def test_older_labels_lose_every_visual_photo(self) -> None:
        query = {"source": "CIRR", "reference_ids": ["r"], "target_hard": ["t"], "hard_negative_ids": ["v1", "n1", "n2"],
                 "qwen32b_positive": ["v2", "p"], "confirmed_extra_positive_ids": ["v3"]}
        known = {"t": 0.9, "p": 0.8, "n1": 0.1, "n2": 0.01}
        choice = relabel(query, known, {"v1", "v2", "v3"}, ImageRules.from_config(RULES))
        self.assertEqual(choice.positive_ids, ["t", "p"])
        self.assertEqual(sorted(choice.hard_negative_ids), ["n1", "n2"])


    def test_resized_and_recompressed_copies_are_found(self) -> None:
        def picture(seed: int) -> Image.Image:
            noise = np.random.default_rng(seed).integers(0, 255, (12, 12, 3), dtype=np.uint8)
            return Image.fromarray(noise).resize((600, 600), Image.Resampling.BICUBIC)

        with TemporaryDirectory() as name:
            root = Path(name)
            picture(1).save(root / "visual.png")
            picture(1).resize((420, 420)).save(root / "copy.jpg", quality=70)
            picture(2).save(root / "other.jpg")
            Image.fromarray(255 - np.asarray(picture(1))).save(root / "inverted.png")
            Image.fromarray(np.asarray(picture(1)) // 2).save(root / "dark.png")
            sketch = {p.stem: photo_sketch(p) for p in root.iterdir()}
        visual = {"v": sketch.pop("visual")}
        self.assertEqual(near_copies(sketch, visual, RULES["visual_copies"]), {"copy"})
        self.assertEqual(near_copies({}, visual, RULES["visual_copies"]), set())


class SecondPassTest(unittest.TestCase):
    rules = ImageRules.from_config(RULES)
    sketches: dict[str, str] = {}

    def test_scores_join_only_for_the_same_sentence_and_new_pairs(self) -> None:
        second = SecondPass(scores={"q": ("text", {"b": 0.2})})
        self.assertEqual(second.merge("q", "text", {"a": 0.1}), {"a": 0.1, "b": 0.2})
        self.assertEqual(second.merge("other", "x", {"a": 0.1}), {"a": 0.1})
        for text, known in (("changed", {}), ("text", {"b": 0.3})):
            with self.assertRaises(ValueError):
                second.merge("q", text, known)

    def test_nearest_photos_follow_the_final_gallery(self) -> None:
        second = SecondPass(query_ids=["q1", "q2"], gallery_ids=["a", "b", "c"], nearest=np.array([[0, 1, -1], [2, 0, 1]]))
        self.assertEqual(second.nearest_in(["q2", "q1"], ["b", "c", "new"]).tolist(), [[1, -1, 0], [-1, 0, -1]])
        self.assertEqual(second.near_photos(), {"q1": ["a", "b"], "q2": ["c", "a", "b"]})

    def label(self, known: dict[str, float], unsafe: set[str] = frozenset(), new: bool = True, **fields):
        query = {"query_id": "q", "source": "MERIT", "category": "chair", "reference_ids": ["r"], "modification_text": "x",
                 "target_hard": ["t"], "hard_negative_ids": ["n"], **fields}
        second = SecondPass(ranks={"q": {"target_rank": 7, "text_rank": 90}}, query_ids=["q"], gallery_ids=["near"],
                            nearest=np.array([[0]]))
        rows, dropped = label_queries([(EXPANSION.name if new else "old", query, known)], set(unsafe), self.rules, second, True,
                                      self.sketches)
        return (rows[0] if rows else None), dropped

    def test_every_score_is_kept_for_ranking(self) -> None:
        row, _ = self.label({"t": 0.6, "n": 0.1, "maybe": 0.3})
        self.assertEqual((row["teacher_ids"], row["ignore_ids"]), (["t", "maybe", "n"], ["maybe"]))
        self.assertEqual((row["base_rank"], row["text_only_rank"]), (7, 90))

    def test_copies_of_the_target_never_become_negatives(self) -> None:
        self.sketches = {"t": "00" * 224, "n": "01" + "00" * 223, "near": "00" * 224, "x": "ff" * 224}
        row, _ = self.label({"t": 0.6, "n": 0.1, "x": 0.2}, hard_negative_ids=["n", "x"])
        self.assertEqual((row["hard_negative_ids"], row["ignore_ids"], row["target_copy_ids"]), (["x"], ["n", "near"], ["n", "near"]))

    def test_untrusted_queries_are_dropped(self) -> None:
        self.assertEqual(self.label({"n": 0.1})[1], {"MERIT: the target has no 8B score": 1})
        for known, unsafe in (({"t": 0.05, "n": 0.01}, set()), ({"t": 0.6, "n": 0.1}, {"t"}), ({"t": 0.6, "n": 0.1}, {"r"})):
            for new in (True, False):
                row, dropped = self.label(known, unsafe, new)
                self.assertEqual((row, sum(dropped.values())), (None, 1))
        row, _ = self.label({"t": 0.6, "n": 0.1}, {"n"}, new=False)
        self.assertEqual((row["hard_negative_ids"], row["teacher_ids"]), ([], ["t"]))

    def test_new_query_without_a_negative_needs_clearly_worse_photos(self) -> None:
        for scores, kept in (([0.2, 0.1, 0.1], True), ([0.4, 0.1, 0.1], False)):
            row, _ = self.label({"t": 0.6, "n": 0.7, **{f"x{i}": s for i, s in enumerate(scores)}})
            self.assertEqual(row is not None, kept)


class MeritRewriteTest(unittest.TestCase):
    def test_every_style_keeps_all_conditions_in_order(self) -> None:
        parts = parse_merit(released("chair", "color", "back type", "with a quilted seat and wooden legs"), 2)
        for style in STYLES:
            for key in map(str, range(40)):
                text = rewrite_merit(parts, style, key)
                self.assertEqual(merit_faults(parts, text), [], text)
                self.assertNotIn("title", text)
                self.assertEqual(text.endswith("?"), style == "question")

    def test_product_titles_are_removed(self) -> None:
        self.assertEqual(merit_text(released("chair", "color", "style", "with a quilted seat")),
                         "Find a product of chair that has the same color as in [REF1] and the same style as in [REF2] "
                         "with a quilted seat.")

    def test_unusable_sentences_are_dropped(self) -> None:
        cases = {
            "hidden attribute": ("phone", "battery capacity", "color", "with a textured back"),
            "vague detail": ("chair", "color", "back type", "with a unique design"),
            "detail contradicts the color": ("chair", "color", "back type", "with a bright red seat"),
            "relative detail": ("cloth", "color", "collar type", "with longer sleeves"),
            "same attribute twice": ("shoes", "material", "upper material", "with a chunky heel"),
            "wrong garment": ("pants", "color", "closure", "with a pleated skirt"),
        }
        for reason, values in cases.items():
            self.assertIsNone(parse_merit(released(*values), 2), reason)
        self.assertIsNone(parse_merit(released("chair", "color", "back type", "with a quilted seat"), 3), "missing reference")

    def test_faults_catch_lost_conditions(self) -> None:
        parts = parse_merit(released("chair", "color", "back type", "with a quilted seat"), 2)
        self.assertIn("reference tags", merit_faults(parts, "A chair with a quilted seat in the color of [REF2] like [REF1]."))
        self.assertIn("detail", merit_faults(parts, "A chair with the color of [REF1] and the back type of [REF2]."))
        self.assertIn("attribute back type", merit_faults(parts, "A chair with a quilted seat, the color of [REF1] and [REF2]."))


class FashionRewriteTest(unittest.TestCase):
    def write(self, captions: list[str], category: str = "dress") -> str:
        parts = parse_fashion(captions, category)
        self.assertIsNotNone(parts, captions)
        text = rewrite_fashion(parts, "description", "key")
        self.assertEqual(fashion_faults(parts, text), [])
        return text

    def test_natural_sentences(self) -> None:
        self.assertEqual(self.write(["is solid black with no sleeves", "is black with straps"]),
                         "A solid black dress with no sleeves.")
        self.assertEqual(self.write(["is shorter and orange", "has thin straps"]), "A shorter orange dress with thin straps.")
        self.assertEqual(self.write(["is darker and has longer sleeves", "is darker"], "shirt"),
                         "A shirt in a darker color with longer sleeves.")

    def test_conflicts_and_vague_captions_are_dropped(self) -> None:
        for captions in (["is black and has shorter sleeves", "is black and sleeveless"],
                         ["is darker with a collar", "is lighter"], ["is red with a belt", "is blue"],
                         ["is darker", "is more elegant"], ["has a black skirt", "is black and longer"],
                         ["is darker with a collar", "is a red polo"]):
            self.assertIsNone(parse_fashion(captions, "shirt"), captions)


class SelectionTest(unittest.TestCase):
    def test_shares_fill_small_categories_first(self) -> None:
        result = shares({"table": 7, "shoes": 900, "pants": 900}, 1007)
        self.assertEqual(result, {"table": 7, "shoes": 500, "pants": 500})
        self.assertEqual(sum(shares({"a": 3, "b": 2}, 100).values()), 5)

    def test_style_mix_is_exact_for_each_hundred(self) -> None:
        rows = [{"query_id": str(i)} for i in range(200)]
        assign_styles(rows, MIX["MERIT"])
        self.assertEqual(sum(r["style"] == "question" for r in rows), 40)
        self.assertEqual(sum(r["style"] == "minimal" for r in rows), 10)

    def test_gate_rejects_bad_photos(self) -> None:
        good = {"width": 500, "height": 500, "contrast": 40.0}
        photos = {i: {**good, "pixel_sha256": i} for i in ("ref", "pos", "n1", "n2", "n3", "n4")}
        row = {"source": "MERIT", "reference_ids": ["ref"], "positive_ids": ["pos"], "hard_negative_ids": ["n1", "n2", "n3", "n4"]}
        self.assertEqual(gate_query(row, photos, {"n4"}, RULES)[0]["hard_negative_ids"], ["n1", "n2", "n3"])
        self.assertIsNone(gate_query(row, photos, {"pos"}, RULES)[0])
        self.assertIsNone(gate_query(row, {**photos, "pos": {**good, "pixel_sha256": "ref"}}, set(), RULES)[0])
        self.assertIsNone(gate_query(row, {**photos, "ref": {**photos["ref"], "width": 90}}, set(), RULES)[0])
        self.assertIsNone(gate_query(row, {k: v for k, v in photos.items() if k not in ("n1", "n2")}, set(), RULES)[0])


class ImageChoiceTest(unittest.TestCase):
    rules = ImageRules.from_config(RULES)

    def test_released_negatives(self) -> None:
        choice = choose_images(["t"], ["r"], ["a", "b", "c", "t"], {"t": 0.8, "a": 0.7, "b": 0.1, "c": 0.4, "x": 0.6, "y": 0.01},
                               self.rules)
        self.assertEqual(choice.hard_negative_ids, ["c", "b"])
        self.assertEqual((choice.dropped_negative_ids, choice.hard_negative_weights, choice.target_score), (["a"], [1.0, 1.0], 0.8))
        self.assertEqual(choice.ignore_ids, ["a", "x"])

    def test_negative_above_the_target_gets_a_lower_weight(self) -> None:
        choice = choose_images(["t"], [], ["high", "low", "new"], {"t": 0.2, "high": 0.4, "low": 0.1}, self.rules)
        self.assertEqual((choice.hard_negative_ids, choice.hard_negative_weights), (["high", "low", "new"], [0.3, 1.0, 0.5]))

    def test_mined_negatives_are_the_hardest_safe_images(self) -> None:
        scores = {"t": 0.5, "r": 0.0, "maybe": 0.2, **{f"n{i}": i / 1000 for i in range(8)}}
        choice = choose_images(["t"], ["r"], [], scores, self.rules)
        self.assertEqual(choice.hard_negative_ids, ["n7", "n6", "n5", "n4", "n3"])
        self.assertEqual((choice.hard_negative_weights, choice.ignore_ids), ([0.3] * 5, ["maybe"]))

    def test_unscored_negative_comes_last_with_a_lower_weight(self) -> None:
        choice = choose_images(["t"], [], ["new", "low"], {"low": 0.0}, self.rules)
        self.assertEqual((choice.hard_negative_ids, choice.hard_negative_weights), (["low", "new"], [1.0, 0.5]))

    def test_image_once_called_a_match_never_becomes_negative(self) -> None:
        scores = {"old": 0.001, "odd": 0.002, "n": 0.01}
        mined = choose_images(["t"], [], [], scores, self.rules, extra_positives=["old"], doubtful=["odd"])
        self.assertEqual((mined.positive_ids, mined.hard_negative_ids, mined.ignore_ids), (["t"], ["n"], ["odd", "old"]))
        released = choose_images(["t"], [], ["old", "n"], scores, self.rules, extra_positives=["old"])
        self.assertEqual(released.hard_negative_ids, ["n"])

    def test_extra_positive_needs_the_teacher(self) -> None:
        choice = choose_images(["t"], [], ["n"], {"p": 0.9, "q": 0.3}, self.rules, extra_positives=["p", "q", "unscored"])
        self.assertEqual(choice.positive_ids, ["t", "p"])
        self.assertIsNone(choice.target_score)

    def test_weak_target_is_ignored_only_next_to_a_trusted_one(self) -> None:
        choice = choose_images(["good", "weak", "unscored"], [], ["n"], {"good": 0.6, "weak": 0.02, "n": 0.1}, self.rules)
        self.assertEqual((choice.positive_ids, choice.ignore_ids, choice.target_score), (["good", "unscored"], ["weak"], 0.6))
        alone = choose_images(["weak"], [], ["n"], {"weak": 0.02, "n": 0.1}, self.rules)
        self.assertEqual((alone.positive_ids, alone.ignore_ids, alone.target_score), (["weak"], [], 0.02))

    def test_keep_best_works_inside_each_category(self) -> None:
        rows = [("a", "chair", 0.1), ("b", "chair", 0.9), ("c", "table", 0.2), ("d", "chair", 0.5)]
        self.assertEqual(keep_best(rows, {"chair": 2, "table": 1}), {"b", "d", "c"})


class TeacherPackTest(unittest.TestCase):
    def setUp(self) -> None:
        query = {"query_id": "q", "source": "FashionIQ", "split": "train", "modification_text": "A red dress.",
                 "reference_ids": ["fashioniq:R"], "positive_ids": ["fashioniq:T"], "hard_negative_ids": []}
        self.members = ["manifest.json", "images/fashioniq_AAAAAAAAAA.jpg", "images/fashioniq_BBBBBBBBBB.jpg"]
        self.data = {"queries": [query], "gallery_ids": ["fashioniq:T"],
                     "files": dict(zip(("fashioniq:R", "fashioniq:T"), self.members[1:]))}

    def test_manifest_checks(self) -> None:
        check_manifest(self.data, self.members, 1)
        for members in (self.members + ["../x.jpg"], self.members[:-1], self.members + self.members[-1:]):
            with self.assertRaises(ValueError):
                check_manifest(self.data, members, 1)
        self.data["queries"][0]["split"] = "test"
        with self.assertRaises(ValueError):
            check_manifest(self.data, self.members, 1)

    def test_target_is_always_scored(self) -> None:
        query = self.data["queries"][0]
        self.assertEqual(candidates_for(query, {"q": ["a", "b"]}), ["fashioniq:T", "a", "b"])
        merit = {**query, "source": "MERIT", "hard_negative_ids": ["n"]}
        self.assertEqual(candidates_for(merit, {}), ["fashioniq:T", "n"])


if __name__ == "__main__":
    unittest.main()
