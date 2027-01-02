from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))

try:
    import torch
except ImportError:
    torch = None

from src.data.query_normalizer import QueryNormalizer

CFG = dict(lists=dict(teacher=4, stage1=2, random=2, max_negative=0.5), rho=0.6, kappa=2.0, provisional_mass=0.3,
           negative_weight={"CIRR": 1.0, "MERIT": 1.0, "LaSCo": 0.3})
ORDER = [f"i{n}" for n in range(12)]
SCORES = {i: 0.05 * (n + 1) for n, i in enumerate(ORDER)}   # the 8B prefers the end of the S1 list


def inputs(source: str = "CIRR", text: str = "make it blue", **label: object) -> tuple[dict, dict]:
    query = dict(query_id="q", source=source, reference_ids=["ref"], modification_text=text)
    return query, dict(query, target_hard=["i11"], positive_ids=["i11"], hard_negative_ids=["i0"]) | label


@unittest.skipIf(torch is None, "torch is not installed")
class PlanTests(unittest.TestCase):
    def test_list_mixes_the_three_groups_and_keeps_the_target(self) -> None:
        from lora_v11_plan import choose

        chosen = choose(ORDER, SCORES, ["i3"], CFG["lists"], "q")
        self.assertEqual(len(chosen), 8)
        self.assertLessEqual({"i3", "i11", "i10", "i9", "i8", "i0", "i1"}, set(chosen))
        self.assertEqual(chosen, choose(ORDER, SCORES, ["i3"], CFG["lists"], "q"))
        self.assertEqual(chosen, sorted(chosen, key=lambda i: -SCORES[i]))

    def test_target_outside_stage1_joins_and_short_lists_stay_whole(self) -> None:
        from lora_v11_plan import choose

        self.assertIn("late", choose(ORDER, SCORES | {"late": 0.01}, ["late"], CFG["lists"], "q"))
        self.assertEqual(set(choose(ORDER[:6], SCORES, ["i5"], CFG["lists"], "q")), set(ORDER[:6]))

    def test_validation_photos_copies_and_contested_negatives_are_left_out(self) -> None:
        from lora_v11_plan import make_row

        order, scores = ORDER + ["held", "copy"], SCORES | {"held": 0.9, "copy": 0.9, "i9": 0.55}
        query, label = inputs(hard_negative_ids=["i0", "i9", "unscored", "held"])
        row = make_row(query, label, order, scores, {"held"}, {"copy": "ref", "ref": "ref"}, CFG)
        self.assertFalse({"held", "copy"} & {i for i, _ in row["listwise"]})
        self.assertEqual([i for i, _ in row["negatives"]], ["i0", "unscored"])
        self.assertAlmostEqual(sum(w for _, w in row["negatives"]), 1.0)
        self.assertEqual(row["positives"], [("i11", 1.0)])

    def test_correct_photos_get_the_top_score_even_without_an_8b_score(self) -> None:
        from lora_v11_plan import make_row

        query, label = inputs(target_hard=["i1", "new"], positive_ids=["i1", "new", "i2"], reviewed_positive_ids=["i2"])
        row = make_row(query, label, ORDER, SCORES, set(), {}, CFG)
        listed, top = dict(row["listwise"]), max(v for _, v in row["listwise"])
        self.assertEqual({listed["i1"], listed["new"]}, {top})
        self.assertEqual(top, max(listed[i] for i in listed if i not in ("i1", "new", "i2")))   # nothing passes the 8B's best
        self.assertLess(listed["i10"], top)
        self.assertEqual(row["listwise"], sorted(row["listwise"], key=lambda pair: (-pair[1], pair[0])))

    def test_a_reviewed_negative_overrules_the_8b(self) -> None:
        from lora_v11_plan import make_row

        negatives = dict(target_hard=["i3"], positive_ids=["i3"], hard_negative_ids=["i0", "i10", "i11"], reviewed_negative_ids=["i0", "i11"])
        query, label = inputs(**negatives)
        row = make_row(query, label, ORDER, SCORES, set(), {}, CFG)
        self.assertEqual([i for i, _ in row["negatives"]], ["i0", "i11"])   # i10 has no review and the 8B prefers it
        self.assertNotIn("i11", dict(row["listwise"]))
        self.assertEqual((row["dropped"], row["overruled"]), (1, 1))

    def test_a_wrong_photo_never_shares_the_top_score(self) -> None:
        from lora_v11_plan import make_row

        scores = {i: p / 2 for i, p in SCORES.items()}   # the 8B never scored the target, and i11 leads the list
        query, label = inputs(target_hard=["new"], positive_ids=["new"], hard_negative_ids=["i11", "i0"])
        row = make_row(query, label, ORDER, scores, set(), {}, CFG | dict(lists=dict(teacher=6, stage1=2, random=2, max_negative=0.5)))
        self.assertEqual((row["listwise"][0][0], [i for i, _ in row["negatives"]]), ("new", ["i11", "i0"]))
        self.assertNotIn("i11", dict(row["listwise"]))

    def test_cirr_queries_with_long_lists_come_first(self) -> None:
        from lora_v11_plan import pick

        rows = {f"q{n}": dict(query_id=f"q{n}", source="CIRR", reference_ids=[f"r{n}"], positives=[(f"t{n}", 1.0)]) for n in range(9)}
        cfg = dict(seed=1, queries=dict(cirr=4, probe={}))
        epoch, _ = pick(rows, {"q0", "q1"}, {"q0", "q3", "q5"}, cfg)
        chosen = {r["query_id"] for r in epoch}
        self.assertLessEqual({"q3", "q5"}, chosen)
        self.assertFalse(chosen & {"q0", "q1"})   # V10 has seen them

    def test_a_review_that_rejects_the_released_target_overrules_nothing(self) -> None:
        from lora_v11_plan import make_row

        query, label = inputs(target_hard=["i3"], positive_ids=["i3"], hard_negative_ids=["i0", "i11"],
                              reviewed_negative_ids=["i0", "i11"], review_rejected_target_ids=["i3"])
        row = make_row(query, label, ORDER, SCORES, set(), {}, CFG)
        self.assertEqual(([i for i, _ in row["negatives"]], row["positives"]), (["i0"], [("i3", 1.0)]))
        listed = dict(row["listwise"])
        self.assertLess(listed["i3"], listed["i11"])   # both keep their own score

    def test_the_32b_overrules_the_8b_unless_it_rejected_the_released_target(self) -> None:
        from lora_v11_plan import make_row

        labels = dict(target_hard=["i3"], positive_ids=["i3"], hard_negative_ids=["i0", "i11"], qwen32b_negative_ids=["i0", "i11"])
        for rejected, negatives in ([], ["i0", "i11"]), (["i3"], ["i0"]):
            query, label = inputs(**labels, qwen32b_rejected_target_ids=rejected)
            row = make_row(query, label, ORDER, SCORES, set(), {}, CFG)
            self.assertEqual([i for i, _ in row["negatives"]], negatives)
            self.assertEqual("i11" in dict(row["listwise"]), bool(rejected))
            self.assertEqual(row["listwise"][0][0] == "i3" or dict(row["listwise"])["i3"] == row["listwise"][0][1], True)

    def test_reviewed_lasco_labels_weigh_as_much_as_elsewhere(self) -> None:
        from lora_v11_plan import positive_weights

        self.assertAlmostEqual(dict(positive_weights("LaSCo", ["t"], ["a", "b"], ["a", "b"], CFG))["t"], 0.7)
        self.assertAlmostEqual(dict(positive_weights("LaSCo", ["t"], ["a", "b"], ["a"], CFG))["t"], 1 - CFG["provisional_mass"])
        self.assertAlmostEqual(dict(positive_weights("LaSCo", ["t"], ["a"] * 4, ["a"], CFG))["t"], 0.6)

    def test_no_marker_reaches_training_and_wordings_vary(self) -> None:
        from lora_v11_plan import train_text

        text = "The color of [REF1] and the shape of [REF2]"
        found = {train_text(text, f"merit:train:{n}") for n in range(60)}
        self.assertFalse(any("[REF" in t for t in found))
        self.assertEqual(len(found), 4)
        self.assertEqual(train_text("make it blue", "q"), "make it blue")

    def test_check_refuses_a_validation_photo(self) -> None:
        from lora_v11_plan import check, make_row

        query, label = inputs()
        row = make_row(query, label, ORDER, SCORES, set(), {}, CFG)
        cfg = CFG | dict(queries=dict(expected={"CIRR": 1}))
        self.assertEqual(check([row], [], set(), cfg)["queries"], 1)
        with self.assertRaises(ValueError):
            check([row], [], {"i11"}, cfg)
        with self.assertRaises(ValueError):
            check([row, row], [], set(), cfg)

    def test_epoch_is_only_cut_when_time_runs_out(self) -> None:
        from lora_v11_plan import shorter

        self.assertEqual(shorter(600, 40, 30.0, 600 * 30.0), 600)
        self.assertEqual(shorter(600, 40, 60.0, 300 * 60.0), 340)
        self.assertEqual(shorter(600, 40, 60.0, -5.0), 40)

    def test_only_a_learning_adapter_goes_on(self) -> None:
        from lora_v11_plan import outcome

        self.assertEqual(outcome(600, 600, 0.3, 0.1, 0.1), "full_epoch")
        self.assertEqual(outcome(500, 600, 0.3, 0.1, 0.1), "time_truncated")
        self.assertEqual(outcome(600, 600, 0.3, 0.29, 0.1), "kl_failed")

    def test_older_scores_bring_targets_outside_the_top_50_into_the_list(self) -> None:
        from lora_v11_plan import join_scores, make_row

        query, label = inputs("MERIT", target_hard=["t1", "t2", "weak"], positive_ids=["t1", "t2"], ignore_ids=["weak"])
        scores = join_scores({"t1": 0.4, "t2": 0.3, "weak": 0.03, "i0": SCORES["i0"]}, SCORES, "q")
        row = make_row(query, label, ORDER, scores, set(), {}, CFG)
        self.assertLessEqual({"t1", "t2"}, {i for i, _ in row["listwise"]})
        self.assertEqual(dict(row["positives"]), {"t1": 0.5, "t2": 0.5})
        with self.assertRaises(ValueError):
            join_scores({"i0": 0.9}, SCORES, "q")


@unittest.skipIf(torch is None, "torch is not installed")
class TrainerTests(unittest.TestCase):
    def test_shortened_schedule_continues_and_reaches_zero(self) -> None:
        from lora_train import schedule
        from lora_v11_train import LongListTrainer

        cfg = dict(lr=1e-2, betas=[0.9, 0.999], eps=1e-8, decay=0.0, warmup=2, tokens=8, max_pairs=4)
        weight = torch.nn.Parameter(torch.ones(1))
        with patch("torch.optim.AdamW", lambda params, fused, **kw: torch.optim.Adam(params, lr=kw["lr"])):
            trainer = LongListTrainer(cfg, SimpleNamespace(parameters=lambda: [weight]), Path("."), {}, 20)

        def step() -> float:
            used = trainer.optimizer.param_groups[0]["lr"]
            weight.grad = torch.ones(1)
            trainer.optimizer.step()
            trainer.scheduler.step()
            trainer.state.step += 1
            return used

        self.assertEqual([round(step(), 9) for _ in range(4)], [round(1e-2 * schedule(n, 2, 20), 9) for n in range(4)])
        trainer.shorten(10)
        self.assertEqual([round(step(), 9) for _ in range(6)], [round(1e-2 * schedule(n, 2, 10), 9) for n in range(4, 10)])

    def test_recomputing_long_lists_keeps_the_gradient(self) -> None:
        from lora_v11_train import LongListScorer
        from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

        torch.manual_seed(0)
        text = Qwen3VLTextModel(Qwen3VLTextConfig(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                                  num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                                  rope_scaling=dict(rope_type="default", mrope_section=[2, 1, 1])))
        scorer = object.__new__(LongListScorer)
        scorer.cfg = dict(checkpoint_above=16)
        scorer.model = SimpleNamespace(training=True, language_model=text)
        scorer.prepare_checkpointing(text)
        text.train()
        seen = []

        def forward(self: object, batch: dict) -> torch.Tensor:
            seen.append(scorer.switches[-1].gradient_checkpointing)
            return text(input_ids=batch["input_ids"], use_cache=False).last_hidden_state[:, -1].sum(-1)

        def gradient(limit: int) -> torch.Tensor:
            scorer.cfg["checkpoint_above"] = limit
            text.zero_grad()
            with patch("lora_v10_train.ListScorer.logits", forward, create=True):
                scorer.logits(dict(input_ids=torch.arange(24).view(2, 12))).square().sum().backward()
            return torch.cat([p.grad.flatten() for p in text.parameters() if p.grad is not None])

        self.assertTrue(torch.allclose(gradient(100), gradient(16), atol=1e-6))
        self.assertEqual((seen, scorer.long_forwards), ([False, True], 1))

    def test_photos_come_from_mounts_and_archives(self) -> None:
        from lora_v11_train import unpack_photos

        with TemporaryDirectory() as name:
            root = Path(name)
            (root / "base").mkdir()
            (root / "base/a.jpg").write_bytes(b"a")
            with ZipFile(root / "train2014.zip", "w") as archive:
                archive.writestr("train2014/COCO_train2014_1.jpg", b"b")
                archive.writestr("train2014/other.jpg", b"c")
            with ZipFile(root / "v11_train.bin", "w") as archive:
                archive.writestr("manifest.json", b"{}")
                archive.writestr("photos/0.jpg", b"d")
            folders = dict(base=root / "base", lasco=root / "train2014.zip", pack=root / "v11_train.bin")
            paths = unpack_photos(dict(a=["base", "a.jpg"], b=["lasco", "COCO_train2014_1.jpg"], d=["pack", "photos/0.jpg"]), folders, root / "out")
            self.assertEqual([Path(paths[i]).read_bytes() for i in "abd"], [b"a", b"b", b"d"])
            self.assertFalse((root / "out/lasco/train2014/other.jpg").exists())
            with self.assertRaises(FileNotFoundError):
                unpack_photos(dict(a=["base", "lost.jpg"]), folders, root / "out")
            with self.assertRaises(ValueError):
                unpack_photos(dict(a=["base", "../a.jpg"]), folders, root / "out")


@unittest.skipIf(torch is None, "torch is not installed")
class EvaluationTests(unittest.TestCase):
    def test_report_needs_the_locked_choice(self) -> None:
        import v11_eval as e

        with TemporaryDirectory() as name, patch.object(e, "open_pack") as pack:
            out = Path(name)
            e.pinpoint({}, out / "pack", "", out, out, out, 0.0)
            (out / e.LOCK).write_text(json.dumps(dict(locked=False)))
            e.pinpoint({}, out / "pack", "", out, out, out, 0.0)
            pack.assert_not_called()

    def test_precheck_finds_a_photo_missing_from_a_later_step(self) -> None:
        import v11_eval as e

        with TemporaryDirectory() as name:
            root = Path(name)
            for folder in ("base", "mirror/images", "wemm/model"):
                (root / folder).mkdir(parents=True)
            (root / "base/a.jpg").write_bytes(b"a")
            (root / "wemm/model/model.safetensors").write_bytes(b"w")
            for path, member in (("coco.zip", "000000000001.jpg"), ("mirror/images/images_f.zip", "f1.jpg")):
                with ZipFile(root / path, "w") as archive:
                    archive.writestr(member, b"p")
            folders = dict(base=root / "base", coco=root / "coco.zip", mirror=root / "mirror", wemm=root / "wemm")
            sample = dict(records=[dict(reference_ids=["f1"], candidate_ids=["f1"])])
            files = dict(a=["base", "a.jpg"], b=["coco", "000000000001.jpg"])
            with patch.object(e, "open_pack", return_value=dict(val=dict(files=files), sample=sample)):
                e.precheck(folders, root / "pack", "", root)
                sample["records"][0]["candidate_ids"] = ["e1"]   # stored, but in the archive of another shard
                for shard, member in (("e", "f9.jpg"), ("f", "e1.jpg")):
                    with ZipFile(root / f"mirror/images/images_{shard}.zip", "a") as archive:
                        archive.writestr(member, b"p")
                with self.assertRaises(FileNotFoundError):
                    e.precheck(folders, root / "pack", "", root)
                sample["records"][0]["candidate_ids"] = ["f1"]
                files["c"] = ["coco", "000000000002.jpg"]
                with self.assertRaises(FileNotFoundError):
                    e.precheck(folders, root / "pack", "", root)

    def test_training_process_gets_no_evaluation_input(self) -> None:
        import build_reranker_lora_v11 as b

        places = b.TRAINING.split("train_places =")[1].split("}")[0]
        for name in ("eval_pack", "mirror", "wemm", "coco"):
            self.assertNotIn(name, places)
        self.assertLess(b.TRAINING.index('evaluate("precheck"'), b.TRAINING.index('stage("train"'))
        self.assertLess(b.TRAINING.index('evaluate("validate"'), b.TRAINING.index('evaluate("pinpoint"'))


@unittest.skipIf(torch is None, "torch is not installed")
class PackTests(unittest.TestCase):
    def test_a_changed_photo_is_hashed_again(self) -> None:
        from build_v11_pack import identical

        with TemporaryDirectory() as name:
            root = Path(name)
            local = {i: root / f"{i}.jpg" for i in "ab"}
            for path in local.values():
                path.write_bytes(b"same")
            self.assertEqual(identical({"a", "b", "far"}, local, root / "cache.json"), {"a": "a", "b": "a"})
            local["b"].write_bytes(b"another photo")
            self.assertEqual(identical({"a", "b"}, local, root / "cache.json"), {"a": "a", "b": "b"})


class NormalizerTests(unittest.TestCase):
    def test_plain_names_are_optional(self) -> None:
        text = "[REF1] color with the style of [REF2]"
        self.assertIn("[REF1]", QueryNormalizer().normalize(text).canonical_text)
        self.assertEqual(QueryNormalizer(natural_references=True).normalize(text).canonical_text, "Image 1 color with the style of image 2")


if __name__ == "__main__":
    unittest.main()
