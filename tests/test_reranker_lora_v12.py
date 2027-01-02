from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))

try:
    import torch
except ImportError:
    torch = None


def row(negatives: list, **changes: object) -> dict:
    return dict(query_id="q", source="LaSCo", listwise=[["a", 1.0], ["b", 0.0], ["c", -1.0]],
                positives=[["a", 0.75], ["far", 0.25]], negatives=negatives) | changes


@unittest.skipIf(torch is None, "torch is not installed")
class BalanceTests(unittest.TestCase):
    def test_both_sides_weigh_the_same(self) -> None:
        from lora_v11_plan import balance

        self.assertEqual(balance(row([["b", 0.1], ["c", 0.1]]))["positives"], [("a", 0.75 * 0.2), ("far", 0.25 * 0.2)])

    def test_without_a_wrong_photo_only_the_list_teaches(self) -> None:
        from lora_v11_plan import balance

        changed = balance(row([]))
        self.assertEqual(changed["positives"], [("a", 0.0)])   # still marked as correct, and "far" has nothing to teach
        self.assertEqual(changed["listwise"], row([])["listwise"])

    def test_the_label_loss_no_longer_moves_the_level(self) -> None:
        from lora_v10_plan import images
        from lora_v10_train import losses, objective
        from lora_v11_plan import balance
        from lora_vision import Pair

        cfg = dict(kl_weight=1.0, kl_temperature=1.0, bce_weight=0.25)

        def pull(item: dict) -> float:
            """Gradient of a common shift of every logit, at logits of zero."""
            right, wrong = dict(item["positives"]), dict(item["negatives"])
            pairs = [Pair(("q", i), (), "", int(i in right), right.get(i, wrong.get(i, 0.0))) for i in images(item)]
            shift = torch.zeros((), requires_grad=True)
            teacher = {("q", i): v for i, v in item["listwise"]}
            objective(losses(torch.zeros(len(pairs)) + shift, pairs, teacher, cfg)[1], 1, cfg).backward()
            return round(shift.grad.item(), 6)

        for negatives in ([], [["b", 0.15], ["c", 0.15]]):
            self.assertEqual(pull(balance(row(negatives))), 0.0)
        self.assertEqual(pull(row([])), -0.125)   # V11: 0.25 * -1/2, always up
        self.assertEqual(pull(row([["b", 0.15], ["c", 0.15]])), -0.0875)   # 0.25 * (0.3 - 1) / 2

    def test_v12_reads_the_v11b_pack(self) -> None:
        from lora_v11_plan import settings

        old, new = settings(), settings("v12")
        self.assertEqual(sum(old["queries"]["expected"].values()), 9770)
        self.assertNotIn("v11b_expected", old)
        changed = {k for k in new if new[k] != old.get(k)}
        self.assertEqual(changed, {"balance_labels", "train_minutes", "val_stop_minutes", "pinpoint_stop_minutes", "kill_minutes", "evaluation"})
        limits = new["kill_minutes"]
        self.assertTrue(new["train_minutes"] < limits["train"] < new["val_stop_minutes"] < limits["validate"]
                        < new["pinpoint_stop_minutes"] < limits["pinpoint"] < 540)
        with self.assertRaises(ValueError):
            settings("v13")

    def test_v12d_is_v12_on_the_v11c_pack(self) -> None:
        from lora_v11_plan import PACK_OF, settings

        old, new, pack = settings("v12"), settings("v12d"), settings(PACK_OF["v12d"])
        changed = {k for k in new if new[k] != old[k]}
        self.assertEqual(changed, {"queries", "train_minutes", "val_stop_minutes", "pinpoint_stop_minutes", "kill_minutes"})
        self.assertEqual((new["queries"], new["queries"]["cirr"]), (pack["queries"], 3000))
        limits = new["kill_minutes"]
        self.assertTrue(new["train_minutes"] < limits["train"] < new["val_stop_minutes"] < limits["validate"]
                        < new["pinpoint_stop_minutes"] < limits["pinpoint"] < 540)

    def test_probe_reports_the_level_of_the_other_photos(self) -> None:
        from lora_v10_train import teacher_gap
        from lora_vision import Pair

        pairs = [[Pair(("q", "a"), (), "", 1), Pair(("q", "b"), (), "", 0), Pair(("q", "c"), (), "", 0)]]
        scorer = SimpleNamespace(score=lambda batch, *_: [(batch, torch.tensor([9.0, 0.0, 0.0]), 0, 0)])
        levels: dict = {}
        cfg = dict(tokens=1, max_pairs=1, kl_temperature=1.0)
        gap = teacher_gap(pairs, {("q", i): 0.0 for i in "abc"}, {"q": "LaSCo"}, scorer, None, cfg, levels)
        self.assertEqual(levels, {"LaSCo": 0.5})
        self.assertEqual(gap, teacher_gap(pairs, {("q", i): 0.0 for i in "abc"}, {"q": "LaSCo"}, scorer, None, cfg))


@unittest.skipIf(torch is None, "torch is not installed")
class EvaluationTests(unittest.TestCase):
    def test_stored_scores_must_cover_the_lists(self) -> None:
        import v12_eval as e

        raw = json.dumps(dict(query_id="q", candidate_ids=["a", "b"])).encode()
        rules = dict(records_sha256=sha256(raw).hexdigest())
        with TemporaryDirectory() as name:
            def write(scores: list) -> Path:
                path = Path(name) / "val.bin"
                with ZipFile(path, "w") as archive:
                    archive.writestr(e.RECORDS, raw)
                    archive.writestr(e.BASELINE, "\n".join(map(json.dumps, scores)))
                return path

            self.assertEqual(e.stored(write([["q", "a", 0.5], ["q", "b", 0.1]]), rules)[1], {("q", "a"): 0.5, ("q", "b"): 0.1})
            for scores in ([["q", "a", 0.5]], [["q", "a", 0.5], ["q", "b", 0.1], ["q", "c", 0.1]], [["q", "a", 0.5], ["q", "a", 0.5], ["q", "b", 0.1]]):
                with self.assertRaises(ValueError):
                    e.stored(write(scores), rules)
            with self.assertRaises(ValueError):
                e.stored(write([["q", "a", 0.5], ["q", "b", 0.1]]), dict(records_sha256="0"))

    def test_v12_needs_a_gain_beyond_noise(self) -> None:
        import v12_eval as e

        count = 40
        queries = [SimpleNamespace(query_id=f"q{n}", reference_ids=[f"r{n}"]) for n in range(count)]
        view = SimpleNamespace(queries=queries, groups={"all": list(range(count))},
                               labels={q.query_id: SimpleNamespace(positive_ids=["right"]) for q in queries})
        old = {(q.query_id, i): p for q in queries for i, p in (("right", 0.9), ("w1", 0.2), ("w2", 0.4))}
        base = np.tile([0.5, 0.5], (count, 1))
        rules = dict(bootstrap=200, v10_overall=0.5)

        def chosen(points: np.ndarray) -> dict:
            def result(scores: dict, plain: bool) -> tuple[dict, np.ndarray]:
                return {"all": {"Overall_Score": 0.5}}, points if plain else base
            return e.compare(SimpleNamespace(view=view, result=result), old, old, rules, 42)

        better = chosen(base + 0.1)
        self.assertEqual((better["chosen"], better["level_of_wrong_photos"]["v12"]), ("v12", {"all": 0.3}))
        noisy = base.copy()
        noisy[0] = 1.0   # one query alone is no evidence
        self.assertEqual(chosen(noisy)["chosen"], "v10")
        self.assertEqual(chosen(base - 0.1)["chosen"], "v10")
        rules["v10_overall"] = 0.6
        with self.assertRaises(ValueError):
            chosen(base)

    def test_lock_comes_before_the_scores(self) -> None:
        import v12_eval as e

        with TemporaryDirectory() as name:
            out = Path(name)
            (out / "summary.json").write_text(json.dumps(dict(status="full_epoch", adapter_sha256="a", config_sha256="c")))
            lists = SimpleNamespace(records={True: []})

            def score(*_: object) -> tuple[dict, bool]:
                self.assertTrue(json.loads((out / e.LOCK).read_text())["locked"])
                return {}, False

            with (patch.object(e, "stored", return_value=(b"", {})), patch.object(e, "lists_for", return_value=lists),
                  patch.object(e, "load_reranker"), patch.object(e, "score", score), patch.object(e, "compare") as compare):
                e.validate({"val_lists": out}, out, "", out, out, out, 0.0)
                compare.assert_not_called()
            self.assertFalse((out / "validation.json").exists())
            (out / "summary.json").write_text(json.dumps(dict(status="kl_failed")))
            with patch.object(e, "stored") as stored:
                e.validate({"val_lists": out}, out, "", out, out, out, 0.0)
                stored.assert_not_called()


@unittest.skipIf(torch is None, "torch is not installed")
class NotebookTests(unittest.TestCase):
    def test_stages_keep_evaluation_away_from_training(self) -> None:
        import build_reranker_lora_v12 as b

        places = b.TRAINING.split("train_places =")[1].split("}")[0]
        for name in ("eval_pack", "mirror", "val_lists", "coco"):
            self.assertNotIn(name, places)
        order = [b.TRAINING.index(s) for s in ('evaluate("precheck"', 'stage("train"', 'evaluate("validate"', 'evaluate("pinpoint"')]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("shortlist", b.TRAINING)
        self.assertNotIn("wemm", b.TRAINING)
        ast.parse(b.TRAINING)
        ast.parse(b.LOCATE)

    def test_child_processes_start_v12(self) -> None:
        import build_reranker_lora_v12 as b

        assigned = {t.id: ast.literal_eval(n.value) for n in ast.parse(b.TRAINING).body if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name) and t.id in ("EVAL", "TRAIN_CODE")}
        self.assertIn("from v12_eval import main", assigned["EVAL"])
        call = ast.parse(assigned["TRAIN_CODE"]).body[-1].value
        self.assertEqual((call.func.id, len(call.args), call.args[-1].value), ("run", 7, "v12"))

    def test_v12d_reaches_every_child_process(self) -> None:
        import build_reranker_lora_v12 as b

        run = b.training("v12d")
        assigned = {t.id: ast.literal_eval(n.value) for n in ast.parse(run).body if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name) and t.id in ("EVAL", "TRAIN_CODE")}
        for code, name, count in (("EVAL", "main", 9), ("TRAIN_CODE", "run", 7)):
            call = ast.parse(assigned[code]).body[-1].value
            self.assertEqual((call.func.id, len(call.args), call.args[-1].value), (name, count, "v12d"))
        self.assertEqual(b.training("v12"), b.TRAINING)

    def test_registry_is_filled_before_training_without_labels(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        from src.data.schemas import DatasetSplitGuard, PinPointTrainingViolationError
        import v11_eval as v

        read_table = pq.read_table
        with TemporaryDirectory() as name:
            release = Path(name) / "pinpoint"
            release.mkdir()
            pq.write_table(pa.table({"query_image_signature": ["a" * 32], "query_image_signature2": [None], "positive_candidates": ["secret"]}),
                           release / "pinpoint_licensed.parquet")
            (release / "index_signatures.txt").write_text("\n".join(f"{n:032x}" for n in range(300)), encoding="utf-8")

            def only_references(path: Path, columns: list[str]) -> object:
                self.assertEqual(columns, ["query_image_signature", "query_image_signature2"])
                return read_table(path, columns=columns)

            with (patch.dict("os.environ", CS419_EVAL_REGISTRY=str(Path(name) / "registry.json")), patch.object(pq, "read_table", only_references),
                  patch.object(DatasetSplitGuard, "MIN_REGISTRY_SIZE", 300)):
                v.register_release(release)
                with self.assertRaises(PinPointTrainingViolationError):
                    DatasetSplitGuard.assert_no_eval_overlap("train", [f"{n:032x}" for n in range(300)])
                with patch.object(DatasetSplitGuard, "MIN_REGISTRY_SIZE", 10**6), self.assertRaises(RuntimeError):
                    v.register_release(release)

    def test_v12d_reads_its_own_settings_in_evaluation(self) -> None:
        import v12_eval as e

        with TemporaryDirectory() as name, patch.object(e, "validate") as validate:
            e.main("validate", {}, "p", "x", name, f"{name}/s", f"{name}/o", 0.0, "v12d")
        self.assertEqual(validate.call_args.args[-2:], (60 * 500, "v12d"))

    def test_unbalanced_labels_are_refused(self) -> None:
        import build_reranker_lora_v12 as b

        self.assertEqual(b.coverage([row([]), row([["b", 0.3]])]), {"LaSCo": dict(queries=2, without_label_loss=1, weight=0.3)})
        with patch.object(b, "balance", lambda r: r), self.assertRaises(ValueError):
            b.coverage([row([])])


if __name__ == "__main__":
    unittest.main()
