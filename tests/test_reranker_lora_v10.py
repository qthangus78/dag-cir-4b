from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))

try:
    import torch
except ImportError:
    torch = None


def teacher_row(**changes: object) -> tuple[dict, dict]:
    row = dict(query_id="q", source="CIRR", reference_ids=["ref"], modification_text="make it blue")
    raw = dict(row, split="train", reference_paths=["img/ref.png"], train_eligible=False,
               valid_for_submission=False, fallback_mode=False, candidates=[
                   dict(image_id=f"i{rank}", image_path=f"img/{rank}.png", rerank_rank=rank, rerank_score=1 / (rank + 1))
                   for rank in range(20, 0, -1)])
    return row, dict(raw, **changes)


class PlanTests(unittest.TestCase):
    def test_list_drops_repeated_pictures_and_reference_copies(self) -> None:
        from lora_v10_plan import teacher_list

        row, raw = teacher_row()
        group, logits = teacher_list(raw, row, {"img/7.png": "img/3.png", "img/9.png": "img/ref.png"})
        self.assertEqual([i for i, _ in group], [f"i{n}" for n in range(1, 21) if n not in (7, 9)])
        self.assertEqual(len(logits), 20)
        self.assertAlmostEqual(logits["i1"], 0.0)
        self.assertAlmostEqual(dict(group)["i3"], math.log(1 / 3))

    def test_schedule_digest_survives_another_math_library(self) -> None:
        import lora_v10_plan as plan

        row, raw = teacher_row()
        exact = plan.teacher_logit

        def result() -> str:
            group, logits = plan.teacher_list(raw, row, {})
            return plan.digest([dict(listwise=group, logits=logits)], [])

        expected = result()
        for direction in (math.inf, -math.inf):
            with patch.object(plan, "teacher_logit", lambda p: math.nextafter(exact(p), direction)):
                self.assertEqual(result(), expected)

    def test_malformed_teacher_lists_are_rejected(self) -> None:
        from lora_v10_plan import teacher_list

        row, good = teacher_row()
        repeated = [dict(good["candidates"][0], image_id="i1"), *good["candidates"][1:]]
        leaked = [dict(good["candidates"][0], image_id="ref"), *good["candidates"][1:]]
        for bad in (dict(split="val"), dict(train_eligible=True), dict(fallback_mode=True), dict(source="MERIT"),
                    dict(modification_text="other"), dict(candidates=good["candidates"][1:]),
                    dict(candidates=repeated), dict(candidates=leaked)):
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                teacher_list(dict(good, **bad), row, {})

    def test_negatives_that_contradict_the_teacher_are_dropped(self) -> None:
        from lora_v10_plan import images, supervise

        label = dict(query_id="q", source="CIRR", positive_ids=["p", "far"], weights=[.75, .25, 1., 1., 1.],
                     hard_negative_ids=["above", "below", "unscored"])
        logits = {"above": 2.0, "p": 1.0, "below": -1.0}
        cfg = dict(negative_weight=dict(CIRR=.5))
        row = supervise(label, list(logits.items()), logits, cfg)
        self.assertEqual(row["positives"], [("p", .75), ("far", .25)])
        self.assertEqual(row["negatives"], [("below", .25), ("unscored", .25)])
        self.assertEqual(row["dropped"], 1)
        self.assertEqual(images(row), ["above", "p", "below", "far", "unscored"])
        # Without a scored positive, only negatives that the teacher accepts are dropped.
        unscored = supervise(dict(label, positive_ids=["far"], weights=[1., 1., 1., 1.]),
                             list(logits.items()), {"above": 2.0, "below": -1.0}, cfg)
        self.assertEqual([i for i, _ in unscored["negatives"]], ["below", "unscored"])

    def test_split_is_fixed_and_holds_out_the_probe(self) -> None:
        from lora_v10_plan import digest, split

        rows = {f"c{n}": dict(query_id=f"c{n}", source="CIRR", listwise=[(f"t{n}", 1.)], targets=[f"t{n}" if n % 2 else "x"])
                for n in range(40)}
        rows.update({f"m{n}": dict(query_id=f"m{n}", source="MERIT", listwise=[("a", 1.)], targets=["x"]) for n in range(9)})
        cfg = dict(seed=42, probe=dict(CIRR=3, MERIT=2), cirr_queries=10)
        epoch, probe = split(rows, cfg)
        again = split(dict(reversed(rows.items())), cfg)
        self.assertEqual(digest(epoch, probe), digest(*again))
        self.assertEqual((len(epoch), len(probe)), (17, 5))
        self.assertFalse({r["query_id"] for r in epoch} & {r["query_id"] for r in probe})
        self.assertTrue(all(int(r["query_id"][1:]) % 2 for r in epoch + probe if r["source"] == "CIRR"))
        with self.assertRaises(ValueError):
            split(rows, dict(cfg, cirr_queries=20))

    def test_added_positives_share_a_bounded_weight(self) -> None:
        from lora_v10_plan import settings, weighted_row

        for m in range(9):
            extras = [str(i) for i in range(m)]
            r = dict(source="MERIT", query_id="x", target_hard=list("abc"),
                     positive_ids=list("abc")+extras, qwen32b_positive=extras, hard_negative_ids=[])
            w = weighted_row(r, set(), settings())["weights"]
            self.assertAlmostEqual(sum(w), 1)
            for j, weight in enumerate(w):
                self.assertAlmostEqual(weight, (1-.6*m/(m+2))/3 if j < 3 else .6/(m+2))

    def test_ignored_images_and_source_rules(self) -> None:
        from lora_v10_plan import OA, settings, weighted_row

        r = dict(source="MERIT", query_id="x", target_hard=["a"], positive_ids=list("abc"),
                 qwen32b_positive=["b", "c"], hard_negative_ids=["a", "b", "d"])
        row = weighted_row(r, {"a", "b"}, settings())
        self.assertEqual(row["positive_ids"], ["a", "c"])
        self.assertEqual(row["hard_negative_ids"], ["d"])
        self.assertAlmostEqual(row["weights"][1], .2)
        r.update(source="LaSCo", qwen32b_positive=[], provisional_positive_ids=list("bc"), hard_negative_ids=["d"])
        self.assertEqual(weighted_row(r, set(), settings())["weights"], [.7, .15, .15, .3])
        r.update(source=OA, original_positive_ids=["a"], provisional_positive_ids=[], confirmed_extra_positive_ids=list("bc"))
        self.assertEqual(weighted_row(r, set(), settings())["weights"], [.7, .15, .15, .5])

    def test_config_is_consistent(self) -> None:
        from lora_v10_plan import settings

        cfg = settings()
        self.assertEqual(sum(cfg["expected"].values()), 32086)
        self.assertEqual(cfg["expected"].keys(), cfg["negative_weight"].keys())
        self.assertLessEqual(cfg["probe"].keys(), cfg["expected"].keys())
        self.assertEqual(cfg["dropout"], 0.0)
        self.assertLess(cfg["train_minutes"], cfg["stop_minutes"])

    def test_evaluation_data_cannot_be_loaded_for_training(self) -> None:
        from lora_v10_plan import load, settings

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"CS419_EVAL_REGISTRY": str(Path(tmp) / "reg.json")}):
            with self.assertRaisesRegex(Exception, "(?i)pinpoint"):
                load(Path(tmp), Path(tmp) / "pinpoint/teacher.bin", Path(tmp), {}, settings())


@unittest.skipIf(torch is None, "PyTorch is required")
class LossTests(unittest.TestCase):
    cfg = dict(kl_weight=1., kl_temperature=1., bce_weight=.25)

    def pairs(self) -> tuple[list, dict]:
        from lora_vision import Pair

        teacher = {("q", "a"): 2., ("q", "b"): 0., ("r", "a"): 0., ("r", "b"): 0.}
        return [Pair(("q", "a"), (), "", 1, 1.), Pair(("q", "b"), (), "", 0, .5), Pair(("q", "x"), (), "", 0, .5),
                Pair(("r", "a"), (), "", 0, 0.), Pair(("r", "b"), (), "", 1, 1.)], teacher

    def test_values_match_hand_calculation(self) -> None:
        from lora_v10_train import losses, objective

        pairs, teacher = self.pairs()
        draws, values = losses(torch.tensor([0., 0., 1., 3., 3.]), pairs, teacher, self.cfg)
        self.assertEqual(draws, ["q", "r"])
        p = math.exp(2) / (math.exp(2) + 1)
        kl = p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p))
        negative = .5 * math.log(2) + .5 * math.log(1 + math.e)
        expected = torch.tensor([[kl, math.log(2), negative], [0., math.log(1 + math.exp(-3)), 0.]])
        torch.testing.assert_close(values, expected)
        torch.testing.assert_close(objective(values, 2, self.cfg),
                                   (expected[:, 0].sum() + .25 * expected[:, 1:].sum()) / 2)

    def test_kl_ignores_level_and_is_zero_only_on_the_teacher_order(self) -> None:
        from lora_v10_train import losses

        pairs, teacher = self.pairs()
        for shift in (-5., 4.):
            values = losses(torch.tensor([2. + shift, shift, 9., 1., 1.]), pairs, teacher, self.cfg)[1]
            self.assertAlmostEqual(values[0, 0].item(), 0., places=5)
        self.assertGreater(losses(torch.tensor([0., 2., 0., 0., 0.]), pairs, teacher, self.cfg)[1][0, 0].item(), 1.)

    def test_splitting_extra_images_does_not_change_the_gradient(self) -> None:
        from lora_v10_train import losses, objective

        pairs, teacher = self.pairs()
        whole = torch.tensor([.3, -.2, .7, .1, -.4], requires_grad=True)
        objective(losses(whole, pairs, teacher, self.cfg)[1], 2, self.cfg).backward()
        parts = whole.detach().clone().requires_grad_()
        for index in ([0, 1], [2, 3, 4]):
            objective(losses(parts[index], [pairs[i] for i in index], teacher, self.cfg)[1], 2, self.cfg).backward()
        torch.testing.assert_close(whole.grad, parts.grad)


@unittest.skipIf(torch is None, "PyTorch is required")
class PackingTests(unittest.TestCase):
    def test_lists_stay_whole_and_single_images_fill_space(self) -> None:
        from lora_v10_train import pack

        units = [(100, list(range(20))), (80, list(range(20, 40))), *((60, [i]) for i in range(40, 48))]
        chunks = pack(units, 2500, 48)
        self.assertEqual(sorted(sum(chunks, [])), list(range(48)))
        self.assertEqual(len(chunks), 2)
        for unit in (range(20), range(20, 40)):
            self.assertEqual(sum(set(unit) <= set(chunk) for chunk in chunks), 1)
        self.assertEqual(pack([(200, list(range(20)))], 1000, 48), [list(range(20))])
        self.assertTrue(all(len(chunk) <= 24 for chunk in pack(units, 10**6, 24)))

    def test_training_partition_groups_only_teacher_images(self) -> None:
        from lora_v10_train import ListScorer
        from lora_vision import Pair

        scorer = ListScorer.__new__(ListScorer)
        scorer.model = SimpleNamespace(training=True)
        scorer.teacher = {(q, str(n)): 0. for q in "ab" for n in range(20)}
        pairs = [Pair((q, str(n)), (), "") for q in "ab" for n in range(23)]
        chunks = list(scorer.partition(pairs, [100] * len(pairs), 104 * 23, 48))
        self.assertEqual(sorted(sum(chunks, [])), list(range(46)))
        for q in "ab":
            holders = {k for k, chunk in enumerate(chunks) for i in chunk if pairs[i].key[0] == q and pairs[i].key in scorer.teacher}
            self.assertEqual(len(holders), 1)

    def test_out_of_memory_shrinks_then_recomputes_then_stops(self) -> None:
        from lora_v10_train import ListTrainer

        def trainer(failures: int) -> SimpleNamespace:
            calls = iter([torch.cuda.OutOfMemoryError()] * failures + [{"q": torch.zeros(3)}])

            def backward(*_: object) -> dict:
                result = next(calls)
                if isinstance(result, Exception):
                    raise result
                return result

            state = SimpleNamespace(ooms=0, tokens=1000, limit=48, checkpointing=False, step=0, processed=0)
            events: list[str] = []
            return SimpleNamespace(
                state=state, events=events, backward=backward, snapshot=events.append,
                checkpointing=lambda: setattr(state, "checkpointing", True),
                optimizer=SimpleNamespace(zero_grad=lambda **_: None, step=lambda: events.append("step")),
                scheduler=SimpleNamespace(step=lambda: None))

        for failures, tokens, recompute in ((0, 1000, False), (1, 500, False), (2, 500, True)):
            fake = trainer(failures)
            ListTrainer.advance(fake, [1, 2], None, None)
            self.assertEqual((fake.state.tokens, fake.state.checkpointing, fake.state.step, fake.state.processed),
                             (tokens, recompute, 1, 2))
        fake = trainer(3)
        with self.assertRaisesRegex(RuntimeError, "does not fit"):
            ListTrainer.advance(fake, [1], None, None)
        self.assertEqual(fake.events, ["last"])


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PinPointTests(unittest.TestCase):
    def test_only_the_frozen_visual_checkpoint_is_evaluated(self) -> None:
        import pinpoint_v10
        from lora_data import save, sha
        from src.models.shared_qwen import RERANKER_MODEL, RERANKER_REVISION

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "epoch_1").mkdir()
            weights = root / "epoch_1/adapter_model.safetensors"
            weights.write_bytes(b"adapter")
            digest = sha(weights)

            def check(steps: int = 371, model: str = RERANKER_MODEL, count: int = 1212, config: dict | None = None) -> None:
                save(root / "summary.json", dict(
                    training_complete=True, fallback_mode=False, steps=371, adapter_sha256=digest,
                    evaluation=dict(visual_1212_epoch_1=dict(complete=True, count=count))))
                save(root / "epoch_1/state.json", dict(state=dict(step=steps), identity=dict(
                    config=config or pinpoint_v10.settings(),
                    shared=dict(reranker=dict(model_name=model, revision=RERANKER_REVISION)))))
                pinpoint_v10.frozen_adapter(root)

            with self.assertRaises(ValueError):
                check()
            with patch.object(pinpoint_v10, "ADAPTER_SHA", digest):
                check()
                for change in (dict(steps=300), dict(model="other/model"), dict(count=1000), dict(config={"rank": 16})):
                    with self.subTest(change), self.assertRaises(ValueError):
                        check(**change)
                weights.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    check()


class NotebookTests(unittest.TestCase):
    def test_locate_finds_each_input_once_and_skips_images(self) -> None:
        import build_reranker_lora_v10 as build

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (f"train/{build.TRAIN}/queries_train.json", "train/CIRR/shared_qwen_inputs/manifest.json",
                         "model/shared_qwen_inputs/manifest.json", f"teacher/{build.ARCHIVE}",
                         "extra/fashioniq-addition.bin", "core/cir_reranker_core2b-ap10/eval/visual_1212_epoch_2.jsonl"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).touch()
            scope = dict(os=os, Path=Path, time=SimpleNamespace(monotonic=lambda: 0.), STARTED=0., INPUT=root,
                         TRAIN=build.TRAIN, ARCHIVE=build.ARCHIVE)
            with patch("builtins.print"):
                exec(build.LOCATE, scope)
            self.assertEqual(scope["FOUND"]["manifest"], [root / "model/shared_qwen_inputs/manifest.json"])
            (root / f"copy/{build.ARCHIVE}").parent.mkdir()
            (root / f"copy/{build.ARCHIVE}").touch()
            with self.assertRaisesRegex(ValueError, "one copy"):
                exec(build.LOCATE, dict(scope))

    def test_template_changes_are_detected(self) -> None:
        from build_reranker_lora_v10 import replace

        self.assertEqual(replace("a b", ("a", "c")), "c b")
        for text in ("b", "a a"):
            with self.assertRaisesRegex(ValueError, "Template changed"):
                replace(text, ("a", "c"))

    def test_notebook_cells_compile(self) -> None:
        import build_reranker_lora_v10 as build

        if not (build.OUT / "overlay.json").is_file():
            self.skipTest("Local V10 preflight is required")
        cells, _ = build.cells()
        code = {name: source for kind, name, source in cells if kind == "code"}
        for name, source in code.items():
            compile(source, name, "exec")
            self.assertNotIn("rglob", source)
        self.assertIn("lora_v10_train", code["train"])
        self.assertIn("345*60", code["train"])


if __name__ == "__main__":
    unittest.main()
