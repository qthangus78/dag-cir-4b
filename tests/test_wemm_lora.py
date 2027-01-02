from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))

try:
    import peft
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
except ImportError:
    torch = None

if torch is not None:
    from src.data.schemas import RelevanceJudgment
    from src.pipeline.stages import Stage1Record

DOMAINS = {"CIRR": "general", "MERIT": "product"}


def record(query: str, refs: list[str]) -> Stage1Record:
    return Stage1Record(query, refs, [f"{r}.jpg" for r in refs], "red", [], len(refs) > 1, False, False, [], [], [], [])


def unit(values: object) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.as_tensor(np.array(values), dtype=torch.float32), dim=-1)


@unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")
class UpdateTests(unittest.TestCase):
    CFG = dict(steps=50, lr=0.01, student_temperature=0.05)
    OPTION = dict(teacher_temperature=1.0, anchor=0.3)

    def test_query_moves_towards_the_photo_that_the_reranker_prefers(self) -> None:
        from query_update import refine

        photos = unit(np.random.default_rng(0).normal(size=(1, 5, 16)))
        query = unit(photos[0].mean(0, keepdim=True).numpy())
        scores = torch.tensor([[0.01, 0.01, 0.95, 0.01, 0.01]])
        moved = refine(query, photos, scores, self.OPTION, self.CFG)
        self.assertGreater(float(moved[0] @ photos[0, 2]), float(query[0] @ photos[0, 2]) + 0.05)
        self.assertAlmostEqual(float(moved.norm()), 1.0, places=5)

    def test_queries_do_not_influence_each_other(self) -> None:
        from query_update import refine

        rng = np.random.default_rng(1)
        photos, queries, scores = unit(rng.normal(size=(3, 4, 8))), unit(rng.normal(size=(3, 8))), torch.tensor(rng.uniform(size=(3, 4)))
        together = refine(queries, photos, scores, self.OPTION, self.CFG)
        alone = refine(queries[1:2], photos[1:2], scores[1:2], self.OPTION, self.CFG)
        self.assertTrue(torch.allclose(together[1:2], alone, atol=1e-5))

    def test_works_inside_no_grad(self) -> None:
        from query_update import refine

        with torch.no_grad():
            self.assertEqual(refine(unit([[1.0, 0.0]]), unit([[[0.0, 1.0], [1.0, 0.0]]]), torch.tensor([[0.9, 0.1]]), self.OPTION, self.CFG).shape, (1, 2))


@unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")
class PlanTests(unittest.TestCase):
    ROW = dict(query_id="q", source="MERIT", text="the first image in red", reference_ids=["ref"],
               listwise=[("maybe", 1.0), ("target", -1.0), ("bad", -4.0)], positives=[("target", 1.0)], negatives=[("neg", 1.0)])
    PLACE = {i: n for n, i in enumerate(("ref", "target", "maybe", "bad", "neg", "close", "copy", "far", "other"))}
    CFG = dict(outside_weight=2.0, hidden_depth=100)

    def sample(self, **change: object) -> object:
        from wemm_lora_plan import make_sample

        return make_sample(self.ROW | {"use_teacher": True} | change, [5, 3, 4], [1, 6], 1, self.PLACE, {i: i for i in self.PLACE}, self.CFG)

    def test_only_judged_or_distant_photos_are_negatives(self) -> None:
        s = self.sample()
        names = {i for i, n in self.PLACE.items() if n in set(s.hidden.tolist())}
        self.assertEqual(names, {"ref", "target", "maybe", "close", "copy"})   # not "bad", "neg" or "far"
        self.assertEqual(s.teacher.max(), s.teacher[s.listed.tolist().index(self.PLACE["target"])])

    def test_a_rewritten_query_keeps_labels_but_no_teacher(self) -> None:
        from wemm_lora_plan import restore_texts

        row, = restore_texts([self.ROW], {"q": ["released sentence", True]})
        self.assertEqual((row["text"], row["use_teacher"]), ("released sentence", False))
        s = self.sample(use_teacher=False)
        self.assertEqual(len(s.listed), 0)
        self.assertIn(self.PLACE["bad"], s.hidden.tolist())   # close to the query and no longer judged

    def test_loss_ignores_other_domains_and_accepts_an_empty_list(self) -> None:
        from embed_lora_plan import losses

        cfg = dict(kl_weight=1.0, kl_temperature=0.05, teacher_temperature=1.0, nce_weight=0.1, nce_temperature=0.03)
        line = torch.linspace(-0.2, 0.6, len(self.PLACE)).repeat(2, 1).requires_grad_()
        blocked = torch.zeros(2, len(self.PLACE), dtype=torch.bool)
        blocked[:, self.PLACE["other"]] = True
        values = losses(line.masked_fill(blocked, -1e4), [self.sample(), self.sample(use_teacher=False)], cfg)
        values.sum().backward()
        self.assertTrue(torch.isfinite(values).all() and torch.isfinite(line.grad).all())
        self.assertEqual(float(line.grad[:, self.PLACE["other"]].abs().sum()), 0.0)
        self.assertEqual(values[1, 0].item(), 0.0)

    def test_lora_must_beat_the_best_setting_without_it(self) -> None:
        from wemm_lora_plan import decide

        rng, cfg = np.random.default_rng(0), dict(bootstrap=300, seed=0)
        base = rng.uniform(0.2, 0.6, size=(300, 2))
        clusters = [str(n // 2) for n in range(300)]
        noise = base + rng.normal(0, 0.2, size=base.shape)
        self.assertEqual(decide({"base": base}, clusters, cfg)["chosen"], "base")
        self.assertEqual(decide({"base": base, "update": base + 0.05}, clusters, cfg)["chosen"], "update")
        self.assertEqual(decide({"base": base, "update": base + 0.05, "lora": base + 0.1}, clusters, cfg)["chosen"], "lora")
        self.assertEqual(decide({"base": base, "lora_update": noise - noise.mean(0) + base.mean(0) + 0.002}, clusters, cfg)["chosen"], "base")

    def test_released_fashion_captions_are_joined(self) -> None:
        from wemm_lora_plan import released_text

        self.assertEqual(released_text("is red. | has long sleeves"), "is red and has long sleeves")


@unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")
class V2BTests(unittest.TestCase):
    ROW = dict(query_id="q", source="MERIT", reference_ids=["b", "a"], text="rewritten",
               listwise=[("bad", -1.), ("unknown", -3.)], positives=[("gt", 0.8), ("extra", 0.2)],
               negatives=[("bad", 0.3)])
    PLACE = {i: n for n, i in enumerate(("a", "b", "gt", "extra", "bad", "unknown", "unused"))}

    def sample(self, **updates: object) -> object:
        import wemm_lora_plan
        from wemm_lora_v2b import make_sample

        row, paths = self.ROW | updates, {i: i for i in self.PLACE}
        contrast = None
        if row["positives"] and row["listwise"]:
            contrast = wemm_lora_plan.make_sample({"use_teacher": True} | row, [], [], 1, self.PLACE, paths, dict(outside_weight=2.0, hidden_depth=100))
        return make_sample(row, self.PLACE, paths, 1., contrast)

    def test_teacher_keeps_scores_even_when_a_negative_ranks_first(self) -> None:
        from wemm_lora_v2b import losses, settings

        sample = self.sample()
        self.assertEqual(sample.paths, ["b", "a"])
        self.assertEqual(sample.listed.tolist(), [4, 5])
        self.assertEqual(sample.teacher.tolist(), [-1., -3.])
        cfg = settings("v2c")["loss"] | {"sigmoid_scale": 1., "sigmoid_bias": 0., "teacher_temperature": 1.}
        nothing = torch.zeros((1, 7), dtype=torch.bool)
        line = torch.zeros((1, 7), requires_grad=True)
        kl, bce, _ = losses(line, [sample], nothing, cfg)[0]
        p = 1 / (1 + math.exp(-2))
        self.assertAlmostEqual(float(kl.detach()), p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p)), places=6)
        self.assertAlmostEqual(float(bce.detach()), 1.3 * math.log(2), places=6)
        g = torch.autograd.grad(kl, line, retain_graph=True)[0]
        self.assertLess(g[0, 4].item(), 0)
        self.assertGreater(g[0, 5].item(), 0)
        bce.backward()
        torch.testing.assert_close(line.grad, torch.tensor([[0., 0., -0.4, -0.1, 0.15, 0., 0.]]))

    def test_only_the_contrastive_term_reaches_photos_outside_the_labels(self) -> None:
        from wemm_lora_v2b import losses, settings

        sample = self.sample(listwise=[("gt", 2.), ("extra", 2.), ("unknown", 0.1)], negatives=[])
        torch.testing.assert_close(sample.teacher, torch.tensor([2., 2., 0.1]))   # the pack has already lifted the targets
        line, nothing = torch.zeros((1, 7), requires_grad=True), torch.zeros((1, 7), dtype=torch.bool)
        cfg = settings("v2c")["loss"] | {"sigmoid_bias": -8.}
        values = losses(line, [sample], nothing, cfg)
        self.assertTrue(torch.isfinite(values).all())
        bce, = torch.autograd.grad(values[0, 1], line, retain_graph=True)
        self.assertEqual(bce[0, 5].item(), 0)
        self.assertLess(bce[0, 2].item(), 0)
        nce, = torch.autograd.grad(values[0, 2], line)
        unused, unknown = self.PLACE["unused"], self.PLACE["unknown"]
        self.assertGreater(nce[0, unused].item(), 0)    # pushed away without a label
        self.assertEqual(nce[0, unknown].item(), 0)     # the 8B calls it a match, so it is hidden
        self.assertLess(nce[0, 2].item(), 0)
        other = nothing.clone()
        other[0, unused] = True
        nce, = torch.autograd.grad(losses(line, [sample], other, cfg)[0, 2], line)
        self.assertEqual(nce[0, unused].item(), 0)      # a photo of another domain is no negative

    def test_the_contrastive_term_follows_the_label_weights(self) -> None:
        from wemm_lora_v2b import losses, settings

        cfg = settings("v2c")["loss"] | {"sigmoid_bias": -8., "nce_temperature": 1.}
        line, nothing = torch.zeros((1, 7), requires_grad=True), torch.zeros((1, 7), dtype=torch.bool)
        # Hidden: a, b, gt, extra. Negatives: bad, unknown, unused. Each correct photo gives log(1 + 3).
        nce = losses(line, [self.sample()], nothing, cfg)[0, 2]
        self.assertAlmostEqual(float(nce.detach()), math.log(4), places=6)
        grad, = torch.autograd.grad(nce, line)
        torch.testing.assert_close(grad, torch.tensor([[0., 0., -0.6, -0.15, 0.25, 0.25, 0.25]]))   # 0.8 and 0.2 of 3/4
        wrong = self.sample()
        with self.assertRaises(ValueError):
            from wemm_lora_v2b import make_sample

            wrong.contrast.positives = wrong.contrast.positives.flip(0)
            make_sample(self.ROW, self.PLACE, {i: i for i in self.PLACE}, 1., wrong.contrast)

    def test_threshold_lies_between_correct_and_wrong_train_photos(self) -> None:
        from wemm_lora_v2b import settings, sigmoid_bias

        self.assertNotIn("sigmoid_bias", settings("v2c")["loss"])
        self.assertAlmostEqual(sigmoid_bias([0.5, 0.6, 0.4], [0.3, 0.2, 0.4], 20.), -8.0)
        with self.assertRaises(ValueError):
            sigmoid_bias([0.5], [], 20.)

    def test_invalid_rows_are_refused(self) -> None:
        for change in ({"listwise": []}, {"listwise": [("gt", 1.), ("gt", 2.)]},
                       {"negatives": [("gt", 0.2)]}, {"positives": [("gt", float("nan"))]}):
            with self.assertRaises(ValueError):
                self.sample(**change)

    def test_restored_queries_and_probe_keep_all_logits_and_stay_separate(self) -> None:
        from wemm_lora_v2b import prepare_data

        counts = dict(queries=1, teacher_pairs=2, positives=2, negatives=1, restored=1)
        data = dict(epoch=[self.ROW], probe=[self.ROW | {"query_id": "p"}], schedule="test", files=self.PLACE)
        cfg = dict(schedule="test", expected={"epoch": counts, "probe": counts})
        texts = {"q": ["original", True], "p": ["probe", True]}
        with TemporaryDirectory() as tmp, patch.dict(os.environ, CS419_EVAL_REGISTRY=str(Path(tmp) / "registry.json")), \
                patch("src.data.schemas.DatasetSplitGuard.MIN_REGISTRY_SIZE", 0):
            train, held, coverage = prepare_data(data, texts, cfg)
            self.assertEqual([r["text"] for r in train + held], ["original", "probe"])
            self.assertEqual(train[0]["listwise"], self.ROW["listwise"])
            self.assertEqual(coverage["probe"]["top_is_negative"], 1)
            self.assertEqual(coverage["epoch"]["without_listed_positive"], 1)
            with self.assertRaises(ValueError):
                prepare_data(data | {"probe": [self.ROW]}, texts, cfg)
            with self.assertRaises(ValueError):
                prepare_data(data | {"epoch": [self.ROW | {"listwise": [("bad", -1.)]}]}, texts, cfg)


def tiny_wemm() -> torch.nn.Module:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    torch.manual_seed(0)
    module = torch.nn.Module()
    module.language_model = Qwen3_5TextModel(Qwen3_5TextConfig(
        vocab_size=60, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_key_head_dim=8, linear_num_value_heads=2, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"]))
    module.forward = lambda **kw: module.language_model(**kw)
    return module


class Batch(dict):
    def to(self, device: str) -> Batch:
        return self


@unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")
class TrainTests(unittest.TestCase):
    LORA = dict(rank=4, alpha=8, modules=25, projections=["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"])

    def attach(self) -> tuple[torch.nn.Module, object, list]:
        from wemm_lora_train import attach

        module = tiny_wemm()
        size = 4 * sum(m.in_features + m.out_features for n, m in module.named_modules()
                       if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in self.LORA["projections"])
        model, weights = attach(module, self.LORA | {"parameters": size})
        return module, model, weights

    def test_both_layer_types_get_an_adapter_and_gates_stay_frozen(self) -> None:
        module, _, weights = self.attach()
        names = {n.split(".lora_")[0].rsplit(".", 1)[-1] for n, p in module.named_parameters() if p.requires_grad}
        self.assertEqual(names, set(self.LORA["projections"]))
        self.assertEqual(len(weights), 50)

    def test_fit_learns_saves_every_epoch_and_can_be_cut(self) -> None:
        from embed_lora_plan import Sample
        from wemm_lora_train import QueryTrainer

        module, model, weights = self.attach()
        gallery = unit(np.random.default_rng(0).normal(size=(20, 32)))
        samples = [Sample(f"q{n}", "CIRR" if n % 2 else "MERIT", ["r"], f"{n}", 1.0, torch.tensor([n]), torch.tensor([n, 19]),
                          torch.tensor([n + 1]), torch.zeros(1), torch.tensor([n, n + 1, n + 2]), torch.tensor([3.0, 0.0, -2.0])) for n in range(8)]
        cfg = dict(seed=0, lr=3e-3, betas=[0.9, 0.999], eps=1e-8, decay=0.0, clip=1.0, warmup=0.1, epochs=4, batch=4, micro=3, loader_workers=2,
                   log_steps=2, rate_check=2, marker_rate=0.5,
                   loss=dict(kl_weight=1.0, kl_temperature=0.05, teacher_temperature=1.0, nce_weight=0.1, nce_temperature=0.03))

        def prepare(self: object, part: list, texts: list[str]) -> Batch:
            ids = torch.tensor([[5 + int(t), 7, 9 + int(t), 11, 2] for t in texts])
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

        masks = {"general": torch.ones(20, dtype=torch.bool), "product": torch.ones(20, dtype=torch.bool)}
        with TemporaryDirectory() as folder, patch("embed_lora.QueryBatches.prepare", prepare), patch("sys.stdout", io.StringIO()):
            trainer = QueryTrainer(SimpleNamespace(torch_module=module, device="cpu"), model, weights, gallery, samples, cfg,
                                   Path(folder) / "log.jsonl", masks=masks, domains=DOMAINS)
            before, ends = trainer.held_kl(samples), []
            self.assertTrue(trainer.fit(1e12, ends.append))
            self.assertEqual((trainer.step, ends), (8, [1, 2, 3]))
            self.assertLess(trainer.held_kl(samples), 0.8 * before)
            self.assertAlmostEqual(trainer.optimizer.param_groups[0]["lr"], 0.0, places=6)
            trainer.step = 0
            trainer.shorten(3)
            self.assertFalse(trainer.fit(0.0, ends.append))   # the time limit has passed
            lines = (Path(folder) / "log.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[-1])["step"], 8)

    def test_memory_check_halves_the_forward_until_it_fits(self) -> None:
        from wemm_lora_train import QueryTrainer

        trainer = object.__new__(QueryTrainer)
        trainer.micro, trainer.optimizer = 8, SimpleNamespace(zero_grad=lambda set_to_none: None)

        def backward(samples: list, texts: list[str]) -> None:
            if trainer.micro > 2:
                raise torch.cuda.OutOfMemoryError("full")

        trainer.backward = backward
        with patch("sys.stdout", io.StringIO()):
            trainer.fit_memory([SimpleNamespace(text="a")])
        self.assertEqual(trainer.micro, 2)

    def test_v2b_train_keeps_short_last_batch_and_counts_all_teacher_pairs(self) -> None:
        from wemm_lora_plan import settings
        from wemm_lora_train import QueryTrainer
        import wemm_lora_v2b as v2b

        module, model, weights = self.attach()
        samples = [V2BTests().sample(query_id=str(i), text=str(i)) for i in range(5)]
        gallery = unit(np.random.default_rng(1).normal(size=(7, 32)))
        cfg = settings()["train"] | dict(loss=v2b.settings("v2c")["loss"] | {"sigmoid_bias": -8.0}, seed=1, batch=3, micro=2, log_steps=1,
                                        epochs=2, rate_check=1, loader_workers=1)

        def prepare(self: object, group: list, texts: list[str]) -> Batch:
            ids = torch.tensor([[3 + int(t), 4, 2] for t in texts])
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

        with TemporaryDirectory() as folder, patch("embed_lora.QueryBatches.prepare", prepare), patch("sys.stdout", io.StringIO()), \
                patch("wemm_lora_train.shorter", side_effect=AssertionError("V2-B cannot shorten an epoch")):
            log = Path(folder) / "log.jsonl"
            trainer = QueryTrainer(SimpleNamespace(torch_module=module, device="cpu"), model, weights, gallery, samples,
                                   cfg, log, masks={"product": torch.ones(7, dtype=torch.bool)}, domains=DOMAINS)
            self.assertTrue(trainer.fit(1e12, lambda n: None))
            self.assertEqual((trainer.step, trainer.processed, trainer.teacher_pairs), (4, 10, 20))
            last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(len(last["kl_bce_nce"]["all"]), 3)
            self.assertTrue(all(map(math.isfinite, last["kl_bce_nce"]["all"])))
            self.assertEqual(last["teacher_pairs_seen"], 20)

    def test_only_the_kept_queries_pay_the_keep_term(self) -> None:
        from embed_lora import query_vectors
        from wemm_lora_plan import settings
        from wemm_lora_train import QueryTrainer
        import wemm_lora_v2b as v2b

        def prepare(self: object, group: list, texts: list[str]) -> Batch:
            ids = torch.tensor([[3 + int(t), 4, 2] for t in texts])
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

        gallery, moved, scores = unit(np.random.default_rng(1).normal(size=(7, 32))), {}, {}
        with TemporaryDirectory() as folder, patch("embed_lora.QueryBatches.prepare", prepare), patch("sys.stdout", io.StringIO()):
            for weight in (1e-6, 50.0):
                torch.manual_seed(0)
                module, model, weights = self.attach()
                samples = [V2BTests().sample(query_id=str(i), text=str(i)) for i in range(5)]
                cfg = settings()["train"] | dict(loss=v2b.settings("v2d")["loss"] | {"sigmoid_bias": -8.0}, seed=1, batch=3,
                                                micro=2, log_steps=1, epochs=8, loader_workers=1, lr=3e-3)
                backbone = SimpleNamespace(torch_module=module, device="cpu")
                with torch.no_grad():
                    kept = [v2b.KeptQuery(f"k{i}", "CIRR", ["p"], str(i), query_vectors(backbone, prepare(None, [], [str(i)]))[0]) for i in range(5, 42)]
                log = Path(folder) / f"{weight}.jsonl"
                trainer = QueryTrainer(backbone, model, weights, gallery, samples, cfg, log, masks={"product": torch.ones(7, dtype=torch.bool)},
                                       domains=DOMAINS, kept=kept, keep_weight=weight)
                start = trainer.held(samples)
                self.assertEqual(list(start), ["kl", "bce", "nce"])
                self.assertAlmostEqual(trainer.moved(kept), 0.0, places=5)
                self.assertTrue(trainer.fit(1e12, lambda n: None))
                # Every kept query is read once, and none counts as a labelled one.
                self.assertEqual((trainer.kept_seen, trainer.processed, trainer.teacher_pairs), (37, 40, 80))
                moved[weight], scores[weight] = trainer.moved(kept), trainer.held_kl(samples)
                self.assertEqual(json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["kept_seen"], 37)
                self.assertLess(scores[weight], start["kl"])   # the teacher is still learned
        self.assertGreater(moved[1e-6], 0.01)
        self.assertLess(moved[50.0], 0.5 * moved[1e-6])

    def test_the_keep_gradient_does_not_depend_on_the_forward_size(self) -> None:
        from embed_lora import query_vectors
        from wemm_lora_plan import settings
        from wemm_lora_train import QueryTrainer
        import wemm_lora_v2b as v2b

        def prepare(self: object, group: list, texts: list[str]) -> Batch:
            ids = torch.tensor([[3 + int(t), 4, 2] for t in texts])
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

        module, model, weights = self.attach()
        samples = [V2BTests().sample(query_id=str(i), text=str(i)) for i in range(4)]
        cfg = settings()["train"] | dict(loss=v2b.settings("v2d")["loss"] | {"sigmoid_bias": -8.0}, seed=1, batch=4, micro=2, epochs=1, loader_workers=1)
        backbone = SimpleNamespace(torch_module=module, device="cpu")
        target = unit(np.random.default_rng(3).normal(size=(5, 32)))
        kept = [v2b.KeptQuery(f"k{i}", "CIRR", ["p"], str(i), target[i]) for i in range(5)]
        with TemporaryDirectory() as folder, patch("embed_lora.QueryBatches.prepare", prepare):
            trainer = QueryTrainer(backbone, model, weights, unit(np.random.default_rng(1).normal(size=(7, 32))), samples, cfg, Path(folder) / "log",
                                   masks={"product": torch.ones(7, dtype=torch.bool)}, domains=DOMAINS, kept=kept, keep_weight=4.0)

            def gradient(size: int, turn: list) -> torch.Tensor:
                trainer.optimizer.zero_grad(set_to_none=True)
                trainer.micro, trainer.turn = size, (turn, 0, [])   # other size than prepared: the inputs are made again
                trainer.backward(samples, [s.text for s in samples])
                return torch.cat([w.grad.flatten().clone() if w.grad is not None else torch.zeros(w.numel()) for w in weights])

            plain, small, large = gradient(2, []), gradient(1, kept), gradient(5, kept)
            torch.testing.assert_close(small, large, rtol=1e-3, atol=1e-5)
            trainer.optimizer.zero_grad(set_to_none=True)
            (4.0 * v2b.drift(query_vectors(backbone, prepare(None, [], [s.text for s in kept])), kept).mean()).backward()
            only = torch.cat([w.grad.flatten() if w.grad is not None else torch.zeros(w.numel()) for w in weights])
            torch.testing.assert_close(large, plain + only, rtol=1e-3, atol=1e-5)

    def test_a_v2d_run_trains_one_adapter_per_keep_weight_from_the_same_start(self) -> None:
        import hashlib

        from embed_lora import query_vectors
        from safetensors.torch import load_file
        from wemm_lora_plan import settings
        import wemm_lora_train as m
        import wemm_lora_v2b as v2b

        def prepare(self: object, group: list, texts: list[str]) -> Batch:
            ids = torch.tensor([[3 + int(t), 4, 2] for t in texts])
            return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

        def row(n: int) -> dict:
            return dict(query_id=f"q{n}", source="CIRR", text=str(n), reference_ids=[f"r{n}"], listwise=[(f"g{n}", 2.0), (f"g{n + 1}", -2.0)],
                        positives=[(f"g{n}", 1.0)], negatives=[(f"g{n + 1}", 0.5)])

        module = tiny_wemm()
        size = 4 * sum(x.in_features + x.out_features for n, x in module.named_modules()
                       if isinstance(x, torch.nn.Linear) and n.rsplit(".", 1)[-1] in self.LORA["projections"])
        backbone = SimpleNamespace(torch_module=module, device="cpu", model_name="tiny", _messages=None)
        gallery = np.random.default_rng(0).normal(size=(80, 32)).astype(np.float32)
        backbone.encode_images = lambda paths, batch: gallery[:len(paths)]

        def encode_queries(asked: list, batch: int) -> np.ndarray:
            with torch.no_grad():
                return query_vectors(backbone, prepare(None, [], [text for _, text in asked])).numpy()

        backbone.encode_queries = encode_queries
        data = dict(schedule="s", photo_pack_sha256="own", epoch=[row(n) for n in range(6)], probe=[row(n) for n in range(6, 8)])
        kept = [dict(query_id=f"k{n}", source="CIRR", reference_ids=[f"p{n}"], text=str(n)) for n in range(10, 20)]
        data["files"] = {i: ["base", f"{i}.jpg"] for i in [*(f"{a}{n}" for a in "rg" for n in range(9)), *(f"p{n}" for n in range(10, 20))]}
        count = lambda rows: dict(queries=len(rows), teacher_pairs=2 * len(rows), positives=len(rows), negatives=len(rows), restored=0)
        small = v2b.settings("v2d") | dict(schedule="s", expected={k: count(data[k]) for k in ("epoch", "probe")})
        small["keep"] = small["keep"] | {"queries": 10, "weights": [1e-6, 50.0]}
        cfg = settings()
        cfg["lora"] = self.LORA | {"parameters": size}
        cfg["train"] |= dict(batch=2, micro=2, lr=3e-2, loader_workers=1, log_steps=1, hidden_depth=2)
        nothing = SimpleNamespace(assert_trainable=lambda *a: None, assert_no_eval_overlap=lambda *a: None)
        with TemporaryDirectory() as name, patch("embed_lora.QueryBatches.prepare", prepare), patch("sys.stdout", io.StringIO()), \
                patch.multiple(m, settings=lambda: cfg, load_pack=lambda *a: data, load_wemm=lambda f: (backbone, None), use_layout=lambda *a: None,
                               unpack_photos=lambda files, *a: {i: i for i in files}, total_parameters=lambda *a: 0, Guard=nothing), \
                patch.object(v2b, "settings", lambda variant: small), patch.object(v2b, "Guard", nothing), \
                patch("torch.cuda.max_memory_allocated", lambda: 0):
            root = Path(name)
            (root / "keep.json").write_text(json.dumps(kept), encoding="utf-8")
            (root / "texts.json").write_text("{}", encoding="utf-8")
            digest = lambda file: hashlib.sha256((root / file).read_bytes()).hexdigest()
            real = m.sha
            folders = {k: root / k for k in (*m.ARCHIVES, "lasco", "base", "wemm")} | {"keep": root / "keep.json"}
            provenance = dict(variant="v2d", train_pack_sha256="", texts_sha256=digest("texts.json"), keep_sha256=digest("keep.json"))
            with patch.object(m, "sha", lambda path: "own" if path == folders["own"] else real(path)):
                arguments = folders, root / "pack", root / "texts.json", root / "out", root / "scratch", __import__("time").monotonic()
                m.run(*arguments, provenance)
                with self.assertRaisesRegex(ValueError, "keep queries"):
                    m.run(*arguments, provenance | {"keep_sha256": "x"})
            summary = json.loads((root / "out/summary.json").read_text(encoding="utf-8"))
            names = ["keep_1e-06", "keep_50"]
            self.assertEqual((summary["status"], list(summary["adapters"]), summary["kept_seen"], summary["steps"]), ("complete", names, 10, 3))
            self.assertEqual(list(summary["held_kl"]), ["start", *names])
            self.assertAlmostEqual(summary["drift"]["start"]["kept"], 0.0, places=5)
            self.assertLess(summary["drift"]["keep_50"]["kept"], summary["drift"]["keep_1e-06"]["kept"])
            first, second = ([json.loads(x) for x in (root / f"out/train_{n}.jsonl").read_text(encoding="utf-8").splitlines()] for n in names)
            # Same start and same first batch: the first loss line is equal, and the later ones are not.
            self.assertEqual(first[0]["kl_bce_nce"], second[0]["kl_bce_nce"])
            self.assertNotEqual(first[-1]["kl_bce_nce"], second[-1]["kl_bce_nce"])
            self.assertEqual((first[0]["kept_drift"], first[-1]["step"], second[-1]["step"]), (0.0, 3, 3))
            weights = [load_file(root / f"out/{n}/adapter_model.safetensors") for n in names]
            self.assertTrue(any(not torch.equal(weights[0][k], weights[1][k]) for k in weights[0]))

    def test_keep_queries_with_labels_or_shared_photos_are_refused(self) -> None:
        import wemm_lora_v2b as v2b

        data = dict(epoch=[dict(query_id="a", reference_ids=["r"])], probe=[dict(query_id="b", reference_ids=["s"])], files=dict.fromkeys("rsxy"))
        row = lambda **changes: dict(query_id="k", source="CIRR", reference_ids=["x"], text="t") | changes
        other, cfg = row(query_id="l", reference_ids=["y"]), dict(queries=2, source="CIRR")
        self.assertEqual(len(v2b.check_kept([row(), other], data, cfg)), 2)
        for wrong in (row(query_id="a"), row(query_id="b"), row(query_id="l"), row(reference_ids=["r"]), row(reference_ids=["y"]), row(reference_ids=["z"]),
                      row(source="MERIT"), row(text=" "), row(positives=["x"])):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "keep term"):
                v2b.check_kept([wrong, other], data, cfg)

    def test_v2b_samples_get_a_threshold_from_train_queries_only(self) -> None:
        from wemm_lora_plan import settings
        from wemm_lora_train import prepare
        import wemm_lora_v2b as v2b

        def row(query: str, target: str, wrong: str) -> dict:
            return dict(query_id=query, source="CIRR", text="red", reference_ids=["ref"], listwise=[(target, 1.0), (wrong, -2.0)],
                        positives=[(target, 1.0)], negatives=[(wrong, 1.0)])

        angles = dict(ref=1.5, good=0.3, bad=1.0, far=1.4, other=0.1)
        backbone = SimpleNamespace(device="cpu", encode_images=lambda paths, batch: np.array([[math.cos(angles[p]), math.sin(angles[p])] for p in paths]),
                                   encode_queries=lambda asked, batch: np.array([[1.0, 0.0]] * len(asked)))
        cfg = settings()
        cfg["train"] |= dict(loss=v2b.settings("v2c")["loss"], hidden_depth=1, copy_cosine=0.9999)
        with patch("sys.stdout", io.StringIO()):
            _, _, samples, probe, _ = prepare([row("q", "good", "bad")], [row("p", "far", "other")], backbone, {i: i for i in angles}, cfg)
        middle = (math.cos(0.3) + math.cos(1.0)) / 2     # the held-out query does not count
        self.assertAlmostEqual(cfg["train"]["loss"]["sigmoid_bias"], -20 * middle, places=4)
        self.assertEqual((len(samples), len(probe)), (1, 1))
        place = {i: n for n, i in enumerate(sorted(angles))}
        self.assertEqual(set(samples[0].contrast.hidden.tolist()), {place["ref"], place["good"]})

    def test_adapter_round_trip(self) -> None:
        from embed_lora import load_adapter
        from wemm_lora_train import save_adapter

        _, model, weights = self.attach()
        with torch.no_grad():
            for w in weights:
                w.add_(0.1)
        with TemporaryDirectory() as folder:
            digest = save_adapter(model, Path(folder), "tencent/WeMM-Embedding-2B")
            _, fresh, other = self.attach()
            load_adapter(fresh, Path(folder), digest)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(weights, other, strict=True)))


def cpu(convert: object) -> object:
    """The final run asks for CUDA tensors. The test keeps them on the CPU."""
    return lambda value, device=None, **options: convert(value, **options)


class FakeReranker:
    """Prefers one hidden direction, like a reranker that knows the answer better than the query vector."""

    def __init__(self, truth: dict[str, torch.Tensor], photos: dict[str, torch.Tensor], out: Path) -> None:
        self.truth, self.photos, self.out, self.pairs = truth, photos, out, 0
        out.mkdir(parents=True, exist_ok=True)

    def score(self, jobs: list) -> dict[tuple[str, str], float]:
        found = {(r.query_id, r.candidate_ids[k]): float(torch.sigmoid(12 * (self.truth[r.query_id] @ self.photos[r.candidate_ids[k]]) - 6))
                 for r, rows in jobs for k in rows}
        self.pairs += len(found)
        return found

    def fill(self, name: str, view: object, records: list, depth: int, deadline: float) -> bool:
        found = self.score(view.missing(records, depth))
        view.p_yes.update(found)
        with (self.out / "p_yes_new.jsonl").open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items())
        return True


@unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")
class FlowTests(unittest.TestCase):
    """rerank, compare, lock and the PinPoint loop on a small random world."""

    def setUp(self) -> None:
        import wemm_lora_eval
        from wemm_lora_plan import settings

        self.module = wemm_lora_eval
        rng = np.random.default_rng(3)
        self.ids = [f"p{n}" for n in range(400)]
        self.gallery = unit(rng.normal(size=(400, 24)))
        self.photos = dict(zip(self.ids, self.gallery, strict=True))
        names = [f"q{n}" for n in range(24)]
        self.truth = dict(zip(names, unit(rng.normal(size=(24, 24))), strict=True))
        self.queries = unit(torch.stack([self.truth[n] for n in names]).numpy() + 0.28 * rng.normal(size=(24, 24))).numpy()
        self.better = unit(torch.stack([self.truth[n] for n in names]).numpy() + 0.1 * rng.normal(size=(24, 24))).numpy()
        self.data = SimpleNamespace(queries=[SimpleNamespace(query_id=n, reference_ids=[f"p{k}"], reference_paths=[f"p{k}.jpg"], modification_text="red",
                                                             is_multi_image=False) for k, n in enumerate(names)],
                                    corpus=[SimpleNamespace(image_id=i, image_path=f"{i}.jpg") for i in self.ids], qrels={})
        for k, n in enumerate(names):
            order = [i for i in (self.gallery @ self.truth[n]).argsort(descending=True).tolist() if i != k][:6]
            self.data.qrels[n] = RelevanceJudgment(query_id=n, positive_ids={self.ids[i] for i in order})
        self.stored = {n: record(n, [f"p{k}"]) for k, n in enumerate(names)}
        self.cfg = settings() | {"depth": 20, "first": 10, "bootstrap": 200}
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "vectors").mkdir()
        np.save(self.root / "vectors/gallery.npy", self.gallery.numpy())
        np.save(self.root / "vectors/references.npy", self.gallery[:24].numpy())
        np.save(self.root / "vectors/queries.npy", self.queries)
        (self.root / "queries_val.json").write_text(json.dumps([{"query_id": n, "source": "CIRR" if k % 2 else "MERIT"} for k, n in enumerate(names)]))
        self.data.root_dir = str(self.root)
        self.rerankers: list[FakeReranker] = []

    def open_reranker(self, folders: object, scratch: Path, out: Path) -> FakeReranker:
        self.rerankers.append(FakeReranker(self.truth, self.photos, out))
        return self.rerankers[-1]

    def patched(self) -> list:
        m = self.module
        real = m.open_view
        return [patch.object(m, "settings", lambda: self.cfg), patch.object(m, "open_val", lambda *a: (self.data, self.stored)),
                patch.object(m, "open_view", lambda d, s, f: real(d, s, f, "cpu")), patch.object(m, "open_reranker", self.open_reranker),
                patch.object(m, "lora_queries", lambda *a: {"epoch_1@1": self.queries, "final@1": self.better}), patch("sys.stdout", io.StringIO())]

    def test_validation_decision_and_final_run(self) -> None:
        m, out, trained = self.module, self.root / "out", self.root / "lora"
        out.mkdir()
        trained.mkdir()
        (trained / "summary.json").write_text(json.dumps({"status": "complete", "adapters": {"epoch_1": "a", "final": "b"}}))
        patches = self.patched()
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        m.rerank({}, Path(), "", self.root, out, float("inf"))
        m.compare({}, Path(), "", trained, self.root, out, float("inf"))
        m.lock(trained, out)
        scored = {name: json.loads((out / f"val_{name}.json").read_text(encoding="utf-8")) for name in ("base", "update", "lora", "lora_update")}
        self.assertGreater(scored["update"]["recall_of_scored"]["all"], scored["base"]["recall_of_scored"]["all"])
        self.assertEqual(json.loads((out / "lora_choice.json").read_text(encoding="utf-8"))["chosen"], "final@1")
        locked = json.loads((out / "lock.json").read_text(encoding="utf-8"))
        self.assertTrue(locked["locked"])
        self.assertEqual(locked["measured"], ["base", "update", "lora", "lora_update"])
        self.assertLessEqual(locked["parameters"], 4_000_000_000)
        # Every setting gives V10 the same number of photos per query, and the reference photo is never one of them.
        for name in scored:
            ranking = json.loads((out / f"ranking_{name}.json").read_text(encoding="utf-8"))
            self.assertTrue(all(len(v) == len(set(v)) == 20 for v in ranking.values()))
            self.assertFalse(any(f"p{k}" in ranking[f"q{k}"] for k in range(24)))

        # The final run must rank exactly as validation did for the same setting and photos.
        records = [record(f"q{k}", [f"p{k}"]) for k in range(24)]
        view = m.Gallery(self.ids, [f"{i}.jpg" for i in self.ids], self.gallery, {f"p{k}.jpg": self.gallery[k] for k in range(24)}, records)
        from embed_lora import Validation

        found = Validation.search(view, self.queries, 20)
        update = json.loads((out / "update.json").read_text(encoding="utf-8"))
        stream, log = io.StringIO(), io.StringIO()
        done, new = m.run_queries(view, found, torch.as_tensor(self.queries), "update", update, FakeReranker(self.truth, self.photos, out),
                                  self.cfg, stream, log, float("inf"))
        self.assertEqual(len(log.getvalue().splitlines()), new)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual((done, new, len(rows)), (24, 24 * 20, 24))
        expected = json.loads((out / "ranking_update.json").read_text(encoding="utf-8"))
        self.assertEqual({r["query_id"]: r["ranking"] for r in rows}, expected)

    def test_v2c_lets_v10_score_both_strengths_and_reuses_stored_scores(self) -> None:
        m, out, trained = self.module, self.root / "out", self.root / "lora"
        (out / "scores_known").mkdir(parents=True)
        trained.mkdir()
        (trained / "summary.json").write_text(json.dumps({"variant": "v2c", "status": "complete", "adapters": {"final": "b"}}))
        for p in self.patched():
            p.start()
            self.addCleanup(p.stop)
        with patch.object(m, "lora_queries", lambda *a: {"epoch_1@1": self.better, "final@0.5": self.better, "final@1": self.queries}):
            (self.root / "first").mkdir()
            m.rerank({}, Path(), "", self.root, self.root / "first", float("inf"))
            stored = (self.root / "first/scores/p_yes_new.jsonl").read_text(encoding="utf-8")
            (out / "scores_known/p_yes_new.jsonl").write_text(stored, encoding="utf-8")
            m.rerank({}, Path(), "", self.root, out, float("inf"))
            self.assertEqual((out / "scores/p_yes_new.jsonl").read_text(encoding="utf-8"), "")   # nothing is scored twice
            self.assertEqual(*[(d / "val_base.json").read_text(encoding="utf-8") for d in (self.root / "first", out)])
            m.compare({}, Path(), "", trained, self.root, out, float("inf"))
        choice = json.loads((out / "lora_choice.json").read_text(encoding="utf-8"))
        self.assertEqual(set(choice["after_v10"]), {"final@0.5", "final@1"})
        overall = {k: v["all"]["Overall_Score"] for k, v in choice["after_v10"].items()}
        self.assertEqual(choice["chosen"], max(overall, key=overall.get))
        self.assertTrue((out / "strength_0.5.npy").is_file() and (out / "strength_1.npy").is_file())
        # Stored scores of another model are refused.
        rows = [json.loads(line) for line in stored.splitlines()]
        (out / "scores_known/p_yes_new.jsonl").write_text("".join(json.dumps([q, i, 1 - p]) + "\n" for q, i, p in rows), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "stored validation scores"):
            m.rerank({}, Path(), "", self.root, out, float("inf"))

    def test_v2d_picks_the_keep_weight_first_and_the_strength_after(self) -> None:
        m, trained = self.module, self.root / "lora"
        trained.mkdir()
        (trained / "summary.json").write_text(json.dumps({"variant": "v2d", "status": "complete", "adapters": {"keep_1": "a", "keep_4": "b"}}))
        for p in self.patched():
            p.start()
            self.addCleanup(p.stop)
        exact = torch.stack([self.truth[f"q{n}"] for n in range(24)]).numpy()
        # The weight is picked at strength 0.5. Only a clear gain moves its strength, and strength 1 of the other weight is never scored.
        for case, vectors, expected in (("same", (self.queries, self.better, self.better), "keep_4@0.5"),
                                        ("better", (self.queries, self.better, exact), "keep_4@1")):
            out = self.root / case
            out.mkdir()
            found = dict(zip(("keep_1@0.5", "keep_4@0.5", "keep_4@1"), vectors)) | {"keep_1@1": exact}
            with self.subTest(case), patch.object(m, "lora_queries", lambda *a, f=found: f):
                m.rerank({}, Path(), "", self.root, out, float("inf"))
                m.compare({}, Path(), "", trained, self.root, out, float("inf"))
                choice = json.loads((out / "lora_choice.json").read_text(encoding="utf-8"))
                self.assertEqual(set(choice["after_v10"]), {"keep_1@0.5", "keep_4@0.5", "keep_4@1"})
                self.assertEqual(choice["chosen"].split("@")[0], "keep_4")
                self.assertEqual(choice["chosen"] == "keep_4@1", choice["strength_test"]["low"] > 0)
                if case == "same":
                    self.assertEqual(choice["chosen"], expected)
                self.assertTrue((out / "strength_keep_1@0.5.npy").is_file())

    def test_every_measured_setting_ranks_the_sample_and_only_the_locked_one_ranks_all(self) -> None:
        m, out, scratch = self.module, self.root / "report", self.root / "scratch"
        out.mkdir()
        rows = [dict(query_id=f"q{k}", reference_ids=[f"p{k}"], modification_text="red") for k in range(24)]
        order = (torch.as_tensor(self.queries) @ self.gallery.T)
        order[torch.arange(24), torch.arange(24)] = -9
        top = order.topk(20).indices.numpy()
        lists = self.root / "lists.bin"
        with lists.open("wb") as stream:
            np.savez_compressed(stream, gallery_ids=np.array(self.ids), query_ids=np.array([r["query_id"] for r in rows]), candidates=top.astype(np.int32),
                                p_yes=np.array([[float(torch.sigmoid(12 * (self.truth[f"q{q}"] @ self.gallery[i]) - 6)) for i in line] for q, line in enumerate(top)], dtype=np.float32),
                                sample_ids=np.array([f"q{k}" for k in range(5)]))
        update = {"option": self.cfg["update"]["options"][0], "cosine": "original"}
        (out / "lock.json").write_text(json.dumps(dict(locked=True, chosen="lora_update", measured=["base", "update", "lora", "lora_update"],
                                                       update=update, adapter="final@1")))
        fake = SimpleNamespace(encode_images=lambda paths, batch: np.stack([self.photos[Path(p).stem].numpy() for p in paths]),
                               encode_queries=lambda asked, batch: self.queries)
        with (patch.object(m, "settings", lambda: self.cfg), patch.object(m, "release_queries", lambda path: rows), patch("embed_lora_pinpoint.unpack"),
              patch("wemm_lora_train.load_wemm", lambda folder: (fake, {})), patch.object(m, "open_reranker", self.open_reranker),
              patch.object(m, "lora_queries", lambda *a: {"final@1": self.better}), patch.object(torch, "as_tensor", cpu(torch.as_tensor)),
              patch("sys.stdout", io.StringIO())):
            m.pinpoint({"mirror": self.root, "wemm": self.root}, lists, m.sha(lists), self.root, scratch, out, float("inf"))
        folder = out / "pinpoint_DO_NOT_SUBMIT"
        report = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual({k: (v["complete"], v["queries"]) for k, v in report["runs"].items()},
                         {**{f"sample1000_{n}": (True, 5) for n in ("base", "update", "lora", "lora_update")}, "full_lora_update": (True, 24)})
        self.assertEqual(report["runs"]["sample1000_base"]["new_pairs"], 0)   # every score of the original lists is stored
        with (patch.object(m, "settings", lambda: self.cfg), patch.object(m, "release_queries", lambda path: rows), patch("embed_lora_pinpoint.unpack"),
              patch("wemm_lora_train.load_wemm", lambda folder: (fake, {})), patch.object(m, "open_reranker", self.open_reranker),
              patch.object(m, "lora_queries", lambda *a: {"final@1": self.better[:len(a[4])]}), patch.object(torch, "as_tensor", cpu(torch.as_tensor)),
              patch("sys.stdout", io.StringIO())):
            small = self.root / "small"
            small.mkdir()
            fake.encode_queries = lambda asked, batch: self.queries[:len(asked)]   # only the sample is encoded
            (small / "lock.json").write_bytes((out / "lock.json").read_bytes())
            m.pinpoint({"mirror": self.root, "wemm": self.root}, lists, m.sha(lists), self.root, scratch, small, float("inf"), True)
        runs = json.loads((small / "pinpoint_DO_NOT_SUBMIT/run.json").read_text(encoding="utf-8"))["runs"]
        self.assertEqual(set(runs), {f"sample1000_{n}" for n in ("base", "update", "lora", "lora_update")})   # no full run
        store = small / "pinpoint_vectors_EVAL_ONLY"
        self.assertEqual((np.load(store / "gallery.npy").shape[0], np.load(store / "queries.npy").shape[0]), (len(self.ids), 5))
        self.assertTrue((store / ".cs419_eval_only").is_file())

        # Another strength is a report: same sample, the lock untouched, stored scores used again.
        known = small / "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl"
        other = self.root / "other"
        other.mkdir()
        (other / "lock.json").write_bytes((out / "lock.json").read_bytes())
        (other / "lora_choice.json").write_text(json.dumps({"after_v10": {"final@0.5": {}, "final@1": {}}}))
        with (patch.object(m, "settings", lambda: self.cfg), patch.object(m, "release_queries", lambda path: rows), patch("embed_lora_pinpoint.unpack"),
              patch("wemm_lora_train.load_wemm", lambda folder: (fake, {})), patch.object(m, "open_reranker", self.open_reranker),
              patch.object(m, "lora_queries", lambda *a: {f"{a[2]}@{a[3][0]:g}": self.better[:len(a[4])]}),
              patch.object(torch, "as_tensor", cpu(torch.as_tensor)), patch("sys.stdout", io.StringIO())):
            call = lambda name, digest: m.pinpoint({"mirror": self.root, "wemm": self.root}, lists, m.sha(lists), self.root, scratch, other,
                                                   float("inf"), True, name, (known, digest))
            with self.assertRaisesRegex(ValueError, "measured on validation"):
                call("final@0.7", m.sha(known))
            with self.assertRaisesRegex(ValueError, "Changed V10 scores"):
                call("final@0.5", "0")
            call("final@0.5", m.sha(known))
        done = json.loads((other / "pinpoint_DO_NOT_SUBMIT/run.json").read_text(encoding="utf-8"))
        self.assertEqual({k: (v["complete"], v["new_pairs"]) for k, v in done["runs"].items()}, {"sample1000_lora": (True, 0), "sample1000_base": (True, 0)})
        self.assertEqual((done["reported_adapter"], done["locked"]["adapter"]), ("final@0.5", "final@1"))
        first = (folder / "sample1000_lora_update.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(first, (folder / "full_lora_update.jsonl").read_text(encoding="utf-8").splitlines()[:5])

    def layout_world(self) -> tuple[Path, Path, SimpleNamespace]:
        """Six queries get a second photo. The fake WeMM answers best when both the instruction and the labels are new."""
        out, trained = self.root / "layouts", self.root / "lora"
        out.mkdir()
        trained.mkdir()
        (trained / "summary.json").write_text(json.dumps({"adapters": {"final": "digest"}}))
        (out / "lora_choice.json").write_text(json.dumps({"chosen": "final@0.5"}))
        (out / "lock.json").write_text("{}")
        np.save(out / "val_queries_lora.npy", self.queries.astype(np.float16))
        for q in self.data.queries[:6]:
            q.reference_ids, q.reference_paths = q.reference_ids * 2, q.reference_paths * 2
            self.stored[q.query_id] = record(q.query_id, q.reference_ids)

        def encode(chats: list, batch: int) -> np.ndarray:
            rows = []
            for chat in chats:
                texts = [c["text"] for c in chat[0]["content"] if c["type"] == "text"]
                k = int(next(c["image"] for c in chat[0]["content"] if c["type"] == "image")[1:-4])
                rows.append(self.better[k] if texts[0] == "[REF1]: " and "Given two" in texts[-1] else self.queries[k])
            return np.array(rows, dtype=np.float32)

        fake = SimpleNamespace(instruction="Find it:", torch_module=None, _encode=encode, _messages=lambda paths, text, instruction: [
            {"role": "user", "content": [*({"type": "image", "image": p} for p in paths), {"type": "text", "text": f"{instruction} {text}"}]}])
        return out, trained, fake

    def test_layouts_are_reported_for_both_models_and_leave_the_lock_alone(self) -> None:
        m = self.module
        out, trained, fake = self.layout_world()
        loaded = []
        patches = [*self.patched(), patch("wemm_lora_train.load_wemm", lambda folder: (fake, {})), patch("wemm_lora_train.attach", lambda *a: ("model", [])),
                   patch("embed_lora.load_adapter", lambda *a: loaded.append(a[1:])), patch("embed_lora.set_strength", lambda *a: loaded.append(a[1]))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        m.wording({"wemm": self.root}, Path(), "", trained, self.root, out)
        report = json.loads((out / "wording.json").read_text(encoding="utf-8"))
        self.assertEqual((report["queries"], list(report["models"])), (6, ["base", "lora"]))
        self.assertEqual(loaded, [(trained / "final", "digest"), 0.5])
        layouts = report["models"]["base"]["layouts"]
        self.assertEqual(list(layouts), ["A", "B", "C", "D"])
        self.assertEqual(layouts["B"]["gain_over_A"]["gain"], 0.0)
        self.assertGreater(layouts["D"]["gain_over_A"]["gain"], 0.0)
        self.assertGreaterEqual(layouts["D"]["Recall@20"], layouts["A"]["Recall@20"])
        self.assertEqual((out / "lock.json").read_text(), "{}")
        self.assertFalse((out / "points").exists())   # nothing that the lock could read

    def test_layout_check_stops_on_other_vectors(self) -> None:
        out, trained, fake = self.layout_world()
        encode = fake._encode
        fake._encode = lambda chats, batch: -encode(chats, batch)
        with (patch.object(self.module, "open_val", lambda *a: (self.data, self.stored)), patch("wemm_lora_train.load_wemm", lambda folder: (fake, {})),
              patch.object(self.module, "open_view", (lambda real: lambda d, s, f: real(d, s, f, "cpu"))(self.module.open_view)),
              self.assertRaisesRegex(RuntimeError, "does not reproduce")):
            self.module.wording({"wemm": self.root}, Path(), "", trained, self.root, out)

    def test_layouts_change_only_what_they_name(self) -> None:
        from wemm_lora_plan import layout_chat, settings, use_layout
        from wemm_trial import WeMMBackbone

        backbone = SimpleNamespace(min_pixels=1, max_pixels=2, instruction="Old:")
        backbone._messages = lambda *a: WeMMBackbone._messages(backbone, *a)
        text = settings()["wording_test"]["instruction"]

        def shown(layout: str) -> list[str]:
            chat, = layout_chat(backbone._messages, ["a.jpg", "b.jpg"], "[REF1] in red", backbone.instruction, layout, text)
            return [c.get("text") or Path(c["image"]).name for c in chat["content"]]

        new = text.replace("{count}", "two") + " [REF1] in red"
        labels = ["[REF1]: ", "a.jpg", "\n", "[REF2]: ", "b.jpg", "\n"]
        self.assertEqual(shown("A"), ["a.jpg", "b.jpg", "Old: [REF1] in red"])
        self.assertEqual(shown("B"), ["a.jpg", "b.jpg", new])
        self.assertEqual(shown("C"), [*labels, "Old: [REF1] in red"])
        self.assertEqual(shown("D"), [*labels, new])
        # Training and search go through _messages, so one call moves both. One photo never changes.
        one = backbone._messages(["a.jpg"], "in red", "Old:")
        use_layout(backbone, "D", text)
        chat, = backbone._messages(["a.jpg", "b.jpg"], "[REF1] in red", "Old:")
        self.assertEqual([c.get("text") or Path(c["image"]).name for c in chat["content"]], [*labels, new])
        self.assertEqual(backbone._messages(["a.jpg"], "in red", "Old:"), one)

    def test_nothing_is_locked_without_a_base_score_and_pinpoint_stays_closed(self) -> None:
        m, out = self.module, self.root / "empty"
        out.mkdir()
        with patch("sys.stdout", io.StringIO()):
            m.lock(self.root, out)
            m.pinpoint({}, Path("missing"), "", self.root, self.root, out, 0.0)
        self.assertEqual(list(out.iterdir()), [])

    def test_release_queries_never_read_the_label_columns(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.root / "release.parquet"
        one = "0" * 32
        pq.write_table(pa.table({"query_id": ["a", "a"], "query_image_signature": [one, one], "query_image_signature2": ["None", "1" * 32],
                                 "instruction": ["x", "y"], "positive_candidates": [["secret"], ["secret"]]}), path)
        rows = self.module.release_queries(path)
        self.assertEqual([r["query_id"] for r in rows], ["a", "a_p1"])
        self.assertEqual([len(r["reference_ids"]) for r in rows], [1, 2])
        self.assertNotIn("secret", json.dumps(rows))


@unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")
class NotebookTests(unittest.TestCase):
    def test_v2b_requires_successful_training_before_lock(self) -> None:
        import build_wemm_lora as b

        run = b.runner("v2b")
        compile(run, "v2b", "exec")
        self.assertIn("VARIANT = 'v2b'", run)
        self.assertIn("variant=VARIANT", run)
        self.assertIn('trained_ok and reranked', run)
        self.assertIn('compared or VARIANT == "v1"', run)

    def test_v2c_reads_its_own_pack_and_copies_known_scores_first(self) -> None:
        import build_wemm_lora as b
        from lora_v11_plan import settings as pack_settings
        from wemm_lora_v2b import VARIANTS, settings

        run = b.runner("v2c")
        compile(run, "v2c", "exec")
        self.assertLess(run.index('PLACES["scores"]'), run.index('evaluate("precheck"'))
        self.assertNotIn('PLACES["scores"]', b.runner("v2b"))
        self.assertEqual((settings("v2c")["layout"], VARIANTS["v2c"]), ("D", "v11c"))
        self.assertEqual(settings("v2c")["expected"]["epoch"]["queries"], sum(pack_settings(VARIANTS["v2c"])["queries"]["expected"].values()))
        for wrong in (("v1", True), ("v2c", False)):
            with self.assertRaises(ValueError):
                b.build(*wrong)

    def test_v2d_keeps_the_loss_of_v2c_and_ranks_only_the_sample(self) -> None:
        import build_wemm_lora as b
        from wemm_lora_v2b import VARIANTS, settings

        old, new = settings("v2c"), settings("v2d")
        self.assertEqual(set(old), {"loss", "layout", "validation_queries", "schedule", "expected"})
        self.assertEqual({k: new[k] for k in old}, old)
        self.assertEqual((new["epochs"], new["keep"]), (1, {"weights": [1.0, 4.0], "queries": 4000, "source": "CIRR"}))
        self.assertEqual((VARIANTS["v2d"], new["strength"]["default"]), (VARIANTS["v2c"], 0.5))
        run = b.runner("v2d")
        compile(run, "v2d", "exec")
        self.assertIn('("lists",), sample_only=True)', run)
        self.assertIn('"wemm", "keep")}', run)
        self.assertIn('keep_sha256=FILES["keep"][1]', run)
        self.assertNotIn("keep", b.runner("v2c").split("STARTED, json")[0].split("places =")[1])
        self.assertLess(run.index('PLACES["scores"]'), run.index('evaluate("precheck"'))
        with self.assertRaises(ValueError):
            b.build("v2d", False)

    def test_pinpoint_notebook_trains_nothing_and_ranks_only_the_sample(self) -> None:
        import build_wemm_lora as b

        run = b.runner("v2c", b.PINPOINT)
        compile(run, "pinpoint", "exec")
        for absent in ("TRAIN_CODE", 'evaluate("compare"', 'PLACES["scores"]'):
            self.assertNotIn(absent, run)
        self.assertLess(run.index('evaluate("lock"'), run.index('evaluate("pinpoint"'))
        self.assertIn("sample_only=True", run)
        self.assertNotIn("sample_only", b.runner("v2c"))
        report = b.runner("v2c", b.REPORT)
        compile(report, "report", "exec")
        self.assertIn('sample_only=True, adapter=ADAPTER, known=(PLACES["known"], KNOWN_SHA)', report)

    def test_v2c_cannot_lock_base_when_comparison_times_out(self) -> None:
        from wemm_lora_eval import lock

        with TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "points").mkdir()
            np.save(out / "points/base.npy", np.ones((1403, 2)))
            (out / "val_base.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete validation"):
                lock(out / "lora", out, "v2c")
            self.assertFalse((out / "lock.json").exists())

    def test_lock_reads_the_shared_v2_config_without_v2b(self) -> None:
        """The first V2-C run stopped here: its notebook does not hold the V2-B file."""
        import shutil

        import wemm_lora_v2b as v
        from wemm_lora_eval import lock

        for variant in ("v2c", "v2d"):
            with self.subTest(variant), TemporaryDirectory() as folder:
                out, configs = Path(folder) / "out", Path(folder) / "configs"
                (out / "points").mkdir(parents=True)
                configs.mkdir()
                shutil.copy(v.CONFIGS / "wemm_lora_v2d.yaml", configs)
                np.save(out / "points/base.npy", np.ones((1403, 2)))
                with patch.object(v, "CONFIGS", configs), self.assertRaisesRegex(ValueError, "Incomplete validation"):
                    lock(out / "lora", out, variant)

    def test_cells_compile_and_training_sees_no_evaluation_input(self) -> None:
        import build_wemm_lora as b

        run = b.runner()
        for code in (run, b.LOCATE):
            compile(code, "cell", "exec")
        places = next(line for line in run.splitlines() if line.strip().startswith("places ="))
        for name in ("coco", "mirror", "eval_pack", "lists", "v10"):
            self.assertNotIn(name, places)
        self.assertLess(run.index('evaluate("lock"'), run.index('evaluate("wording"'))
        self.assertLess(run.index('evaluate("wording"'), run.index("shutil.rmtree(SCRATCH"))   # it reads the stored photos
        self.assertLess(run.index('evaluate("lock"'), run.index('evaluate("pinpoint"'))
        self.assertIn('FOUND["v10"]', b.LOCATE)
        self.assertIn(b.LISTS, b.LOCATE)

    def test_bao_inputs_are_verified_unpacked_and_complete(self) -> None:
        import hashlib
        from zipfile import ZipFile

        import build_wemm_lora as b

        def digest(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with TemporaryDirectory() as folder:
            root, work = Path(folder) / "input", Path(folder) / "work"
            places = {key: root / f"set_{key}" / name for key, (name, _) in b.BAO_FILES.items()}
            places |= {"manifest": root / "qwen/shared_qwen_inputs/manifest.json", "v10": root / "set_eval/adapter_model.safetensors",
                       "mirror": root / "gallery/images/images_0.zip"}
            for key, path in places.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(key.encode())
            for key, member in (("photos", "CIRR/dev/a.png"), ("model", "wemm_inputs/summary.json")):
                with ZipFile(places[key], "w") as archive:
                    archive.writestr(member, "x")
            files = {key: (name, digest(places[key])) for key, (name, _) in b.BAO_FILES.items()}
            scope = {"INPUT": root, "WORK": work, "FILES": files, "NEEDED": b.NEEDED, "STARTED": 0.0, "digest": digest,
                     "os": os, "Path": Path, "time": __import__("time")}
            with patch("builtins.print"):
                exec(b.BAO_LOCATE, scope)
            self.assertEqual(set(scope["PLACES"]), set(b.NEEDED))
            self.assertTrue((Path(scope["PLACES"]["base"]) / "CIRR/dev/a.png").is_file())
            self.assertTrue((Path(scope["PLACES"]["wemm"]) / "summary.json").is_file())
            self.assertEqual(Path(scope["PLACES"]["mirror"]), root / "gallery")
            self.assertEqual(scope["FOUND"]["manifest"], [places["manifest"]])
            places["coco"].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed input: v2b_coco.bin"):
                exec(b.BAO_LOCATE, scope)

    def test_limits_fit_one_session(self) -> None:
        from wemm_lora_plan import settings

        cfg = settings()
        order = [cfg["kill_minutes"][k] for k in ("precheck", "encode", "rerank", "train", "compare", "lock", "wording", "pinpoint")]
        self.assertEqual(order, sorted(order))
        self.assertLess(order[-1], 540)
        self.assertLess(cfg["train_minutes"], cfg["kill_minutes"]["train"])
        from wemm_lora_plan import total_parameters

        self.assertEqual((total_parameters("update", cfg), total_parameters("lora", cfg)), (3_956_665_152, 3_987_925_824))
        with self.assertRaises(ValueError):
            total_parameters("lora", {"lora": {"parameters": 50_000_000}})


if __name__ == "__main__":
    unittest.main()
