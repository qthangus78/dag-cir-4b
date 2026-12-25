"""Query-side embedder LoRA: query choice, labels, loss, selection and a tiny real training run on CPU."""

from __future__ import annotations

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

if not all(map(find_spec, ("torch", "peft", "transformers"))):
    raise unittest.SkipTest("PyTorch, PEFT and Transformers are required")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

import embed_lora as run
import embed_lora_image as photo_run
import embed_lora_image_pinpoint as photo_pinpoint
import embed_lora_pinpoint as pinpoint
import embed_lora_plan as plan
from src.data.schemas import PinPointTrainingViolationError, QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import evaluate_predictions

CFG = run.settings()


def row(**changes: object) -> dict:
    base = {"query_id": "q", "source": "CIRR", "reference_ids": ["r"], "modification_text": "red", "positive_ids": ["a"],
            "hard_negative_ids": ["b"], "hard_negative_weights": [0.5], "ignore_ids": ["c"], "target_copy_ids": ["d"],
            "teacher_ids": ["a", "b", "e"], "teacher_scores": [0.4, 0.6, 0.01], "base_rank": 80, "text_only_rank": 50}
    return base | changes


PLACE = {i: n for n, i in enumerate("abcdefgh")}


def sample(**changes: object) -> plan.Sample:
    return plan.make_sample(row(**changes), np.array([1, 5, -1]), PLACE, {"r": "r.jpg"}, CFG["queries"])


class PlanTest(unittest.TestCase):
    def test_cirr_share_prefers_hard_targets_and_skips_text_shortcuts(self) -> None:
        rows = [row(query_id=f"m{n}", source="MERIT") for n in range(70)]
        rows += [row(query_id=f"easy{n}", base_rank=3) for n in range(60)] + [row(query_id=f"hard{n}") for n in range(10)]
        rows += [row(query_id=f"text{n}", text_only_rank=2) for n in range(50)]
        chosen = [rows[n]["query_id"] for n in plan.pick_queries(rows, CFG["queries"])]
        self.assertEqual(len(chosen), 100)
        self.assertEqual(sum(i.startswith("hard") for i in chosen), 10)
        self.assertFalse(any(i.startswith("text") for i in chosen))

    def test_markers_become_words_in_most_sentences(self) -> None:
        text = "[REF1]'s color with the sole of [REF2]"
        seen = {plan.natural_text(text, f"q{n}", 1, 0.3) for n in range(200)}
        self.assertIn(text, seen)
        self.assertIn("The first image's color with the sole of the second image", seen)
        self.assertIn("Photo 1's color with the sole of photo 2", seen)
        kept = sum(plan.natural_text(text, f"q{n}", 1, 0.3) == text for n in range(2000)) / 2000
        self.assertAlmostEqual(kept, 0.3, delta=0.05)
        self.assertEqual(plan.natural_text("a red dress", "q", 1, 0.0), "a red dress")

    def test_sample_hides_unclear_photos_and_keeps_the_target_on_top(self) -> None:
        s = sample()
        self.assertEqual(s.hidden.tolist(), [0, 2, 3, 5])   # target, ignored, copy, unscored close photo. Not the hard negative.
        self.assertEqual(s.hard.tolist(), [1])
        self.assertEqual(s.weight, CFG["queries"]["outside_weight"])
        self.assertAlmostEqual(s.teacher[0].item(), s.teacher[1].item())
        self.assertLess(s.teacher[2].item(), s.teacher[0].item())
        with self.assertRaises(ValueError):
            sample(hard_negative_ids=["a"])

    def test_loss_ignores_hidden_photos_and_weights_disputed_ones(self) -> None:
        cosine = torch.tensor([[0.5, 0.4, 0.9, 0.9, 0.1, 0.9, 0.2, 0.1]], requires_grad=True)
        nce = plan.losses(cosine, [sample()], CFG["loss"])[0, 1]
        t = CFG["loss"]["nce_temperature"]
        parts = torch.tensor([0.4 / t + np.log(0.5), 0.1 / t, 0.2 / t, 0.1 / t], dtype=torch.float32)
        self.assertAlmostEqual(nce.item(), F.softplus(torch.logsumexp(parts, 0) - 0.5 / t).item(), places=4)
        nce.backward()
        self.assertEqual(cosine.grad[0, [2, 3, 5]].abs().sum().item(), 0)
        self.assertLess(cosine.grad[0, 0].item(), 0)
        self.assertGreater(cosine.grad[0, 1].item(), 0)

    def test_list_loss_is_zero_only_when_the_student_agrees(self) -> None:
        s, cfg = sample(), CFG["loss"]
        cosine = torch.zeros(1, 8)
        cosine[0, s.listed] = s.teacher * cfg["kl_temperature"] / cfg["teacher_temperature"]
        self.assertAlmostEqual(plan.losses(cosine, [s], cfg)[0, 0].item(), 0, places=5)
        self.assertGreater(plan.losses(-cosine, [s], cfg)[0, 0].item(), 0.1)

    def test_learning_rate_warms_up_and_decays(self) -> None:
        rates = [plan.rate(n, 100, 0.1) for n in range(100)]
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(max(rates), 1.0)
        self.assertLess(rates[-1], 0.01)

    def test_overall_matches_the_official_metric(self) -> None:
        rng = np.random.default_rng(0)
        names = [f"i{n}" for n in range(80)]
        labels = {f"q{n}": set(rng.choice(names, rng.integers(1, 9), replace=False)) for n in range(40)}
        rankings = {q: list(rng.permutation(names)[:50]) for q in labels}
        official = evaluate_predictions([QueryPrediction(q, r) for q, r in rankings.items()],
                                        {q: RelevanceJudgment(q, p) for q, p in labels.items()}, precision=6)
        values = np.array([plan.points(rankings[q], labels[q]) for q in labels])
        self.assertAlmostEqual(float(plan.overall(values)), official["Overall_Score"], places=5)
        same = plan.paired_gain(values, values, 50, 0)
        self.assertEqual((same["gain"], same["low"], same["high"]), (0, 0, 0))

    def test_dependent_queries_widen_the_interval(self) -> None:
        old = np.zeros((40, 2))
        new = old.copy()
        new[:20] = 1.0
        single, grouped = (plan.paired_gain(new, old, 500, 1, groups) for groups in (None, [n // 10 for n in range(40)]))
        self.assertEqual(single["gain"], grouped["gain"])
        self.assertGreater(grouped["high"] - grouped["low"], single["high"] - single["low"])

    def test_a_gain_that_only_comes_from_cirr_is_refused(self) -> None:
        def report(everything: float, outside: float) -> dict:
            return {g: {"Recall@50": v, "Overall_Score": v} for g, v in (("all", everything), ("non_CIRR", outside))}

        base = report(0.80, 0.80)
        pool = {"cirr_only": report(0.90, 0.79), "good": report(0.82, 0.81), "better": report(0.84, 0.82)}
        self.assertEqual(plan.choose_finalists(base, pool, 2), ["better", "good"])
        self.assertEqual(plan.choose_finalists(base, {"cirr_only": pool["cirr_only"]}, 2), [])
        final = {"base@50": base, "base@100": report(0.83, 0.83), "x@50": report(0.90, 0.79), "x@100": report(0.84, 0.84)}
        self.assertEqual(plan.verdict(final), {"accepted": ["x@100"], "best": "x@100"})
        self.assertEqual(plan.verdict({"base@50": base, "base@100": report(0.83, 0.83)})["best"], "base@100")


def tiny_embedder() -> torch.nn.Module:
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    config = Qwen3VLConfig(
        text_config={"vocab_size": 400, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 4, "num_attention_heads": 2,
                     "num_key_value_heads": 2, "head_dim": 16, "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2]}},
        vision_config={"depth": 3, "hidden_size": 32, "intermediate_size": 48, "num_heads": 2, "out_hidden_size": 32,
                       "patch_size": 16, "deepstack_visual_indexes": [0, 1, 2], "num_position_embeddings": 16},
        image_token_id=390, video_token_id=391, vision_start_token_id=392, vision_end_token_id=393)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3VLModel(config).eval()


class TinyCase(unittest.TestCase):
    """The real Qwen3-VL code with random weights: image tokens, LoRA, gradient accumulation and strength."""

    def setUp(self) -> None:
        self.embedder = tiny_embedder()
        self.cfg = {**CFG, "rank": 4, "alpha": 8, "batch": 4, "micro": 2, "epochs": 2, "lr": 0.01, "loader_workers": 1, "log_steps": 1000}
        self.cfg["parameters"] = sum(4 * (m.in_features + m.out_features) for n, m in self.embedder.named_modules()
                                     if n.startswith("language_model.layers.") and isinstance(m, torch.nn.Linear))
        self.model, self.weights = run.attach(self.embedder, self.cfg)
        self.backbone = SimpleNamespace(torch_module=self.embedder, device="cpu")
        pixels = torch.randn(8, 4 * 4, 3 * 2 * 16 * 16)

        class Batches:
            def __init__(self, *_: object) -> None:
                pass

            def prepare(self, samples: list, texts: list) -> object:
                from transformers import BatchFeature

                rows = [[392, *[390] * 4, 393, *range(10, 11 + int(s.query_id))] for s in samples]
                width = max(map(len, rows))
                ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
                return BatchFeature({
                    "input_ids": ids, "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
                    "mm_token_type_ids": (ids == 390).int(), "image_grid_thw": torch.tensor([[1, 4, 4]] * len(rows)),
                    "pixel_values": torch.cat([pixels[int(s.query_id)] for s in samples])})

            def submit(self, samples: list, texts: list) -> object:
                return SimpleNamespace(result=lambda: self.prepare(samples, texts))

        self.addCleanup(setattr, run, "QueryBatches", run.QueryBatches)
        run.QueryBatches = Batches
        self.samples = [sample(query_id=str(n), positive_ids=["abcdefgh"[n]], hard_negative_ids=[], hard_negative_weights=[], ignore_ids=[],
                               target_copy_ids=[], teacher_ids=["abcdefgh"[n], "abcdefgh"[n - 1]], teacher_scores=[0.8, 0.1]) for n in range(8)]
        for s in self.samples:
            s.hidden = s.positives
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.gallery = F.normalize(torch.randn(8, 32), dim=-1)

    def trainer(self, **changes: object) -> run.Trainer:
        return run.Trainer(self.backbone, self.model, self.weights, self.gallery, self.samples, {**self.cfg, **changes}, self.folder / "train.jsonl")

    def vectors(self) -> torch.Tensor:
        with torch.no_grad():
            return run.query_vectors(self.backbone, run.QueryBatches().prepare(self.samples, []))


class TinyTrainingTest(TinyCase):
    def test_training_learns_and_leaves_the_shared_parts_alone(self) -> None:
        with torch.inference_mode():   # the notebook encodes galleries before it trains
            before = run.query_vectors(self.backbone, run.QueryBatches().prepare(self.samples, [])).clone()
        frozen = {n: p.clone() for n, p in self.embedder.named_parameters() if not p.requires_grad}
        trainer = self.trainer(epochs=15)
        first = plan.losses(self.vectors() @ self.gallery.T, self.samples, self.cfg["loss"]).mean().item()
        with redirect_stdout(StringIO()):
            finished = [trainer.epoch(number, float("inf")) for number in range(1, 16)]
        self.assertTrue(all(finished))
        self.assertEqual(trainer.step, trainer.total)
        self.assertLess(plan.losses(self.vectors() @ self.gallery.T, self.samples, self.cfg["loss"]).mean().item(), 0.7 * first)
        for name, value in self.embedder.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(value, frozen[name]), name)
        trained = self.vectors()
        run.set_strength(self.model, 0.0, self.cfg)
        torch.testing.assert_close(self.vectors(), before.clone(), atol=1e-6, rtol=0)
        run.set_strength(self.model, 1.0, self.cfg)
        with self.model.disable_adapter():
            torch.testing.assert_close(self.vectors(), before.clone(), atol=1e-6, rtol=0)
        torch.testing.assert_close(self.vectors(), trained)

    def test_small_forwards_give_the_batch_gradient(self) -> None:
        texts, grads = ["x"] * 4, []
        with torch.no_grad():
            for name, p in self.embedder.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.01)
        for micro in (4, 1):
            trainer = self.trainer(micro=micro)
            trainer.optimizer.zero_grad()
            self.samples[1].weight = 1.0
            trainer.backward(self.samples[:4], texts)
            grads.append(torch.cat([w.grad.flatten() for w in self.weights]))
        torch.testing.assert_close(grads[0], grads[1], atol=1e-4, rtol=1e-2)

    def test_time_limit_stops_before_a_step(self) -> None:
        trainer = self.trainer()
        self.assertFalse(trainer.epoch(1, float("-inf")))
        self.assertEqual(trainer.step, 0)

    def test_saved_adapter_holds_its_strength(self) -> None:
        from peft import PeftModel

        with torch.no_grad():
            for name, p in self.embedder.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.05)
        run.set_strength(self.model, 0.5, self.cfg)
        expected = self.vectors()
        run.save_adapter(self.model, self.folder / "half", 0.5)
        fresh = tiny_embedder()
        PeftModel.from_pretrained(fresh, str(self.folder / "half")).eval()
        self.backbone.torch_module = fresh
        torch.testing.assert_close(self.vectors(), expected, atol=1e-5, rtol=0)

    def test_the_measured_adapter_is_the_locked_one(self) -> None:
        with torch.no_grad():
            for name, p in self.embedder.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.05)
        expected = self.vectors()
        digest = run.save_adapter(self.model, self.folder / "chosen")
        self.backbone.torch_module = tiny_embedder()
        model, _ = run.attach(self.backbone.torch_module, self.cfg)
        with self.assertRaises(ValueError):
            run.load_adapter(model, self.folder / "chosen", "0" * 64)
        run.load_adapter(model, self.folder / "chosen", digest)
        torch.testing.assert_close(self.vectors(), expected, atol=1e-6, rtol=0)


class ImageSideTest(TinyCase):
    """The second run: the same tiny model encodes photos, and the query vectors stay fixed."""

    def setUp(self) -> None:
        super().setUp()
        tiny = run.QueryBatches

        class Photos(tiny):
            def prepare(self, samples: list, texts: list) -> object:
                return super().prepare([SimpleNamespace(query_id=s.paths[0]) for s in samples], texts)

        self.addCleanup(setattr, run, "QueryBatches", tiny)
        run.QueryBatches = Photos
        self.photo_cfg = {**photo_run.settings(), **{k: self.cfg[k] for k in ("batch", "lr", "loader_workers", "log_steps")},
                          "epochs": 12, "photos": 3, "photos_per_query": 2}
        self.fixed = F.normalize(torch.randn(8, 32), dim=-1)

    def photo_trainer(self, **changes: object) -> photo_run.PhotoTrainer:
        cfg = {**self.photo_cfg, **changes}
        return photo_run.PhotoTrainer(self.backbone, self.weights, [str(n) for n in range(8)], self.samples,
                                      dict.fromkeys(range(1, 13), self.fixed), cfg, self.folder / "train.jsonl")

    def photo_vectors(self) -> torch.Tensor:
        with torch.no_grad():
            return run.query_vectors(self.backbone, run.QueryBatches().prepare([SimpleNamespace(paths=[str(n)]) for n in range(8)], []))

    def test_photos_learn_and_the_query_adapter_is_replaced(self) -> None:
        original = self.photo_vectors()
        with torch.no_grad():
            for name, p in self.embedder.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.05)
        self.assertGreater((self.photo_vectors() - original).abs().max().item(), 1e-3)
        photo_run.reset_adapter(self.model)
        torch.testing.assert_close(self.photo_vectors(), original, atol=1e-6, rtol=0)
        self.assertTrue(all(w.requires_grad and w.dtype == torch.float32 for w in self.weights))
        before = plan.losses(self.fixed @ original.T, self.samples, self.cfg["loss"]).mean().item()
        trainer = self.photo_trainer()
        with redirect_stdout(StringIO()):
            self.assertTrue(all(trainer.epoch(number, float("inf")) for number in range(1, 13)))
        self.assertEqual(trainer.step, trainer.total)
        self.assertLess(plan.losses(self.fixed @ self.photo_vectors().T, self.samples, self.cfg["loss"]).mean().item(), 0.7 * before)

    def test_photo_batches_give_the_direct_gradient(self) -> None:
        with torch.no_grad():
            for name, p in self.embedder.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.01)
        rows, grads = [0, 1, 2, 3], []
        for photos in (8, 1):
            trainer = self.photo_trainer(photos=photos)
            trainer.optimizer.zero_grad()
            _, local, ready = trainer.submit(rows, 1)
            trainer.backward(self.fixed[rows], local, ready)
            grads.append(torch.cat([w.grad.flatten() for w in self.weights]))
        live, local = photo_run.live_photos([self.samples[n] for n in rows], 2, f"{CFG['seed']}|1")
        for w in self.weights:
            w.grad = None
        inputs = run.QueryBatches().prepare([SimpleNamespace(paths=[str(n)]) for n in live], [])
        values = plan.losses(self.fixed[rows] @ run.query_vectors(self.backbone, inputs).T, local, self.cfg["loss"])
        weight = torch.tensor([s.weight for s in local])
        ((values @ torch.tensor([self.cfg["loss"]["kl_weight"], self.cfg["loss"]["nce_weight"]]) * weight).sum() / weight.sum()).backward()
        grads.append(torch.cat([w.grad.flatten() for w in self.weights]))
        for other in grads[1:]:
            torch.testing.assert_close(grads[0], other, atol=1e-4, rtol=1e-2)

    def test_one_memory_error_halves_the_photo_batch_once(self) -> None:
        trainer, sizes = self.photo_trainer(photos=8, epochs=1), []
        exact = trainer.backward

        def limited(queries: torch.Tensor, samples: list, ready: list) -> torch.Tensor:
            sizes.append(max(len(r.result()["input_ids"]) for r in ready))
            if sizes[-1] > 4:
                raise torch.cuda.OutOfMemoryError("test")
            return exact(queries, samples, ready)

        trainer.backward = limited
        with redirect_stdout(StringIO()):
            self.assertTrue(trainer.epoch(1, float("inf")))
        self.assertEqual((trainer.size, trainer.ooms, trainer.step), (4, 1, 2))
        self.assertEqual(sum(n > 4 for n in sizes), 1)

    def test_the_strength_is_folded_into_the_locked_adapter(self) -> None:
        with torch.no_grad():
            for name, p in self.embedder.named_parameters():
                if "lora_B" in name:
                    p.normal_(std=0.05)
        run.save_adapter(self.model, self.folder / "epoch_2")
        run.set_strength(self.model, 0.5, self.cfg)
        expected = self.photo_vectors()
        digest = photo_run.lock(self.folder, "image2-strength0.5@50")
        run.set_strength(self.model, 1.0, self.cfg)
        run.load_adapter(self.model, self.folder / "chosen", digest)
        torch.testing.assert_close(self.photo_vectors(), expected, atol=1e-6, rtol=0)


class ImageStepTest(unittest.TestCase):
    def test_a_step_keeps_labels_and_known_relations(self) -> None:
        one, two = sample(), sample(query_id="p", positive_ids=["c", "g", "h"], hard_negative_ids=[], hard_negative_weights=[], ignore_ids=["b"],
                                    target_copy_ids=[], teacher_ids=["c", "g", "h", "f"], teacher_scores=[0.9, 0.2, 0.3, 0.1])
        live, (first, second) = photo_run.live_photos([one, two], 4, "seed")
        names = ["abcdefgh"[n] for n in live]
        self.assertEqual([names[n] for n in first.positives], ["a"])
        self.assertEqual({names[n]: round(t, 4) for n, t in zip(first.listed.tolist(), first.teacher.tolist(), strict=True)},
                         {"abcdefgh"[n]: round(t, 4) for n, t in zip(one.listed.tolist(), one.teacher.tolist(), strict=True)})
        self.assertEqual({names[n] for n in first.hidden}, {"abcdefgh"[n] for n in one.hidden.tolist()} & set(names))
        self.assertEqual([names[n] for n in first.hard], ["b"])
        self.assertEqual(len(second.positives), 2)
        self.assertLessEqual({names[n] for n in second.positives}, {"c", "g", "h"})
        self.assertIn("b", {names[n] for n in second.hidden})
        self.assertEqual(live, photo_run.live_photos([one, two], 4, "seed")[0])

    def test_nothing_is_trained_or_measured_without_an_accepted_query_lora(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for n, state in enumerate(({"finished": ["epoch 1"]}, {"finished": ["complete"], "verdict": {"best": "base@100"}})):
            run.save(root / "first.json", state)
            with redirect_stdout(StringIO()) as printed:
                photo_run.run({"query_summary": root / "first.json"}, root / f"out{n}", root / "scratch", 0.0, {})
                photo_pinpoint.run({}, root / f"out{n}", root / f"pinpoint{n}", root / "scratch", 0.0)
            self.assertIn("skipped: the first run accepted no query LoRA", printed.getvalue())
            self.assertIn("PinPoint skipped", printed.getvalue())
            self.assertFalse((root / f"pinpoint{n}").exists())

    def test_recall_without_trained_photos_ignores_a_gain_on_them(self) -> None:
        val = object.__new__(run.Validation)
        val.paths, val.place = [f"p/{n}.jpg" for n in range(200)], {str(n): n for n in range(200)}
        val.queries = [SimpleNamespace(query_id="q", reference_ids=["0"])]
        val.labels, val.groups = {"q": SimpleNamespace(positive_ids=["150"])}, {"all": [0], "non_CIRR": [0]}
        val.gallery = torch.linspace(1, 0, 200)[:, None]
        query = np.ones((1, 1), dtype=np.float32)
        seen = {str(Path(f"p/{n}.jpg")) for n in range(1, 101)}
        before = photo_run.unseen_recall(val, query, seen)
        self.assertEqual(before, {"cut": 25, "all": 0.0, "non_CIRR": 0.0})
        val.gallery[1:101] = -1.0   # only the trained photos are pushed down
        self.assertEqual(photo_run.unseen_recall(val, query, seen), before)
        val.gallery[150] = 2.0
        self.assertEqual(photo_run.unseen_recall(val, query, seen)["all"], 1.0)

    def test_references_follow_the_new_photo_vectors(self) -> None:
        query = SimpleNamespace(reference_ids=["b"], reference_paths=["b.jpg"])
        val = SimpleNamespace(gallery=torch.eye(3), place={"a": 0, "b": 1, "c": 2}, queries=[query])
        photo_pinpoint.move_gallery(val, np.eye(3, dtype=np.float32)[::-1].copy())
        self.assertEqual(val.references["b.jpg"].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(val.gallery[0].tolist(), [0.0, 0.0, 1.0])


class PinPointStepTest(unittest.TestCase):
    def test_only_the_locked_choice_is_reranked(self) -> None:
        self.assertEqual(pinpoint.steps("base@50"), [])
        self.assertEqual(pinpoint.steps("base@100"), [("base", 100)])
        self.assertEqual(pinpoint.steps("epoch2-strength0.5@50"), [("epoch2-strength0.5", 50)])
        self.assertEqual(pinpoint.steps("epoch2-strength0.5@100"),
                         [("epoch2-strength0.5", 100), ("base", 100)])

    def test_nothing_runs_before_the_choice_is_final(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with redirect_stdout(StringIO()) as printed:
            pinpoint.run({}, root, root / "out", root / "scratch", 0.0)
            run.save(root / "summary.json", {"finished": ["epoch 1"]})
            pinpoint.run({}, root, root / "out", root / "scratch", 0.0)
            run.save(root / "summary.json", {"finished": ["complete"], "verdict": {"best": "base@50"}})
            pinpoint.run({}, root, root / "out", root / "scratch", 0.0)
        self.assertEqual(printed.getvalue().count("PinPoint skipped"), 3)
        self.assertFalse((root / "out").exists())

    def test_photos_are_unpacked_only_where_needed(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for shard, names in {"a": ("a1", "a2"), "b": ("b1",)}.items():
            with ZipFile(root / f"images_{shard}.zip", "w") as archive:
                for name in names:
                    archive.writestr(f"{name}.jpg", name)
        pinpoint.unpack(root, {"a1", "b1"}, root / "photos")
        pinpoint.unpack(root, {"a1"}, root / "photos")
        self.assertEqual(sorted(p.name for p in (root / "photos").iterdir()), ["a1.jpg", "b1.jpg"])
        with self.assertRaises(KeyError):
            pinpoint.unpack(root, {"b9"}, root / "photos")


class ValidationTest(unittest.TestCase):
    def test_lists_skip_references_and_depth_changes_only_the_pool(self) -> None:
        names = [f"i{n}" for n in range(8)]
        query = SimpleNamespace(query_id="q", reference_ids=["i0"], reference_paths=["i0.jpg"], modification_text="x")
        old = run.Stage1Record("q", ["i0"], ["i0.jpg"], "x", [], False, False, False, [], [], [], [])
        val = object.__new__(run.Validation)
        val.queries, val.ids, val.paths = [query], names, [f"{i}.jpg" for i in names]
        val.place, val.stored, val.p_yes = {i: n for n, i in enumerate(names)}, {"q": old}, {}
        val.fusion = {"rerank_weight_alpha": 0.8, "tail_prior_scale": 0.0, "clone_similarity_threshold": 2.0}
        val.gallery, val.references = torch.eye(8), {"i0.jpg": torch.eye(8)[0]}
        vector = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]], dtype=np.float32)
        records = val.search(vector, 6)
        self.assertEqual(records[0].candidate_ids, ["i1", "i2", "i3", "i4", "i5", "i6"])
        self.assertEqual(val.missing(records, 3)[0][1], [0, 1, 2])
        val.p_yes = {("q", i): p for i, p in zip(names[1:7], (0.1, 0.2, 0.3, 0.4, 0.5, 0.99), strict=True)}
        self.assertEqual(val.missing(records, 6), [])
        self.assertNotIn("i6", val.fuse(records, 3)[0])
        self.assertEqual(val.fuse(records, 6)[0][0], "i6")

    def test_shared_photos_keep_their_validation_vector(self) -> None:
        val = object.__new__(run.Validation)
        val.paths, val.gallery = ["base/x/../a.jpg", "base/b.jpg"], torch.eye(4)[:2]
        encoded: list[str] = []

        def encode(photos: list[str], _: int) -> np.ndarray:
            encoded.extend(photos)
            return np.eye(4, dtype=np.float32)[2:2 + len(photos)]

        with redirect_stdout(StringIO()):
            result = run.train_gallery(SimpleNamespace(encode_images=encode), val, ["c.jpg", "base/b.jpg", "d.jpg", "base/a.jpg"], 2)
        self.assertEqual(encoded, ["c.jpg", "d.jpg"])
        self.assertEqual(result.argmax(dim=1).tolist(), [2, 1, 3, 0])
        self.assertEqual(val.gallery.tolist(), torch.eye(4)[:2].tolist())


class GuardTest(unittest.TestCase):
    def test_marked_validation_split_beside_the_train_split(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        photos = {"train": root / "base/CIRR/train/a.jpg", "marked": root / "base" / run.VAL / "images/b.jpg"}
        for file in (*photos.values(), root / "base" / run.TRAIN / "queries_train.json", root / "in/pack.bin",
                     root / "base" / run.VAL / run.Guard.EVAL_ONLY_MARKER):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        folders = {"base": root / "base", **dict.fromkeys(("round1", "supplement", "pack"), root / "in/pack.bin")}
        run.guard_sources(folders)
        run.guard_photos({"a": str(photos["train"])})
        with self.assertRaises(PinPointTrainingViolationError):
            run.guard_photos({k: str(p) for k, p in photos.items()})
        (root / "base" / run.TRAIN / run.Guard.EVAL_ONLY_MARKER).touch()
        with patch.object(run, "ZipFile") as opened, patch.object(run, "sha") as hashed, self.assertRaises(PinPointTrainingViolationError):
            run.load_pack(folders["pack"], folders, root / "scratch", "0" * 64)
        opened.assert_not_called()
        hashed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
