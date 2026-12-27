
"""Regression checks for the frozen CIRR mining shortlist."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import build_cir_s1_mining_notebooks as builder
from cir_s1_mining import RERANKER_MODEL, RERANKER_REVISION, audit_model, score_pool
from check_cir_s1_mining import verify_zip


class MiningBatchTest(unittest.TestCase):
    def test_padded_tokens_and_free_vram(self) -> None:
        from lora_vision import batches
        from s1_throughput import limits

        settings = builder.throughput_settings()
        with patch("torch.cuda.mem_get_info", return_value=(35 << 30, 96 << 30)):
            self.assertEqual(limits(settings)["free_gib"], 32)
        self.assertEqual(list(batches([21, 9, 4, 11, 5], 32, 2)), [[2, 4], [1, 3], [0]])

    def test_8b_retries_entire_window_and_restores_candidate_order(self) -> None:
        import torch
        from s1_throughput import score_windows

        jobs = [(["ref"], "one", ["a", "b"]), (["ref", "c"], "two", ["b", "a"])]
        settings = builder.throughput_settings()
        seen = []

        def score(pairs, cache, budget, limit):
            seen.append((budget, limit))
            if len(seen) == 1:
                yield pairs[:1], torch.tensor([20.]), 16, 16
                raise torch.cuda.OutOfMemoryError()
            yield pairs[::-1], torch.tensor([3., 2., 1., 0.]), 28, 32

        with (patch("s1_throughput.MiningScorer") as factory, patch("torch.cuda.empty_cache"),
              patch("torch.cuda.mem_get_info", return_value=(72 << 30, 96 << 30))):
            scorer = factory.return_value
            scorer.vision_batch = 16
            scorer.prompt.return_value = ("", [1])
            scorer.score.side_effect = score
            report = {}
            result = list(score_windows(SimpleNamespace(max_pixels=1843200), jobs, settings, report))
            self.assertEqual(result, torch.arange(4.).sigmoid().reshape(2, 2).tolist())
            self.assertEqual(seen, [(65536, 64), (32768, 32)])
            self.assertEqual((report["retries"], report["padded_tokens"], report["vision_batch"]), (1, 32, 8))
            scorer.pool.shutdown.assert_called_once()
            scorer.staging.shutdown.assert_called_once()

    def test_s1_prefetch_oom_does_not_skip_a_batch(self) -> None:
        from PIL import Image
        import torch
        from s1_throughput import encode_s1

        def processor(images, text, **kwargs):
            self.assertEqual([im.size for im in images], [(512, 512)] * len(text))
            return SimpleNamespace(to=lambda *a, **kw: {"ids": torch.tensor([int(t) for t in text])})

        def forward(ids, use_cache):
            if len(ids) > 2:
                raise torch.cuda.OutOfMemoryError()
            return SimpleNamespace(last_hidden_state=torch.eye(7)[ids, None])

        model = SimpleNamespace(model=forward, get_input_embeddings=lambda: SimpleNamespace(weight=torch.zeros(1)))
        with TemporaryDirectory() as tmp, patch("torch.cuda.empty_cache"):
            path = str(Path(tmp) / "image.png")
            Image.new("RGB", (10, 10)).save(path)
            report = {}
            vectors = encode_s1(model, processor, [path] * 7, list("0123456"), 4, True, report)
            self.assertEqual(vectors.argmax(axis=1).tolist(), list(range(7)))
            self.assertEqual(report, {"initial_batch": 4, "final_batch": 2, "retries": 1})

    def test_cached_model_is_restored_even_on_failure(self) -> None:
        import torch
        from s1_throughput import MiningScorer

        class TinyModel:
            def get_image_features(self, pixels, grids):
                return "original"

            def __call__(self, pixel_values, **kwargs):
                pooled, deep = self.get_image_features(pixel_values, None)
                self.received = [v.item() for v in (*pooled, *deep)]
                raise torch.cuda.OutOfMemoryError()

        scorer = MiningScorer.__new__(MiningScorer)
        scorer.model = TinyModel()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            scorer.logits({"features": torch.arange(4.)})
        self.assertEqual(scorer.model.received, [0, 1, 2, 3])
        self.assertEqual(scorer.model.get_image_features(None, None), "original")

    def test_cache_gates_each_query_and_preserves_direct_probe_scores(self) -> None:
        import torch
        from lora_vision import Pair
        from s1_throughput import MiningScorer

        scorer = MiningScorer.__new__(MiningScorer)
        scorer.cfg = builder.throughput_settings()
        scorer.query_stats = {}
        scorer.decoded = {}
        pairs = [Pair((key, str(i)), ("r", "s", key + str(i)), key)
                 for key, n in (("a", 3), ("b", 2), ("c", 1)) for i in range(n)]
        encoded = []

        def features(chunk, cache):
            paths = {path: object() for p in chunk for path in p.images}
            encoded.extend(paths)
            return paths

        def remaining(chunk, features, budget, limit):
            yield chunk, torch.tensor([float(p.key[1]) if features else -1.0 for p in chunk]), 0, 0

        scorer.features = features
        scorer.expand = lambda p, f: [1, 2]
        scorer.standard = lambda chunk: {k: torch.ones(len(chunk), 8) for k in scorer.parity_fields}
        scorer.stage = lambda chunk, f: dict(scorer.standard(chunk), cached=True)
        scorer.transfer = lambda batch: batch
        scorer.logits = lambda batch: torch.tensor([0.01, 1.] if batch.get("cached") else [0., 0.])
        scorer._score_group = remaining
        chunks = list(scorer.score(pairs, None, 1024, 4))
        scores = [(p.key, v) for chunk, values, *_ in chunks for p, v in zip(chunk, values.tolist(), strict=True)]
        self.assertEqual(sorted(scores), [(p.key, v) for p, v in zip(pairs, [0, 1, 2, 0, -1, -1], strict=True)])
        self.assertCountEqual(encoded, ["r", "s", "a0", "b0", "a1", "a2"])
        self.assertEqual(scorer.query_stats, dict(accepted=1, rejected=1, cached_pairs=2, direct_pairs=4, rechecked_pairs=0))
        scorer.logits = lambda batch: torch.tensor([1.99, 1.] if batch.get("cached") else [2., 0.])
        chunks = list(scorer.score(pairs, None, 1024, 4))
        scores = [(p.key, v) for chunk, values, *_ in chunks for p, v in zip(chunk, values.tolist(), strict=True)]
        self.assertEqual(sorted(scores), [(p.key, v) for p, v in zip(pairs, [2, -1, -1, 0, -1, -1], strict=True)])
        self.assertEqual(scorer.query_stats["rechecked_pairs"], 2)
        scorer.stage = lambda chunk, f: dict(scorer.standard(chunk), image_grid_thw=torch.zeros(len(chunk), 8))
        mismatch = list(scorer.score(pairs, None, 1024, 4))
        self.assertEqual(scorer.query_stats["input_mismatches"], 2)
        self.assertEqual([p.key for p in mismatch[-1][0]], [pairs[i].key for i in (1, 2, 4, 5)])

    def test_direct_preprocessing_restores_repeated_images_with_different_grids(self) -> None:
        import torch
        from PIL import Image
        from s1_throughput import _RepeatedImages

        class Processor:
            merge_size = 2

            def __call__(self, images: list[Image.Image], **kwargs: object) -> dict[str, torch.Tensor]:
                grid = torch.tensor([[1, 2, img.width] for img in images])
                pixels = torch.cat([torch.full((2 * img.width, 3), img.height) for img in images])
                return {"image_grid_thw": grid, "pixel_values": pixels}

        a, b, c = [Image.new("RGB", shape) for shape in [(2, 1), (4, 2), (2, 3)]]
        images = [a, b, c, a, c, b]
        expected = Processor()(images)
        result = _RepeatedImages(Processor())(images)
        for name in expected:
            self.assertTrue(torch.equal(result[name], expected[name]))

    def test_compact_vision_transfer_restores_all_layers_and_repeated_references(self) -> None:
        import torch
        from s1_throughput import MiningScorer

        scorer = MiningScorer.__new__(MiningScorer)
        a, b, c = [torch.arange(4 * n * 3).reshape(4, n, 3) + n for n in (1, 2, 3)]
        values = (a, b, c, a, b, a)
        # Exercise the same gather on CPU without requiring a CUDA device.
        empty = torch.empty
        with (patch.object(torch.Tensor, "pin_memory", lambda t: t),
              patch.object(torch.Tensor, "cuda", lambda t, **kw: t),
              patch("torch.empty", lambda *args, **kw: empty(*args, **dict(kw, pin_memory=False)))):
            packed = scorer.pack_features(values)
            self.assertEqual(packed["features"].shape, (4, 6, 3))
            restored = scorer.transfer(packed)
            self.assertEqual(set(restored), {"features"})
            self.assertTrue(torch.equal(restored["features"], torch.cat(values, dim=1)))
            self.assertNotIn("vision_order", scorer.pack_features((a, b, c)))


class S1ShortlistTest(unittest.TestCase):
    def test_archive_normalizes_windows_lines_and_checks_provenance(self) -> None:
        content = b'{"source":"cirr","split":"train"}\n'
        expected = sha256(content).hexdigest()
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cohort.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(builder.COHORT_PREFIX + "queries.jsonl", content.replace(b"\n", b"\r\n"))
                archive.writestr(builder.COHORT_PREFIX + "manifest.json", '{"cirr_train_id":"source"}')
            with patch.object(builder, "frozen_ids", return_value=["1"]) as validate:
                with self.assertRaisesRegex(ValueError, "Archived cohort"):
                    builder.load_cohort(path, None, "source")
                with patch.object(builder, "COHORT_SHA256", expected):
                    with self.assertRaisesRegex(ValueError, "Archived cohort"):
                        builder.load_cohort(path, None, "different")
                    validate.assert_not_called()
                    self.assertEqual(builder.load_cohort(path, None, "source"), (["1"], expected))
                    validate.assert_called_once()

    def setUp(self) -> None:
        self.pool = [{"image_id": f"img-{rank}", "s1_rank": rank, "s1_score": 1 / rank}
                     for rank in range(1, 21)]

    def test_uses_reranker_top6_then_best_remaining_in_original_top10(self) -> None:
        leading = [3, 17, 1, 12, 4, 18]
        scores = [0.1] * 20
        for position, rank in enumerate(leading):
            scores[rank - 1] = 1 - position * 0.1
        ranked, selected = score_pool(self.pool, scores)
        self.assertEqual([row["s1_rank"] for row in selected], leading + [2, 5])
        self.assertEqual([row["rerank_rank"] for row in selected], list(range(1, 9)))
        self.assertEqual([row["selection_branch"] for row in selected], ["reranker"] * 6 + ["s1_top10"] * 2)
        self.assertEqual([row["selection_slot"] for row in selected], list(range(1, 9)))
        self.assertEqual(len(ranked), 20)
        self.assertNotIn("rerank_rank", self.pool[0])

    def test_s1_extras_can_be_far_below_the_reranker_top8(self) -> None:
        scores = [rank / 20 for rank in range(1, 21)]
        _, selected = score_pool(self.pool, scores)
        self.assertEqual([row["s1_rank"] for row in selected], [20, 19, 18, 17, 16, 15, 1, 2])
        self.assertEqual([row["rerank_rank"] for row in selected[-2:]], [20, 19])

    def test_ties_use_s1_rank_and_bad_scores_are_rejected(self) -> None:
        _, selected = score_pool(self.pool, [0.5] * 20)
        self.assertEqual([row["s1_rank"] for row in selected], list(range(1, 9)))
        with self.assertRaises(ValueError):
            score_pool(self.pool, [0.5] * 19 + [float("nan")])
        with self.assertRaises(ValueError):
            score_pool(self.pool[:-1] + [self.pool[0]], [0.5] * 20)

    def test_offline_reranker_retains_failed_budget_verdict(self) -> None:
        report = audit_model("offline_mining_reranker", RERANKER_MODEL, "Apache-2.0", 8_000_000_000, None)
        self.assertFalse(report["compliant"])
        self.assertEqual(report["total_parameters"], 8_000_000_000)

    def test_review_zip_rejects_scores_from_previous_2b_model(self) -> None:
        s1 = {"depth": 20}
        manifest = {
            "s1": s1,
            "valid_for_submission": False,
            "train_eligible": False,
            "reranker_revision": RERANKER_REVISION,
            "reranker_audit": {"components": [
                {"model_name": "Qwen/Qwen3-VL-Reranker-2B", "counted_mode": "exact_pytorch"},
            ]},
        }
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("manifest.json", json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "pinned reranker"):
                verify_zip(path, s1)
