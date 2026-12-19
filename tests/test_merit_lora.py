from __future__ import annotations

from hashlib import sha256
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
import yaml

from src.data.merit_pairs import MeritQuery, load_merit, parse_merit, split_queries
from src.data.schemas import DatasetSplitGuard, PinPointTrainingViolationError

ROOT = Path(__file__).resolve().parents[1]


def row(i: int) -> dict:
    return {
        "query_id": str(i), "source": "MERIT", "source_manifest": "merit",
        "original_split": "train", "train_eligible": True,
        "modification_text": "Combine [REF1] with [REF2]",
        "reference_ids": [f"merit:{i}b", f"merit:{i}a"],
        "positive_ids": [f"merit:{i}p", "teacher"], "target_hard": [f"merit:{i}p"],
        "hard_negative_ids": [f"merit:{i}n"],
    }


class TestMeritData(unittest.TestCase):
    def test_nested_cirr_sweep(self) -> None:
        import random
        from src.data.merit_pairs import cirr_query, mix_cirr

        item = dict(pairid=1, caption="change", reference="a", target_hard="b",
                    target_soft={"c": 0.5}, img_set={"members": ["a", "b", "c", "d"]})
        query = cirr_query(item)
        self.assertEqual(query.negatives, ("d",))
        self.assertIsNone(cirr_query(dict(item, target_soft={"c": 1, "d": 0.5})))
        train, _ = parse_merit([row(i) for i in range(100)])
        candidates = [cirr_query(dict(item, pairid=i)) for i in range(20)]
        previous = set()
        for percent in (0, 5, 10, 20):
            mixed = mix_cirr(train, candidates, percent, 42)
            self.assertEqual(len(mixed), len(train))
            changes = {(i, q.query_id) for i, q in enumerate(mixed) if q != train[i]}
            self.assertEqual(len(changes), percent)
            self.assertTrue(previous <= changes)
            previous = changes
            if percent:
                random.Random(42).shuffle(mixed)
                self.assertTrue(any(q.query_id.startswith("cirr:") for q in mixed[percent:]))

    def test_private_notebook_bundles_cli_without_dataset(self) -> None:
        builder = runpy.run_path(str(ROOT / "kaggle/build_merit_lora.py"))
        notebook = builder["notebook"]()
        self.assertIn("scripts/train_merit_lora.py", builder["FILES"])
        self.assertTrue(all(path.endswith((".py", ".yaml")) for path in builder["FILES"]))
        for cell in notebook["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code" and not source.startswith("%"):
                compile(source, "<notebook>", "exec")

    def test_reload_rejects_changed_split_or_weights(self) -> None:
        from scripts.train_merit_lora import adapter_hashes, verify_checkpoint

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = root / "adapter"
            adapter.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (adapter / name).write_bytes(b"sample")
            run = dict(mode="train", config={}, reranker={}, adapter_sha256=adapter_hashes(adapter))
            (root / "run.json").write_text(json.dumps(run))
            split = {"train": ["a"], "dev": ["b"]}
            (root / "split.json").write_text(json.dumps(split))
            verify_checkpoint(adapter, split, {}, {})
            with self.assertRaises(ValueError):
                verify_checkpoint(adapter, {"train": ["b"], "dev": ["a"]}, {}, {})
            (adapter / "adapter_model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_checkpoint(adapter, split, {}, {})

    def test_uses_ordered_references_and_original_targets(self) -> None:
        queries, skipped = parse_merit([row(1), dict(row(2), hard_negative_ids=[]), {"source": "CIRR"}])
        self.assertEqual(skipped, 1)
        self.assertEqual(queries[0].references, ("merit:1b", "merit:1a"))
        self.assertEqual(queries[0].positives, ("merit:1p",))
        for invalid in [dict(row(1), train_eligible=False), dict(row(1), original_split="val"),
                        dict(row(1), hard_negative_ids=["teacher"]), row(0)]:
            with self.assertRaises(ValueError):
                parse_merit([row(0), invalid])

    def test_split_groups_aliases_and_is_deterministic(self) -> None:
        queries, _ = parse_merit([row(i) for i in range(10)])
        hashes = {k: k for q in queries for k in q.images}
        hashes["merit:2n"] = hashes["merit:1p"]
        hashes["merit:3a"] = hashes["merit:2b"]
        train, dev = split_queries(queries, hashes, 0.4, 42)
        self.assertEqual((train, dev), split_queries(queries, hashes, 0.4, 42))
        self.assertEqual(len(dev), 4)
        self.assertTrue({hashes[k] for q in train for k in q.images}.isdisjoint(
            hashes[k] for q in dev for k in q.images))

    def test_archive_checks_guards_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ, {"CS419_EVAL_REGISTRY": str(Path(temp) / "registry.json")}
        ):
            path = Path(temp) / "train.zip"
            rows = [row(i) for i in range(8)]
            queries, _ = parse_merit(rows)
            ids = [k for q in queries for k in q.images]
            records = [{"image_id": k, "image_path": f"../external_cir/merit/{i}.jpg",
                        "sha256": sha256(k.encode()).hexdigest()} for i, k in enumerate(ids)]
            manifests = {"queries_train.json": json.dumps(rows), "corpus_train.json": json.dumps(records),
                         "images.jsonl": "\n".join(map(json.dumps, records))}
            config = {"seed": 42, "dev_fraction": 0.25, "manifest_sha256": {
                key: sha256(value.encode()).hexdigest() for key, value in manifests.items()}}
            with ZipFile(path, "w") as archive:
                for key, value in manifests.items():
                    archive.writestr("data/cirr_distill/" + key, value)
                for i, key in enumerate(ids):
                    archive.writestr(f"data/external_cir/merit/{i}.jpg", key)
            self.assertEqual(len(load_merit(path, config)[2]), len(ids))
            with self.assertRaises(ValueError):
                load_merit(path, dict(config, manifest_sha256={"queries_train.json": "invalid"}))
            with self.assertRaises(PinPointTrainingViolationError):
                load_merit(Path(temp) / "PinPoint.zip", config)
            DatasetSplitGuard.register_eval_only(Path(temp) / "private", ids)
            with self.assertRaises(PinPointTrainingViolationError):
                load_merit(path, config)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("torch", "peft", "transformers", "qwen_vl_utils")), "optional LoRA stack missing")
class TestMeritTraining(unittest.TestCase):
    def test_bce_and_hybrid_logits(self) -> None:
        import math
        import torch
        from src.training.merit_lora import training_loss

        pos = torch.tensor(math.log(3.), requires_grad=True)
        neg = torch.tensor(0., requires_grad=True)
        bce = (math.log(4 / 3) + math.log(2)) / 2
        self.assertAlmostEqual(training_loss(pos, neg, {"loss": "bce"}).item(), bce)
        hybrid = training_loss(pos, neg, {"loss": "hybrid", "bce_weight": 0.3})
        self.assertAlmostEqual(hybrid.item(), 0.3 * bce + 0.7 * math.log(4 / 3))
        hybrid.backward()
        self.assertLess(pos.grad.item(), 0)
        self.assertGreater(neg.grad.item(), 0)
        with self.assertRaises(ValueError):
            training_loss(pos, neg, {"loss": "hybrid", "bce_weight": 2})

    def test_pair_accuracy_is_macro_with_half_credit_for_ties(self) -> None:
        import torch
        from unittest.mock import Mock
        from src.training.merit_lora import evaluate

        queries = [MeritQuery("1", "", (), ("a",), ("b",)),
                   MeritQuery("2", "", (), ("a",), ("c", "d", "e"))]
        with patch("src.training.merit_lora.logits", side_effect=[
            torch.tensor([2., 1.]), torch.tensor([2., 2.]), torch.tensor([3., 4.]),
        ]):
            metrics = evaluate(Mock(), Mock(), {}, queries)
        self.assertEqual(metrics["pairs"], 4)
        self.assertAlmostEqual(metrics["pair_accuracy"], (1 + 0.5 / 3) / 2)

    def test_pairwise_sign_and_stability(self) -> None:
        import torch
        from src.training.merit_lora import pairwise_loss

        pos = torch.tensor(-1000., requires_grad=True)
        neg = torch.tensor(1000., requires_grad=True)
        loss = pairwise_loss(pos, neg)
        loss.backward()
        self.assertEqual(loss.item(), 2000.)
        self.assertLess(pos.grad.item(), 0)
        self.assertGreater(neg.grad.item(), 0)

    def test_tiny_qwen_update_and_reload(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from src.models.reranker import CrossModalReranker
        from src.training.merit_lora import attach_lora, evaluate, fit, logits

        cfg = yaml.safe_load((ROOT / "configs/merit_pairwise_lora.yaml").read_text())
        config = Qwen3VLConfig(
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                             rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]}),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                               out_hidden_size=32, patch_size=16, deepstack_visual_indexes=[],
                               num_position_embeddings=16),
            image_token_id=4, video_token_id=5, vision_start_token_id=2, vision_end_token_id=3,
        )

        class Processor:
            def apply_chat_template(self, messages: list, **kwargs: object) -> str:
                return messages[1]["content"][-1]["image"]

            def __call__(self, text: list, images: list, **kwargs: object) -> BatchFeature:
                tokens = torch.tensor([[2, 4, 3] * 3 + [8 if t == "p" else 9] for t in text])
                return BatchFeature(dict(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                         image_grid_thw=torch.tensor([[1, 2, 2]] * len(images)),
                                         pixel_values=torch.zeros(len(images) * 4, 3 * 2 * 16 * 16)))

        torch.manual_seed(42)
        model = Qwen3VLForConditionalGeneration(config)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        verifier = CrossModalReranker("lightweight_local_reranker")
        verifier._processor = Processor()
        verifier._base_model = model.model
        verifier.device = "cpu"
        verifier._score_weight = torch.randn(32)
        adapter = attach_lora(model, cfg["lora"])
        q = MeritQuery("1", "combine", ("a", "b"), ("p",), ("n",))
        buf = BytesIO()
        Image.new("RGB", (64, 64)).save(buf, "PNG")
        images = dict.fromkeys(q.images, buf.getvalue())
        adapter.eval()
        before = logits(verifier, images, q, ("p", "n")).detach()
        history = []

        def record(epoch: int, loss: float) -> None:
            self.assertTrue(adapter.training)
            self.assertFalse(model.model.visual.training)
            history.append(epoch)
            adapter.eval()

        fit(verifier, adapter, images, [q], dict(cfg["training"], epochs=3, loss="hybrid", bce_weight=0.3),
            cfg["seed"], record)
        self.assertEqual(history, [1, 2, 3])
        self.assertEqual(evaluate(verifier, adapter, images, [q])["pairs"], 1)
        after = logits(verifier, images, q, ("p", "n")).detach()
        self.assertFalse(torch.equal(before, after))
        with adapter.disable_adapter():
            torch.testing.assert_close(logits(verifier, images, q, ("p", "n")), before)
        with tempfile.TemporaryDirectory() as temp:
            adapter.save_pretrained(temp, save_embedding_layers=False)
            fresh = Qwen3VLForConditionalGeneration(config)
            fresh.load_state_dict(original)
            PeftModel.from_pretrained(fresh, temp).eval()
            verifier._base_model = fresh.model
            torch.testing.assert_close(logits(verifier, images, q, ("p", "n")), after)
