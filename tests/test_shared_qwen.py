"""Regression tests for real Qwen weight sharing and the combined inference routes."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from scripts import build_index, run_retrieval
from src.data.schemas import CIRQuery, CorpusItem
from src.indexing.faiss_index import OfflineVectorIndex
from src.models import shared_qwen
from src.models.condition_verifier import ConditionVerifier
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.reranker import CrossModalReranker
from src.pipeline.cir_pipeline import AutonomousCIRPipeline, FallbackModelError, build_reranker
from src.pipeline.condition_splitter import split_conditions
from src.pipeline.stages import Stage1Record, rerank_fingerprint

CONFIG = Path(__file__).resolve().parents[1] / "configs/shared_qwen_huy_phuc.yaml"
CONFIG_V10 = CONFIG.with_name("shared_qwen_lora_v10.yaml")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class SharedWeightTests(unittest.TestCase):
    def models(self):
        import torch
        from torch import nn

        torch.manual_seed(7)
        embedding = nn.Module()
        embedding.visual = nn.Linear(3, 2)
        embedding.language_model = nn.Module()
        embedding.language_model.embed_tokens = nn.Embedding(4, 2)
        embedding.language_model.private = nn.Linear(2, 2)
        reranker = nn.Module()
        reranker.model = copy.deepcopy(embedding)
        reranker.lm_head = nn.Linear(2, 4, bias=False)
        reranker.lm_head.weight = reranker.model.language_model.embed_tokens.weight
        return embedding, reranker

    def test_bind_checks_full_tensor_then_counts_live_parameters_once(self) -> None:
        import torch

        embedding, reranker = self.models()
        token_ids = torch.tensor([[0, 3]])
        image = torch.tensor([[1.0, 2.0, 3.0]])
        initial_visual = reranker.model.visual(image)
        initial_output = reranker.lm_head(reranker.model.language_model.embed_tokens(token_ids))
        original_params = sum(p.numel() for m in (embedding, reranker) for p in m.parameters())
        self.assertIsNot(embedding.visual, reranker.model.visual)

        shared_qwen.bind_shared_qwen(embedding, reranker)
        self.assertIs(embedding.visual, reranker.model.visual)
        self.assertIs(embedding.language_model.embed_tokens, reranker.model.language_model.embed_tokens)
        self.assertIs(reranker.lm_head.weight, embedding.language_model.embed_tokens.weight)
        self.assertIsNot(embedding.language_model.private, reranker.model.language_model.private)
        torch.testing.assert_close(initial_visual, reranker.model.visual(image), rtol=0, atol=0)
        torch.testing.assert_close(
            initial_output, reranker.lm_head(reranker.model.language_model.embed_tokens(token_ids)), rtol=0, atol=0
        )

        audit = PipelineComplianceAuditor(max_budget=28)
        with patch.multiple(shared_qwen, EMBEDDING_PARAMETERS=22, SHARED_TOKEN_PARAMETERS=8, SHARED_VISION_PARAMETERS=8):
            shared_qwen.register_shared_qwen(audit, embedding, reranker, "float32")
        self.assertEqual(audit.total_parameters, original_params - 16)
        self.assertEqual([entry.param_count for entry in audit.entries], [8, 8, 6, 6])
        self.assertTrue(all(entry.counted_mode == "exact_pytorch" for entry in audit.entries))

    def test_bind_rejects_divergence(self) -> None:
        import torch

        embedding, reranker = self.models()
        with torch.no_grad():
            reranker.model.visual.weight[-1, -1].add_(1)
        with self.assertRaisesRegex(ValueError, "differs between"):
            shared_qwen.bind_shared_qwen(embedding, reranker)
        self.assertIsNot(embedding.visual, reranker.model.visual)

    def test_audit_rejects_models_with_separate_weight_objects(self) -> None:
        embedding, reranker = self.models()
        with self.assertRaisesRegex(ValueError, "reference the same"):
            shared_qwen.register_shared_qwen(PipelineComplianceAuditor(), embedding, reranker, "float32")

    def test_reranker_prefetch_preserves_image_and_score_order(self) -> None:
        import torch

        candidates = ["1", "2", "3"]
        refs = ["r1", "r2"]
        fetch_image = Mock(side_effect=lambda item, image_patch_size: item["image"])
        processor = Mock()
        processor.apply_chat_template.side_effect = lambda messages, **kwargs: messages[1]["content"][-1]["image"]

        class Batch(dict):
            def to(self, device: str) -> Batch:
                return self

        def prepare(text: list[str], images: list[str], **kwargs) -> Batch:
            self.assertEqual(images, [image for path in text for image in (*refs, path)])
            return Batch(hidden=torch.tensor([[[float(path)]] for path in text]))

        def forward(hidden: torch.Tensor, use_cache: bool) -> SimpleNamespace:
            self.assertFalse(use_cache)
            return SimpleNamespace(last_hidden_state=hidden)

        processor.side_effect = prepare
        reranker = CrossModalReranker(model_name="lightweight_local_reranker", batch_size=2)
        reranker.device = "cuda"
        reranker._processor = processor
        reranker._base_model = forward
        reranker._score_weight = torch.ones(1)
        with patch.dict(sys.modules, {"qwen_vl_utils": SimpleNamespace(fetch_image=fetch_image)}):
            for prefetch in (False, True):
                with self.subTest(prefetch=prefetch):
                    fetch_image.reset_mock()
                    reranker.prefetch_batches = prefetch
                    scores = reranker._score_with_vlm(refs, "change", candidates)
                    np.testing.assert_array_equal(scores, torch.sigmoid(torch.arange(1.0, 4.0)).numpy())
                    self.assertEqual([c.args[0]["image"] for c in fetch_image.call_args_list], refs + candidates)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("peft"), "PyTorch or PEFT unavailable")
class RerankerAdapterTests(unittest.TestCase):
    """A small decoder with the module names of the reranker, and a LoRA saved the way training saves it."""

    BASE = "tiny/reranker"

    def model(self, layers: int = 2):
        import torch
        from torch import nn

        torch.manual_seed(7)
        block = lambda: nn.ModuleDict({"self_attn": nn.ModuleDict({"q_proj": nn.Linear(4, 4, bias=False)})})
        lm = nn.Module()
        lm.model = nn.Module()
        lm.model.visual = nn.ModuleDict({"q_proj": nn.Linear(4, 4, bias=False)})
        lm.model.language_model = nn.Module()
        lm.model.language_model.layers = nn.ModuleList(block() for _ in range(layers))
        return lm

    def save(self, folder: str, targets: str = r"model\.language_model\.layers\.\d+\.self_attn\.q_proj") -> dict:
        import torch
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(self.model(), LoraConfig(r=2, target_modules=targets))
        lora = [p for name, p in model.named_parameters() if ".lora_" in name]
        with torch.no_grad():
            for parameter in lora:
                parameter.fill_(0.5)
        model.save_pretrained(folder)
        settings = Path(folder) / "adapter_config.json"
        content = json.loads(settings.read_text(encoding="utf-8"))
        settings.write_text(json.dumps({**content, "base_model_name_or_path": self.BASE}), encoding="utf-8")
        digest = lambda name: hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest()
        return {"path": folder, "sha256": digest("adapter_model.safetensors"),
                "config_sha256": digest("adapter_config.json"), "parameters": sum(p.numel() for p in lora)}

    def test_adapter_changes_the_decoder_and_every_parameter_is_counted(self) -> None:
        import torch
        from src.models.reranker_adapter import attach_reranker_adapter

        with TemporaryDirectory() as folder:
            spec = self.save(folder)
            lm = self.model()
            visual = lm.model.visual["q_proj"]
            layer = lambda: lm.model.language_model.layers[0]["self_attn"]["q_proj"]
            x = torch.ones(1, 4)
            before, visual_before = layer()(x), visual(x)
            parameters = attach_reranker_adapter(lm, spec, self.BASE)
        self.assertEqual((sum(p.numel() for p in parameters), spec["parameters"]), (32, 32))
        self.assertFalse(any(p.requires_grad for p in parameters))
        self.assertFalse(torch.equal(before, layer()(x)))
        self.assertIs(lm.model.visual["q_proj"], visual)
        torch.testing.assert_close(visual_before, visual(x), rtol=0, atol=0)

    def test_wrong_files_are_rejected(self) -> None:
        from src.models.reranker_adapter import attach_reranker_adapter

        with TemporaryDirectory() as folder, TemporaryDirectory() as empty, TemporaryDirectory() as visual:
            spec = self.save(folder)
            cases = [
                (ValueError, "safetensors has SHA-256", self.model(), {**spec, "sha256": "0" * 64}, self.BASE),
                (ValueError, "json has SHA-256", self.model(), {**spec, "config_sha256": "0" * 64}, self.BASE),
                (FileNotFoundError, "", self.model(), {**spec, "path": empty}, self.BASE),
                (ValueError, "trained on", self.model(), spec, "tiny/other"),
                (ValueError, "parameters", self.model(), {**spec, "parameters": 31}, self.BASE),
                (ValueError, "do not match", self.model(layers=3), spec, self.BASE),  # layer 2 has no saved tensor
                (ValueError, "decoder layers", self.model(), self.save(visual, r".*\.q_proj"), self.BASE),
            ]
            for error, message, lm, changed, name in cases:
                with self.subTest(message or "missing file"), self.assertRaisesRegex(error, message):
                    attach_reranker_adapter(lm, changed, name)

    def test_pipeline_audits_the_adapter_or_reports_a_fallback(self) -> None:
        cfg = yaml.safe_load(CONFIG_V10.read_text(encoding="utf-8"))["reranker"]
        with TemporaryDirectory() as folder:
            spec = self.save(folder)
            pipeline = object.__new__(AutonomousCIRPipeline)
            pipeline.cfg = {"reranker": {**cfg, "adapter": spec}}
            pipeline.shared_qwen = True
            pipeline.backbone = SimpleNamespace(is_fallback=False)
            pipeline.dag_combiner = SimpleNamespace(has_trained_weights=True)
            pipeline.auditor = PipelineComplianceAuditor(max_budget=32)
            pipeline.reranker = CrossModalReranker(model_name="lightweight_local_reranker")
            pipeline.reranker.model_name = self.BASE
            pipeline.reranker._using_fallback = False
            pipeline.adapter_loaded = False

            broken = {**pipeline.cfg["reranker"], "adapter": {**spec, "sha256": "0" * 64}}
            pipeline.reranker.torch_module = self.model()
            with self.assertRaisesRegex(FallbackModelError, "adapter"):
                pipeline._attach_adapter(broken, allow_fallback=False)
            pipeline._attach_adapter(broken, allow_fallback=True)
            self.assertTrue(any("reranker.adapter" in entry for entry in pipeline._detect_fallbacks({}, {})))
            self.assertEqual(pipeline.auditor.total_parameters, 0)

            pipeline._attach_adapter(pipeline.cfg["reranker"], allow_fallback=False)
            self.assertFalse(any("reranker.adapter" in entry for entry in pipeline._detect_fallbacks({}, {})))
            entry, = pipeline.auditor.entries
            self.assertEqual((entry.param_count, entry.counted_mode), (32, "exact_pytorch"))


class SharedPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    def test_shared_qwen_is_the_pipeline_and_cli_default(self) -> None:
        for parse in (build_index._parse_args, run_retrieval._parse_args):
            args = parse(["--data-dir", "data/CIRR"])
            self.assertEqual(Path(args.config), CONFIG)
            self.assertFalse(args.allow_fallback)
            explicit = parse(["--data-dir", "data/CIRR", "--config", "configs/default_4b_pipeline.yaml"])
            self.assertEqual(explicit.config, "configs/default_4b_pipeline.yaml")
        self.assertEqual(run_retrieval._parse_args(["--data-dir", "data/CIRR"]).phase, "all")
        with self.assertRaisesRegex(SystemExit, "requires --phase all"):
            run_retrieval.main(["--phase", "rerank"])
        with patch.object(shared_qwen, "QwenEmbeddingBackbone", side_effect=RuntimeError("offline")):
            pipeline = AutonomousCIRPipeline()
        self.assertTrue(pipeline.shared_qwen)
        self.assertFalse(pipeline.dag_combiner.enabled)
        self.assertTrue(pipeline.fallback_components)

    def test_v10_config_only_adds_the_adapter(self) -> None:
        v10 = yaml.safe_load(CONFIG_V10.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "shared_qwen"):
            AutonomousCIRPipeline({**v10, "shared_qwen": {"enabled": False}})
        with self.assertRaisesRegex(ValueError, "shared_qwen"):  # the separate --phase rerank process
            build_reranker(v10, allow_fallback=True)
        other = copy.deepcopy(v10)
        other["reranker"]["adapter"]["sha256"] = "0" * 64
        rescaled = copy.deepcopy(v10)
        rescaled["reranker"]["adapter"]["config_sha256"] = "0" * 64
        moved = copy.deepcopy(v10)
        moved["reranker"]["adapter"]["path"] = "elsewhere"
        fingerprints = [rerank_fingerprint(cfg) for cfg in (self.cfg, v10, other, rescaled)]
        self.assertEqual(len(set(fingerprints)), 4)
        self.assertEqual(rerank_fingerprint(moved), fingerprints[1])
        self.assertLess(3_536_942_080 + v10["reranker"].pop("adapter")["parameters"], 4_000_000_000)
        v10["project"]["name"] = self.cfg["project"]["name"]
        self.assertEqual(v10, self.cfg)
        self.assertEqual(rerank_fingerprint(v10), fingerprints[0])

    def test_revision_mismatch_and_separate_rerank_process_are_rejected(self) -> None:
        altered = copy.deepcopy(self.cfg)
        altered["reranker"]["revision"] = "main"
        with self.assertRaisesRegex(ValueError, "verified model IDs"):
            shared_qwen.validate_shared_qwen_config(altered)
        with self.assertRaisesRegex(ValueError, "2048-dimensional"):
            shared_qwen.validate_shared_qwen_config({**self.cfg, "retriever": {**self.cfg["retriever"], "embed_dim": 1024}})
        with self.assertRaisesRegex(SystemExit, "requires --phase all"):
            run_retrieval.main(["--phase", "rerank", "--config", str(CONFIG)])
        with patch.object(run_retrieval, "_ranking_code_sha", return_value="fixed"):
            self.assertNotEqual(run_retrieval._method_fingerprint(self.cfg, 50),
                                run_retrieval._method_fingerprint(altered, 50))
            revised_condition = copy.deepcopy(self.cfg)
            revised_condition["condition_scoring"]["aggregation"]["method"] = "mean"
            self.assertNotEqual(run_retrieval._method_fingerprint(self.cfg, 50),
                                run_retrieval._method_fingerprint(revised_condition, 50))

    def test_shared_index_reuse_checks_gallery_and_accepts_batch_change(self) -> None:
        pipeline = object.__new__(AutonomousCIRPipeline)
        pipeline.cfg = self.cfg
        pipeline.shared_qwen = True
        backbone = object.__new__(shared_qwen.QwenEmbeddingBackbone)
        backbone.index_signature = "pinned-gallery"
        pipeline.backbone = backbone
        index = OfflineVectorIndex(prefer_faiss=False)
        index.build(["a"], ["a.png"], np.ones((1, backbone.embed_dim), dtype=np.float32))
        index.indexing_stats["backbone_model"] = backbone.index_signature
        with TemporaryDirectory() as directory:
            index.save(directory)
            pipeline.cfg["index"]["batch_size"] *= 2
            pipeline.cfg["reranker"]["batch_size"] *= 2
            pipeline.load_gallery_index(directory, corpus=[CorpusItem("a", "a.png")])
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                pipeline.load_gallery_index(directory, corpus=[CorpusItem("b", "b.png")])
            with self.assertRaisesRegex(ValueError, "paths do not match"):
                pipeline.load_gallery_index(directory, corpus=[CorpusItem("a", "other.png")])

    def test_stage1_uses_the_saved_query_vector(self) -> None:
        from src.data.query_normalizer import QueryNormalizer

        pipeline = object.__new__(AutonomousCIRPipeline)
        pipeline.cfg = self.cfg
        pipeline.stage1_pool_size = 50
        pipeline.multi_reference_rrf = False
        pipeline.normalizer = QueryNormalizer()
        backbone = object.__new__(shared_qwen.QwenEmbeddingBackbone)
        backbone.encode_query = Mock(side_effect=AssertionError("Query already encoded"))
        pipeline.backbone = backbone
        gallery = np.zeros((2, backbone.embed_dim), dtype=np.float32)
        gallery[0, 0] = gallery[1, 1] = 1.0
        pipeline.index = OfflineVectorIndex(prefer_faiss=False)
        pipeline.index.build(["a", "b"], ["a.png", "b.png"], gallery)
        query = CIRQuery("q", ["a"], ["a.png"], "show a different image")
        record = pipeline.run_stage1(query, top_k=1, query_embedding=gallery[1])
        self.assertEqual(record.candidate_ids, ["b"])
        self.assertEqual(record.stage1_scores, [1.0])
        backbone.encode_query.assert_not_called()

    def test_splitter_only_uses_explicit_unambiguous_roles(self) -> None:
        text = "Use color from image 1 and keep the shape of the second photo and without stripes"
        result = split_conditions("query", text, ["red", "round"])
        self.assertEqual(result.status, "ok")
        self.assertEqual([c.reference_id for c in result.conditions], ["red", "round", None])
        self.assertTrue(result.conditions[-1].negated)
        for unsafe in ("Make it brighter", "Use image 1 or image 2", "Use image 1 and use image 4"):
            self.assertEqual(split_conditions("query", unsafe, ["red", "round"]).status, "ambiguous")

    def test_pipeline_calls_verifier_for_each_role_and_uses_holistic_when_ambiguous(self) -> None:
        pipeline = object.__new__(AutonomousCIRPipeline)
        pipeline.reranker_enabled = True
        pipeline.adaptive_gate_enabled = False
        pipeline.gate = None
        pipeline.reranker = Mock()
        pipeline.condition_verifier = ConditionVerifier(pipeline.reranker, self.cfg)
        pipeline.split_conditions = split_conditions
        record = Stage1Record(
            query_id="query", reference_ids=["red", "round"], reference_paths=["red.png", "round.png"],
            canonical_text="Use color from image 1 and keep shape from image 2",
            is_multi_image=True, has_negation=False, is_swap_or_remove=False, removed_concepts=[],
            candidate_ids=["a", "b"], candidate_paths=["a.png", "b.png"], stage1_scores=[0.7, 0.6],
            max_ref_sims=[0.1, 0.2], stage1_ms=1.0,
        )
        pipeline.reranker.score_candidates.side_effect = [
            np.asarray([0.9, 0.8]), np.asarray([0.9, 0.1]), np.asarray([0.9, 0.8])
        ]
        scores, count, route = pipeline.rerank_record(record)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(scores["a"], 0.9)
        self.assertAlmostEqual(scores["b"], (0.8 * 0.1 * 0.8) ** (1 / 3))
        self.assertTrue(route.endswith(":per_condition"))
        calls = pipeline.reranker.score_candidates.call_args_list
        self.assertEqual([calls[0].args[0], calls[1].args[0]], [["red.png"], ["round.png"]])

        pipeline.reranker.score_candidates.reset_mock(side_effect=True)
        pipeline.reranker.score_candidates.return_value = np.asarray([0.3, 0.7])
        record.canonical_text = "Use both images"
        scores, _, route = pipeline.rerank_record(record)
        self.assertEqual(scores, {"a": 0.3, "b": 0.7})
        self.assertTrue(route.endswith(":holistic"))
        pipeline.reranker.score_candidates.assert_called_once()


if __name__ == "__main__":
    unittest.main()
