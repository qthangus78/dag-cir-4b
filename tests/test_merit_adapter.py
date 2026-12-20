"""Shared Qwen Stage-2 adapter integration without downloading model weights."""

from __future__ import annotations

from contextlib import redirect_stderr
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_retrieval
from src.models.merit_adapter import load_adapter, read_adapter
from src.models.param_auditor import PipelineComplianceAuditor
from src.models.shared_qwen import RERANKER_MODEL
from src.pipeline.cir_pipeline import AutonomousCIRPipeline


class AdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.config = dict(base_model_name_or_path=RERANKER_MODEL, peft_type="LORA", bias="none",
                           target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
                           r=1, lora_alpha=1, lora_dropout=0.0)
        self.settings = self.folder / "adapter_config.json"
        self.settings.write_text(json.dumps(self.config))
        self.weights = self.folder / "adapter_model.safetensors"
        self.weights.write_bytes(b"test")
        self.args = ["--data-dir", "data/CIRR", "--lora-adapter", str(self.folder)]

    def test_cli_rejects_wrong_mode_and_missing_weights(self) -> None:
        self.assertIsNone(run_retrieval._parse_args(self.args[:2]).lora_adapter)
        for extra in (["--phase", "rerank"], ["--phase", "fuse"], ["--allow-fallback"],
                      ["--dataset-type", "pinpoint"], ["--final-pinpoint-eval"]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run_retrieval._parse_args(self.args + extra)
        self.weights.unlink()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            run_retrieval._parse_args(self.args)

    def test_cli_forwards_adapter_and_marks_research_output(self) -> None:
        with (patch.object(run_retrieval, "_load_dataset") as dataset,
              patch.object(run_retrieval, "AutonomousCIRPipeline") as factory,
              patch.object(run_retrieval, "_finalize") as export,
              patch.object(run_retrieval, "_run_config", return_value={})):
            dataset.return_value.queries = []
            pipeline = factory.return_value
            pipeline.fallback_components = []
            pipeline.retrieve_batch.return_value = [], {"model_mode": {}}
            run_retrieval.main(self.args)
            self.assertEqual(factory.call_args.kwargs["lora_adapter"], self.folder)
            self.assertEqual(export.call_args.args[-1], "LORA")
            self.assertEqual(export.call_args.args[-2], Path("outputs/merit_lora_eval"))
            self.assertFalse(export.call_args.args[1]["model_mode"]["valid_for_submission"])

    def test_strict_and_private_decoder_only(self) -> None:
        with self.assertRaisesRegex(ValueError, "strict"):
            AutonomousCIRPipeline(lora_adapter=self.folder)
        for key, value in (("target_modules", "visual"), ("base_model_name_or_path", "wrong"),
                           ("modules_to_save", ["lm_head"]), ("use_dora", True), ("revision", "other")):
            self.settings.write_text(json.dumps({**self.config, key: value}))
            with self.assertRaises(ValueError):
                read_adapter(self.folder)

    @unittest.skipUnless(find_spec("peft") and find_spec("torch"), "Optional PEFT stack unavailable")
    def test_active_decoder_weights_and_exact_count(self) -> None:
        import torch
        from torch import nn
        from safetensors.torch import save

        def make_base() -> nn.Module:
            base = nn.Module()
            base.model = nn.Module()
            base.model.visual = nn.Linear(2, 2)
            base.model.language_model = nn.Module()
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(2, 2, bias=False)
            layer.self_attn.v_proj = nn.Linear(2, 2, bias=False)
            base.model.language_model.layers = nn.ModuleList([layer])
            return base

        state = {f"base_model.model.model.language_model.layers.0.self_attn.{proj}.lora_{ab}.weight":
                 torch.ones(shape) for proj in ("q_proj", "v_proj") for ab, shape in (("A", (1, 2)), ("B", (2, 1)))}
        self.weights.write_bytes(save(state))
        config, weights, info = read_adapter(self.folder)
        self.assertEqual(info["adapter_model_sha256"], sha256(weights).hexdigest())
        base = make_base()
        trunk = base.model
        shared = trunk.visual
        attn = trunk.language_model.layers[0].self_attn
        x = torch.ones(1, 2)
        original = attn.q_proj(x).detach()
        audit = PipelineComplianceAuditor()
        adapter = load_adapter(base, audit, config, weights)
        self.assertFalse(adapter.training)
        self.assertIs(trunk.visual, shared)
        torch.testing.assert_close(attn.q_proj(x), original + 2)
        self.assertEqual(audit.verify_all()["total_parameters"], 8)
        state.pop(next(iter(state)))
        with self.assertRaisesRegex(ValueError, "Missing"):
            load_adapter(make_base(), audit, config, save(state))
