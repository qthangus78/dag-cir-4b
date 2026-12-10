from __future__ import annotations

import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_cirr_teacher import PROMPTS, annotated_pairs, digest_pairs, judge_with_retries, messages_for, parameter_devices, parse_judgment, summarize
from verify_teacher_snapshot import sha256, verify_snapshot
from src.data.schemas import CIRQuery, CorpusItem, RelevanceJudgment


class TestTeacherBenchmark(unittest.TestCase):
    def test_schema_retry_preserves_history_and_never_uses_known_labels(self) -> None:
        valid = json.dumps({"label": "positive", "checks": [{"condition": "red", "status": "satisfied", "evidence": "red"}]})
        calls = []
        def generate(pair, attempt):
            calls.append(attempt)
            return ("invalid JSON" if attempt == 0 else valid), {"generated_tokens": 10}
        result = judge_with_retries(generate, {"known_label": "negative"}, 1)
        self.assertEqual(calls, [0, 1])
        self.assertEqual(result["judgment"]["label"], "positive")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(result["total_generated_tokens"], 20)
        self.assertIsNotNone(result["attempts"][0]["schema_error"])
        self.assertIsNone(result["schema_error"])
        stopped = judge_with_retries(generate, {}, 0)
        self.assertEqual(stopped["judgment"]["label"], "unknown")

    def test_valid_unknown_is_not_retried_and_failures_remain_unknown(self) -> None:
        raw = json.dumps({"label": "unknown", "checks": [{"condition": "silk", "status": "uncertain", "evidence": "not visible"}]})
        calls = []
        def generate(pair, attempt):
            calls.append(attempt)
            return raw, {"generated_tokens": 8}
        self.assertEqual(judge_with_retries(generate, {}, 2)["judgment"]["label"], "unknown")
        self.assertEqual(calls, [0])
        failed = judge_with_retries(lambda p,a: ("broken", {"generated_tokens": 2}), {}, 1)
        self.assertEqual(len(failed["attempts"]), 2)
        self.assertEqual(failed["judgment"]["label"], "unknown")
        with self.assertRaises(ValueError):
            judge_with_retries(generate, {}, -1)

    def test_placement_checks_real_parameters_without_optional_hf_attribute(self) -> None:
        model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cuda:0"),
                                                        SimpleNamespace(device="cuda:1")]))
        self.assertEqual(set(parameter_devices(model).values()), {"cuda:0", "cuda:1"})
        model.parameters = lambda: iter([SimpleNamespace(device="cpu")])
        with self.assertRaises(RuntimeError):
            parameter_devices(model)

    def test_entrypoint_rejects_pinpoint_before_model_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/benchmark_cirr_teacher.py"),
                                     "--data-dir", str(Path(directory) / "pinpoint"),
                                     "--output-dir", str(Path(directory) / "out")], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PinPointTrainingViolationError", result.stderr)
            self.assertFalse((Path(directory) / "out").exists())

    def test_judgment_requires_consistent_conditions_and_evidence(self) -> None:
        item = {"label": "positive", "checks": [{"condition": "red", "status": "satisfied", "evidence": "red coat"}]}
        self.assertEqual(parse_judgment(json.dumps(item))["label"], "positive")
        item["checks"][0]["status"] = "uncertain"
        with self.assertRaises(ValueError):
            parse_judgment(json.dumps(item))
        item["label"] = "negative"
        with self.assertRaises(ValueError):
            parse_judgment(json.dumps(item))
        item["checks"][0]["status"] = "violated"
        self.assertEqual(parse_judgment(json.dumps(item))["label"], "negative")
        for raw in ('[]', '{"label":"positive","checks":[]}', 'not JSON'):
            with self.assertRaises(ValueError):
                parse_judgment(raw)

    def test_metrics_count_abstentions_and_do_not_invent_precision(self) -> None:
        rows = [{"known_label": "positive", "judgment": {"label": "positive"}},
                {"known_label": "negative", "judgment": {"label": "positive"}},
                {"known_label": "positive", "judgment": {"label": "unknown"}, "schema_error": "truncated"},
                {"known_label": "negative", "judgment": {"label": "negative"}}]
        result = summarize(rows)
        self.assertEqual(result["positive_precision"], 0.5)
        self.assertEqual(result["positive_recall_including_abstentions"], 0.5)
        self.assertEqual(result["coverage"], 0.75)
        self.assertEqual(result["accuracy_all_including_abstentions"], 0.5)
        self.assertEqual(result["accuracy_decided"], 2 / 3)
        self.assertEqual(result["schema_errors"], 1)
        self.assertIsNone(summarize([])["positive_precision"])

    def test_sampling_only_explicit_annotations_and_prompt_hides_labels_ids(self) -> None:
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("ref", "pos", "neg", "unjudged"):
                Image.new("RGB", (32, 32)).save(root / f"{name}.png")
            query = CIRQuery("SECRET_QUERY_ID", ["SECRET_REF_ID"], [str(root / "ref.png")], "make it red")
            dataset = SimpleNamespace(queries=[query], corpus=[CorpusItem(name, str(root / f"{name}.png"))
                                      for name in ("ref", "pos", "neg", "unjudged")],
                                      qrels={query.query_id: RelevanceJudgment(query.query_id, {"pos"}, {"neg"})})
            pairs = annotated_pairs(dataset, 1, 419)
            self.assertEqual({p["candidate_id"] for p in pairs}, {"pos", "neg"})
            self.assertEqual(pairs, annotated_pairs(dataset, 1, 419))
            self.assertEqual({p["known_label_source"] for p in pairs}, {"cirr_target_hard", "cirr_group_distractor_protocol"})
            historical = [{k: v for k, v in p.items() if k != "known_label_source"} for p in pairs]
            self.assertEqual(digest_pairs(pairs), digest_pairs(historical))
            texts = " ".join(c.get("text", "") for c in messages_for(pairs[0])[0]["content"])
            self.assertNotIn("SECRET_QUERY_ID", texts)
            self.assertNotIn("SECRET_REF_ID", texts)
            self.assertIn("make it red", texts)
            changed = {**pairs[0], "known_label": "SECRET_LABEL", "candidate_id": "SECRET_CANDIDATE"}
            v2 = " ".join(c.get("text", "") for c in messages_for(changed, "cir-condition-judge-v2")[0]["content"])
            self.assertNotIn("SECRET_LABEL", v2)
            self.assertNotIn("SECRET_CANDIDATE", v2)
            self.assertIn("EVERY explicit requirement", v2)
            self.assertIn("Do not invent extra requirements", v2)
            self.assertNotIn("at most three", v2)
            self.assertIn("at most three", PROMPTS["cir-condition-judge-v1"])
            with self.assertRaises(ValueError):
                annotated_pairs(dataset, 0, 419)

    def test_snapshot_integrity_identity_and_required_shards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = {"model": "Qwen/test", "revision": "a" * 40, "license": "Apache-2.0", "architecture_parameters": 1}
            for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json", "weights.safetensors"):
                (root / name).write_text("{}")
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"layer": "weights.safetensors"}}))
            files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in root.iterdir()}
            manifest = {**profile, "files": files}
            (root / "teacher_snapshot.json").write_text(json.dumps(manifest))
            verify_snapshot(root, profile)
            del manifest["files"]["tokenizer_config.json"]
            (root / "teacher_snapshot.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_snapshot(root, profile)
            manifest["files"]["tokenizer_config.json"] = files["config.json"].copy()
            (root / "teacher_snapshot.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_snapshot(root, {**profile, "revision": "b" * 40})
            (root / "weights.safetensors").write_text("corrupt")
            with self.assertRaises(ValueError):
                verify_snapshot(root, profile)
            (root / "weights.safetensors").write_text("{}")
            del manifest["files"]["weights.safetensors"]
            (root / "teacher_snapshot.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                verify_snapshot(root, profile)


if __name__ == "__main__":
    unittest.main()
