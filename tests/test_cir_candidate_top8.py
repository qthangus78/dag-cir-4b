from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))

from build_cir_candidate_judge import SLUG, stage_resume
from cir_candidate_direct_rejudge import collect as collect_rejudge
from cir_candidate_generation import Completion
from cir_candidate_runtime import JudgeCalls
from cir_candidate_sources import SOURCE_PROMPT, source_options
from cir_candidate_top8 import DIRECT, DIRECT_EXAMPLES, collect, direct_request, direct_result, export
from cir_labels_core import read_json, rows, write_json


def completion(text: str, token: str | None = None, **probabilities: float) -> Completion:
    return Completion(text, 8, 100, "stop", .1, first_token_probabilities=probabilities,
                      first_token_text=token)


class FakeGenerator:
    def __init__(self, root: Path, first: dict, direct: dict):
        self.root = root
        self.first = first
        self.direct = direct
        self.calls = Counter()

    def generate(self, requests, *, focused: bool):
        for request in requests:
            assert not focused
            payload = request.messages[0]["content"][-1]["text"]
            if request.first_token_options:
                assert request.first_token_options == ("A", "B")
                assert len(list((self.root / "first_pass").glob("*.json"))) == len(self.first)
                assert "source_options" not in payload
                assert request.max_tokens == 900
                route, outputs = "direct", self.direct
            else:
                assert payload.startswith(SOURCE_PROMPT + "\n")
                assert request.max_tokens == 900
                route, outputs = "main", self.first
            self.calls[route, request.key] += 1
            yield request.key, outputs[request.key]


def setup(root: Path, direct: dict) -> tuple[JudgeCalls, FakeGenerator, list[dict]]:
    modification = "Change the collar to red."
    query = "cirr:train:1"
    sources = source_options(query, modification)

    def main(status: str, evidence: str, *, source_id: str = sources[0]["source_id"],
             near_match: bool = False) -> Completion:
        return completion(json.dumps({
            "edit": status, "preserve": "pass", "near_match": near_match,
            "similarity_evidence": "Both images show the same dog." if near_match else "",
            "checks": [{"id": "c1", "kind": "edit", "source_kind": "text", "source_id": source_id,
                        "status": status, "evidence": evidence, "subject": "dog", "localized": True}],
        }))

    first = {
        "valid": main("pass", "The collar is red."),
        "hard_negative": main("fail", "The collar is blue.", near_match=True),
        "uncertain": main("uncertain", "The collar is occluded."),
        "rejected": main("pass", "The collar is red.", source_id="wrong"),
        "malformed": completion("{"),
    }
    pairs = [{"pair_id": pid, "query_id": query, "reference_id": "ref", "candidate_id": pid,
              "modification": modification, "is_official_anchor": pid == "uncertain"} for pid in first]
    generator = FakeGenerator(root, first, direct)
    judge = JudgeCalls(generator, {}, {"image_cache_size": 8, "image_edge": 672, "main_tokens": 900,
                                      "direct_tokens": 900, "prompt_style": "compact",
                                      "judge_sources": {query: sources}}, root)
    judge.resized = lambda image_id: image_id
    write_json(root / "run_config.json", {"run_id": "test"})
    return judge, generator, pairs


class Top8CandidateTests(unittest.TestCase):
    def test_direct_few_shot_adds_examples_only_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            judge, _, pairs = setup(Path(folder), {})
            pair = pairs[0]
            baseline = direct_request(judge, pair)
            judge.config["direct_few_shot"] = True
            variant = direct_request(judge, pair)
        original = baseline.messages[0]["content"][-1]["text"]
        with_examples = variant.messages[0]["content"][-1]["text"]
        self.assertTrue(original.startswith(DIRECT + "\n"))
        self.assertNotIn(DIRECT_EXAMPLES, original)
        self.assertTrue(with_examples.startswith(DIRECT + "\n\n" + DIRECT_EXAMPLES + "\n"))
        self.assertEqual(with_examples.rsplit("\n", 1)[1], original.rsplit("\n", 1)[1])
        self.assertEqual(variant.messages[0]["content"][:-1], baseline.messages[0]["content"][:-1])
        self.assertEqual((variant.max_tokens, variant.first_token_options), (900, ("A", "B")))

    def test_capped_rejudge_uses_direct_only_and_preserves_both_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            previous = {"shard": "phuc-01", "direct": {"visual_label": "negative",
                        "finish_reason": "length", "generated_tokens": 96}}
            pair = {"pair_id": "selected", "reference_id": "ref", "candidate_id": "candidate",
                    "modification": "Make the collar blue.", "is_official_anchor": True}
            generator = FakeGenerator(root, {}, {"selected": completion("B\nThe collar is red.", "B", A=.2, B=.7)})
            judge = JudgeCalls(generator, {}, {"image_cache_size": 8, "image_edge": 672, "direct_tokens": 900,
                                              "prior_by_pair": {"selected": previous}}, root)
            judge.resized = lambda image_id: image_id
            completed, incomplete = collect_rejudge(judge, [pair])
            self.assertEqual(generator.calls, Counter({("direct", "selected"): 1}))
            self.assertEqual(incomplete, [])
            self.assertEqual(completed[0]["previous"], previous)
            self.assertEqual(completed[0]["visual_label"], "negative")
            self.assertEqual(completed[0]["proposed_label"], "positive")
            self.assertTrue(completed[0]["anchor_conflict"])
            self.assertEqual(collect_rejudge(judge, [pair]), (completed, []))
            self.assertEqual(generator.calls, Counter({("direct", "selected"): 1}))

    def test_one_source_call_and_one_direct_call_only_for_unresolved_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            judge, generator, pairs = setup(root, {
                "uncertain": completion("U\nThe collar is hidden.", "U", A=.25, B=.5),
                "rejected": completion("A: A red collar.", "A", A=.2, B=.2),
                "malformed": completion("B\nThe collar is blue.", "B", A=.8, B=.1),
            })
            output, metrics = collect(judge, pairs)
            by_id = {row["pair_id"]: row for row in output}
            self.assertEqual(generator.calls, Counter(
                [("main", row["pair_id"]) for row in pairs] +
                [("direct", pid) for pid in ("uncertain", "rejected", "malformed")]
            ))
            self.assertEqual(by_id["valid"]["proposed_label"], "positive")
            self.assertEqual(by_id["valid"]["checks"][0]["evidence"], "The collar is red.")
            self.assertEqual(by_id["hard_negative"]["proposed_label"], "hard_negative")
            unclear = by_id["uncertain"]
            self.assertEqual(unclear["checks"][0]["evidence"], "The collar is occluded.")
            self.assertEqual(unclear["direct"]["original_label"], "uncertain")
            self.assertEqual(unclear["visual_label"], "negative")
            self.assertEqual(unclear["proposed_label"], "positive")
            self.assertEqual(by_id["rejected"]["direct"]["original_label"], "positive")
            self.assertEqual(by_id["rejected"]["proposed_label"], "positive")
            self.assertEqual(by_id["malformed"]["proposed_label"], "negative")
            self.assertFalse(by_id["malformed"]["probability_fallback"])
            self.assertEqual(metrics["first_pass_valid_rate"], .6)
            self.assertEqual(metrics["direct_due_to_error"], 2)
            self.assertEqual(metrics["direct_due_to_uncertain"], 1)
            self.assertEqual(metrics["direct_probability_fallback_count"], 2)
            self.assertEqual(metrics["anchors_judged_negative_before_override"], 1)
            self.assertEqual(export(root, output, metrics)["status"], "complete")
            final = rows(root / "proposals.jsonl")
            self.assertEqual([row["pair_id"] for row in final], [pair["pair_id"] for pair in pairs])
            for row in final:
                self.assertIn(row["visual_label"], {"positive", "negative", "hard_negative"})
                self.assertIn(row["proposed_label"], {"positive", "negative", "hard_negative"})
                self.assertFalse(row["train_eligible"])
                self.assertFalse(row["valid_for_submission"])

    def test_resume_only_calls_incomplete_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            judge, generator, pairs = setup(root, {
                "uncertain": completion("A\nThe collar is red.", "A", A=.3),
                "rejected": completion("unknown", "unknown", A=.6, B=.2),
                "malformed": completion("B\nThe collar is blue.", "B", A=.3, B=.6),
            })
            partial, metrics = collect(judge, pairs)
            self.assertEqual(metrics["incomplete_pair_ids"], ["uncertain"])
            self.assertEqual(export(root, partial, metrics)["status"], "incomplete")
            self.assertFalse((root / "proposals.jsonl").exists())
            error = read_json(root / "direct_errors" / "uncertain.json")
            self.assertEqual(error["error"], "missing_or_invalid_first_token_probabilities")
            self.assertEqual(error["first_token_probabilities"], {"A": .3, "B": None})
            generator.calls.clear()
            generator.direct["uncertain"] = completion("U\nThe collar is hidden.", "U", A=.4, B=.1)
            final, metrics = collect(judge, pairs)
            self.assertEqual(generator.calls, Counter({("direct", "uncertain"): 1}))
            self.assertEqual(export(root, final, metrics)["status"], "complete")
            self.assertEqual(read_json(root / "direct_errors" / "uncertain.json"), error)

    def test_invalid_probabilities_are_checkpointable(self) -> None:
        invalid = ({"A": float("nan"), "B": .1}, {"A": -.2, "B": .1}, {"A": .8, "B": .8}, {})
        for probabilities in invalid:
            with self.subTest(probabilities=probabilities):
                result = direct_result(completion("U\nOccluded.", "U", **probabilities))
                self.assertIsNone(result["visual_label"])
                self.assertFalse(result["probability_fallback"])
                self.assertTrue(result["error"])
                json.dumps(result, allow_nan=False)

    def test_letter_in_decoded_response_must_be_the_first_generated_token(self) -> None:
        result = direct_result(completion("A\nThe collar is red.", "<special>", A=.05, B=.9))
        self.assertFalse(result["response_valid"])
        self.assertEqual(result["visual_label"], "negative")
        self.assertTrue(result["probability_fallback"])

    def test_resume_bundle_preserves_notebook_and_original_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original, destination = root / "original", root / "resume"
            slug = f"{SLUG}-thang-01"
            metadata = {"id": f"thngtrnnhquc/{slug}", "code_file": f"{slug}.ipynb",
                        "is_private": True, "enable_internet": False, "dataset_sources": ["anhngzv/cirr-cir"]}
            write_json(original / "kernel-metadata.json", metadata)
            code = b'{"cells": []}\n'
            (original / metadata["code_file"]).write_bytes(code)

            stage_resume(original, destination, ["thngtrnnhquc/checkpoints"])
            self.assertEqual((destination / metadata["code_file"]).read_bytes(), code)
            self.assertEqual(read_json(original / "kernel-metadata.json"), metadata)
            self.assertEqual(read_json(destination / "kernel-metadata.json"),
                             {**metadata, "dataset_sources": ["anhngzv/cirr-cir", "thngtrnnhquc/checkpoints"]})
