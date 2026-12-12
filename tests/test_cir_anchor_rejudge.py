from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))

from build_cir_anchor_rejudge import difficulty
from cir_anchor_rejudge import blind_direct_verdict, collect, compile_checks, evidence_verdict, verdict
from cir_candidate_generation import Completion
from cir_candidate_runtime import pair_record


CHECK = {"quote": "three dogs", "question": "How many dogs are visible?", "type": "count",
         "expected": 3, "reference": False}


def completed(payload: dict, finish: str = "stop") -> Completion:
    return Completion(json.dumps(payload), 20, 80, finish, 0.1)


def observed(count: int, *, complete: bool = True) -> Completion:
    return completed({"observations": [{"id": 1, "value": count, "complete": complete,
                                        "evidence": f"{count} different dogs are visible"}]})


def direct_output(label: str, finish: str = "stop", *, issue: str = "") -> Completion:
    observation = '"three dogs" — A fourth dog appears beside the bench.' if label == "B" else (
        '"three dogs" — Three adult dogs are visible.' if label == "A" else
        '"three dogs" — The bench hides the animal behind it.'
    )
    text = f"{label}\n{observation}" + (f"\n{issue}" if issue else "")
    return Completion(text, 20, 80, finish, 0.1)


def evidence_output(*, resolved: bool, full_caption_match: bool = True) -> Completion:
    return completed({
        "observations": [{"id": 1, "value": 3, "complete": True, "evidence": "Three distinct dogs are visible."}],
        "caption_match": {"value": full_caption_match, "evidence": "Three dogs stand on the ground."},
        "prior_issue": {"status": "resolved" if resolved else "uncertain", "evidence": (
            "The fourth shape is a statue on a square stone base beside the bench." if resolved else
            "I still cannot identify the shape next to the bench."
        )},
    })


class FakeGenerator:
    def __init__(self, outputs: dict[str, list[Completion]]) -> None:
        self.outputs = {key: iter(responses) for key, responses in outputs.items()}
        self.calls = []

    def generate(self, requests, *, focused: bool):
        for request in requests:
            prompt = request.messages[0]["content"][-1]["text"]
            payload = json.loads(prompt.rsplit("\n", 1)[-1])
            mode = "compile" if not request.image_ids else "evidence" if "questions" in payload else "direct"
            self.calls.append((request.key, mode, payload, request.image_ids))
            if request.image_ids and (len(request.image_ids) != 2 or any(
                term in prompt for term in ('"expected"', "target_hard", "rerank_rank", "anchor_conflict")
            )):
                raise AssertionError("Expected answers and retrieval metadata must stay out of observation prompts")
            responses = self.outputs.get(request.key)
            if responses is None and mode != "direct":
                raise AssertionError(f"Unexpected {mode} call: {request.key}")
            yield request.key, next(responses) if responses is not None else direct_output("B")


class TestAnchorRejudge(unittest.TestCase):
    def test_count_requires_grounded_requirement_and_complete_evidence(self) -> None:
        self.assertEqual(compile_checks("Show three dogs.", completed({"checks": [CHECK]})), [CHECK])
        self.assertEqual(compile_checks("Show three dogs.", completed({"checks": [{**CHECK, "expected": 4}]})), [])
        self.assertEqual(verdict([CHECK], observed(3))["label"], "positive")
        self.assertEqual(verdict([CHECK], observed(2, complete=False))["label"], "uncertain")
        self.assertEqual(verdict([CHECK], observed(4, complete=False))["label"], "negative")
        self.assertEqual(verdict([CHECK], completed({}, "length"))["label"], "uncertain")
        caption = "Show three dogs."
        self.assertEqual(blind_direct_verdict(direct_output("U"), caption)["label"], "uncertain")
        self.assertEqual(blind_direct_verdict(direct_output("A", "length"), caption)["label"], "uncertain")
        self.assertEqual(blind_direct_verdict(completed({"invalid": True}), caption)["label"], "uncertain")
        self.assertEqual(blind_direct_verdict(direct_output("A"), "Show three cats.")["label"], "uncertain")
        self.assertEqual(blind_direct_verdict(direct_output("A"), caption, has_issue=True)["label"], "uncertain")
        self.assertEqual(evidence_verdict([CHECK], evidence_output(resolved=False), has_issue=True)["label"], "uncertain")
        self.assertEqual(evidence_verdict([CHECK], evidence_output(resolved=True), has_issue=True)["label"], "positive")
        self.assertEqual(evidence_verdict([CHECK], evidence_output(resolved=True, full_caption_match=False),
                                          has_issue=True)["label"], "uncertain")

    def test_retries_stop_on_success_and_mask_exhausted_query(self) -> None:
        cohort, pairs = [], []
        names = ("easy", "recover", "disputed", "compile-failed", "pending", "pending-in-shortlist")
        for name in names:
            case = {"base_query_id": f"cirr:train:{name}", "img_set_id": name, "reference_id": "ref",
                    "modification": "Show three dogs.", "anchor_id": f"{name}-target",
                    "cohort_reason": "previous_32b_anchor_negative"}
            cohort.append(case)
            for i in range(8):
                is_anchor = i == 0 and name != "pending"
                image_id = case["anchor_id"] if is_anchor else f"{name}-candidate-{i}"
                pairs.append(pair_record(case, image_id, {"is_official_anchor": is_anchor}, "shortlist"))
        probe = pair_record(cohort[4], cohort[4]["anchor_id"], {"is_official_anchor": True}, "anchor_probe")
        anchors = {name: probe["pair_id"] if name == "pending" else pairs[8 * i]["pair_id"]
                   for i, name in enumerate(names)}
        valid_spec = completed({"checks": [CHECK]})
        generator = FakeGenerator({
            anchors["easy"]: [direct_output("A")],
            anchors["recover"]: [direct_output("B"), evidence_output(resolved=True)],
            anchors["disputed"]: [direct_output("B"), evidence_output(resolved=False), evidence_output(resolved=True)],
            anchors["compile-failed"]: [completed({"invalid": True}), direct_output("U"), direct_output(
                "A", issue="resolved — The clearer view shows a stone base below the statue behind the bench."
            )],
            anchors["pending"]: [direct_output("U"), evidence_output(resolved=False),
                                  evidence_output(resolved=False), direct_output("U", issue="uncertain — The bench blocks it.")],
            anchors["pending-in-shortlist"]: [direct_output("B"), observed(4),
                                              direct_output("B"), direct_output("B")],
            **{f"cirr-train-{name}": [valid_spec] for name in ("recover", "disputed", "pending", "pending-in-shortlist")},
            "cirr-train-compile-failed": [completed({"invalid": True})],
        })
        config = {"cohort": cohort, "image_cache_size": 4, "image_edge": 672, "retry_edge": 896,
                  "compile_tokens": 300, "observe_tokens": 300, "max_anchor_retries": 3}
        assets = {row["candidate_id"]: Path("fixture") for row in [*pairs, probe]}
        assets["ref"] = Path("fixture")
        with (TemporaryDirectory() as temp, patch("cir_anchor_rejudge.open_image", return_value=object()),
              patch("cir_anchor_rejudge.resize_image", side_effect=lambda image, _: image)):
            proposals, queries = collect(config, pairs, assets, generator, Path(temp))
            again = collect(config, pairs, assets, generator, Path(temp))
        self.assertEqual(again, (proposals, queries))
        modes = [tuple(step["mode"] for step in row["attempts"]) for row in queries]
        self.assertEqual(modes, [
            ("direct",), ("direct", "evidence"), ("direct", "evidence", "evidence"),
            ("direct", "direct", "direct"), ("direct", "evidence", "evidence", "direct"),
            ("direct", "evidence", "direct", "direct"),
        ])
        self.assertEqual(queries[2]["attempts"][1]["label"], "uncertain")
        self.assertEqual([row["needs_review"] for row in queries], [False] * 4 + [True, True])
        self.assertFalse(queries[4]["anchor_in_shortlist"])
        self.assertEqual((queries[4]["anchor_candidate_id"], queries[4]["anchor_proposed_label"]),
                         ("pending-target", "positive"))
        self.assertEqual([row["candidate_mode"] for row in queries], ["direct"] * 4 + ["pending_review"] * 2)
        self.assertEqual(len(proposals), 8 * len(names))
        self.assertEqual(proposals[0]["proposed_label"], "positive")
        self.assertEqual(proposals[1]["proposed_label"], "negative")
        pending_anchor = proposals[40]
        self.assertEqual((pending_anchor["visual_label"], pending_anchor["proposed_label"]), ("negative", "positive"))
        self.assertTrue(pending_anchor["manual_review"] and pending_anchor["anchor_conflict"])
        self.assertTrue(all(row["observation"] is None and row["proposed_label"] == "uncertain"
                            and row["exclude_from_negative"] for row in proposals[32:] if not row["is_official_anchor"]))
        compiles = [key for key, mode, _, _ in generator.calls if mode == "compile"]
        self.assertEqual(compiles, [f"cirr-train-{name}" for name in names[1:]])
        candidate_calls = [call for call in generator.calls if call[3] and call[0] not in anchors.values()]
        self.assertEqual(len(candidate_calls), 28)
        self.assertTrue(all(mode == "direct" and set(payload) == {"modification"}
                            for _, mode, payload, _ in candidate_calls))
        self.assertTrue(any(mode == "evidence" and "fourth dog" in payload.get("prior_observation", "")
                            for _, mode, payload, _ in generator.calls))
        self.assertTrue(any(key == anchors["disputed"] and mode == "evidence" and "896" in ids[-1]
                            for key, mode, _, ids in generator.calls))

    def test_difficulty_uses_both_ranks_and_distinguishes_upstream_miss(self) -> None:
        ranked = [{"image_id": "other", "s1_rank": 1, "rerank_rank": 1, "rerank_score": 0.8},
                  {"image_id": "anchor", "s1_rank": 12, "rerank_rank": 2, "rerank_score": 0.7}]
        key, row = difficulty(ranked, "anchor")
        miss, missing = difficulty(ranked, "absent")
        self.assertEqual(row["category"], "disagree_at_top8")
        self.assertEqual((row["s1_target_rank"], row["reranker_target_rank_within_s1"]), (12, 2))
        self.assertAlmostEqual(row["reranker_best_other_minus_target"], 0.1)
        self.assertLess(miss, key)
        self.assertIsNone(missing["reranker_target_rank_within_s1"])
