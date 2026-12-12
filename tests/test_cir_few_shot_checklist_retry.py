from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))

from cir_candidate_runtime import pair_record
from cir_few_shot_checklist_retry import anchor_records, collect


class TestFewShotChecklistRetry(TestCase):
    def test_retries_raw_negatives_and_keeps_probes_out_of_the_shortlist(self) -> None:
        names = ("positive", "recover", "exhausted", "unresolved")
        cohort = [
            {
                "base_query_id": f"cirr:train:{index}", "img_set_id": index, "anchor_id": f"target-{name}",
                "reference_id": f"ref-{name}", "modification": "Add one more dog.",
            }
            for index, name in enumerate(names)
        ]
        pairs = [
            pair_record(case, f"candidate-{name}-{slot}" if name == "recover" or slot != 0 else case["anchor_id"],
                        {"selection_slot": slot + 1}, "shortlist")
            for name, case in zip(names, cohort, strict=True) for slot in range(8)
        ]
        positive_id, recovered_id, exhausted_id, unresolved_id = [case["base_query_id"] for case in cohort]
        anchors = anchor_records(cohort, pairs)
        probe = anchors[recovered_id]
        self.assertEqual(probe["selection"]["origin"], "anchor_probe")
        self.assertNotIn(probe, pairs)
        generator = SimpleNamespace(retry_oom=False)
        config = {"cohort": cohort, "image_cache_size": 1, "checklist_retry": {"retry_oom": True}}

        def initial(_judge, initial_pairs):
            self.assertFalse(generator.retry_oom)
            expected = [*pairs[:16], probe, *pairs[16:]]
            self.assertEqual([pair["pair_id"] for pair in initial_pairs], [pair["pair_id"] for pair in expected])
            self.assertEqual([pair for pair in initial_pairs if not pair["in_retrieval_top8"]],
                             [{**probe, "in_retrieval_top8": False}])
            rows = []
            for pair in initial_pairs:
                qid = pair["query_id"]
                if pair["is_official_anchor"] and qid == unresolved_id:
                    continue
                label = {recovered_id: "negative", exhausted_id: "hard_negative"}.get(qid, "positive")
                rows.append({**pair, "visual_label": label, "proposed_label": "positive",
                             "direct": {"visual_label": label} if qid == recovered_id else None})
            return rows, {"incomplete_pair_ids": [anchors[unresolved_id]["pair_id"]]}

        def checklist(retry_config, retry_pairs, _assets, current_generator, root):
            self.assertEqual(retry_config["cohort"], cohort[1:3])
            self.assertEqual(retry_config["cohort_size"], 2)
            self.assertEqual(retry_pairs, pairs[8:24])
            self.assertTrue(current_generator.retry_oom)
            self.assertEqual(root.name, "checklist_retry")
            return (
                [{**row, "visual_label": "negative"} for row in retry_pairs],
                [{"query_id": recovered_id, "anchor_final_label": "positive", "anchor_pair_id": probe["pair_id"],
                  "cohort_reason": "fresh", "attempts": [{"label": "positive", "attempt": 0}]},
                 {"query_id": exhausted_id, "anchor_final_label": "negative"}],
            )

        with TemporaryDirectory() as directory, patch("cir_few_shot_checklist_retry.collect_few_shot", initial):
            files, summary = collect(config, pairs, {}, generator, Path(directory), checklist)

        self.assertFalse(generator.retry_oom)
        self.assertEqual(summary["checklist_retry_query_count"], 2)
        self.assertEqual(summary["anchor_probe_count"], 1)
        queries = {row["query_id"]: row for row in files["queries.jsonl"]}
        self.assertEqual(queries[recovered_id]["anchor_initial_route"], "direct_fallback")
        self.assertEqual(queries[positive_id]["anchor_initial_route"], "source_id")
        self.assertEqual(queries[unresolved_id]["anchor_initial_label"], "uncertain")
        self.assertFalse(queries[unresolved_id]["checklist_retry_triggered"])
        self.assertFalse(queries[recovered_id]["needs_review"])
        self.assertTrue(queries[exhausted_id]["needs_review"])
        exported = {row["pair_id"]: row for row in files["proposals.jsonl"]}
        self.assertEqual(exported.keys(), {row["pair_id"] for row in [*pairs, probe]})
        self.assertEqual(summary["review_pair_count"], len(pairs) + 1)
        self.assertEqual(queries[recovered_id]["review_candidate_count"], 9)
        self.assertFalse(queries[recovered_id]["anchor_in_shortlist"])
        self.assertEqual(queries[recovered_id]["anchor_review_slot"], 9)
        self.assertEqual(queries[positive_id]["review_candidate_count"], 8)
        self.assertTrue(queries[positive_id]["anchor_in_shortlist"])
        self.assertFalse(exported[probe["pair_id"]]["in_retrieval_top8"])
        self.assertEqual(exported[probe["pair_id"]]["baseline_visual_label"], "negative")
        self.assertEqual(exported[probe["pair_id"]]["visual_label"], "positive")
        self.assertEqual([row["pair_id"] for row in files["checklist_retry_proposals.jsonl"]
                          if not row["in_retrieval_top8"]], [probe["pair_id"]])
        self.assertFalse(any(row["positive_pair_id"] == probe["pair_id"]
                             for row in files["ranking_proposals.jsonl"]))
        self.assertEqual(exported[anchors[exhausted_id]["pair_id"]]["proposed_label"], "positive")
        self.assertEqual({row["proposed_label"] for row in exported.values()
                          if row["query_id"] in (exhausted_id, unresolved_id) and not row["is_official_anchor"]},
                         {"uncertain"})
        self.assertEqual({row["proposed_label"] for row in exported.values() if row["query_id"] == recovered_id and row["in_retrieval_top8"]},
                         {"negative"})
        self.assertTrue(all(not row["train_eligible"] and not row["valid_for_submission"]
                            for row in exported.values()))

    def test_skips_checklist_when_few_shot_confirms_the_anchor(self) -> None:
        case = {"base_query_id": "cirr:train:0", "img_set_id": 0, "anchor_id": "target",
                "reference_id": "reference", "modification": "Show a dog."}
        anchor = pair_record(case, "target", {"selection_slot": 1}, "shortlist")
        baseline = {**anchor, "visual_label": "positive", "direct": None}
        checklist = Mock()
        config = {"cohort": [case], "image_cache_size": 1}
        with TemporaryDirectory() as directory, patch(
                "cir_few_shot_checklist_retry.collect_few_shot", return_value=([baseline], {})):
            files, summary = collect(config, [anchor], {}, SimpleNamespace(), Path(directory), checklist)
        checklist.assert_not_called()
        self.assertEqual(summary["checklist_retry_query_count"], 0)
        self.assertEqual(files["proposals.jsonl"][0]["judge_stage"], "few_shot_top8")
