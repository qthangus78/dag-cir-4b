from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))

from cir_candidate_generation import Completion
from cir_candidate_judge import original_label, parse_main
from cir_candidate_runtime import JudgeCalls, VisionCall, call_record, train_assets
from cir_candidate_sources import inspect_sourced_main, source_options, verify_sources


def check(cid: str, span: str, status: str, *, kind: str = "edit", evidence: str = "The truck is white.",
          reference: str = "", obstruction: str = "none", localized: bool = True) -> dict:
    return {"id": cid, "source_span": span, "kind": kind, "status": status, "evidence": evidence,
            "candidate_evidence": evidence, "reference_evidence": reference, "subject": "truck",
            "obstruction": obstruction, "localized": localized}


def judgment(text: str, checks: list[dict], logic: object) -> dict:
    return parse_main(json.dumps({"edit": "pass", "preserve": "pass", "near_match": True,
                                  "similarity_evidence": "Both show pickups.", "checks": checks, "logic": logic}), text)


class CandidateJudgingTests(unittest.TestCase):
    def test_sourced_checks_preserve_typo_and_allow_localized_failure(self) -> None:
        text = "exclude brocolli from contents"
        entries = source_options("cirr:train:1", text)
        row = {"id": "c1", "kind": "edit", "source_kind": "text", "source_id": entries[0]["source_id"],
               "status": "fail", "evidence": "Broccoli remains visible.", "subject": "broccoli", "localized": True}
        raw = json.dumps({"edit": "fail", "preserve": "pass", "near_match": True,
                          "similarity_evidence": "Both show the same kind of salad.", "checks": [row]})
        result, issues = inspect_sourced_main(raw, text, entries)
        self.assertEqual(issues, [])
        self.assertEqual(result["checks"][0]["source_span"], text)
        self.assertTrue(result["checks"][0]["localized"])
        self.assertEqual(original_label(result, text), "hard_negative")

    def test_sourced_validation_reports_wrong_query_id_and_missing_localized_together(self) -> None:
        text = "Change the collar to red."
        entries = source_options("cirr:train:1", text)
        bad_id = source_options("cirr:train:2", text)[0]["source_id"]
        raw = json.dumps({"edit": "fail", "preserve": "pass", "checks": [
            {"id": "c1", "kind": "edit", "source_kind": "text", "source_id": bad_id,
             "status": "fail", "evidence": "The collar is blue.", "subject": "dog"},
        ]})
        pair = {"pair_id": "pair", "query_id": "cirr:train:1", "modification": text}
        vision = VisionCall(pair, "main")
        judge = JudgeCalls(None, {}, {"image_cache_size": 8,
                                     "judge_sources": {pair["query_id"]: entries}}, Path("."))
        call = call_record("one", vision, judge.request(vision),
                           Completion(raw, 50, 40, "stop", 1.0), 900, entries)
        self.assertIsNone(call["result"])
        errors = {item["path"]: item["code"] for item in call["validation_errors"]}
        self.assertEqual(errors["checks[0].localized"], "missing")
        self.assertEqual(errors["checks[0].source_id"], "unknown_for_query")

    def test_implicit_preserve_requires_a_group_tied_to_the_modification(self) -> None:
        text = "Add more animals."
        entries = source_options("cirr:train:1", text)
        base = {"source_id": entries[0]["source_id"], "status": "pass", "localized": False, "subject": "animals",
                "evidence": "The reference animal group remains present."}
        edit = {**base, "id": "c1", "kind": "edit", "source_kind": "text", "evidence": "There are additional animals."}
        preserve = {**base, "id": "c2", "kind": "preserve", "source_kind": "reference_image",
                    "reference_evidence": "The original group contains pelicans."}
        obj = {"edit": "pass", "preserve": "pass", "checks": [edit, preserve]}
        result, issues = inspect_sourced_main(json.dumps(obj), text, entries)
        self.assertEqual(issues, [])
        self.assertEqual(result["checks"][1]["source_span"], "")
        self.assertEqual(result["checks"][1]["anchor_span"], text)
        preserve["subject"] = "white pelican"
        _, issues = inspect_sourced_main(json.dumps(obj), text, entries)
        self.assertIn("expected_indexed_reference_subject", {issue["code"] for issue in issues})
        obj["checks"] = [preserve]
        _, issues = inspect_sourced_main(json.dumps(obj), text, entries)
        self.assertTrue(any(issue["code"].startswith("uncovered_required_source:") for issue in issues))

    def test_source_preflight_rejects_missing_clauses_and_uses_audited_quotes(self) -> None:
        query = "cirr:train:1"
        text = "Make the truck red and keep the trailer."
        approved = {"status": "approved", "base_query_id": query, "modification": text, "checklist": {
            "requirements": [{"quote": "Make the truck red"}],
        }}
        entries = source_options(query, text, approved)
        self.assertEqual([entry["origin"] for entry in entries], ["verified_graph", "clause"])
        with self.assertRaisesRegex(ValueError, "Uncovered modification"):
            verify_sources(query, text, entries[:1])
        with self.assertRaisesRegex(ValueError, "Invalid source option"):
            verify_sources("cirr:train:2", text, entries)

    def test_reference_group_distinguishes_named_animals_from_a_pose(self) -> None:
        query = "cirr:train:1"
        self.assertEqual(source_options(query, "Show two extra panda cubs.")[0]["reference_group"], "panda cubs")
        self.assertNotIn("reference_group", source_options(query, "Add one more lying down.")[0])

    def test_any_respects_conjunctions_inside_alternatives(self) -> None:
        text = "Show a blue truck facing left or a red truck facing right."
        logic = {"any": [{"all": ["c1", "c2"]}, {"all": ["c3", "c4"]}]}
        rows = [check("c1", "blue", "fail"), check("c2", "facing left", "fail"),
                check("c3", "red", "pass"), check("c4", "facing right", "pass")]
        self.assertEqual(original_label(judgment(text, rows, logic), text), "positive")
        rows[3]["status"] = "uncertain"
        self.assertEqual(original_label(judgment(text, rows, logic), text), "uncertain")

    def test_one_concrete_failure_can_be_hard_negative(self) -> None:
        text = "Find a similar truck, but red."
        result = judgment(text, [check("c1", "similar truck", "pass", kind="preserve"),
                                 check("c2", "red", "fail")], {"all": ["c1", "c2"]})
        self.assertEqual(original_label(result, text), "hard_negative")
        result["checks"][1]["localized"] = False
        self.assertEqual(original_label(result, text), "negative")

    def test_comparison_requires_both_images(self) -> None:
        text = "Show fewer trucks."
        main = judgment(text, [check("c1", "fewer trucks", "pass", evidence="There are two trucks.")], "c1")
        self.assertEqual(original_label(main, text), "uncertain")

    def test_compact_evidence_and_implicit_conjunction(self) -> None:
        text = "Show a white truck with a black bed."
        conditions = [
            {**check("c1", "white truck", "pass"), "evidence": "White truck"},
            {**check("c2", "black bed", "pass"), "evidence": "Black bed"},
        ]
        checks = [{key: value for key, value in row.items()
                   if key not in {"candidate_evidence", "reference_evidence", "obstruction"}} for row in conditions]
        main = parse_main(json.dumps({"edit": "pass", "preserve": "pass", "checks": checks}), text)
        self.assertEqual(main["logic"], {"all": ["c1", "c2"]})
        self.assertEqual(original_label(main, text), "positive")
        self.assertEqual(main["checks"][0]["evidence"], "White truck")
        self.assertNotIn("candidate_evidence", main["checks"][0])
        self.assertNotIn("reference_evidence", main["checks"][0])

    def test_assets_resolve_only_verified_train_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            (local / "train").mkdir()
            (local / "cirr").mkdir()
            image = local / "train" / "image.png"
            image.touch()
            for root in (local, local / "cirr"):
                self.assertEqual(train_assets(root, {"img": "./train/image.png"}), {"img": image.resolve()})
                with self.assertRaises(ValueError):
                    train_assets(root, {"img": "./train/../dev/image.png"})
                with self.assertRaises(FileNotFoundError):
                    train_assets(root, {"img": "./train/missing.png"})
