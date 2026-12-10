"""Contract tests for the isolated validation comparison runner."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import tempfile
import unittest

import numpy as np
import yaml

from pipeline_lab.run import audit_specs, rrf, select_queries, top_ids, verify_source
from src.data.schemas import CIRQuery
from src.models.param_auditor import ParameterBudgetExceededError


class TestPipelineLab(unittest.TestCase):
    def test_frozen_source_and_config_are_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            source = Path("pipeline_lab/run.py")
            (out / "suite.yaml").write_text("seed: 419", encoding="utf-8")
            provenance = {"source_sha256": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
                          "config_sha256": hashlib.sha256((out / "suite.yaml").read_bytes()).hexdigest()}
            (out / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            verify_source(out)
            provenance["source_sha256"][str(source)] = "wrong"
            (out / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source(out)
            (out / "suite.yaml").write_text("seed: 420", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source(out)

    def test_fixed_selection_does_not_depend_on_input_order(self) -> None:
        queries = [CIRQuery(str(i), ["ref"], ["image"], "blue") for i in range(10)]
        left = select_queries(queries, 419, 4)
        right = select_queries(list(reversed(queries)), 419, 4)
        self.assertEqual([q.query_id for q in left], [q.query_id for q in right])
        self.assertEqual(len(select_queries(queries, 419, 0)), 10)

    def test_search_excludes_reference_and_preserves_ties(self) -> None:
        self.assertEqual(top_ids(["r", "a", "b"], np.array([1, .7, .7]), ["r"], 50), [1, 2])

    def test_rrf_union_and_duplicate_votes(self) -> None:
        rows = [{"query_id": "q", "ids": ["a", "b"]},
                {"query_id": "q", "ids": ["c", "b"]}]
        result = rrf(rows, 60, 3)
        self.assertEqual(result["ids"], ["b", "a", "c"])
        self.assertAlmostEqual(result["scores"][0], 2 / 62)

    def test_all_registered_budgets_fit_and_two_qwens_fail(self) -> None:
        cfg = yaml.safe_load(Path("pipeline_lab/suite.yaml").read_text(encoding="utf-8"))
        for names in cfg["pipelines"].values():
            self.assertLessEqual(audit_specs(cfg, names).total_parameters, 4_000_000_000)
        cfg["models"]["bge"]["parameters"] = 2127532032
        with self.assertRaises(ParameterBudgetExceededError):
            audit_specs(cfg, ["bge"])


if __name__ == "__main__":
    unittest.main()
