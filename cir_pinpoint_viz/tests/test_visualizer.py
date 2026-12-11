"""Unit tests for the standalone CIR & PinPoint Visual Analytics Studio."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from cir_pinpoint_viz.data_loader import discover_datasets, get_dataset
from cir_pinpoint_viz.metrics import (
    aggregate_metrics,
    average_precision_at_k,
    compare_two_runs,
    evaluate_single_query,
)
from cir_pinpoint_viz.runs_loader import discover_runs
from cir_pinpoint_viz.server import app


class VisualizerTests(unittest.TestCase):
    def test_metrics_and_comparison(self) -> None:
        pos = {"a", "b"}
        neg = {"n1"}
        rec_a = evaluate_single_query("q1", ["n1", "a", "x", "b"], pos, neg, stage1_ids=["x", "n1", "a", "b"])
        rec_b = evaluate_single_query("q1", ["a", "b", "n1", "x"], pos, neg, stage1_ids=["x", "n1", "a", "b"])
        self.assertGreater(rec_b.ap10, rec_a.ap10)
        self.assertEqual(rec_a.neg10_count, 1)
        self.assertEqual(rec_b.first_pos_rank, 1)
        self.assertEqual(rec_b.rank_gain, 2)  # Stage1 #3 -> Final #1

        agg = aggregate_metrics([rec_b], base_query_map={"q1": "g1"})
        self.assertAlmostEqual(agg["mAP@10"], 1.0, places=4)
        # 2 positives -> Recall@1 = 0.5, weighted Recall = 0.85, harmonic mean = 2*1*0.85/1.85
        self.assertAlmostEqual(agg["Overall_Score"], 0.91892, places=4)

        cmp_res = compare_two_runs(
            {"q1": rec_a},
            {"q1": rec_b},
            {"q1": ["n1", "a", "x", "b"]},
            {"q1": ["a", "b", "n1", "x"]},
            {"q1": pos},
            {"q1": {"instruction": "test", "query_category": "Cat", "is_multi_image": False}},
        )
        self.assertEqual(cmp_res["outcomes"]["b_wins"], 1)
        self.assertGreater(cmp_res["deltas"]["mAP@10"], 0)

    def test_demo_and_discovered_datasets_via_api(self) -> None:
        datasets = discover_datasets()
        self.assertIn("demo", datasets)

        client = TestClient(app)
        res = client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["read_only"])

        ov = client.get("/api/datasets/demo/overview")
        self.assertEqual(ov.status_code, 200)
        self.assertGreaterEqual(ov.json()["stats"]["num_queries"], 4)

        qs = client.get("/api/datasets/demo/queries?limit=10")
        self.assertEqual(qs.status_code, 200)
        items = qs.json()["items"]
        self.assertGreater(len(items), 0)

        first_qid = items[0]["query_id"]
        detail = client.get(f"/api/datasets/demo/queries/{first_qid}")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["query"]["query_id"], first_qid)

    def test_pinpoint_loaded_readonly_and_simulation_blocked(self) -> None:
        datasets = discover_datasets()
        if "pinpoint" not in datasets:
            self.skipTest("PinPoint parquet not present locally.")
        ds = get_dataset("pinpoint")
        self.assertTrue(ds.eval_only)
        self.assertEqual(len(ds.queries), 7635)
        # Ensure literal 'None' in query_image_signature2 does not create fake 2-image refs
        self.assertNotIn("None", ds.image_paths)

        runs = discover_runs()
        pp_runs = [r for r in runs.values() if r.dataset_id == "pinpoint"]
        self.assertGreater(len(pp_runs), 0)

        client = TestClient(app)
        sim = client.get(f"/api/runs/{pp_runs[0].run_id}/simulate?query_id={ds.queries[0].query_id}")
        self.assertEqual(sim.status_code, 403)

        summary = client.get(f"/api/runs/{pp_runs[0].run_id}/summary")
        self.assertEqual(summary.status_code, 200)
        body = summary.json()
        self.assertGreater(body["num_evaluated"], 7000)
        self.assertIn("query_category", body["slices"])
        self.assertIn("mAP@10", body["computed_metrics"])

        paras = client.get(f"/api/datasets/pinpoint/paraphrases?run_id={pp_runs[0].run_id}&limit=5")
        self.assertEqual(paras.status_code, 200)
        self.assertGreater(paras.json()["total"], 0)

        if len(pp_runs) >= 2:
            cmp_res = client.get(
                f"/api/compare?dataset_id=pinpoint&run_a={pp_runs[0].run_id}&run_b={pp_runs[1].run_id}"
            )
            self.assertEqual(cmp_res.status_code, 200)
            self.assertGreater(cmp_res.json()["shared_queries"], 7000)

    def test_static_root_served(self) -> None:
        client = TestClient(app)
        res = client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("CIR &amp; PinPoint Visual Studio", res.text)
        img = client.get("/api/image/demo/img_white_vblack_1")
        self.assertEqual(img.status_code, 200)


if __name__ == "__main__":
    unittest.main()
