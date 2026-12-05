from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from app import explorer
from src.pipeline.stages import Stage1Record


class TestLocalExplorerDatasets(unittest.TestCase):
    def setUp(self) -> None:
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.enterContext(patch.object(explorer, "ROOT", self.root))
        self.enterContext(patch.dict(os.environ, {
            "CS419_EVAL_REGISTRY": str(self.root / "eval-registry.json"),
        }))
        for cache in (explorer._catalog_entries, explorer._view):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

    def write_json(self, path: str, content: object) -> Path:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(content), encoding="utf-8")
        return target

    def create_images(self, dataset: str) -> None:
        directory = self.root / "data" / dataset / "images"
        directory.mkdir(parents=True, exist_ok=True)
        for image_id in ("ref", "near", "target"):
            Image.new("RGB", (5, 5), "blue").save(directory / f"{image_id}.png")

    def test_unified_dataset_serves_images_labels_and_a_replayed_run(self) -> None:
        self.create_images("extra")
        self.write_json("data/extra/corpus.json", [
            {"image_id": image_id, "image_path": f"images/{image_id}.png"}
            for image_id in ("ref", "near", "target")
        ])
        self.write_json("data/extra/queries.json", [{
            "query_id": "q1", "reference_ids": ["ref"],
            "modification_text": "Make it brighter", "positive_ids": ["target"],
            "hard_negative_ids": ["near"],
        }])
        self.write_json("data/explorer_datasets.local.json", {"datasets": [{
            "id": "extra", "label": "Independent dev", "root": "data/extra",
            "runs": [{
                "id": "extra-p1", "label": "P1", "output": "outputs/extra",
                "work": "artifacts/extra",
            }],
        }]})
        self.write_json("outputs/extra/results.jsonl", {
            "query_id": "q1", "candidate_ids": ["target", "near"],
        })
        config = self.write_json("configs/extra.yaml", {
            "reranker": {"adaptive_gate": {"enabled": False}},
            "fusion": {"rerank_weight_alpha": 0.8},
        })
        stage = Stage1Record(
            query_id="q1", reference_ids=["ref"], reference_paths=["images/ref.png"],
            canonical_text="Make it brighter", removed_concepts=[],
            is_multi_image=False, has_negation=False, is_swap_or_remove=False,
            candidate_ids=["near", "target"],
            candidate_paths=["images/near.png", "images/target.png"],
            stage1_scores=[0.8, 0.2], max_ref_sims=[0.1, 0.1],
        )
        stage_path = self.root / "artifacts" / "extra" / "stage1.jsonl"
        stage_path.parent.mkdir(parents=True)
        stage_path.write_text(stage.to_json(), encoding="utf-8")
        stage_hash = sha256(stage_path.read_bytes()).hexdigest()
        scores = self.write_json("artifacts/extra/rerank_scores.shard0-of-1.jsonl", {
            "query_id": "q1", "scores": {"near": 0.05, "target": 0.95},
            "stage1_run": stage_hash,
        })
        self.write_json("outputs/extra/pipeline_diagnostics.json", {
            "run_config": {
                "config_path": "configs/extra.yaml",
                "config_sha256": sha256(config.read_bytes()).hexdigest(),
            },
            "cache_integrity": {
                "stage1_sha256": stage_hash,
                "rerank_scores_sha256": [sha256(scores.read_bytes()).hexdigest()],
            },
        })

        self.assertIn("extra", [entry["id"] for entry in explorer.catalog()["datasets"]])
        self.assertEqual(explorer.overview("extra")["runs"], [{"id": "extra-p1", "label": "P1"}])
        image = explorer.image("extra", "target")
        self.assertEqual(Path(image.path), self.root / "data" / "extra" / "images" / "target.png")
        page = explorer.queries("extra", q="", run="extra-p1", outcome="hit", top_k=1, offset=0, limit=10)
        self.assertEqual(page["total"], 1)
        detail = explorer.query_details("extra", "q1", run="extra-p1")
        self.assertEqual([item["id"] for item in detail["negatives"]], ["near"])
        trace = detail["trace"]
        self.assertIsNone(trace["note"])
        self.assertEqual(trace["stage1_count"], 2)
        self.assertEqual(trace["rerank_count"], 2)
        self.assertEqual(trace["outcomes"]["stage1"]["first_hit"], 2)
        self.assertEqual(trace["outcomes"]["final"]["first_hit"], 1)

        self.write_json("outputs/extra/results.jsonl", {"query_id": "q1", "candidate_ids": ["wrong"]})
        with self.assertRaises(HTTPException) as error:
            explorer.query_details("extra", "q1", run="extra-p1")
        self.assertEqual(error.exception.status_code, 422)

    def test_cirr_layout_uses_the_selected_split_without_a_saved_run(self) -> None:
        self.create_images("cirr-format")
        self.write_json("data/cirr-format/captions/cap.rc2.val.json", [{
            "pairid": 18, "reference": "ref", "caption": "Change the color",
            "target_hard": "target", "img_set": {"members": ["ref", "near", "target"]},
        }])
        self.write_json("data/cirr-format/image_splits/split.rc2.val.json", {
            image_id: f"./images/{image_id}.png" for image_id in ("ref", "near", "target")
        })
        self.write_json("data/explorer_datasets.local.json", {"datasets": [{
            "id": "extra-cirr", "label": "CIRR-style dev", "root": "data/cirr-format",
        }]})

        self.assertEqual(explorer.overview("extra-cirr")["queries"], 1)
        self.assertEqual(explorer.gallery("extra-cirr", q="", offset=0, limit=10)["total"], 3)
        detail = explorer.query_details("extra-cirr", "18")
        self.assertEqual(detail["positives"][0]["id"], "target")
        self.assertEqual(detail["trace"]["mode"], "inspect")

    def test_eval_only_marked_data_is_unavailable(self) -> None:
        self.write_json("data/explorer_datasets.local.json", {"datasets": [{
            "id": "held-out", "label": "Held out", "root": "data/held-out",
        }]})
        self.write_json("data/held-out/.cs419_eval_only", {"eval_only": True})
        with self.assertRaises(HTTPException) as error:
            explorer.overview("held-out")
        self.assertEqual(error.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
