from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

import s1_top50 as teacher
from build_s1_top50 import build_notebooks, join_scores
from cir_labels_core import rows, write_json, write_rows
from lora_data import read, sha
from src.data.schemas import DatasetSplitGuard as Guard, PinPointTrainingViolationError


class Top50Test(unittest.TestCase):
    def setUp(self) -> None:
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.enterContext(mock.patch.dict(os.environ, {Guard.REGISTRY_ENV_VAR: str(self.out / "registry.json")}))
        self.q = dict(query_id="q", source="MERIT", reference_ids=["r", "s"], modification_text="change", pool="expanded")

    def test_mixed_excludes_merit_by_source_and_query_id(self) -> None:
        merit = dict(self.q, split="train", query_id="merit:train:1")
        cirr = dict(merit, source="CIRR", query_id="cirr:train:1")
        cfg = dict(part=1, count=1)
        self.assertEqual(teacher.select_queries([[merit], [cirr]], cfg), [cirr])
        for row in (dict(cirr, source="MERIT"), dict(cirr, query_id=merit["query_id"])):
            with self.assertRaisesRegex(ValueError, "MERIT"):
                teacher.select_queries([[merit], [row]], cfg)

    def test_guard_train_split_and_each_photo_in_shared_dataset(self) -> None:
        root = self.out / "inputs"
        train = root / "data/train"
        val = root / "data/val"
        train.mkdir(parents=True)
        val.mkdir()
        marker = val / Guard.EVAL_ONLY_MARKER
        marker.touch()
        for name in teacher.ARCHIVES.values():
            with ZipFile(root / name, "w"):
                pass
        pack = root / "s1_top50.bin"
        pack.touch()
        (root / "s1_train_30290.npy").touch()
        cfg = dict(train="train", part=0, roster_sha256=sha(pack))
        inputs = teacher.locate(root, cfg)
        self.assertEqual(inputs["train"], train)
        photo = root / "data/CIRR/train/r.jpg"
        photo.parent.mkdir(parents=True)
        photo.touch()
        (val / "s.jpg").touch()
        files = {"r": ["base", "CIRR/train/r.jpg"], "s": ["base", "val/s.jpg"]}
        data = dict(pools={"expanded": ["r"]}, files=files, pack_sha256=sha(inputs["own"]))
        with self.assertRaises(PinPointTrainingViolationError):
            teacher.load_photos(data, inputs, self.out, [self.q])
        files["s"] = ["base", "CIRR/train/s.jpg"]
        photo.with_name("s.jpg").touch()
        paths = teacher.load_photos(data, inputs, self.out, [self.q])
        self.assertEqual(paths["r"], str(photo))
        self.assertTrue(marker.is_file())
        (train / Guard.EVAL_ONLY_MARKER).touch()
        with self.assertRaises(PinPointTrainingViolationError):
            teacher.locate(root, cfg)

    def test_rebuild_rejects_changed_roster_before_opening(self) -> None:
        pack = self.out / "s1_top50.bin"
        pack.write_bytes(b"original")
        expected = sha(pack)
        pack.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Roster checksum mismatch"):
            build_notebooks(pack, expected)

    def test_join_checks_identity_and_conflicts(self) -> None:
        previous = dict(self.q, candidates=[dict(image_id="x", rerank_score=0.0)])
        extra = dict(self.q, candidate_ids=["y"], scores=[0.1])
        self.assertEqual(join_scores(self.q, [previous, extra])["known"], {"x": 0.0, "y": 0.1})
        for change in (dict(modification_text="other"), dict(reference_ids=["s", "r"]), dict(candidate_ids=["x"]),
                       dict(scores=[float("nan")]), dict(split="val"), dict(fallback_mode=True)):
            with self.assertRaises(ValueError):
                join_scores(self.q, [previous, extra | change])

    def test_score_missing_at_any_rank_and_preserve_zero(self) -> None:
        ids = [str(i) for i in range(50)]
        known = dict.fromkeys(ids[1:21] + ["outside"], 0.0)
        pools = [dict(self.q, s1_ids=ids, known=known),
                 dict(self.q, query_id="all", s1_ids=ids, known=dict.fromkeys(ids, 0.2)),
                 dict(self.q, query_id="other", s1_ids=ids, known=dict.fromkeys(ids[:-1], 0.4))]
        paths = {i: i for i in ids + ["r", "s"]}
        report = {}
        with mock.patch.object(teacher.s1, "score_jobs", return_value=[[0.3] * 30, [0.5]]) as score:
            teacher.score(pools, paths, None, {}, self.out, report, float("inf"))
        jobs = score.call_args.args[1]
        self.assertEqual(jobs, [(["r", "s"], "change", ["0", *ids[21:]]), (["r", "s"], "change", ["49"])])
        first, second, last = rows(self.out / "teacher_scores.jsonl")
        self.assertEqual(first["scores"], [0.3] + [0.0] * 20 + [0.3] * 29)
        self.assertEqual(second["new_ids"], [])
        self.assertEqual(last["scores"][-1], 0.5)
        self.assertEqual((report["new_pairs"], report["reused_pairs"]), (31, 119))
        self.assertTrue(report["complete"])

    def test_resume_reuses_prefix_only_with_matching_manifest_and_ranking(self) -> None:
        queries = [dict(self.q, split="train", query_id=i, known={"a": 0.0}) for i in ("q1", "q2")]
        ranking = self.out / "s1_top50.jsonl"
        scores = self.out / "teacher_scores.jsonl"
        manifest = self.out / "run.json"
        write_rows(ranking, [dict({k: v for k, v in q.items() if k != "known"}, s1_ids=["a", "b"]) for q in queries])
        row = dict(query_id="q1", source="MERIT", candidate_ids=["a", "b"], scores=[0.0, 0.7])
        write_rows(scores, [row])
        cfg = dict(part=0, count=2, depth=2, roster_sha256="roster")
        run = dict(config=cfg.copy(), complete=False, fallback_mode=False, teacher_only=True,
                   train_eligible=False, valid_for_submission=False, s1_revision=teacher.s1.S1_REVISION,
                   reranker_revision=teacher.s1.RERANKER_REVISION, dtype=teacher.s1.PRECISION,
                   planned_pairs=2, new_pairs=1, scored_queries=1,
                   files_sha256={p.name: sha(p) for p in (ranking, scores)})
        write_json(manifest, run)
        cfg["resume_sha256"] = sha(manifest)
        pools = teacher.resume_pools(self.out, queries, cfg)
        self.assertEqual([q["known"] for q in pools], [{"a": 0.0, "b": 0.7}, {"a": 0.0}])
        with self.assertRaisesRegex(ValueError, "shortlist mismatch"):
            teacher.resume_pools(self.out, queries[::-1], cfg)
        write_rows(scores, [dict(row, candidate_ids=["b", "a"])])
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            teacher.resume_pools(self.out, queries, cfg)
        run["files_sha256"][scores.name] = sha(scores)
        write_json(manifest, run)
        with self.assertRaisesRegex(ValueError, "Unexpected previous run"):
            teacher.resume_pools(self.out, queries, cfg)
        cfg["resume_sha256"] = sha(manifest)
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            teacher.resume_pools(self.out, queries, cfg)

    def test_cached_gallery_and_three_references(self) -> None:
        from src.indexing.faiss_index import OfflineVectorIndex

        class CpuIndex(OfflineVectorIndex):
            def build(self, *args: object, **kwargs: object) -> dict:
                result = super().build(*args, **kwargs)
                self.backend_used = "faiss_FlatIP"
                return result

        inputs = {"vectors": self.out / "old.npy"}
        np.save(inputs["vectors"], np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32))
        ids = ["r", "s", "old", "fresh"]
        data = dict(cache_ids=ids[:3], new_ids=["fresh"], pools={"expanded": ids}, matrix_sha256=sha(inputs["vectors"]))
        cfg = dict(throughput={"tiers": [{"s1_batch": 1}]}, depth=2, roster_sha256="abc")
        paths = {k: k for k in ids + ["t"]}
        queries = [self.q, dict(self.q, query_id="q2", reference_ids=["t", "r", "s"])]
        joint = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [1., 0.]], dtype=np.float32)
        with (mock.patch("src.indexing.faiss_index.OfflineVectorIndex", CpuIndex),
              mock.patch.object(teacher.s1, "model_snapshot"), mock.patch.object(teacher.s1, "audit_model", return_value={}),
              mock.patch.object(teacher.s1, "load_s1", return_value=(None, None)),
              mock.patch.object(teacher.s1, "s1_encode", side_effect=[joint[:1], joint, joint]) as encode):
            for part in (0, 1):
                out = self.out / str(part)
                out.mkdir()
                pools = teacher.retrieve(queries, data, paths, inputs, dict(cfg, part=part), out, {})
                self.assertEqual(pools[0]["s1_ids"], ["fresh", "old"])
                self.assertEqual(read(out / "query_ids.json"), ["q", "q2"])
                np.testing.assert_allclose(np.load(out / "query_embeddings.npy")[1], [2 / np.sqrt(5), 1 / np.sqrt(5)])
                inputs["new"] = out / "new_gallery.npy"
            self.assertEqual([c.args[2] for c in encode.call_args_list], [["fresh"], ["r", "s", "t", "r", "s"],
                                                                         ["r", "s", "t", "r", "s"]])
