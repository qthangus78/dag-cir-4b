from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import yaml

import build_pinpoint_shared_qwen as builder
import pinpoint_gallery as gallery
import pinpoint_shared_qwen as runtime
from src.data.pinpoint_dataset import _signature, signature_to_url

SIG = [f"{i:x}" * 32 for i in range(6)]  # 32-hex signatures 000.., 111.., ...
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 200


class PinPointLoaderTest(unittest.TestCase):
    def test_missing_second_reference_markers(self) -> None:
        for value in (None, "", "None", "nan", " NULL "):
            self.assertIsNone(_signature(value))
        self.assertEqual(_signature(f" {SIG[1]} "), SIG[1])

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow not installed")
    def test_parquet_none_string_is_single_reference(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from src.data.pinpoint_dataset import PinPointEvalDataset

        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.dict(
            "os.environ", {"CS419_EVAL_REGISTRY": str(Path(folder) / "registry.json")}
        ):
            root = Path(folder)
            (root / "index_signatures.txt").write_text("\n".join(SIG), encoding="utf-8")
            pq.write_table(pa.table({
                "query_id": ["query_00001", "query_00002"],
                "query_image_signature": [SIG[0], SIG[0]],
                "query_image_signature2": ["None", SIG[1]],
                "instruction": ["make it red", "combine them"],
                "positive_candidates": [[SIG[2]], [SIG[3]]],
                "negative_candidates": [[SIG[4]], []],
            }), root / "pinpoint_licensed.parquet")
            ds = PinPointEvalDataset(root)
            self.assertEqual([q.reference_ids for q in ds.queries], [[SIG[0]], [SIG[0], SIG[1]]])


class GalleryMirrorTest(unittest.TestCase):
    def test_url_matches_loader(self) -> None:
        self.assertEqual(gallery.image_url(SIG[3]), signature_to_url(SIG[3]))
        self.assertEqual(gallery.shard_name("ab" * 16), "images_a.zip")

    def test_required_signatures(self) -> None:
        corpus, extra = gallery.required_signatures([SIG[0], SIG[1], ""], [SIG[0], "None", None, SIG[5]])
        self.assertEqual((corpus, extra), ([SIG[0], SIG[1]], [SIG[5]]))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            gallery.required_signatures(["../etc/passwd"], [])
        with self.assertRaisesRegex(ValueError, "twice"):
            gallery.required_signatures([SIG[0], SIG[0]], [])

    def test_fetch_retries_transient_errors_but_not_404(self) -> None:
        calls = []

        def flaky(url: str) -> bytes:
            calls.append(url)
            if len(calls) < 3:
                raise OSError("reset")
            return JPEG

        self.assertEqual(gallery.fetch_image(SIG[1], flaky, sleep=lambda s: None), JPEG)
        self.assertEqual(len(calls), 3)

        def missing(url: str) -> bytes:
            calls.append(url)
            raise urllib.error.HTTPError(url, 404, "gone", None, None)

        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "gone"):
            gallery.fetch_image(SIG[1], missing, sleep=lambda s: None)
        self.assertEqual(len(calls), 1)
        with self.assertRaisesRegex(RuntimeError, "not an image"):
            gallery.fetch_image(SIG[1], lambda url: b"<html>" * 50, retries=1, sleep=lambda s: None)

    def test_mirror_and_extract_round_trip(self) -> None:
        def fetch(signature: str) -> bytes:
            if signature == SIG[2]:
                raise RuntimeError("404")
            return JPEG + signature.encode()

        with tempfile.TemporaryDirectory() as folder:
            mirror, root = Path(folder) / "mirror", Path(folder) / "root"
            result = gallery.mirror_images(SIG[:4], mirror, workers=2, fetch=fetch)
            self.assertEqual(set(result["failures"]), {SIG[2]})
            self.assertEqual(sum(s["images"] for s in result["shards"].values()), 3)
            (mirror / "pinpoint").mkdir()
            for name in gallery.RELEASE_FILES:
                (mirror / "pinpoint" / name).write_text(name, encoding="utf-8")
            manifest = {"commit": gallery.PINPOINT_COMMIT, **result}
            (mirror / gallery.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            gallery.extract_gallery(mirror, root)
            self.assertEqual((root / "images" / f"{SIG[1]}.jpg").read_bytes(), JPEG + SIG[1].encode())
            self.assertFalse((root / "images" / f"{SIG[2]}.jpg").exists())
            self.assertTrue((root / "index_signatures.txt").is_file())
            self.assertTrue((root / ".cs419_eval_only").is_file())
            self.assertNotIn("evaluate.py", gallery.RELEASE_FILES)
            gallery.extract_gallery(mirror, root)  # idempotent
            shard = mirror / "images" / "images_0.zip"
            shard.write_bytes(shard.read_bytes() + b"x")
            (root / ".extracted.json").unlink()
            with self.assertRaisesRegex(ValueError, "differs"):
                gallery.extract_gallery(mirror, root)


class NotebookBuilderTest(unittest.TestCase):
    def test_writes_offline_rtx_run_and_online_cpu_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            builder.main(["--output", folder, "--query-limit", "20", "--slug", "pp-smoke",
                          "--resume-from", "me/pp-old", "--owner", "me"])
            run = json.loads((out / "pp-smoke" / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(run["id"], "me/pp-smoke")
            self.assertFalse(run["enable_internet"])
            self.assertEqual(run["machine_shape"], "NvidiaRtxPro6000")
            self.assertEqual(run["competition_sources"], ["generalist-gaming-agent"])
            self.assertEqual(run["kernel_sources"], ["me/cs419-shared-qwen-inputs", "me/cs419-pinpoint-gallery", "me/pp-old"])
            cells = json.loads((out / "pp-smoke" / "pp-smoke.ipynb").read_text(encoding="utf-8"))["cells"]
            settings = "".join(next(c for c in cells if c["id"] == "settings")["source"])
            self.assertIn("QUERY_LIMIT = 20", settings)
            self.assertIn("RESUME_FROM = 'me/pp-old'", settings)
            for name in ("inputs", "gallery"):
                meta = json.loads((out / name / "kernel-metadata.json").read_text(encoding="utf-8"))
                self.assertTrue(meta["enable_internet"])
                self.assertFalse(meta["enable_gpu"])
                self.assertTrue(meta["is_private"])

    def test_rejects_resuming_from_itself(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            builder.main(["--output", folder, "--owner", "me", "--slug", "a", "--resume-from", "me/a"])


class RuntimeHelpersTest(unittest.TestCase):
    def test_official_key_and_runtime_keys(self) -> None:
        self.assertEqual(runtime.official_key("query_00042"), "00042")
        cfg = {"retriever": {"dtype": "bfloat16", "image_loader_workers": 4},
               "reranker": {"batch_size": 25, "prefetch_batches": True, "instruction": "x"}, "index": {"batch_size": 32}}
        self.assertEqual(runtime.strip_runtime_keys(cfg),
                         {"retriever": {"dtype": "bfloat16"}, "reranker": {"instruction": "x"}, "index": {"batch_size": 32}})
        self.assertEqual(cfg["retriever"]["image_loader_workers"], 4)

    def test_ranking_code_matches_the_lock_fingerprint(self) -> None:
        from scripts.run_retrieval import RANKING_CODE

        self.assertLessEqual(set(runtime.RANKING_CODE), set(RANKING_CODE))
        self.assertIn("kaggle/pinpoint_shared_qwen.py", RANKING_CODE)

    def test_code_hashes_ignore_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for root, text in ((a, b"x = 1\r\n"), (b, b"x = 1\n")):
                for entry in runtime.RANKING_CODE:
                    path = Path(root) / (entry if entry.endswith(".py") else entry + "/m.py")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(text)
            self.assertEqual(runtime.code_hashes(Path(a)), runtime.code_hashes(Path(b)))
        self.assertIn("src/pipeline/cir_pipeline.py", runtime.code_hashes(ROOT))

    def test_read_done_keeps_same_stage1_and_stops_at_cut_line(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old" / "stage2.jsonl"
            path.parent.mkdir()
            path.write_text("\n".join([
                json.dumps({"query_id": "q1", "stage1_sha256": "s"}),
                json.dumps({"query_id": "q2", "stage1_sha256": "other"}),
                '{"query_id": "q3", "stage1',
            ]), encoding="utf-8")
            self.assertEqual(set(runtime.read_done(Path(folder), "s")), {"q1"})
            self.assertEqual(runtime.read_done(None, "s"), {})

    def test_find_reusable_index_matches_backbone_and_ids(self) -> None:
        from src.data.schemas import CorpusItem

        corpus = [CorpusItem(SIG[0], "a.jpg"), CorpusItem(SIG[1], "b.jpg")]
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder) / "run" / "gallery"
            index.mkdir(parents=True)
            meta = {"image_ids": [SIG[1], SIG[0]], "image_paths": {}, "indexing_stats": {"backbone_model": "qwen"}}
            (index / "index_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            (index / "embeddings.npy").write_bytes(b"e")
            same = {"config_without_runtime_keys": {"a": 1}, "code_sha256": {"f": "1"}, "backbone_signature": "qwen"}
            self.assertIsNone(runtime.find_reusable_index(Path(folder), "qwen", corpus, same))  # no run.json
            (index.parent / "run.json").write_text(json.dumps(same), encoding="utf-8")
            self.assertEqual(runtime.find_reusable_index(Path(folder), "qwen", corpus, same), index)
            self.assertIsNone(runtime.find_reusable_index(Path(folder), "bge", corpus, same))
            self.assertIsNone(runtime.find_reusable_index(Path(folder), "qwen", corpus[:1], same))
            self.assertIsNone(runtime.find_reusable_index(Path(folder), "qwen", corpus, {**same, "code_sha256": {}}))
            dest = runtime.localize_index(index, [CorpusItem(SIG[0], "/new/a.jpg"), CorpusItem(SIG[1], "/new/b.jpg")],
                                          Path(folder) / "local")
            local = json.loads((dest / "index_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(local["image_paths"], {SIG[1]: "/new/b.jpg", SIG[0]: "/new/a.jpg"})
            self.assertTrue((dest / "embeddings.npy").is_file())

    def test_export_rankings_formats(self) -> None:
        rows = [{"query_id": "query_00001", "image_ids": [SIG[1]], "stage1_ids": [SIG[2]], "verifier_ids": [SIG[3]]}]
        with tempfile.TemporaryDirectory() as folder:
            runtime.export_rankings(Path(folder), rows)
            fused = json.loads((Path(folder) / "pinpoint_results_fused.json").read_text(encoding="utf-8"))
            self.assertFalse((Path(folder) / "pinpoint_results_stage1.json").exists())
            self.assertEqual(fused, {"00001": {"retrieved_items": [SIG[1]]}})
            line = json.loads((Path(folder) / "predictions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(line, {"query_id": "query_00001", "image_ids": [SIG[1]]})


class ScorePinPointChecksTest(unittest.TestCase):
    def _run(self, folder: Path, **changes: object) -> tuple[Path, Path, dict]:
        from scripts.score_pinpoint import _sha256

        config = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_text(encoding="utf-8"))
        data, run_dir = folder / "data", folder / "run"
        data.mkdir()
        run_dir.mkdir()
        (data / "pinpoint_licensed.parquet").write_bytes(b"parquet")
        (data / "index_signatures.txt").write_text(SIG[0], encoding="utf-8")
        (run_dir / "stage2.jsonl").write_text(json.dumps({"query_id": "q", "image_ids": [SIG[0]], "fallback": False}) + "\n",
                                              encoding="utf-8")
        run = {
            "complete": True, "fallback_mode": False, "labels_scored": False,
            "git_commit": "abc", "git_dirty": False, "source_sha256": "src",
            "config_without_runtime_keys": runtime.strip_runtime_keys(config), "code_sha256": runtime.code_hashes(ROOT),
            "parquet_sha256": _sha256(data / "pinpoint_licensed.parquet"),
            "index_signatures_sha256": _sha256(data / "index_signatures.txt"),
            "stage2": {"stage2_sha256": _sha256(run_dir / "stage2.jsonl")}, **changes,
        }
        (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
        return run_dir, data, config

    def test_accepts_a_matching_run_and_refuses_changes(self) -> None:
        from scripts.score_pinpoint import check_run

        with tempfile.TemporaryDirectory() as folder:
            run_dir, data, config = self._run(Path(folder))
            _, rows = check_run(run_dir, data, config, "src")
            self.assertEqual(rows[0]["query_id"], "q")
            with self.assertRaisesRegex(SystemExit, "embedded"):
                check_run(run_dir, data, config, "other")
            changed = json.loads(json.dumps(config))
            changed["fusion"]["rerank_weight_alpha"] = 0.5
            with self.assertRaisesRegex(SystemExit, "config differs"):
                check_run(run_dir, data, changed, "src")
            with (run_dir / "stage2.jsonl").open("a", encoding="utf-8") as fh:
                fh.write("{}\n")
            with self.assertRaisesRegex(SystemExit, "stage2.jsonl"):
                check_run(run_dir, data, config, "src")
        for change, message in (({"complete": False}, "incomplete"), ({"fallback_mode": True}, "fallback"),
                                ({"code_sha256": {"src/x.py": "0"}}, "ranking code"),
                                ({"git_dirty": True}, "uncommitted")):
            with tempfile.TemporaryDirectory() as folder:
                run_dir, data, config = self._run(Path(folder), **change)
                with self.assertRaisesRegex(SystemExit, message):
                    check_run(run_dir, data, config, "src")


if __name__ == "__main__":
    unittest.main()
