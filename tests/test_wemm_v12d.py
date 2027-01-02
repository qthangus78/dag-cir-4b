from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

import tests.test_wemm_lora as shared_tests


@unittest.skipIf(shared_tests.torch is None, "torch, peft or a recent transformers is not installed")
class PairTests(unittest.TestCase):
    """V2-D with V12-D: comparison, lock and the PinPoint report on the small random world of the WeMM LoRA tests."""

    def setUp(self) -> None:
        import wemm_v12d_eval

        self.module, self.world = wemm_v12d_eval, shared_tests.FlowTests("setUp")
        self.world.setUp()
        self.addCleanup(self.world.doCleanups)
        w, self.root = self.world, self.world.root
        self.out, self.run, self.v12d = self.root / "out", self.root / "v2d", self.root / "v12d"
        for folder in (self.out, self.run, self.v12d / "pinpoint_1000_DO_NOT_SUBMIT"):
            folder.mkdir(parents=True)
        np.save(self.run / "val_queries_base.npy", w.queries.astype(np.float16))
        np.save(self.run / "val_queries_lora.npy", w.better.astype(np.float16))
        self.folders = {"v2d": self.run, "v12d": self.v12d, "mirror": self.root / "mirror"}
        self.fake = shared_tests.FakeReranker(w.truth, w.photos, self.out)
        self.lines(self.v12d / "p_yes_v12d.jsonl", range(200))
        m, real = self.module, self.module.open_view
        for p in (patch.object(m, "settings", lambda: w.cfg), patch.object(m, "open_val", lambda *a: (w.data, w.stored)),
                  patch("wemm_lora_eval.settings", lambda: w.cfg), patch.object(m, "open_view", lambda d, s, f: real(d, s, f, "cpu")),
                  patch.object(m, "open_v12d", lambda *a: self.fake), patch.object(m, "MAX_CHANGE", 1.0), patch.object(m, "DEVICE", "cpu"),
                  patch.object(m, "SAMPLE", 24), patch.object(m, "lora_queries", lambda *a: {m.ADAPTER: w.better}), patch("sys.stdout", io.StringIO())):
            p.start()
            self.addCleanup(p.stop)

    def lines(self, path: Path, photos: range, flip: bool = False) -> None:
        """Stored scores of the fake reranker for some photos of every query."""
        records = [shared_tests.record(q.query_id, q.reference_ids) for q in self.world.data.queries]
        for r in records:
            r.candidate_ids = [f"p{n}" for n in photos]
            r.candidate_paths = [f"p{n}.jpg" for n in photos]
        found = self.fake.score([(r, list(range(len(photos)))) for r in records])
        path.write_text("".join(json.dumps([q, i, 1 - p if flip else p]) + "\n" for (q, i), p in found.items()), encoding="utf-8")

    def compare(self) -> dict:
        self.module.compare(self.folders, Path(), "", self.root, self.out, float("inf"))
        return json.loads((self.out / "lock.json").read_text(encoding="utf-8"))

    def test_better_queries_are_locked_and_both_pairs_are_reported(self) -> None:
        m, w = self.module, self.world
        lock = self.compare()
        self.assertEqual((lock["chosen"], lock["reranker"], lock["queries"], lock["adapter"]), ("lora", "v12d", 24, "keep_1@0.5"))
        self.assertGreater(lock["lora_test"]["low"], 0)
        self.assertLessEqual(lock["parameters"], 4_000_000_000)

        store = self.run / m.VECTORS
        store.mkdir()
        for name, values in (("gallery", w.gallery.numpy()), ("queries", w.queries), ("references", w.gallery[:24].numpy())):
            np.save(store / f"{name}.npy", values.astype(np.float16))
        names = [q.query_id for q in w.data.queries]
        (store / "ids.json").write_text(json.dumps({"gallery": w.ids, "queries": names, "references": w.ids[:24]}), encoding="utf-8")
        self.lines(self.v12d / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl", range(400))
        rows = [dict(query_id=n, reference_ids=[f"p{k}"], modification_text="red") for k, n in enumerate(names)][::-1]
        seen: list[set[str]] = []
        with patch.object(m, "release_queries", lambda path: rows), patch("embed_lora_pinpoint.unpack", lambda a, wanted, c: seen.append(wanted)):
            m.pinpoint(self.folders, self.root, self.out, float("inf"))
        report = json.loads((self.out / "pinpoint_DO_NOT_SUBMIT/run.json").read_text(encoding="utf-8"))
        self.assertEqual({k: (v["complete"], v["new_pairs"]) for k, v in report["runs"].items()}, {"lora": (True, 0), "base": (True, 0)})
        self.assertFalse(report["labels_read"])
        # Same photos, scores and rule as on validation, so both steps must give the same rankings.
        for key in ("base", "lora"):
            ranked = [json.loads(line) for line in (self.out / f"pinpoint_DO_NOT_SUBMIT/sample1000_{key}.jsonl").read_text(encoding="utf-8").splitlines()]
            before = json.loads((self.out / f"ranking_{key}.json").read_text(encoding="utf-8"))
            same = [set(r["ranking"]) == set(before[r["query_id"]]) for r in ranked]
            self.assertGreaterEqual(np.mean(same), 0.9)   # the stored vectors are rounded to half precision
            self.assertTrue({i for r in ranked for i in r["ranking"]} <= seen[1])

    def test_equal_queries_keep_the_original_wemm(self) -> None:
        w = self.world
        np.save(self.run / "val_queries_lora.npy", w.queries.astype(np.float16))
        with patch.object(self.module, "lora_queries", lambda *a: {self.module.ADAPTER: w.queries}):
            self.assertEqual(self.compare()["chosen"], "base")

    def test_other_scores_vectors_or_baseline_stop_the_run(self) -> None:
        self.lines(self.v12d / "p_yes_v12d.jsonl", range(200), flip=True)
        with self.assertRaisesRegex(RuntimeError, "stored scores"):
            self.compare()
        self.lines(self.v12d / "p_yes_v12d.jsonl", range(200))
        with patch.object(self.module, "MAX_CHANGE", 0.0), self.assertRaisesRegex(RuntimeError, "not 0.558447"):
            self.compare()
        np.save(self.run / "val_queries_lora.npy", self.world.queries.astype(np.float16))
        with self.assertRaisesRegex(RuntimeError, "V2-D queries vectors differ"):
            self.compare()
        self.assertFalse((self.out / "lock.json").exists())

    def test_pinpoint_waits_for_the_lock(self) -> None:
        self.module.pinpoint(self.folders, self.root, self.out, float("inf"))
        self.assertFalse((self.out / "pinpoint_DO_NOT_SUBMIT").exists())
        with self.assertRaisesRegex(ValueError, "Incomplete validation"):
            self.module.choose({"base": np.ones((24, 2))}, self.world.data.queries, self.world.cfg)

    def test_scoring_reads_sentences_without_markers(self) -> None:
        self.world.data.queries[0].modification_text = "like [REF1] but red"
        texts = []
        real = self.fake.score
        with patch.object(self.fake, "score", lambda jobs: texts.extend(r.canonical_text for r, _ in jobs) or real(jobs)):
            self.compare()
        self.assertFalse(any("[REF" in t for t in texts))


class NotebookTests(unittest.TestCase):
    def test_notebook_finds_both_runs_and_never_takes_their_files_for_other_inputs(self) -> None:
        import hashlib
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile

        import build_wemm_v12d as b

        run = b.runner()
        compile(run, "run", "exec")
        self.assertNotIn("TRAIN_CODE", run)
        with TemporaryDirectory() as folder:
            root, files = Path(folder) / "input", {}
            for key, (name, _) in b.FILES.items():
                path = root / key / name
                path.parent.mkdir(parents=True)
                with ZipFile(path, "w") as archive:
                    archive.writestr("wemm_inputs/a.txt", key)
                files[key] = (name, hashlib.sha256(path.read_bytes()).hexdigest())
            for name in ("shared_qwen_inputs/manifest.json", "gallery/images/images_0.zip", "one/wemm_lora_v2d/lora/keep_1/manifest.json",
                         "two/reranker_v12d/epoch_1/images_0.zip"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("{}", encoding="utf-8")
            import os
            import time

            space = dict(NEEDED=b.NEEDED, FILES=files, RUN_NAMES={"wemm_lora_v2d": "v2d", "reranker_v12d": "v12d"}, INPUT=root, WORK=Path(folder) / "work",
                         os=os, time=time, STARTED=time.monotonic(), Path=Path, digest=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
            with patch("sys.stdout", io.StringIO()):
                exec(compile(b.LOCATE, "locate", "exec"), space)
            self.assertEqual(space["PLACES"].keys(), set(b.NEEDED))
            self.assertEqual(Path(space["PLACES"]["v2d"]), root / "one/wemm_lora_v2d")
            self.assertEqual(Path(space["PLACES"]["v12d"]), root / "two/reranker_v12d")
            self.assertEqual(Path(space["PLACES"]["mirror"]), root / "gallery")


if __name__ == "__main__":
    unittest.main()
