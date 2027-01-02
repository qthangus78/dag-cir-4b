from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

import tests.test_wemm_lora as shared_tests


@unittest.skipIf(shared_tests.torch is None, "torch, peft or a recent transformers is not installed")
class RoundTests(unittest.TestCase):
    """The second search, the free recall check, the lock and the PinPoint report on the small random world of the WeMM LoRA tests."""

    def setUp(self) -> None:
        import wemm_rounds_eval
        import wemm_v12d_eval

        self.module, self.pair, self.world = wemm_rounds_eval, wemm_v12d_eval, shared_tests.FlowTests("setUp")
        self.world.setUp()
        self.addCleanup(self.world.doCleanups)
        w, self.root = self.world, self.world.root
        self.out, self.run, self.v12d, self.first = (self.root / n for n in ("out", "v2d", "v12d", "pair"))
        for folder in (self.out, self.run / self.pair.VECTORS, self.v12d / "pinpoint_1000_DO_NOT_SUBMIT", self.first / "scores_v12d",
                       self.first / "pinpoint_DO_NOT_SUBMIT"):
            folder.mkdir(parents=True)
        for name in ("base", "lora"):   # the noisy queries stand for V2-D, so the second search has photos to find
            np.save(self.run / f"val_queries_{name}.npy", w.queries.astype(np.float16))
        self.folders = {"v2d": self.run, "v12d": self.v12d, "pair": self.first, "mirror": self.root / "mirror"}
        self.fake = shared_tests.FakeReranker(w.truth, w.photos, self.out)
        self.scores(self.v12d / "p_yes_v12d.jsonl", range(0, 400, 2))
        self.scores(self.first / "scores_v12d/p_yes_new.jsonl", range(1, 400, 2))
        m, p, real = self.module, self.pair, self.pair.open_view
        for change in (patch.object(m, "settings", lambda: w.cfg), patch("wemm_lora_eval.settings", lambda: w.cfg), patch.object(m, "ONE", {"top100": 20, "top80": 16, "top70": 14}),
                       patch.object(m, "FIRST", 10), patch.object(m, "NEW", 4), patch.object(m, "TOP", 5), patch.object(m, "MAX_CHANGE", 1.0),
                       patch.object(p, "open_val", lambda *a: (w.data, w.stored)), patch.object(p, "open_view", lambda d, s, f: real(d, s, f, "cpu")),
                       patch.object(p, "open_v12d", lambda *a: self.fake), patch.object(p, "DEVICE", "cpu"),
                       patch.object(p, "SAMPLE", 24), patch.object(p, "lora_queries", lambda *a: {p.ADAPTER: w.queries}), patch("sys.stdout", io.StringIO())):
            change.start()
            self.addCleanup(change.stop)

    def scores(self, path: Path, photos: range) -> None:
        records = [shared_tests.record(q.query_id, q.reference_ids) for q in self.world.data.queries]
        for r in records:
            r.candidate_ids = [f"p{n}" for n in photos]
        found = self.fake.score([(r, list(range(len(photos)))) for r in records])
        path.write_text("".join(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items()), encoding="utf-8")

    def compare(self) -> dict:
        self.module.compare(self.folders, Path(), "", self.root, self.out, float("inf"))
        return json.loads((self.out / "lock.json").read_text(encoding="utf-8"))

    def searched(self) -> tuple:
        """View and first lists. Every photo has a stored score."""
        w, m = self.world, self.module
        view = self.pair.open_view(w.data, w.stored, self.root / "vectors")
        view.p_yes = self.pair.read_scores(self.v12d / "p_yes_v12d.jsonl") | self.pair.read_scores(self.first / "scores_v12d/p_yes_new.jsonl")
        return view, view.search(w.queries, m.ONE["top100"])

    def test_second_search_reads_the_whole_gallery_and_only_pulls(self) -> None:
        m, w = self.module, self.world
        view, first = self.searched()
        sides = m.pulled(view, first, w.queries, 0.5)
        for n, (r, old, new) in enumerate(zip(first, sides["original"], sides["moved"], strict=True)):
            q, scores = w.queries[n], {i: view.p_yes[r.query_id, i] for i in r.candidate_ids[:10]}
            self.assertEqual((old.candidate_ids[:10], old.candidate_ids, len(set(old.candidate_ids))), (r.candidate_ids[:10], new.candidate_ids, 14))
            cosine = np.array(r.stage1_scores[:10])   # the fused order by hand. No photo here is a copy of its reference
            fused = 0.2 * (cosine - cosine.min()) / (cosine.max() - cosine.min()) + 0.8 * np.array(list(scores.values()))
            best = [r.candidate_ids[k] for k in np.argsort(-fused, kind="stable")[:5] if scores[r.candidate_ids[k]] >= m.MIN_P]
            moved = q.copy()
            if best:
                weights = np.array([scores[i] for i in best])
                moved = q + 0.5 * (weights / weights.sum()) @ np.stack([w.photos[i].numpy() for i in best])
                moved /= np.linalg.norm(moved)
            line = w.gallery.numpy() @ moved
            wanted = [w.ids[k] for k in np.argsort(-line) if w.ids[k] not in {*r.candidate_ids[:10], *r.reference_ids}][:4]
            self.assertEqual(old.candidate_ids[10:], wanted)
            for record, vector in ((old, q), (new, moved)):   # one kind of cosine for all photos, the first ones included
                np.testing.assert_allclose(record.stage1_scores, [w.photos[i].numpy() @ vector for i in record.candidate_ids], atol=1e-5)
        self.assertEqual(len(first[0].candidate_ids), 20)   # the first lists stay whole

    def test_query_without_a_good_photo_keeps_its_vector(self) -> None:
        m, w = self.module, self.world
        view, first = self.searched()
        view.p_yes = {key: 0.4 for key in view.p_yes}
        for r, record in zip(first, m.pulled(view, first, w.queries, 0.75)["moved"], strict=True):
            self.assertEqual(record.candidate_ids, r.candidate_ids[:14])
            np.testing.assert_allclose(record.stage1_scores, r.stage1_scores[:14], atol=1e-6)

    def test_second_search_is_scored_locked_and_repeated_on_pinpoint(self) -> None:
        m, p, w, made = self.module, self.pair, self.world, {}
        real = m.pulled
        self.scores(self.first / "scores_v12d/p_yes_new.jsonl", range(400))
        with patch.object(m, "pulled", lambda *a: made.setdefault(a[3], real(*a))):
            lock = self.compare()
        best = lock["pull"]
        self.assertGreater(lock["recall"][f"pull {best}"]["all"], lock["recall"]["top70"]["all"])
        self.assertEqual((lock["queries"], lock["reranker"], set(lock["overall"])), (24, "v12d", {"top100", "top80", "top70", "round"}))
        self.assertLessEqual(lock["parameters"], 4_000_000_000)
        score = lambda side: json.loads((self.out / f"val_round_{side}.json").read_text(encoding="utf-8"))["metrics"]["all"]["Overall_Score"]
        self.assertEqual(score(lock["cosine"]), max(score("original"), score("moved")))
        self.assertAlmostEqual(lock["overall"]["round"], score(lock["cosine"]), places=4)

        (self.out / "lock.json").write_text(json.dumps(lock | {"chosen": "round"}), encoding="utf-8")
        store = self.run / p.VECTORS
        for name, values in (("gallery", w.gallery.numpy()), ("references", w.gallery[:24].numpy())):
            np.save(store / f"{name}.npy", values)
        names = [q.query_id for q in w.data.queries]
        (store / "ids.json").write_text(json.dumps({"gallery": w.ids, "queries": names, "references": w.ids[:24]}), encoding="utf-8")
        ranking = lambda key: json.loads((self.out / f"ranking_{key}.json").read_text(encoding="utf-8"))
        tops = {(q, i) for q, found in ranking("top100").items() for i in found}   # only the first photos are known, as in the real run
        file = self.v12d / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl"
        self.scores(file, range(400))
        file.write_text("\n".join(x for x in file.read_text(encoding="utf-8").splitlines() if tuple(json.loads(x)[:2]) in tops) + "\n", encoding="utf-8")
        (self.first / "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl").write_text("", encoding="utf-8")
        rows, unpacked = [dict(query_id=n, reference_ids=[f"p{k}"], modification_text="red") for k, n in enumerate(names)][::-1], set()

        def rank() -> dict:
            with patch.object(p, "release_queries", lambda path: rows), patch("embed_lora_pinpoint.unpack", lambda a, wanted, c: unpacked.update(wanted)):
                m.pinpoint(self.folders, self.root, self.out, float("inf"))
            return json.loads((self.out / "pinpoint_DO_NOT_SUBMIT/run.json").read_text(encoding="utf-8"))

        report = rank()
        self.assertEqual({k: v["complete"] for k, v in report["runs"].items()}, dict.fromkeys(("top100", "top80", "top70", "round"), True))
        self.assertEqual([report["runs"][k]["new_pairs"] for k in m.ONE], [0, 0, 0])
        self.assertGreater(report["runs"]["round"]["new_pairs"], 0)
        self.assertFalse(report["labels_read"])
        self.assertTrue({i for r in made[best]["original"] for i in r.candidate_ids} <= unpacked)
        for key, same in (("top100", "top100"), ("top80", "top80"), ("top70", "top70"), ("round", f"round_{lock['cosine']}")):
            lines = (self.out / f"pinpoint_DO_NOT_SUBMIT/sample1000_{key}.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual({r["query_id"]: r["ranking"] for r in map(json.loads, lines)}, ranking(same))   # same photos, scores and rule

        (self.out / "lock.json").write_text(json.dumps(lock | {"chosen": "top80"}), encoding="utf-8")
        self.assertEqual(set(rank()["runs"]), set(m.ONE))   # no second search when it did not win

        file, before = self.out / "pinpoint_DO_NOT_SUBMIT/sample1000_round.jsonl", (self.out / "lock.json").read_bytes()
        file.unlink()
        self.folders["rounds"], report_out = self.out, self.root / "report"
        arguments = dict(folders={k: str(v) for k, v in self.folders.items()}, scratch=str(self.root), out=str(report_out), pack=["", ""], start=float("inf"),
                         stop_minutes=1)
        with patch.object(p, "release_queries", lambda path: rows), patch("embed_lora_pinpoint.unpack", lambda *a: None):
            m.main("report", json.dumps(arguments))   # the report stage ranks the rejected search and keeps the lock
        report = json.loads((report_out / "pinpoint_DO_NOT_SUBMIT/run.json").read_text(encoding="utf-8"))
        self.assertEqual((set(report["runs"]), report["locked"]["chosen"]), ({*m.ONE, "round"}, "top80"))
        lines = (report_out / "pinpoint_DO_NOT_SUBMIT/sample1000_round.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual({r["query_id"]: r["ranking"] for r in map(json.loads, lines)}, ranking(f"round_{lock['cosine']}"))
        self.assertEqual(before, (self.out / "lock.json").read_bytes())

    def test_no_photo_is_scored_when_recall_does_not_rise(self) -> None:
        m = self.module
        with patch.object(m, "pulled", lambda view, first, *a: dict.fromkeys(("original", "moved"), m.shorten(first, 14))):
            lock = self.compare()
        self.assertEqual(("round" in lock["overall"], lock["cosine"], list(self.out.glob("val_round*"))), (False, None, []))
        self.assertIn(lock["chosen"], ("top80", "top100"))
        (self.out / "lock.json").write_text(json.dumps(lock | {"chosen": "top100"}), encoding="utf-8")
        m.pinpoint(self.folders, self.root, self.out, float("inf"))
        self.assertFalse((self.out / "pinpoint_DO_NOT_SUBMIT").exists())

    def test_rule(self) -> None:
        m, w = self.module, self.world
        base = np.full((24, 2), 0.3) + 0.01 * np.random.default_rng(0).random((24, 2))

        def choose(top80: float, top70: float, second: float | None = None) -> str:
            points = {"top100": base, "top80": base + top80, "top70": base + top70} | ({} if second is None else {"round": base + second})
            return m.choose(points, w.data.queries, w.cfg)["chosen"]

        self.assertEqual(choose(-0.001, 0), "top80")
        self.assertEqual(choose(-0.01, 0), "top100")            # 80 photos lose too much. 70 is never taken without a second search
        self.assertEqual(choose(0, -0.01, -0.001), "round")
        self.assertEqual(choose(0, 0, 0), "top80")              # no gain over one search with as many photos
        self.assertEqual(choose(0, -0.02, -0.01), "top80")      # better than 70 but worse than 100
        self.assertEqual(choose(-0.01, -0.02, -0.01), "top100")
        with self.assertRaisesRegex(ValueError, "Incomplete validation"):
            m.choose({"top100": base, "round": base}, w.data.queries, w.cfg)

    def test_other_baseline_stops_and_pinpoint_waits_for_the_lock(self) -> None:
        with patch.object(self.module, "MAX_CHANGE", 0.0), self.assertRaisesRegex(RuntimeError, "not 0.566479"):
            self.compare()
        self.assertFalse((self.out / "lock.json").exists())
        self.module.pinpoint(self.folders, self.root, self.out, float("inf"))
        self.assertFalse((self.out / "pinpoint_DO_NOT_SUBMIT").exists())


class NotebookTests(unittest.TestCase):
    def test_runner_calls_this_module_and_reads_the_earlier_scores(self) -> None:
        import build_wemm_rounds as b

        run = b.runner("wemm_rounds_eval")
        compile(run, "run", "exec")
        self.assertIn("from wemm_rounds_eval import main", run)
        self.assertNotIn("wemm_v12d_eval import", run)
        self.assertNotIn("TRAIN_CODE", run)
        self.assertEqual({k for k in b.RUNS if k not in b.PLACES}, set())
        report = b.stages(True)
        compile(report, "report", "exec")
        self.assertIn('for name in ("precheck", "report"))', report)
        self.assertIn('"encode", "compare", "pinpoint"', b.stages(False))


if __name__ == "__main__":
    unittest.main()
