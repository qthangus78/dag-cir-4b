from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

import tests.test_wemm_lora as shared_tests


@unittest.skipIf(shared_tests.torch is None, "torch, peft or a recent transformers is not installed")
class StrengthTests(unittest.TestCase):
    """Three strengths with one and two searches on the small random world of the WeMM LoRA tests."""

    def setUp(self) -> None:
        import wemm_rounds_eval
        import wemm_strength_eval
        import wemm_v12d_eval

        self.module, self.rounds, self.pair, self.world = wemm_strength_eval, wemm_rounds_eval, wemm_v12d_eval, shared_tests.FlowTests("setUp")
        self.world.setUp()
        self.addCleanup(self.world.doCleanups)
        w, self.root = self.world, self.world.root
        self.out, self.run, self.v12d, self.first, self.past = (self.root / n for n in ("out", "v2d", "v12d", "pair", "rounds"))
        for folder in (self.out, self.run / self.pair.VECTORS, self.v12d / "pinpoint_1000_DO_NOT_SUBMIT", self.v12d / "epoch_1", self.first / "scores_v12d",
                       self.first / "pinpoint_DO_NOT_SUBMIT", self.past / "scores_v12d", self.past / "val_vectors"):
            folder.mkdir(parents=True)
        self.folders = {"v2d": self.run, "v12d": self.v12d, "pair": self.first, "rounds": self.past, "mirror": self.root / "mirror"}
        np.save(self.run / "val_queries_lora.npy", w.queries.astype(np.float16))
        for name, values in (("gallery", w.gallery.numpy()), ("references", w.gallery[:24].numpy())):
            np.save(self.past / f"val_vectors/{name}.npy", values.astype(np.float16))
            np.save(self.run / self.pair.VECTORS / f"{name}.npy", values)
        self.names = [q.query_id for q in w.data.queries]
        (self.run / self.pair.VECTORS / "ids.json").write_text(json.dumps({"gallery": w.ids, "queries": self.names, "references": w.ids[:24]}), encoding="utf-8")
        (self.v12d / "epoch_1/adapter_config.json").write_text(json.dumps({"lora_alpha": 64, "r": 32}), encoding="utf-8")
        self.level, self.asked, self.power = 1.0, [], 3.0   # P(yes) of a strength is p ** (1 + power * (1 - strength))
        self.fake, plain = shared_tests.FakeReranker(w.truth, w.photos, self.out), shared_tests.FakeReranker.score

        def score(jobs: list) -> dict:
            self.asked += [(self.level, r.query_id, r.candidate_ids[k]) for r, rows in jobs for k in rows]
            return {key: p ** (1 + self.power * (1 - self.level)) for key, p in plain(self.fake, jobs).items()}

        self.fake.score = score
        self.scores(self.v12d / "p_yes_v12d.jsonl", range(0, 400, 2))
        self.scores(self.first / "scores_v12d/p_yes_new.jsonl", range(1, 400, 2))
        self.scores(self.past / "scores_v12d/p_yes_new.jsonl", range(3))
        self.scores(self.v12d / "pinpoint_1000_DO_NOT_SUBMIT/p_yes.jsonl", range(400))
        (self.first / "pinpoint_DO_NOT_SUBMIT/p_yes_pinpoint.jsonl").write_text("", encoding="utf-8")
        self.asked.clear()
        m, r, p, real = self.module, self.rounds, self.pair, self.pair.open_view
        rows = [dict(query_id=n, reference_ids=[f"p{k}"], modification_text="red") for k, n in enumerate(self.names)][::-1]
        self.unpacked: set[str] = set()
        for change in (patch.object(m, "settings", lambda: w.cfg), patch.object(r, "settings", lambda: w.cfg), patch("wemm_lora_eval.settings", lambda: w.cfg),
                       patch.object(m, "DEPTH", 14), patch.object(r, "ONE", {"top100": 20, "top80": 16, "top70": 14}), patch.object(r, "FIRST", 10),
                       patch.object(r, "NEW", 4), patch.object(r, "TOP", 5), patch.object(m, "MAX_CHANGE", 1.0), patch.object(p, "SAMPLE", 24),
                       patch.object(p, "DEVICE", "cpu"), patch.object(p, "open_val", lambda *a: (w.data, w.stored)),
                       patch.object(p, "open_view", lambda d, s, f: real(d, s, f, "cpu")), patch.object(p, "open_v12d", lambda *a: self.fake),
                       patch.object(p, "lora_queries", lambda *a: {p.ADAPTER: w.queries}), patch.object(p, "release_queries", lambda path: rows),
                       patch("embed_lora_pinpoint.unpack", lambda a, wanted, c: self.unpacked.update(wanted)),
                       patch.object(m, "use_level", lambda model, value, scale: setattr(self, "level", value)), patch("sys.stdout", io.StringIO())):
            change.start()
            self.addCleanup(change.stop)

    def scores(self, path, photos: range) -> None:
        records = [shared_tests.record(n, [f"p{k}"]) for k, n in enumerate(self.names)]
        for r in records:
            r.candidate_ids = [f"p{n}" for n in photos]
        found = self.fake.score([(r, list(range(len(photos)))) for r in records])
        path.write_text("".join(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items()), encoding="utf-8")

    def compare(self, deadline: float = float("inf")) -> dict:
        self.module.compare(self.folders, None, "", self.root, self.out, deadline)
        return json.loads((self.out / "lock.json").read_text(encoding="utf-8"))

    def test_six_settings_are_measured_locked_and_reported(self) -> None:
        m = self.module
        lock = self.compare()
        self.assertEqual((set(lock["overall"]), lock["queries"], self.level), (set(m.SETTINGS), 24, 1.0))
        self.assertLessEqual(lock["parameters"], 4_000_000_000)
        self.assertGreater(min(lock["checks"]["effect"].values()), 0.01)
        new = [key for key in self.asked if key[0] != 1.0]
        self.assertEqual(len(new), len(set(new)))                      # no pair is scored twice at one strength
        self.assertTrue(2 * 24 * 14 < len(new) <= 2 * 24 * 18)         # 14 photos, then at most 4 new ones
        for level, value in m.LEVELS.items():
            if level != m.USUAL:
                lines = (self.out / f"scores_val/p_yes_{level}.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual({(value, q, i) for q, i, _ in map(json.loads, lines)}, {k for k in new if k[0] == value})
        before = (self.out / "lock.json").read_bytes()
        m.pinpoint(self.folders, self.root, self.out, float("inf"))
        report = json.loads((self.out / "pinpoint_DO_NOT_SUBMIT/run.json").read_text(encoding="utf-8"))
        self.assertEqual({k: v["complete"] for k, v in report["runs"].items()}, dict.fromkeys(m.SETTINGS, True))
        self.assertEqual((report["labels_read"], before), (False, (self.out / "lock.json").read_bytes()))
        for name in m.SETTINGS:   # same photos, vectors and scores as on validation, so the rankings must be the same
            lines = (self.out / f"pinpoint_DO_NOT_SUBMIT/sample1000_{name}.jsonl").read_text(encoding="utf-8").splitlines()
            ranked, wanted = {r["query_id"]: r["ranking"] for r in map(json.loads, lines)}, json.loads((self.out / f"ranking_{name}.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(np.mean([ranked[q] == wanted[q] for q in self.names]), 0.9)   # validation vectors are rounded to half precision
            self.assertTrue({i for r in ranked.values() for i in r} <= self.unpacked)

    def test_strength_that_is_not_applied_stops_the_run(self) -> None:
        self.power = 0.0
        with self.assertRaisesRegex(RuntimeError, "not applied"):
            self.compare()
        self.assertFalse((self.out / "lock.json").exists())

    def test_other_baseline_or_time_limit_locks_nothing(self) -> None:
        with patch.object(self.module, "MAX_CHANGE", 0.0), self.assertRaisesRegex(RuntimeError, "not 0.566928"):
            self.compare()
        with self.assertRaises(FileNotFoundError):
            self.compare(deadline=float("-inf"))
        self.module.pinpoint(self.folders, self.root, self.out, float("inf"))
        self.assertFalse((self.out / "pinpoint_DO_NOT_SUBMIT").exists())

    def test_rule(self) -> None:
        m, w = self.module, self.world
        base = np.full((24, 2), 0.3) + 0.01 * np.random.default_rng(0).random((24, 2))
        noise = 0.05 * np.random.default_rng(1).normal(size=(24, 2))

        def choose(**change) -> dict:
            return m.choose({name: base + change.get(name, 0) for name in m.SETTINGS}, w.data.queries, w.cfg)

        self.assertEqual(choose()["chosen"], "s100")
        self.assertEqual(choose(s050=0.01, s075=0.02)["chosen"], "s075")
        self.assertEqual(choose(s050=noise - noise.mean(0) + 0.002)["chosen"], "s100")   # higher, but within sampling noise
        second = choose(s050_round=0.03, s075=0.02)
        self.assertEqual((second["chosen"], second["strength"], second["searches"], second["photos_scored"]), ("s050_round", 0.5, 2, 14))
        with self.assertRaisesRegex(ValueError, "Incomplete validation"):
            m.choose({"s100": base, "s050": base}, w.data.queries, w.cfg)


@unittest.skipIf(shared_tests.torch is None, "torch, peft or a recent transformers is not installed")
class LevelTests(unittest.TestCase):
    def test_half_strength_adds_half_of_the_lora(self) -> None:
        import torch
        from peft import LoraConfig, get_peft_model

        import wemm_strength_eval as m

        torch.manual_seed(0)
        inner = torch.nn.Sequential(torch.nn.Linear(6, 6))
        model = get_peft_model(inner, LoraConfig(r=2, lora_alpha=4, target_modules=["0"], init_lora_weights=False)).eval()
        reranker, x, scale = SimpleNamespace(scorer=SimpleNamespace(model=model)), torch.randn(3, 6), {"alpha": 4, "rank": 2}
        with torch.no_grad():
            full = model(x)
            with model.disable_adapter():
                plain = model(x)
            for value in (0.5, 0.75, 1.0):
                m.use_level(reranker, value, scale)
                torch.testing.assert_close(model(x), plain + value * (full - plain))


class NotebookTests(unittest.TestCase):
    def test_runner_reads_the_stored_vectors_and_scores(self) -> None:
        import build_wemm_strength as b

        run = b.stages()
        compile(run, "run", "exec")
        self.assertIn("from wemm_strength_eval import main", run)
        self.assertIn('for name in ("precheck", "compare", "pinpoint"))', run)
        self.assertNotIn("TRAIN_CODE", run)
        self.assertEqual({k for k in b.RUNS if k not in b.PLACES}, set())
        self.assertIn("val_vectors/gallery.npy", b.RUNS["rounds"][2])


if __name__ == "__main__":
    unittest.main()
