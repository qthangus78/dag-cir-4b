from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import tests.test_wemm_lora as shared_tests

torch = shared_tests.torch
SKIP = unittest.skipIf(torch is None, "torch, peft or a recent transformers is not installed")


@SKIP
class RankingLossTests(unittest.TestCase):
    LINE = [0.68, 0.75, 0.21, 0.60, 0.70, 0.66]   # target, close wrong, easy wrong, second target, wrong, wrong

    def sample(self, hard: list[int], labelled: tuple = (0, 1, 2), signs: tuple = (1., -1., -1.), weights: tuple = (1., .5, .5)) -> object:
        from wemm_lora_v2b import WeightedSample

        return WeightedSample("q", "CIRR", ["r"], "t", 1.0, torch.tensor([0, 1]), torch.tensor([2., -2.]), torch.tensor(labelled), torch.tensor(signs),
                              torch.tensor(weights), hard=torch.tensor(hard, dtype=torch.long))

    def test_only_wrong_photos_inside_the_margin_pay(self) -> None:
        from wemm_lora_v2b import hard_ranking

        line = torch.tensor(self.LINE, requires_grad=True)
        loss = hard_ranking(line, self.sample([1, 2]), 0.05, 4)
        self.assertAlmostEqual(loss.item(), (0.05 + 0.75 - 0.68) / 2, places=6)   # the photo at 0.21 has no loss
        loss.backward()
        self.assertEqual(line.grad.tolist(), [-0.5, 0.5, 0.0, 0.0, 0.0, 0.0])

    def test_the_closest_wrong_photos_are_taken_and_targets_keep_their_weight(self) -> None:
        from wemm_lora_v2b import hard_ranking

        sample = self.sample([2, 5, 1, 4], (0, 3, 1, 2, 4, 5), (1., 1., -1., -1., -1., -1.), (.75, .25, 1., 1., 1., 1.))
        value = hard_ranking(torch.tensor(self.LINE), sample, 0.05, 2)
        gap = lambda target: np.mean([max(0, 0.05 + wrong - target) for wrong in (0.75, 0.70)])
        self.assertAlmostEqual(value.item(), 0.75 * gap(0.68) + 0.25 * gap(0.60), places=6)

    def test_no_checked_photo_means_no_loss(self) -> None:
        from wemm_lora_v2b import hard_ranking

        self.assertEqual(hard_ranking(torch.tensor(self.LINE), self.sample([]), 0.05, 4).item(), 0.0)

    def test_v2d_keeps_three_terms_and_v3_adds_the_fourth(self) -> None:
        from wemm_lora_v2b import losses, settings

        sample = shared_tests.V2BTests().sample()
        sample.hard = sample.labelled[sample.signs < 0]
        cosine, blocked = torch.linspace(0.9, 0.1, 7)[None], torch.zeros(1, 7, dtype=torch.bool)
        cfg = settings("v2d")["loss"] | {"sigmoid_bias": -8.0}
        old = losses(cosine, [sample], blocked, cfg)
        new = losses(cosine, [sample], blocked, cfg | dict(hard_weight=2.0, hard_margin=0.05, hard_top=4))
        self.assertEqual((old.shape, new.shape), ((1, 3), (1, 4)))
        torch.testing.assert_close(new[:, :3], old)

    def test_settings_change_only_the_ranking_loss_and_the_keep_weight(self) -> None:
        from wemm_lora_v2b import VARIANTS, settings

        fixture = dict(keep_weights=[1.0], validation=dict(strength=0.5), stop_minutes=10,
                       kill_minutes=dict(precheck=1, train=8, compare=12))
        with patch("wemm_lora_v2b.v3_config", return_value=json.dumps(fixture).encode()):
            old, new = settings("v2d"), settings("v3")
        self.assertEqual({k: new[k] for k in old if k != "keep"}, {k: v for k, v in old.items() if k != "keep"})
        self.assertEqual((new["keep"], VARIANTS["v3"]), (old["keep"] | {"weights": [1.0]}, "v11c"))
        self.assertEqual(new["validation"]["strength"], old["strength"]["default"])
        order = [new["kill_minutes"][k] for k in ("precheck", "train", "compare")]
        self.assertEqual(order, sorted(order))
        self.assertLess(new["stop_minutes"], order[-1])


@SKIP
class HardPhotoTests(unittest.TestCase):
    ROW = dict(query_id="q", negatives=[(i, 0.1) for i in ("reviewed", "big", "eight", "yes", "unknown", "gone", "target")])
    LABEL = dict(positive_ids=["target"], hard_negative_ids=["reviewed", "big", "eight", "yes", "unknown"], reviewed_negative_ids=["reviewed"],
                 qwen32b_negative_ids=["big"])

    def test_unchecked_and_dropped_labels_stay_out(self) -> None:
        from wemm_lora_v2b import hard_ids

        scores = dict(reviewed=0.9, eight=0.1, yes=0.7, gone=0.1)
        self.assertEqual(hard_ids(self.ROW, self.LABEL, scores, 0.5), ["reviewed", "big", "eight"])   # a review outranks the 8B
        for key in ("review_rejected_target_ids", "qwen32b_rejected_target_ids"):
            self.assertEqual(hard_ids(self.ROW, self.LABEL | {key: ["target"]}, scores, 0.5), [])

    def test_positions_must_name_negatives_of_the_row(self) -> None:
        from wemm_lora_v2b import attach_hard

        self.assertEqual(attach_hard([self.ROW], [[2, 0]])[0]["hard_ids"], ["eight", "reviewed"])
        for wrong in ([[7]], [[-1]], [[1, 1]], [[0], [0]]):
            with self.subTest(wrong), self.assertRaises(ValueError):
                attach_hard([self.ROW], wrong)


@SKIP
class RunTests(unittest.TestCase):
    def test_a_run_trains_one_adapter_per_ranking_weight_from_the_same_start(self) -> None:
        from embed_lora import query_vectors
        from wemm_lora_plan import settings
        import wemm_lora_train as m
        import wemm_lora_v2b as v2b

        def prepare(self: object, group: list, texts: list[str]) -> object:
            ids = torch.tensor([[3 + int(t), 4, 2] for t in texts])
            return shared_tests.Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

        def row(n: int) -> dict:
            return dict(query_id=f"q{n}", source="CIRR", text=str(n), reference_ids=[f"r{n}"], listwise=[(f"g{n}", 2.0), (f"g{n + 1}", -2.0)],
                        positives=[(f"g{n}", 1.0)], negatives=[(f"g{n + 1}", 0.5)])

        lora, module = shared_tests.TrainTests.LORA, shared_tests.tiny_wemm()
        size = 4 * sum(x.in_features + x.out_features for n, x in module.named_modules()
                       if isinstance(x, torch.nn.Linear) and n.rsplit(".", 1)[-1] in lora["projections"])
        backbone = SimpleNamespace(torch_module=module, device="cpu", model_name="tiny", _messages=None)
        gallery = np.random.default_rng(0).normal(size=(80, 32)).astype(np.float32)
        backbone.encode_images = lambda paths, batch: gallery[:len(paths)]

        def encode_queries(asked: list, batch: int) -> np.ndarray:
            with torch.no_grad():
                return query_vectors(backbone, prepare(None, [], [text for _, text in asked])).numpy()

        backbone.encode_queries = encode_queries
        data = dict(schedule="s", photo_pack_sha256="own", epoch=[row(n) for n in range(6)], probe=[row(n) for n in range(6, 8)])
        kept = [dict(query_id=f"k{n}", source="CIRR", reference_ids=[f"p{n}"], text=str(n)) for n in range(10, 20)]
        data["files"] = {i: ["base", f"{i}.jpg"] for i in [*(f"{a}{n}" for a in "rg" for n in range(9)), *(f"p{n}" for n in range(10, 20))]}
        count = lambda rows: dict(queries=len(rows), teacher_pairs=2 * len(rows), positives=len(rows), negatives=len(rows), restored=0)
        small = v2b.settings("v2d") | dict(schedule="s", expected={k: count(data[k]) for k in ("epoch", "probe")})
        small["keep"] = small["keep"] | {"queries": 10, "weights": [1.0]}
        small["hard"] = dict(top=4, max_teacher=0.5, weights=[1e-6, 50.0], margin=0.3, expected=dict(queries=5, pairs=5))
        cfg = settings()
        cfg["lora"] = lora | {"parameters": size}
        cfg["train"] |= dict(batch=2, micro=2, lr=3e-2, loader_workers=1, log_steps=1, hidden_depth=2, min_kl_drop=-10.0)
        nothing = SimpleNamespace(assert_trainable=lambda *a: None, assert_no_eval_overlap=lambda *a: None)
        with TemporaryDirectory() as name, patch("embed_lora.QueryBatches.prepare", prepare), patch("sys.stdout", io.StringIO()), \
                patch.multiple(m, settings=lambda: cfg, load_pack=lambda *a: data, load_wemm=lambda f: (backbone, None), use_layout=lambda *a: None,
                               unpack_photos=lambda files, *a: {i: i for i in files}, total_parameters=lambda *a: 0, Guard=nothing), \
                patch.object(v2b, "settings", lambda variant: small), patch.object(v2b, "Guard", nothing), \
                patch("torch.cuda.max_memory_allocated", lambda: 0):
            root = Path(name)
            places = dict(schedule="s", epoch=[[0]] * 5 + [[]], probe=[[0], [0]])
            for file, value in (("keep", kept), ("texts", {}), ("hard", places)):
                (root / f"{file}.json").write_text(json.dumps(value), encoding="utf-8")
            digest = lambda file: hashlib.sha256((root / f"{file}.json").read_bytes()).hexdigest()
            real = m.sha
            folders = {k: root / k for k in (*m.ARCHIVES, "lasco", "base", "wemm")} | {k: root / f"{k}.json" for k in ("keep", "hard")}
            provenance = dict(variant="v3", train_pack_sha256="", **{f"{k}_sha256": digest(k) for k in ("texts", "keep", "hard")})
            with patch.object(m, "sha", lambda path: "own" if path == folders["own"] else real(path)):
                arguments = folders, root / "pack", root / "texts.json", root / "out", root / "scratch", time.monotonic()
                m.run(*arguments, provenance)
                with self.assertRaisesRegex(ValueError, "ranking loss"):
                    m.run(*arguments, provenance | {"hard_sha256": "x"})
            summary = json.loads((root / "out/summary.json").read_text(encoding="utf-8"))
            names = ["hard_1e-06", "hard_50"]
            self.assertEqual((summary["status"], summary["variant"], list(summary["adapters"]), summary["kept_seen"]), ("complete", "v3", names, 10))
            self.assertEqual((list(summary["held_kl"]), list(summary["held_ranking"])), (["start", *names], ["start", *names]))
            self.assertLess(summary["held_ranking"]["hard_50"], summary["held_ranking"]["hard_1e-06"])   # a strong weight is really felt
            self.assertEqual(summary["ranking_before"]["all"]["queries"], 5)
            logs = [[json.loads(x) for x in (root / f"out/train_{n}.jsonl").read_text(encoding="utf-8").splitlines()] for n in names]
            self.assertEqual(logs[0][0]["kl_bce_nce_hard"], logs[1][0]["kl_bce_nce_hard"])   # same start and same first batch
            self.assertNotEqual(logs[0][-1]["kl_bce_nce_hard"], logs[1][-1]["kl_bce_nce_hard"])


@SKIP
class ChoiceTests(unittest.TestCase):
    RULES = dict(baseline=0.5, max_change=0.0005, strength=0.5, depth=80)

    def choose(self, **gains: float) -> dict:
        from wemm_lora_plan import settings
        from wemm_v3_eval import choose

        noise = np.random.default_rng(0).normal(0, 0.02, (60, 2))
        records = [shared_tests.record(f"q{n}", [f"r{n}"]) for n in range(60)]
        return choose({"v2d": np.full((60, 2), 0.5)} | {k: 0.5 + v + noise - noise.mean(0) for k, v in gains.items()}, records,
                      settings() | {"bootstrap": 300}, self.RULES)

    def test_v3_needs_a_gain_beyond_noise(self) -> None:
        self.assertEqual(self.choose(hard_2=0.05, hard_5=0.02)["chosen"], "hard_2")
        weak = self.choose(hard_2=0.0005, hard_5=-0.02)
        self.assertEqual((weak["chosen"], weak["candidate"]), ("v2d", "hard_2"))
        self.assertLessEqual(weak["parameters"], 4_000_000_000)

    def test_other_baseline_or_missing_adapter_is_refused(self) -> None:
        from wemm_lora_plan import settings
        from wemm_v3_eval import choose

        records = [shared_tests.record(f"q{n}", [f"r{n}"]) for n in range(4)]
        with self.assertRaisesRegex(RuntimeError, "V2-D"):
            choose({"v2d": np.full((4, 2), 0.6), "hard_2": np.ones((4, 2))}, records, settings(), self.RULES)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            choose({"v2d": np.full((4, 2), 0.5)}, records, settings(), self.RULES)

    def test_compare_scores_every_adapter_and_locks(self) -> None:
        import wemm_v3_eval as m
        import wemm_v12d_eval as pair
        import wemm_lora_v2b as v2b

        w = shared_tests.FlowTests("setUp")
        w.setUp()
        self.addCleanup(w.doCleanups)
        root, out = w.root, w.root / "out"
        for folder in ("out", "lora", "v2d", "v12d", "pair/scores_v12d", "rounds/scores_v12d", "rounds/val_vectors"):
            (root / folder).mkdir(parents=True)
        for name in ("gallery", "references"):
            np.save(root / f"rounds/val_vectors/{name}.npy", np.load(root / f"vectors/{name}.npy").astype(np.float16))
        np.save(root / "v2d/val_queries_lora.npy", w.queries.astype(np.float16))
        fake = shared_tests.FakeReranker(w.truth, w.photos, out / "scores_v12d")
        records = [shared_tests.record(q.query_id, q.reference_ids) for q in w.data.queries]
        for file, photos in (("v12d/p_yes_v12d.jsonl", range(0, 200)), ("pair/scores_v12d/p_yes_new.jsonl", range(200, 390)), ("rounds/scores_v12d/p_yes_new.jsonl", range(0))):
            for r in records:
                r.candidate_ids = [f"p{n}" for n in photos]
            found = fake.score([(r, list(range(len(photos)))) for r in records])
            (root / file).write_text("".join(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items()), encoding="utf-8")
        rules = dict(depth=20, strength=0.5, baseline=0.5, max_change=1.0)
        summary = dict(variant="v3", status="complete", adapters={"hard_2": "a", "hard_5": "b"})
        folders, real = {k: root / k for k in ("v2d", "v12d", "pair", "rounds")}, pair.open_view
        moved = {"hard_2@0.5": w.better, "hard_5@0.5": w.queries}
        with patch.object(m, "settings", lambda: w.cfg), patch("wemm_lora_eval.settings", lambda: w.cfg), \
                patch.object(m, "training_settings", lambda name: {"validation": rules, "validation_queries": 24}), \
                patch.object(pair, "open_val", lambda *a: (w.data, w.stored)), patch.object(pair, "open_view", lambda d, s, f: real(d, s, f, "cpu")), \
                patch.object(pair, "open_v12d", lambda *a: fake), patch.object(pair, "lora_queries", lambda *a: moved), patch("sys.stdout", io.StringIO()):
            (root / "lora/summary.json").write_text(json.dumps(summary | {"status": "incomplete"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unfinished"):
                m.compare(folders, Path(), "", root / "lora", root, out, float("inf"))
            (root / "lora/summary.json").write_text(json.dumps(summary), encoding="utf-8")
            m.compare(folders, Path(), "", root / "lora", root, out, float("inf"))
        lock = json.loads((out / "lock.json").read_text(encoding="utf-8"))
        self.assertEqual((set(lock["overall"]), lock["candidate"], lock["queries"]), ({"v2d", "hard_2", "hard_5"}, "hard_2", 24))
        self.assertAlmostEqual(lock["gain_over_v2d"]["hard_5"]["gain"], 0.0, places=3)
        self.assertIn("MERIT", lock["by_group"]["hard_2"])
        self.assertFalse(lock["valid_for_submission"])


@SKIP
class NotebookTests(unittest.TestCase):
    def test_v3_rejects_changed_settings_from_either_source(self) -> None:
        import wemm_lora_v2b as variant

        with TemporaryDirectory() as folder, patch.object(variant, "CONFIGS", Path(folder)):
            with patch.object(variant, "_notebook_v3_config", return_value=b"changed: true"):
                with self.assertRaisesRegex(ValueError, "differs"):
                    variant.v3_config()
            (Path(folder) / "wemm_lora_v3.yaml").write_bytes(b"changed: true")
            with self.assertRaisesRegex(ValueError, "differs"):
                variant.v3_config()

    def test_training_sees_no_evaluation_input(self) -> None:
        import build_wemm_v3 as b

        run = b.runner()
        compile(run, "v3", "exec")
        self.assertFalse(set(b.TRAIN_PLACES) & {"coco", "eval_pack", "mirror", *b.RUNS})
        self.assertLess(run.index('evaluate("precheck"'), run.index('stage("train"'))
        self.assertLess(run.index('stage("train"'), run.index('evaluate("compare"'))
        self.assertIn("if trained:", run)

    def test_every_input_is_located_and_verified(self) -> None:
        import build_wemm_v3 as b

        digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        with TemporaryDirectory() as folder:
            root, work = Path(folder) / "input", Path(folder) / "work"
            keys = {k: b.BAO_FILES[k][0] for k in ("photos", "round1", "supplement", "own", "coco", "lasco", "model", "eval_pack")}
            keys |= {k: b.V2C_FILES[k][0] for k in ("train_pack", "texts")} | {"keep": b.KEEP}
            places = {k: root / f"set_{k}" / name for k, name in keys.items()}
            extra = [root / "qwen/shared_qwen_inputs/manifest.json", root / "gallery/images/images_0.zip", root / "set_eval_pack/wemm_lists.bin",
                     *(root / f"run_{key}" / name / "lora/x/adapter_model.safetensors" for key, (_, name, _) in b.RUNS.items())]
            for path in (*places.values(), *extra):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(path.name.encode())
            for key, member in (("photos", "CIRR/dev/a.png"), ("model", "wemm_inputs/summary.json")):
                with ZipFile(places[key], "w") as archive:
                    archive.writestr(member, "x")
            scope = dict(INPUT=root, WORK=work, FILES={k: (keys[k], digest(p)) for k, p in places.items()}, NEEDED=b.NEEDED, STARTED=0.0,
                         RUN_NAMES={name: key for key, (_, name, _) in b.RUNS.items()}, digest=digest, os=os, Path=Path, time=time)
            with patch("builtins.print"):
                exec(b.LOCATE, scope)
            self.assertEqual(set(scope["PLACES"]), set(b.NEEDED))
            for key, (_, name, _) in b.RUNS.items():
                self.assertEqual(Path(scope["PLACES"][key]).name, name)


if __name__ == "__main__":
    unittest.main()
