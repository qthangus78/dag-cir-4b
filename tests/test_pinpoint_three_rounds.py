from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
import run_pinpoint as run
from src.submission.config_trace import has_config_trace


class Scorer:
    def __init__(self) -> None:
        self.calls: list[dict[str, list[str]]] = []

    def score(self, jobs: list) -> dict[tuple[str, str], float]:
        by_query = {r.query_id: [r.candidate_ids[i] for i in idx] for r, idx in jobs}
        self.calls.append(by_query)
        return {(q, image): 0.9 if n < 10 else 0.1 for q, photos in by_query.items() for n, image in enumerate(photos)}


class ThreeRoundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ids = [f"img{i}" for i in range(300)]
        self.rows = [dict(query_id=f"query_{n:05d}", reference_ids=self.ids[:k], modification_text="a different color")
                     for n, k in enumerate([1, 1, 2])]
        paths = {i: f"{i}.jpg" for i in self.ids}
        records = [run.pair.text_record(r, paths, plain=True) for r in self.rows]
        rng = np.random.default_rng(2)
        self.bank = torch.nn.functional.normalize(torch.tensor(rng.standard_normal((300, 16)), dtype=torch.float32))
        self.queries = torch.nn.functional.normalize(torch.tensor(rng.standard_normal((3, 16)), dtype=torch.float32)).numpy()
        refs = {paths[i]: self.bank[n] for n, i in enumerate(self.ids[:2])}
        self.view = run.Gallery(self.ids, list(paths.values()), self.bank, refs, records)

    def test_one_and_two_references_use_three_disjoint_rounds(self) -> None:
        scorer = Scorer()
        pools = run.search(self.view, self.queries, scorer)
        for row in self.rows:
            calls = [part[row["query_id"]] for part in scorer.calls]
            self.assertEqual([len(c) for c in calls], [50, 20, 20])
            photos = {i for c in calls for i in c}
            self.assertEqual(len(photos), 90)
            self.assertFalse(photos.intersection(row["reference_ids"]))
        with patch("filled_fusion.DEVICE", "cpu"), patch.object(run, "voted", wraps=run.voted) as voting:
            ranks = run.finish(pools, self.ids, self.bank.numpy(), self.rows, self.queries)
            voting.assert_called_once()
        cfg, trace = run.load_traced_config(run.CONFIG, root=run.ROOT)
        self.assertEqual(tuple(cfg["rounds"]), run.ROUNDS)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report"
            run.export(dest, self.rows, self.ids, ranks, trace, run.audit())
            diag = json.loads((dest / "pipeline_diagnostics.json").read_bytes())
            self.assertFalse(diag["model_mode"]["valid_for_submission"])
            self.assertTrue(has_config_trace(diag["run_config"]))
            self.assertEqual(diag["compliance_audit"]["total_parameters"], 3_987_925_824)
            self.assertEqual(len(list(dest.glob("*.NEEDS_TA_DO_NOT_SUBMIT.zip"))), 1)
            self.assertEqual(len(list(dest.glob("*.zip"))), 1)
            with self.assertRaises(FileExistsError):
                run.export(dest, self.rows, self.ids, ranks, trace, run.audit())

    def test_fresh_reads_query_fields_and_uses_the_released_adapters(self) -> None:
        import os
        import pyarrow as pa
        import pyarrow.parquet as pq
        from types import SimpleNamespace

        from src.data.schemas import DatasetSplitGuard

        cfg, _ = run.load_traced_config(run.CONFIG, root=run.ROOT)
        query_cfg, _ = run.load_traced_config(run.MAIN, root=run.ROOT)
        cfg.update(queries_sha256=run.query_digest(self.rows), index_sha256=run.digest(self.ids))
        scorer = Scorer()
        backbone = SimpleNamespace(encode_images=lambda photos, batch: self.bank.numpy(),
                                   encode_queries=lambda asked, batch: self.queries,
                                   torch_module=object(), _messages=None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "release"
            data.mkdir()
            (data / "index_signatures.txt").write_text("\n".join(self.ids), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                run.gallery_paths(data, data, cfg)
            for image in self.ids:
                (data / f"{image}.jpg").touch()
            pq.write_table(pa.table(dict(query_id=[r["query_id"] for r in self.rows],
                                         query_image_signature=["img0"] * 3,
                                         query_image_signature2=[None, None, "img1"],
                                         instruction=["a different color"] * 3)), data / "pinpoint_licensed.parquet")
            with (
                patch.dict(os.environ, {DatasetSplitGuard.REGISTRY_ENV_VAR: str(root / "registry.json")}),
                patch.object(DatasetSplitGuard, "MIN_REGISTRY_SIZE", 1),
                patch.object(run.pair, "DEVICE", "cpu"),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(run, "adapter", side_effect=lambda spec: Path(spec["path"])),
                patch("wemm_lora_train.load_wemm", return_value=(backbone, {})),
                patch("wemm_lora_train.attach", return_value=(object(), [])),
                patch("embed_lora.load_adapter") as load,
                patch("embed_lora.set_strength") as strength,
                patch("v11_eval.load_reranker") as rank,
                patch("embed_lora.Reranker", return_value=scorer),
            ):
                pools, ids, _, rows, _ = run.fresh(data, data, root, cfg, query_cfg, {})
            self.assertEqual((ids, rows), (self.ids, self.rows))
            self.assertEqual(pools["r"].shape, (3, 90))
            self.assertEqual(load.call_args.args[2], cfg["query_adapter"]["sha256"])
            self.assertEqual(strength.call_args.args[1], 0.5)
            self.assertEqual(rank.call_args.args[1][0], cfg["reranker_adapter"]["sha256"])
            self.assertTrue((data / ".cs419_eval_only").exists())

    def test_reranker_cannot_skip_pairs(self) -> None:
        with patch.object(Scorer, "score", return_value={}), self.assertRaises(ValueError):
            run.search(self.view, self.queries, Scorer())

    def test_rejects_two_round_input_and_repeated_candidates(self) -> None:
        for count in (70, 90):
            pools = dict(r=np.ones((3, count), dtype=int), p=np.zeros((3, count)), swap=np.zeros(3))
            with self.subTest(count=count), patch("filled_fusion.DEVICE", "cpu"), self.assertRaises(ValueError):
                run.finish(pools, self.ids, self.bank.numpy(), self.rows, self.queries)

    def test_bad_adapter_fails_before_inference(self) -> None:
        with TemporaryDirectory() as tmp:
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (Path(tmp) / name).write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                run.adapter(dict(path=tmp, sha256="a" * 64, config_sha256="b" * 64))


if __name__ == "__main__":
    unittest.main()
