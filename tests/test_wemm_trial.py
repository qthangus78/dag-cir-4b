from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from typing import Any, Iterator
import unittest
from unittest import mock
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "kaggle"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import build_wemm_trial as builder
from src.models.param_auditor import PipelineComplianceAuditor
import vocab_prune
import wemm_data
import wemm_trial as trial

CONFIG = wemm_data.comparison_settings()
TEXTS = ["make it red and add a side-on view", "a four-piece set, without the T-shirt", "把它变成红色的衣服", "The TV's screen is off."]


def tiny_tokenizer() -> str:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer, tokenizer.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.train_from_iterator(TEXTS * 4, trainers.BpeTrainer(vocab_size=600, min_frequency=2, show_progress=False,
                                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.add_special_tokens(["<|image_pad|>", "<embedding>"])
    tokenizer.post_processor = processors.TemplateProcessing(single="$A <embedding>", special_tokens=[("<embedding>", tokenizer.token_to_id("<embedding>"))])
    return tokenizer.to_str()


class VocabularyTest(unittest.TestCase):
    def setUp(self) -> None:
        from tokenizers import Tokenizer

        self.document = tiny_tokenizer()
        self.old = Tokenizer.from_str(self.document)
        text, self.rows = vocab_prune.prune_tokenizer(self.document)
        self.new = Tokenizer.from_str(text)

    def test_english_text_keeps_its_tokens_and_the_embedding_token(self) -> None:
        for text in (TEXTS[0], TEXTS[1], TEXTS[3], "<|image_pad|>make it red"):
            before, after = self.old.encode(text), self.new.encode(text)
            self.assertEqual(before.tokens, after.tokens)
            self.assertEqual(before.ids, [self.rows[i] for i in after.ids])
            self.assertEqual(after.tokens[-1], "<embedding>")

    def test_other_text_is_split_smaller_but_not_lost(self) -> None:
        before, after = self.old.encode(TEXTS[2]), self.new.encode(TEXTS[2])
        self.assertGreater(len(after.ids), len(before.ids))
        self.assertEqual(self.new.decode(after.ids), TEXTS[2])
        self.assertEqual(vocab_prune.changed({"a": before.ids, "b": self.old.encode(TEXTS[0]).ids},
                                             {"a": after.ids, "b": self.new.encode(TEXTS[0]).ids}, self.rows), {"a"})

    def test_new_numbers_have_no_gaps(self) -> None:
        self.assertEqual(sorted(self.new.get_vocab().values()), list(range(len(self.rows))))
        self.assertLess(len(self.rows), self.old.get_vocab_size())

    def test_english_rule(self) -> None:
        symbols = vocab_prune.byte_symbols()
        self.assertEqual(sorted(symbols.values()), list(range(256)))
        written = {b: s for s, b in symbols.items()}
        for text, kept in ((" red", True), ("-on", True), (" (", True), ("'s", True), ("RED", True), ("iPhone", False), ("é", False), ("đ", False),
                           (" màu", False), ("把", False)):
            self.assertEqual(vocab_prune.is_english("".join(written[b] for b in text.encode()), symbols), kept, text)

    def test_model_and_processor_are_cut_together(self) -> None:
        image = self.old.token_to_id("<|image_pad|>")
        table = torch.nn.Embedding(self.old.get_vocab_size() + 5, 3)
        reference = table.weight.detach().clone()
        model = SimpleNamespace(language_model=SimpleNamespace(embed_tokens=table),
                                config=SimpleNamespace(image_token_id=image, text_config=SimpleNamespace(vocab_size=0)))
        tokenizer = SimpleNamespace(backend_tokenizer=self.old, _tokenizer=self.old)
        tokenizer.convert_tokens_to_ids = lambda token: tokenizer._tokenizer.token_to_id(token)
        processor = SimpleNamespace(tokenizer=tokenizer, image_token="<|image_pad|>", image_token_id=image)
        rows = vocab_prune.prune_model(model, processor)
        ids = tokenizer._tokenizer.encode(TEXTS[0]).ids
        self.assertTrue(torch.equal(table(torch.tensor(ids)), reference[self.old.encode(TEXTS[0]).ids]))
        self.assertEqual((len(table.weight), model.config.text_config.vocab_size), (len(rows), len(rows)))
        self.assertEqual(rows[model.config.image_token_id], image)
        self.assertEqual(processor.image_token_id, model.config.image_token_id)


class DataTest(unittest.TestCase):
    def test_main_settings_exclude_offline_experiments(self) -> None:
        main = yaml.safe_load(wemm_data.CONFIG.read_bytes())
        self.assertTrue({"circo", "rule", "lasco", "teacher"}.isdisjoint(main))
        self.assertIn(main["wording"], main["embedder"]["query_instructions"])
        self.assertEqual(main["depth"], trial.pipeline()["reranker"]["adaptive_gate"]["stage1_pool_size"])
        self.assertLessEqual(main["total_parameters"], 4_000_000_000)
        self.assertEqual(wemm_data.selection_settings()["lasco"]["queries"], 5000)

    def test_photos_are_stored_at_reading_size(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "release.zip", "w") as archive:
                for n in range(3):
                    stream = BytesIO()
                    noise = np.random.default_rng(n).integers(0, 255, (48, 64, 3), dtype=np.uint8)
                    Image.fromarray(noise).resize((640, 480)).save(stream, "JPEG")
                    archive.writestr(f"unlabeled2017/{n:012d}.jpg", stream.getvalue())
            self.assertEqual(wemm_data.pack_photos(root / "release.zip", root / "small.zip", 262144, 90), 3)
            with ZipFile(root / "small.zip") as archive:
                self.assertEqual(archive.namelist(), [f"{n:012d}.jpg" for n in range(3)])
                content = archive.read("000000000000.jpg")
        with Image.open(BytesIO(content)) as photo:
            size = photo.size
        self.assertTrue(size[0] % 32 == size[1] % 32 == 0 and size[0] * size[1] <= 262144)
        with Image.open(BytesIO(wemm_data.shrink(content, 262144, 90))) as again:
            self.assertEqual(again.size, size)

    def test_circo_leaves_out_the_trained_queries(self) -> None:
        rows = [{"id": n, "reference_img_id": n, "gt_img_ids": [n + 10], "shared_concept": "a dog", "relative_caption": "is running"} for n in range(3)]
        with TemporaryDirectory() as tmp:
            photos = Path(tmp) / "photos"
            photos.mkdir()
            for n in (0, 1, 2, 10, 12):
                (photos / f"{n:012d}.jpg").write_bytes(b"x")
            trial.circo_set(rows, [1], photos, Path(tmp) / "set", {"coco2017:000000000010": "visual/10.jpg"})
            corpus = {c["image_id"]: c["image_path"] for c in json.loads((Path(tmp) / "set/corpus_val.json").read_bytes())}
            queries = json.loads((Path(tmp) / "set/queries_val.json").read_bytes())
            self.assertEqual([q["query_id"] for q in queries], ["circo:val:0", "circo:val:2"])
            self.assertEqual((queries[0]["modification_text"], queries[0]["positive_ids"]), ("a dog is running", ["coco2017:000000000010"]))
            self.assertEqual(corpus["coco2017:000000000010"], "visual/10.jpg")
            self.assertEqual(corpus["coco2017:000000000012"], str(photos / "000000000012.jpg"))
            with self.assertRaises(FileNotFoundError):
                trial.circo_set(rows, [], photos, Path(tmp) / "set", {})

    def test_the_trained_list_is_the_one_of_the_train_pack(self) -> None:
        self.assertEqual(220 - len(set(CONFIG["circo"]["trained"])), CONFIG["circo"]["queries"])
        source = ROOT / "data/cirr_distill/circo_provenance.json"
        picks = ROOT / "data/cirr_distill/queries_train.json"
        if not (source.is_file() and picks.is_file()):
            self.skipTest("The train pack is not on this machine")
        trained = {int(q["query_id"].split(":")[-1]) for q in json.loads(picks.read_bytes()) if q["query_id"].startswith("circo:")}
        self.assertEqual(trained, set(CONFIG["circo"]["trained"]))


class MergeTest(unittest.TestCase):
    def test_new_queries_and_hard_photos_join_the_earlier_set(self) -> None:
        from src.data.cirr_dataset import CIRRDataset

        def coco(n: int) -> str:
            return f"coco2017:{n:012d}"

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            earlier, photos = root / "earlier", root / "photos"
            for folder in (earlier, photos):
                folder.mkdir()
            for path in [earlier / "1.jpg", earlier / "7.jpg", earlier / "ref.jpg", *(photos / f"{n:012d}.jpg" for n in range(10))]:
                path.write_bytes(b"x")
            (earlier / "corpus_val.json").write_text(json.dumps([{"image_id": coco(1), "image_path": "1.jpg"}, {"image_id": coco(7), "image_path": "7.jpg"}]))
            (earlier / "queries_val.json").write_text(json.dumps([{
                "query_id": "circo:val:0", "source": "CIRCO", "reference_ids": [coco(0)], "reference_paths": ["ref.jpg"], "modification_text": "a dog is running",
                "positive_ids": [coco(1), coco(7)]}]))
            rows = [{"id": n, "reference_img_id": n * 2, "gt_img_ids": [n + 1], "shared_concept": "a dog", "relative_caption": "is running"} for n in range(2)]
            before = CIRRDataset(earlier, split="val")
            trial.circo_set(rows, [], photos, root / "circo", {coco(0): str(earlier / "ref.jpg"), coco(1): str(earlier / "1.jpg")})
            circo = CIRRDataset(root / "circo", split="val")
            records = [SimpleNamespace(candidate_ids=[coco(1), coco(5)]), SimpleNamespace(candidate_ids=[coco(6), coco(5)])]
            report = trial.merged_set(before, circo, records, root / "visual")
            merged = CIRRDataset(root / "visual", split="val")
        self.assertEqual([q.query_id for q in merged.queries], ["circo:val:0", "circo:val:1"])
        self.assertEqual(merged.qrels["circo:val:0"].positive_ids, {coco(1), coco(7)})      # reviewed labels of the earlier set stay
        self.assertEqual(merged.queries[0].reference_paths, before.queries[0].reference_paths)
        self.assertEqual([c.image_path for c in merged.corpus[:2]], [c.image_path for c in before.corpus])
        # Photos 5 and 6 are hard, 0 and 2 are references, 2 is also the label of the new query. The other photos stay out.
        self.assertEqual({c.image_id for c in merged.corpus}, {coco(n) for n in (0, 1, 2, 5, 6, 7)})
        self.assertEqual((report["queries"], report["gallery"], report["new_queries"], report["added_only_as_label_or_reference"]), (2, 6, ["circo:val:1"], 2))

    def test_the_current_embedder_picks_the_photos(self) -> None:
        names = [f"p{n}" for n in range(6)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "circo_qwen").mkdir()
            np.save(root / "circo_qwen/queries_qwen.npy", np.array([[0.1, 0.9, 0.2, 0.8, 0.3, 0.0]], dtype=np.float32))
            np.save(root / "circo_qwen/gallery.npy", np.eye(6, dtype=np.float32))
            np.save(root / "circo_qwen/references.npy", np.eye(6, dtype=np.float32)[1:2])
            (root / "queries_val.json").write_text(json.dumps([{"query_id": "q", "source": "CIRCO"}]))
            query = SimpleNamespace(query_id="q", reference_ids=["p1"], reference_paths=["p1.jpg"])
            data = SimpleNamespace(root_dir=root, queries=[query], qrels={}, corpus=[SimpleNamespace(image_id=i, image_path=f"{i}.jpg") for i in names])
            stored = {"q": SimpleNamespace(reference_ids=["p1"], canonical_text="", removed_concepts=[], is_multi_image=False, has_negation=False, is_swap_or_remove=False)}
            report = {"queries": 3, "gallery": 9, "new_queries": ["q"], "added_photos": ["p3"]}
            cfg = {"depth": 2, "embedder": {"device": "cpu"}, "circo": {"new_queries": 1}}
            (root / "visual").mkdir()
            with (mock.patch.object(trial, "load_set", return_value=(data, stored)), redirect_stdout(StringIO()),
                  mock.patch.object(trial, "merged_set", return_value=report) as merge):
                trial.pool(cfg, {}, root, root)
                with self.assertRaises(ValueError):
                    trial.pool({**cfg, "circo": {"new_queries": 2}}, {}, root, root)
            size, saved = json.loads((root / "visual/size.json").read_bytes()), json.loads((root / "visual_set.json").read_bytes())
        self.assertEqual(merge.call_args.args[2][0].candidate_ids, ["p3", "p4"])      # the reference photo p1 is left out
        self.assertEqual((size, saved), ([3, 9], report))

    def test_added_photos_do_not_lower_the_overlap_check(self) -> None:
        records = [SimpleNamespace(query_id="a", candidate_ids=["new", "x", "y"]), SimpleNamespace(query_id="b", candidate_ids=["z"])]
        stored = {"a": SimpleNamespace(candidate_ids=["x", "y"]), "b": SimpleNamespace(candidate_ids=[])}
        self.assertEqual(trial.earlier_overlap(records, stored, {"x", "y", "z"}), 1.0)
        stored["a"].candidate_ids = ["x", "w"]
        self.assertEqual(trial.earlier_overlap(records, stored, {"x", "y", "z"}), 0.5)

    def test_the_real_sets_give_91_new_queries(self) -> None:
        from src.data.cirr_dataset import CIRRDataset

        source, labels = ROOT / "data" / trial.VAL, ROOT / "data/external_cir/circo/val.json"
        if not (source.is_dir() and labels.is_file()):
            self.skipTest("The validation data is not on this machine")
        earlier, rows = CIRRDataset(source, split="val"), json.loads(labels.read_bytes())
        paths = {c.image_id: c.image_path for c in earlier.corpus} | {i: p for q in earlier.queries for i, p in zip(q.reference_ids, q.reference_paths)}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "photos").mkdir()
            for n in {n for r in rows for n in (r["reference_img_id"], *r["gt_img_ids"])}:
                (root / f"photos/{n:012d}.jpg").write_bytes(b"x")
            trial.circo_set(rows, CONFIG["circo"]["trained"], root / "photos", root / "circo", paths)
            report = trial.merged_set(earlier, CIRRDataset(root / "circo", split="val"), [], root / "visual")
            merged = CIRRDataset(root / "visual", split="val")
        self.assertEqual((len(report["new_queries"]), len(merged.queries), len(merged.corpus)), (CONFIG["circo"]["new_queries"], 1303, report["gallery"]))
        for old, new in zip(earlier.queries, merged.queries):
            self.assertEqual((old.query_id, old.reference_ids, old.reference_paths), (new.query_id, new.reference_ids, new.reference_paths))
            self.assertEqual(earlier.qrels[old.query_id].positive_ids, merged.qrels[new.query_id].positive_ids)


class ReleaseTest(unittest.TestCase):
    def test_another_file_content_stops_the_run(self) -> None:
        import hashlib

        with TemporaryDirectory() as tmp:
            (Path(tmp) / "tokenizer.json").write_bytes(b"release")
            wemm_data.check_release(Path(tmp), {"sha256": {"tokenizer.json": hashlib.sha256(b"release").hexdigest()}})
            with self.assertRaises(ValueError):
                wemm_data.check_release(Path(tmp), {"sha256": {"tokenizer.json": "0" * 64}})


class PromptTest(unittest.TestCase):
    def test_photos_come_first_and_there_is_no_system_turn(self) -> None:
        model = object.__new__(trial.WeMMBackbone)
        model.min_pixels, model.max_pixels = 65536, 262144
        turn, = model._messages(["a.jpg", "b.jpg"], "make it red", "Find it:")
        self.assertEqual(turn["role"], "user")
        self.assertEqual([c["type"] for c in turn["content"]], ["image", "image", "text"])
        self.assertEqual(turn["content"][-1]["text"], "Find it: make it red")
        self.assertEqual(model._messages(["a.jpg"], "", "Represent the given image.")[0]["content"][-1]["text"], "Represent the given image.")

    def test_a_wrong_model_card_result_stops_the_run(self) -> None:
        def backbone(*cosines: float) -> SimpleNamespace:
            rows = [[c, np.sqrt(1 - c * c)] for c in cosines] + [[1.0, 0.0]]
            return SimpleNamespace(_encode=lambda *_: np.array(rows, dtype=np.float32), _messages=lambda *_: [])

        with redirect_stdout(StringIO()):
            self.assertEqual(trial.check_card(backbone(0.0685, 0.7829), CONFIG["embedder"]["card"]), [0.0685, 0.7829])
            with self.assertRaises(RuntimeError):
                trial.check_card(backbone(0.0685, 0.70), CONFIG["embedder"]["card"])


class RuleTest(unittest.TestCase):
    def test_threshold_marks_the_same_number_of_pairs(self) -> None:
        rng = np.random.default_rng(0)
        old = rng.uniform(0.2, 1.0, 1000)
        new = old * 0.5 + 0.1
        threshold = trial.matched_threshold(old, new, 0.965)
        self.assertEqual(int((new > threshold).sum()), int((old > 0.965).sum()))
        self.assertEqual(int((new > trial.matched_threshold(old * 0.5, new, 0.965)).sum()), 0)

    def decide(self, low: float, circo: float | None = None, speed: float = 100.0) -> dict:
        visual = {"gain": {"final": {"non_CIRR": {"low": low}}}}
        second = None if circo is None else {"gain": {"final": {"all": {"gain": circo}}}}
        return trial.decide(visual, second, speed, CONFIG)

    def test_both_sets_are_needed(self) -> None:
        self.assertEqual((self.decide(-0.001)["accepted"], self.decide(-0.001)["run_circo"]), (False, False))
        self.assertEqual((self.decide(0.004)["accepted"], self.decide(0.004)["run_circo"]), (None, True))
        self.assertFalse(self.decide(0.004, speed=10.0)["run_circo"])
        self.assertEqual([self.decide(0.004, gain)["accepted"] for gain in (0.0, 0.01, -0.001)], [True, True, False])

    def test_dependent_queries_share_a_cluster(self) -> None:
        def record(query_id: str, reference: str) -> SimpleNamespace:
            return SimpleNamespace(query_id=query_id, reference_ids=[reference])

        self.assertEqual(trial.cluster(record("icir:desk:1:1", "a")), trial.cluster(record("icir:desk:2:3", "b")))
        self.assertEqual(trial.cluster(record("circo:val:1", "a")), "a")

    def test_the_cut_pipeline_is_under_the_limit(self) -> None:
        cut = (248078 - CONFIG["vocabulary"]["embedder"] + 151936 - CONFIG["vocabulary"]["reranker"]) * 2048
        self.assertEqual(CONFIG["embedder"]["parameters"] + 2127532032 + 34865152 - cut, CONFIG["total_parameters"])
        self.assertLess(CONFIG["total_parameters"], PipelineComplianceAuditor().max_budget)


class FakeScorer:
    """Stands in for V10: one fixed score per pair, and one query whose tokens change with the vocabulary."""

    calls: list[tuple[str, int]] = []
    cut = False

    def __init__(self, pipe: SimpleNamespace, cfg: dict, scratch: Path, out: Path) -> None:
        self.cache, self.smaller, self.out = object(), FakeScorer.cut, out
        self.scorer = SimpleNamespace(prompt=lambda pair: ("", [7, 7] if self.smaller and pair.key[0] == "q1" else [1, 2]))

    def score(self, jobs: list) -> dict:
        return {(r.query_id, r.candidate_ids[k]): self.value(r.query_id, r.candidate_ids[k]) for r, rows in jobs for k in rows}

    @staticmethod
    def value(query_id: str, image_id: str) -> float:
        return 0.9 if image_id == "p" + query_id[1:] else 0.1

    def fill(self, name: str, val: object, records: list, depth: int, deadline: float) -> bool:
        jobs = val.missing(records, depth)
        FakeScorer.calls.append((name, sum(len(rows) for _, rows in jobs)))
        found = self.score(jobs)
        val.p_yes.update(found)
        with (self.out / "p_yes_new.jsonl").open("a", encoding="utf-8") as stream:
            stream.writelines(json.dumps([*key, p]) + "\n" for key, p in found.items())
        return True


class RerankTest(unittest.TestCase):
    """The whole second stage with small vectors: lists, wording, threshold, reuse of scores, gains and the decision."""

    def test_better_vectors_win_and_known_scores_are_reused(self) -> None:
        import embed_lora
        from src.data.schemas import CIRQuery, CorpusItem, RelevanceJudgment
        from src.pipeline.stages import Stage1Record

        size, depth = 60, 50
        names = [f"p{n}" for n in range(size)]
        queries = [CIRQuery(f"q{n}", [names[-1 - n]], [f"{names[-1 - n]}.jpg"], "red") for n in range(8)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = ["CIRR"] * 3 + ["FashionIQ"] * 3 + ["LaSCo"] * 2
            (root / "queries_val.json").write_text(json.dumps([{"query_id": q.query_id, "source": s} for q, s in zip(queries, sources)]))
            data = SimpleNamespace(root_dir=root, queries=queries, corpus=[CorpusItem(i, f"{i}.jpg") for i in names],
                                   qrels={q.query_id: RelevanceJudgment(q.query_id, {names[n]}) for n, q in enumerate(queries)})
            gallery = np.eye(size, dtype=np.float32)
            order = np.linspace(0.5, 0.1, size)
            weak = np.stack([np.roll(order, n + 1) for n in range(8)]).astype(np.float32)    # the target comes last
            strong = weak + 2 * np.eye(8, size, dtype=np.float32)
            for side, sets in (("qwen", {"qwen": weak}), ("wemm", {"mmeb": strong, "team": weak})):
                folder = root / f"visual_{side}"
                folder.mkdir()
                np.save(folder / "gallery.npy", gallery)
                np.save(folder / "references.npy", np.stack([gallery[size - 1 - n] for n in range(8)]))
                for name, vectors in sets.items():
                    np.save(folder / f"queries_{name}.npy", vectors)
            out = root / "out"
            out.mkdir()
            for name, extra in (("wemm", {"parameters": 100}), ("qwen", {})):
                (out / f"encode_visual_{name}.json").write_text(json.dumps({"photos_per_s": 100.0, **extra}))
            stored = {}
            for q, vector in zip(queries, weak):
                ids = [names[i] for i in np.argsort(-vector, kind="stable") if names[i] not in q.reference_ids]
                stored[q.query_id] = Stage1Record(q.query_id, q.reference_ids, q.reference_paths, "red", [], False, False, False, ids[:50], [], [], [])
            known = {(q.query_id, i): FakeScorer.value(q.query_id, i) for q in queries for i in stored[q.query_id].candidate_ids}
            cfg = {**CONFIG, "depth": depth, "bootstrap": 200, "embedder": {**CONFIG["embedder"], "device": "cpu"},
                   "vocabulary": {"reranker": 9}, "total_parameters": 100 + 6}
            model = SimpleNamespace(torch_module=torch.nn.Linear(5, 1))

            def cut(_: object) -> list[int]:
                FakeScorer.cut = True
                return list(range(9))

            FakeScorer.calls, FakeScorer.cut = [], False
            with (mock.patch.object(trial, "load_set", return_value=(data, stored)), mock.patch.object(trial, "stored_scores", return_value=known),
                  mock.patch.object(trial, "load_reranker", return_value=model), mock.patch.object(trial, "cut_reranker", side_effect=cut),
                  mock.patch.object(embed_lora, "Reranker", FakeScorer), redirect_stdout(StringIO())):
                # The earlier set holds five of the queries.
                (root / trial.VAL).mkdir()
                (root / trial.VAL / "queries_val.json").write_text(json.dumps([{"query_id": f"q{n}"} for n in range(5)]))
                (root / trial.VAL / "corpus_val.json").write_text(json.dumps([{"image_id": i} for i in names]))
                trial.rerank("visual", cfg, {"v10": root, "base": root}, root, out, 0.0)
                first = json.loads((out / "summary.json").read_bytes())
                # The step on all COCO photos runs last on the GPU, so it is run here on the same vectors.
                for side in ("qwen", "wemm"):
                    (root / f"visual_{side}").rename(root / f"circo_{side}")
                (root / "circo_wemm/queries_team.npy").unlink()
                (out / "encode_circo_wemm.json").write_text(json.dumps({"parameters": 100}))
                FakeScorer.cut = False
                trial.rerank("circo", cfg, {"v10": root, "base": root}, root, out, 0.0)
                circo, last = json.loads((out / "circo.json").read_bytes()), json.loads((out / "summary.json").read_bytes())
            report, summary = json.loads((out / "visual.json").read_bytes()), first
            rankings = json.loads((out / "rankings_visual.json").read_bytes())
        self.assertEqual((report["wording"], report["overlap"], report["queries_split_differently"]), ("mmeb", 1.0, 1))
        self.assertEqual(FakeScorer.calls[0], ("Current embedder", 0))
        # Every WeMM list holds one new photo, the target. The query with new tokens is scored from the start.
        self.assertEqual(FakeScorer.calls[1], ("WeMM", 7 + depth))
        self.assertEqual(rankings["final_wemm"]["q4"][0], "p4")
        self.assertEqual((report["final"]["qwen"]["all"]["Overall_Score"], report["final"]["wemm"]["all"]["Recall@50"]), (0.0, 1.0))
        self.assertGreater(report["gain"]["final"]["non_CIRR"]["low"], 0)
        self.assertIn("unseen", report["gain"]["final"])
        self.assertEqual((summary["accepted"], summary["run_circo"]), (None, True))
        self.assertEqual((last["accepted"], last["run_circo"], sorted(last["passed"])), (True, False, ["circo", "visual_non_CIRR"]))
        self.assertEqual((circo["wording"], circo["clone_threshold"]), ("mmeb", report["clone_threshold"]))
        self.assertTrue({"all", "new"} <= circo["gain"]["final"].keys())
        self.assertTrue({"new", "earlier_non_CIRR"} <= report["gain"]["final"].keys())
        # The last step meets the same pairs again, so nothing is scored twice.
        self.assertEqual([n for _, n in FakeScorer.calls[2:]], [0, 0])


class NotebookTest(unittest.TestCase):
    """Run the last cells of the GPU notebook with stand-ins for the stages."""

    def run_stages(self, root: Path, run_circo: bool, failing: str = "") -> tuple[list[str], dict]:
        output, calls = root / "out", []

        def stage(command: list[str], env: dict[str, str]) -> SimpleNamespace:
            name = " ".join(command[4:7])
            calls.append(name)
            json.loads(command[7]), json.loads(command[8]), float(command[11])
            if name == "rerank visual both":
                (output / "summary.json").write_text(json.dumps({"run_circo": run_circo}))
            return SimpleNamespace(returncode=int(name == failing))

        import os
        import subprocess
        import time

        names = dict(CODE=ROOT, FOUND={k: [root / k] for k in ("base", "v10", "wemm")}, scores=None, OUTPUT_DIR=output, WORK=root, deps=root,
                     STARTED=time.monotonic(), SOURCE_SHA="", GIT_COMMIT="", GIT_DIRTY=True, OFFLINE_SHA="", json=json, os=os, sys=sys, time=time, subprocess=subprocess)
        with mock.patch("subprocess.run", side_effect=stage), redirect_stdout(StringIO()):
            exec(compile(builder.STAGES, "stages", "exec"), names)
        return calls, json.loads((output / "status.json").read_bytes())

    def test_circo_only_follows_a_pass_on_visual(self) -> None:
        visual = ["encode circo qwen", "pool visual both", "encode visual wemm", "encode visual qwen", "rerank visual both"]
        circo = ["encode circo wemm", "rerank circo both"]
        for run_circo, expected in ((False, visual), (True, visual + circo)):
            with TemporaryDirectory() as tmp:
                calls, status = self.run_stages(Path(tmp), run_circo)
            self.assertEqual((calls, list(status["stages"])), (expected, expected))

    def test_a_failed_stage_stops_the_run_and_keeps_its_status(self) -> None:
        with TemporaryDirectory() as tmp:
            calls, status = self.run_stages(Path(tmp), True, failing="encode visual wemm")
        self.assertEqual((calls[-1], len(calls), status["stages"]["encode visual wemm"]["exit_code"]), ("encode visual wemm", 3, 1))

    def test_all_cells_run_in_order_on_mounted_inputs(self) -> None:
        """An earlier notebook failed on Kaggle because two cells used one name, so the built document itself is run here."""
        import os

        if not builder.PEFT.is_file():
            self.skipTest("The PEFT wheel is not on this machine")
        from build_shared_qwen_benchmark import MODELS

        with TemporaryDirectory() as tmp, mock.patch.object(builder, "WORK", Path(tmp) / "built"):
            root = Path(tmp)
            report = builder.build()
            document = json.loads((root / "built/run/cs419-wemm-trial.ipynb").read_bytes())
            metadata = json.loads((root / "built/run/kernel-metadata.json").read_bytes())
            inputs, manifest = root / "input", {}
            for name, revision in MODELS.items():
                snapshot = inputs / "a/shared_qwen_inputs/hub" / ("models--" + name.replace("/", "--")) / "snapshots" / revision
                snapshot.mkdir(parents=True)
                (snapshot / "config.json").write_text("{}")
                manifest[name] = {"revision": revision, "files": {"config.json": 2}}
            for path, text in {"a/shared_qwen_inputs/manifest.json": json.dumps(manifest), f"b/{builder.TRAIN}/queries_train.json": "[]",
                               "c/cir_reranker_v10/summary.json": "{}", "d/wemm_inputs/summary.json": "{}", f"e/{builder.SCORES}": "other",
                               f"e/pinpoint/{builder.SCORES}": "never read"}.items():
                (inputs / path).parent.mkdir(parents=True, exist_ok=True)
                (inputs / path).write_text(text)
            calls = []

            def stage(command: list[str], **_: object) -> SimpleNamespace:
                if command[0] == sys.executable:
                    calls.append(command)
                    (root / "working/wemm_trial/summary.json").write_text(json.dumps({"run_circo": False}))
                return SimpleNamespace(returncode=0)

            gpu, names = SimpleNamespace(name="NVIDIA RTX PRO 6000", total_memory=1), {}
            opened, real_open = [], Path.open

            def watch(path: Path, *args: object, **kwargs: object) -> object:
                opened.append(path.as_posix())
                return real_open(path, *args, **kwargs)

            with (mock.patch("torch.cuda.device_count", return_value=1), mock.patch("torch.cuda.get_device_name", return_value=gpu.name),
                  mock.patch("torch.cuda.get_device_properties", return_value=gpu), mock.patch("torch.cuda.is_bf16_supported", return_value=True),
                  mock.patch.object(os, "sched_getaffinity", return_value={0}, create=True), mock.patch("subprocess.check_call"), mock.patch("subprocess.Popen"),
                  mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=2**40)), mock.patch.dict(os.environ),
                  mock.patch("subprocess.run", side_effect=stage), mock.patch.object(sys, "version_info", (3, 13, 0)),
                  mock.patch.object(sys, "path", list(sys.path)), mock.patch.object(Path, "open", watch), redirect_stdout(StringIO())):
                for cell in document["cells"]:
                    if cell["cell_type"] == "code":
                        source = "".join(cell["source"])
                        for place in ("input", "temp", "working"):
                            source = source.replace(f'"/kaggle/{place}', f'"{(root / place).as_posix()}')
                        exec(compile(source, cell["id"], "exec"), names)
            code = Path(names["CODE"]) / "kaggle"
            for module in ("wemm_trial", "wemm_data", "vocab_prune", "embed_lora", "embed_lora_plan", "lora_data", "lora_v10_plan", "lora_vision"):
                self.assertTrue((code / f"{module}.py").is_file(), module)
        self.assertTrue(any(f"e/{builder.SCORES}" in p for p in opened))
        self.assertFalse([p for p in opened if "/pinpoint/" in p])
        self.assertEqual([c[4:7] for c in calls], [["encode", "circo", "qwen"], ["pool", "visual", "both"], ["encode", "visual", "wemm"],
                                                 ["encode", "visual", "qwen"], ["rerank", "visual", "both"]])
        self.assertEqual(sorted(json.loads(calls[0][8])), ["base", "v10", "wemm"])   # the score file has another content
        self.assertTrue(metadata["is_private"] and not metadata["enable_internet"])
        self.assertLess(report["run_notebook_kb"], 1000)


class RerankThroughputTests(unittest.TestCase):
    def test_free_memory_tiers_preserve_padded_token_and_pair_limits(self) -> None:
        from embed_lora import Reranker
        from lora_vision import batches

        with (mock.patch("lora_vision.Scorer"), mock.patch("lora_vision.Cache"), mock.patch.dict("os.environ"),
              mock.patch("torch.cuda.is_available", return_value=True), mock.patch("torch.cuda.mem_get_info") as memory,
              redirect_stdout(StringIO())):
            for free, tokens, limit in [(31, 18432, 48), (32, 27648, 72), (64, 36864, 96)]:
                memory.return_value = (free << 30, 96 << 30)
                runner = Reranker(mock.Mock(), CONFIG["scorer"], ROOT, ROOT)
                self.assertEqual((runner.tokens, runner.limit), (tokens, limit))
                lengths = [129, 513, 767] * 200
                groups = list(batches(lengths, runner.tokens, runner.limit))
                self.assertEqual(sorted(sum(groups, [])), list(range(len(lengths))))
                for group in groups:
                    width = (max(lengths[i] for i in group) + 7) // 8 * 8
                    self.assertLessEqual(len(group) * width, tokens)
                    self.assertLessEqual(len(group), limit)
            memory.reset_mock()
            fixed = Reranker(mock.Mock(), {"tokens": 1024, "max_pairs": 2}, ROOT, ROOT)
            memory.assert_not_called()
            self.assertEqual((fixed.tokens, fixed.limit), (1024, 2))

    def test_oom_retries_all_pairs_and_keeps_smaller_limit(self) -> None:
        from embed_lora import Reranker
        from lora_vision import Pair

        seen = []

        def score(pairs: list[Pair], cache: Any, tokens: int, limit: int) -> Iterator[tuple]:
            seen.append((tokens, limit))
            if len(seen) == 1:
                yield pairs[:1], torch.tensor([10.]), 0, 0
                raise torch.cuda.OutOfMemoryError()
            yield pairs, torch.zeros(len(pairs)), 0, 0

        record = SimpleNamespace(query_id="q", candidate_ids=["a", "b"], reference_paths=["r"],
                                 candidate_paths=["a", "b"], canonical_text="red")
        runner = Reranker.__new__(Reranker)
        runner.cfg, runner.adaptive, runner.tokens, runner.limit = CONFIG["scorer"], True, 36864, 96
        runner.pair, runner.cache, runner.scorer = Pair, None, SimpleNamespace(keys={}, score=score)
        with mock.patch("torch.cuda.empty_cache") as clear, redirect_stdout(StringIO()):
            for _ in range(2):
                self.assertEqual(runner.score([(record, [0, 1])]), {("q", "a"): 0.5, ("q", "b"): 0.5})
            clear.assert_called_once()
            self.assertEqual(seen, [(36864, 96), (18432, 48), (18432, 48)])
            runner.limit = 1
            runner.scorer.score = mock.Mock(side_effect=torch.cuda.OutOfMemoryError())
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                runner.score([(record, [0])])

    def test_uncached_cpu_preparation_overlaps_forward_and_preserves_image_order(self) -> None:
        from lora_vision import Pair, Scorer

        ready, main = Event(), get_ident()
        calls, transfers = [], []
        pairs = [Pair(("q", i), ("ref", i), "red") for i in "abcd"]
        scorer = Scorer.__new__(Scorer)
        scorer.cache_by_refs, scorer.cfg, scorer.r = {1: False}, CONFIG["scorer"], SimpleNamespace(max_pixels=262144)
        scorer.prompt = lambda pair: (pair.text, [1, 2])
        scorer.fetch = mock.Mock(side_effect=lambda path: path)

        def process(**kwargs: Any) -> Any:
            self.assertNotEqual(get_ident(), main)
            calls.append(kwargs["images"])
            if len(calls) == 2:
                ready.set()

            def transfer(device: str) -> dict:
                transfers.append((get_ident(), device))
                return {"input_ids": torch.ones((2, 8))}
            return SimpleNamespace(to=transfer)

        def forward(batch: dict) -> torch.Tensor:
            self.assertTrue(ready.wait(timeout=5))
            return torch.zeros(2)

        scorer.processor, scorer.logits = process, forward
        with ThreadPoolExecutor(1) as scorer.staging, ThreadPoolExecutor(2) as scorer.pool:
            chunks = list(scorer.score(pairs, None, 4096, 2))
        self.assertEqual([p for chunk, *_ in chunks for p in chunk], pairs)
        self.assertEqual(calls, [["ref", "a", "ref", "b"], ["ref", "c", "ref", "d"]])
        self.assertEqual(scorer.fetch.call_count, 6)
        self.assertEqual(transfers, [(main, "cuda")] * 2)

    def test_cached_path_keeps_pair_keys_when_sorted_by_length(self) -> None:
        from lora_vision import Pair, Scorer

        pairs = [Pair(("q", i), ("ref", i), "red") for i in "abc"]
        scorer = Scorer.__new__(Scorer)
        scorer.cache_by_refs, scorer.cfg = {1: True}, CONFIG["scorer"]
        scorer.features = mock.Mock(return_value={})
        scorer.expand = lambda pair, _: [0] * {"a": 34, "b": 12, "c": 14}[pair.key[1]]
        scorer.stage = lambda chunk, _: {"input_ids": torch.ones((len(chunk), 8))}
        scorer.transfer = lambda ready: ready
        scorer.logits = lambda batch: torch.zeros(len(batch["input_ids"]))
        with ThreadPoolExecutor(1) as scorer.staging:
            chunks = list(scorer.score(pairs, None, 48, 3))
        self.assertEqual([[p.key[1] for p in chunk] for chunk, *_ in chunks], [["b", "c"], ["a"]])
        self.assertEqual(scorer.cache_by_refs, {1: True})

    def test_mixed_parity_only_disables_failed_reference_counts(self) -> None:
        from lora_vision import Pair, Scorer

        single = Pair(("q1", "a"), ("ref", "a"), "red")
        double = Pair(("q2", "b"), ("ref", "other", "b"), "blue")
        triple = Pair(("q3", "c"), ("ref", "other", "third", "c"), "green")
        scorer = Scorer.__new__(Scorer)
        scorer.cache_by_refs, scorer.cfg, scorer.r = {}, CONFIG["scorer"], SimpleNamespace(max_pixels=262144)
        scorer.model = mock.Mock(training=False)
        scorer.features = mock.Mock(return_value={})
        scorer.prompt = lambda pair: (pair.text, [1, 2])
        scorer.expand = lambda pair, _: [1, 2]

        def batch(chunk: list[Pair], cached: bool) -> dict:
            result = {key: torch.ones((len(chunk), 8)) for key in
                      ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw")}
            if cached and triple in chunk:
                result["image_grid_thw"].zero_()
            result["scores"] = torch.tensor([float(cached and p is double) for p in chunk])
            result["cached"] = cached
            return result

        scorer.standard = mock.Mock(side_effect=lambda chunk: batch(chunk, False))
        scorer.stage = lambda chunk, _: batch(chunk, True)
        scorer.transfer = lambda ready: ready
        scorer.prepare_images = lambda chunk: SimpleNamespace(to=lambda device: batch(chunk, False))
        scorer.logits = mock.Mock(side_effect=lambda ready: ready["scores"])
        with redirect_stdout(StringIO()):
            for pairs in ([double, single, triple], [single, double, triple]):
                chunks = list(scorer.score(pairs, None, 4096, 8))
                self.assertEqual([chunk for chunk, *_ in chunks], [[single], [double, triple]])
                self.assertEqual([call.args[0]["cached"] for call in scorer.logits.call_args_list[-2:]], [True, False])
        self.assertEqual(scorer.cache_by_refs, {1: True, 2: False, 3: False})
        self.assertEqual(scorer.standard.call_count, 3)
        scorer.features.assert_called_with([single], None)
        scorer.model.train.assert_called_with(False)

    def test_prefetch_propagates_worker_errors_and_handles_no_missing_images(self) -> None:
        from lora_vision import Scorer

        scorer = Scorer.__new__(Scorer)
        with ThreadPoolExecutor(1) as scorer.staging:
            self.assertEqual(list(scorer.prepared([], list, True)), [])
            prepare = mock.Mock(side_effect=[1, ValueError("bad image")])
            prepared = scorer.prepared([["a"], ["b"]], prepare, True)
            self.assertEqual(next(prepared), 1)
            with self.assertRaisesRegex(ValueError, "bad image"):
                next(prepared)


if __name__ == "__main__":
    unittest.main()
