"""Offline checks for the external blind judgment wave."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kaggle"))
from cir_candidate_generation import Completion
from cir_labels_core import canonical, digest, file_hash, rows
from external_source_conditions import FLAGS, preprocess, validate, validate_retry, verdict
from external_source_audit import reconcile, reliability, zoom
from external_source_runtime import execute, export, jobs, evaluate_all, STAGES, RECHECK, restore
from external_source_retry import OUTPUT, replay, verification_inputs
from collect_external_source import read_checked


class TestExternalSource(unittest.TestCase):
    def setUp(self) -> None:
        self.q = preprocess(dict(source="FashionIQ",category="shirt",reference_ids=["r"],query_id="q",
                                 modification_text="is darker and has buttons and with a collar",split="train"))
        self.output = dict(s1=["P","R1: light blue","navy blue"],s2=["P","","white buttons"],
                           s3=["F","","round crew neckline"])
        self.pair = dict(query_id="q",candidate_id="i",pair_id="p",dataset_label="positive",
                         direct_label="positive",direct_reason="eligible",**FLAGS)
        self.cfg = dict(groups={"q":[self.pair]},queries={"q":self.q},notebook="test",budget_sec=600,reserve_sec=30,
                        images={i:dict(size=[256,256],pixels=i) for i in "ri"},quota_sec=900,account_budget_sec=600)

    def test_validator(self) -> None:
        good = validate(self.q,canonical(self.output),"stop")
        self.assertTrue(good["valid"])
        self.assertEqual(verdict(self.q,good["evidence"])["label"],"hard_negative")
        self.assertFalse(validate(self.q,canonical(self.output),"length")["valid"])
        self.assertFalse(validate(self.q,'{"s1":[],"s1":[]}',"stop")["valid"])
        for v in (["F","","not visible"],["P","R2: blue","navy blue"],["P","","navy blue"]):
            self.assertFalse(validate(self.q,canonical(dict(self.output,s1=v)),"stop")["valid"])
        changed = validate(self.q,canonical(dict(self.output,s3=["P","","folded collar"])),"stop")
        self.assertEqual(reconcile(self.q,[good,changed])["label"],"uncertain")
        self.assertFalse(zoom(self.q,good))
        good["evidence"]["s3"]=["Z","","tiny logo"]
        self.assertTrue(zoom(self.q,good))

    def test_mapping_and_visibility(self) -> None:
        q = preprocess(dict(query_id="m",category="shoes",source="MERIT",split="val",reference_ids=["a","b"],
                     modification_text="same color as <Product 1> red </Product 1> and the same water resistance with <Product 2> test </Product 2>"))
        self.assertEqual(q["conditions"][1]["reference_id"],"b")
        self.assertEqual(q["conditions"][1]["visibility"],"NON_VISUAL")
        evidence = dict(s1=["P","R1: red","red upper"],s2=["N","","cannot verify"])
        self.assertEqual(verdict(q,evidence)["label"],"uncertain")
        evidence["s2"][0]="P"
        self.assertFalse(validate(q,canonical(evidence),"stop")["valid"])

    def test_anchor(self) -> None:
        g = [dict(dataset_label="positive",visual_label=l) for l in ("positive","negative")]
        g.append(dict(dataset_label="hard_negative",visual_label="negative"))
        r = reliability("q",g)
        self.assertTrue(r["any_gt_verified"])
        self.assertFalse(r["all_gt_verified"])
        self.assertEqual(r["query_reliability"],"partial")
        g[0]["visual_label"]="uncertain"
        self.assertEqual(reliability("q",g)["query_reliability"],"insufficient")

    def test_retry_schema(self) -> None:
        short = dict(self.output, s2=["P", "Candidate: white buttons"])
        self.assertFalse(validate(self.q, canonical(short), "stop")["valid"])
        fixed = validate_retry(self.q, canonical(short), "stop")
        self.assertTrue(fixed["valid"])
        self.assertEqual(fixed["evidence"], self.output)
        self.assertEqual(fixed["normalized_ids"], ["s2"])
        for bad in (dict(short, s1=["P", "Candidate: navy blue"]),
                    dict(short, s1=["P", "R2: blue", "navy blue"]),
                    dict(short, s2=["P", "Candidate: "]),
                    dict(short, s2=["P", "", "candidate observation"]),
                    {"s1": self.output["s1"]}):
            self.assertFalse(validate_retry(self.q, canonical(bad), "stop")["valid"])
        self.assertFalse(validate_retry(self.q, canonical(short), "length")["valid"])
        self.assertFalse(validate_retry(self.q, '{"s1":[],"s1":[]}', "stop")["valid"])

    def test_merit_absolute_edit_opt_in(self) -> None:
        q = preprocess(dict(query_id="q", category="shoes", source="MERIT", split="val",
                            reference_ids=["a", "b"], modification_text=(
                                "same style as <Product 1> A </Product 1> and the same closure type "
                                "with <Product 2> B </Product 2> with a monochrome color scheme.")))
        evidence = dict(s1=["P", "R1: mesh", "mesh upper"], s2=["P", "R2: laces", "lace-up"],
                        s3=["F", "R1: white, R2: blue", "Candidate: blue and white stripes"])
        text = canonical(evidence)
        self.assertFalse(validate_retry(q, text, "stop")["valid"])
        raw = dict(pair_id="p", query_id="q", stage="source", edge=672, text=text, finish_reason="stop")
        cfg = dict(self.cfg, history=[raw], queries={"q": q})
        self.assertFalse(restore(cfg)["p", "source"]["valid"])
        fixed = restore(dict(cfg, normalize_merit=True))["p", "source"]
        self.assertTrue(fixed["valid"])
        self.assertEqual(fixed["text"], text)
        self.assertEqual(fixed["ignored_reference_ids"], ["s3"])
        self.assertEqual(fixed["evidence"]["s3"], ["F", "", "blue and white stripes"])
        for bad in (dict(evidence, s1=["P", "R2: mesh", "Candidate: mesh"]),
                    dict(evidence, s3=["F", "R1: blue", "Candidate: different from R2"]),
                    dict(evidence, s3=["F", "R1: blue", "Candidate: unclear"]),
                    dict(evidence, s3=["F", "R1: blue", "Candidate: "]),
                    dict(evidence, s3=["F", "R1: blue", "white fabric"])):
            self.assertFalse(validate_retry(q, canonical(bad), "stop", normalize_merit=True)["valid"])
        for field, value in (("comparison", True), ("operation", "PRESERVE"), ("mapped", True),
                             ("source_span", "lighter than the other shoes")):
            altered = dict(q, conditions=[*q["conditions"][:2], {**q["conditions"][2], field: value}])
            self.assertFalse(validate_retry(altered, text, "stop", normalize_merit=True)["valid"])
        self.assertFalse(validate_retry(dict(q, source="FashionIQ"), text, "stop", normalize_merit=True)["valid"])
        self.assertFalse(validate_retry(q, text, "length", normalize_merit=True)["valid"])

    def test_replacement_selection(self) -> None:
        from cir_labels_core import write_json
        original = dict(id="owner/retry", run_id="first", parent="owner/source", parent_zip_sha256="abc")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / original["id"]
            folder.mkdir(parents=True)
            self.assertEqual(verification_inputs(original, root), (OUTPUT / original["id"], original))
            (folder / "attempt.json").touch()
            with self.assertRaises(ValueError):
                verification_inputs(original, root)
            receipt = dict(original, version=2, original_run_id="first", run_id="replacement")
            write_json(folder / "receipt.json", receipt)
            self.assertEqual(verification_inputs(original, root), (folder, receipt))
            for field in ("parent", "parent_zip_sha256", "version", "original_run_id", "id"):
                write_json(folder / "receipt.json", {**receipt, field: "changed"})
                with self.assertRaises(ValueError):
                    verification_inputs(original, root)

    def test_pinned_parent_zip(self) -> None:
        raw = dict(pair_id="p", query_id="q", stage="source", edge=672,
                   text=canonical(self.output), finish_reason="stop")
        expected = restore(dict(self.cfg, history=[raw]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "external-source.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("checkpoint.jsonl", canonical(dict(raw, label="ignore cached label")))
            config = dict(self.cfg, history="parent_zip", parent_zip_sha256=file_hash(path),
                          history_sha256=digest([raw]))
            self.assertEqual(restore(config, path), expected)
            for field in ("parent_zip_sha256", "history_sha256"):
                with self.assertRaises(ValueError):
                    restore({**config, field: "changed"}, path)

    def test_retry_routing(self) -> None:
        good = dict(self.output, s3=["P", "", "folded collar"])
        self.cfg["history"] = []
        self.cfg["groups"]["q"] = []
        for pid, official, answer in (
                ("gt", "positive", self.output), ("other", None, self.output),
                ("hn", "hard_negative", good), ("clean", None, good),
                ("invalid", None, {}), ("tiny", None, dict(good, s2=["Z", "", "tiny buttons"])),
                ("unknown", None, dict(good, s2=["U", "", "occluded"])),
                ("old", None, {})):
            self.cfg["groups"]["q"].append(dict(self.pair, pair_id=pid, dataset_label=official, direct_label=None))
            self.cfg["history"].append(dict(pair_id=pid, query_id="q", stage="source",
                                            text=canonical(answer), finish_reason="stop"))
        self.cfg["history"].append(dict(pair_id="old", query_id="q", stage="retry", text="{}", finish_reason="stop"))
        records = restore(self.cfg)
        records["gt", "checklist"] = dict(records["gt", "source"], stage="checklist")
        records["gt", "source"] = dict(records["clean", "source"])
        labels, _ = evaluate_all(self.cfg, records)
        self.assertEqual(labels[0]["visual_label"], "uncertain")
        self.assertEqual(labels[0]["checklist_label"], "hard_negative")
        first = jobs(self.cfg, records, RECHECK[0], labels)
        self.assertEqual({j["pid"] for j in first}, {"gt","other","hn","invalid","tiny","unknown"})
        self.assertTrue(all(j["edge"] == 672 and "positive" not in j["text"] for j in first))
        self.assertEqual(len({j["text"] for j in first}), 1)
        records["gt", RECHECK[0]] = dict(records["clean", "source"], stage=RECHECK[0])
        labels, _ = evaluate_all(self.cfg, records)
        self.assertEqual(labels[0]["visual_label"], "positive")
        self.assertIn("evidence_conflict", labels[0]["review_reasons"])
        second = jobs(self.cfg, records, RECHECK[1], labels)
        self.assertEqual({j["pid"] for j in second}, {"hn","invalid","tiny","unknown","old"})
        self.assertTrue(all(j["edge"] == 896 for j in second))

    def test_cpu_flow(self) -> None:
        output = self.output

        class Mock:
            cuda = None
            def __init__(self) -> None:
                self.runtime = [self]
                self.cuda = self

            def reset_peak_memory_stats(self) -> None:
                pass

            def max_memory_allocated(self) -> int:
                return 0
            max_memory_reserved = max_memory_allocated

            def _batch(self,batch: list) -> list:
                return [(r.key,Completion(canonical(output),30,60,"stop",1,1)) for r in batch]

        with TemporaryDirectory() as folder:
            work = Path(folder)/"source"
            work.mkdir()
            stats = dict(times={},scheduled={},oom=0,events=[],peak_allocated_gib=0,peak_reserved_gib=0)
            records = {}
            labels = [self.pair]
            for stage in STAGES:
                pending = jobs(self.cfg,records,stage,labels)
                if stage=="source":
                    self.assertNotIn("positive",pending[0]["text"])
                    self.assertEqual(pending[0]["ids"],["r","i"])
                execute(self.cfg,Mock(),lambda i,e:i,stage,pending,records,stats,time.monotonic(),work)
                labels,_ = evaluate_all(self.cfg,records)
            self.assertEqual(stats["scheduled"],dict(source=1,checklist=1,retry=0))
            self.assertEqual(labels[0]["proposed_label"],"positive")
            self.assertTrue(labels[0]["anchor_conflict"])
            path = export(self.cfg,records,stats,work,time.monotonic())
            with ZipFile(path) as z:
                self.assertIsNone(z.testzip())
            export(self.cfg,{},stats,work,time.monotonic())
            self.assertEqual(rows(work/"unjudged.jsonl")[0]["judgment_status"],"direct_only")
            self.cfg["history"] = [dict(pair_id="p", query_id="q", stage="source", text="{}", finish_reason="stop")]
            records = restore(self.cfg)
            stats["unprocessed"] = {}
            for stage in RECHECK:
                labels, _ = evaluate_all(self.cfg, records)
                pending = jobs(self.cfg, records, stage, labels)
                self.assertEqual(len(pending), 1)
                execute(self.cfg,Mock(),lambda i,e:i,stage,pending,records,stats,time.monotonic(),work)
                stats["unprocessed"][stage] = []
            path = export(self.cfg,records,stats,work,time.monotonic())
            self.assertEqual(path.name, "external-retry.zip")
            data = read_checked(path)
            replay(self.cfg, data)
            data["checkpoint.jsonl"][-1]["edge"] = 672
            with self.assertRaises(ValueError):
                replay(self.cfg, data)
