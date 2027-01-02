"""WeMM query LoRA V3 against V2-D on the 1,403 validation queries, both with the frozen reranker V12-D. Each step runs in its own process.

precheck: digests of the finished runs, every validation photo, and the exclusion registry of PinPoint. No PinPoint label is read (DR-02)
compare:  V12-D scores the first 80 photos of every V3 adapter, then one setting is locked. The photo vectors come from an earlier run
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import wemm_v12d_eval as pair
from embed_lora_plan import overall, paired_gain
from lora_data import Row, read, save
from wemm_lora_eval import LOCK, POINTS, Bench, recall
from wemm_lora_plan import settings, total_parameters
from wemm_lora_v2b import settings as training_settings

OLD = "v2d"


def choose(points: dict[str, np.ndarray], records: list[Any], cfg: Row, rules: Row) -> Row:
    """Fixed before the run. The best V3 adapter replaces V2-D only when the lower 95% bound of its gain in Overall is above 0."""
    from wemm_trial import cluster

    if OLD not in points or len(points) < 2 or any(v.shape != (len(records), 2) or not np.isfinite(v).all() for v in points.values()):
        raise ValueError("Incomplete validation. Refusing to lock a partial comparison.")
    score = {name: round(float(overall(v)), 6) for name, v in points.items()}
    if abs(score[OLD] - rules["baseline"]) > rules["max_change"]:
        raise RuntimeError(f"V2-D with V12-D gives {score[OLD]}, not {rules['baseline']}")
    groups = [cluster(r) for r in records]
    tests = {name: paired_gain(v, points[OLD], cfg["bootstrap"], cfg["seed"], groups) for name, v in points.items() if name != OLD}
    best = max(tests, key=score.get)
    return dict(chosen=best if tests[best]["low"] > 0 else OLD, candidate=best, overall=score, gain_over_v2d=tests, locked=True, queries=len(records),
                reranker="v12d", strength=rules["strength"], photos_scored=rules["depth"], parameters=total_parameters("lora", cfg),
                fallback_mode=False, valid_for_submission=False)


def compare(folders: dict[str, Path], pack: Path, expected: str, trained: Path, scratch: Path, out: Path, deadline: float) -> None:
    import torch

    cfg, rules, summary = settings(), training_settings("v3")["validation"], read(trained / "summary.json")
    if (summary["variant"], summary["status"]) != ("v3", "complete"):
        raise ValueError(f"Refusing to evaluate an unfinished or failed run: {summary['status']}")
    data, _ = pair.open_val(pack, expected, folders, scratch)
    if len(data.queries) != training_settings("v3")["validation_queries"]:
        raise ValueError("Unexpected validation size")
    # V12-D learned and scored sentences without [REFn].
    stored = {q.query_id: pair.text_record(dict(query_id=q.query_id, reference_ids=q.reference_ids, modification_text=q.modification_text),
                                           dict(zip(q.reference_ids, q.reference_paths, strict=True)), plain=True) for q in data.queries}

    def unit(values: Any) -> Any:
        return torch.nn.functional.normalize(torch.as_tensor(values).float(), dim=-1)

    view = pair.open_view(data, stored, folders["rounds"] / "val_vectors")
    view.gallery, view.references = unit(view.gallery), {p: unit(v) for p, v in view.references.items()}
    asked = [(q.reference_paths, q.modification_text) for q in data.queries]
    moved = pair.lora_queries(folders, trained, "", [rules["strength"]], asked)
    vectors = {OLD: unit(np.load(folders["v2d"] / "val_queries_lora.npy")).numpy()} | {name.split("@")[0]: v for name, v in moved.items()}
    lists = {name: view.search(v, rules["depth"]) for name, v in vectors.items()}
    for name, v in vectors.items():
        print(name, "recall of the scored photos", recall(view, lists[name])["all"], "mean cosine with V2-D",
              round(float((v * vectors[OLD]).sum(1).mean()), 4), flush=True)
        np.save(out / f"val_queries_{name}.npy", v.astype(np.float16))
    view.p_yes = {}
    for key, file in (("v12d", "p_yes_v12d.jsonl"), ("pair", "scores_v12d/p_yes_new.jsonl"), ("rounds", "scores_v12d/p_yes_new.jsonl")):
        view.p_yes |= pair.read_scores(folders[key] / file)
    reranker = pair.open_v12d(folders, scratch, out / "scores_v12d")
    gap = pair.check_scorer(reranker, lists[OLD], view.p_yes, cfg["max_score_gap"])
    bench = Bench(view, reranker, out, deadline)
    bench.cfg = cfg | {"depth": rules["depth"]}
    for name, records in lists.items():   # V2-D first: it checks the baseline before the new pairs cost time
        if not bench.score(name, records):
            print("Validation incomplete: nothing is locked", flush=True)
            return
        bench.finish(name, records, {"reranker": "v12d", "strength": rules["strength"]})
        if name == OLD:
            found = float(overall(np.load(out / POINTS / f"{OLD}.npy")))
            if abs(found - rules["baseline"]) > rules["max_change"]:
                raise RuntimeError(f"V2-D with V12-D gives {found:.6f}, not {rules['baseline']}")
    report = choose({name: np.load(out / POINTS / f"{name}.npy") for name in lists}, lists[OLD], cfg, rules)
    old = read(out / f"val_{OLD}.json")["metrics"]
    report |= {"mean_gap": gap, "adapters": summary["adapters"], "by_group": {
        name: {g: round(v["Overall_Score"] - old[g]["Overall_Score"], 6) for g, v in read(out / f"val_{name}.json")["metrics"].items()}
        for name in lists if name != OLD}}
    save(out / LOCK, report)
    print("LOCKED", json.dumps(report, indent=1), flush=True)


def precheck(folders: dict[str, Path], pack: Path, expected: str, files: dict[str, dict[str, str]], out: Path) -> None:
    from v11_eval import precheck as photos, register_release

    for root, digests in files.items():
        pair.check_files(folders[root], digests)
    photos(folders, pack, expected, out)
    register_release(folders["mirror"] / "pinpoint")


def main(stage: str, arguments: str) -> None:
    import torch

    a = json.loads(arguments)
    torch.set_num_threads(4)
    folders, scratch, out = {k: Path(v) for k, v in a["folders"].items()}, Path(a["scratch"]), Path(a["out"])
    for path in (scratch, out):
        path.mkdir(parents=True, exist_ok=True)
    pack = Path(a["pack"][0]), a["pack"][1]
    if stage == "precheck":
        precheck(folders, *pack, a["files"], out)
    elif stage == "compare":
        compare(folders, *pack, Path(a["trained"]), scratch, out, a["start"] + 60 * a["stop_minutes"])
    else:
        raise ValueError(stage)
    print(stage, "finished", time.strftime("%H:%M:%S"), flush=True)
