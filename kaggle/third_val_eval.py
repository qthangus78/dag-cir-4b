"""V12-D scores the validation pairs that a third search adds, 50 + 20 + 20. Nothing is trained and nothing is chosen here.

precheck: digests of the finished runs and every photo folder
val:      only the pairs without a stored score, listed locally
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import wemm_v12d_eval as pair
from lora_data import Row, read, save, sha
from wemm_lora_plan import settings, total_parameters
from wemm_rounds_eval import precheck

BATCH = 8


def val(folders: dict[str, Path], pack: Path, expected: str, chosen: dict[str, list[str]], scratch: Path, out: Path) -> None:
    import torch

    data, _ = pair.open_val(pack, expected, folders, scratch)
    queries, paths = {q.query_id: q for q in data.queries}, {c.image_id: c.image_path for c in data.corpus}

    def record(q: str, ids: list[str]) -> object:
        row = queries[q]
        r = pair.text_record(dict(query_id=q, reference_ids=row.reference_ids, modification_text=row.modification_text),
                             dict(zip(row.reference_ids, row.reference_paths, strict=True)), plain=True)
        r.candidate_ids, r.candidate_paths = ids, [paths[i] for i in ids]
        r.stage1_scores = r.max_ref_sims = [0.0] * len(ids)
        return r

    scorer, log = pair.open_v12d(folders, scratch, scratch / "scores"), out / "p_yes_val_third.jsonl"
    known, held = pair.read_scores(folders["v12d"] / "p_yes_v12d.jsonl"), {}
    for q, i in known:
        held.setdefault(q, []).append(i)
    gap = pair.check_scorer(scorer, [record(q, held[q][:50]) for q in list(held)[::len(held) // 40]], known, settings()["max_score_gap"])
    records, count, start = [record(q, ids) for q, ids in chosen.items()], 0, time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        for at in range(0, len(records), BATCH):
            part = records[at:at + BATCH]
            found = scorer.score([(r, list(range(len(r.candidate_ids)))) for r in part])
            if set(found) != {(r.query_id, i) for r in part for i in r.candidate_ids}:
                raise ValueError("Missing scores")
            stream.writelines(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items())
            count += len(found)
            if at % (BATCH * 20) == 0:
                print("Validation", at + len(part), "/", len(records), time.strftime("%H:%M:%S"), flush=True)
    save(out / "run.json", dict(queries=len(records), pairs=count, complete=count == sum(map(len, chosen.values())), mean_gap=gap,
                                seconds=round(time.monotonic() - start, 1), scores_sha256=sha(log), parameters=total_parameters("lora", settings()),
                                gpu=torch.cuda.get_device_name(), fallback_mode=False, valid_for_submission=False))


def main(stage: str, arguments: str) -> None:
    import torch

    a: Row = json.loads(arguments)
    torch.set_num_threads(4)
    folders, scratch, out = {k: Path(v) for k, v in a["folders"].items()}, Path(a["scratch"]), Path(a["out"])
    for path in (scratch, out):
        path.mkdir(parents=True, exist_ok=True)
    pack = Path(a["pack"][0]), a["pack"][1]
    if stage == "precheck":
        precheck(folders, *pack, a["files"], out)
    elif stage == "val":
        val(folders, *pack, read(Path(a["selection"])), scratch, out)
    else:
        raise ValueError(stage)
    print(stage, "finished", time.strftime("%H:%M:%S"), flush=True)
