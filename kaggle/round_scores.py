"""Score missing V12-D pairs in the 50 + 20 search using the original multimodal record."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from lora_data import Row
from wemm_rounds_eval import FIRST, MIN_P, NEW, TOP

SEARCH = dict(first=FIRST, new=NEW, pull=0.25, top=TOP, min_p=MIN_P, cosine="original")


def shared_queries(rows: list[Row], limit: int) -> list[str]:
    """Identify one-photo queries that keep their original ranking without voting."""
    used = Counter(i for row in rows for i in row["reference_ids"])
    return [r["query_id"] for r in rows if len(r["reference_ids"]) == 1 and used[r["reference_ids"][0]] > limit]


def fill(view: Any, records: list[Any], scorer: Any, shards: Path, images: Path, log: Path, label: str) -> int:
    from embed_lora_pinpoint import unpack

    jobs = [(r, indices) for r in records if (indices := [i for i, k in enumerate(r.candidate_ids)
                                                          if (r.query_id, k) not in view.p_yes])]
    if not jobs:
        return 0
    unpack(shards, {r.candidate_ids[i] for r, indices in jobs for i in indices}, images)
    total = sum(len(indices) for _, indices in jobs)
    print(label, total, "new pairs across", len(jobs), "queries", flush=True)
    done = 0
    with log.open("a", encoding="utf-8") as stream:
        for at in range(0, len(jobs), 8):
            subset = jobs[at:at + 8]
            found = scorer.score(subset)
            expected = {(r.query_id, r.candidate_ids[i]) for r, indices in subset for i in indices}
            if set(found) != expected or any(not 0 <= p <= 1 for p in found.values()):
                raise ValueError("Invalid new scores")
            view.p_yes.update(found)
            stream.writelines(json.dumps([q, i, p]) + "\n" for (q, i), p in found.items())
            done += len(found)
            if at % 80 == 0 or done == total:
                print(label, done, "/", total, flush=True)
    return done
