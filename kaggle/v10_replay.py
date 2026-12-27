"""Benchmark frozen V10 on saved WeMM candidates without running Stage 1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from lora_data import Row, save
from wemm_trial import cut_reranker, load_reranker, parameters


class Side:
    """Track only the pairs scored during this replay."""

    def __init__(self, p_yes: dict[tuple[str, str], float]) -> None:
        self.p_yes = p_yes

    def missing(self, records: list[SimpleNamespace], depth: int) -> list[tuple[SimpleNamespace, list[int]]]:
        jobs = [(r, [k for k, i in enumerate(r.candidate_ids[:depth]) if (r.query_id, i) not in self.p_yes]) for r in records]
        return [(r, rows) for r, rows in jobs if rows]


def replay_records(root: Path, data: Row) -> list[SimpleNamespace]:
    """Resolve compact shortlist positions against the original gallery, even on a newer mirror."""
    from src.data.schemas import DatasetSplitGuard

    corpus = set((root / "index_signatures.txt").read_text().split())
    ids = sorted(corpus - set(data["gallery_missing"]))
    if hashlib.sha256("".join(ids).encode()).hexdigest() != data["gallery_sha256"]:
        raise ValueError("WeMM gallery ID mismatch")
    DatasetSplitGuard.register_eval_only(root, corpus)
    paths = {n: str(root / "images" / f"{ids[n]}.jpg") for _, _, refs, new in data["rows"] for n in refs + new}
    for path in paths.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return [SimpleNamespace(query_id=q, canonical_text=text, reference_paths=[paths[n] for n in refs],
                            candidate_ids=[ids[n] for n in new], candidate_paths=[paths[n] for n in new])
            for q, text, refs, new in data["rows"]]


def replay(root: Path, data: Row, adapter: Path, cfg: Row, scratch: Path, out: Path, provenance: Row) -> None:
    """Time only reranking, with a cold vision cache and no old probabilities."""
    import torch
    from embed_lora import Reranker

    records = replay_records(root, data)
    count = sum(len(r.candidate_ids) for r in records)
    print("WeMM replay", len(records), "queries,", count, "pairs on", torch.cuda.get_device_name(), flush=True)
    model = load_reranker(adapter)
    if len(cut_reranker(model)) != cfg["vocabulary"]["reranker"]:
        raise ValueError("Unexpected V10 vocabulary")
    out.mkdir(parents=True, exist_ok=False)
    runner = Reranker(SimpleNamespace(reranker=model), cfg["scorer"], scratch, out)
    side = Side({})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    complete = runner.fill("WeMM", side, records, cfg["depth"], start + cfg["reranker_stop_minutes"] * 60)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    scorer = runner.scorer
    report = {**provenance, "previous_source": data["previous_source"], "valid_for_submission": False, "labels_scored": False,
              "complete": complete and len(side.p_yes) == count, "queries": len(records), "pairs": len(side.p_yes),
              "seconds": elapsed, "pairs_per_s": len(side.p_yes) / elapsed, "cache_by_refs": scorer.cache_by_refs,
              "hits": scorer.hits, "lookups": scorer.lookups, "tokens": runner.tokens, "max_pairs": runner.limit,
              "gpu": torch.cuda.get_device_name(), "peak_vram_bytes": torch.cuda.max_memory_allocated(),
              "reranker_parameters": parameters(model.torch_module), "fallback_mode": model.using_fallback}
    save(out / "run.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not report["complete"]:
        raise RuntimeError("Incomplete WeMM replay")
