"""CLI Script: convert a `run_retrieval.py --phase stage1` cache into a shortlist hand-off file.

Lets the verifier work start from an A0 pool before the retrieval owners ship
their own shortlists. Output follows `docs/handoff/handoff-schemas.md`:

    python scripts/stage1_to_shortlist.py --work-dir outputs/a0/work --pool-id a0_cirrval_tune `
        --query-ids artifacts/cirr_split/tune.json --data-dir data/CIRR --split val `
        --out outputs/handoff/shortlist__a0_cirrval_tune.jsonl

`--data-dir` restores the original modification text (the stage-1 cache keeps the
normalized text only). The candidates, cosine scores and order are copied as is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.handoff import (
    ShortlistCandidate,
    ShortlistEntry,
    file_sha256,
    guard_tuning_images,
    guard_tuning_paths,
    manifest_id,
    write_meta,
    write_records,
)
from src.pipeline.stages import Stage1Record


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="stage1.jsonl -> shortlist hand-off (schema v1).")
    p.add_argument("--work-dir", type=Path, required=True, help="Folder with stage1.jsonl + stage1_meta.json.")
    p.add_argument("--pool-id", required=True, help="e.g. a0_cirrval_tune_b01")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", default="A0", choices=["A0", "A1", "A2"])
    p.add_argument("--query-ids", type=Path, default=None, help="JSON list: keep only these queries (locked manifest).")
    p.add_argument("--data-dir", default=None, help="Dataset dir, to copy the original modification text.")
    p.add_argument("--split", default="val")
    p.add_argument("--max-candidates", type=int, default=50)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = _parse_args(argv)
    # Shortlists feed tuning: refuse PinPoint inputs before reading them (DR-02).
    guard_tuning_paths("shortlist", [args.work_dir, args.data_dir, args.query_ids])
    meta_file = args.work_dir / "stage1_meta.json"
    stage1_file = args.work_dir / "stage1.jsonl"
    if not (meta_file.exists() and stage1_file.exists()):
        raise SystemExit(f"No stage-1 cache in {args.work_dir}.")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if file_sha256(stage1_file) != meta["stage1_run_id"]:
        raise SystemExit("stage1.jsonl was modified after --phase stage1 wrote it.")
    if meta.get("fallback_components"):
        raise SystemExit(f"Stage-1 cache was built with fallback models: {meta['fallback_components']}")
    run_cfg = meta.get("run_config") or {}
    if meta.get("dataset_type") == "pinpoint":
        raise SystemExit("Shortlists feed tuning; a PinPoint stage-1 cache is refused (DR-02).")

    with stage1_file.open(encoding="utf-8") as fh:
        records = [Stage1Record.from_json(line) for line in fh if line.strip()]
    if args.query_ids is not None:
        wanted = json.loads(args.query_ids.read_text(encoding="utf-8"))
        have = {r.query_id for r in records}
        missing = sorted(set(wanted) - have)
        if missing:
            raise SystemExit(f"{len(missing)} manifest IDs are absent from the stage-1 cache, e.g. {missing[:3]}")
        keep = set(wanted)
        records = [r for r in records if r.query_id in keep]

    original_text: dict[str, str] = {}
    if args.data_dir:
        from src.data.cirr_dataset import CIRRDataset

        ds = CIRRDataset(args.data_dir, split=args.split)
        original_text = {q.query_id: q.modification_text for q in ds.queries}

    gallery_id = f"{meta.get('dataset_type', 'cirr')}_{run_cfg.get('split') or 'na'}"
    entries: list[ShortlistEntry] = []
    for r in records:
        n = min(len(r.candidate_ids), args.max_candidates)
        entries.append(
            ShortlistEntry(
                pool_id=args.pool_id,
                query_id=r.query_id,
                reference_ids=list(r.reference_ids),
                modification_text=original_text.get(r.query_id, r.canonical_text),
                gallery_id=gallery_id,
                method=args.method,
                route="composed",
                config_id=str(meta["stage1_fingerprint"]),
                candidates=[
                    ShortlistCandidate(
                        id=r.candidate_ids[i],
                        rank=i + 1,
                        cosine=float(r.stage1_scores[i]),
                        max_ref_sim=float(r.max_ref_sims[i]),
                    )
                    for i in range(n)
                ],
                retrieval_ms=float(r.stage1_ms),
            )
        )
    guard_tuning_images("shortlist", {i for e in entries for i in (*e.reference_ids, *(c.id for c in e.candidates))})
    n = write_records(args.out, entries)
    write_meta(
        args.out,
        n,
        kind="shortlist",
        pool_id=args.pool_id,
        method=args.method,
        gallery_id=gallery_id,
        manifest_id=manifest_id(e.query_id for e in entries),
        source_stage1_run_id=meta["stage1_run_id"],
        stage1_fingerprint=meta["stage1_fingerprint"],
        text_source="dataset" if original_text else "normalized_stage1_text",
        run_config=run_cfg,
    )
    print(f"[stage1_to_shortlist] {n} queries -> {args.out}")
    return args.out


if __name__ == "__main__":
    main()
