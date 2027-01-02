"""V2-D + V12-D, 50 + 20 + 20 for every PinPoint query, centered/filled fusion and voting.

Read query fields only. The default path runs both models. --replay skips model
inference and uses the original private vectors and scores for reproducibility.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from cluster_rounds import LIMIT, OFFSET, digest
from export_final import MAIN, OTHERS, audit
from filled_fusion import Filled, FLOOR, NEW as FILL_COUNT, PULL, SHARE, TRUST, WEIGHT, WIDTH
from full_rounds import voted
from lora_data import Row, read, save, sha
from round_scores import SEARCH
from src.data.schemas import QueryPrediction
from src.submission.codabench_exporter import export_codabench_submission, phase_predictions, phase_query_id
from src.submission.config_trace import load_traced_config
from wemm_lora_eval import Gallery, release_queries
from wemm_rounds_eval import FIRST, NEW, pair, pulled

CONFIG = "configs/pinpoint_three_rounds.yaml"
ROUNDS = (FIRST, NEW, NEW)


def adapter(spec: Row) -> Path:
    folder = ROOT / spec["path"]
    pair.check_files(folder, {"adapter_model.safetensors": spec["sha256"], "adapter_config.json": spec["config_sha256"]})
    return folder


def encode(wemm: Path, checkpoint: Path, expected: str, photos: list[str], records: list[Any],
           rows: list[Row], query_cfg: Row) -> tuple[np.ndarray, np.ndarray]:
    """Encode the gallery before attaching any query weights."""
    from embed_lora import encode_all, load_adapter, set_strength
    from src.models.backbones import l2_normalize
    from wemm_lora_plan import settings, use_layout
    from wemm_lora_train import attach, load_wemm

    cfg = settings()
    model, _ = load_wemm(wemm)
    bank = l2_normalize(encode_all("Gallery", model.encode_images, photos, cfg["embed_batch"])).astype(np.float16)
    use_layout(model, query_cfg["layout"], cfg["wording_test"]["instruction"])
    lora, _ = attach(model.torch_module, cfg["lora"])
    load_adapter(lora, checkpoint, expected)
    set_strength(lora, query_cfg["strength"]["default"], cfg["lora"])
    asked = [(r.reference_paths, row["modification_text"]) for r, row in zip(records, rows, strict=True)]
    queries = l2_normalize(encode_all("Queries", model.encode_queries, asked, cfg["embed_batch"]))
    return bank, queries


def search(view: Gallery, vectors: np.ndarray, scorer: Any) -> dict[str, np.ndarray]:
    """Keep the original query for each pull. Only the newly retrieved pairs go to V12-D."""
    from embed_lora import Validation

    records = Validation.search(view, vectors, FIRST)
    previous = 0
    for count in ROUNDS:
        if previous:
            records = pulled(view, records, vectors, SEARCH["pull"], depth=count, previous=previous)[SEARCH["cosine"]]
        end = previous + count
        for at in range(0, len(records), 8):
            jobs = [(r, list(range(previous, end))) for r in records[at:at + 8]]
            expected = {(r.query_id, r.candidate_ids[i]) for r, indices in jobs for i in indices}
            if len(expected) != count * len(jobs) or expected.intersection(view.p_yes):
                raise ValueError("Repeated query/candidate pair")
            scores = scorer.score(jobs)
            if scores.keys() != expected or any(not 0 <= v <= 1 for v in scores.values()):
                raise ValueError("Incomplete or invalid V12-D scores")
            view.p_yes.update(scores)
        previous = end
        print(f"V12-D scored {end} photos per query", flush=True)
    return dict(r=np.asarray([[view.place[i] for i in r.candidate_ids] for r in records]),
                p=np.asarray([[view.p_yes[r.query_id, i] for i in r.candidate_ids] for r in records]),
                swap=np.asarray([r.is_swap_or_remove for r in records]))


def query_digest(rows: list[Row]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def gallery_paths(data: Path, images: Path, cfg: Row) -> dict[str, str]:
    ids = [i.strip() for i in (data / "index_signatures.txt").read_text(encoding="utf-8").splitlines() if i.strip()]
    if digest(ids) != cfg["index_sha256"] or len(set(ids)) != len(ids) or any(not i.isalnum() for i in ids):
        raise ValueError("Unexpected PinPoint gallery index")
    paths = {i: str(images / f"{i}.jpg") for i in ids if (images / f"{i}.jpg").is_file()}
    if digest(list(paths)) not in (cfg["index_sha256"], cfg["mirror_sha256"]):
        raise FileNotFoundError(f"Expected the complete gallery or the original mirror, found {len(paths)} images")
    return paths


def fresh(data: Path, images: Path, wemm: Path, cfg: Row, query_cfg: Row,
          scorer_cfg: Row) -> tuple[dict[str, np.ndarray], list[str], np.ndarray, list[Row], np.ndarray]:
    from embed_lora import Reranker
    from v11_eval import load_reranker, register_release

    if not torch.cuda.is_available():
        raise RuntimeError("Fresh WeMM and V12-D inference requires CUDA")
    query_dir, rank_dir = adapter(cfg["query_adapter"]), adapter(cfg["reranker_adapter"])
    register_release(data)
    rows = release_queries(data / "pinpoint_licensed.parquet")
    if query_digest(rows) != cfg["queries_sha256"]:
        raise ValueError("Unexpected PinPoint queries")
    paths = gallery_paths(data, images, cfg)
    ids, photos = list(paths), list(paths.values())
    if not rows or any(not row["reference_ids"] or not set(row["reference_ids"]) <= paths.keys() for row in rows):
        raise ValueError("Missing reference photos in PinPoint gallery")
    records = [pair.text_record(row, paths, plain=True) for row in rows]
    bank, queries = encode(wemm, query_dir, cfg["query_adapter"]["sha256"], photos, records, rows, query_cfg)
    gc.collect()
    torch.cuda.empty_cache()
    gallery = torch.as_tensor(bank, device=pair.DEVICE, dtype=torch.float32)
    place = {i: n for n, i in enumerate(ids)}
    refs = {paths[i]: gallery[place[i]] for i in {i for row in rows for i in row["reference_ids"]}}
    view = Gallery(ids, photos, gallery, refs, records)
    spec = cfg["reranker_adapter"]
    model = load_reranker(rank_dir, (spec["sha256"], spec["config_sha256"]))
    with TemporaryDirectory() as scratch:
        scorer = Reranker(SimpleNamespace(reranker=model), scorer_cfg, Path(scratch), Path(scratch))
        pools = search(view, queries, scorer)
    return pools, ids, bank, rows, queries


def replay(cfg: Row, parameters: int) -> tuple[dict[str, np.ndarray], list[str], np.ndarray, list[Row], np.ndarray]:
    from score_third_round import POOLS, RUN, VECTORS, WORK
    from smooth_fusion import pinpoint

    run = read(RUN / "run.json")
    files = dict(pools=POOLS, third=WORK / "candidates.npz", scores=RUN / "p_yes_third.jsonl",
                 gallery=VECTORS, ids=VECTORS.with_name("ids.json"))
    if (not run["complete"] or run["fallback_mode"] or run["labels_read"] or run["parameters"] != parameters
            or run["new"] != NEW or {k: sha(v) for k, v in files.items()} != cfg["replay_sha256"]):
        raise ValueError("Incomplete or changed three-round replay inputs")
    pools, ids, bank, rows = pinpoint()
    if query_digest(rows) != cfg["queries_sha256"] or digest(ids) != cfg["mirror_sha256"]:
        raise ValueError("Unexpected replay queries or gallery")
    return pools, ids, bank, rows, pools["v2d"]


@torch.inference_mode()
def finish(pools: dict[str, np.ndarray], ids: list[str], bank: np.ndarray,
           rows: list[Row], queries: np.ndarray) -> dict[str, list[str]]:
    """Center gallery and query vectors, estimate extra photo scores, then vote within reference groups."""
    place = {i: n for n, i in enumerate(ids)}
    shape = (len(rows), sum(ROUNDS))
    r, p = pools["r"], pools["p"]
    if (not rows or len({row["query_id"] for row in rows}) != len(rows) or len(place) != len(ids)
            or len(bank) != len(ids) or len(queries) != len(rows) or len(pools["swap"]) != len(rows)
            or r.shape != shape or p.shape != shape or not np.all((0 <= p) & (p <= 1))
            or r.min() < 0 or r.max() >= len(ids)):
        raise ValueError("Invalid three-round inputs")
    engine = Filled(bank, queries)
    plain = {}
    for n, row in enumerate(rows):
        blocked = [place[i] for i in row["reference_ids"]]
        if (not blocked or len(ids) < sum(ROUNDS) + FILL_COUNT + len(blocked)
                or len(set(r[n])) != sum(ROUNDS) or set(blocked).intersection(r[n])):
            raise ValueError("Invalid candidate pool")
        _, best = engine.best(n, r[n], p[n], engine.plain[blocked].float(), blocked, bool(pools["swap"][n]))
        plain[row["query_id"]] = [ids[i] for i in best]
    return voted(plain, rows)


def export(folder: Path, rows: list[Row], ids: list[str], ranks: dict[str, list[str]], trace: Row, budget: Row) -> None:
    gallery = set(ids)
    refs = {r["query_id"]: set(r["reference_ids"]) for r in rows}
    if (len(refs) != len(rows) or not refs or set(ranks) != set(refs)
            or any(len(v) != 50 or len(set(v)) != 50 or set(v) - gallery or set(v) & refs[q] for q, v in ranks.items())):
        raise ValueError("Invalid top 50")
    predictions = phase_predictions([QueryPrediction(q, ranks[q]) for q in refs], "pinpoint")
    folder.mkdir(parents=True, exist_ok=False)
    result = export_codabench_submission(predictions, folder, [phase_query_id(q, "pinpoint") for q in refs], do_not_submit="NEEDS_TA")
    save(folder / "pipeline_diagnostics.json",
         dict(model_mode=dict(valid_for_submission=False, fallback_mode=False), compliance_audit=budget,
              run_config=trace, labels_read=False, hold="Cross-query voting and training sources await TA confirmation",
              zip_sha256=sha(Path(result["zip"]))))
    print(result["zip"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Use the private December run caches instead of running the models")
    parser.add_argument("--data", type=Path, default=ROOT / "data/pinpoint")
    parser.add_argument("--images", type=Path, help="Flat directory of gallery JPEGs, default DATA/images")
    parser.add_argument("--wemm", type=Path, default=ROOT / "checkpoints/wemm", help="Parent of the pinned WeMM model/ folder")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/pinpoint_three_rounds")
    args = parser.parse_args()
    if args.replay and (args.images is not None or args.data != ROOT / "data/pinpoint" or args.wemm != ROOT / "checkpoints/wemm"):
        parser.error("--replay only accepts the original private inputs")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    cfg, trace = load_traced_config(CONFIG, root=ROOT)
    configs = {p: load_traced_config(p, root=ROOT) for p in (MAIN, *OTHERS)}
    query_cfg = configs[MAIN][0]
    if tuple(cfg["rounds"]) != ROUNDS or pair.ADAPTER != f"keep_1@{query_cfg['strength']['default']:g}" or query_cfg["layout"] != "D":
        raise ValueError("Unexpected V2-D preset")
    budget = audit()
    trace.update(other_configs=[t for _, t in configs.values()], replay=args.replay, query_adapter=pair.ADAPTER,
                 search=SEARCH | dict(third=NEW), centered=dict(width=WIDTH, share=SHARE, weight=WEIGHT),
                 filled=dict(floor=FLOOR, trust=TRUST, pull=PULL, new=FILL_COUNT), voting=dict(limit=LIMIT, offset=OFFSET))
    if args.replay:
        inputs = replay(cfg, budget["total_parameters"])
    else:
        inputs = fresh(args.data, args.images or args.data / "images", args.wemm, cfg, query_cfg,
                       configs["configs/wemm_v10.yaml"][0]["scorer"])
    gc.collect()
    torch.cuda.empty_cache()
    ranks = finish(*inputs)
    trace.update(query_count=len(inputs[3]), gallery_count=len(inputs[1]), gallery_sha256=digest(inputs[1]))
    export(args.output_dir, inputs[3], inputs[1], ranks, trace, budget)


if __name__ == "__main__":
    main()
