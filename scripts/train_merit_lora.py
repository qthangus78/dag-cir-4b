"""Research-only MERIT pairwise training. Never writes a retrieval export."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.merit_pairs import load_merit
from src.data.schemas import DatasetSplitGuard


def verify_checkpoint(path: Path, split: dict[str, list[str]], cfg: dict, reranker: dict) -> None:
    """Require the original full run, its exact data split and an unmodified adapter."""
    run = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    original = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
    if run["mode"] != "train" or split != original or cfg != run["config"] or reranker != run["reranker"]:
        raise ValueError("Checkpoint must match a full MERIT run with the identical split and config")
    if adapter_hashes(path) != run["adapter_sha256"]:
        raise ValueError("Adapter files differ from the training run")


def adapter_hashes(path: Path) -> dict[str, str]:
    return {name: sha256((path / name).read_bytes()).hexdigest()
            for name in ("adapter_config.json", "adapter_model.safetensors")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/CS419_CIR_train.zip")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/merit_pairwise_lora.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/merit_lora")
    parser.add_argument("--loss", choices=("pairwise", "bce", "hybrid"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--cirr-percent", type=int, choices=range(101), metavar="PERCENT",
                        help="Replace this percentage of MERIT train queries with CIRR train")
    parser.add_argument("--bce-weight", type=float, help="BCE fraction of the hybrid objective")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Verify data without loading torch or weights")
    mode.add_argument("--smoke", action="store_true", help="One optimizer step and two dev queries")
    mode.add_argument("--evaluate", type=Path, metavar="ADAPTER", help="Re-evaluate a saved adapter")
    args = parser.parse_args()
    DatasetSplitGuard.assert_trainable("MERIT", args.archive)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training = cfg["training"]
    for key in ("loss", "epochs", "bce_weight", "cirr_percent"):
        if getattr(args, key) is not None:
            training[key] = getattr(args, key)
    if training["epochs"] < 1:
        parser.error("Expected positive --epochs")
    if "cirr_percent" in training and not 0 <= training["cirr_percent"] <= 100:
        parser.error("Invalid CIRR percentage")
    if training.get("cirr_percent"):
        DatasetSplitGuard.assert_trainable("CIRR", args.archive)
    if training.get("loss") == "hybrid" and not 0 < training.get("bce_weight", 0) < 1:
        parser.error("Hybrid requires --bce-weight between zero and one")
    if args.smoke:
        training["epochs"] = 1
    shared = yaml.safe_load((ROOT / "configs/shared_qwen_huy_phuc.yaml").read_text(encoding="utf-8"))
    out = args.output
    if (out / "run.json").exists() or (out / "adapter").exists():
        parser.error("Choose a fresh output directory to avoid mixing runs")
    train, dev, images, skipped = load_merit(args.archive, cfg)
    if args.smoke:
        train = train[:cfg["training"]["accumulation"]]
        dev = dev[:2]
    out.mkdir(parents=True, exist_ok=True)
    split = {"train": [q.query_id for q in train], "dev": [q.query_id for q in dev]}
    if args.evaluate:
        verify_checkpoint(args.evaluate, split, cfg, shared["reranker"])
    (out / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    run = {
        "mode": "check" if args.check_only else "smoke" if args.smoke else "eval" if args.evaluate else "train",
        "model_mode": {"valid_for_submission": False, "fallback_mode": False},
        "config": cfg, "reranker": shared["reranker"], "images_verified": len(images),
        "train": len(train), "dev": len(dev), "skipped_no_negative": skipped,
        "cirr_train": sum(q.query_id.startswith("cirr:train:") for q in train),
        "dev_pairs": sum(len(q.positives) * len(q.negatives) for q in dev),
    }

    def save() -> None:
        (out / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False), encoding="utf-8")

    print({k: v for k, v in run.items() if k not in ("config", "reranker")}, flush=True)
    if args.check_only:
        save()
        return

    import torch
    from src.training.merit_lora import build_verifier, evaluate, fit

    torch.manual_seed(cfg["seed"])
    verifier, adapter, audit = build_verifier(shared["reranker"], cfg["lora"], args.evaluate)
    run.update(audit=audit, gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)
    torch.cuda.reset_peak_memory_stats()
    with adapter.disable_adapter():
        run["baseline"] = evaluate(verifier, adapter, images, dev)
    print("baseline", run["baseline"], flush=True)
    save()
    if args.evaluate is None:
        run["history"] = []
        start = time.perf_counter()

        def record(epoch: int, loss: float) -> None:
            nonlocal start
            elapsed = time.perf_counter() - start
            dest = out if epoch == training["epochs"] else out / f"epoch_{epoch}"
            adapter.save_pretrained(dest / "adapter", safe_serialization=True, save_embedding_layers=False)
            metrics = evaluate(verifier, adapter, images, dev)
            run["history"].append(dict(epoch=epoch, train_loss=loss, train_seconds=elapsed, dev=metrics))
            run.update(adapted=metrics, adapter_sha256=adapter_hashes(dest / "adapter"),
                       train_seconds=sum(x["train_seconds"] for x in run["history"]),
                       train_loss=[x["train_loss"] for x in run["history"]],
                       peak_vram_bytes=torch.cuda.max_memory_allocated())
            (dest / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
            (dest / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False), encoding="utf-8")
            print("epoch metrics", run["history"][-1], flush=True)
            start = time.perf_counter()

        fit(verifier, adapter, images, train, training, cfg["seed"], record)
    else:
        run["adapter"] = str(args.evaluate)
        run["adapted"] = evaluate(verifier, adapter, images, dev)
    run["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
    print("adapted", run["adapted"], flush=True)
    save()


if __name__ == "__main__":
    main()
