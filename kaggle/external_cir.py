"""Offline data loading and Qwen embeddings for external CIR review."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any
from zipfile import ZipFile

import numpy as np

from cir_labels_core import digest, file_hash, read_json, write_json
from cir_s1_mining import load_train
from src.data.schemas import DatasetSplitGuard

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
FLAGS = {"train_eligible": False, "valid_for_submission": False, "fallback_mode": False}


def load_inputs(config: dict[str, Any]) -> tuple[dict, dict, Any]:
    manifest, = INPUT.rglob("external_cir.json")
    DatasetSplitGuard.assert_trainable("external CIR", manifest.parent)
    data = read_json(manifest)
    if digest(data) != config["data_sha256"]:
        raise ValueError("External CIR snapshot changed")
    base = manifest.parent
    archives = list(base.rglob("external_images.zip"))
    if archives:
        base = Path("/kaggle/temp/external")
        with ZipFile(archives[0]) as archive:
            for name, _ in data["images"].values():
                archive.extract(name, base)
    first = next(iter(data["images"].values()))[0]
    if not (base / first).is_file():
        match, = base.rglob(first)
        base = match.parents[len(Path(first).parts) - 1]
    paths = {}
    for iid, (name, checksum) in data["images"].items():
        if file_hash(base / name) != checksum:
            raise ValueError(f"Invalid image: {name}")
        paths[iid] = str(base / name)
    DatasetSplitGuard.assert_no_eval_overlap("external CIR", paths)
    root, = [p.parent.parent for p in INPUT.rglob("cap.rc2.train.json")
             if (p.parent.parent / "image_splits/split.rc2.train.json").is_file()]
    cirr, relative, fingerprint = load_train(root)
    if fingerprint != config["cirr_train_id"] or len(cirr.resolved_images) != len(cirr.corpus):
        raise ValueError("CIRR training gallery changed")
    paths.update({item.image_id: item.image_path for item in cirr.corpus})
    data["relative"] = {**relative, **{i: item[0] for i, item in data["images"].items()}}
    print(f"Verified {len(paths)} images", flush=True)
    return data, paths, cirr


def save_matrix(directory: Path, name: str, ids: list[str], values: np.ndarray) -> None:
    if (values.shape != (len(ids), 2048) or len(ids) != len(set(ids))
            or not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=.01)):
        raise ValueError(f"Invalid embeddings for {name}")
    np.save(directory / f"{name}.npy", values, allow_pickle=False)
    write_json(directory / f"{name}_ids.json", ids)


def embed(config: dict, cfg: dict) -> None:
    import torch
    from src.models.param_auditor import PipelineComplianceAuditor
    from src.models.shared_qwen import QwenEmbeddingBackbone

    data, paths, _ = load_inputs(config)
    model = QwenEmbeddingBackbone(cfg)
    auditor = PipelineComplianceAuditor()
    auditor.register_component("backbone", model.model_name, model.license_name,
                               model.declared_params, model.torch_module, dtype=cfg["dtype"])
    if model.index_signature != config["signature"] or model.device != "cuda":
        raise RuntimeError(f"Unexpected Qwen setup: {model.index_signature}, {model.device}")
    folder = OUT / "external_qwen"
    folder.mkdir(exist_ok=True)
    report = {**FLAGS, "config": config, "model_audit": auditor.to_dict(), "gpu": torch.cuda.get_device_name()}
    train = set(data["pools"]["train"])
    for split in ("train", "val"):
        gallery = sorted({i for pool in data["pools"].values() for i in pool
                          if i in data["images"] and (i in train) == (split == "train")})
        start = time.perf_counter()
        vectors = model.encode_images([paths[i] for i in gallery], batch_size=config["image_batch"])
        key = split + "_gallery"
        report[key] = {"count": len(gallery), "seconds": time.perf_counter() - start}
        save_matrix(folder, key, gallery, vectors)
        print(key, report[key], flush=True)
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["files"] = {p.name: file_hash(p) for p in folder.iterdir() if p.name != "manifest.json"}
    write_json(folder / "manifest.json", report)
    print(report, flush=True)
