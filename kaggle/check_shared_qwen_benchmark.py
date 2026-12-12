"""Verify all shared-Qwen benchmark artifacts and replay CIRR validation metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.submission.codabench_exporter import validate_predictions


def check_bundle(path: Path, cirr: Path) -> dict[str, dict[str, float]]:
    val = CIRRDataset(cirr, split="val", for_training=False)
    queries = {query.query_id: query for query in val.queries}
    if len(queries) != 4181 or queries.keys() != val.qrels.keys():
        raise ValueError("Local CIRR val metadata must cover all 4,181 labeled queries.")
    with ZipFile(path) as archive:
        if issue := archive.testzip():
            raise ValueError(f"ZIP CRC check failed for {issue}.")
        manifest = json.loads(archive.read("manifest.json"))
        audit = manifest["compliance_audit"]
        if (manifest["fallback_mode"] or manifest["valid_for_submission"]
                or audit["total_parameters"] != 3_536_942_080 or not audit["compliant"]
                or len(audit["components"]) != 4
                or any(component["counted_mode"] != "exact_pytorch" for component in audit["components"])):
            raise ValueError("Unexpected model or compliance status in benchmark manifest.")
        local_caption_sha = hashlib.sha256((cirr / "captions/cap.rc2.val.json").read_bytes()).hexdigest()
        if manifest["val_captions_sha256"] != local_caption_sha:
            raise ValueError("The benchmark used different validation captions.")
        for split, expected_count in (("train", 16_939), ("val", 2_297)):
            source = (cirr / "image_splits" / f"split.rc2.{split}.json").read_bytes()
            if manifest["gallery_split_sha256"][split] != hashlib.sha256(source).hexdigest():
                raise ValueError(f"The benchmark gallery differs from local CIRR {split}.")
            prefix = f"gallery/{split}"
            metadata = json.loads(archive.read(f"{prefix}/index_metadata.json"))
            if len(metadata["image_ids"]) != expected_count or set(metadata["image_ids"]) != json.loads(source).keys():
                raise ValueError(f"Incomplete or foreign gallery IDs in {split}.")
            with archive.open(f"{prefix}/embeddings.npy") as stream:
                matrix = np.load(stream, allow_pickle=False)
            if matrix.dtype != np.float32 or matrix.shape != (expected_count, 2048) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid gallery vectors in {split}.")
            faiss_index = faiss.deserialize_index(np.frombuffer(archive.read(f"{prefix}/gallery.faiss"), dtype=np.uint8))
            if faiss_index.ntotal != expected_count or faiss_index.d != 2048 or not np.array_equal(
                faiss_index.reconstruct_n(0, expected_count), matrix
            ):
                raise ValueError(f"FAISS rows and saved embeddings disagree in {split}.")

        with archive.open("queries/val_embeddings.npy") as stream:
            vectors = np.load(stream, allow_pickle=False)
        query_ids = json.loads(archive.read("queries/val_query_ids.json"))
        if (query_ids != sorted(queries) or vectors.dtype != np.float32 or vectors.shape != (len(queries), 2048)
                or not np.isfinite(vectors).all()):
            raise ValueError("Invalid or incomplete validation query vector export.")

        stage1 = [json.loads(line) for line in archive.read("rankings/stage1.jsonl").splitlines()]
        stage2 = [json.loads(line) for line in archive.read("rankings/stage2.jsonl").splitlines()]
        if [row["query_id"] for row in stage1] != query_ids or [row["query_id"] for row in stage2] != query_ids:
            raise ValueError("Both ranking files must cover every validation query in embedding order.")
        gallery_ids = {item.image_id for item in val.corpus}
        for first, second in zip(stage1, stage2, strict=True):
            ids = set(first["image_ids"])
            if (ids - gallery_ids or ids.intersection(queries[first["query_id"]].reference_ids)
                    or ids != set(second["image_ids"]) or ids != set(second["verifier_ranked_ids"])):
                raise ValueError(f"Invalid retrieval candidate set for {first['query_id']}.")
        replay = {}
        for name, rows, key in (("stage1", stage1, "image_ids"), ("stage2_verifier", stage2, "verifier_ranked_ids"),
                                ("stage2_fused", stage2, "image_ids")):
            predictions = [QueryPrediction(row["query_id"], row[key]) for row in rows]
            validate_predictions(predictions, query_ids, min_k=50)
            replay[name] = evaluate_predictions(predictions, val.qrels, precision=6)
        if replay != json.loads(archive.read("metrics.json")):
            raise ValueError("Published metrics disagree with the saved rankings.")
    return replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--cirr-root", type=Path, default=ROOT / "data/CIRR")
    args = parser.parse_args()
    print(json.dumps(check_bundle(args.archive, args.cirr_root), indent=2))


if __name__ == "__main__":
    main()
