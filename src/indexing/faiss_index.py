"""Offline Vector Indexer (FAISS FlatIP / HNSW + NumPy Fallback).

Separately logs Offline Indexing Cost (time, throughput, index disk size) from
Online Query Latency to satisfy CS419 Grading Criteria (Slide 8).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.models.backbones import l2_normalize


class OfflineVectorIndex:
    """Stores L2-normalized gallery vectors and performs fast Top-K cosine search."""

    def __init__(
        self,
        embed_dim: int = 768,
        index_type: str = "FlatIP",
        prefer_faiss: bool = True,
    ) -> None:
        self.embed_dim = embed_dim
        self.index_type = index_type
        self.prefer_faiss = prefer_faiss
        self.image_ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self.image_paths: dict[str, str] = {}
        self.embeddings: np.ndarray | None = None
        self._faiss_index: Any = None
        self.backend_used: str = "numpy_exact_ip"
        self.indexing_stats: dict[str, Any] = {}

    def _try_build_faiss(self, matrix: np.ndarray) -> None:
        if not self.prefer_faiss:
            return
        try:
            import faiss  # type: ignore

            d = matrix.shape[1]
            if self.index_type.upper().startswith("HNSW"):
                m = int(self.index_type[4:] or "32")
                index = faiss.IndexHNSWFlat(d, m, faiss.METRIC_INNER_PRODUCT)
            else:
                index = faiss.IndexFlatIP(d)
            index.add(np.ascontiguousarray(matrix, dtype=np.float32))
            self._faiss_index = index
            self.backend_used = f"faiss_{self.index_type}"
        except ImportError:
            self._faiss_index = None
            self.backend_used = "numpy_exact_ip"

    def build(
        self,
        image_ids: list[str],
        image_paths: list[str],
        embeddings: np.ndarray,
        encoding_elapsed_sec: float = 0.0,
    ) -> dict[str, Any]:
        if len(image_ids) != embeddings.shape[0]:
            raise ValueError("Length of image_ids must match embeddings rows.")

        t0 = time.perf_counter()
        normed = np.ascontiguousarray(l2_normalize(embeddings), dtype=np.float32)
        self.embed_dim = int(normed.shape[1])
        self.image_ids = [str(x) for x in image_ids]
        self._id_to_row = {iid: row for row, iid in enumerate(self.image_ids)}
        self.image_paths = {
            str(iid): str(ipath) for iid, ipath in zip(image_ids, image_paths)
        }
        self.embeddings = normed
        self._try_build_faiss(normed)
        index_struct_sec = time.perf_counter() - t0
        total_sec = encoding_elapsed_sec + index_struct_sec

        self.indexing_stats = {
            "num_gallery_images": len(self.image_ids),
            "embed_dim": self.embed_dim,
            "backend": self.backend_used,
            "feature_extraction_sec": round(encoding_elapsed_sec, 4),
            "index_construction_sec": round(index_struct_sec, 4),
            "total_offline_indexing_sec": round(total_sec, 4),
            "images_per_sec": round(
                len(self.image_ids) / max(total_sec, 1e-6), 2
            ),
            "embedding_memory_mb": round(normed.nbytes / (1024 * 1024), 3),
        }
        return self.indexing_stats

    def get_embedding_by_id(self, image_id: str) -> np.ndarray | None:
        if self.embeddings is None:
            return None
        row = self._id_to_row.get(image_id)
        return None if row is None else self.embeddings[row]

    def get_embeddings_by_ids(self, image_ids: list[str]) -> np.ndarray:
        """Stacks the stored vectors of `image_ids` (all must be indexed) -> [N, D]."""
        if self.embeddings is None:
            raise RuntimeError("Index is empty.")
        rows = [self._id_to_row[i] for i in image_ids]
        return self.embeddings[rows]

    def search(
        self, query_vec: np.ndarray, top_k: int = 50, exclude_ids: set[str] | None = None
    ) -> tuple[list[str], np.ndarray]:
        """Returns (ranked_image_ids, cosine_scores) of length <= top_k."""
        if self.embeddings is None or len(self.image_ids) == 0:
            return [], np.zeros(0, dtype=np.float32)

        q = np.ascontiguousarray(
            l2_normalize(query_vec.reshape(1, -1)), dtype=np.float32
        )
        fetch_k = min(
            len(self.image_ids), top_k + (len(exclude_ids) if exclude_ids else 0) + 5
        )

        if self._faiss_index is not None:
            scores_2d, indices_2d = self._faiss_index.search(q, fetch_k)
            raw_scores = scores_2d[0]
            raw_indices = indices_2d[0]
        else:
            all_scores = (self.embeddings @ q[0]).astype(np.float32)
            if fetch_k < len(all_scores):
                part = np.argpartition(-all_scores, fetch_k - 1)[:fetch_k]
                order = part[np.argsort(-all_scores[part])]
            else:
                order = np.argsort(-all_scores)
            raw_indices = order
            raw_scores = all_scores[order]

        out_ids: list[str] = []
        out_scores: list[float] = []
        for idx, sc in zip(raw_indices, raw_scores):
            if idx < 0:
                continue
            iid = self.image_ids[int(idx)]
            if exclude_ids and iid in exclude_ids:
                continue
            out_ids.append(iid)
            out_scores.append(float(sc))
            if len(out_ids) >= top_k:
                break

        return out_ids, np.asarray(out_scores, dtype=np.float32)

    def save(self, index_dir: str | Path) -> None:
        if self.embeddings is None:
            raise RuntimeError("Cannot save an empty index.")
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "embeddings.npy", self.embeddings)
        meta = {
            "embed_dim": self.embed_dim,
            "index_type": self.index_type,
            "backend_used": self.backend_used,
            "image_ids": self.image_ids,
            "image_paths": self.image_paths,
            "indexing_stats": self.indexing_stats,
        }
        (out / "index_metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if self._faiss_index is not None:
            import faiss  # type: ignore

            faiss.write_index(self._faiss_index, str(out / "gallery.faiss"))

    @classmethod
    def load(cls, index_dir: str | Path, prefer_faiss: bool = True) -> OfflineVectorIndex:
        src = Path(index_dir)
        meta = json.loads((src / "index_metadata.json").read_text(encoding="utf-8"))
        inst = cls(
            embed_dim=int(meta["embed_dim"]),
            index_type=str(meta.get("index_type", "FlatIP")),
            prefer_faiss=prefer_faiss,
        )
        inst.image_ids = list(meta["image_ids"])
        inst._id_to_row = {iid: row for row, iid in enumerate(inst.image_ids)}
        inst.image_paths = dict(meta.get("image_paths", {}))
        inst.indexing_stats = dict(meta.get("indexing_stats", {}))
        inst.embeddings = np.load(src / "embeddings.npy").astype(np.float32)

        faiss_path = src / "gallery.faiss"
        if prefer_faiss and faiss_path.exists():
            try:
                import faiss  # type: ignore

                inst._faiss_index = faiss.read_index(str(faiss_path))
                inst.backend_used = f"faiss_{inst.index_type}"
            except ImportError:
                inst._try_build_faiss(inst.embeddings)
        else:
            inst._try_build_faiss(inst.embeddings)
        return inst
