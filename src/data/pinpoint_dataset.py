"""PinPoint Evaluation-Only Dataset Reader (Mahadev et al., 2026).

STRICT COMPLIANCE NOTE:
PinPoint is the Private Test benchmark for CS419. This loader is strictly
READ-ONLY for autonomous inference and post-competition evaluation. Calling it
with `for_training=True` immediately raises `PinPointTrainingViolationError`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.schemas import (
    CIRQuery,
    CorpusItem,
    DatasetSplitGuard,
    PinPointTrainingViolationError,
    RelevanceJudgment,
)


class PinPointEvalDataset:
    """Inference & post-competition evaluation reader for PinPoint format."""

    def __init__(self, root_dir: str | Path, for_training: bool = False) -> None:
        if for_training:
            raise PinPointTrainingViolationError(
                "STRICT RULE VIOLATION: PinPoint dataset CANNOT be loaded with "
                "for_training=True. Teams MUST NOT train or fine-tune on PinPoint."
            )
        self.root_dir = Path(root_dir)
        self.corpus: list[CorpusItem] = []
        self.queries: list[CIRQuery] = []
        self.qrels: dict[str, RelevanceJudgment] = {}
        self._id_to_path: dict[str, str] = {}
        self._load()
        # Mark this folder + fingerprint its corpus so no training loader can use it.
        DatasetSplitGuard.register_eval_only(
            self.root_dir, (item.image_id for item in self.corpus)
        )

    def _read_json_or_jsonl(self, path: Path) -> list[dict[str, Any]]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if path.suffix.lower() == ".jsonl" or text.startswith("{") and "\n{" in text:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        data = json.loads(text)
        if isinstance(data, dict):
            return list(data.values())
        return list(data)

    def _resolve_path(self, rel_or_id: str) -> str:
        candidate = (self.root_dir / rel_or_id).resolve()
        if candidate.exists():
            return str(candidate)
        for folder in ("images", "corpus", "gallery"):
            for ext in ("", ".jpg", ".jpeg", ".png", ".webp"):
                alt = (self.root_dir / folder / f"{rel_or_id}{ext}").resolve()
                if alt.exists():
                    return str(alt)
        return str(candidate)

    def _load(self) -> None:
        corpus_candidates = [
            self.root_dir / "corpus.jsonl",
            self.root_dir / "corpus.json",
            self.root_dir / "images.json",
        ]
        corpus_file = next((p for p in corpus_candidates if p.exists()), None)
        if corpus_file is None:
            raise FileNotFoundError(
                f"No corpus file (corpus.jsonl / corpus.json) found in {self.root_dir}"
            )

        for row in self._read_json_or_jsonl(corpus_file):
            img_id = str(row.get("image_id") or row.get("id"))
            raw_path = str(row.get("image_path") or row.get("path") or img_id)
            abs_path = self._resolve_path(raw_path)
            self._id_to_path[img_id] = abs_path
            self.corpus.append(
                CorpusItem(image_id=img_id, image_path=abs_path, metadata=row)
            )

        query_candidates = [
            self.root_dir / "queries.jsonl",
            self.root_dir / "queries.json",
            self.root_dir / "test_queries.json",
        ]
        query_file = next((p for p in query_candidates if p.exists()), None)
        if query_file is None:
            raise FileNotFoundError(
                f"No query file (queries.jsonl / queries.json) found in {self.root_dir}"
            )

        for row in self._read_json_or_jsonl(query_file):
            qid = str(row.get("query_id") or row.get("id"))
            # PinPoint natively includes 13.4% multi-image queries!
            raw_refs = (
                row.get("reference_ids")
                or row.get("reference_images")
                or ([row["reference_id"]] if "reference_id" in row else [])
            )
            ref_ids = [str(r) for r in raw_refs]
            ref_paths = [
                self._id_to_path.get(rid, self._resolve_path(rid)) for rid in ref_ids
            ]
            mod_text = str(
                row.get("modification_text")
                or row.get("query_text")
                or row.get("instruction")
                or ""
            )
            base_qid = str(row.get("base_query_id") or qid)

            self.queries.append(
                CIRQuery(
                    query_id=qid,
                    reference_ids=ref_ids,
                    reference_paths=ref_paths,
                    modification_text=mod_text,
                    base_query_id=base_qid,
                    domain=row.get("domain"),
                )
            )

            if "positive_ids" in row or "positives" in row:
                pos = {str(x) for x in (row.get("positive_ids") or row.get("positives", []))}
                neg = {
                    str(x)
                    for x in (row.get("hard_negative_ids") or row.get("negatives", []))
                }
                self.qrels[qid] = RelevanceJudgment(
                    query_id=qid,
                    positive_ids=pos,
                    hard_negative_ids=neg,
                    base_query_id=base_qid,
                )

        # Optional separate qrels.jsonl / qrels.json
        for qrel_name in ("qrels.jsonl", "qrels.json"):
            qrel_file = self.root_dir / qrel_name
            if qrel_file.exists():
                for row in self._read_json_or_jsonl(qrel_file):
                    qid = str(row["query_id"])
                    entry = self.qrels.setdefault(
                        qid, RelevanceJudgment(query_id=qid, positive_ids=set())
                    )
                    label = int(row.get("relevance", row.get("label", 0)))
                    doc_id = str(row.get("image_id") or row.get("doc_id"))
                    if label > 0:
                        entry.positive_ids.add(doc_id)
                    elif label < 0:
                        entry.hard_negative_ids.add(doc_id)


if __name__ == "__main__":
    # Run once right after downloading PinPoint:
    #   python -m src.data.pinpoint_dataset data/pinpoint
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.data.pinpoint_dataset <pinpoint_root>")
    ds = PinPointEvalDataset(sys.argv[1])
    print(
        f"[PinPoint] Registered {len(ds.corpus)} corpus images as evaluation-only "
        f"(marker in {ds.root_dir}, registry {DatasetSplitGuard.registry_path()})."
    )
