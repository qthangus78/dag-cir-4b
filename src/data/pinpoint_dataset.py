"""PinPoint Evaluation-Only Dataset Reader (Mahadev et al., 2026).

STRICT COMPLIANCE NOTE:
PinPoint is the Private Test benchmark for CS419. This loader is strictly
READ-ONLY for autonomous inference and evaluation. Calling it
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


OFFICIAL_PARQUET = "pinpoint_licensed.parquet"
OFFICIAL_INDEX = "index_signatures.txt"


_MISSING_SIGNATURES = frozenset({"", "none", "nan", "null"})


def _signature(value: Any) -> str | None:
    """Image signature of a parquet cell, or None for the release's missing markers."""
    text = "" if value is None else str(value).strip()
    return None if text.lower() in _MISSING_SIGNATURES else text


def signature_to_url(signature: str) -> str:
    """Pinterest CDN URL of a PinPoint image (from the official README)."""
    s = signature
    return f"https://i.pinimg.com/736x/{s[:2]}/{s[2:4]}/{s[4:6]}/{s}.jpg"


class PinPointEvalDataset:
    """Inference & evaluation reader for PinPoint format.

    Supports the official release (pinterest/pinpoint-dataset):
      - `pinpoint_licensed.parquet`: query_id, query_image_signature,
        query_image_signature2 (optional 2nd reference), instruction,
        positive_candidates, negative_candidates
      - `index_signatures.txt`: one corpus image signature per line
      - images expected locally at `images/<signature>.jpg` (see `signature_to_url`)
    and a generic JSON/JSONL layout (`corpus.json` + `queries.json`).
    """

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
        # Checked once: probing absent folders for 110,000 images takes over half an hour.
        self._image_folders = [
            folder for folder in ("images", "corpus", "gallery") if (self.root_dir / folder).is_dir()
        ]
        self._load()
        # Mark this folder + fingerprint EVERY image it references (corpus, query
        # references, labeled positives/negatives) so no training loader can use them.
        eval_ids: set[str] = {item.image_id for item in self.corpus}
        for q in self.queries:
            eval_ids.update(q.reference_ids)
        for rel in self.qrels.values():
            eval_ids.update(rel.positive_ids)
            eval_ids.update(rel.hard_negative_ids)
        DatasetSplitGuard.register_eval_only(self.root_dir, sorted(eval_ids))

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
        for folder in self._image_folders:
            for ext in ("", ".jpg", ".jpeg", ".png", ".webp"):
                alt = (self.root_dir / folder / f"{rel_or_id}{ext}").resolve()
                if alt.exists():
                    return str(alt)
        return str(candidate)

    def _load(self) -> None:
        parquet = self.root_dir / OFFICIAL_PARQUET
        if parquet.exists():
            self._load_official_parquet(parquet, self.root_dir / OFFICIAL_INDEX)
            return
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

        self._load_separate_qrels()

    def _load_official_parquet(self, parquet: Path, index_file: Path) -> None:
        import pyarrow.parquet as pq  # optional dependency, only for the official release

        if not index_file.exists():
            raise FileNotFoundError(f"Missing corpus file '{index_file}' next to {parquet.name}")
        signatures = [
            line.strip()
            for line in index_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for sig in signatures:
            abs_path = self._resolve_path(sig)
            self._id_to_path[sig] = abs_path
            self.corpus.append(
                CorpusItem(image_id=sig, image_path=abs_path, metadata={"url": signature_to_url(sig)})
            )

        rows = pq.read_table(parquet).to_pylist()
        seen: dict[str, int] = {}
        for row in rows:
            raw_qid = str(row["query_id"])
            # Paraphrases may share a query_id; keep every row addressable.
            n = seen.get(raw_qid, 0)
            seen[raw_qid] = n + 1
            qid = raw_qid if n == 0 else f"{raw_qid}_p{n}"

            first = _signature(row.get("query_image_signature"))
            if first is None:
                raise ValueError(f"PinPoint row {raw_qid} has no reference image signature")
            ref_ids = [first]
            # The release stores the string "None" (not null) when there is no second
            # reference; treating it as an ID would make every query multi-image.
            second = _signature(row.get("query_image_signature2"))
            if second is not None:
                ref_ids.append(second)
            ref_paths = [self._id_to_path.get(r, self._resolve_path(r)) for r in ref_ids]
            # Official evaluate.py groups paraphrases by the reference image pair.
            base_qid = "|".join(ref_ids)

            self.queries.append(
                CIRQuery(
                    query_id=qid,
                    reference_ids=ref_ids,
                    reference_paths=ref_paths,
                    modification_text=str(row.get("instruction") or ""),
                    base_query_id=base_qid,
                    domain=row.get("category") or row.get("domain"),
                )
            )
            pos = {str(x) for x in (row.get("positive_candidates") or [])}
            if pos:
                self.qrels[qid] = RelevanceJudgment(
                    query_id=qid,
                    positive_ids=pos,
                    hard_negative_ids={str(x) for x in (row.get("negative_candidates") or [])},
                    base_query_id=base_qid,
                )
        if any(v > 1 for v in seen.values()):
            print(
                f"[PinPoint] {sum(v - 1 for v in seen.values())} rows share a query_id "
                f"(paraphrases); suffixed '_p<n>'. Check the Codabench query-id format."
            )

    def _load_separate_qrels(self) -> None:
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
