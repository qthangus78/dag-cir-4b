"""CIRR Dataset Loader (Train + Dev/Val + Public Test).

Supports both:
1. Official CIRR directory structure (`captions/cap.rc2.{split}.json` and
   `image_splits/split.rc2.{split}.json`), including `img_set.members` hard negatives.
2. Unified JSON/JSONL competition format (`corpus.json` + `queries.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Literal

from src.data.schemas import (
    CIRQuery,
    CorpusItem,
    DatasetSplitGuard,
    RelevanceJudgment,
)

CIRRSplit = Literal["train", "val", "test1"]


class CIRRDataset:
    """Loader for CIRR train/val/test1 splits and group hard-negative triplets."""

    def __init__(
        self,
        root_dir: str | Path,
        split: CIRRSplit = "val",
        for_training: bool = False,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self._progress_callback = progress_callback
        if for_training:
            DatasetSplitGuard.assert_trainable("CIRR", self.root_dir)

        self.corpus: list[CorpusItem] = []
        self.queries: list[CIRQuery] = []
        self.qrels: dict[str, RelevanceJudgment] = {}
        # query_id -> the single annotated target (official CIRR) used for training.
        self.target_hard: dict[str, str] = {}
        self._id_to_path: dict[str, str] = {}
        self._load()
        if for_training:
            DatasetSplitGuard.assert_no_eval_overlap(
                f"CIRR/{split}", (item.image_id for item in self.corpus)
            )

    def _resolve_image_path(self, rel_path: str) -> str:
        supplied = Path(rel_path)
        if supplied.is_absolute():
            # Unified public inputs point directly at the read-only Kaggle mount.
            # Stripping '/' would incorrectly relocate POSIX paths under root_dir.
            return str(supplied.resolve())
        rel_clean = rel_path.lstrip("./")
        candidate = (self.root_dir / rel_clean).resolve()
        if candidate.exists():
            return str(candidate)
        # Official CIRR sometimes stores images under root_dir/cirr_images or root_dir/images
        for sub in ("images", "cirr_images", "dev", "train", "test1"):
            alt = (self.root_dir / sub / Path(rel_clean).name).resolve()
            if alt.exists():
                return str(alt)
        return str(candidate)

    def _load(self) -> None:
        official_cap = self.root_dir / "captions" / f"cap.rc2.{self.split}.json"
        official_split = self.root_dir / "image_splits" / f"split.rc2.{self.split}.json"

        if official_cap.exists() and official_split.exists():
            self._load_official_cirr(official_cap, official_split)
            return

        unified_corpus = self.root_dir / f"corpus_{self.split}.json"
        if not unified_corpus.exists():
            unified_corpus = self.root_dir / "corpus.json"
        unified_queries = self.root_dir / f"queries_{self.split}.json"
        if not unified_queries.exists():
            unified_queries = self.root_dir / "queries.json"

        if unified_corpus.exists() and unified_queries.exists():
            self._load_unified_json(unified_corpus, unified_queries)
            return

        raise FileNotFoundError(
            f"Could not find CIRR files under {self.root_dir}. Expected either "
            f"'captions/cap.rc2.{self.split}.json' + 'image_splits/split.rc2.{self.split}.json' "
            f"or unified 'corpus.json' + 'queries.json'."
        )

    def _load_official_cirr(self, cap_file: Path, split_file: Path) -> None:
        split_map: dict[str, str] = json.loads(split_file.read_text(encoding="utf-8"))
        for index, (img_id, rel_path) in enumerate(split_map.items(), 1):
            abs_path = self._resolve_image_path(rel_path)
            self._id_to_path[img_id] = abs_path
            self.corpus.append(CorpusItem(image_id=str(img_id), image_path=abs_path))
            if self._progress_callback and (index % 1000 == 0 or index == len(split_map)):
                self._progress_callback("corpus paths", index, len(split_map))

        annotations = json.loads(cap_file.read_text(encoding="utf-8"))
        for index, item in enumerate(annotations, 1):
            query_id = str(item["pairid"])
            ref_id = str(item["reference"])
            # dict.get(default=resolver(...)) eagerly calls the expensive resolver
            # even on a hit. On remote mounts that meant many pointless stat calls.
            ref_path = self._id_to_path.get(ref_id) or self._resolve_image_path(ref_id)
            caption = str(item["caption"])
            members = [str(m) for m in item.get("img_set", {}).get("members", [])]

            self.queries.append(
                CIRQuery(
                    query_id=query_id,
                    reference_ids=[ref_id],
                    reference_paths=[ref_path],
                    modification_text=caption,
                    group_members=members,
                )
            )

            # Ground truth is available on train and val splits
            if "target_hard" in item:
                target_hard = str(item["target_hard"])
                self.target_hard[query_id] = target_hard
                # Official CIRR protocol: only `target_hard` counts as the positive.
                # `target_soft` 0.5 entries are "possibly correct": they are neither
                # positives (keeps metrics comparable with the literature) nor
                # hard negatives (would teach the model to push away plausible targets).
                plausible = {
                    str(soft_id)
                    for soft_id, score in item.get("target_soft", {}).items()
                    if float(score) >= 0.5
                }
                hard_negs = {
                    m
                    for m in members
                    if m != target_hard and m not in plausible and m != ref_id
                }
                self.qrels[query_id] = RelevanceJudgment(
                    query_id=query_id,
                    positive_ids={target_hard},
                    hard_negative_ids=hard_negs,
                )
            if self._progress_callback and (index % 1000 == 0 or index == len(annotations)):
                self._progress_callback("query annotations", index, len(annotations))

    def _load_unified_json(self, corpus_file: Path, queries_file: Path) -> None:
        raw_corpus = json.loads(corpus_file.read_text(encoding="utf-8"))
        for entry in raw_corpus:
            img_id = str(entry["image_id"])
            abs_path = self._resolve_image_path(entry["image_path"])
            self._id_to_path[img_id] = abs_path
            self.corpus.append(
                CorpusItem(
                    image_id=img_id,
                    image_path=abs_path,
                    metadata=entry.get("metadata", {}),
                )
            )

        raw_queries = json.loads(queries_file.read_text(encoding="utf-8"))
        for entry in raw_queries:
            qid = str(entry["query_id"])
            ref_ids = [
                str(r)
                for r in entry.get(
                    "reference_ids",
                    [entry["reference_id"]] if "reference_id" in entry else [],
                )
            ]
            ref_paths = [
                self._id_to_path.get(rid) or self._resolve_image_path(rid)
                for rid in ref_ids
            ]
            if "reference_paths" in entry and not ref_paths:
                ref_paths = [
                    self._resolve_image_path(p) for p in entry["reference_paths"]
                ]

            self.queries.append(
                CIRQuery(
                    query_id=qid,
                    reference_ids=ref_ids,
                    reference_paths=ref_paths,
                    modification_text=str(entry["modification_text"]),
                    base_query_id=entry.get("base_query_id"),
                    domain=entry.get("domain"),
                    group_members=[str(m) for m in entry.get("group_members", [])],
                )
            )

            if "positive_ids" in entry:
                self.qrels[qid] = RelevanceJudgment(
                    query_id=qid,
                    positive_ids={str(p) for p in entry["positive_ids"]},
                    hard_negative_ids={
                        str(n) for n in entry.get("hard_negative_ids", [])
                    },
                    base_query_id=entry.get("base_query_id"),
                )
