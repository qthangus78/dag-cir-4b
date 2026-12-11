"""Strictly read-only dataset registry and loaders for CIRR, PinPoint, Demo, and custom datasets."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
VIZ_ROOT = Path(__file__).resolve().parent
CUSTOM_REGISTRY_PATH = VIZ_ROOT / "custom_registry.json"

NEGATION_RE = re.compile(
    r"\b(no|not|without|remove|removed|removing|never|none|neither|nor|lack|lacking|except|minus|instead of)\b",
    re.IGNORECASE,
)
QUESTION_RE = re.compile(
    r"(\?$|^(can|could|would|will|do|does|did|is|are|was|were|what|which|where|who|how|find|show)\b)",
    re.IGNORECASE,
)


def normalize_query_id(raw_id: str | int) -> str:
    text = str(raw_id).strip()
    if text.startswith("cirr:") and ":q:" in text:
        text = text.split(":q:", 1)[1]
    if text.startswith("query_"):
        text = text[len("query_"):]
    if text.isdigit() and len(text) <= 5 and len(text) >= 4:
        # Keep 5-digit zero-padded form only when needed; caller may match both.
        return text
    return text


def pinpoint_key(raw_id: str | int) -> str:
    text = normalize_query_id(raw_id)
    if text.isdigit():
        return text.zfill(5)
    return text


def normalize_image_id(raw_id: str) -> str:
    text = str(raw_id).strip()
    if text.startswith("cirr:img:"):
        return text[len("cirr:img:"):]
    return text


def pinpoint_cdn_url(sig: str) -> str:
    s = sig.strip()
    if len(s) < 6:
        return ""
    return f"https://i.pinimg.com/736x/{s[0:2]}/{s[2:4]}/{s[4:6]}/{s}.jpg"


def _is_null_str(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip().lower()
    return s in ("", "none", "null", "nan", "nat")


def _detect_negation(text: str) -> bool:
    return bool(NEGATION_RE.search(text or ""))


def _detect_question(text: str) -> bool:
    return bool(QUESTION_RE.search((text or "").strip()))


def _length_bucket(token_count: int) -> str:
    if token_count <= 5:
        return "short"
    if token_count <= 12:
        return "medium"
    return "long"


@dataclass(slots=True)
class VizQuery:
    query_id: str
    alt_ids: tuple[str, ...]
    reference_ids: list[str]
    modification_text: str
    base_query_id: str
    positive_ids: set[str] = field(default_factory=set)
    hard_negative_ids: set[str] = field(default_factory=set)
    soft_positives: dict[str, float] = field(default_factory=dict)
    group_members: list[str] = field(default_factory=list)
    query_category: str = ""
    l1_interest: str = ""
    skin_tone_bucket: str = ""
    is_question: bool = False
    is_imperative: bool = False
    is_multi_image: bool = False
    token_count: int = 0
    length_category: str = "medium"
    has_negation: bool = False

    @property
    def modality_mode(self) -> str:
        return "Multi-Image (2+)" if self.is_multi_image else "Single-Image (1)"

    @property
    def syntax_style(self) -> str:
        if self.is_question:
            return "Question"
        if self.is_imperative:
            return "Imperative"
        return "Phrase / Descriptive"

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "reference_ids": self.reference_ids,
            "instruction": self.modification_text,
            "base_query_id": self.base_query_id,
            "query_category": self.query_category,
            "l1_interest": self.l1_interest,
            "skin_tone_bucket": self.skin_tone_bucket,
            "is_question": self.is_question,
            "is_imperative": self.is_imperative,
            "is_multi_image": self.is_multi_image,
            "modality_mode": self.modality_mode,
            "syntax_style": self.syntax_style,
            "token_count": self.token_count,
            "length_category": self.length_category,
            "has_negation": self.has_negation,
            "n_pos": len(self.positive_ids),
            "n_neg": len(self.hard_negative_ids),
            "n_soft": len(self.soft_positives),
        }


@dataclass(slots=True)
class LoadedDataset:
    dataset_id: str
    label: str
    kind: str  # "pinpoint" | "cirr" | "unified"
    split: str
    root_dir: Path
    description: str
    eval_only: bool
    corpus_ids: list[str]
    image_paths: dict[str, Path]
    image_urls: dict[str, str]
    queries: list[VizQuery]
    query_by_id: dict[str, VizQuery]
    alias_to_qid: dict[str, str]
    paraphrase_clusters: dict[str, list[str]]
    facets: dict[str, list[dict[str, Any]]]

    def resolve_query_id(self, raw_id: str | int) -> str | None:
        s = str(raw_id).strip()
        if s in self.query_by_id:
            return s
        if s in self.alias_to_qid:
            return self.alias_to_qid[s]
        norm = normalize_query_id(s)
        if norm in self.query_by_id:
            return norm
        if norm in self.alias_to_qid:
            return self.alias_to_qid[norm]
        pk = pinpoint_key(s)
        if pk in self.alias_to_qid:
            return self.alias_to_qid[pk]
        return None


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    dataset_id: str
    label: str
    kind: str
    split: str
    root_dir: Path
    description: str
    eval_only: bool = False


def read_custom_registry() -> dict[str, Any]:
    if not CUSTOM_REGISTRY_PATH.is_file():
        return {"datasets": [], "runs": []}
    try:
        data = json.loads(CUSTOM_REGISTRY_PATH.read_text(encoding="utf-8"))
        return {
            "datasets": list(data.get("datasets", [])),
            "runs": list(data.get("runs", [])),
        }
    except (OSError, ValueError):
        return {"datasets": [], "runs": []}


def write_custom_registry(registry: dict[str, Any]) -> None:
    CUSTOM_REGISTRY_PATH.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def discover_datasets() -> dict[str, DatasetInfo]:
    specs: dict[str, DatasetInfo] = {}
    cirr_root = REPO_ROOT / "data" / "CIRR"
    if (cirr_root / "captions").is_dir():
        for split, desc in [
            ("val", "CIRR Validation (4,181 queries, 2,297 NLVR2 images, 1 target_hard + img_set hard negatives). Also matches Codabench public test."),
            ("test1", "CIRR Test1 (4,148 queries, 2,315 images; hidden labels held by evaluation server)."),
            ("train", "CIRR Train (28,225 queries, 16,939 images; browse training triplets & img_set groups)."),
        ]:
            if (cirr_root / "captions" / f"cap.rc2.{split}.json").is_file():
                specs[f"cirr-{split}"] = DatasetInfo(
                    dataset_id=f"cirr-{split}",
                    label=f"CIRR · {split.upper()}",
                    kind="cirr",
                    split=split,
                    root_dir=cirr_root,
                    description=desc,
                    eval_only=False,
                )

    pp_root = REPO_ROOT / "data" / "pinpoint-dataset"
    if (pp_root / "pinpoint_licensed.parquet").is_file():
        specs["pinpoint"] = DatasetInfo(
            dataset_id="pinpoint",
            label="PinPoint · Private Test Benchmark",
            kind="pinpoint",
            split="eval",
            root_dir=pp_root,
            description="PinPoint (CVPR 2026): 7,635 queries (6 paraphrases/base), 109,599 images, avg 9.1 positives & 32.8 explicit negatives, 23 categories, Monk Skin Tones. READ-ONLY visualization (DR-02).",
            eval_only=True,
        )

    demo_root = REPO_ROOT / "data" / "demo_benchmark"
    if (demo_root / "corpus.json").is_file():
        specs["demo"] = DatasetInfo(
            dataset_id="demo",
            label="Demo · Synthetic Benchmark",
            kind="unified",
            split="val",
            root_dir=demo_root,
            description="Synthetic multi-image, negation & paraphrase smoke benchmark (22 images, 4 queries).",
            eval_only=False,
        )

    for entry in read_custom_registry().get("datasets", []):
        did = str(entry.get("id", "")).strip()
        root = Path(entry.get("root_dir", ""))
        if not root.is_absolute():
            root = (REPO_ROOT / root).resolve()
        if did and root.exists():
            specs[did] = DatasetInfo(
                dataset_id=did,
                label=str(entry.get("label") or did),
                kind=str(entry.get("kind") or "unified"),
                split=str(entry.get("split") or "val"),
                root_dir=root,
                description=str(entry.get("description") or "Custom registered dataset."),
                eval_only=bool(entry.get("eval_only", False)),
            )
    return specs


def _build_facets(queries: list[VizQuery]) -> dict[str, list[dict[str, Any]]]:
    fields = [
        "query_category",
        "l1_interest",
        "skin_tone_bucket",
        "modality_mode",
        "syntax_style",
        "length_category",
        "has_negation",
    ]
    facets: dict[str, list[dict[str, Any]]] = {}
    for fk in fields:
        counts: Counter[str] = Counter()
        for q in queries:
            val = getattr(q, fk)
            if val is None or val == "":
                continue
            label = "Yes" if val is True else ("No" if val is False else str(val))
            counts[label] += 1
        facets[fk] = [{"value": k, "count": v} for k, v in counts.most_common()]
    return facets


def _load_cirr(info: DatasetInfo) -> LoadedDataset:
    split_file = info.root_dir / "image_splits" / f"split.rc2.{info.split}.json"
    cap_file = info.root_dir / "captions" / f"cap.rc2.{info.split}.json"
    split_map: dict[str, str] = json.loads(split_file.read_text(encoding="utf-8"))

    corpus_ids: list[str] = []
    image_paths: dict[str, Path] = {}
    for img_id, rel_path in split_map.items():
        sid = str(img_id)
        corpus_ids.append(sid)
        image_paths[sid] = (info.root_dir / rel_path.lstrip("./")).resolve()

    annotations = json.loads(cap_file.read_text(encoding="utf-8"))
    queries: list[VizQuery] = []
    query_by_id: dict[str, VizQuery] = {}
    alias_to_qid: dict[str, str] = {}
    paraphrase_clusters: dict[str, list[str]] = defaultdict(list)

    for item in annotations:
        qid = str(item["pairid"])
        ref_id = str(item["reference"])
        caption = str(item["caption"])
        img_set = item.get("img_set", {}) or {}
        members = [str(m) for m in img_set.get("members", [])]
        group_id = str(img_set.get("id", ref_id))

        positives: set[str] = set()
        hard_negs: set[str] = set()
        soft_pos: dict[str, float] = {}
        if "target_hard" in item:
            target_hard = str(item["target_hard"])
            positives.add(target_hard)
            for soft_id, score in (item.get("target_soft") or {}).items():
                fscore = float(score)
                if fscore >= 0.5 and str(soft_id) != target_hard:
                    soft_pos[str(soft_id)] = fscore
            hard_negs = {
                m for m in members
                if m != target_hard and m not in soft_pos and m != ref_id
            }

        tokens = caption.split()
        is_q = _detect_question(caption)
        vq = VizQuery(
            query_id=qid,
            alt_ids=(f"cirr:{info.split}:q:{qid}",),
            reference_ids=[ref_id],
            modification_text=caption,
            base_query_id=f"set:{group_id}",
            positive_ids=positives,
            hard_negative_ids=hard_negs,
            soft_positives=soft_pos,
            group_members=members,
            query_category="CIRR Natural Scene",
            l1_interest="NLVR2",
            skin_tone_bucket="",
            is_question=is_q,
            is_imperative=not is_q,
            is_multi_image=False,
            token_count=len(tokens),
            length_category=_length_bucket(len(tokens)),
            has_negation=_detect_negation(caption),
        )
        queries.append(vq)
        query_by_id[qid] = vq
        for alt in vq.alt_ids:
            alias_to_qid[alt] = qid
        paraphrase_clusters[vq.base_query_id].append(qid)

    return LoadedDataset(
        dataset_id=info.dataset_id,
        label=info.label,
        kind="cirr",
        split=info.split,
        root_dir=info.root_dir,
        description=info.description,
        eval_only=info.eval_only,
        corpus_ids=corpus_ids,
        image_paths=image_paths,
        image_urls={},
        queries=queries,
        query_by_id=query_by_id,
        alias_to_qid=alias_to_qid,
        paraphrase_clusters=dict(paraphrase_clusters),
        facets=_build_facets(queries),
    )


def _load_pinpoint(info: DatasetInfo) -> LoadedDataset:
    import pyarrow.parquet as pq

    index_file = info.root_dir / "index_signatures.txt"
    parquet_file = info.root_dir / "pinpoint_licensed.parquet"

    corpus_ids: list[str] = []
    image_paths: dict[str, Path] = {}
    image_urls: dict[str, str] = {}
    images_dir = info.root_dir / "images"

    if index_file.is_file():
        for line in index_file.read_text(encoding="utf-8").splitlines():
            sig = line.strip()
            if not sig:
                continue
            corpus_ids.append(sig)
            image_paths[sig] = images_dir / f"{sig}.jpg"
            image_urls[sig] = pinpoint_cdn_url(sig)

    rows = pq.read_table(parquet_file).to_pylist()
    queries: list[VizQuery] = []
    query_by_id: dict[str, VizQuery] = {}
    alias_to_qid: dict[str, str] = {}
    paraphrase_clusters: dict[str, list[str]] = defaultdict(list)
    seen_qids: dict[str, int] = {}

    for row in rows:
        raw_qid = str(row["query_id"])
        cnt = seen_qids.get(raw_qid, 0)
        seen_qids[raw_qid] = cnt + 1
        qid = raw_qid if cnt == 0 else f"{raw_qid}_p{cnt}"

        sig1 = str(row["query_image_signature"])
        sig2 = row.get("query_image_signature2")
        ref_ids = [sig1]
        if not _is_null_str(sig2):
            ref_ids.append(str(sig2).strip())

        for r in ref_ids:
            if r not in image_paths:
                image_paths[r] = images_dir / f"{r}.jpg"
                image_urls[r] = pinpoint_cdn_url(r)

        instruction = str(row.get("instruction") or "")
        pos = {str(x) for x in (row.get("positive_candidates") or []) if not _is_null_str(x)}
        neg = {str(x) for x in (row.get("negative_candidates") or []) if not _is_null_str(x)}
        base_qid = "|".join(ref_ids)

        tok = int(row.get("token_count") or len(instruction.split()))
        len_cat = str(row.get("length_category") or _length_bucket(tok))
        is_q = bool(row.get("is_question", False))
        is_imp = bool(row.get("is_imperative", False))
        cat = str(row.get("query_category") or "Uncategorized")
        l1 = str(row.get("l1_interest") or "Unknown")
        skin = str(row.get("skin_tone_bucket") or "UNKNOWN")

        norm_num = pinpoint_key(raw_qid)
        alts = (norm_num, raw_qid, str(int(norm_num)) if norm_num.isdigit() else raw_qid)
        vq = VizQuery(
            query_id=qid,
            alt_ids=alts,
            reference_ids=ref_ids,
            modification_text=instruction,
            base_query_id=base_qid,
            positive_ids=pos,
            hard_negative_ids=neg,
            soft_positives={},
            group_members=[],
            query_category=cat,
            l1_interest=l1,
            skin_tone_bucket=skin,
            is_question=is_q,
            is_imperative=is_imp,
            is_multi_image=len(ref_ids) > 1,
            token_count=tok,
            length_category=len_cat,
            has_negation=_detect_negation(instruction),
        )
        queries.append(vq)
        query_by_id[qid] = vq
        for alt in alts:
            if alt not in alias_to_qid:
                alias_to_qid[alt] = qid
        paraphrase_clusters[base_qid].append(qid)

    return LoadedDataset(
        dataset_id=info.dataset_id,
        label=info.label,
        kind="pinpoint",
        split=info.split,
        root_dir=info.root_dir,
        description=info.description,
        eval_only=True,
        corpus_ids=corpus_ids,
        image_paths=image_paths,
        image_urls=image_urls,
        queries=queries,
        query_by_id=query_by_id,
        alias_to_qid=alias_to_qid,
        paraphrase_clusters=dict(paraphrase_clusters),
        facets=_build_facets(queries),
    )


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict):
        return list(data.values())
    return list(data)


def _load_unified(info: DatasetInfo) -> LoadedDataset:
    corpus_file = next(
        (info.root_dir / name for name in (f"corpus_{info.split}.json", "corpus.json", "corpus.jsonl") if (info.root_dir / name).is_file()),
        None,
    )
    queries_file = next(
        (info.root_dir / name for name in (f"queries_{info.split}.json", "queries.json", "queries.jsonl") if (info.root_dir / name).is_file()),
        None,
    )
    if corpus_file is None or queries_file is None:
        raise FileNotFoundError(f"Missing corpus/queries JSON under {info.root_dir}")

    corpus_ids: list[str] = []
    image_paths: dict[str, Path] = {}
    for row in _read_json_or_jsonl(corpus_file):
        img_id = str(row.get("image_id") or row.get("id"))
        rel = str(row.get("image_path") or row.get("path") or img_id)
        p = Path(rel)
        if not p.is_absolute():
            p = (info.root_dir / rel.lstrip("./")).resolve()
        corpus_ids.append(img_id)
        image_paths[img_id] = p

    queries: list[VizQuery] = []
    query_by_id: dict[str, VizQuery] = {}
    alias_to_qid: dict[str, str] = {}
    paraphrase_clusters: dict[str, list[str]] = defaultdict(list)

    for row in _read_json_or_jsonl(queries_file):
        qid = str(row.get("query_id") or row.get("id"))
        raw_refs = row.get("reference_ids") or row.get("reference_images") or ([row["reference_id"]] if "reference_id" in row else [])
        ref_ids = [str(r) for r in raw_refs]
        text = str(row.get("modification_text") or row.get("query_text") or row.get("instruction") or "")
        base_qid = str(row.get("base_query_id") or "|".join(ref_ids) or qid)
        pos = {str(x) for x in (row.get("positive_ids") or row.get("positives") or [])}
        neg = {str(x) for x in (row.get("hard_negative_ids") or row.get("negatives") or [])}
        tokens = text.split()
        is_q = _detect_question(text)

        vq = VizQuery(
            query_id=qid,
            alt_ids=(normalize_query_id(qid),),
            reference_ids=ref_ids,
            modification_text=text,
            base_query_id=base_qid,
            positive_ids=pos,
            hard_negative_ids=neg,
            query_category=str(row.get("domain") or row.get("query_category") or "General"),
            l1_interest=str(row.get("l1_interest") or ""),
            skin_tone_bucket=str(row.get("skin_tone_bucket") or ""),
            is_question=is_q,
            is_imperative=not is_q,
            is_multi_image=len(ref_ids) > 1,
            token_count=len(tokens),
            length_category=_length_bucket(len(tokens)),
            has_negation=_detect_negation(text),
        )
        queries.append(vq)
        query_by_id[qid] = vq
        for alt in vq.alt_ids:
            if alt not in alias_to_qid:
                alias_to_qid[alt] = qid
        paraphrase_clusters[base_qid].append(qid)

    return LoadedDataset(
        dataset_id=info.dataset_id,
        label=info.label,
        kind="unified",
        split=info.split,
        root_dir=info.root_dir,
        description=info.description,
        eval_only=info.eval_only,
        corpus_ids=corpus_ids,
        image_paths=image_paths,
        image_urls={},
        queries=queries,
        query_by_id=query_by_id,
        alias_to_qid=alias_to_qid,
        paraphrase_clusters=dict(paraphrase_clusters),
        facets=_build_facets(queries),
    )


@lru_cache(maxsize=6)
def get_dataset(dataset_id: str) -> LoadedDataset:
    specs = discover_datasets()
    if dataset_id not in specs:
        raise KeyError(f"Unknown dataset '{dataset_id}'. Available: {sorted(specs)}")
    info = specs[dataset_id]
    if info.kind == "pinpoint":
        return _load_pinpoint(info)
    if info.kind == "cirr":
        return _load_cirr(info)
    return _load_unified(info)


def clear_dataset_cache() -> None:
    get_dataset.cache_clear()
