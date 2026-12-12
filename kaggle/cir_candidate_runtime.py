"""Load locked CIRR pairs and record Source-ID judgments."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from json import JSONDecodeError
from pathlib import Path

from cir_candidate_generation import Completion, TransformersGenerator
from cir_candidate_sources import SOURCE_PROMPT, inspect_sourced_main
from cir_labels_core import canonical, digest, file_hash, read_json


WORK = Path("/kaggle/working/cirr_candidate_judge")


FLAGS = {"train_eligible": False, "valid_for_submission": False}


def load_pairs(config: dict, root: Path) -> tuple[list[dict], dict]:
    from src.data.schemas import DatasetSplitGuard

    DatasetSplitGuard.assert_trainable("CIRR", root)
    if any(file_hash(root / path) != sha for path, sha in config["source_hashes"].items()):
        raise ValueError("Mounted CIRR train metadata differs from the locked sample")
    ids = read_json(root / "image_splits/split.rc2.train.json")
    DatasetSplitGuard.assert_no_eval_overlap("CIRR", ids)
    annotations = {f'cirr:train:{row["pairid"]}': row
                   for row in read_json(root / "captions/cap.rc2.train.json")}
    cohort = config["cohort"]
    count = config.get("cohort_size", 80)
    if (len(cohort) != count or len({case["base_query_id"] for case in cohort}) != count
            or len({case["img_set_id"] for case in cohort}) != count):
        raise ValueError(f"Expected {count} CIRR queries in different official img_sets")
    pairs = []
    for case in cohort:
        qid = case["base_query_id"]
        annotation = annotations[qid]
        if (annotation["reference"], annotation["caption"], annotation["target_hard"], annotation["img_set"]["id"]) != (
            case["reference_id"], case["modification"], case["anchor_id"], case["img_set_id"]
        ):
            raise ValueError(f"CIRR query identity mismatch: {qid}")
        items = case["candidates"]
        images = {item["image_id"] for item in items}
        if (len(items) != 8 or len(images) != 8 or case["reference_id"] in images
                or not images <= ids.keys()):
            raise ValueError(f"Invalid shortlist: {qid}")
        for item in items:
            if (item["base_query_id"] != qid or item["split"] != "train" or item["source"] != "cirr"
                    or item["is_official_anchor"] != (item["image_id"] == case["anchor_id"])):
                raise ValueError(f"Shortlist provenance mismatch: {qid}")
            pairs.append(pair_record(case, item["image_id"], item, "shortlist"))
    selected_ids = {row[key] for row in pairs for key in ("reference_id", "candidate_id")}
    return pairs, train_assets(root, {image_id: ids[image_id] for image_id in selected_ids})


def train_assets(root: Path, paths: dict[str, str]) -> dict[str, Path]:
    train_dirs = [(root / "train").resolve()]
    if root.name == "cirr":
        # Kaggle also supplies metadata under CIRR/cirr with images in CIRR/train.
        train_dirs.append((root.parent / "train").resolve())
    assets = {}
    for image_id, path in paths.items():
        relative = Path(path)
        if (relative.is_absolute() or relative.drive or ".." in relative.parts
                or len(relative.parts) < 2 or relative.parts[0] != "train"):
            raise ValueError(f"Invalid train image path in the verified split: {relative}")
        for directory in train_dirs:
            candidate = directory.joinpath(*relative.parts[1:]).resolve()
            if not candidate.is_relative_to(directory):
                raise ValueError(f"Train image resolves outside the train directory: {relative}")
            if candidate.is_file():
                assets[image_id] = candidate
                break
        else:
            raise FileNotFoundError(f"Locked CIRR train image is missing: {image_id} ({relative})")
    return assets


def pair_record(case: dict, image_id: str, item: dict, origin: str) -> dict:
    return {
        "pair_id": digest([case["base_query_id"], image_id])[:24], "query_id": case["base_query_id"],
        "reference_id": case["reference_id"], "candidate_id": image_id, "img_set_id": case["img_set_id"],
        "modification": case["modification"], "is_official_anchor": image_id == case["anchor_id"],
        "selection": {"origin": origin, **{key: item[key] for key in (
            "selection_branch", "selection_slot", "rerank_rank", "rerank_score", "s1_rank", "s1_score"
        ) if key in item}},
    }


def open_image(path: Path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resize_image(image, image_edge: int):
    from PIL import Image

    image.thumbnail((image_edge,) * 2, Image.Resampling.LANCZOS)
    return image


def image_messages(pictures: list, request: tuple[str, dict], crops: list) -> list[dict]:
    content = []
    full = list(zip(("Reference full image", "Candidate full image"), pictures, strict=True))
    for title, image in [*full, *crops]:
        content.extend([{"type": "text", "text": title}, {"type": "image", "image": image}])
    prompt, payload = request
    content.append({"type": "text", "text": prompt + "\n" + canonical(payload)})
    return [{"role": "user", "content": content}]


@dataclass(slots=True)
class VisionCall:
    pair: dict
    variant: str



def call_record(key: str, call: VisionCall, request: tuple[str, dict], output: Completion,
                max_tokens: int, sources: list[dict]) -> dict:
    pair, raw = call.pair, output.text
    try:
        error = error_kind = None
        result, issues = inspect_sourced_main(raw, pair["modification"], sources)
        if issues:
            error_kind = "contract"
            error = ", ".join(f"{issue['path']}: {issue['code']}" for issue in issues)
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        result, error = None, f"{type(exc).__name__}: {exc}"
        error_kind = "json_syntax" if isinstance(exc, JSONDecodeError) else "contract"
        field_name = "response" if not isinstance(exc, KeyError) else str(exc.args[0])
        issues = [{"path": field_name, "field": field_name, "code": error_kind}]
    record = {"call_id": key, "pair_id": pair["pair_id"], "variant": call.variant, "request": request[1],
              "focus": None, "raw": raw, "result": result, "error": error, "error_kind": error_kind,
              "validation_errors": issues,
              "crops": [], "generated_tokens": output.generated_tokens,
              "prompt_tokens": output.prompt_tokens, "max_tokens": max_tokens, "finish_reason": output.finish_reason,
              "cached_prompt_tokens": output.cached_prompt_tokens}
    if output.batch_size is None:
        record["request_elapsed_seconds"] = output.elapsed_seconds
    else:
        record.update(batch_size=output.batch_size, batch_elapsed_seconds=output.elapsed_seconds,
                      elapsed_seconds_amortized=output.elapsed_seconds / output.batch_size)
    return record


class JudgeCalls:
    def __init__(self, generator: TransformersGenerator, assets: dict, config: dict, root: Path):
        self.generator = generator
        self.config = config
        self.root = root

        # The input snapshot and resize are fixed for this run. Reuse CPU decode/resize across image roles.
        @lru_cache(maxsize=config["image_cache_size"])
        def resized(image_id: str):
            return resize_image(open_image(assets[image_id]), config["image_edge"])

        self.resized = resized

    def request(self, call: VisionCall) -> tuple[str, dict]:
        sources = self.config["judge_sources"][call.pair["query_id"]]
        visible = {"source_id", "quote", "required", "reference_group", "reference_subject"}
        payload = {
            "modification": call.pair["modification"],
            "source_options": [{key: value for key, value in item.items() if key in visible} for item in sources],
        }
        return SOURCE_PROMPT, payload

    def key(self, call: VisionCall, request: tuple[str, dict]) -> str:
        return digest([call.pair["pair_id"], call.variant, request, None])



def rank_pairs(records: list[dict]) -> list[dict]:
    positives, negatives = {}, {}
    for row in records:
        if row["manual_review"] or row["anchor_conflict"]:
            continue
        label = row["proposed_label"]
        if label == "positive":
            positives.setdefault(row["query_id"], []).append(row)
        elif label in {"negative", "hard_negative"} and not row["exclude_from_negative"]:
            negatives.setdefault(row["query_id"], []).append(row)
    return [{"query_id": query, "positive_pair_id": pos["pair_id"], "negative_pair_id": neg["pair_id"],
             "positive_image_id": pos["candidate_id"], "negative_image_id": neg["candidate_id"],
             "negative_label": neg["proposed_label"], **FLAGS}
            for query, matches in positives.items() for pos in matches for neg in negatives.get(query, [])]


def audited_model(name: str, model, role: str) -> dict:
    from src.models.param_auditor import ParameterBudgetExceededError, PipelineComplianceAuditor

    count = sum(parameter.numel() for parameter in model.parameters())
    auditor = PipelineComplianceAuditor()
    try:
        auditor.register_component(role, model_name=name, license_name="Apache-2.0", torch_module=model,
                                   declared_params=count, dtype=str(next(model.parameters()).dtype))
    except ParameterBudgetExceededError:
        if role != "offline_candidate_judge":
            raise
    return auditor.to_dict()
