"""Convert verified external pairs to the existing Qwen32B direct judge request type."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cir_candidate_generation import GenerationRequest
from cir_candidate_top8 import DIRECT, DIRECT_EXAMPLES, DIRECT_TOKENS
from cir_labels_core import canonical


def direct_request(pair: dict, load_image: Callable[[str], Any]) -> GenerationRequest:
    refs = pair["reference_ids"]
    if not refs or pair["train_eligible"] is not False or pair["valid_for_submission"] is not False:
        raise ValueError("Expected an offline review pair")
    ids = [*refs, pair["candidate_id"]]
    prompt = DIRECT
    if len(refs) > 1:
        prompt = DIRECT.replace(
            "image 2 satisfies the original modification of reference image 1.",
            f"image {len(ids)} satisfies the requested change using all {len(refs)} reference images.",
        ).replace("Compare both images", "Match Product N to reference N. Compare the images")
        prompt = prompt.replace("image 2 violates", f"image {len(ids)} violates")
    content = []
    for n, iid in enumerate(ids, 1):
        label = "Candidate" if n == len(ids) else f"Reference {n}"
        content.extend([{"type": "text", "text": f"{label} full image"}, {"type": "image", "image": load_image(iid)}])
    payload = canonical({"modification": pair["modification"]})
    content.append({"type": "text", "text": f"{prompt}\n\n{DIRECT_EXAMPLES}\n{payload}"})
    return GenerationRequest(pair["pair_id"], [{"role": "user", "content": content}], ids, DIRECT_TOKENS, ("A", "B"))
