"""Research inference for new CIRR-style images. No submission export."""
from contextlib import contextmanager
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from run import HERE, argparse, asset, direct, fusion, retrieve, skills

ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


@contextmanager
def adapter(module, path, revision):
    import torch
    import torch.nn.functional as F

    state = torch.load(path, weights_only=True, map_location="cpu")
    weights = state["weights"]
    is_r5 = path.name == "r5.pt"
    start = 12 if is_r5 else 0
    if (state["revision"], state["rank"], state["alpha"]) != (revision, 8, 16):
        raise ValueError("Adapter revision or scale mismatch")
    if len(weights) != (28-start)*8:
        raise ValueError("Unexpected QKVO tensors")
    handles = []
    try:
        for i in range(start, 28):
            for part in ("q_proj", "k_proj", "v_proj", "o_proj"):
                layer = getattr(module.language_model.layers[i].self_attn, part)
                key = f"layer_{i}_{part}"
                a, b = [weights[f"{key}.{k}.weight"].to(layer.weight.device) for k in ("a", "b")]

                def delta(mod, args, output, a=a, b=b):
                    return output + (2 * F.linear(F.linear(args[0].float(), a), b)).to(output.dtype)

                handles.append(layer.register_forward_hook(delta))
        yield
    finally:
        for handle in handles:
            handle.remove()


rules=[
('absence',r'no|not|without|remove\w*|instead|replace\w*|gone|disappear\w*|missing','Check what must disappear or be replaced and reject a retained prohibited feature.'),
('number',r'zero|one|two|three|four|five|six|seven|eight|nine|ten|more|fewer|less|single|only|\d+','Check the requested count and whether it must increase or decrease.'),
('location',r'left|right|behind|front|between|above|below|under|beside|facing|next to|toward\w*','Check direction and spatial relations from the correct viewpoint.'),
('attribute',r'red|blue|yellow|black|white|green|brown|pink|orange|purple|grey|gray|color\w*|larger|smaller','Verify that each color, size and attribute belongs to the requested object.'),
('action',r'sit\w*|stand\w*|run\w*|walk\w*|jump\w*|lying|lie|hold\w*|play\w*|look\w*|wear\w*|rid\w*','Check posture, action and interactions between the correct objects.'),
('preserve',r'same|keep\w*|remain\w*|still','Check that details requested to stay the same are preserved.')]
task='Does the candidate show the requested final scene after applying the change to the reference? '


def skill_prompt(text):
    matches = [msg for _, pat, msg in rules if re.search(r"\b(?:"+pat+r")\b", text, re.I)]
    return task + " ".join(matches or ["Check the main subject and the requested final state."])


def main():
    from src.pipeline.cir_pipeline import AutonomousCIRPipeline

    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["a9", "direct", "fusion"])
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--bge", type=Path)
    cli.add_argument("--artifacts", type=Path, default=Path("artifacts/huy18"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    spec = json.loads(args.manifest.read_text(encoding="utf8"))
    ids = list(spec["gallery"])
    ix = {k: i for i, k in enumerate(ids)}
    paths = [str((args.manifest.parent / p).resolve(strict=True)) for p in spec["gallery"].values()]
    if len(ids) < 51 or len(set(paths)) != len(ids):
        raise ValueError("Need at least 51 distinct gallery images including references")
    bge = {}
    if args.mode == "fusion":
        if not args.bge:
            cli.error("fusion requires --bge image_text.jsonl")
        for row in map(json.loads, args.bge.read_text(encoding="utf8").splitlines()):
            bge[str(row["query_id"])] = row
    cfg = yaml.safe_load((ROOT/"configs/shared_qwen_huy_phuc.yaml").read_text(encoding="utf8"))
    cfg["retriever"]["dtype"] = cfg["reranker"]["dtype"] = "float16"
    pipe = AutonomousCIRPipeline(cfg, allow_local_fallback=False, load_reranker=args.mode != "a9")
    enc = pipe.backbone
    gallery = enc.encode_images(paths, batch_size=8)
    queries = spec["queries"]
    inputs = [([paths[ix[q["reference"]]]], q["caption"]) for q in queries]
    vectors = {}
    for ep in (2, 4):
        with adapter(enc.torch_module, asset(args.artifacts, f"a9_e{ep}.pt"), cfg["retriever"]["revision"]):
            vectors[ep] = enc.encode_queries(inputs, batch_size=8)
    if args.mode == "fusion":
        vectors[0] = enc.encode_queries(inputs, batch_size=8)
    with args.output.open("x", encoding="utf8") as output:
        for i, query in enumerate(queries):
            key = str(query["pairid"])
            ref = ix[query["reference"]]
            refs, text = inputs[i]

            def top(epoch):
                sim = gallery @ vectors[epoch][i]
                sim[ref] = -np.inf
                return np.argsort(-sim, kind="stable")[None, :min(100, len(ids)-1)]

            e4 = top(4)
            pool, ret = retrieve(e4, top(2), len(ids))
            ranked = pool
            if args.mode != "a9":
                normalized = pipe.normalizer.normalize(text)
                rr = pipe.reranker

                def score(candidates, instruction=None):
                    result = rr.score_candidates(refs, normalized.canonical_text,
                                                 [paths[j] for j in candidates[0]], instruction=instruction)
                    return np.asarray(result, dtype=float)[None, :]

                full = args.mode == "fusion"
                if full:
                    hol, p0 = score(pool), score(e4[:, :5])
                with adapter(rr._base_model, asset(args.artifacts, "r5.pt"), cfg["reranker"]["revision"]):
                    pred = score(e4[:, :5] if full else pool)
                if not full:
                    ranked = direct(pool, ret, pred)
                else:
                    rec = bge[key]
                    bid = np.array([[ix[j] for j in rec["image_ids"][:100]]])
                    cos = np.array([rec["cosine_scores"][:100]], dtype=float)
                    if bid.shape != cos.shape or cos.size < 2 or np.any(np.diff(cos)>1e-6):
                        raise ValueError("Expected sorted BGE scores")
                    ranked, val = fusion(pool, ret, e4, top(0), hol, (gallery[pool] @ gallery[ref]) > .965,
                                         np.array([normalized.is_swap_or_remove]), bid, cos, p0, pred, len(ids))
                    prob = score(ranked[:, :10], skill_prompt(normalized.canonical_text)).clip(1e-7, 1-1e-7)
                    ranked = skills(ranked, val, np.log(prob/(1-prob)))
            print(json.dumps({"query_id": key, "image_ids": [ids[j] for j in ranked[0]]}), file=output, flush=True)


if __name__ == "__main__":
    main()
