"""Prepare train-only teacher candidates, then compare paired DAG students on CIRR val."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import yaml

from src.data.cirr_dataset import CIRRDataset
from src.data.group_holdout import components, file_sha, method_for
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import DatasetSplitGuard, QueryPrediction
from src.data.student_ablation import candidate_pairs, json_sha, training_partition
from src.evaluation.metrics import evaluate_predictions
from src.models.backbones import build_backbone
from src.models.dag_cir_head import build_pytorch_dag_head, blend_with_native_torch, effective_ortho_beta
from src.models.param_auditor import PipelineComplianceAuditor
from src.training.student_ablation import accept_teacher, gallery_loss, paired_summary, positive_distribution, query_scores
from benchmark_cirr_teacher import PROMPTS, digest_pairs, parse_judgment


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(backbone: Any, dataset: Any, partition: dict | None, cfg: dict) -> tuple[dict, dict]:
    allowed_images = None if partition is None else set(partition["image_ids"])
    images = [x for x in dataset.corpus if allowed_images is None or x.image_id in allowed_images]
    allowed_queries = None if partition is None else set(partition["query_ids"])
    queries = [q for q in dataset.queries if allowed_queries is None or q.query_id in allowed_queries]
    normalizer = QueryNormalizer()
    normalized = [normalizer.normalize(q.modification_text) for q in queries]
    batch = cfg["encode_batch_size"]
    started = time.perf_counter()
    image_blocks = []
    # Chunk logging keeps slow image decoding visible without changing feature semantics.
    for start in range(0, len(images), batch):
        image_blocks.append(backbone.encode_images_raw([x.image_path for x in images[start:start+batch]], batch))
        if start % (batch * 20) == 0:
            print(f"[encode {dataset.split}] {start+len(image_blocks[-1])}/{len(images)} images", flush=True)
    arrays = {"images": np.concatenate(image_blocks).astype(np.float32),
              "texts": backbone.encode_texts_raw([n.canonical_text for n in normalized], batch),
              "beta": np.asarray([effective_ortho_beta(cfg["ortho_repulsion_beta"], n.is_swap_or_remove, n.has_negation)
                                  for n in normalized], dtype=np.float32)}
    if any(not np.isfinite(v).all() for v in arrays.values()) or np.any(np.linalg.norm(arrays["images"],axis=1)==0):
        raise ValueError("Backbone produced nonfinite or zero features")
    metadata = {"image_ids": [x.image_id for x in images], "query_ids": [q.query_id for q in queries],
                "queries": [{"query_id": q.query_id, "reference_ids": q.reference_ids,
                             "positive_ids": sorted(dataset.qrels[q.query_id].positive_ids),
                             "group_members": q.group_members} for q in queries],
                "encode_seconds": time.perf_counter()-started}
    return arrays, metadata


def prepare(args: Any, cfg: dict, train: Any, val: Any, partition: dict) -> None:
    import torch
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh ablation output directory")
    if args.backbone_path is None:
        raise ValueError("Offline BGE snapshot directory is required")
    snapshot_path = args.backbone_path / "student_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if any(snapshot[k] != cfg["backbone"][field] for k, field in
           [("model", "backbone_name"), ("revision", "revision"), ("license", "backbone_license")]):
        raise ValueError("BGE snapshot identity mismatch")
    for name, sha in snapshot["files"].items():
        path = (args.backbone_path / name).resolve()
        path.relative_to(args.backbone_path.resolve())
        if file_sha(path) != sha:
            raise ValueError(f"BGE snapshot file changed: {name}")
    seed_all(cfg["mining_seed"])
    backbone = build_backbone({**cfg["backbone"], "model_path": str(args.backbone_path)}, allow_fallback=False)
    if backbone.is_fallback:
        raise ValueError("No fallback features allowed")
    auditor = PipelineComplianceAuditor()
    auditor.register_component("backbone", cfg["backbone"]["backbone_name"], "MIT", 428000000,
                               backbone.torch_module, cfg["backbone"]["dtype"])
    args.output_dir.mkdir(parents=True)
    tr, train_meta = encode(backbone, train, partition, cfg)
    va, val_meta = encode(backbone, val, None, cfg)
    np.savez(args.output_dir / "train_features.npz", **tr)
    np.savez(args.output_dir / "val_features.npz", **va)
    write_json(args.output_dir / "train_metadata.json", train_meta)
    write_json(args.output_dir / "val_metadata.json", val_meta)
    ids = train_meta["image_ids"]
    id_index = {iid: i for i, iid in enumerate(ids)}
    unit = tr["images"] / np.maximum(np.linalg.norm(tr["images"], axis=1, keepdims=True), 1e-8)
    queries = {q.query_id: q for q in train.queries}
    query_index = {qid: i for i, qid in enumerate(train_meta["query_ids"])}
    chosen = sorted(partition["query_ids"], key=lambda q: hashlib.sha256(f"{cfg['mining_seed']}:{q}".encode()).hexdigest())[:cfg["teacher_queries"]]
    specs = []
    for qid in chosen:
        q = queries[qid]
        native = tr["images"][id_index[q.reference_ids[0]]] + tr["texts"][query_index[qid]]
        native /= max(float(np.linalg.norm(native)), 1e-8)
        scores = unit @ native
        blocked = set(q.reference_ids + q.group_members) | train.qrels[qid].positive_ids
        blocked |= set(partition["soft_target_ids"].get(qid, []))
        seen_hashes = {partition["image_sha256"][iid] for iid in blocked}
        count = 0
        for row in np.argsort(-scores, kind="stable"):
            iid = ids[row]
            sha = partition["image_sha256"][iid]
            if sha in seen_hashes:
                continue
            specs.append({"query_id": qid, "candidate_id": iid})
            seen_hashes.add(sha)
            count += 1
            if count == cfg["candidates_per_query"]:
                break
        if count != cfg["candidates_per_query"]:
            raise ValueError("Not enough unjudged candidates")
    pairs = candidate_pairs(train, partition, specs)
    teacher_cfg = yaml.safe_load((ROOT / cfg["teacher_config"]).read_text(encoding="utf-8"))
    method = method_for(teacher_cfg, cfg["teacher_profile"], PROMPTS[teacher_cfg["prompt_version"]])
    manifest = {"format_version": 1, "role": "cirr_student_training_candidates", "dataset": "CIRR", "split": "train",
                "audit_manifest_sha256": cfg["audit_manifest_sha256"], "partition_sha256": json_sha(partition),
                "teacher_method": method, "teacher_config_sha256": json_sha(teacher_cfg),
                "ablation_config_sha256": json_sha(cfg), "selection_sha256": digest_pairs(pairs), "pairs": specs}
    write_json(args.output_dir / "candidate_manifest.json", manifest)
    # Val group graph includes refs/group/targets and exact duplicates for CI resampling.
    val_hashes = {c.image_id: file_sha(Path(c.image_path)) for c in val.corpus}
    annotations = json.loads((val.root_dir / "captions/cap.rc2.val.json").read_text(encoding="utf-8"))
    val_soft = {str(row["pairid"]): sorted(row.get("target_soft", {})) for row in annotations}
    graph = components(val, val_hashes, val_soft)
    files = ["train_features.npz", "val_features.npz", "train_metadata.json", "val_metadata.json", "candidate_manifest.json"]
    protocol = {"config": cfg, "partition_sha256": json_sha(partition),
                "allowed_train_images": len(partition["image_ids"]), "allowed_train_queries": len(partition["query_ids"]),
                "reserved_images": partition["reserved_images"], "reserved_queries": partition["reserved_queries"],
                "val_overlap_components_excluded": partition["val_overlap_components_excluded"],
                "val_groups": [graph[q.reference_ids[0]] for q in val.queries],
                "backbone_audit": auditor.to_dict(), "snapshot_manifest_sha256": file_sha(snapshot_path),
                "files": {name: file_sha(args.output_dir / name) for name in files},
                "python": sys.version, "torch": torch.__version__,
                "packages": {name: importlib.metadata.version(name) for name in ["transformers", "numpy", "Pillow"]},
                "gpu": torch.cuda.get_device_name(), "command": sys.argv,
                "model_mode": {"valid_for_submission": False, "fallback_mode": False, "reason": "student validation experiment"},
                "sources": {name: file_sha(ROOT / name) for name in ["scripts/run_student_ablation.py",
                    "scripts/benchmark_cirr_teacher.py", "src/training/student_ablation.py", "src/data/student_ablation.py",
                    "src/models/backbones.py", "src/models/dag_cir_head.py", "src/data/cirr_dataset.py",
                    "src/data/group_holdout.py", "src/data/query_normalizer.py", "src/data/schemas.py",
                    "src/evaluation/metrics.py", "src/models/param_auditor.py",
                    "scripts/teacher_batching.py", "scripts/verify_teacher_snapshot.py"]}}
    for name in protocol["sources"]:
        target=args.output_dir/"source_snapshot"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
    write_json(args.output_dir / "protocol.json", protocol)
    print(f"[prepared] {len(chosen)} train queries / {len(pairs)} new candidates; val never sent to teacher", flush=True)


def tensors(arrays: dict, metadata: dict, device: str) -> dict:
    import torch
    import torch.nn.functional as F
    return {"raw_images": torch.tensor(arrays["images"], device=device),
            "raw_texts": torch.tensor(arrays["texts"], device=device),
            "images": F.normalize(torch.tensor(arrays["images"], device=device), dim=-1),
            "texts": F.normalize(torch.tensor(arrays["texts"], device=device), dim=-1),
            "beta": torch.tensor(arrays["beta"], device=device),
            "refs": torch.tensor([metadata["image_ids"].index(q["reference_ids"][0]) for q in metadata["queries"]],device=device)}


def compose(head: Any, features: dict, idx: Any, cfg: dict) -> Any:
    import torch.nn.functional as F
    refs = features["refs"][idx]
    native = F.normalize(features["raw_images"][refs] + features["raw_texts"][idx], dim=-1)
    if head is None:
        return native
    out, attention, _ = head(features["images"][refs].unsqueeze(1), features["texts"][idx],
                              ortho_beta=features["beta"][idx], return_attn=True)
    return blend_with_native_torch(out, native.unsqueeze(1), attention, cfg["native_blend_weight"])


def evaluate(head: Any, features: dict, metadata: dict, val: Any, cfg: dict) -> tuple[dict, dict]:
    import torch
    if metadata["query_ids"] != [q.query_id for q in val.queries] or any(
            set(q["positive_ids"])!=val.qrels[q["query_id"]].positive_ids for q in metadata["queries"]):
        raise ValueError("Val cache query order/labels do not match current CIRR val")
    predictions = []
    per_query: dict[str, list[float]] = defaultdict(list)
    subsets = []
    ids = metadata["image_ids"]
    index = {iid: i for i, iid in enumerate(ids)}
    if head is not None:
        head.eval()
    with torch.inference_mode():
        for start in range(0, len(metadata["queries"]), cfg["eval_batch_size"]):
            idx = torch.arange(start, min(start + cfg["eval_batch_size"], len(metadata["queries"])), device=features["images"].device)
            vectors = compose(head, features, idx, cfg)
            scores = vectors @ features["images"].T
            for b, qi in enumerate(idx.tolist()):
                query = metadata["queries"][qi]
                for ref in query["reference_ids"]:
                    scores[b, index[ref]] = float("-inf")
                # Stable tie handling is shared by all arms.
                ranked = torch.argsort(scores[b], descending=True, stable=True)[:min(50,len(ids)-len(query["reference_ids"]))].tolist()
                ranking = [ids[i] for i in ranked]
                predictions.append(QueryPrediction(query["query_id"], ranking))
                values = query_scores(ranking, set(query["positive_ids"]))
                for key, value in values.items():
                    per_query[key].append(value)
                members = [index[i] for i in query["group_members"] if i not in query["reference_ids"] and i in index]
                if not members or not set(query["positive_ids"]) <= set(query["group_members"]):
                    raise ValueError("Cannot evaluate CIRR subset without the target group")
                ordered = sorted(members, key=lambda m: (-float(scores[b,m]),m))
                subsets.append([ids[i] for i in ordered])
    metrics = evaluate_predictions(predictions, val.qrels, ks=(1,5,10,25,50))
    for k in (1,2,3):
        metrics[f"Rsubset@{k}"] = float(np.mean([any(i in set(q["positive_ids"]) for i in ranking[:k])
                                                  for q,ranking in zip(metadata["queries"],subsets)]))
    return metrics, {k: np.asarray(v) for k,v in per_query.items()}


def train_compare(args: Any, cfg: dict, train: Any, val: Any, partition: dict) -> None:
    import torch
    output = args.output_dir
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if protocol["config"] != cfg or protocol["partition_sha256"] != json_sha(partition):
        raise ValueError("Prepared experiment config/partition changed")
    for name,sha in protocol["sources"].items():
        if file_sha(ROOT/name)!=sha or file_sha(output/"source_snapshot"/name)!=sha:
            raise ValueError(f"Prepared experiment source changed: {name}")
    for name, sha in protocol["files"].items():
        if file_sha(output / name) != sha:
            raise ValueError(f"Prepared experiment file changed: {name}")
    manifest = json.loads((output / "candidate_manifest.json").read_text())
    pairs = candidate_pairs(train, partition, manifest["pairs"])
    if digest_pairs(pairs) != manifest["selection_sha256"]:
        raise ValueError("Candidate input bytes changed")
    teacher_run = json.loads((args.teacher_output / "run_config.json").read_text())
    teacher_cfg = yaml.safe_load((ROOT / cfg["teacher_config"]).read_text(encoding="utf-8"))
    if teacher_run["config"] != teacher_cfg or teacher_run["profile"] != cfg["teacher_profile"]:
        raise ValueError("Teacher config/profile differs from the planned method")
    if teacher_run.get("candidate_manifest_sha256") != file_sha(output / "candidate_manifest.json") or teacher_run["selection_sha256"] != manifest["selection_sha256"]:
        raise ValueError("Teacher run is not from these training candidates")
    if teacher_run["model_mode"]["fallback_mode"] or teacher_run["dataset"] != "CIRR" or teacher_run["split"] != "train":
        raise ValueError("Teacher fallback or wrong dataset")
    rows = [json.loads(line) for line in (args.teacher_output / "judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    accepted = accept_teacher(rows, pairs, parse_judgment)
    write_json(output / "accepted_teacher_positives.json", {"pairs": accepted, "queries": len(accepted),
               "positive_pairs": sum(map(len,accepted.values())), "selection": "valid positive only; no new negative labels",
               "judgments_sha256": file_sha(args.teacher_output / "judgments.jsonl")})
    meta = {s: json.loads((output / f"{s}_metadata.json").read_text()) for s in ("train","val")}
    features = {s: tensors(dict(np.load(output / f"{s}_features.npz",allow_pickle=False)),meta[s],"cuda") for s in ("train","val")}
    baseline_metrics, _ = evaluate(None,features["val"],meta["val"],val,cfg)
    write_json(output / "backbone_only_val.json",baseline_metrics)
    if not accepted:
        write_json(output / "comparison.json", {"status":"no_new_teacher_positives; paired training skipped",
                   "backbone_only_val":baseline_metrics,"model_mode":protocol["model_mode"]})
        print("[stop] No new positive supervision; do not claim a teacher benefit",flush=True)
        return
    train_meta = meta["train"]
    all_ids = train_meta["image_ids"]
    targets_base = positive_distribution(train_meta["queries"],all_ids,{},cfg["teacher_positive_weight"],"cuda")
    targets_teacher = positive_distribution(train_meta["queries"],all_ids,accepted,cfg["teacher_positive_weight"],"cuda")
    excluded = torch.zeros_like(targets_base,dtype=torch.bool)
    hashes = partition["image_sha256"]
    aliases: dict[str,list[int]] = defaultdict(list)
    for i,iid in enumerate(all_ids): aliases[hashes[iid]].append(i)
    for qi,q in enumerate(train_meta["queries"]):
        ambiguous = set(partition["soft_target_ids"].get(q["query_id"],[]))-set(q["positive_ids"])
        for iid in set(q["reference_ids"]) | ambiguous:
            for i in aliases[hashes[iid]]: excluded[qi,i]=True
        # Duplicate target bytes are neither extra supervised positives nor false negatives.
        for iid in q["positive_ids"]:
            for i in aliases[hashes[iid]]:
                if all_ids[i] != iid and targets_base[qi,i] == 0:
                    excluded[qi,i]=True
    teacher_excluded=excluded.clone()
    for qi,q in enumerate(train_meta["queries"]):
        for iid in accepted.get(q["query_id"],[]):
            for i in aliases[hashes[iid]]:
                if all_ids[i] != iid and targets_teacher[qi,i] == 0:
                    teacher_excluded[qi,i]=True
    scores_by_arm: dict[str,list[dict]] = {"original":[],"teacher":[]}
    runs = []
    for seed in cfg["seeds"]:
        seed_all(seed)
        initial = build_pytorch_dag_head(features["train"]["images"].shape[1],cfg["hidden_dim"],cfg["dropout"])
        initial_state = {k:v.detach().clone() for k,v in initial.state_dict().items()}
        state_sha=hashlib.sha256(b"".join(initial_state[k].numpy().tobytes() for k in sorted(initial_state))).hexdigest()
        del initial
        for arm,targets,mask in [("original",targets_base,excluded),("teacher",targets_teacher,teacher_excluded)]:
            run_dir=output/f"{arm}_seed{seed}"
            if run_dir.exists(): raise FileExistsError("Do not overwrite a completed/partial arm; use a fresh run")
            run_dir.mkdir()
            seed_all(seed)
            head=build_pytorch_dag_head(features["train"]["images"].shape[1],cfg["hidden_dim"],cfg["dropout"]).cuda()
            head.load_state_dict(initial_state)
            auditor=PipelineComplianceAuditor()
            for component in protocol["backbone_audit"]["components"]: auditor.add_audited_component(component)
            auditor.register_component("dag_head","DAG-CIR head","MIT",0,head,"float32")
            optimizer=torch.optim.AdamW(head.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
            n=len(train_meta["queries"])
            steps=(n+cfg["batch_size"]-1)//cfg["batch_size"]
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps*cfg["epochs"])
            history=[]
            started=time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            # Same RNG after initialization: same shuffle/dropout/steps in both arms.
            for epoch in range(1,cfg["epochs"]+1):
                head.train()
                permutation=torch.randperm(n,device="cuda")
                total=0.0
                for start in range(0,n,cfg["batch_size"]):
                    idx=permutation[start:start+cfg["batch_size"]]
                    composed=compose(head,features["train"],idx,cfg)
                    loss=gallery_loss(composed,features["train"]["images"],targets[idx],mask[idx],cfg["temperature"])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(),1.0)
                    optimizer.step();scheduler.step()
                    total+=float(loss.detach())
                # Fixed final epoch is primary; do not pick a different best epoch per arm.
                history.append({"epoch":epoch,"loss":total/steps})
                print(f"[student {arm} seed{seed}] epoch{epoch}/{cfg['epochs']} loss={total/steps:.5f}",flush=True)
            torch.cuda.synchronize()
            training_seconds=time.perf_counter()-started
            allocated=torch.cuda.max_memory_allocated()/2**30
            metrics,per_query=evaluate(head,features["val"],meta["val"],val,cfg)
            scores_by_arm[arm].append(per_query)
            np.savez(run_dir/"val_per_query.npz",**per_query)
            torch.save({"model_state_dict":head.state_dict(),"backbone_model":cfg["backbone"]["backbone_name"],
                        "embed_dim":features["train"]["images"].shape[1],"hidden_dim":cfg["hidden_dim"],
                        "native_blend_weight":cfg["native_blend_weight"],"epoch":cfg["epochs"],
                        "val_metrics":metrics,"experiment_config_sha256":json_sha(cfg)},run_dir/"head.pt")
            report={"seed":seed,"arm":arm,"initial_state_sha256":state_sha,"metrics":metrics,"history":history,"parameter_audit":auditor.to_dict(),
                    "training_seconds":training_seconds,"training_peak_allocated_gib":allocated,"optimizer_steps":steps*cfg["epochs"],
                    "selection":"fixed_final_epoch","model_mode":protocol["model_mode"]}
            write_json(run_dir/"report.json",report)
            runs.append(report)
            del head,optimizer,scheduler
            torch.cuda.empty_cache()
    comparison=paired_summary(scores_by_arm["original"],scores_by_arm["teacher"],protocol["val_groups"],cfg["bootstrap_samples"],cfg["bootstrap_seed"])
    comparison.update(backbone_only_val=baseline_metrics,runs=runs,accepted_positive_queries=len(accepted),
                      accepted_positive_pairs=sum(map(len,accepted.values())),model_mode=protocol["model_mode"],
                      scope="single-reference stage1 CIRR val only; no reranker, no PinPoint, no submission")
    write_json(output/"comparison.json",comparison)
    print(json.dumps(comparison,indent=2),flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("prepare","train"),required=True)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/student_teacher_ablation.yaml")
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--backbone-path",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--teacher-output",type=Path)
    args=parser.parse_args()
    DatasetSplitGuard.assert_trainable("CIRR student ablation",args.data_dir)
    cfg=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["scope"]!="cirr_student_teacher_ablation" or cfg["primary_metric"]!="Overall_Score":
        raise ValueError("Unsupported experiment protocol")
    for key in ("teacher_queries","candidates_per_query","epochs","batch_size","bootstrap_samples","encode_batch_size"):
        if type(cfg[key]) is not int or cfg[key]<1: raise ValueError(f"Invalid {key}")
    if len(set(cfg["seeds"]))!=len(cfg["seeds"]) or not cfg["seeds"]: raise ValueError("Need unique paired seeds")
    import os
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",USE_HUB_KERNELS="NO")
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("Real CUDA required; no fallback training")
    train=CIRRDataset(args.data_dir,split="train",for_training=True)
    val=CIRRDataset(args.data_dir,split="val",for_training=False)
    partition=training_partition(train,val,ROOT/cfg["audit_manifest"],cfg["audit_manifest_sha256"])
    if args.phase=="prepare": prepare(args,cfg,train,val,partition)
    else:
        if args.teacher_output is None: raise ValueError("--teacher-output required for paired training")
        train_compare(args,cfg,train,val,partition)


if __name__=="__main__":
    main()
