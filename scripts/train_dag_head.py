"""CLI Script: Train DAG-CIR Multi-Image Head on CIRR (Strictly Blocks PinPoint).

What is trained is exactly what inference runs (`DAGCIRCombiner.compose_single`):
    q = normalize(w * native_agg + (1 - w) * head(refs, text))
with the same normalized query text, the same per-query repulsion beta and the
backbone-native composed vectors pooled by the head's attention.

Multi-reference augmentation: CIRR has one reference per query, which would leave
the attention projections (w_q, w_k) with zero gradient (softmax over a single
element is constant). With probability `--multi-ref-aug-prob` a random distractor
image is added as a second reference (at a random position), so the attention
learns to weight references by their relevance to the text.

Model selection uses CIRR `val` only (official protocol: Recall@K over the val
corpus with the reference excluded, plus Recall_subset@K within `img_set`). The
best epoch by (R@5 + R_subset@1) / 2 is saved. Epoch 0 reports the pure backbone
baseline (`dag_head.enabled: false`) so the head's gain is measurable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.data.cirr_dataset import CIRRDataset
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import DatasetSplitGuard
from src.models.backbones import build_backbone
from src.models.dag_cir_head import (
    blend_with_native_torch,
    build_pytorch_dag_head,
    effective_ortho_beta,
)
from src.submission.config_trace import load_traced_config
from src.training.losses import compute_hard_negative_cir_loss


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _target_of(ds: CIRRDataset, query_id: str) -> str | None:
    if query_id in ds.target_hard:
        return ds.target_hard[query_id]
    rel = ds.qrels.get(query_id)
    return sorted(rel.positive_ids)[0] if rel and rel.positive_ids else None


def _encode_split(
    backbone: Any,
    ds: CIRRDataset,
    normalizer: QueryNormalizer,
    base_beta: float,
    batch_size: int,
    device: str,
) -> dict[str, Any]:
    """Caches raw/unit image + text features of one split on `device`."""
    import torch
    import torch.nn.functional as F

    paths = {c.image_id: c.image_path for c in ds.corpus}
    for query in ds.queries:
        if not query.reference_ids:
            continue
        for image_id, path in zip(query.reference_ids, query.reference_paths, strict=True):
            paths.setdefault(image_id, path)
    img_raw = backbone.encode_images_raw(list(paths.values()), batch_size)
    norm = [normalizer.normalize(q.modification_text) for q in ds.queries]
    txt_raw = backbone.encode_texts_raw([n.canonical_text for n in norm], batch_size)
    betas = [
        effective_ortho_beta(base_beta, n.is_swap_or_remove, n.has_negation) for n in norm
    ]
    img_raw_t = torch.from_numpy(img_raw).to(device)
    txt_raw_t = torch.from_numpy(txt_raw).to(device)
    return {
        "id_to_row": {iid: r for r, iid in enumerate(paths)},
        "img_raw": img_raw_t,
        "img_unit": F.normalize(img_raw_t, dim=-1),
        "txt_raw": txt_raw_t,
        "txt_unit": F.normalize(txt_raw_t, dim=-1),
        "beta": torch.tensor(betas, dtype=torch.float32, device=device),
    }


def _native(img_raw: Any, txt_raw: Any) -> Any:
    """MMRet-CLIP composed query: normalize(raw_image + raw_text); broadcasts over M."""
    import torch.nn.functional as F

    return F.normalize(img_raw + txt_raw, dim=-1)


def evaluate_cirr_val(
    head: Any, blend_w: float, feats: dict[str, Any], ds: CIRRDataset, device: str
) -> dict[str, float]:
    """Official CIRR val metrics. `head=None` evaluates the pure backbone baseline."""
    import torch

    rows = feats["id_to_row"]
    gallery_size = len(ds.corpus)
    q_idx, ref_rows, tgt_rows, members = [], [], [], []
    for qi, q in enumerate(ds.queries):
        tgt = _target_of(ds, q.query_id)
        ref = q.reference_ids[0]
        if tgt is None or rows.get(tgt, gallery_size) >= gallery_size or ref not in rows:
            continue
        q_idx.append(qi)
        ref_rows.append(rows[ref])
        tgt_rows.append(rows[tgt])
        members.append([rows[m] for m in q.group_members if rows.get(m, gallery_size) < gallery_size and m != ref])

    ranks: list[int] = []
    sub_ranks: list[int] = []
    with torch.no_grad():
        for s in range(0, len(q_idx), 512):
            qi_t = torch.tensor(q_idx[s : s + 512], device=device)
            ref_t = torch.tensor(ref_rows[s : s + 512], device=device)
            tgt_t = torch.tensor(tgt_rows[s : s + 512], device=device)
            native = _native(feats["img_raw"][ref_t], feats["txt_raw"][qi_t])  # [b, D]
            if head is None:
                q_vec = native
            else:
                out, attn, _ = head(
                    feats["img_unit"][ref_t].unsqueeze(1),
                    feats["txt_unit"][qi_t],
                    ortho_beta=feats["beta"][qi_t],
                    return_attn=True,
                )
                q_vec = blend_with_native_torch(out, native.unsqueeze(1), attn, blend_w)
            scores = q_vec @ feats["img_unit"][:gallery_size].T  # [b, N]
            arange = torch.arange(scores.size(0), device=device)
            ref_in_gallery = ref_t < gallery_size
            scores[arange[ref_in_gallery], ref_t[ref_in_gallery]] = float("-inf")
            tgt_scores = scores[arange, tgt_t].unsqueeze(1)
            ranks.extend((scores > tgt_scores).sum(dim=1).tolist())
            for b in range(scores.size(0)):
                mem = [m for m in members[s + b] if m != tgt_rows[s + b]]
                if mem:
                    m_scores = scores[b, torch.tensor(mem, device=device)]
                    sub_ranks.append(int((m_scores > tgt_scores[b, 0]).sum().item()))
                else:
                    sub_ranks.append(0)

    r = np.asarray(ranks)
    sr = np.asarray(sub_ranks)
    out_metrics = {f"R@{k}": float(np.mean(r < k)) * 100.0 for k in (1, 5, 10, 50)}
    out_metrics.update({f"Rsubset@{k}": float(np.mean(sr < k)) * 100.0 for k in (1, 2, 3)})
    out_metrics["avg_R5_Rs1"] = (out_metrics["R@5"] + out_metrics["Rsubset@1"]) / 2.0
    out_metrics["num_queries"] = float(len(r))
    return out_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DAG-CIR Head on CIRR train split.")
    parser.add_argument("--config", default="configs/default_4b_pipeline.yaml")
    parser.add_argument("--dataset-name", default="CIRR")
    parser.add_argument("--data-dir", required=True, help="Path to CIRR root directory.")
    parser.add_argument("--train-data-dir", help="Optional unified train root, with val still read from --data-dir.")
    parser.add_argument("--backbone", default=None, help="Override retriever.backbone_name.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-hard-negs", type=int, default=4)
    parser.add_argument("--multi-ref-aug-prob", type=float, default=0.3)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--save-path", default=None, help="Default: dag_head.checkpoint_path.")
    args = parser.parse_args()

    # Enforce strict anti-leakage guardrail before touching any data!
    train_data_dir = args.train_data_dir or args.data_dir
    DatasetSplitGuard.assert_trainable(args.dataset_name, train_data_dir)
    DatasetSplitGuard.assert_trainable(args.dataset_name, args.data_dir)

    import torch
    from torch.optim import AdamW

    cfg, trace = load_traced_config(args.config)
    ret_cfg = dict(cfg.get("retriever", {}))
    dag_cfg = ret_cfg.get("dag_head", {})
    norm_cfg = cfg.get("query_normalizer", {})
    if args.backbone:
        ret_cfg["backbone_name"] = args.backbone
    backbone_name = str(ret_cfg.get("backbone_name"))
    hidden_dim = int(dag_cfg.get("hidden_dim", 1024))
    dropout = float(dag_cfg.get("dropout", 0.1))
    blend_w = float(dag_cfg.get("native_blend_weight", 0.55))
    base_beta = float(dag_cfg.get("ortho_repulsion_beta", 0.22))
    save_path = Path(args.save_path or dag_cfg.get("checkpoint_path") or "checkpoints/dag_cir_best.pt")
    _set_seed(int(cfg.get("project", {}).get("seed", 42)))

    train_ds = CIRRDataset(train_data_dir, split="train", for_training=True)
    # CIRR val: used for model selection only (allowed; test1 has no public labels).
    val_ds = CIRRDataset(args.data_dir, split="val", for_training=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ret_cfg["device"] = device

    # Never train the head on top of the local stand-in encoder.
    backbone = build_backbone(ret_cfg, allow_fallback=False)
    if backbone.is_fallback or not hasattr(backbone, "encode_images_raw"):
        raise SystemExit(f"Refusing to train on backbone '{backbone.model_name}'.")
    normalizer = QueryNormalizer(
        strip_conversational_prefix=bool(norm_cfg.get("strip_conversational_prefix", True)),
        detect_negation_and_swap=bool(norm_cfg.get("detect_negation_and_swap", True)),
    )

    print(f"[Train] Caching features: {len(train_ds.corpus)} train / {len(val_ds.corpus)} val images...")
    tr = _encode_split(backbone, train_ds, normalizer, base_beta, args.encode_batch_size, device)
    va = _encode_split(backbone, val_ds, normalizer, base_beta, args.encode_batch_size, device)

    rows = tr["id_to_row"]
    ex_q, ex_tgt, ex_hn = [], [], []
    refs_by_query, positives_by_query = [], []
    for qi, q in enumerate(train_ds.queries):
        refs = [rows[ref] for ref in q.reference_ids]
        rel = train_ds.qrels.get(q.query_id)
        positives = [rows[p] for p in sorted(rel.positive_ids) if p in rows] if rel else []
        refs_by_query.append(refs)
        positives_by_query.append(positives)
        if not refs or not positives:
            continue
        hn = [rows[h] for h in sorted(rel.hard_negative_ids) if h in rows]
        for positive in positives:
            ex_q.append(qi)
            ex_tgt.append(positive)
            ex_hn.append(hn[: args.max_hard_negs])
    if not ex_q:
        raise SystemExit("No usable CIRR training triplets found.")

    n_ex, h_max = len(ex_q), max(1, args.max_hard_negs)
    hn_rows = torch.zeros((n_ex, h_max), dtype=torch.long)
    hn_mask = torch.zeros((n_ex, h_max), dtype=torch.bool)
    for i, hn in enumerate(ex_hn):
        if hn:
            hn_rows[i, : len(hn)] = torch.tensor(hn)
            hn_mask[i, : len(hn)] = True
    ex_q_t = torch.tensor(ex_q, device=device)
    ex_tgt_t = torch.tensor(ex_tgt, device=device)
    ref_width = max(2, max(map(len, refs_by_query)))
    pos_width = max(map(len, positives_by_query))
    ref_rows = torch.tensor([r + [-1] * (ref_width - len(r)) for r in refs_by_query], device=device)
    positive_rows = torch.tensor([p + [-1] * (pos_width - len(p)) for p in positives_by_query], device=device)
    hn_rows, hn_mask = hn_rows.to(device), hn_mask.to(device)
    n_images = len(train_ds.corpus)
    print(f"[Train] {n_ex} CIRR triplets, up to {h_max} group hard negatives each.")

    head = build_pytorch_dag_head(
        embed_dim=backbone.embed_dim, hidden_dim=hidden_dim, dropout=dropout
    ).to(device)
    optimizer = AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = (n_ex + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs)
    )

    baseline = evaluate_cirr_val(None, blend_w, va, val_ds, device)
    print(f"[Val] epoch 00 (backbone only, dag_head disabled): {json.dumps(baseline)}")
    best_score, best_metrics, history = -1.0, None, [{"epoch": 0, "backbone_only": baseline}]

    for epoch in range(1, args.epochs + 1):
        head.train()
        running, steps = 0.0, 0
        perm = torch.randperm(n_ex, device=device)
        for s in range(0, n_ex, args.batch_size):
            idx = perm[s : s + args.batch_size]
            b = idx.numel()
            qi, tgt = ex_q_t[idx], ex_tgt_t[idx]
            real_refs = ref_rows[qi]
            real_mask = real_refs >= 0
            refs = real_refs.clamp_min(0)
            known_positives = positive_rows[qi]
            positive_ref = (real_refs.unsqueeze(2) == known_positives.unsqueeze(1)).any(dim=2)
            clone_refs = real_mask & ~positive_ref
            ref_features = tr["img_unit"][refs] * clone_refs.unsqueeze(-1)
            ref_agg = torch.nn.functional.normalize(ref_features.sum(dim=1), dim=-1)
            ref_mask = real_mask.clone()

            aug = (real_mask.sum(dim=1) == 1) & (torch.rand(b, device=device) < args.multi_ref_aug_prob)
            if bool(aug.any()):
                distractor = torch.randint(0, n_images, (b,), device=device)
                flip = aug & (torch.rand(b, device=device) < 0.5)
                refs[:, 1] = torch.where(aug, torch.where(flip, refs[:, 0], distractor), refs[:, 1])
                refs[:, 0] = torch.where(flip, distractor, refs[:, 0])
                ref_mask[:, 1] |= aug

            native = _native(tr["img_raw"][refs], tr["txt_raw"][qi].unsqueeze(1))  # [b, M, D]
            out, attn, _ = head(
                tr["img_unit"][refs],
                tr["txt_unit"][qi],
                ortho_beta=tr["beta"][qi],
                ref_mask=ref_mask,
                return_attn=True,
            )
            composed = blend_with_native_torch(out, native, attn, blend_w)
            loss, _ = compute_hard_negative_cir_loss(
                composed_q=composed,
                target_pos=tr["img_unit"][tgt],
                ref_agg=ref_agg,
                hard_negs=tr["img_unit"][hn_rows[idx]],
                hard_neg_mask=hn_mask[idx],
                target_ids=tgt,
                temperature=args.temperature,
                known_positive_ids=known_positives,
                clone_mask=clone_refs.any(dim=1),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())
            steps += 1

        head.eval()
        metrics = evaluate_cirr_val(head, blend_w, va, val_ds, device)
        history.append({"epoch": epoch, "train_loss": running / max(steps, 1), **metrics})
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss {running / max(steps, 1):.4f} | "
            f"val R@1 {metrics['R@1']:.2f} R@5 {metrics['R@5']:.2f} "
            f"Rs@1 {metrics['Rsubset@1']:.2f} avg {metrics['avg_R5_Rs1']:.2f}"
        )
        if metrics["avg_R5_Rs1"] > best_score:
            best_score, best_metrics = metrics["avg_R5_Rs1"], metrics
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": head.state_dict(),
                    "training_config": trace,
                    "backbone_model": backbone_name,
                    "embed_dim": int(backbone.embed_dim),
                    "hidden_dim": hidden_dim,
                    "native_blend_weight": blend_w,
                    "epoch": epoch,
                    "val_metrics": metrics,
                },
                save_path,
            )

    report = {
        "training_config": trace,
        "best_epoch_metrics": best_metrics,
        "backbone_only_baseline": baseline,
        "history": history,
        "args": vars(args),
    }
    report_path = save_path.with_suffix(".val.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Train] Best val avg(R@5, Rs@1) = {best_score:.2f} -> {save_path}")
    print(f"[Train] Validation history -> {report_path}")
    if best_metrics and best_metrics["avg_R5_Rs1"] <= baseline["avg_R5_Rs1"]:
        print(
            "[Train] NOTE: the head does not beat the backbone-only baseline on CIRR val; "
            "consider dag_head.enabled: false (and report it in the ablation)."
        )


if __name__ == "__main__":
    main()
