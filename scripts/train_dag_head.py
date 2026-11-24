"""CLI Script: Train DAG-CIR Multi-Image Head on CIRR (Strictly Blocks PinPoint)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard
from src.models.backbones import build_backbone
from src.models.dag_cir_head import build_pytorch_dag_head
from src.training.losses import compute_hard_negative_cir_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DAG-CIR Head on CIRR train split.")
    parser.add_argument("--dataset-name", default="CIRR")
    parser.add_argument("--data-dir", required=True, help="Path to CIRR root directory.")
    parser.add_argument("--backbone", default="BAAI/bge-vl-large")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save-path", default="checkpoints/dag_cir_best.pt")
    args = parser.parse_args()

    # Enforce strict anti-leakage guardrail before touching any data!
    DatasetSplitGuard.assert_trainable(args.dataset_name, args.data_dir)

    import torch
    from torch.optim import AdamW

    train_ds = CIRRDataset(args.data_dir, split="train", for_training=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Never train the head on top of the local stand-in encoder.
    backbone = build_backbone(
        {"backbone_name": args.backbone, "device": device}, allow_fallback=False
    )
    if backbone.is_fallback:
        raise SystemExit(f"Refusing to train on fallback backbone '{backbone.model_name}'.")
    head = build_pytorch_dag_head(embed_dim=backbone.embed_dim, hidden_dim=1024).to(device)
    optimizer = AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)

    print(f"[Train] Pre-extracting gallery features for {len(train_ds.corpus)} CIRR images...")
    id_list = [c.image_id for c in train_ds.corpus]
    path_list = [c.image_path for c in train_ds.corpus]
    feats = backbone.encode_images(path_list, batch_size=128)
    id_to_vec = {iid: feats[i] for i, iid in enumerate(id_list)}

    valid_queries = [
        q
        for q in train_ds.queries
        if q.query_id in train_ds.qrels
        and q.reference_ids[0] in id_to_vec
        and next(iter(train_ds.qrels[q.query_id].positive_ids)) in id_to_vec
    ]
    print(f"[Train] Training on {len(valid_queries)} CIRR triplets with group hard negatives...")

    for epoch in range(1, args.epochs + 1):
        head.train()
        running_loss = 0.0
        steps = 0
        for start in range(0, len(valid_queries), args.batch_size):
            batch_q = valid_queries[start : start + args.batch_size]
            texts = [q.modification_text for q in batch_q]
            t_np = backbone.encode_texts(texts, batch_size=len(texts))

            r_np = [id_to_vec[q.reference_ids[0]] for q in batch_q]
            p_np = [
                id_to_vec[next(iter(train_ds.qrels[q.query_id].positive_ids))]
                for q in batch_q
            ]

            # Collect up to 4 explicit group hard negatives per query from CIRR img_set
            hn_batch = []
            for q in batch_q:
                hns = [
                    id_to_vec[hid]
                    for hid in train_ds.qrels[q.query_id].hard_negative_ids
                    if hid in id_to_vec
                ][:4]
                while len(hns) < 4:
                    hns.append(id_to_vec[q.reference_ids[0]])
                hn_batch.append(hns)

            r_t = torch.tensor(r_np, dtype=torch.float32, device=device).unsqueeze(1)
            t_t = torch.tensor(t_np, dtype=torch.float32, device=device)
            p_t = torch.tensor(p_np, dtype=torch.float32, device=device)
            hn_t = torch.tensor(hn_batch, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            v_agg, _ = head.aggregate_multi_refs(r_t, t_t)
            composed = head(r_t, t_t)
            loss, _ = compute_hard_negative_cir_loss(
                composed_q=composed,
                target_pos=p_t,
                ref_agg=v_agg,
                hard_negs=hn_t,
            )
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Avg Loss: {running_loss / max(steps, 1):.4f}")

    out_path = Path(args.save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": head.state_dict()}, out_path)
    print(f"[Train] Saved DAG-CIR checkpoint to {out_path}")


if __name__ == "__main__":
    main()
