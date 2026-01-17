from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import (
    load_interactions_csv,
    build_mappings,
    apply_mappings,
    normalize_ratings,
    leave_one_out_split,
    build_implicit_training_triples,
    TriplesDataset,
)
from .model import MFRecommender


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/raw/interactions.csv")
    ap.add_argument("--out", type=str, default="artifacts/baseline_mf")
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--num-neg", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rating-norm", type=str, choices=["none", "zscore", "minmax"], default="none")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    report_path = out_dir / "train_report.json"

    df = load_interactions_csv(args.data)
    df = normalize_ratings(df, mode=args.rating_norm)

    mappings = build_mappings(df)
    df = apply_mappings(df, mappings)

    train_df, test_df = leave_one_out_split(df, user_col="user_idx", time_col="timestamp")

    triples = build_implicit_training_triples(
        train_df=train_df,
        n_items=mappings.n_items,
        num_neg=args.num_neg,
        seed=args.seed,
    )
    ds = TriplesDataset(triples)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = MFRecommender(mappings.n_users, mappings.n_items, embed_dim=args.embed_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(dl, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for u, i, y in pbar:
            u = u.to(device)
            i = i.to(device)
            y = y.to(device)

            logits = model(u, i)
            loss = loss_fn(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total_loss += float(loss.item())
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss/max(n_batches,1):.4f}")

        print(f"[epoch {epoch}] avg_loss={total_loss/max(n_batches,1):.6f}")

    # Save checkpoint with metadata (pickle via torch.save)
    payload = {
        "state_dict": model.state_dict(),
        "n_users": mappings.n_users,
        "n_items": mappings.n_items,
        "embed_dim": args.embed_dim,
        "user2idx": mappings.user2idx,
        "item2idx": mappings.item2idx,
        "rating_norm": args.rating_norm,
        "seed": args.seed,
    }
    torch.save(payload, ckpt_path)

    report = {
        "data": args.data,
        "out": str(out_dir),
        "n_users": mappings.n_users,
        "n_items": mappings.n_items,
        "embed_dim": args.embed_dim,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "num_neg": args.num_neg,
        "rating_norm": args.rating_norm,
        "checkpoint": str(ckpt_path),
        "split": {
            "train_interactions": int(len(train_df)),
            "test_interactions": int(len(test_df)),
        },
        "device": str(device),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved report:     {report_path}")


if __name__ == "__main__":
    main()
