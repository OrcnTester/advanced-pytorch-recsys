from __future__ import annotations

import argparse
import random
from typing import Dict, Set, Tuple

import torch

from .dataset import (
    load_interactions_csv,
    normalize_ratings,
    build_mappings,
    apply_mappings,
    leave_one_out_split,
    build_user_history,
)
from .model import MFRecommender
from .metrics import precision_recall_at_k


def sample_negatives(
    rng: random.Random,
    n_items: int,
    seen: Set[int],
    num_neg: int,
) -> torch.Tensor:
    negs = []
    tries = 0
    while len(negs) < num_neg and tries < num_neg * 50:
        j = rng.randrange(n_items)
        if j not in seen:
            negs.append(j)
        tries += 1
    # if very dense, allow repeats/fallback
    while len(negs) < num_neg:
        negs.append(rng.randrange(n_items))
    return torch.tensor(negs, dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/raw/interactions.csv")
    ap.add_argument("--ckpt", type=str, default="artifacts/baseline_mf/model.pt")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--num-neg", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rating-norm", type=str, choices=["none", "zscore", "minmax"], default="none")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load data + split
    df = load_interactions_csv(args.data)
    df = normalize_ratings(df, mode=args.rating_norm)

    mappings = build_mappings(df)
    df = apply_mappings(df, mappings)
    train_df, test_df = leave_one_out_split(df, user_col="user_idx", time_col="timestamp")

    hist = build_user_history(train_df)  # seen items per user from train

    # load model
    payload = torch.load(args.ckpt, map_location="cpu")
    model = MFRecommender(
        n_users=int(payload["n_users"]),
        n_items=int(payload["n_items"]),
        embed_dim=int(payload["embed_dim"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()

    # Evaluate per user (one positive held-out)
    precisions = []
    recalls = []

    with torch.no_grad():
        for u, pos_item in zip(test_df["user_idx"].astype(int).tolist(), test_df["item_idx"].astype(int).tolist()):
            seen = set(hist.get(u, set()))
            seen.add(pos_item)  # don't sample the positive as negative

            neg_items = sample_negatives(rng, mappings.n_items, seen, args.num_neg)
            cand_items = torch.cat([torch.tensor([pos_item], dtype=torch.long), neg_items], dim=0)

            scores = model.score_user_items(user_idx=u, item_indices=cand_items, device=device).detach().cpu()
            targets = torch.zeros_like(scores)
            targets[0] = 1.0  # first candidate is the positive

            p, r = precision_recall_at_k(scores=scores, targets=targets, k=args.k)
            precisions.append(p)
            recalls.append(r)

    mean_p = float(sum(precisions) / max(len(precisions), 1))
    mean_r = float(sum(recalls) / max(len(recalls), 1))

    print(f"Users evaluated: {len(precisions)}")
    print(f"Precision@{args.k}: {mean_p:.6f}")
    print(f"Recall@{args.k}:    {mean_r:.6f}")
    print(f"Protocol: 1 positive + {args.num_neg} negatives per user (candidate ranking)")


if __name__ == "__main__":
    main()
