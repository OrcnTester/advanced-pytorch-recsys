from __future__ import annotations

import argparse
from pathlib import Path
import random

import pandas as pd


def make_toy_interactions(
    n_users: int,
    n_items: int,
    n_interactions: int,
    seed: int,
) -> pd.DataFrame:
    """
    Generates implicit-like interactions with light user preference structure.
    Output columns: userId, itemId, rating, timestamp
    """
    rng = random.Random(seed)

    # each user has a small "taste cluster"
    user_centers = [rng.randrange(n_items) for _ in range(n_users)]

    rows = []
    ts = 1
    for _ in range(n_interactions):
        u = rng.randrange(n_users)

        center = user_centers[u]
        # sample item near center (wrap-around) to create structure
        offset = int(rng.gauss(0, n_items * 0.05))
        i = (center + offset) % n_items

        # implicit-style: rating=1 (you can later switch to explicit)
        rows.append({"userId": u, "itemId": i, "rating": 1.0, "timestamp": ts})
        ts += 1

    df = pd.DataFrame(rows).drop_duplicates(subset=["userId", "itemId"], keep="last")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/raw/interactions.csv")
    ap.add_argument("--users", type=int, default=200)
    ap.add_argument("--items", type=int, default=400)
    ap.add_argument("--interactions", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = make_toy_interactions(
        n_users=args.users,
        n_items=args.items,
        n_interactions=args.interactions,
        seed=args.seed,
    )
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} interactions to: {out}")


if __name__ == "__main__":
    main()
