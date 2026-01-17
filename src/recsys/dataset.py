from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class Mappings:
    user2idx: Dict[str, int]
    item2idx: Dict[str, int]

    @property
    def n_users(self) -> int:
        return len(self.user2idx)

    @property
    def n_items(self) -> int:
        return len(self.item2idx)


def load_interactions_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Interactions file not found: {p}")

    df = pd.read_csv(p)
    required = {"userId", "itemId"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV must include columns {required}. Missing: {missing}")

    if "rating" not in df.columns:
        df["rating"] = 1.0

    # timestamp optional (helps leave-one-out split)
    if "timestamp" not in df.columns:
        df["timestamp"] = np.arange(len(df), dtype=np.int64)

    return df


def build_mappings(df: pd.DataFrame) -> Mappings:
    # cast to str to be safe across numeric/string ids
    users = sorted(df["userId"].astype(str).unique().tolist())
    items = sorted(df["itemId"].astype(str).unique().tolist())
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {it: i for i, it in enumerate(items)}
    return Mappings(user2idx=user2idx, item2idx=item2idx)


def apply_mappings(df: pd.DataFrame, m: Mappings) -> pd.DataFrame:
    out = df.copy()
    out["user_idx"] = out["userId"].astype(str).map(m.user2idx).astype(int)
    out["item_idx"] = out["itemId"].astype(str).map(m.item2idx).astype(int)
    return out


def normalize_ratings(
    df: pd.DataFrame,
    mode: str = "none",
) -> pd.DataFrame:
    """
    mode:
      - none
      - zscore
      - minmax
    """
    out = df.copy()
    r = out["rating"].astype(float)

    if mode == "none":
        out["rating_norm"] = r
        return out

    if mode == "zscore":
        mu = float(r.mean())
        sd = float(r.std(ddof=0) if r.std(ddof=0) > 0 else 1.0)
        out["rating_norm"] = (r - mu) / sd
        return out

    if mode == "minmax":
        lo = float(r.min())
        hi = float(r.max())
        denom = (hi - lo) if hi > lo else 1.0
        out["rating_norm"] = (r - lo) / denom
        return out

    raise ValueError(f"Unknown rating normalization mode: {mode}")


def leave_one_out_split(
    df: pd.DataFrame,
    user_col: str = "user_idx",
    time_col: str = "timestamp",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each user, keep the latest interaction as test.
    """
    df_sorted = df.sort_values([user_col, time_col], ascending=[True, True]).copy()
    idx = df_sorted.groupby(user_col)[time_col].idxmax()
    test_df = df_sorted.loc[idx].copy()
    train_df = df_sorted.drop(index=idx).copy()
    return train_df, test_df


def build_user_history(train_df: pd.DataFrame) -> Dict[int, Set[int]]:
    hist: Dict[int, Set[int]] = {}
    for u, i in zip(train_df["user_idx"].tolist(), train_df["item_idx"].tolist()):
        hist.setdefault(int(u), set()).add(int(i))
    return hist


class TriplesDataset(Dataset):
    """
    (user_idx, item_idx, label) triples for implicit training.
    label is float32: 1.0 for positive, 0.0 for negative.
    """

    def __init__(self, triples: List[Tuple[int, int, float]]):
        self.triples = triples

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int):
        u, i, y = self.triples[idx]
        return (
            torch.tensor(u, dtype=torch.long),
            torch.tensor(i, dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
        )


def build_implicit_training_triples(
    train_df: pd.DataFrame,
    n_items: int,
    num_neg: int,
    seed: int,
) -> List[Tuple[int, int, float]]:
    """
    For each positive (u,i), add (u,i,1) plus num_neg negatives (u,j,0).
    Negatives are sampled from items not in user's train history.
    """
    rng = random.Random(seed)
    hist = build_user_history(train_df)

    pos_pairs = list(zip(train_df["user_idx"].astype(int), train_df["item_idx"].astype(int)))

    triples: List[Tuple[int, int, float]] = []
    for (u, i) in pos_pairs:
        triples.append((u, i, 1.0))
        seen = hist.get(u, set())

        for _ in range(num_neg):
            # sample an unseen item
            tries = 0
            j = rng.randrange(n_items)
            while j in seen and tries < 50:
                j = rng.randrange(n_items)
                tries += 1
            if j in seen:
                # fallback: accept (rare, only if user saw almost everything)
                pass
            triples.append((u, j, 0.0))

    rng.shuffle(triples)
    return triples
