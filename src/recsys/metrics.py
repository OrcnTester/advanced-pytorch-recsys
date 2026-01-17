from __future__ import annotations

from typing import Tuple
import torch


def precision_recall_at_k(
    scores: torch.Tensor,
    targets: torch.Tensor,
    k: int,
) -> Tuple[float, float]:
    """
    scores: [N] higher is better
    targets: [N] {0,1} relevance
    """
    if scores.ndim != 1 or targets.ndim != 1:
        raise ValueError("scores and targets must be 1D tensors")
    if scores.shape[0] != targets.shape[0]:
        raise ValueError("scores and targets must have same length")
    if k <= 0:
        raise ValueError("k must be positive")

    n_pos = int(targets.sum().item())
    if n_pos == 0:
        return 0.0, 0.0

    k_eff = min(k, scores.shape[0])
    topk_idx = torch.topk(scores, k_eff).indices
    hits = int(targets[topk_idx].sum().item())

    precision = hits / float(k_eff)
    recall = hits / float(n_pos)
    return precision, recall
