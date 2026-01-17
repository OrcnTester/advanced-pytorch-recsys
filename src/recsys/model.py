from __future__ import annotations

import torch
from torch import nn


class MFRecommender(nn.Module):
    """
    Matrix Factorization: score(u,i) = dot(user_emb[u], item_emb[i]) + biases
    For implicit feedback, treat score as logit and use BCEWithLogitsLoss.
    """

    def __init__(self, n_users: int, n_items: int, embed_dim: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, embed_dim)
        self.item_emb = nn.Embedding(n_items, embed_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)

        nn.init.normal_(self.user_emb.weight, std=0.02)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(user_idx)            # [B, D]
        i = self.item_emb(item_idx)            # [B, D]
        dot = (u * i).sum(dim=-1)              # [B]
        b = self.user_bias(user_idx).squeeze(-1) + self.item_bias(item_idx).squeeze(-1)
        return dot + b                         # [B] logits (implicit) or scores (explicit)

    @torch.no_grad()
    def score_user_items(self, user_idx: int, item_indices: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Scores a single user against a list of items.
        """
        u = torch.tensor([user_idx], dtype=torch.long, device=device).repeat(item_indices.shape[0])
        return self.forward(u, item_indices.to(device))
