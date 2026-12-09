"""Specialized four-pillar heads for the CROP Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LMHead(nn.Module):
    """Weight-tied language modeling head for autoregressive [CONJECTURE] generation."""

    def forward(self, h_seq: torch.Tensor, token_embedding_weight: torch.Tensor) -> torch.Tensor:
        return F.linear(h_seq, token_embedding_weight)


class EdgePolicyHead(nn.Module):
    """Variable-n symmetric pairwise edge scoring head with FiLM conditioning."""

    def __init__(self, d_model: int, max_graph_nodes: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_graph_nodes = max_graph_nodes
        self.vertex_emb = nn.Embedding(max_graph_nodes, d_model)
        self.film_proj = nn.Linear(d_model, 2 * d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

    def forward(self, h_pool: torch.Tensor, num_nodes: int) -> torch.Tensor:
        if num_nodes < 2 or num_nodes > self.max_graph_nodes:
            raise ValueError(
                f"num_nodes={num_nodes} out of supported range [2, {self.max_graph_nodes}]"
            )
        bsz = h_pool.shape[0]
        slot_ids = torch.arange(num_nodes, device=h_pool.device, dtype=torch.long)
        v = self.vertex_emb(slot_ids).unsqueeze(0).expand(bsz, -1, -1)  # [B, n, D]

        gamma, beta = self.film_proj(h_pool).chunk(2, dim=-1)  # [B, D] each
        v_mod = v * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

        q = self.q_proj(v_mod)  # [B, n, D]
        k = self.k_proj(v_mod)  # [B, n, D]

        raw_scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_model)
        sym_scores = 0.5 * (raw_scores + raw_scores.transpose(1, 2))

        diag_mask = torch.eye(num_nodes, device=h_pool.device, dtype=torch.bool).unsqueeze(0)
        return sym_scores.masked_fill(diag_mask, 0.0)


class TacticPolicyHead(nn.Module):
    """Policy head producing prior logits over the 22 verified proof tactics."""

    def __init__(self, d_model: int, num_tactics: int = 22) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_tactics),
        )

    def forward(self, h_pool: torch.Tensor) -> torch.Tensor:
        return self.net(h_pool)


class ValueHead(nn.Module):
    """Scalar value head estimating [-1, 1] conjecture truth/provability."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
            nn.Tanh(),
        )

    def forward(self, h_pool: torch.Tensor) -> torch.Tensor:
        return self.net(h_pool)
