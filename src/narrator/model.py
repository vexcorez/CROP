"""Seq2Seq NarratorTransformer model for English <-> CROP DSL translation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class NarratorConfig:
    """Configuration for NarratorTransformer."""

    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.05
    max_seq_len: int = 128
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2


class NarratorTransformer(nn.Module):
    """Encoder-Decoder Transformer translating between English and CROP DSL tokens."""

    def __init__(self, config: NarratorConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=config.n_enc_layers,
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=config.n_dec_layers)
        self.final_norm = nn.LayerNorm(config.d_model)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        seq_len = ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}")
        pos = torch.arange(seq_len, device=ids.device, dtype=torch.long).unsqueeze(0)
        return self.drop(self.tok_emb(ids) + self.pos_emb(pos))

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        """Compute decoder logits [B, T_tgt, vocab_size]."""
        src_pad_mask = src_ids.eq(self.config.pad_id)
        tgt_pad_mask = tgt_ids.eq(self.config.pad_id)
        t_tgt = tgt_ids.shape[1]
        causal_mask = torch.triu(
            torch.ones((t_tgt, t_tgt), device=tgt_ids.device, dtype=torch.bool),
            diagonal=1,
        )

        memory = self.encoder(self._embed(src_ids), src_key_padding_mask=src_pad_mask)
        dec_out = self.decoder(
            self._embed(tgt_ids),
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        dec_out = self.final_norm(dec_out)
        return F.linear(dec_out, self.tok_emb.weight)

    def compute_loss(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        """Compute teacher-forced next-token cross-entropy loss ignoring PAD."""
        logits = self.forward(src_ids, tgt_ids[:, :-1]).float()
        targets = tgt_ids[:, 1:].reshape(-1)
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets,
            ignore_index=self.config.pad_id,
        )

    @torch.no_grad()
    def generate(self, src_ids: torch.Tensor, max_new_tokens: int = 64) -> list[int]:
        """Greedy autoregressive generation for a single source sequence [1, T_src]."""
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            src_pad_mask = src_ids.eq(self.config.pad_id)
            memory = self.encoder(self._embed(src_ids.to(device)), src_key_padding_mask=src_pad_mask)

            seq = torch.tensor([[self.config.bos_id]], dtype=torch.long, device=device)
            limit = min(self.config.max_seq_len - 1, max_new_tokens)

            for _ in range(limit):
                t_tgt = seq.shape[1]
                causal_mask = torch.triu(
                    torch.ones((t_tgt, t_tgt), device=device, dtype=torch.bool),
                    diagonal=1,
                )
                dec_out = self.decoder(
                    self._embed(seq),
                    memory,
                    tgt_mask=causal_mask,
                    memory_key_padding_mask=src_pad_mask,
                )
                dec_out = self.final_norm(dec_out)
                next_logits = F.linear(dec_out[:, -1, :], self.tok_emb.weight)
                next_id = int(torch.argmax(next_logits, dim=-1).item())
                seq = torch.cat([seq, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
                if next_id == self.config.eos_id:
                    break

            return [int(x) for x in seq[0].tolist()]
        finally:
            if was_training:
                self.train()
