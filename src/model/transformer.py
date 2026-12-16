"""Unified 20M-parameter Multi-Task CROP Transformer and multi-task loss wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from src.dsl.tokenizer import load_vocab
from src.model.heads import EdgePolicyHead, LMHead, TacticPolicyHead, ValueHead
from src.model.layers import RMSNorm, TransformerBlock, precompute_rope_freqs


@dataclass
class CROPModelConfig:
    """Configuration for CROPTransformer, dynamically resolving vocab_size."""

    name: str = "crop_transformer_20m"
    vocab_path: str = "configs/dsl_vocab.json"
    vocab_size: int = 89
    max_seq_len: int = 128
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.05
    norm_eps: float = 1e-6
    use_rope: bool = True
    max_graph_nodes: int = 32
    num_tactics: int = 22

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> CROPModelConfig:
        """Load model config from YAML and resolve vocab_size from dsl_vocab.json."""
        path = Path(yaml_path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        m = raw["model"]
        vocab_file = Path(m.get("vocab_path", "configs/dsl_vocab.json"))
        if not vocab_file.is_absolute():
            repo_root = Path(__file__).resolve().parents[2]
            vocab_file = repo_root / vocab_file
        vocab = load_vocab(vocab_file)
        vocab_size = len(vocab["tokens"])
        return cls(
            name=m.get("name", "crop_transformer_20m"),
            vocab_path=str(m.get("vocab_path", "configs/dsl_vocab.json")),
            vocab_size=vocab_size,
            max_seq_len=int(m.get("max_seq_len", 128)),
            d_model=int(m.get("d_model", 384)),
            n_layers=int(m.get("n_layers", 8)),
            n_heads=int(m.get("n_heads", 6)),
            d_ff=int(m.get("d_ff", 1536)),
            dropout=float(m.get("dropout", 0.05)),
            norm_eps=float(m.get("norm_eps", 1e-6)),
            use_rope=bool(m.get("use_rope", True)),
            max_graph_nodes=int(m.get("max_graph_nodes", 32)),
            num_tactics=int(m.get("num_tactics", 22)),
        )


@dataclass
class CROPOutput:
    """Outputs produced by CROPTransformer.forward()."""

    lm_logits: torch.Tensor
    tactic_logits: torch.Tensor
    value: torch.Tensor
    h_pool: torch.Tensor
    edge_logits: torch.Tensor | None = None


class CROPTransformer(nn.Module):
    """20M-parameter multi-task Transformer backbone + 4 specialized heads."""

    def __init__(self, config: CROPModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    norm_eps=config.norm_eps,
                    use_rope=config.use_rope,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)

        self.lm_head = LMHead()
        self.edge_policy_head = EdgePolicyHead(config.d_model, config.max_graph_nodes)
        self.tactic_policy_head = TacticPolicyHead(config.d_model, config.num_tactics)
        self.value_head = ValueHead(config.d_model)

        head_dim = config.d_model // config.n_heads
        cos, sin = precompute_rope_freqs(head_dim, config.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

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

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return exact parameter count."""
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        num_nodes: int | None = None,
    ) -> CROPOutput:
        """Run shared backbone and active heads."""
        if attention_mask is None:
            attention_mask = input_ids.ne(0)

        x = self.emb_drop(self.tok_emb(input_ids))
        for block in self.blocks:
            x = block(
                x,
                cos=self.rope_cos,
                sin=self.rope_sin,
                attention_mask=attention_mask,
                is_causal=is_causal,
            )
        h_seq = self.final_norm(x)

        mask_f = attention_mask.to(dtype=h_seq.dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        h_pool = (h_seq * mask_f).sum(dim=1) / denom

        lm_logits = self.lm_head(h_seq, self.tok_emb.weight)
        tactic_logits = self.tactic_policy_head(h_pool)
        value = self.value_head(h_pool)
        edge_logits = (
            self.edge_policy_head(h_pool, num_nodes) if num_nodes is not None else None
        )

        return CROPOutput(
            lm_logits=lm_logits,
            tactic_logits=tactic_logits,
            value=value,
            h_pool=h_pool,
            edge_logits=edge_logits,
        )

    @torch.no_grad()
    def generate_conjecture(
        self,
        class_token: str = "CLASS_CONN",
        max_new_tokens: int = 48,
        temperature: float = 0.95,
        top_p: float = 0.92,
        generator: torch.Generator | None = None,
        grammar_mask: bool = True,
        allow_tier2: bool = False,
    ) -> list[int]:
        """Autoregressively sample a [CONJECTURE] token ID sequence with optional prefix-arity grammar mask."""
        was_training = self.training
        self.eval()
        try:
            vocab = load_vocab(
                Path(__file__).resolve().parents[2] / self.config.vocab_path
            )["tokens"]
            bos_id = vocab["BOS"]["id"]
            mode_id = vocab["CONJECTURE"]["id"]
            cls_id = vocab[class_token]["id"]
            sep_id = vocab["SEP"]["id"]
            eos_id = vocab["EOS"]["id"]

            id_arity: dict[int, int] = {int(m["id"]): int(m.get("arity", 0)) for m in vocab.values()}
            rel_ids = [int(vocab["LEQ"]["id"]), int(vocab["LT"]["id"])]
            unary_ids = [int(m["id"]) for m in vocab.values() if m.get("category") == "unary_op"]
            binary_ids = [int(m["id"]) for m in vocab.values() if m.get("category") == "binary_op"]
            leaf_cats = {"inv_tier1", "constant"} | ({"inv_tier2"} if allow_tier2 else set())
            forbidden_leaves = {"TRIANGLES"} if class_token in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"} else set()
            leaf_ids = [
                int(m["id"])
                for tok, m in vocab.items()
                if m.get("category") in leaf_cats and tok not in forbidden_leaves
            ]

            device = self.tok_emb.weight.device
            seq = torch.tensor(
                [[bos_id, mode_id, cls_id, sep_id]],
                dtype=torch.long,
                device=device,
            )
            max_len = min(self.config.max_seq_len, seq.shape[1] + max_new_tokens)
            open_slots = 0
            unary_run = 0
            emitted_rel = False

            for _step in range(max_new_tokens):
                rem_slots = max_len - int(seq.shape[1])
                if rem_slots <= 0:
                    break
                if grammar_mask and emitted_rel and open_slots == 0:
                    next_tok = torch.tensor([[eos_id]], dtype=torch.long, device=device)
                    seq = torch.cat([seq, next_tok], dim=1)
                    break

                out = self.forward(seq, is_causal=True)
                next_logits = out.lm_logits[:, -1, :].float()

                if grammar_mask:
                    allowed: list[int]
                    if not emitted_rel:
                        allowed = rel_ids
                    else:
                        rem_after = rem_slots - 1
                        allowed = list(leaf_ids)
                        if rem_after >= open_slots + 1 and unary_run < 2:
                            allowed.extend(unary_ids)
                        if rem_after >= open_slots + 2 and open_slots <= 5:
                            allowed.extend(binary_ids)
                    mask = torch.full_like(next_logits, float("-inf"))
                    mask[:, allowed] = 0.0
                    next_logits = next_logits + mask

                if temperature <= 0.0:
                    next_id = int(torch.argmax(next_logits, dim=-1).item())
                else:
                    scaled = next_logits / temperature
                    probs = F.softmax(scaled, dim=-1)
                    if 0.0 < top_p < 1.0:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                        cum_probs = torch.cumsum(sorted_probs, dim=-1)
                        remove_mask = (cum_probs - sorted_probs) > top_p
                        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
                        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                        sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
                        next_id = int(sorted_idx.gather(-1, sampled_pos).item())
                    else:
                        next_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())

                next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
                seq = torch.cat([seq, next_tok], dim=1)
                if next_id == eos_id:
                    break
                if grammar_mask:
                    arity = id_arity.get(next_id, 0)
                    if not emitted_rel:
                        emitted_rel = True
                        open_slots = 2
                    else:
                        open_slots += arity - 1
                        unary_run = unary_run + 1 if arity == 1 else 0

            return [int(x) for x in seq[0].tolist()]
        finally:
            if was_training:
                self.train()


def compute_multitask_loss(
    model: CROPTransformer,
    batch: dict[str, Any],
    loss_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted multi-task loss across active modes in a batch."""
    weights = {
        "lm_conjecture": 1.0,
        "tactic_policy": 1.5,
        "edge_policy": 1.0,
        "value_mse": 0.75,
    }
    if loss_weights:
        weights.update(loss_weights)

    device = model.tok_emb.weight.device
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    metrics: dict[str, float] = {}

    if "lm_input_ids" in batch and batch["lm_input_ids"].numel() > 0:
        lm_ids = batch["lm_input_ids"].to(device)
        lm_mask = lm_ids.ne(0)
        out_lm = model(lm_ids[:, :-1], attention_mask=lm_mask[:, :-1], is_causal=True)
        targets = lm_ids[:, 1:].reshape(-1)
        logits = out_lm.lm_logits.reshape(-1, out_lm.lm_logits.shape[-1]).float()
        lm_loss = F.cross_entropy(logits, targets, ignore_index=0)
        total_loss = total_loss + weights["lm_conjecture"] * lm_loss
        metrics["lm_loss"] = float(lm_loss.detach().item())

    if "prove_input_ids" in batch and batch["prove_input_ids"].numel() > 0:
        p_ids = batch["prove_input_ids"].to(device)
        p_mask = p_ids.ne(0)
        out_p = model(p_ids, attention_mask=p_mask, is_causal=False)
        t_targets = batch["tactic_targets"].to(device)
        if t_targets.ndim == 1:
            t_loss = F.cross_entropy(out_p.tactic_logits.float(), t_targets.long())
        else:
            log_probs = F.log_softmax(out_p.tactic_logits.float(), dim=-1)
            t_loss = -(t_targets.float() * log_probs).sum(dim=-1).mean()
        total_loss = total_loss + weights["tactic_policy"] * t_loss
        metrics["tactic_loss"] = float(t_loss.detach().item())

        if "prove_values" in batch:
            v_targets = batch["prove_values"].to(device=device, dtype=torch.float32).view(-1, 1)
            v_loss_p = F.mse_loss(out_p.value.float(), v_targets)
            total_loss = total_loss + weights["value_mse"] * v_loss_p
            metrics["prove_value_loss"] = float(v_loss_p.detach().item())

    if "edge_batches" in batch:
        edge_losses: list[torch.Tensor] = []
        edge_val_losses: list[torch.Tensor] = []
        for eb in batch["edge_batches"]:
            e_ids = eb["input_ids"].to(device)
            e_mask = e_ids.ne(0)
            adj_target = eb["adj_target"].to(device=device, dtype=torch.float32)
            num_nodes = int(eb["num_nodes"])
            out_e = model(e_ids, attention_mask=e_mask, is_causal=False, num_nodes=num_nodes)
            assert out_e.edge_logits is not None
            tri_idx = torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)
            pred_u = out_e.edge_logits[:, tri_idx[0], tri_idx[1]].float()
            targ_u = adj_target[:, tri_idx[0], tri_idx[1]]
            edge_losses.append(F.binary_cross_entropy_with_logits(pred_u, targ_u))
            if "values" in eb:
                ev = eb["values"].to(device=device, dtype=torch.float32).view(-1, 1)
                edge_val_losses.append(F.mse_loss(out_e.value.float(), ev))

        if edge_losses:
            e_loss = torch.stack(edge_losses).mean()
            total_loss = total_loss + weights["edge_policy"] * e_loss
            metrics["edge_loss"] = float(e_loss.detach().item())
        if edge_val_losses:
            ev_loss = torch.stack(edge_val_losses).mean()
            total_loss = total_loss + weights["value_mse"] * ev_loss
            metrics["edge_value_loss"] = float(ev_loss.detach().item())

    if "value_input_ids" in batch and batch["value_input_ids"].numel() > 0:
        v_ids = batch["value_input_ids"].to(device)
        v_mask = v_ids.ne(0)
        out_v = model(v_ids, attention_mask=v_mask, is_causal=False)
        v_targ = batch["value_targets"].to(device=device, dtype=torch.float32).view(-1, 1)
        v_loss = F.mse_loss(out_v.value.float(), v_targ)
        total_loss = total_loss + weights["value_mse"] * v_loss
        metrics["value_loss"] = float(v_loss.detach().item())

    metrics["total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics
