"""Unit tests for the 20M CROP Transformer (src/model/)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.dsl.tokenizer import encode_conjecture, load_vocab, parse_relation_prefix
from src.model.transformer import (
    CROPModelConfig,
    CROPTransformer,
    compute_multitask_loss,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_20m.yaml"


def test_parameter_count_and_dynamic_vocab() -> None:
    """Model loads vocab_size dynamically and parameter count is within [18.5M, 21.5M]."""
    cfg = CROPModelConfig.from_yaml(CONFIG_PATH)
    expected_vocab_size = len(load_vocab()["tokens"])
    assert cfg.vocab_size == expected_vocab_size

    model = CROPTransformer(cfg)
    n_params = model.count_parameters()
    print(f"\nCROPTransformer exact parameter count: {n_params:,}")
    assert 18_500_000 <= n_params <= 21_500_000


@pytest.mark.parametrize("use_bf16", [False, True])
def test_forward_backward_all_four_modes(use_bf16: bool) -> None:
    """Forward and backward passes succeed with finite gradients across all 4 modes."""
    torch.manual_seed(42)
    cfg = CROPModelConfig.from_yaml(CONFIG_PATH)
    model = CROPTransformer(cfg)
    model.train()

    spec = parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"])
    ids_conj = encode_conjecture(spec, mode="CONJECTURE")
    ids_dis = encode_conjecture(spec, mode="DISPROVE")
    ids_ext = encode_conjecture(spec, mode="EXTREMAL")
    ids_prv = encode_conjecture(spec, mode="PROVE")

    max_len = max(len(ids_conj), len(ids_dis), len(ids_ext), len(ids_prv))

    def _pad(seq: list[int]) -> list[int]:
        return seq + [0] * (max_len - len(seq))

    adj_5 = torch.zeros((1, 5, 5), dtype=torch.float32)
    adj_5[0, 0, 1] = adj_5[0, 1, 0] = 1.0

    batch = {
        "lm_input_ids": torch.tensor([_pad(ids_conj)], dtype=torch.long),
        "prove_input_ids": torch.tensor([_pad(ids_prv)], dtype=torch.long),
        "tactic_targets": torch.tensor([1], dtype=torch.long),
        "prove_values": torch.tensor([1.0], dtype=torch.float32),
        "edge_batches": [
            {
                "input_ids": torch.tensor([_pad(ids_dis), _pad(ids_ext)], dtype=torch.long),
                "adj_target": adj_5.repeat(2, 1, 1),
                "num_nodes": 5,
                "values": torch.tensor([-1.0, 0.5], dtype=torch.float32),
            }
        ],
    }

    model.zero_grad()
    if use_bf16:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            loss, metrics = compute_multitask_loss(model, batch)
    else:
        loss, metrics = compute_multitask_loss(model, batch)

    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())

    loss.backward()
    has_grad = False
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            has_grad = True
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
    assert has_grad


@pytest.mark.parametrize("n_nodes", [5, 12, 24])
def test_edge_policy_head_symmetry_and_zero_diag(n_nodes: int) -> None:
    """EdgePolicyHead outputs strictly symmetric logits with zero diagonal."""
    torch.manual_seed(7)
    cfg = CROPModelConfig.from_yaml(CONFIG_PATH)
    model = CROPTransformer(cfg)
    model.eval()

    spec = parse_relation_prefix(["LEQ", "LAM_1", "SQRT", "M"])
    ids = torch.tensor([encode_conjecture(spec, mode="DISPROVE")], dtype=torch.long)

    with torch.no_grad():
        out = model(ids, is_causal=False, num_nodes=n_nodes)
    assert out.edge_logits is not None
    logits = out.edge_logits[0]
    assert logits.shape == (n_nodes, n_nodes)
    assert torch.allclose(logits, logits.T, atol=1e-6)
    assert torch.allclose(torch.diagonal(logits), torch.zeros(n_nodes), atol=1e-7)
