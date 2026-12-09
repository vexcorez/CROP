"""Unit tests for CE-RL refuter, extremal optimizer, and PUCT MCTS prover (src/search/)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.dsl.ast_nodes import ConjectureSpec
from src.dsl.tokenizer import parse_relation_prefix
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.search.ce_refuter import CERefuter
from src.search.extremal_opt import ExtremalOptimizer
from src.search.mcts_prover import MCTSProver

MODEL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_20m.yaml"
TARGETS_PATH = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"


def _load_targets() -> dict[str, ConjectureSpec]:
    with TARGETS_PATH.open("r", encoding="utf-8") as f:
        entries = json.load(f)["conjectures"]
    return {
        e["id"]: parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"])
        for e in entries
    }


def test_ce_refuter_refutes_r01_and_r02_on_cpu() -> None:
    """With an untrained random-init model, CERefuter refutes R01 and R02 within 10 gens."""
    torch.manual_seed(42)
    model = CROPTransformer(CROPModelConfig.from_yaml(MODEL_CONFIG_PATH))
    targets = _load_targets()

    refuter = CERefuter(
        model=model,
        device="cpu",
        population_size=64,
        generations_per_order=10,
        seed=42,
    )

    res_r01 = refuter.refute(targets["R01_spec_sqrt_m"], node_schedule=[4, 6, 8], max_generations=10)
    assert res_r01.refuted
    assert res_r01.audit_verdict is not None and res_r01.audit_verdict.verified
    assert res_r01.generations_used <= 10

    res_r02 = refuter.refute(targets["R02_spec_avg_plus_half"], node_schedule=[6, 8], max_generations=10)
    assert res_r02.refuted
    assert res_r02.audit_verdict is not None and res_r02.audit_verdict.verified
    assert res_r02.generations_used <= 10


def test_mcts_prover_closes_t01_and_t02_within_64_simulations() -> None:
    """With an untrained random-init model, MCTSProver closes T01 and T02 within 64 sims."""
    torch.manual_seed(42)
    model = CROPTransformer(CROPModelConfig.from_yaml(MODEL_CONFIG_PATH))
    targets = _load_targets()

    prover = MCTSProver(model=model, device="cpu", c_puct=1.5, max_depth=8, seed=42)

    res_t01 = prover.prove(targets["T01_rayleigh_handshake"], simulations=64)
    assert res_t01.proved
    assert res_t01.tactics[-1] == "TAC_CLOSE_DOMAIN"
    assert res_t01.simulations <= 64

    res_t02 = prover.prove(targets["T02_wilf_delta"], simulations=64)
    assert res_t02.proved
    assert res_t02.tactics[-1] == "TAC_CLOSE_DOMAIN"
    assert res_t02.simulations <= 64


def test_extremal_optimizer_collects_sharp_graphs_and_saliency() -> None:
    """ExtremalOptimizer finds sharp extremal graphs (margin ~ 0) and ranks invariants."""
    targets = _load_targets()
    opt = ExtremalOptimizer(top_k=5, generations=3, population_size=32, seed=42)
    res = opt.optimize(targets["T01_rayleigh_handshake"], order=6)
    assert len(res.top_graphs) > 0
    assert abs(res.best_margin) <= 1e-6
    assert len(res.saliency_ranking) > 0
