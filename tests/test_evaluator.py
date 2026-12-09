"""Unit tests for the fast evaluator, 500-graph screening battery, and 50-digit audit gate."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from src.dsl.ast_nodes import ConjectureSpec, ExprNode
from src.dsl.tokenizer import parse_relation_prefix
from src.kernel.evaluator import (
    audit_counterexample,
    build_screening_battery,
    evaluate_batch,
    evaluate_graph,
)

TARGETS_PATH = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"


def _load_targets() -> dict[str, ConjectureSpec]:
    with TARGETS_PATH.open("r", encoding="utf-8") as f:
        entries = json.load(f)["conjectures"]
    return {
        e["id"]: parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"])
        for e in entries
    }


def test_screening_battery_size_and_benchmark_true() -> None:
    """All benchmark_true targets have 0 violations across the 500-graph battery."""
    battery = build_screening_battery(seed=42, target_size=500)
    assert len(battery) == 500

    targets = _load_targets()
    for tid, spec in targets.items():
        if not tid.startswith("T"):
            continue
        results = evaluate_batch(spec, battery)
        assert all(r.valid for r in results), f"{tid} produced invalid evaluation"
        violations = [r for r in results if r.is_counterexample]
        assert len(violations) == 0, f"{tid} had {len(violations)} violations on screening battery"


def test_refutation_r01_k4_and_audit() -> None:
    """R01_spec_sqrt_m is refuted on K_4 and passes 50-digit mpmath audit."""
    targets = _load_targets()
    r01 = targets["R01_spec_sqrt_m"]
    k4 = nx.complete_graph(4)

    res = evaluate_graph(r01, k4)
    assert res.valid
    assert res.is_counterexample
    assert res.margin == pytest.approx(3.0 - 6.0**0.5, abs=1e-9)

    verdict = audit_counterexample(r01, k4)
    assert verdict.verified
    assert float(verdict.margin_50dp) > 1e-9


def test_refutation_r02_star_k15_and_audit() -> None:
    """R02_spec_avg_plus_half is refuted on K_{1,5} and passes 50-digit mpmath audit."""
    targets = _load_targets()
    r02 = targets["R02_spec_avg_plus_half"]
    k15 = nx.star_graph(5)

    res = evaluate_graph(r02, k15)
    assert res.valid
    assert res.is_counterexample

    verdict = audit_counterexample(r02, k15)
    assert verdict.verified
    assert float(verdict.margin_50dp) > 1e-9


def test_domain_error_guards() -> None:
    """Division by zero, negative sqrt, and non-positive log return valid=False cleanly."""
    c6 = nx.cycle_graph(6)  # TRIANGLES == 0, LAM_N == -2

    div_zero = ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("DIV", (ExprNode("N"), ExprNode("TRIANGLES"))), ExprNode("N"))
    r1 = evaluate_graph(div_zero, c6)
    assert not r1.valid
    assert not r1.is_counterexample

    neg_sqrt = ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("SQRT", (ExprNode("LAM_N"),)), ExprNode("N"))
    r2 = evaluate_graph(neg_sqrt, c6)
    assert not r2.valid

    zero_log = ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("LOG", (ExprNode("TRIANGLES"),)), ExprNode("N"))
    r3 = evaluate_graph(zero_log, c6)
    assert not r3.valid
