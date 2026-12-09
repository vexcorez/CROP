"""Unit tests and throughput benchmark for Tier-1/Tier-2 invariants and predicates."""

from __future__ import annotations

import time

import networkx as nx
import numpy as np
import pytest

from src.kernel.invariants_exact import (
    compute_alpha,
    compute_chi,
    compute_dom,
    compute_omega,
    compute_tier2,
    compute_zero_force,
)
from src.kernel.invariants_fast import compute_tier1, compute_tier1_uncached
from src.kernel.predicates import check_predicate

TIER1_REFERENCE = [
    (
        nx.complete_graph(5),
        {
            "N": 5,
            "M": 10,
            "LAM_1": 4.0,
            "LAM_2": -1.0,
            "LAM_N": -1.0,
            "MU_2": 5.0,
            "ENERGY": 8.0,
            "DIAM": 1.0,
            "RAD": 1.0,
            "RANDIC": 2.5,
            "HARMONIC": 2.5,
            "ZAGREB_1": 80.0,
            "MATCHING": 2.0,
            "TRIANGLES": 10.0,
        },
    ),
    (
        nx.complete_bipartite_graph(3, 3),
        {
            "N": 6,
            "M": 9,
            "LAM_1": 3.0,
            "LAM_2": 0.0,
            "LAM_N": -3.0,
            "MU_2": 3.0,
            "ENERGY": 6.0,
            "DIAM": 2.0,
            "RAD": 2.0,
            "RANDIC": 3.0,
            "HARMONIC": 3.0,
            "ZAGREB_1": 54.0,
            "MATCHING": 3.0,
            "TRIANGLES": 0.0,
        },
    ),
    (
        nx.petersen_graph(),
        {
            "N": 10,
            "M": 15,
            "LAM_1": 3.0,
            "LAM_2": 1.0,
            "LAM_N": -2.0,
            "MU_2": 2.0,
            "ENERGY": 16.0,
            "DIAM": 2.0,
            "RAD": 2.0,
            "RANDIC": 5.0,
            "HARMONIC": 5.0,
            "ZAGREB_1": 90.0,
            "MATCHING": 5.0,
            "TRIANGLES": 0.0,
        },
    ),
    (
        nx.cycle_graph(6),
        {
            "N": 6,
            "M": 6,
            "LAM_1": 2.0,
            "LAM_2": 1.0,
            "LAM_N": -2.0,
            "MU_2": 1.0,
            "ENERGY": 8.0,
            "DIAM": 3.0,
            "RAD": 3.0,
            "RANDIC": 3.0,
            "HARMONIC": 3.0,
            "ZAGREB_1": 24.0,
            "MATCHING": 3.0,
            "TRIANGLES": 0.0,
        },
    ),
]


@pytest.mark.parametrize("graph,expected", TIER1_REFERENCE)
def test_tier1_reference_vectors(graph: nx.Graph, expected: dict[str, float]) -> None:
    """Verify Tier-1 invariants against Section 4.2 reference table within 1e-9."""
    vals = compute_tier1(graph)
    for k, exp_val in expected.items():
        assert vals[k] == pytest.approx(exp_val, abs=1e-9), f"Mismatch for {k}"


TIER2_REFERENCE = [
    (nx.complete_graph(5), {"ALPHA": 1, "OMEGA": 5, "CHI": 5, "DOM": 1, "ZERO_FORCE": 4}),
    (nx.complete_bipartite_graph(3, 3), {"ALPHA": 3, "OMEGA": 2, "CHI": 2, "DOM": 2, "ZERO_FORCE": 4}),
    (nx.petersen_graph(), {"ALPHA": 4, "OMEGA": 2, "CHI": 3, "DOM": 3, "ZERO_FORCE": 5}),
    (nx.path_graph(6), {"ALPHA": 3, "OMEGA": 2, "CHI": 2, "DOM": 2, "ZERO_FORCE": 1}),
    (nx.cycle_graph(6), {"ALPHA": 3, "OMEGA": 2, "CHI": 2, "DOM": 2, "ZERO_FORCE": 2}),
]


@pytest.mark.parametrize("graph,expected", TIER2_REFERENCE)
def test_tier2_reference_vectors(graph: nx.Graph, expected: dict[str, int]) -> None:
    """Verify Tier-2 exact solvers against Section 4.3 reference table."""
    vals = compute_tier2(graph)
    assert vals == expected


def test_tier2_size_guard() -> None:
    """Graphs with n > 28 return None cleanly."""
    g29 = nx.path_graph(29)
    assert compute_alpha(g29) is None
    assert compute_omega(g29) is None
    assert compute_chi(g29) is None
    assert compute_dom(g29) is None
    assert compute_zero_force(g29) is None


def test_predicates() -> None:
    """Verify all 8 CLASS_* predicates on canonical graphs."""
    p5 = nx.path_graph(5)
    c6 = nx.cycle_graph(6)
    k33 = nx.complete_bipartite_graph(3, 3)
    pet = nx.petersen_graph()
    k13 = nx.star_graph(3)

    assert check_predicate(p5, "CLASS_CONN")
    assert check_predicate(p5, "CLASS_TREE")
    assert check_predicate(p5, "CLASS_BIP")
    assert not check_predicate(p5, "CLASS_REG")

    assert check_predicate(c6, "CLASS_REG")
    assert check_predicate(c6, "CLASS_TRIFREE")
    assert check_predicate(c6, "CLASS_CLAWFREE")
    assert check_predicate(c6, "CLASS_PLANAR")

    assert check_predicate(pet, "CLASS_CUBIC")
    assert not check_predicate(pet, "CLASS_PLANAR")
    assert not check_predicate(k33, "CLASS_PLANAR")
    assert not check_predicate(k13, "CLASS_CLAWFREE")


def test_tier1_throughput_1000_graphs() -> None:
    """Benchmark uncached Tier-1 throughput on 1,000 random connected 20-vertex graphs."""
    rng = np.random.default_rng(12345)
    graphs: list[nx.Graph] = []
    while len(graphs) < 1000:
        seed = int(rng.integers(0, 2**31 - 1))
        g = nx.erdos_renyi_graph(20, 0.25, seed=seed)
        if nx.is_connected(g):
            graphs.append(g)

    t0 = time.perf_counter()
    for g in graphs:
        compute_tier1_uncached(g)
    elapsed = time.perf_counter() - t0
    gps = len(graphs) / elapsed
    print(f"\nTier-1 uncached throughput (n=20, 1000 graphs): {gps:.1f} graphs/sec ({elapsed:.3f}s)")
    assert gps > 100.0
