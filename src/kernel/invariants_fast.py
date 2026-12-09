"""Tier-1 polynomial-time vectorized graph invariants with LRU caching."""

from __future__ import annotations

import math
from functools import lru_cache

import networkx as nx
import numpy as np
import scipy.linalg
import scipy.sparse.csgraph

TIER1_TOKENS: tuple[str, ...] = (
    "N",
    "M",
    "D_MAX",
    "D_MIN",
    "D_AVG",
    "LAM_1",
    "LAM_2",
    "LAM_N",
    "MU_2",
    "MU_N",
    "ENERGY",
    "SPEC_GAP",
    "DIAM",
    "RAD",
    "WIENER",
    "RANDIC",
    "HARMONIC",
    "ZAGREB_1",
    "MATCHING",
    "TRIANGLES",
)


def _validate_connected_simple_graph(G: nx.Graph) -> None:
    if G.is_directed():
        raise ValueError("Graph must be undirected")
    if nx.number_of_selfloops(G) > 0:
        raise ValueError("Graph must be loopless (simple)")
    if G.number_of_nodes() < 3:
        raise ValueError(f"Graph must have at least 3 vertices, got {G.number_of_nodes()}")
    if not nx.is_connected(G):
        raise ValueError("Graph must be connected")


def _compute_from_graph(G: nx.Graph) -> dict[str, float]:
    n = G.number_of_nodes()
    A = nx.to_numpy_array(G, dtype=np.float64)
    deg = A.sum(axis=1)
    m = round(float(deg.sum()) / 2.0)

    d_max = float(deg.max())
    d_min = float(deg.min())
    d_avg = float(2.0 * m / n)

    adj_eigs = scipy.linalg.eigvalsh(A)
    lam_1 = float(adj_eigs[-1])
    lam_2 = float(adj_eigs[-2])
    lam_n = float(adj_eigs[0])

    L = np.diag(deg) - A
    lap_eigs = scipy.linalg.eigvalsh(L)
    mu_2 = float(lap_eigs[1])
    mu_n = float(lap_eigs[-1])

    energy = float(np.abs(adj_eigs).sum())
    spec_gap = float(lam_1 - lam_2)

    dist = scipy.sparse.csgraph.shortest_path(A, unweighted=True, directed=False)
    ecc = dist.max(axis=1)
    diam = float(ecc.max())
    rad = float(ecc.min())
    wiener = float(0.5 * dist.sum())

    rows, cols = np.triu_indices(n, k=1)
    edge_mask = A[rows, cols] > 0.0
    u_deg = deg[rows[edge_mask]]
    v_deg = deg[cols[edge_mask]]
    randic = float(np.sum(1.0 / np.sqrt(u_deg * v_deg)))
    harmonic = float(np.sum(2.0 / (u_deg + v_deg)))

    zagreb_1 = float(np.dot(deg, deg))
    matching = float(len(nx.max_weight_matching(G, maxcardinality=True)))
    triangles = float(np.round(np.sum(adj_eigs**3) / 6.0))

    result = {
        "N": float(n),
        "M": float(m),
        "D_MAX": d_max,
        "D_MIN": d_min,
        "D_AVG": d_avg,
        "LAM_1": lam_1,
        "LAM_2": lam_2,
        "LAM_N": lam_n,
        "MU_2": mu_2,
        "MU_N": mu_n,
        "ENERGY": energy,
        "SPEC_GAP": spec_gap,
        "DIAM": diam,
        "RAD": rad,
        "WIENER": wiener,
        "RANDIC": randic,
        "HARMONIC": harmonic,
        "ZAGREB_1": zagreb_1,
        "MATCHING": matching,
        "TRIANGLES": triangles,
    }
    for k, v in result.items():
        if not math.isfinite(v):
            raise ValueError(f"Non-finite Tier-1 invariant {k}={v}")
    return result


@lru_cache(maxsize=50000)
def _compute_tier1_by_g6(g6_bytes: bytes) -> dict[str, float]:
    G = nx.from_graph6_bytes(g6_bytes)
    return _compute_from_graph(G)


def compute_tier1_uncached(G: nx.Graph) -> dict[str, float]:
    """Compute all 20 Tier-1 invariants without using the LRU cache."""
    _validate_connected_simple_graph(G)
    return _compute_from_graph(G)


def compute_tier1(G: nx.Graph) -> dict[str, float]:
    """Compute all 20 Tier-1 invariants, cached by canonical graph6 bytes."""
    _validate_connected_simple_graph(G)
    g6_bytes = nx.to_graph6_bytes(G, header=False).strip()
    return dict(_compute_tier1_by_g6(g6_bytes))


def clear_tier1_cache() -> None:
    """Clear the Tier-1 LRU cache."""
    _compute_tier1_by_g6.cache_clear()
