"""Tier-2 exact NP-hard graph invariant solvers with strict size and timeout guards."""

from __future__ import annotations

import time
from collections.abc import Sequence

import networkx as nx
import numpy as np
from pysat.solvers import Glucose4
from scipy.optimize import Bounds, LinearConstraint, milp

MAX_TIER2_N = 28

TIER2_TOKENS: tuple[str, ...] = (
    "ALPHA",
    "OMEGA",
    "CHI",
    "DOM",
    "ZERO_FORCE",
)


def _check_size_and_simple(G: nx.Graph) -> list | None:
    if G.is_directed() or nx.number_of_selfloops(G) > 0:
        return None
    n = G.number_of_nodes()
    if n < 1 or n > MAX_TIER2_N:
        return None
    return list(G.nodes())


def compute_alpha(G: nx.Graph, timeout_sec: float = 2.0) -> int | None:
    """Exact independence number alpha(G) via 0-1 MILP."""
    nodes = _check_size_and_simple(G)
    if nodes is None:
        return None
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    edges = list(G.edges())
    if not edges:
        return n

    c = -np.ones(n, dtype=np.float64)
    A = np.zeros((len(edges), n), dtype=np.float64)
    for r, (u, v) in enumerate(edges):
        A[r, idx[u]] = 1.0
        A[r, idx[v]] = 1.0
    constraints = LinearConstraint(A, -np.inf, np.ones(len(edges), dtype=np.float64))
    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"time_limit": float(timeout_sec)},
    )
    if not res.success or res.x is None:
        return None
    return round(float(np.sum(res.x)))


def compute_omega(G: nx.Graph, timeout_sec: float = 2.0) -> int | None:
    """Exact clique number omega(G) via Bron-Kerbosch with timeout guard."""
    nodes = _check_size_and_simple(G)
    if nodes is None:
        return None
    deadline = time.perf_counter() + timeout_sec
    best = 0
    for clique in nx.find_cliques(G):
        best = max(best, len(clique))
        if time.perf_counter() > deadline:
            return None
    return best


def _is_k_colorable(
    n: int,
    edges: list[tuple[int, int]],
    k: int,
    deadline: float,
    clique_indices: list[int] | None = None,
) -> bool | None:
    """Encode k-coloring as CNF and solve with Glucose4. Returns None on timeout."""
    if k <= 0:
        return False
    if k >= n:
        return True
    # Variable v*k + c + 1 represents vertex v has color c (0 <= v < n, 0 <= c < k)
    with Glucose4() as solver:
        for v in range(n):
            base = v * k + 1
            solver.add_clause([base + c for c in range(k)])
            for c1 in range(k):
                for c2 in range(c1 + 1, k):
                    solver.add_clause([-(base + c1), -(base + c2)])
        if clique_indices:
            # Symmetry breaking: fix distinct colors 0..len(clique)-1 on a max clique
            for color_idx, v_idx in enumerate(clique_indices):
                if color_idx < k:
                    solver.add_clause([v_idx * k + color_idx + 1])
        for u, v in edges:
            bu = u * k + 1
            bv = v * k + 1
            for c in range(k):
                solver.add_clause([-(bu + c), -(bv + c)])
        if time.perf_counter() > deadline:
            return None
        return bool(solver.solve())


def compute_chi(G: nx.Graph, timeout_sec: float = 2.0) -> int | None:
    """Exact chromatic number chi(G) via binary search + Glucose4 SAT solver."""
    nodes = _check_size_and_simple(G)
    if nodes is None:
        return None
    deadline = time.perf_counter() + timeout_sec
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in G.edges()]
    if not edges:
        return 1

    max_clique: list = []
    for clique in nx.find_cliques(G):
        if len(clique) > len(max_clique):
            max_clique = clique
        if time.perf_counter() > deadline:
            return None
    omega = len(max_clique)
    clique_indices = [idx[u] for u in max_clique]

    delta = max(dict(G.degree()).values())
    lo = omega
    hi = min(n, delta + 1)

    ans = hi
    while lo <= hi:
        if time.perf_counter() > deadline:
            return None
        mid = (lo + hi) // 2
        sat = _is_k_colorable(n, edges, mid, deadline, clique_indices=clique_indices)
        if sat is None:
            return None
        if sat:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


def compute_dom(G: nx.Graph, timeout_sec: float = 2.0) -> int | None:
    """Exact domination number gamma(G) via 0-1 MILP."""
    nodes = _check_size_and_simple(G)
    if nodes is None:
        return None
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}

    c = np.ones(n, dtype=np.float64)
    A = np.eye(n, dtype=np.float64)
    for u, v in G.edges():
        iu, iv = idx[u], idx[v]
        A[iu, iv] = 1.0
        A[iv, iu] = 1.0
    constraints = LinearConstraint(A, np.ones(n, dtype=np.float64), np.inf)
    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"time_limit": float(timeout_sec)},
    )
    if not res.success or res.x is None:
        return None
    return round(float(np.sum(res.x)))


def compute_zero_force(G: nx.Graph, timeout_sec: float = 2.0) -> int | None:
    """Exact zero forcing number Z(G) via bitmask iterative deepening with propagation closure."""
    nodes = _check_size_and_simple(G)
    if nodes is None:
        return None
    n = len(nodes)
    if n == 1:
        return 1

    idx = {u: i for i, u in enumerate(nodes)}
    adj_mask = [0] * n
    for u, v in G.edges():
        iu, iv = idx[u], idx[v]
        adj_mask[iu] |= 1 << iv
        adj_mask[iv] |= 1 << iu

    full_mask = (1 << n) - 1
    min_deg = min(adj_mask[i].bit_count() for i in range(n))
    deadline = time.perf_counter() + timeout_sec
    timed_out = False

    def propagate(blue: int) -> int:
        changed = True
        while changed:
            changed = False
            b = blue
            while b:
                lsb = b & -b
                v = lsb.bit_length() - 1
                b ^= lsb
                white_nbrs = adj_mask[v] & ~blue
                if white_nbrs and (white_nbrs & (white_nbrs - 1)) == 0:
                    blue |= white_nbrs
                    changed = True
        return blue

    def search(start_idx: int, remaining: int, chosen_mask: int) -> bool:
        nonlocal timed_out
        if time.perf_counter() > deadline:
            timed_out = True
            return False
        if remaining == 0:
            return propagate(chosen_mask) == full_mask
        # Prune if not enough vertices left
        if n - start_idx < remaining:
            return False
        for i in range(start_idx, n - remaining + 1):
            if search(i + 1, remaining - 1, chosen_mask | (1 << i)):
                return True
            if timed_out:
                return False
        return False

    for k in range(max(1, min_deg), n):
        if search(0, k, 0):
            return k
        if timed_out:
            return None
    return n


_SOLVERS = {
    "ALPHA": compute_alpha,
    "OMEGA": compute_omega,
    "CHI": compute_chi,
    "DOM": compute_dom,
    "ZERO_FORCE": compute_zero_force,
}


def compute_tier2(
    G: nx.Graph,
    tokens: Sequence[str] | None = None,
    timeout_sec: float = 2.0,
) -> dict[str, int | None]:
    """Compute requested Tier-2 exact invariants with per-invariant timeout guard."""
    target_tokens = TIER2_TOKENS if tokens is None else tokens
    out: dict[str, int | None] = {}
    for tok in target_tokens:
        solver = _SOLVERS.get(tok)
        if solver is None:
            raise ValueError(f"Unknown Tier-2 invariant token: {tok!r}")
        out[tok] = solver(G, timeout_sec=timeout_sec)
    return out
