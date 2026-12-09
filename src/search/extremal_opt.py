"""Pillar 3: Extremal graph boundary pusher, constant tightener, and invariant saliency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from src.dsl.ast_nodes import ConjectureSpec, ExprNode
from src.dsl.tokenizer import canonicalize
from src.kernel.evaluator import evaluate_batch
from src.kernel.invariants_fast import TIER1_TOKENS, compute_tier1
from src.search.ce_refuter import sample_class_graph

_CONSTANT_DECREMENT = {
    "C_6": "C_5",
    "C_5": "C_4",
    "C_4": "C_3",
    "C_3": "C_2",
    "C_2": "C_1",
    "C_THREEHALVES": "C_1",
    "C_1": "C_HALF",
    "C_TWOTHIRDS": "C_HALF",
    "C_HALF": "C_THIRD",
    "C_THIRD": "C_QUARTER",
    "C_QUARTER": "C_0",
}


@dataclass(frozen=True)
class ExtremalResult:
    """Output of extremal optimization and saliency probing."""

    top_graphs: list[dict[str, Any]]
    best_margin: float
    tightened_spec: ConjectureSpec | None
    saliency_ranking: list[tuple[str, float]]


def _decrement_rhs_constant(node: ExprNode) -> tuple[ExprNode, bool]:
    if node.token in _CONSTANT_DECREMENT:
        return ExprNode(_CONSTANT_DECREMENT[node.token]), True
    if node.token == "ADD" and len(node.children) == 2:
        left, changed = _decrement_rhs_constant(node.children[0])
        if changed:
            return canonicalize(ExprNode("ADD", (left, node.children[1]))), True
        right, changed = _decrement_rhs_constant(node.children[1])
        if changed:
            return canonicalize(ExprNode("ADD", (node.children[0], right))), True
    return node, False


def propose_tightened_conjecture(spec: ConjectureSpec) -> ConjectureSpec | None:
    """Propose a strictly tighter inequality by decrementing additive RHS constants."""
    if spec.relation not in {"LEQ", "LT"}:
        return None
    new_rhs, changed = _decrement_rhs_constant(spec.rhs)
    if not changed:
        new_rhs = canonicalize(ExprNode("SUB", (spec.rhs, ExprNode("C_HALF"))))
    if new_rhs == spec.lhs or new_rhs == spec.rhs:
        return None
    return ConjectureSpec(
        graph_class=spec.graph_class,
        relation=spec.relation,
        lhs=spec.lhs,
        rhs=new_rhs,
    )


class ExtremalOptimizer:
    """Collects near-extremal graphs, proposes tighter bounds, and ranks invariant saliency."""

    def __init__(
        self,
        top_k: int = 10,
        sharpness_threshold: float = 0.05,
        saliency_samples: int = 128,
        generations: int = 8,
        population_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.top_k = top_k
        self.sharpness_threshold = sharpness_threshold
        self.saliency_samples = saliency_samples
        self.generations = generations
        self.population_size = population_size
        self.rng = np.random.default_rng(seed)

    def _compute_saliency(
        self,
        graphs: list[nx.Graph],
        margins: list[float],
    ) -> list[tuple[str, float]]:
        """Rank Tier-1 invariants driving the residual gap RHS - LHS."""
        if len(graphs) < 8:
            return []
        use_n = min(len(graphs), self.saliency_samples)
        feats: list[list[float]] = []
        gaps = np.array([-m for m in margins[:use_n]], dtype=np.float64)

        for g in graphs[:use_n]:
            inv = compute_tier1(g)
            feats.append([inv[tok] for tok in TIER1_TOKENS])

        X = np.array(feats, dtype=np.float64)
        y = gaps - np.mean(gaps)
        y_std = float(np.std(y))
        if y_std < 1e-12:
            return [(tok, 0.0) for tok in TIER1_TOKENS[:5]]
        y = y / y_std

        x_mean = np.mean(X, axis=0)
        x_std = np.std(X, axis=0)
        x_std_safe = np.where(x_std > 1e-12, x_std, 1.0)
        X_norm = (X - x_mean) / x_std_safe
        X_norm[:, x_std <= 1e-12] = 0.0

        # Ridge regression for standardized sensitivity weights
        gram = X_norm.T @ X_norm + 1e-2 * np.eye(X_norm.shape[1])
        coef = np.linalg.solve(gram, X_norm.T @ y)
        ranking = sorted(
            [(tok, float(abs(c))) for tok, c in zip(TIER1_TOKENS, coef, strict=True)],
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranking

    def optimize(
        self,
        spec: ConjectureSpec,
        order: int = 10,
        seed_graphs: list[nx.Graph] | None = None,
    ) -> ExtremalResult:
        """Search for near-extremal graphs and analyze residual gap saliency."""
        p_mat = np.full((order, order), 0.45, dtype=np.float64)
        np.fill_diagonal(p_mat, 0.0)

        best_by_g6: dict[str, tuple[float, nx.Graph]] = {}
        all_graphs: list[nx.Graph] = []
        all_margins: list[float] = []

        if seed_graphs:
            seed_res = evaluate_batch(spec, seed_graphs, eps=1e-7)
            for g, r in zip(seed_graphs, seed_res, strict=True):
                if r.valid and not r.is_counterexample:
                    g6 = nx.to_graph6_bytes(g, header=False).decode("ascii").strip()
                    best_by_g6[g6] = (r.margin, g)
                    all_graphs.append(g)
                    all_margins.append(r.margin)

        for gen in range(self.generations):
            pop: list[nx.Graph] = []
            if gen == 0 and spec.graph_class == "CLASS_CONN":
                pop.extend([nx.complete_graph(order), nx.cycle_graph(order), nx.path_graph(order), nx.star_graph(order - 1)])
            while len(pop) < self.population_size:
                pop.append(sample_class_graph(p_mat, spec.graph_class, self.rng))

            results = evaluate_batch(spec, pop, eps=1e-7)
            valid_scored: list[tuple[float, nx.Graph]] = []
            for g, r in zip(pop, results, strict=True):
                if r.valid and not r.is_counterexample:
                    g6 = nx.to_graph6_bytes(g, header=False).decode("ascii").strip()
                    if g6 not in best_by_g6:
                        best_by_g6[g6] = (r.margin, g)
                    valid_scored.append((r.margin, g))
                    all_graphs.append(g)
                    all_margins.append(r.margin)

            if not valid_scored:
                continue
            # Maximize -|margin| (push margin closest to 0 from below)
            valid_scored.sort(key=lambda pair: -abs(pair[0]), reverse=True)
            k_elite = max(1, len(valid_scored) // 10)
            matching = [
                nx.to_numpy_array(g, dtype=np.float64)
                for _, g in valid_scored[:k_elite]
                if g.number_of_nodes() == order
            ]
            if matching:
                elite_mean = np.mean(matching, axis=0)
                p_mat = 0.35 * p_mat + 0.65 * elite_mean
                p_mat = 0.95 * p_mat + 0.05 * 0.5
                p_mat = 0.5 * (p_mat + p_mat.T)
                np.fill_diagonal(p_mat, 0.0)

        sorted_extremal = sorted(best_by_g6.items(), key=lambda kv: abs(kv[1][0]))[: self.top_k]
        top_graphs = []
        for g6, (margin, g) in sorted_extremal:
            nodes = list(g.nodes())
            idx = {u: i for i, u in enumerate(nodes)}
            edges = [[idx[u], idx[v]] for u, v in g.edges()]
            top_graphs.append(
                {
                    "graph6": g6,
                    "num_nodes": g.number_of_nodes(),
                    "margin": float(margin),
                    "edges": edges,
                }
            )

        best_margin = max((m for _, (m, _) in sorted_extremal), default=-1.0)
        tightened = (
            propose_tightened_conjecture(spec)
            if best_margin < -self.sharpness_threshold
            else None
        )
        saliency = self._compute_saliency(all_graphs, all_margins)
        return ExtremalResult(
            top_graphs=top_graphs,
            best_margin=float(best_margin),
            tightened_spec=tightened,
            saliency_ranking=saliency,
        )
