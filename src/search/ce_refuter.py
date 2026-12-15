"""Pillar 2: Neural-guided Deep Cross-Entropy RL counterexample hunter."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import torch

from src.dsl.ast_nodes import ConjectureSpec
from src.dsl.generator import uses_tier2
from src.dsl.tokenizer import encode_conjecture
from src.kernel.evaluator import AuditVerdict, audit_counterexample, evaluate_batch


@dataclass(frozen=True)
class RefuteResult:
    """Result of running CERefuter against a conjecture."""

    refuted: bool
    graph: nx.Graph | None = None
    graph6: str | None = None
    margin: float = float("-inf")
    audit_verdict: AuditVerdict | None = None
    generations_used: int = 0


def _bridge_components(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Deterministically connect components with random inter-component edges."""
    if nx.is_connected(G):
        return G
    comps = [list(c) for c in nx.connected_components(G)]
    for i in range(len(comps) - 1):
        u = int(comps[i][int(rng.integers(0, len(comps[i])))])
        v = int(comps[i + 1][int(rng.integers(0, len(comps[i + 1])))])
        G.add_edge(u, v)
    return G


def sample_class_graph(
    prob_matrix: np.ndarray,
    graph_class: str,
    rng: np.random.Generator,
) -> nx.Graph:
    """Sample a simple connected graph of order n preserving the target CLASS_* predicate."""
    n = prob_matrix.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))

    if graph_class == "CLASS_TREE":
        K = nx.Graph()
        K.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                w = float(prob_matrix[i, j]) + float(rng.uniform(0.0, 0.25))
                K.add_edge(i, j, weight=w)
        return nx.maximum_spanning_tree(K)

    if graph_class == "CLASS_BIP":
        split = int(rng.integers(1, n))
        perm = rng.permutation(n)
        part_a = [int(x) for x in perm[:split]]
        part_b = [int(x) for x in perm[split:]]
        for u in part_a:
            for v in part_b:
                if rng.random() < float(prob_matrix[u, v]):
                    G.add_edge(u, v)
        if not nx.is_connected(G):
            comps = [set(c) for c in nx.connected_components(G)]
            set_a = set(part_a)
            for i in range(len(comps) - 1):
                c1, c2 = comps[i], comps[i + 1]
                c1_a = [v for v in c1 if v in set_a]
                c1_b = [v for v in c1 if v not in set_a]
                c2_a = [v for v in c2 if v in set_a]
                c2_b = [v for v in c2 if v not in set_a]
                if c1_a and c2_b:
                    G.add_edge(int(rng.choice(c1_a)), int(rng.choice(c2_b)))
                elif c1_b and c2_a:
                    G.add_edge(int(rng.choice(c1_b)), int(rng.choice(c2_a)))
                else:
                    # Connect via a vertex in opposite part of whole graph
                    if c1_a:
                        G.add_edge(int(rng.choice(c1_a)), int(rng.choice(part_b)))
                    else:
                        G.add_edge(int(rng.choice(c1_b)), int(rng.choice(part_a)))
            if not nx.is_connected(G):
                # Fallback complete bipartite spanning connection
                hub_b = part_b[0]
                for u in part_a:
                    G.add_edge(u, hub_b)
                hub_a = part_a[0]
                for v in part_b:
                    G.add_edge(hub_a, v)
        return G

    if graph_class in {"CLASS_CUBIC", "CLASS_REG"}:
        if graph_class == "CLASS_CUBIC":
            if n % 2 != 0 or n < 4:
                n_use = n + 1 if n % 2 != 0 else max(4, n)
            else:
                n_use = n
            deg_k = 3
        else:
            n_use = n
            mean_p = float(np.mean(prob_matrix))
            d_cand = max(2, min(n_use - 1, round(mean_p * (n_use - 1))))
            if (n_use * d_cand) % 2 != 0:
                d_cand = d_cand - 1 if d_cand > 2 else min(n_use - 1, d_cand + 1)
            deg_k = d_cand

        for _ in range(10):
            base = nx.random_regular_graph(deg_k, n_use, seed=int(rng.integers(0, 2**31 - 1)))
            if nx.is_connected(base):
                G = base
                break
        else:
            G = nx.cycle_graph(n_use) if deg_k == 2 else nx.random_regular_graph(deg_k, n_use, seed=42)

        # P-biased 2-switch swaps preserving degree sequence & connectivity
        edges = list(G.edges())
        for _ in range(n_use):
            if len(edges) < 2:
                break
            i1, i2 = rng.choice(len(edges), size=2, replace=False)
            u, v = edges[int(i1)]
            x, y = edges[int(i2)]
            if len({u, v, x, y}) < 4:
                continue
            if not G.has_edge(u, x) and not G.has_edge(v, y):
                delta = (prob_matrix[u % n, x % n] + prob_matrix[v % n, y % n]) - (
                    prob_matrix[u % n, v % n] + prob_matrix[x % n, y % n]
                )
                if delta > 0 or rng.random() < 0.25:
                    G.remove_edge(u, v)
                    G.remove_edge(x, y)
                    G.add_edge(u, x)
                    G.add_edge(v, y)
                    if nx.is_connected(G):
                        edges = list(G.edges())
                    else:
                        G.remove_edge(u, x)
                        G.remove_edge(v, y)
                        G.add_edge(u, v)
                        G.add_edge(x, y)
        return G

    if graph_class == "CLASS_TRIFREE":
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        gumbel = -np.log(-np.log(np.clip(rng.random(len(pairs)), 1e-8, 1.0 - 1e-8)))
        scores = np.array([prob_matrix[i, j] for i, j in pairs]) + 0.35 * gumbel
        order = np.argsort(-scores)
        adj_mask = [0] * n
        target_edges = max(n - 1, round(0.45 * (n * n) / 4))
        for idx in order:
            if G.number_of_edges() >= target_edges:
                break
            u, v = pairs[int(idx)]
            if (adj_mask[u] & adj_mask[v]) == 0 and scores[idx] > 0.2:
                G.add_edge(u, v)
                adj_mask[u] |= 1 << v
                adj_mask[v] |= 1 << u
        return _bridge_components(G, rng)

    if graph_class == "CLASS_PLANAR":
        tree = sample_class_graph(prob_matrix, "CLASS_TREE", rng)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if not tree.has_edge(i, j)]
        rng.shuffle(pairs)
        for u, v in pairs:
            if tree.number_of_edges() >= 3 * n - 6:
                break
            if rng.random() < float(prob_matrix[u, v]):
                tree.add_edge(u, v)
                if not nx.check_planarity(tree)[0]:
                    tree.remove_edge(u, v)
        return tree

    if graph_class == "CLASS_CLAWFREE":
        # Line-like / cycle base plus P-sampled edges that avoid creating claws
        G = nx.cycle_graph(n)
        for i in range(n):
            for j in range(i + 1, n):
                if not G.has_edge(i, j) and rng.random() < float(prob_matrix[i, j]) * 0.5:
                    G.add_edge(i, j)
        # Repair any claw by adding an edge between two non-adjacent claw leaves
        for v in range(n):
            nbrs = list(G.neighbors(v))
            if len(nbrs) < 3:
                continue
            for a_i in range(len(nbrs)):
                for b_i in range(a_i + 1, len(nbrs)):
                    for c_i in range(b_i + 1, len(nbrs)):
                        u1, u2, u3 = nbrs[a_i], nbrs[b_i], nbrs[c_i]
                        if not G.has_edge(u1, u2) and not G.has_edge(u1, u3) and not G.has_edge(u2, u3):
                            G.add_edge(u1, u2)
        return _bridge_components(G, rng)

    # Default CLASS_CONN: symmetric Bernoulli + component bridging
    upper = rng.random((n, n)) < prob_matrix
    for i in range(n):
        for j in range(i + 1, n):
            if upper[i, j]:
                G.add_edge(i, j)
    return _bridge_components(G, rng)


class CERefuter:
    """Deep Cross-Entropy RL counterexample hunter backed by 50-digit mpmath audit."""

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        device: str | torch.device = "cpu",
        population_size: int = 256,
        elite_fraction: float = 0.10,
        generations_per_order: int = 20,
        smoothing_alpha: float = 0.70,
        mutation_rate: float = 0.05,
        max_tier2_nodes: int = 22,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.population_size = population_size
        self.elite_fraction = elite_fraction
        self.generations_per_order = generations_per_order
        self.smoothing_alpha = smoothing_alpha
        self.mutation_rate = mutation_rate
        self.max_tier2_nodes = max_tier2_nodes
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def _initial_prob_matrix(self, spec: ConjectureSpec, n: int) -> np.ndarray:
        if self.model is None:
            p = np.full((n, n), 0.5, dtype=np.float64)
            np.fill_diagonal(p, 0.0)
            return p
        was_training = self.model.training
        self.model.eval()
        try:
            ids = torch.tensor([encode_conjecture(spec, mode="DISPROVE")], dtype=torch.long, device=self.device)
            out = self.model(ids, is_causal=False, num_nodes=n)
            assert out.edge_logits is not None
            probs = torch.sigmoid(out.edge_logits[0].float()).cpu().numpy()
            probs = 0.5 * (probs + probs.T)
            np.fill_diagonal(probs, 0.0)
            return np.clip(probs, 0.05, 0.95)
        finally:
            if was_training:
                self.model.train()

    def _diverse_exploration_graphs(
        self,
        n: int,
        graph_class: str,
        count: int,
    ) -> list[nx.Graph]:
        """Generate multi-density + structured probes for generation-0 coverage."""
        out: list[nx.Graph] = []
        if graph_class == "CLASS_CONN":
            if count > 0:
                out.append(nx.complete_graph(n))
            if count > 1:
                out.append(nx.star_graph(n - 1))
            if count > 2 and n >= 4:
                out.append(nx.wheel_graph(n))
        densities = (0.15, 0.35, 0.65, 0.85)
        while len(out) < count:
            d = densities[len(out) % len(densities)]
            p_mat = np.full((n, n), d, dtype=np.float64)
            np.fill_diagonal(p_mat, 0.0)
            out.append(sample_class_graph(p_mat, graph_class, self.rng))
        return out

    def refute(
        self,
        spec: ConjectureSpec,
        node_schedule: Sequence[int] = (8, 10, 12, 16, 20),
        exclude_graph6: Sequence[str] = (),
        max_generations: int | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        deadline: float | None = None,
        stop_event: threading.Event | None = None,
        hybrid_mcmc: bool = True,
    ) -> RefuteResult:
        """Search for a verified counterexample across node_schedule."""
        has_t2 = uses_tier2(spec)
        exclude_set = set(exclude_graph6)
        gens = max_generations if max_generations is not None else self.generations_per_order
        total_gens_used = 0

        for n in node_schedule:
            if (stop_event is not None and stop_event.is_set()) or (
                deadline is not None and time.perf_counter() >= deadline
            ):
                break
            if has_t2 and n > self.max_tier2_nodes:
                continue
            if spec.graph_class == "CLASS_CUBIC" and (n < 4 or n % 2 != 0):
                continue

            p_mat = self._initial_prob_matrix(spec, n)
            best_elite: nx.Graph | None = None
            for gen_idx in range(gens):
                if (stop_event is not None and stop_event.is_set()) or (
                    deadline is not None and time.perf_counter() >= deadline
                ):
                    return RefuteResult(refuted=False, generations_used=total_gens_used)
                total_gens_used += 1
                if gen_idx == 0:
                    n_explore = max(4, self.population_size // 5)
                    pop = self._diverse_exploration_graphs(n, spec.graph_class, n_explore)
                    pop.extend(
                        sample_class_graph(p_mat, spec.graph_class, self.rng)
                        for _ in range(self.population_size - n_explore)
                    )
                else:
                    pop = [
                        sample_class_graph(p_mat, spec.graph_class, self.rng)
                        for _ in range(self.population_size)
                    ]

                if exclude_set:
                    pop = [
                        g
                        for g in pop
                        if nx.to_graph6_bytes(g, header=False).decode("ascii").strip() not in exclude_set
                    ]
                if not pop:
                    continue

                results = evaluate_batch(spec, pop, eps=1e-7)
                scored: list[tuple[float, nx.Graph]] = []
                for g, res in zip(pop, results, strict=True):
                    if not res.valid:
                        continue
                    if res.is_counterexample:
                        verdict = audit_counterexample(spec, g, eps=1e-9)
                        if verdict.verified:
                            return RefuteResult(
                                refuted=True,
                                graph=g,
                                graph6=verdict.graph6,
                                margin=res.margin,
                                audit_verdict=verdict,
                                generations_used=total_gens_used,
                            )
                    scored.append((res.margin, g))

                if not scored:
                    continue
                scored.sort(key=lambda pair: pair[0], reverse=True)
                best_m, best_g = scored[0]
                best_elite = best_g
                if on_progress is not None:
                    on_progress(
                        {
                            "stage": "ce_rl",
                            "order": int(n),
                            "generation": int(gen_idx + 1),
                            "max_generations": int(gens),
                            "best_margin": float(best_m),
                            "nodes": int(best_g.number_of_nodes()),
                            "edges": [[int(u), int(v)] for u, v in best_g.edges()],
                        }
                    )
                k_elite = max(1, round(len(scored) * self.elite_fraction))
                elite_graphs = [g for _, g in scored[:k_elite]]

                # Update only when graph order matches p_mat
                matching_elites = [
                    nx.to_numpy_array(g, dtype=np.float64)
                    for g in elite_graphs
                    if g.number_of_nodes() == n
                ]
                if matching_elites:
                    elite_mean = np.mean(matching_elites, axis=0)
                    p_mat = (1.0 - self.smoothing_alpha) * p_mat + self.smoothing_alpha * elite_mean
                    p_mat = (1.0 - self.mutation_rate) * p_mat + self.mutation_rate * 0.5
                    p_mat = 0.5 * (p_mat + p_mat.T)
                    np.fill_diagonal(p_mat, 0.0)
                    p_mat = np.clip(p_mat, 0.02, 0.98)

            # Hybrid MCMC simulated annealing starting from best elite graph of order n
            if (
                hybrid_mcmc
                and not (stop_event is not None and stop_event.is_set())
                and (deadline is None or time.perf_counter() < deadline)
            ):
                seed_g = best_elite if best_elite is not None else sample_class_graph(p_mat, spec.graph_class, self.rng)
                mcmc_res = self.mcmc_local_search(
                    spec,
                    seed_g,
                    max_steps=80 if has_t2 else 110,
                    deadline=deadline,
                    stop_event=stop_event,
                    exclude_set=exclude_set,
                )
                if mcmc_res.refuted:
                    return RefuteResult(
                        refuted=True,
                        graph=mcmc_res.graph,
                        graph6=mcmc_res.graph6,
                        margin=mcmc_res.margin,
                        audit_verdict=mcmc_res.audit_verdict,
                        generations_used=total_gens_used,
                    )

        return RefuteResult(refuted=False, generations_used=total_gens_used)

    @staticmethod
    def _mutate_class_graph(G: nx.Graph, graph_class: str, rng: np.random.Generator) -> nx.Graph | None:
        """Apply one class-preserving structural mutation (2-switch, tree rewire, or local toggle)."""
        H = G.copy()
        n = H.number_of_nodes()
        nodes = list(H.nodes())
        edges = list(H.edges())

        if graph_class in {"CLASS_CUBIC", "CLASS_REG"}:
            if len(edges) < 2:
                return None
            for _ in range(16):
                idx_a, idx_b = rng.choice(len(edges), size=2, replace=False)
                u, v = edges[int(idx_a)]
                x, y = edges[int(idx_b)]
                if len({u, v, x, y}) < 4:
                    continue
                if rng.random() < 0.5:
                    a1, b1, a2, b2 = u, x, v, y
                else:
                    a1, b1, a2, b2 = u, y, v, x
                if H.has_edge(a1, b1) or H.has_edge(a2, b2):
                    continue
                H2 = H.copy()
                H2.remove_edges_from([(u, v), (x, y)])
                H2.add_edges_from([(a1, b1), (a2, b2)])
                if nx.is_connected(H2):
                    return H2
            return None

        if graph_class == "CLASS_TREE":
            if len(edges) < 2:
                return None
            u, v = edges[int(rng.integers(0, len(edges)))]
            H.remove_edge(u, v)
            comps = [list(c) for c in nx.connected_components(H)]
            if len(comps) != 2:
                return None
            a = int(comps[0][int(rng.integers(0, len(comps[0])))])
            b = int(comps[1][int(rng.integers(0, len(comps[1])))])
            H.add_edge(a, b)
            return H

        if graph_class == "CLASS_BIP":
            color = nx.bipartite.color(H)
            part0 = [v for v, c in color.items() if c == 0]
            part1 = [v for v, c in color.items() if c == 1]
            if not part0 or not part1:
                return None
            for _ in range(12):
                u = part0[int(rng.integers(0, len(part0)))]
                v = part1[int(rng.integers(0, len(part1)))]
                H2 = H.copy()
                if H2.has_edge(u, v):
                    H2.remove_edge(u, v)
                    if nx.is_connected(H2):
                        return H2
                else:
                    H2.add_edge(u, v)
                    return H2
            return None

        if graph_class == "CLASS_TRIFREE":
            for _ in range(16):
                u, v = rng.choice(nodes, size=2, replace=False)
                H2 = H.copy()
                if H2.has_edge(u, v):
                    H2.remove_edge(u, v)
                    if nx.is_connected(H2):
                        return H2
                elif set(H2.neighbors(u)).isdisjoint(H2.neighbors(v)):
                    H2.add_edge(u, v)
                    return H2
            return None

        if graph_class == "CLASS_PLANAR":
            for _ in range(12):
                u, v = rng.choice(nodes, size=2, replace=False)
                H2 = H.copy()
                if H2.has_edge(u, v):
                    H2.remove_edge(u, v)
                    if nx.is_connected(H2):
                        return H2
                else:
                    H2.add_edge(u, v)
                    if nx.check_planarity(H2)[0]:
                        return H2
            return None

        # CLASS_CONN / fallback: edge toggle or 2-switch keeping connected
        for _ in range(16):
            u, v = rng.choice(nodes, size=2, replace=False)
            H2 = H.copy()
            if H2.has_edge(u, v) and len(edges) > n - 1:
                H2.remove_edge(u, v)
                if nx.is_connected(H2):
                    return H2
            elif not H2.has_edge(u, v):
                H2.add_edge(u, v)
                return H2
        return None

    def mcmc_local_search(
        self,
        spec: ConjectureSpec,
        start_graph: nx.Graph,
        *,
        max_steps: int = 110,
        deadline: float | None = None,
        stop_event: threading.Event | None = None,
        exclude_set: set[str] | frozenset[str] = (),
    ) -> RefuteResult:
        """Simulated annealing with class-preserving local graph mutations to hunt subtle counterexamples."""
        cur_g = start_graph.copy()
        cur_res = evaluate_batch(spec, [cur_g], eps=1e-7)[0]
        if not cur_res.valid:
            return RefuteResult(refuted=False)
        cur_margin = float(cur_res.margin)
        if cur_res.is_counterexample:
            g6 = nx.to_graph6_bytes(cur_g, header=False).decode("ascii").strip()
            if g6 not in exclude_set:
                verdict = audit_counterexample(spec, cur_g, eps=1e-9)
                if verdict.verified:
                    return RefuteResult(True, cur_g, verdict.graph6, cur_margin, verdict, 0)

        for step in range(max_steps):
            if (stop_event is not None and stop_event.is_set()) or (
                deadline is not None and time.perf_counter() >= deadline
            ):
                break
            cand_g = self._mutate_class_graph(cur_g, spec.graph_class, self.rng)
            if cand_g is None:
                continue
            cand_res = evaluate_batch(spec, [cand_g], eps=1e-7)[0]
            if not cand_res.valid:
                continue
            cand_m = float(cand_res.margin)
            if cand_res.is_counterexample:
                g6 = nx.to_graph6_bytes(cand_g, header=False).decode("ascii").strip()
                if g6 not in exclude_set:
                    verdict = audit_counterexample(spec, cand_g, eps=1e-9)
                    if verdict.verified:
                        return RefuteResult(True, cand_g, verdict.graph6, cand_m, verdict, step + 1)

            temp = max(0.005, 0.15 * (1.0 - step / float(max(1, max_steps))))
            delta = cand_m - cur_margin
            if delta >= 0.0 or float(self.rng.random()) < math.exp(max(-20.0, delta / temp)):
                cur_g = cand_g
                cur_margin = cand_m

        return RefuteResult(refuted=False)
