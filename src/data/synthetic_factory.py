"""Synthetic pre-training data factory backed deterministically by src/kernel/."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import sympy
import torch

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode
from src.dsl.generator import sample_random_inequality, uses_tier2
from src.dsl.tokenizer import (
    ast_hash,
    canonicalize,
    encode_conjecture,
    get_vocab_tokens,
    load_vocab,
    parse_relation_prefix,
)
from src.kernel.evaluator import build_screening_battery, evaluate_batch
from src.kernel.tactics import ProofEnv
from src.utils.telemetry import set_deterministic_seeds

_TACTIC_TOKENS: tuple[str, ...] = tuple(get_vocab_tokens("tactic"))
_TACTIC_TO_IDX: dict[str, int] = {tok: i for i, tok in enumerate(_TACTIC_TOKENS)}


def tactic_token_to_index(tok: str) -> int:
    """Map a TAC_* token name to its [0..21] policy head index."""
    return _TACTIC_TO_IDX[tok]


def index_to_tactic_token(idx: int) -> str:
    """Map a [0..21] policy head index back to its TAC_* token name."""
    return _TACTIC_TOKENS[idx]


def _int_to_expr_node(val: int, depth: int = 0) -> ExprNode | None:
    if depth > 6:
        return None
    if val < 0:
        inner = _int_to_expr_node(-val, depth + 1)
        return ExprNode("NEG", (inner,)) if inner is not None else None
    small = {0: "C_0", 1: "C_1", 2: "C_2", 3: "C_3", 4: "C_4", 5: "C_5", 6: "C_6"}
    if val in small:
        return ExprNode(small[val])
    for f in (6, 5, 4, 3, 2):
        if val % f == 0:
            q = _int_to_expr_node(val // f, depth + 1)
            if q is not None:
                return ExprNode("MUL", (ExprNode(small[f]), q))
    q = _int_to_expr_node(val - 6, depth + 1)
    if q is not None:
        return ExprNode("ADD", (ExprNode("C_6"), q))
    return None


def _sympy_to_expr_node(expr: sympy.Expr, tokens_meta: dict, depth: int = 0) -> ExprNode | None:
    if depth > 8:
        return None
    if isinstance(expr, sympy.Integer):
        return _int_to_expr_node(int(expr), depth)
    if isinstance(expr, sympy.Rational):
        rat_map = {(1, 2): "C_HALF", (1, 3): "C_THIRD", (1, 4): "C_QUARTER", (2, 3): "C_TWOTHIRDS", (3, 2): "C_THREEHALVES"}
        pair = (int(expr.p), int(expr.q))
        if pair in rat_map:
            return ExprNode(rat_map[pair])
        num_n = _int_to_expr_node(int(expr.p), depth + 1)
        den_n = _int_to_expr_node(int(expr.q), depth + 1)
        if num_n is not None and den_n is not None:
            return ExprNode("DIV", (num_n, den_n))
        return None
    if isinstance(expr, sympy.Symbol):
        name = str(expr.name)
        if name in tokens_meta:
            return ExprNode(name)
        return None
    if isinstance(expr, sympy.Add):
        args = [_sympy_to_expr_node(a, tokens_meta, depth + 1) for a in expr.args]
        if any(a is None for a in args):
            return None
        cur = args[0]
        assert cur is not None
        for nxt in args[1:]:
            assert nxt is not None
            cur = ExprNode("ADD", (cur, nxt))
        return cur
    if isinstance(expr, sympy.Mul):
        args = [_sympy_to_expr_node(a, tokens_meta, depth + 1) for a in expr.args]
        if any(a is None for a in args):
            return None
        cur = args[0]
        assert cur is not None
        for nxt in args[1:]:
            assert nxt is not None
            cur = ExprNode("MUL", (cur, nxt))
        return cur
    if isinstance(expr, sympy.Pow):
        base, exp = expr.args
        b_node = _sympy_to_expr_node(base, tokens_meta, depth + 1)
        if b_node is None:
            return None
        if exp == 2:
            return ExprNode("POW2", (b_node,))
        if exp == sympy.Rational(1, 2):
            return ExprNode("SQRT", (b_node,))
        if exp == -1:
            return ExprNode("DIV", (ExprNode("C_1"), b_node))
        if exp == -2:
            return ExprNode("DIV", (ExprNode("C_1"), ExprNode("POW2", (b_node,))))
    if isinstance(expr, sympy.Abs):
        c = _sympy_to_expr_node(expr.args[0], tokens_meta, depth + 1)
        return ExprNode("ABS", (c,)) if c is not None else None
    if isinstance(expr, sympy.log):
        c = _sympy_to_expr_node(expr.args[0], tokens_meta, depth + 1)
        return ExprNode("LOG", (c,)) if c is not None else None
    return None


def sympy_goal_to_tokens(
    goal: sympy.Expr,
    graph_class: str,
    fallback_spec: ConjectureSpec | None = None,
    mode: str = "PROVE",
    max_seq_len: int = 128,
) -> list[int]:
    """Encode an intermediate ProofEnv SymPy gap expression into DSL token IDs."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]

    def _to_ids(node: ExprNode) -> list[int]:
        out = [tokens_meta[node.token]["id"]]
        for ch in node.children:
            out.extend(_to_ids(ch))
        return out

    expr_node = _sympy_to_expr_node(goal, tokens_meta)
    if expr_node is not None:
        seq = [
            tokens_meta["BOS"]["id"],
            tokens_meta[mode]["id"],
            tokens_meta[graph_class]["id"],
            tokens_meta["SEP"]["id"],
            tokens_meta["LEQ"]["id"],
            tokens_meta["C_0"]["id"],
        ] + _to_ids(expr_node) + [tokens_meta["EOS"]["id"]]
        if len(seq) <= max_seq_len:
            return seq

    if fallback_spec is not None:
        return encode_conjecture(fallback_spec, mode=mode)

    # Minimal fallback header + goal placeholder
    return [
        tokens_meta["BOS"]["id"],
        tokens_meta[mode]["id"],
        tokens_meta[graph_class]["id"],
        tokens_meta["SEP"]["id"],
        tokens_meta["LEQ"]["id"],
        tokens_meta["C_0"]["id"],
        tokens_meta["N"]["id"],
        tokens_meta["EOS"]["id"],
    ]


def _base_provable_specs() -> list[ConjectureSpec]:
    """Return a diverse seed set of provable graph-theoretic inequalities."""
    specs = [
        parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "CHI", "ADD", "D_MAX", "C_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "OMEGA", "ADD", "LAM_1", "C_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "ENERGY", "MUL", "C_2", "M"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "DIV", "MUL", "C_4", "POW2", "SUB", "N", "C_1", "N", "ZAGREB_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "D_AVG", "LAM_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "D_AVG", "D_MAX"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "D_MIN", "D_AVG"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "D_MIN", "LAM_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "LAM_1", "D_MAX"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "LAM_1", "SQRT", "MUL", "C_2", "M"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "OMEGA", "ADD", "D_MAX", "C_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "CHI", "ADD", "SQRT", "MUL", "C_2", "M", "C_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "ENERGY", "SQRT", "MUL", "C_2", "MUL", "M", "N"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "MATCHING", "DIV", "N", "C_2"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "RAD", "DIAM"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "DIAM", "MUL", "C_2", "RAD"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "RANDIC", "DIV", "N", "C_2"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "SUB", "N", "C_1", "M"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "MUL", "C_2", "M", "MUL", "N", "SUB", "N", "C_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "DIV", "N", "CHI", "ALPHA"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "DIV", "MUL", "C_4", "POW2", "M", "N", "ZAGREB_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "M", "DIV", "POW2", "N", "C_4"], "CLASS_TRIFREE"),
        parse_relation_prefix(["LEQ", "M", "DIV", "POW2", "N", "C_4"], "CLASS_BIP"),
        parse_relation_prefix(["LEQ", "LAM_1", "DIV", "N", "C_2"], "CLASS_TRIFREE"),
        parse_relation_prefix(["LEQ", "CHI", "C_2"], "CLASS_BIP"),
        parse_relation_prefix(["LEQ", "CHI", "C_2"], "CLASS_TREE"),
        parse_relation_prefix(["LEQ", "M", "SUB", "N", "C_1"], "CLASS_TREE"),
        parse_relation_prefix(["LEQ", "LAM_1", "C_3"], "CLASS_CUBIC"),
        parse_relation_prefix(["LEQ", "CHI", "C_4"], "CLASS_CUBIC"),
    ]
    return specs


def _solve_proof_bfs(spec: ConjectureSpec, max_depth: int = 5, max_expansions: int = 48) -> list[str] | None:
    """Fast BFS in ProofEnv to extract shortest verified tactic sequences."""
    env0 = ProofEnv(spec)
    if "TAC_CLOSE_DOMAIN" in env0.legal_actions():
        return ["TAC_CLOSE_DOMAIN"]

    visited = {str(env0.goal)}
    queue: deque[tuple[list[str], ProofEnv]] = deque([([], env0)])
    expansions = 0

    while queue and expansions < max_expansions:
        history, cur_env = queue.popleft()
        if len(history) >= max_depth:
            continue
        expansions += 1
        legal = cur_env.legal_actions()
        if "TAC_CLOSE_DOMAIN" in legal:
            return history + ["TAC_CLOSE_DOMAIN"]
        for tac in legal:
            if tac == "TAC_DIFF_EXPAND" and history and history[-1] == "TAC_DIFF_EXPAND":
                continue
            nxt = ProofEnv(spec)
            for h in history:
                nxt.step(h)
            res = nxt.step(tac)
            if res.done:
                return history + [tac]
            key = str(nxt.goal)
            if key not in visited:
                visited.add(key)
                queue.append((history + [tac], nxt))
    return None


def _perturb_spec(spec: ConjectureSpec, rng: np.random.Generator) -> ConjectureSpec:
    """Apply sound positive algebraic perturbations to generate fresh provable theorems."""
    mode = int(rng.integers(0, 4))
    if mode == 0:
        return spec
    if mode == 1:
        c = str(rng.choice(["C_HALF", "C_THIRD", "C_QUARTER", "C_1", "C_2"]))
        new_rhs = canonicalize(ExprNode("ADD", (spec.rhs, ExprNode(c))))
        return ConjectureSpec(spec.graph_class, spec.relation, spec.lhs, new_rhs)
    if mode == 2:
        inv = str(rng.choice(["N", "M", "LAM_1", "D_MAX", "C_1"]))
        new_rhs = canonicalize(ExprNode("ADD", (spec.rhs, ExprNode(inv))))
        return ConjectureSpec(spec.graph_class, spec.relation, spec.lhs, new_rhs)
    pos_factor = str(rng.choice(["C_2", "N", "M"]))
    new_lhs = canonicalize(ExprNode("MUL", (spec.lhs, ExprNode(pos_factor))))
    new_rhs = canonicalize(ExprNode("MUL", (spec.rhs, ExprNode(pos_factor))))
    return ConjectureSpec(spec.graph_class, spec.relation, new_lhs, new_rhs)


def _graph_to_compact_edges(G: nx.Graph) -> tuple[int, list[tuple[int, int]]]:
    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    edges = [(idx[u], idx[v]) if idx[u] < idx[v] else (idx[v], idx[u]) for u, v in G.edges()]
    return len(nodes), edges


def generate_corpus_a(num_samples: int, rng: np.random.Generator) -> dict[str, list[dict[str, Any]]]:
    """Generate Corpus A: verified proof traces + valid [CONJECTURE] LM sequences."""
    base_specs = _base_provable_specs()
    # Pre-solve all base specs first so generation never runs dry
    solved_pool: list[tuple[ConjectureSpec, list[str]]] = []
    for sp in base_specs:
        trace = _solve_proof_bfs(sp)
        if trace is not None:
            solved_pool.append((sp, trace))

    seen_hashes: set[str] = {ast_hash(sp) for sp, _ in solved_pool}
    attempts = 0
    max_attempts = max(200, min(num_samples * 2, 12000))
    while len(solved_pool) < max(40, min(num_samples // 2, 2000)) and attempts < max_attempts:
        attempts += 1
        base = base_specs[int(rng.integers(0, len(base_specs)))]
        cand = _perturb_spec(base, rng)
        try:
            encode_conjecture(cand, mode="CONJECTURE")
        except DSLParseError:
            continue
        h = ast_hash(cand)
        if h in seen_hashes:
            continue
        trace = _solve_proof_bfs(cand)
        if trace is not None:
            seen_hashes.add(h)
            solved_pool.append((cand, trace))

    lm_samples: list[dict[str, Any]] = []
    prove_samples: list[dict[str, Any]] = []
    idx = 0
    while len(prove_samples) < num_samples:
        spec, trace = solved_pool[idx % len(solved_pool)]
        idx += 1
        lm_ids = encode_conjecture(spec, mode="CONJECTURE")
        lm_samples.append({"input_ids": lm_ids})

        env = ProofEnv(spec)
        for step_i, tac in enumerate(trace):
            if step_i == 0:
                state_ids = encode_conjecture(spec, mode="PROVE")
            else:
                state_ids = sympy_goal_to_tokens(env.goal, spec.graph_class, fallback_spec=spec)
            prove_samples.append(
                {
                    "input_ids": state_ids,
                    "tactic_idx": tactic_token_to_index(tac),
                    "value": 1.0,
                }
            )
            env.step(tac)
            if len(prove_samples) >= num_samples:
                break

    return {"lm": lm_samples, "prove": prove_samples}


def generate_corpus_b(
    num_samples: int,
    rng: np.random.Generator,
    battery: list[nx.Graph],
) -> list[dict[str, Any]]:
    """Generate Corpus B: screened refutable conjectures + counterexample witnesses."""
    fast_screen = battery[:64]
    small_screen = [g for g in battery[:80] if g.number_of_nodes() <= 14]
    samples: list[dict[str, Any]] = []
    cached_hits: list[dict[str, Any]] = []

    # Seed with known refutable patterns to guarantee coverage on small dry runs
    seed_refs = [
        parse_relation_prefix(["LEQ", "LAM_1", "SQRT", "M"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "LAM_1", "ADD", "D_AVG", "C_HALF"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "ENERGY", "SUB", "MUL", "C_2", "N", "C_2"], "CLASS_CONN"),
    ]
    for sp in seed_refs:
        results = evaluate_batch(sp, battery)
        worst_idx = max(
            (i for i, r in enumerate(results) if r.valid and r.is_counterexample),
            key=lambda i: results[i].margin,
            default=-1,
        )
        if worst_idx >= 0:
            n_nodes, edges = _graph_to_compact_edges(battery[worst_idx])
            cached_hits.append(
                {
                    "input_ids": encode_conjecture(sp, mode="DISPROVE"),
                    "num_nodes": n_nodes,
                    "edges": edges,
                    "value": -1.0,
                }
            )

    attempts = 0
    max_attempts = max(300, num_samples * 5)
    while len(samples) < num_samples and attempts < max_attempts:
        attempts += 1
        allow_t2 = bool(rng.random() < 0.10)
        cls = str(rng.choice(["CLASS_CONN", "CLASS_CONN", "CLASS_CONN", "CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"]))
        spec = sample_random_inequality(rng, max_depth=3, allow_tier2=allow_t2, graph_class=cls)
        subset = small_screen if uses_tier2(spec) else fast_screen
        results = evaluate_batch(spec, subset)
        worst_i = -1
        worst_margin = 0.0
        for i, r in enumerate(results):
            if r.valid and r.is_counterexample and r.margin > worst_margin:
                worst_margin = r.margin
                worst_i = i
        if worst_i >= 0:
            n_nodes, edges = _graph_to_compact_edges(subset[worst_i])
            item = {
                "input_ids": encode_conjecture(spec, mode="DISPROVE"),
                "num_nodes": n_nodes,
                "edges": edges,
                "value": -1.0,
            }
            samples.append(item)
            cached_hits.append(item)

    while len(samples) < num_samples and cached_hits:
        samples.append(cached_hits[len(samples) % len(cached_hits)])

    return samples[:num_samples]


def generate_corpus_c(
    num_samples: int,
    rng: np.random.Generator,
    battery: list[nx.Graph],
) -> list[dict[str, Any]]:
    """Generate Corpus C: unbroken near-extremal candidates + extremal witness graphs."""
    sharp_seeds = [
        parse_relation_prefix(["LEQ", "D_AVG", "LAM_1"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "D_AVG", "D_MAX"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "D_MIN", "D_AVG"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "LAM_1", "D_MAX"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "RAD", "DIAM"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "DIAM", "MUL", "C_2", "RAD"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "MATCHING", "DIV", "N", "C_2"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "RANDIC", "DIV", "N", "C_2"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "SUB", "N", "C_1", "M"], "CLASS_CONN"),
        parse_relation_prefix(["LEQ", "MUL", "C_2", "M", "MUL", "N", "SUB", "N", "C_1"], "CLASS_CONN"),
    ]
    pool: list[dict[str, Any]] = []
    for sp in sharp_seeds:
        results = evaluate_batch(sp, battery)
        valid_res = [(i, r.margin) for i, r in enumerate(results) if r.valid]
        if valid_res and all(m <= 1e-7 for _, m in valid_res):
            best_i, best_m = max(valid_res, key=lambda pair: pair[1])
            if best_m >= -0.05:
                n_nodes, edges = _graph_to_compact_edges(battery[best_i])
                pool.append(
                    {
                        "input_ids": encode_conjecture(sp, mode="EXTREMAL"),
                        "num_nodes": n_nodes,
                        "edges": edges,
                        "value": 0.5,
                    }
                )

    attempts = 0
    max_attempts = max(100, min(num_samples * 3, 2500))
    while len(pool) < max(len(sharp_seeds), min(num_samples, 200)) and attempts < max_attempts:
        attempts += 1
        sp = sample_random_inequality(rng, max_depth=2, allow_tier2=False, graph_class="CLASS_CONN")
        results = evaluate_batch(sp, battery[:64])
        valid_res = [(i, r.margin) for i, r in enumerate(results) if r.valid]
        if not valid_res or any(m > 1e-7 for _, m in valid_res):
            continue
        # Full 500-graph battery verify before accepting into Corpus C
        full_res = evaluate_batch(sp, battery)
        full_valid = [(i, r.margin) for i, r in enumerate(full_res) if r.valid]
        if full_valid and all(m <= 1e-7 for _, m in full_valid):
            best_i, best_m = max(full_valid, key=lambda pair: pair[1])
            if -0.05 <= best_m <= 1e-7:
                n_nodes, edges = _graph_to_compact_edges(battery[best_i])
                pool.append(
                    {
                        "input_ids": encode_conjecture(sp, mode="EXTREMAL"),
                        "num_nodes": n_nodes,
                        "edges": edges,
                        "value": 0.5,
                    }
                )

    out: list[dict[str, Any]] = []
    for i in range(num_samples):
        out.append(pool[i % len(pool)])
    return out


def build_synthetic_dataset(
    num_samples: int = 400000,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build combined Corpus A, B, C dataset deterministically."""
    set_deterministic_seeds(seed)
    rng = np.random.default_rng(seed)
    battery = build_screening_battery(seed=seed, target_size=500)

    n_a = max(1, round(num_samples * 0.35))
    n_b = max(1, round(num_samples * 0.45))
    n_c = max(1, num_samples - n_a - n_b)

    corpus_a = generate_corpus_a(n_a, rng)
    corpus_b = generate_corpus_b(n_b, rng, battery)
    corpus_c = generate_corpus_c(n_c, rng, battery)

    dataset = {
        "version": "1.0.0",
        "seed": seed,
        "lm_samples": corpus_a["lm"],
        "prove_samples": corpus_a["prove"],
        "edge_samples": corpus_b + corpus_c,
    }

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataset, target)
    return dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CROP pre-training corpus.")
    parser.add_argument("--num-samples", type=int, default=400000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args(argv)

    ds = build_synthetic_dataset(num_samples=args.num_samples, seed=args.seed, out_path=args.out)
    print(
        f"Saved synthetic dataset to {args.out}: "
        f"lm={len(ds['lm_samples'])}, prove={len(ds['prove_samples'])}, edge={len(ds['edge_samples'])}"
    )


if __name__ == "__main__":
    main()
