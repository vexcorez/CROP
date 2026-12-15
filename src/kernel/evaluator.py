"""Compiled AST evaluator, 50-digit mpmath audit gate, and 500-graph screening battery."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mpmath
import networkx as nx
import numpy as np

from src.dsl.ast_nodes import ConjectureSpec, ExprNode
from src.dsl.tokenizer import load_vocab
from src.kernel.invariants_exact import TIER2_TOKENS, compute_tier2
from src.kernel.invariants_fast import compute_tier1
from src.kernel.predicates import check_predicate

_DOMAIN_EPS = 1e-12


class _DomainError(Exception):
    """Internal signal for domain violations during AST evaluation."""


@dataclass(frozen=True)
class EvalResult:
    """Result of evaluating a conjecture on a single graph."""

    valid: bool
    margin: float
    lhs_val: float
    rhs_val: float
    is_counterexample: bool


@dataclass(frozen=True)
class AuditVerdict:
    """Result of high-precision 50-digit mpmath counterexample verification."""

    verified: bool
    margin_50dp: str
    graph6: str
    reason: str = ""


def _parse_const_float(val_str: str) -> float:
    if "/" in val_str:
        num, den = val_str.split("/", 1)
        return float(int(num)) / float(int(den))
    return float(int(val_str))


def _parse_const_mpf(val_str: str) -> mpmath.mpf:
    if "/" in val_str:
        num, den = val_str.split("/", 1)
        return mpmath.mpf(int(num)) / mpmath.mpf(int(den))
    return mpmath.mpf(int(val_str))


def _compile_float_expr(node: ExprNode, tokens_meta: dict) -> Callable[[dict[str, float]], float]:
    tok = node.token
    meta = tokens_meta[tok]
    cat = meta["category"]

    if cat == "constant":
        cval = _parse_const_float(meta["value"])
        return lambda _env, v=cval: v

    if cat in {"inv_tier1", "inv_tier2"}:
        return lambda env, k=tok: env[k]

    if cat == "unary_op":
        child_fn = _compile_float_expr(node.children[0], tokens_meta)
        if tok == "SQRT":
            def _sqrt(env: dict[str, float], fn=child_fn) -> float:
                x = fn(env)
                if x < -_DOMAIN_EPS:
                    raise _DomainError("sqrt of negative number")
                return math.sqrt(max(0.0, x))
            return _sqrt
        if tok == "POW2":
            return lambda env, fn=child_fn: fn(env) ** 2
        if tok == "LOG":
            def _log(env: dict[str, float], fn=child_fn) -> float:
                x = fn(env)
                if x <= _DOMAIN_EPS:
                    raise _DomainError("log of non-positive number")
                return math.log(x)
            return _log
        if tok == "ABS":
            return lambda env, fn=child_fn: abs(fn(env))
        if tok == "NEG":
            return lambda env, fn=child_fn: -fn(env)

    if cat == "binary_op":
        l_fn = _compile_float_expr(node.children[0], tokens_meta)
        r_fn = _compile_float_expr(node.children[1], tokens_meta)
        if tok == "ADD":
            return lambda env, lf=l_fn, rf=r_fn: lf(env) + rf(env)
        if tok == "SUB":
            return lambda env, lf=l_fn, rf=r_fn: lf(env) - rf(env)
        if tok == "MUL":
            return lambda env, lf=l_fn, rf=r_fn: lf(env) * rf(env)
        if tok == "DIV":
            def _div(env: dict[str, float], lf=l_fn, rf=r_fn) -> float:
                denom = rf(env)
                if abs(denom) < _DOMAIN_EPS:
                    raise _DomainError("division by zero")
                return lf(env) / denom
            return _div
        if tok == "MIN":
            return lambda env, lf=l_fn, rf=r_fn: min(lf(env), rf(env))
        if tok == "MAX":
            return lambda env, lf=l_fn, rf=r_fn: max(lf(env), rf(env))

    raise ValueError(f"Unsupported AST token in evaluator: {tok!r}")


def _collect_tier2_tokens(node: ExprNode) -> set[str]:
    out: set[str] = set()
    if node.token in TIER2_TOKENS:
        out.add(node.token)
    for c in node.children:
        out.update(_collect_tier2_tokens(c))
    return out


class CompiledConjecture:
    """Pre-compiled conjecture evaluator for fast repeated graph evaluation."""

    def __init__(self, spec: ConjectureSpec) -> None:
        self.spec = spec
        tokens_meta = load_vocab()["tokens"]
        self._lhs_fn = _compile_float_expr(spec.lhs, tokens_meta)
        self._rhs_fn = _compile_float_expr(spec.rhs, tokens_meta)
        self._tier2_tokens = sorted(
            _collect_tier2_tokens(spec.lhs) | _collect_tier2_tokens(spec.rhs)
        )

    def evaluate(self, G: nx.Graph, eps: float = 1e-7) -> EvalResult:
        """Evaluate this compiled conjecture on a single graph."""
        if not check_predicate(G, self.spec.graph_class):
            return EvalResult(
                valid=False,
                margin=float("nan"),
                lhs_val=float("nan"),
                rhs_val=float("nan"),
                is_counterexample=False,
            )

        env: dict[str, float] = compute_tier1(G)
        if self._tier2_tokens:
            t2_vals = compute_tier2(G, tokens=self._tier2_tokens)
            for k, v in t2_vals.items():
                if v is None:
                    return EvalResult(
                        valid=False,
                        margin=float("nan"),
                        lhs_val=float("nan"),
                        rhs_val=float("nan"),
                        is_counterexample=False,
                    )
                env[k] = float(v)

        try:
            lhs_val = self._lhs_fn(env)
            rhs_val = self._rhs_fn(env)
        except (_DomainError, ZeroDivisionError, ValueError, OverflowError):
            return EvalResult(
                valid=False,
                margin=float("nan"),
                lhs_val=float("nan"),
                rhs_val=float("nan"),
                is_counterexample=False,
            )

        if not (math.isfinite(lhs_val) and math.isfinite(rhs_val)):
            return EvalResult(
                valid=False,
                margin=float("nan"),
                lhs_val=float("nan"),
                rhs_val=float("nan"),
                is_counterexample=False,
            )

        if self.spec.relation in {"LEQ", "LT"}:
            margin = lhs_val - rhs_val
        elif self.spec.relation == "EQ":
            margin = abs(lhs_val - rhs_val)
        else:
            raise ValueError(f"Unsupported relation: {self.spec.relation!r}")

        is_ce = bool(margin > eps)
        return EvalResult(
            valid=True,
            margin=margin,
            lhs_val=lhs_val,
            rhs_val=rhs_val,
            is_counterexample=is_ce,
        )


def evaluate_graph(spec: ConjectureSpec, G: nx.Graph, eps: float = 1e-7) -> EvalResult:
    """Evaluate a conjecture on a single graph."""
    return CompiledConjecture(spec).evaluate(G, eps=eps)


def evaluate_batch(
    spec: ConjectureSpec,
    graphs: Sequence[nx.Graph],
    eps: float = 1e-7,
) -> list[EvalResult]:
    """Evaluate a conjecture across a batch of graphs."""
    compiled = CompiledConjecture(spec)
    return [compiled.evaluate(G, eps=eps) for G in graphs]


def _compute_invariants_50dp(G: nx.Graph, needed_t2: Sequence[str]) -> dict[str, mpmath.mpf] | None:
    """Compute graph invariants at 50 decimal digits of precision using mpmath."""
    mpmath.mp.dps = 50
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}

    A_np = np.zeros((n, n), dtype=int)
    for u, v in G.edges():
        iu, iv = idx[u], idx[v]
        A_np[iu, iv] = 1
        A_np[iv, iu] = 1

    deg = A_np.sum(axis=1)
    m = int(deg.sum() // 2)

    A_mp = mpmath.matrix(n, n)
    L_mp = mpmath.matrix(n, n)
    for i in range(n):
        L_mp[i, i] = mpmath.mpf(int(deg[i]))
        for j in range(n):
            if A_np[i, j]:
                A_mp[i, j] = mpmath.mpf(1)
                L_mp[i, j] = mpmath.mpf(-1)

    adj_eigs, _ = mpmath.eigsy(A_mp)
    lap_eigs, _ = mpmath.eigsy(L_mp)

    lam_1 = adj_eigs[n - 1]
    lam_2 = adj_eigs[n - 2]
    lam_n = adj_eigs[0]
    mu_2 = lap_eigs[1]
    mu_n = lap_eigs[n - 1]
    energy = sum(abs(ev) for ev in adj_eigs)
    spec_gap = lam_1 - lam_2

    # Exact shortest-path distances
    dist_dict = dict(nx.all_pairs_shortest_path_length(G))
    eccs = [max(dist_dict[u].values()) for u in nodes]
    diam = mpmath.mpf(max(eccs))
    rad = mpmath.mpf(min(eccs))
    wiener = mpmath.mpf(sum(sum(d.values()) for d in dist_dict.values())) / mpmath.mpf(2)

    randic = mpmath.mpf(0)
    harmonic = mpmath.mpf(0)
    for u, v in G.edges():
        du = mpmath.mpf(int(deg[idx[u]]))
        dv = mpmath.mpf(int(deg[idx[v]]))
        randic += mpmath.mpf(1) / mpmath.sqrt(du * dv)
        harmonic += mpmath.mpf(2) / (du + dv)

    zagreb_1 = mpmath.mpf(int(np.dot(deg, deg)))
    matching = mpmath.mpf(len(nx.max_weight_matching(G, maxcardinality=True)))
    triangles = mpmath.mpf(sum(nx.triangles(G).values()) // 3)

    env: dict[str, mpmath.mpf] = {
        "N": mpmath.mpf(n),
        "M": mpmath.mpf(m),
        "D_MAX": mpmath.mpf(int(deg.max())),
        "D_MIN": mpmath.mpf(int(deg.min())),
        "D_AVG": mpmath.mpf(2 * m) / mpmath.mpf(n),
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

    if needed_t2:
        t2_vals = compute_tier2(G, tokens=needed_t2, timeout_sec=5.0)
        for k, v in t2_vals.items():
            if v is None:
                return None
            env[k] = mpmath.mpf(v)

    return env


def _eval_mpmath_expr(node: ExprNode, env: dict[str, mpmath.mpf], tokens_meta: dict) -> mpmath.mpf:
    tok = node.token
    meta = tokens_meta[tok]
    cat = meta["category"]

    if cat == "constant":
        return _parse_const_mpf(meta["value"])
    if cat in {"inv_tier1", "inv_tier2"}:
        return env[tok]
    if cat == "unary_op":
        x = _eval_mpmath_expr(node.children[0], env, tokens_meta)
        if tok == "SQRT":
            if x < mpmath.mpf("-1e-40"):
                raise _DomainError("sqrt of negative value at 50dp")
            return mpmath.sqrt(max(mpmath.mpf(0), x))
        if tok == "POW2":
            return x * x
        if tok == "LOG":
            if x <= mpmath.mpf("1e-40"):
                raise _DomainError("log of non-positive value at 50dp")
            return mpmath.log(x)
        if tok == "ABS":
            return abs(x)
        if tok == "NEG":
            return -x
    if cat == "binary_op":
        a = _eval_mpmath_expr(node.children[0], env, tokens_meta)
        b = _eval_mpmath_expr(node.children[1], env, tokens_meta)
        if tok == "ADD":
            return a + b
        if tok == "SUB":
            return a - b
        if tok == "MUL":
            return a * b
        if tok == "DIV":
            if abs(b) < mpmath.mpf("1e-40"):
                raise _DomainError("division by zero at 50dp")
            return a / b
        if tok == "MIN":
            return min(a, b)
        if tok == "MAX":
            return max(a, b)
    raise ValueError(f"Unsupported AST token: {tok!r}")


def audit_counterexample(
    spec: ConjectureSpec,
    G: nx.Graph,
    eps: float = 1e-9,
) -> AuditVerdict:
    """Re-verify a candidate counterexample at 50 decimal digits of mpmath precision."""
    g6_str = nx.to_graph6_bytes(G, header=False).decode("ascii").strip()

    if not check_predicate(G, spec.graph_class):
        return AuditVerdict(
            verified=False,
            margin_50dp="NaN",
            graph6=g6_str,
            reason=f"Graph fails predicate {spec.graph_class}",
        )

    needed_t2 = sorted(_collect_tier2_tokens(spec.lhs) | _collect_tier2_tokens(spec.rhs))
    mpmath.mp.dps = 50
    env = _compute_invariants_50dp(G, needed_t2)
    if env is None:
        return AuditVerdict(
            verified=False,
            margin_50dp="NaN",
            graph6=g6_str,
            reason="Tier-2 exact invariant solver returned None (n > 28 or timeout)",
        )

    tokens_meta = load_vocab()["tokens"]
    try:
        lhs_mp = _eval_mpmath_expr(spec.lhs, env, tokens_meta)
        rhs_mp = _eval_mpmath_expr(spec.rhs, env, tokens_meta)
    except _DomainError as exc:
        return AuditVerdict(
            verified=False,
            margin_50dp="NaN",
            graph6=g6_str,
            reason=f"Domain error: {exc}",
        )

    if spec.relation in {"LEQ", "LT"}:
        margin_mp = lhs_mp - rhs_mp
    elif spec.relation == "EQ":
        margin_mp = abs(lhs_mp - rhs_mp)
    else:
        return AuditVerdict(
            verified=False,
            margin_50dp="NaN",
            graph6=g6_str,
            reason=f"Unsupported relation {spec.relation}",
        )

    verified = bool(margin_mp > mpmath.mpf(str(eps)))
    return AuditVerdict(
        verified=verified,
        margin_50dp=mpmath.nstr(margin_mp, 50),
        graph6=g6_str,
        reason="" if verified else "Violation margin <= threshold at 50dp",
    )


def _crown_graph(k: int) -> nx.Graph:
    """Return the crown graph K_{k,k} minus a perfect matching (2k vertices, (k-1)-regular bipartite)."""
    G = nx.complete_bipartite_graph(k, k)
    for i in range(k):
        G.remove_edge(i, k + i)
    return G


def _friendship_graph(k: int) -> nx.Graph:
    """Return the friendship graph F_k (k triangles sharing one hub vertex)."""
    G = nx.Graph()
    for i in range(k):
        u, v = 1 + 2 * i, 2 + 2 * i
        G.add_edges_from([(0, u), (0, v), (u, v)])
    return G


def _stacked_planar_triangulation(n: int) -> nx.Graph:
    """Build a deterministic maximal planar graph (Apollonian network) on n >= 4 vertices."""
    G = nx.complete_graph(3)
    faces: list[tuple[int, int, int]] = [(0, 1, 2)]
    next_v = 3
    while next_v < n:
        a, b, c = faces[next_v % len(faces)]
        v = next_v
        G.add_edges_from([(v, a), (v, b), (v, c)])
        faces[next_v % len(faces)] = (a, b, v)
        faces.append((b, c, v))
        faces.append((a, c, v))
        next_v += 1
    return G


def _broom_tree(n: int, leaves: int) -> nx.Graph:
    """Build a broom tree on n vertices: star of `leaves` leaves attached to a path tail."""
    tail = max(2, n - leaves)
    G = nx.path_graph(tail)
    for i in range(tail, n):
        G.add_edge(0, i)
    return G


def build_screening_battery(seed: int = 42, target_size: int = 500) -> list[nx.Graph]:
    """Build a deterministic stratified screening battery spanning n in [3, 30] and extremal families."""
    rng = np.random.default_rng(seed)
    graphs: list[nx.Graph] = []
    seen_g6: set[bytes] = set()

    def _add(g: nx.Graph) -> None:
        if len(graphs) >= target_size:
            return
        if g.number_of_nodes() < 3 or g.number_of_nodes() > 30 or not nx.is_connected(g):
            return
        g6 = nx.to_graph6_bytes(g, header=False).strip()
        if g6 not in seen_g6:
            seen_g6.add(g6)
            graphs.append(g)

    # 1. Core small canonical graphs (n in [3, 7])
    for n in range(3, 8):
        _add(nx.path_graph(n))
        _add(nx.cycle_graph(n))
        _add(nx.star_graph(n - 1))
        _add(nx.complete_graph(n))
        if n >= 4:
            _add(nx.wheel_graph(n))

    # 2. Cubic, prisms, generalized Petersen & symmetric graphs (guaranteed >= 10 cubics even at size=64)
    for named in (
        nx.complete_graph(4),
        nx.complete_bipartite_graph(3, 3),
        nx.circular_ladder_graph(4),
        nx.circular_ladder_graph(5),
        nx.circular_ladder_graph(6),
        nx.petersen_graph(),
        nx.cubical_graph(),
        nx.moebius_kantor_graph(),
        nx.heawood_graph(),
        nx.pappus_graph(),
        nx.desargues_graph(),
        nx.dodecahedral_graph(),
    ):
        _add(named)
    for n_cub in (8, 10, 12, 14, 16):
        _add(nx.random_regular_graph(3, n_cub, seed=int(rng.integers(0, 2**31 - 1))))

    # 3. Complete bipartite K_{a,b} & Crown graphs
    for a, b in ((2, 2), (2, 3), (2, 4), (2, 6), (3, 3), (3, 4), (3, 5), (4, 4), (4, 5), (5, 5), (4, 8)):
        _add(nx.complete_bipartite_graph(a, b))
    for k_cr in (3, 4, 5, 6):
        _add(_crown_graph(k_cr))

    # 4. Bridged outliers: Barbell & Lollipop graphs
    for k_b, p_b in ((3, 1), (3, 2), (4, 1), (4, 2), (5, 2)):
        _add(nx.barbell_graph(k_b, p_b))
    for k_l, p_l in ((3, 2), (3, 4), (4, 2), (4, 4), (5, 3), (6, 4)):
        _add(nx.lollipop_graph(k_l, p_l))

    # 5. Triangle-rich Friendship graphs F_k
    for k_f in (2, 3, 4, 5, 6):
        _add(_friendship_graph(k_f))

    # 6. Planar Triangulations
    _add(nx.octahedral_graph())
    _add(nx.icosahedral_graph())
    for n_tri in (5, 6, 7, 8, 10, 12, 16):
        _add(_stacked_planar_triangulation(n_tri))

    # 7. Extremal & random trees (brooms + labeled trees)
    for n_br in (6, 8, 10, 12, 16):
        _add(_broom_tree(n_br, max(3, n_br // 2)))
    for n_tr in (5, 7, 9, 11, 14, 18):
        _add(nx.random_labeled_tree(n_tr, seed=int(rng.integers(0, 2**31 - 1))))

    # 8. Remaining slots: broader canonical orders (n up to 30) and connected ER graphs
    for n in range(8, 31):
        if len(graphs) >= target_size:
            break
        _add(nx.path_graph(n))
        _add(nx.cycle_graph(n))
        _add(nx.star_graph(n - 1))
        if n <= 24:
            _add(nx.complete_graph(n))
            _add(nx.wheel_graph(n))

    for a in range(2, 15):
        if len(graphs) >= target_size:
            break
        for b in range(a, 31 - a):
            _add(nx.complete_bipartite_graph(a, b))

    for n in range(18, 31, 2):
        if len(graphs) >= target_size:
            break
        _add(nx.random_regular_graph(3, n, seed=int(rng.integers(0, 2**31 - 1))))

    while len(graphs) < target_size:
        n = int(rng.integers(4, 25))
        p = float(rng.uniform(0.15, 0.85))
        g = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(0, 2**31 - 1)))
        _add(g)

    return graphs


def build_deep_extremal_battery(seed: int = 42) -> list[nx.Graph]:
    """Return a curated ~220-graph extremal confirmation battery spanning n in [3, 30]."""
    rng = np.random.default_rng(seed + 101)
    base = build_screening_battery(seed=seed + 17, target_size=220)
    seen_g6 = {nx.to_graph6_bytes(g, header=False).strip() for g in base}
    extras: list[nx.Graph] = []
    candidates = [
        nx.barbell_graph(6, 4),
        nx.barbell_graph(8, 6),
        nx.lollipop_graph(8, 10),
        nx.complete_bipartite_graph(10, 18),
        nx.complete_bipartite_graph(12, 16),
        _crown_graph(8),
        _crown_graph(10),
        _friendship_graph(8),
        _friendship_graph(12),
        _stacked_planar_triangulation(22),
        _stacked_planar_triangulation(28),
        _broom_tree(24, 14),
        _broom_tree(30, 18),
        nx.random_regular_graph(3, 20, seed=int(rng.integers(0, 2**31 - 1))),
        nx.random_regular_graph(3, 24, seed=int(rng.integers(0, 2**31 - 1))),
        nx.random_regular_graph(3, 28, seed=int(rng.integers(0, 2**31 - 1))),
    ]
    for g in candidates:
        if 3 <= g.number_of_nodes() <= 30 and nx.is_connected(g):
            g6 = nx.to_graph6_bytes(g, header=False).strip()
            if g6 not in seen_g6:
                seen_g6.add(g6)
                extras.append(g)
    return (extras + base)[:220]


def _diamond_chain(k: int) -> nx.Graph:
    """Build a chain of k copies of K_4 - e sharing bridge endpoints (3k + 1 vertices)."""
    G = nx.Graph()
    for i in range(k):
        a, b, c, d = 3 * i, 3 * i + 1, 3 * i + 2, 3 * (i + 1)
        G.add_edges_from([(a, b), (a, c), (b, c), (b, d), (c, d)])
    return G


def _c5_blowup(t: int) -> nx.Graph:
    """Build a triangle-free blowup of C_5 with independent blocks of size t (5t vertices)."""
    G = nx.Graph()
    for block in range(5):
        nxt = (block + 1) % 5
        for i in range(t):
            u = block * t + i
            for j in range(t):
                v = nxt * t + j
                G.add_edge(u, v)
    return G


def build_asymptotic_parametric_battery() -> list[nx.Graph]:
    """Generate ~40 structured parametric graphs (n=32..100) to kill finite-n conjecture artifacts."""
    out: list[nx.Graph] = []
    seen_g6: set[bytes] = set()

    def _add(g: nx.Graph) -> None:
        if g.number_of_nodes() < 3 or not nx.is_connected(g):
            return
        g6 = nx.to_graph6_bytes(g, header=False).strip()
        if g6 not in seen_g6:
            seen_g6.add(g6)
            out.append(g)

    for n in (40, 80, 100):
        _add(nx.path_graph(n))
        _add(nx.cycle_graph(n))
        _add(nx.star_graph(n - 1))
    for n in (40, 70):
        _add(nx.complete_graph(n))
    for a, b in ((20, 20), (10, 40), (30, 30), (15, 65)):
        _add(nx.complete_bipartite_graph(a, b))
    _add(nx.balanced_tree(2, 4))
    _add(nx.balanced_tree(2, 5))
    for n_br in (40, 80):
        _add(_broom_tree(n_br, max(12, n_br // 2)))
    for k_l, p_l in ((12, 28), (20, 40)):
        _add(nx.lollipop_graph(k_l, p_l))
    for k_b, p_b in ((15, 10), (20, 20)):
        _add(nx.barbell_graph(k_b, p_b))
    for k_dc in (8, 15, 22):
        _add(_diamond_chain(k_dc))
    for t_c5 in (6, 10, 14):
        _add(_c5_blowup(t_c5))
    for k_cl in (16, 24, 32, 40):
        _add(nx.circular_ladder_graph(k_cl))
    for n_pt in (40, 60, 80):
        _add(_stacked_planar_triangulation(n_pt))
    return out


def load_adversarial_battery(path: str | Path = "data/adversarial_battery.g6", max_graphs: int = 256) -> list[nx.Graph]:
    """Load deduplicated persistent adversarial counterexample graphs from graph6 lines."""
    p = Path(path)
    if not p.is_file():
        return []
    out: list[nx.Graph] = []
    seen: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s in seen:
            continue
        try:
            g = nx.from_graph6_bytes(s.encode("ascii"))
            if 3 <= g.number_of_nodes() <= 120 and nx.is_connected(g) and nx.number_of_selfloops(g) == 0:
                seen.add(s)
                out.append(g)
                if len(out) >= max_graphs:
                    break
        except (ValueError, nx.NetworkXError):
            continue
    return out


def save_adversarial_graph(
    G: nx.Graph,
    path: str | Path = "data/adversarial_battery.g6",
    max_graphs: int = 256,
) -> bool:
    """Persist a verified counterexample graph into the co-evolving adversarial battery."""
    if G.number_of_nodes() < 3 or G.number_of_nodes() > 120 or not nx.is_connected(G):
        return False
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    g6 = nx.to_graph6_bytes(G, header=False).decode("ascii").strip()
    existing = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.is_file() else []
    if g6 in existing:
        return False
    existing.append(g6)
    if len(existing) > max_graphs:
        existing = existing[-max_graphs:]
    p.write_text("\n".join(existing) + "\n", encoding="utf-8")
    return True
