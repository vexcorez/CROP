"""Safe random inequality generator for the CROP prefix-tree DSL."""

from __future__ import annotations

import numpy as np

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode
from src.dsl.tokenizer import canonicalize, encode_conjecture, load_vocab

_POSITIVE_SAFE_INVS = {
    "N",
    "M",
    "D_MAX",
    "D_MIN",
    "D_AVG",
    "LAM_1",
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
    "ALPHA",
    "OMEGA",
    "CHI",
    "DOM",
    "ZERO_FORCE",
}


def _collect_tokens(node: ExprNode) -> list[str]:
    tokens = [node.token]
    for c in node.children:
        tokens.extend(_collect_tokens(c))
    return tokens


_CUBIC_CONST_INVS = {"D_MIN", "D_AVG", "D_MAX", "LAM_1"}
_POS_CONSTANTS = {"C_HALF", "C_1", "C_THREEHALVES", "C_2", "C_3", "C_4", "C_5", "C_6", "C_8", "C_10"}
_GE_ONE_INVS = _POSITIVE_SAFE_INVS - {"MU_2", "SPEC_GAP"}


def _has_trivial_subexpr(node: ExprNode) -> bool:
    if len(node.children) == 1:
        c = node.children[0]
        if (node.token == "SQRT" and c.token == "POW2") or (node.token == "POW2" and c.token == "SQRT"):
            return True
        if node.token == "ABS" and c.token in {"ABS", "SQRT", "POW2"}:
            return True
    elif len(node.children) == 2:
        a, b = node.children
        if node.token in {"SUB", "DIV", "MIN", "MAX"} and a == b:
            return True
        if node.token == "ADD" and ("C_0" in {a.token, b.token}):
            return True
        if node.token == "SUB" and b.token == "C_0":
            return True
        if node.token == "MUL" and ("C_1" in {a.token, b.token}):
            return True
        if node.token == "DIV" and b.token == "C_1":
            return True
    return any(_has_trivial_subexpr(c) for c in node.children)


def _is_strictly_positive_expr(node: ExprNode) -> bool:
    if not node.children:
        return node.token in _POSITIVE_SAFE_INVS or node.token in _POS_CONSTANTS
    if node.token in {"SQRT", "POW2", "ABS"}:
        return _is_strictly_positive_expr(node.children[0])
    if node.token in {"ADD", "MUL", "DIV"}:
        return all(_is_strictly_positive_expr(c) for c in node.children)
    return False


def uses_tier2(spec: ConjectureSpec) -> bool:
    """Return True if the conjecture uses any Tier-2 NP-hard invariant."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    all_toks = _collect_tokens(spec.lhs) + _collect_tokens(spec.rhs)
    return any(tokens_meta[t]["category"] == "inv_tier2" for t in all_toks)


def _is_constant_only(node: ExprNode, tokens_meta: dict) -> bool:
    if tokens_meta[node.token]["category"] == "constant":
        return True
    if not node.children:
        return False
    return all(_is_constant_only(c, tokens_meta) for c in node.children)


def _has_invariant(node: ExprNode, tokens_meta: dict) -> bool:
    if tokens_meta[node.token]["category"] in {"inv_tier1", "inv_tier2"}:
        return True
    return any(_has_invariant(c, tokens_meta) for c in node.children)


def _sample_expr(
    rng: np.random.Generator,
    depth: int,
    max_depth: int,
    invariants: list[str],
    constants: list[str],
    unary_ops: list[str],
    binary_ops: list[str],
    tokens_meta: dict,
    require_invariant: bool = False,
) -> ExprNode:
    """Recursively sample a domain-safe ExprNode without constant-only subtrees."""
    # Force leaf at max_depth
    if depth >= max_depth:
        if require_invariant or rng.random() < 0.7:
            return ExprNode(token=str(rng.choice(invariants)))
        return ExprNode(token=str(rng.choice(constants)))

    # Decide between leaf, unary, binary
    p = rng.random()
    if p < 0.45:
        if require_invariant or rng.random() < 0.75:
            return ExprNode(token=str(rng.choice(invariants)))
        return ExprNode(token=str(rng.choice(constants)))

    if p < 0.70:
        # Unary op: child must not be constant-only
        op = str(rng.choice(unary_ops))
        for _ in range(10):
            child = _sample_expr(
                rng,
                depth + 1,
                max_depth,
                invariants,
                constants,
                unary_ops,
                binary_ops,
                tokens_meta,
                require_invariant=True,
            )
            # Domain guard: reject SQRT/LOG applied directly to LAM_N or NEG
            if op in {"SQRT", "LOG"} and child.token in {"LAM_N", "NEG", "TRIANGLES"}:
                continue
            if op in {"SQRT", "LOG"} and child.token not in _POSITIVE_SAFE_INVS and not child.children:
                continue
            if not _is_constant_only(child, tokens_meta):
                return ExprNode(token=op, children=(child,))
        return ExprNode(token=str(rng.choice(invariants)))

    # Binary op: at least one child must contain an invariant (no constant-only subtrees)
    op = str(rng.choice(binary_ops))
    for _ in range(10):
        left = _sample_expr(
            rng,
            depth + 1,
            max_depth,
            invariants,
            constants,
            unary_ops,
            binary_ops,
            tokens_meta,
            require_invariant=True,
        )
        right = _sample_expr(
            rng,
            depth + 1,
            max_depth,
            invariants,
            constants,
            unary_ops,
            binary_ops,
            tokens_meta,
            require_invariant=False,
        )
        if _is_constant_only(left, tokens_meta) and _is_constant_only(right, tokens_meta):
            continue
        if op == "DIV" and right.token == "C_0":
            continue
        if op == "DIV" and right.token in {"LAM_2", "LAM_N", "TRIANGLES"}:
            continue
        return ExprNode(token=op, children=(left, right))

    return ExprNode(token=str(rng.choice(invariants)))


def sample_random_inequality(
    rng: np.random.Generator,
    max_depth: int = 3,
    allow_tier2: bool = False,
    graph_class: str = "CLASS_CONN",
) -> ConjectureSpec:
    """Sample a valid, canonical, domain-guarded random inequality."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]

    invariants = [
        t
        for t, m in tokens_meta.items()
        if m["category"] == "inv_tier1" or (allow_tier2 and m["category"] == "inv_tier2")
    ]
    constants = [t for t, m in tokens_meta.items() if m["category"] == "constant"]
    nonzero_constants = [t for t in constants if t != "C_0"]
    unary_ops = [t for t, m in tokens_meta.items() if m["category"] == "unary_op"]
    binary_ops = [t for t, m in tokens_meta.items() if m["category"] == "binary_op"]
    relations = ["LEQ", "LT"]

    for _ in range(200):
        rel = str(rng.choice(relations))
        lhs = _sample_expr(
            rng, 0, max_depth, invariants, constants, unary_ops, binary_ops, tokens_meta, require_invariant=True
        )
        rhs_req_inv = rng.random() < 0.85
        if rhs_req_inv:
            rhs = _sample_expr(
                rng, 0, max_depth, invariants, constants, unary_ops, binary_ops, tokens_meta, require_invariant=True
            )
        else:
            rhs = ExprNode(token=str(rng.choice(nonzero_constants)))

        if not _has_invariant(lhs, tokens_meta):
            continue
        if not _has_invariant(rhs, tokens_meta) and rhs.token == "C_0":
            continue

        lhs_canon = canonicalize(lhs)
        rhs_canon = canonicalize(rhs)
        if lhs_canon == rhs_canon:
            continue

        spec = ConjectureSpec(
            graph_class=graph_class,
            relation=rel,
            lhs=lhs_canon,
            rhs=rhs_canon,
        )
        # Ensure encoded sequence fits within max_seq_len
        try:
            encode_conjecture(spec, mode="CONJECTURE")
        except DSLParseError:
            continue
        return spec

    raise RuntimeError("Failed to sample a valid random inequality after 200 attempts")


def ast_complexity(spec: ConjectureSpec) -> int:
    """Return total AST node count (LHS + RHS) as a structural complexity measure."""
    return len(_collect_tokens(spec.lhs)) + len(_collect_tokens(spec.rhs))


def _nested_op_depth(node: ExprNode, target_ops: set[str], current: int = 0) -> int:
    nxt = current + (1 if node.token in target_ops else 0)
    if not node.children:
        return nxt
    return max(_nested_op_depth(c, target_ops, nxt) for c in node.children)


def is_clean_conjecture(spec: ConjectureSpec, *, max_complexity: int = 13) -> bool:
    """Reject bloated, self-canceling, class-degenerate, or trivial inequalities before proving."""
    if ast_complexity(spec) > max_complexity:
        return False
    if spec.lhs == spec.rhs:
        return False
    for side in (spec.lhs, spec.rhs):
        if _nested_op_depth(side, {"LOG"}) > 1:
            return False
        if _nested_op_depth(side, {"ABS"}) > 1:
            return False
        if _nested_op_depth(side, {"MIN", "MAX"}) > 1:
            return False
        if _has_trivial_subexpr(side):
            return False

    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    all_toks = _collect_tokens(spec.lhs) + _collect_tokens(spec.rhs)
    inv_toks = [t for t in all_toks if tokens_meta.get(t, {}).get("category") in {"inv_tier1", "inv_tier2"}]
    if not inv_toks:
        return False

    # Reject zero-valued / degenerate class invariants
    if spec.graph_class in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"} and "TRIANGLES" in all_toks:
        return False
    if spec.graph_class == "CLASS_CUBIC" and all(t in _CUBIC_CONST_INVS for t in inv_toks):
        return False
    if spec.graph_class == "CLASS_TREE" and all(t == "D_MIN" for t in inv_toks):
        return False

    # Reject trivial self-inequalities: a <= a^2 (when a >= 1), sqrt(a) <= a (when a >= 1), a <= a + pos
    if (
        not spec.lhs.children
        and spec.lhs.token in _GE_ONE_INVS
        and spec.rhs.token == "POW2"
        and spec.rhs.children == (spec.lhs,)
    ):
        return False
    if (
        spec.lhs.token == "SQRT"
        and not spec.rhs.children
        and spec.rhs.token in _GE_ONE_INVS
        and spec.lhs.children == (spec.rhs,)
    ):
        return False
    if spec.rhs.token == "ADD" and len(spec.rhs.children) == 2:
        ra, rb = spec.rhs.children
        if (ra == spec.lhs and _is_strictly_positive_expr(rb)) or (
            rb == spec.lhs and _is_strictly_positive_expr(ra)
        ):
            return False

    return True


def sample_clean_inequality(
    rng: np.random.Generator,
    *,
    tier: str = "clean",
    allow_tier2: bool = False,
    graph_class: str = "CLASS_CONN",
) -> ConjectureSpec:
    """Sample either a shallow theorem-grade ('clean') or richer ('frontier') conjecture."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    excluded: set[str] = set()
    if graph_class in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"}:
        excluded.add("TRIANGLES")
    if graph_class == "CLASS_TREE":
        excluded.add("D_MIN")
    elif graph_class == "CLASS_CUBIC":
        excluded.update({"D_MIN", "D_AVG", "D_MAX"})
    invariants = [
        t
        for t, m in tokens_meta.items()
        if t not in excluded and (m["category"] == "inv_tier1" or (allow_tier2 and m["category"] == "inv_tier2"))
    ]
    constants = [t for t in ("C_1", "C_2", "C_3", "C_4", "C_HALF", "C_THREEHALVES") if t in tokens_meta]
    if tier == "clean":
        unary_ops = ["SQRT", "POW2"]
        binary_ops = ["ADD", "SUB", "MUL", "DIV"]
        max_depth = int(rng.choice([1, 2], p=[0.45, 0.55]))
        max_comp = 9
    else:
        unary_ops = ["SQRT", "POW2"]
        binary_ops = ["ADD", "SUB", "MUL", "DIV", "MIN", "MAX"]
        max_depth = int(rng.choice([2, 3], p=[0.6, 0.4]))
        max_comp = 13

    for _ in range(250):
        rel = "LEQ" if rng.random() < 0.8 else "LT"
        lhs = _sample_expr(
            rng, 0, max_depth, invariants, constants, unary_ops, binary_ops, tokens_meta, require_invariant=True
        )
        rhs = (
            _sample_expr(
                rng, 0, max_depth, invariants, constants, unary_ops, binary_ops, tokens_meta, require_invariant=True
            )
            if rng.random() < 0.85
            else ExprNode(token=str(rng.choice(constants)))
        )
        if not _has_invariant(lhs, tokens_meta):
            continue
        lhs_canon = canonicalize(lhs)
        rhs_canon = canonicalize(rhs)
        if lhs_canon == rhs_canon:
            continue
        spec = ConjectureSpec(graph_class=graph_class, relation=rel, lhs=lhs_canon, rhs=rhs_canon)
        if not is_clean_conjecture(spec, max_complexity=max_comp):
            continue
        try:
            encode_conjecture(spec, mode="CONJECTURE")
        except DSLParseError:
            continue
        return spec

    return sample_random_inequality(rng, max_depth=2, allow_tier2=allow_tier2, graph_class=graph_class)
