"""Prefix-tree tokenizer, canonicalizer, SymPy converter, and LaTeX formatter."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import sympy

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode

_DEFAULT_VOCAB_PATH = Path(__file__).resolve().parents[2] / "configs" / "dsl_vocab.json"


@lru_cache(maxsize=4)
def load_vocab(vocab_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the DSL vocabulary JSON."""
    path = Path(vocab_path) if vocab_path is not None else _DEFAULT_VOCAB_PATH
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return data


def _build_id_to_token(vocab: dict[str, Any]) -> dict[int, str]:
    return {meta["id"]: tok for tok, meta in vocab["tokens"].items()}


def get_vocab_tokens(category: str | None = None) -> list[str]:
    """Return all token names, optionally filtered by category."""
    vocab = load_vocab()
    if category is None:
        return list(vocab["tokens"].keys())
    return [tok for tok, meta in vocab["tokens"].items() if meta.get("category") == category]


def _validate_expr_node(node: ExprNode, vocab: dict[str, Any], depth: int = 0) -> None:
    tokens_meta = vocab["tokens"]
    if node.token not in tokens_meta:
        raise DSLParseError(f"Unknown token in AST: {node.token!r}")
    meta = tokens_meta[node.token]
    expected_arity = meta["arity"]
    cat = meta["category"]
    if cat not in {"binary_op", "unary_op", "inv_tier1", "inv_tier2", "constant"}:
        raise DSLParseError(f"Token {node.token!r} (category={cat}) is not valid inside an expression AST")
    if len(node.children) != expected_arity:
        raise DSLParseError(
            f"Token {node.token!r} expects {expected_arity} children, got {len(node.children)}"
        )
    max_depth = vocab.get("max_expr_depth", 5)
    if depth > max_depth:
        raise DSLParseError(f"Expression depth {depth} exceeds max_expr_depth={max_depth}")
    for child in node.children:
        _validate_expr_node(child, vocab, depth + 1)


def to_prefix_tokens(node: ExprNode) -> list[str]:
    """Serialize an ExprNode to flat prefix-notation token names."""
    out = [node.token]
    for child in node.children:
        out.extend(to_prefix_tokens(child))
    return out


def _parse_expr_prefix(tokens: Sequence[str], idx: int, vocab: dict[str, Any], depth: int = 0) -> tuple[ExprNode, int]:
    if idx >= len(tokens):
        raise DSLParseError("Unexpected end of token sequence while parsing expression")
    tok = tokens[idx]
    tokens_meta = vocab["tokens"]
    if tok not in tokens_meta:
        raise DSLParseError(f"Unknown token {tok!r} at position {idx}")
    meta = tokens_meta[tok]
    cat = meta["category"]
    if cat not in {"binary_op", "unary_op", "inv_tier1", "inv_tier2", "constant"}:
        raise DSLParseError(f"Invalid expression token {tok!r} (category={cat}) at position {idx}")
    max_depth = vocab.get("max_expr_depth", 5)
    if depth > max_depth:
        raise DSLParseError(f"Expression depth {depth} exceeds max_expr_depth={max_depth}")

    arity = meta["arity"]
    cur_idx = idx + 1
    children: list[ExprNode] = []
    for _ in range(arity):
        child, cur_idx = _parse_expr_prefix(tokens, cur_idx, vocab, depth + 1)
        children.append(child)
    return ExprNode(token=tok, children=tuple(children)), cur_idx


def canonicalize(node: ExprNode) -> ExprNode:
    """Canonicalize an expression AST by sorting commutative operator children."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    meta = tokens_meta.get(node.token)
    if meta is None:
        raise DSLParseError(f"Unknown token {node.token!r}")

    canon_children = tuple(canonicalize(c) for c in node.children)
    if meta.get("commutative", False) and len(canon_children) == 2:
        left, right = canon_children
        if tuple(to_prefix_tokens(left)) > tuple(to_prefix_tokens(right)):
            canon_children = (right, left)
    return ExprNode(token=node.token, children=canon_children)


def canonicalize_spec(spec: ConjectureSpec) -> ConjectureSpec:
    """Return a ConjectureSpec with canonicalized LHS and RHS."""
    return ConjectureSpec(
        graph_class=spec.graph_class,
        relation=spec.relation,
        lhs=canonicalize(spec.lhs),
        rhs=canonicalize(spec.rhs),
    )


def ast_hash(spec: ConjectureSpec) -> str:
    """Compute a deterministic SHA-256 hex digest of the canonical conjecture."""
    canon = canonicalize_spec(spec)
    lhs_str = " ".join(to_prefix_tokens(canon.lhs))
    rhs_str = " ".join(to_prefix_tokens(canon.rhs))
    payload = f"{canon.graph_class}|{canon.relation}|{lhs_str}|{rhs_str}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def encode_conjecture(spec: ConjectureSpec, mode: str = "CONJECTURE") -> list[int]:
    """Encode a ConjectureSpec into integer token IDs following canonical sequence grammar."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]

    if mode not in tokens_meta or tokens_meta[mode]["category"] != "mode":
        raise DSLParseError(f"Invalid mode token: {mode!r}")
    if spec.graph_class not in tokens_meta or tokens_meta[spec.graph_class]["category"] != "predicate":
        raise DSLParseError(f"Invalid graph_class token: {spec.graph_class!r}")
    if spec.relation not in tokens_meta or tokens_meta[spec.relation]["category"] != "relation":
        raise DSLParseError(f"Invalid relation token: {spec.relation!r}")

    _validate_expr_node(spec.lhs, vocab)
    _validate_expr_node(spec.rhs, vocab)

    seq_tokens = (
        ["BOS", mode, spec.graph_class, "SEP", spec.relation]
        + to_prefix_tokens(spec.lhs)
        + to_prefix_tokens(spec.rhs)
        + ["EOS"]
    )
    max_seq_len = vocab.get("max_seq_len", 64)
    if len(seq_tokens) > max_seq_len:
        raise DSLParseError(f"Encoded sequence length {len(seq_tokens)} exceeds max_seq_len={max_seq_len}")
    return [tokens_meta[t]["id"] for t in seq_tokens]


def parse_relation_prefix(tokens: Sequence[str], graph_class: str = "CLASS_CONN") -> ConjectureSpec:
    """Parse `<RELATION> <LHS_PREFIX> <RHS_PREFIX>` tokens into a ConjectureSpec."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    if graph_class not in tokens_meta or tokens_meta[graph_class]["category"] != "predicate":
        raise DSLParseError(f"Invalid graph_class token: {graph_class!r}")
    if not tokens:
        raise DSLParseError("Empty relation prefix sequence")
    rel = tokens[0]
    if rel not in tokens_meta or tokens_meta[rel]["category"] != "relation":
        raise DSLParseError(f"Expected relation token, got {rel!r}")
    lhs, next_idx = _parse_expr_prefix(tokens, 1, vocab)
    rhs, end_idx = _parse_expr_prefix(tokens, next_idx, vocab)
    if end_idx != len(tokens):
        raise DSLParseError(
            f"Trailing tokens after parsing relation: {list(tokens[end_idx:])}"
        )
    return ConjectureSpec(graph_class=graph_class, relation=rel, lhs=lhs, rhs=rhs)


def decode_conjecture(token_ids: Sequence[int]) -> ConjectureSpec:
    """Decode integer token IDs into a ConjectureSpec, raising DSLParseError on malformed input."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    id_to_tok = _build_id_to_token(vocab)

    if len(token_ids) < 8:
        raise DSLParseError(f"Token sequence too short ({len(token_ids)} tokens)")

    # Strip trailing PAD tokens only if after EOS? No, grammar expects exact [BOS ... EOS]
    tokens: list[str] = []
    for tid in token_ids:
        if tid not in id_to_tok:
            raise DSLParseError(f"Unknown token ID: {tid}")
        tokens.append(id_to_tok[tid])

    if tokens[0] != "BOS":
        raise DSLParseError(f"Sequence must start with BOS, got {tokens[0]!r}")
    if tokens[-1] != "EOS":
        raise DSLParseError(f"Sequence must end with EOS, got {tokens[-1]!r}")

    mode_tok = tokens[1]
    if tokens_meta[mode_tok]["category"] != "mode":
        raise DSLParseError(f"Expected mode token at index 1, got {mode_tok!r}")

    class_tok = tokens[2]
    if tokens_meta[class_tok]["category"] != "predicate":
        raise DSLParseError(f"Expected predicate token at index 2, got {class_tok!r}")

    if tokens[3] != "SEP":
        raise DSLParseError(f"Expected SEP at index 3, got {tokens[3]!r}")

    return parse_relation_prefix(tokens[4:-1], graph_class=class_tok)


def _parse_constant_sympy(value_str: str) -> sympy.Expr:
    if "/" in value_str:
        num, den = value_str.split("/", 1)
        return sympy.Rational(int(num), int(den))
    return sympy.Integer(int(value_str))


def to_sympy(node: ExprNode, symbols: dict[str, sympy.Symbol]) -> sympy.Expr:
    """Convert an ExprNode into a SymPy expression."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    meta = tokens_meta.get(node.token)
    if meta is None:
        raise DSLParseError(f"Unknown token {node.token!r}")

    cat = meta["category"]
    if cat == "constant":
        return _parse_constant_sympy(meta["value"])
    if cat in {"inv_tier1", "inv_tier2"}:
        if node.token not in symbols:
            symbols[node.token] = sympy.Symbol(node.token, real=True)
        return symbols[node.token]
    if cat == "unary_op":
        if len(node.children) != 1:
            raise DSLParseError(f"Unary op {node.token} requires 1 child")
        x = to_sympy(node.children[0], symbols)
        if node.token == "SQRT":
            return sympy.sqrt(x)
        if node.token == "POW2":
            return x**2
        if node.token == "LOG":
            return sympy.log(x)
        if node.token == "ABS":
            return sympy.Abs(x)
        if node.token == "NEG":
            return -x
    if cat == "binary_op":
        if len(node.children) != 2:
            raise DSLParseError(f"Binary op {node.token} requires 2 children")
        a = to_sympy(node.children[0], symbols)
        b = to_sympy(node.children[1], symbols)
        if node.token == "ADD":
            return a + b
        if node.token == "SUB":
            return a - b
        if node.token == "MUL":
            return a * b
        if node.token == "DIV":
            return a / b
        if node.token == "MIN":
            return sympy.Min(a, b)
        if node.token == "MAX":
            return sympy.Max(a, b)
    raise DSLParseError(f"Unsupported AST token for SymPy conversion: {node.token!r}")


def _expr_to_latex(node: ExprNode, tokens_meta: dict[str, Any]) -> str:
    meta = tokens_meta[node.token]
    cat = meta["category"]
    if cat in {"constant", "inv_tier1", "inv_tier2"}:
        return str(meta["latex"])
    if cat == "unary_op":
        arg = _expr_to_latex(node.children[0], tokens_meta)
        if node.token == "SQRT":
            return rf"\sqrt{{{arg}}}"
        if node.token == "POW2":
            return rf"({arg})^2"
        if node.token == "LOG":
            return rf"\ln({arg})"
        if node.token == "ABS":
            return rf"\left|{arg}\right|"
        if node.token == "NEG":
            return rf"-({arg})"
    if cat == "binary_op":
        left = _expr_to_latex(node.children[0], tokens_meta)
        right = _expr_to_latex(node.children[1], tokens_meta)
        if node.token == "ADD":
            return f"({left} + {right})"
        if node.token == "SUB":
            return f"({left} - {right})"
        if node.token == "MUL":
            return rf"({left} \cdot {right})"
        if node.token == "DIV":
            return rf"\frac{{{left}}}{{{right}}}"
        if node.token == "MIN":
            return rf"\min({left}, {right})"
        if node.token == "MAX":
            return rf"\max({left}, {right})"
    raise DSLParseError(f"Cannot render token {node.token!r} to LaTeX")


def to_latex(spec: ConjectureSpec) -> str:
    """Render a ConjectureSpec as a LaTeX string."""
    vocab = load_vocab()
    tokens_meta = vocab["tokens"]
    cls_latex = tokens_meta[spec.graph_class]["latex"]
    rel_latex = tokens_meta[spec.relation]["latex"]
    lhs_latex = _expr_to_latex(spec.lhs, tokens_meta)
    rhs_latex = _expr_to_latex(spec.rhs, tokens_meta)
    return f"{cls_latex}:\\; {lhs_latex} {rel_latex} {rhs_latex}"
