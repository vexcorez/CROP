"""Unit tests for the CROP Prefix-Tree DSL (src/dsl/)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import sympy

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode
from src.dsl.generator import sample_random_inequality, uses_tier2
from src.dsl.tokenizer import (
    ast_hash,
    canonicalize,
    decode_conjecture,
    encode_conjecture,
    load_vocab,
    parse_relation_prefix,
    to_latex,
    to_sympy,
)

TARGETS_PATH = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"


def test_targets_roundtrip_encode_decode() -> None:
    """Every entry in targets.json parses, encodes, and decodes identically."""
    with TARGETS_PATH.open("r", encoding="utf-8") as f:
        targets = json.load(f)["conjectures"]

    assert len(targets) == 10
    for entry in targets:
        spec = parse_relation_prefix(entry["prefix_tokens"], graph_class=entry["graph_class"])
        token_ids = encode_conjecture(spec, mode="CONJECTURE")
        decoded = decode_conjecture(token_ids)
        assert decoded == spec
        latex_str = to_latex(spec)
        assert len(latex_str) > 0


def test_canonical_equivalence_and_hash() -> None:
    """Commutative expressions canonicalize and hash identically."""
    e1 = ExprNode("ADD", (ExprNode("LAM_1"), ExprNode("C_1")))
    e2 = ExprNode("ADD", (ExprNode("C_1"), ExprNode("LAM_1")))
    assert canonicalize(e1) == canonicalize(e2)

    s1 = ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("CHI"), e1)
    s2 = ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("CHI"), e2)
    assert ast_hash(s1) == ast_hash(s2)

    # Non-commutative SUB must NOT swap
    sub1 = ExprNode("SUB", (ExprNode("N"), ExprNode("C_1")))
    sub2 = ExprNode("SUB", (ExprNode("C_1"), ExprNode("N")))
    assert canonicalize(sub1) != canonicalize(sub2)


def test_malformed_tree_rejection() -> None:
    """Malformed token sequences and wrong arities raise DSLParseError."""
    vocab = load_vocab()["tokens"]

    # Missing BOS
    with pytest.raises(DSLParseError):
        decode_conjecture([vocab["CONJECTURE"]["id"], vocab["CLASS_CONN"]["id"], vocab["SEP"]["id"],
                           vocab["LEQ"]["id"], vocab["N"]["id"], vocab["M"]["id"], vocab["EOS"]["id"], 0])

    # Trailing tokens
    with pytest.raises(DSLParseError):
        decode_conjecture([
            vocab["BOS"]["id"],
            vocab["CONJECTURE"]["id"],
            vocab["CLASS_CONN"]["id"],
            vocab["SEP"]["id"],
            vocab["LEQ"]["id"],
            vocab["N"]["id"],
            vocab["M"]["id"],
            vocab["N"]["id"],
            vocab["EOS"]["id"],
        ])

    # Incomplete arity
    with pytest.raises(DSLParseError):
        parse_relation_prefix(["LEQ", "ADD", "N"], graph_class="CLASS_CONN")

    # Wrong AST node arity
    bad_node = ExprNode("ADD", (ExprNode("N"),))
    bad_spec = ConjectureSpec("CLASS_CONN", "LEQ", bad_node, ExprNode("M"))
    with pytest.raises(DSLParseError):
        encode_conjecture(bad_spec)


def test_sympy_conversion() -> None:
    """AST converts cleanly to SymPy expressions."""
    spec = parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"])
    syms: dict[str, sympy.Symbol] = {}
    lhs_sym = to_sympy(spec.lhs, syms)
    rhs_sym = to_sympy(spec.rhs, syms)
    assert lhs_sym == 2 * syms["M"] / syms["N"]
    assert rhs_sym == syms["LAM_1"]


def test_sample_1000_random_inequalities() -> None:
    """1,000 sampled random inequalities round-trip with zero syntax errors."""
    rng = np.random.default_rng(42)
    for i in range(1000):
        allow_t2 = (i % 5 == 0)
        spec = sample_random_inequality(rng, max_depth=3, allow_tier2=allow_t2)
        ids = encode_conjecture(spec)
        decoded = decode_conjecture(ids)
        assert decoded == spec
        assert spec.lhs != spec.rhs
        if not allow_t2:
            assert not uses_tier2(spec)
