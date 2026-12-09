"""Synthetic English <-> DSL parallel dataset generator for the Narrator Brain."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.data.synthetic_factory import _base_provable_specs
from src.dsl.ast_nodes import ConjectureSpec, ExprNode
from src.dsl.generator import sample_random_inequality
from src.dsl.tokenizer import load_vocab, parse_relation_prefix, to_prefix_tokens
from src.narrator.vocab import NarratorTokenizer

_CLASS_PHRASES: dict[str, tuple[str, ...]] = {
    "CLASS_CONN": ("connected graphs", "any connected graph", "every connected simple graph"),
    "CLASS_TREE": ("trees", "any tree", "every connected tree"),
    "CLASS_BIP": ("connected bipartite graphs", "any bipartite graph"),
    "CLASS_REG": ("connected regular graphs", "any regular graph"),
    "CLASS_CUBIC": ("connected cubic graphs", "any 3-regular graph"),
    "CLASS_TRIFREE": ("connected triangle-free graphs", "any triangle-free graph"),
    "CLASS_CLAWFREE": ("connected claw-free graphs", "any claw-free graph"),
    "CLASS_PLANAR": ("connected planar graphs", "any planar graph"),
}

_INV_PHRASES: dict[str, tuple[str, ...]] = {
    "N": ("the number of vertices", "order n", "n"),
    "M": ("the number of edges", "size m", "m"),
    "D_MAX": ("the maximum degree", "Delta"),
    "D_MIN": ("the minimum degree", "delta"),
    "D_AVG": ("the average degree", "2m/n"),
    "LAM_1": ("the spectral radius", "the largest eigenvalue"),
    "LAM_2": ("the second largest eigenvalue", "lambda_2"),
    "LAM_N": ("the smallest eigenvalue", "lambda_n"),
    "MU_2": ("the algebraic connectivity", "mu_2"),
    "MU_N": ("the largest laplacian eigenvalue", "mu_n"),
    "ENERGY": ("the graph energy", "energy"),
    "SPEC_GAP": ("the spectral gap", "lambda_1 - lambda_2"),
    "DIAM": ("the diameter", "D(G)"),
    "RAD": ("the radius", "r(G)"),
    "WIENER": ("the wiener index", "W(G)"),
    "RANDIC": ("the randic index", "R(G)"),
    "HARMONIC": ("the harmonic index", "H(G)"),
    "ZAGREB_1": ("the first zagreb index", "M_1(G)"),
    "MATCHING": ("the matching number", "nu(G)"),
    "TRIANGLES": ("the number of triangles", "T(G)"),
    "ALPHA": ("the independence number", "alpha(G)"),
    "OMEGA": ("the clique number", "omega(G)"),
    "CHI": ("the chromatic number", "chi(G)"),
    "DOM": ("the domination number", "gamma(G)"),
    "ZERO_FORCE": ("the zero forcing number", "Z(G)"),
}

_CONST_PHRASES: dict[str, str] = {
    "C_0": "0",
    "C_1": "1",
    "C_2": "2",
    "C_3": "3",
    "C_4": "4",
    "C_5": "5",
    "C_6": "6",
    "C_HALF": "1/2",
    "C_THIRD": "1/3",
    "C_QUARTER": "1/4",
    "C_TWOTHIRDS": "2/3",
    "C_THREEHALVES": "3/2",
}


def expr_to_english(node: ExprNode, rng: np.random.Generator) -> str:
    """Render an ExprNode into readable mathematical English."""
    tok = node.token
    if tok in _CONST_PHRASES:
        return _CONST_PHRASES[tok]
    if tok in _INV_PHRASES:
        choices = _INV_PHRASES[tok]
        return str(choices[int(rng.integers(0, len(choices)))])
    if tok == "SQRT":
        return f"the square root of ({expr_to_english(node.children[0], rng)})"
    if tok == "POW2":
        return f"({expr_to_english(node.children[0], rng)}) squared"
    if tok == "LOG":
        return f"the natural log of ({expr_to_english(node.children[0], rng)})"
    if tok == "ABS":
        return f"the absolute value of ({expr_to_english(node.children[0], rng)})"
    if tok == "NEG":
        return f"-({expr_to_english(node.children[0], rng)})"

    left = expr_to_english(node.children[0], rng)
    right = expr_to_english(node.children[1], rng)
    if tok == "ADD":
        return f"({left} + {right})"
    if tok == "SUB":
        return f"({left} - {right})"
    if tok == "MUL":
        return f"({left} * {right})"
    if tok == "DIV":
        return f"({left} / {right})"
    if tok == "MIN":
        return f"min({left}, {right})"
    if tok == "MAX":
        return f"max({left}, {right})"
    return tok


def spec_to_english_variants(
    spec: ConjectureSpec,
    rng: np.random.Generator,
    count: int = 3,
) -> list[str]:
    """Generate diverse natural-English phrasings for a ConjectureSpec."""
    cls_choices = _CLASS_PHRASES.get(spec.graph_class, ("connected graphs",))
    rel_map = {
        "LEQ": ("at most", "less than or equal to", "<="),
        "LT": ("strictly less than", "<"),
        "EQ": ("equal to", "="),
    }
    rel_choices = rel_map.get(spec.relation, ("at most",))

    variants: list[str] = []
    for i in range(count):
        cls_phrase = str(cls_choices[int(rng.integers(0, len(cls_choices)))])
        rel_phrase = str(rel_choices[int(rng.integers(0, len(rel_choices)))])
        lhs_str = expr_to_english(spec.lhs, rng)
        rhs_str = expr_to_english(spec.rhs, rng)

        if i % 3 == 0:
            variants.append(f"For {cls_phrase}, is {lhs_str} {rel_phrase} {rhs_str}?")
        elif i % 3 == 1:
            variants.append(f"Prove or disprove that for {cls_phrase}, {lhs_str} {rel_phrase} {rhs_str}.")
        else:
            # Flip >= phrasing cleanly when LEQ
            if spec.relation == "LEQ":
                variants.append(f"For {cls_phrase}, is {rhs_str} at least {lhs_str}?")
            else:
                variants.append(f"Verify whether {lhs_str} {rel_phrase} {rhs_str} on {cls_phrase}.")
    return variants


def spec_to_dsl_sequence(spec: ConjectureSpec, mode: str = "CONJECTURE") -> list[str]:
    """Return full canonical DSL token string sequence for a ConjectureSpec."""
    return (
        ["BOS", mode, spec.graph_class, "SEP", spec.relation]
        + to_prefix_tokens(spec.lhs)
        + to_prefix_tokens(spec.rhs)
        + ["EOS"]
    )


def build_narrator_pairs(
    specs: Sequence[ConjectureSpec],
    tokenizer: NarratorTokenizer,
    rng: np.random.Generator,
    variants_per_spec: int = 2,
    max_len: int = 128,
) -> list[dict[str, list[int]]]:
    """Create bidirectional (EN->DSL and DSL->EN) training pairs."""
    pairs: list[dict[str, list[int]]] = []
    for spec in specs:
        dsl_seq = spec_to_dsl_sequence(spec, mode="CONJECTURE")
        en_variants = spec_to_english_variants(spec, rng, count=variants_per_spec)
        for en_text in en_variants:
            pairs.append(
                {
                    "src_ids": tokenizer.encode_english(en_text, task_token="<TASK_EN2DSL>", max_len=max_len),
                    "tgt_ids": tokenizer.encode_dsl_tokens(dsl_seq, task_token=None, max_len=max_len),
                }
            )
            pairs.append(
                {
                    "src_ids": tokenizer.encode_dsl_tokens(dsl_seq, task_token="<TASK_DSL2EN>", max_len=max_len),
                    "tgt_ids": tokenizer.encode_english(en_text, task_token=None, max_len=max_len),
                }
            )
    return pairs


def build_narrator_warmup_dataset(
    num_pairs: int = 10000,
    seed: int = 42,
    targets_path: str | Path = "data/open_conjectures/targets.json",
) -> list[dict[str, list[int]]]:
    """Generate bidirectional English <-> DSL warmup pairs covering targets + random ASTs."""
    rng = np.random.default_rng(seed)
    tokenizer = NarratorTokenizer()
    specs: list[ConjectureSpec] = list(_base_provable_specs())

    t_path = Path(targets_path)
    if t_path.exists():
        with t_path.open("r", encoding="utf-8") as f:
            for e in json.load(f).get("conjectures", []):
                specs.append(parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"]))

    classes = [
        tok for tok, meta in load_vocab()["tokens"].items() if meta["category"] == "predicate"
    ]
    target_specs = max(len(specs), (num_pairs + 3) // 4)
    while len(specs) < target_specs:
        cls = str(classes[int(rng.integers(0, len(classes)))])
        allow_t2 = bool(rng.random() < 0.25)
        specs.append(sample_random_inequality(rng, max_depth=2, allow_tier2=allow_t2, graph_class=cls))

    pairs = build_narrator_pairs(specs, tokenizer, rng, variants_per_spec=2)
    return pairs[:num_pairs]
