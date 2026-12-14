"""NarratorBrain middleman: safe English <-> DSL translation and zero-hallucination explanations."""

from __future__ import annotations

import re
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import sympy
import torch

from src.audit.hog_check import identify_named_graph
from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode
from src.dsl.tokenizer import (
    canonicalize,
    encode_conjecture,
    load_vocab,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
)
from src.kernel.evaluator import (
    audit_counterexample,
    build_screening_battery,
    evaluate_batch,
)
from src.kernel.lemma_bank import LemmaBank
from src.kernel.tactics import ProofEnv
from src.narrator.model import NarratorTransformer
from src.narrator.vocab import NarratorTokenizer
from src.search.ce_refuter import CERefuter, RefuteResult
from src.search.extremal_opt import ExtremalOptimizer, ExtremalResult
from src.search.mcts_prover import MCTSProver, ProofResult

_CLASS_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("triangle-free", "CLASS_TRIFREE"),
    ("triangle free", "CLASS_TRIFREE"),
    ("claw-free", "CLASS_CLAWFREE"),
    ("claw free", "CLASS_CLAWFREE"),
    ("bipartite", "CLASS_BIP"),
    ("3-regular", "CLASS_CUBIC"),
    ("cubic", "CLASS_CUBIC"),
    ("regular", "CLASS_REG"),
    ("planar", "CLASS_PLANAR"),
    ("tree", "CLASS_TREE"),
    ("trees", "CLASS_TREE"),
    ("connected", "CLASS_CONN"),
)

_INV_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("second largest eigenvalue", "LAM_2"),
    ("largest laplacian eigenvalue", "MU_N"),
    ("algebraic connectivity", "MU_2"),
    ("laplacian spectral radius", "MU_N"),
    ("smallest eigenvalue", "LAM_N"),
    ("largest eigenvalue", "LAM_1"),
    ("biggest eigenvalue", "LAM_1"),
    ("highest eigenvalue", "LAM_1"),
    ("top eigenvalue", "LAM_1"),
    ("spectral radius", "LAM_1"),
    ("spectral gap", "SPEC_GAP"),
    ("maximum degree", "D_MAX"),
    ("max degree", "D_MAX"),
    ("max deg", "D_MAX"),
    ("minimum degree", "D_MIN"),
    ("min degree", "D_MIN"),
    ("min deg", "D_MIN"),
    ("average degree", "D_AVG"),
    ("avg degree", "D_AVG"),
    ("mean degree", "D_AVG"),
    ("first zagreb index", "ZAGREB_1"),
    ("zagreb index", "ZAGREB_1"),
    ("zero forcing number", "ZERO_FORCE"),
    ("zero-forcing number", "ZERO_FORCE"),
    ("zero forcing", "ZERO_FORCE"),
    ("independence number", "ALPHA"),
    ("clique number", "OMEGA"),
    ("chromatic number", "CHI"),
    ("domination number", "DOM"),
    ("matching number", "MATCHING"),
    ("number of triangles", "TRIANGLES"),
    ("triangles", "TRIANGLES"),
    ("number of vertices", "N"),
    ("vertices", "N"),
    ("number of edges", "M"),
    ("edges", "M"),
    ("graph energy", "ENERGY"),
    ("energy", "ENERGY"),
    ("wiener index", "WIENER"),
    ("wiener", "WIENER"),
    ("randic index", "RANDIC"),
    ("randic", "RANDIC"),
    ("harmonic index", "HARMONIC"),
    ("harmonic", "HARMONIC"),
    ("diameter", "DIAM"),
    ("radius", "RAD"),
    ("d_max", "D_MAX"),
    ("d_min", "D_MIN"),
    ("d_avg", "D_AVG"),
    ("lam_1", "LAM_1"),
    ("lambda_1", "LAM_1"),
    ("lambda1", "LAM_1"),
    ("lam_2", "LAM_2"),
    ("lambda_2", "LAM_2"),
    ("lambda2", "LAM_2"),
    ("lam_n", "LAM_N"),
    ("lambda_n", "LAM_N"),
    ("mu_2", "MU_2"),
    ("mu_n", "MU_N"),
    ("spec_gap", "SPEC_GAP"),
    ("zagreb_1", "ZAGREB_1"),
    ("zero_force", "ZERO_FORCE"),
    ("alpha", "ALPHA"),
    ("omega", "OMEGA"),
    ("chi", "CHI"),
    ("gamma", "DOM"),
    ("dom", "DOM"),
    ("nu", "MATCHING"),
)

_RELATION_PATTERNS: tuple[tuple[str, str, bool], ...] = (
    (r"<=", "LEQ", False),
    (r">=", "LEQ", True),
    (r"\bless than or equal to\b", "LEQ", False),
    (r"\bgreater than or equal to\b", "LEQ", True),
    (r"\bno more than\b", "LEQ", False),
    (r"\bnever exceeds?\b", "LEQ", False),
    (r"\bcannot exceed\b", "LEQ", False),
    (r"\bnever greater than\b", "LEQ", False),
    (r"\bcapped by\b", "LEQ", False),
    (r"\bnever less than\b", "LEQ", True),
    (r"\bnever smaller than\b", "LEQ", True),
    (r"\bbounded above by\b", "LEQ", False),
    (r"\bbounded below by\b", "LEQ", True),
    (r"\bat most\b", "LEQ", False),
    (r"\bat least\b", "LEQ", True),
    (r"\bstrictly less than\b", "LT", False),
    (r"\bstrictly greater than\b", "LT", True),
    (r"\bless than\b", "LT", False),
    (r"\bgreater than\b", "LT", True),
    (r"\bequals\b", "EQ", False),
    (r"\bequal to\b", "EQ", False),
    (r"<", "LT", False),
    (r">", "LT", True),
    (r"=", "EQ", False),
)

_HUMAN_CLASS_NAME: dict[str, str] = {
    "CLASS_CONN": "connected graphs",
    "CLASS_TREE": "trees",
    "CLASS_BIP": "bipartite graphs",
    "CLASS_REG": "regular graphs",
    "CLASS_CUBIC": "cubic (3-regular) graphs",
    "CLASS_TRIFREE": "triangle-free graphs",
    "CLASS_CLAWFREE": "claw-free graphs",
    "CLASS_PLANAR": "planar graphs",
}

_HUMAN_INV_NAME: dict[str, str] = {
    "N": "number of vertices (n)",
    "M": "number of edges (m)",
    "D_MAX": "maximum degree (Δ)",
    "D_MIN": "minimum degree (δ)",
    "D_AVG": "average degree (2m/n)",
    "LAM_1": "spectral radius (λ₁)",
    "LAM_2": "second adjacency eigenvalue (λ₂)",
    "LAM_N": "smallest adjacency eigenvalue (λₙ)",
    "MU_2": "algebraic connectivity (μ₂)",
    "MU_N": "largest Laplacian eigenvalue (μₙ)",
    "ENERGY": "graph energy E(G)",
    "SPEC_GAP": "spectral gap (λ₁ - λ₂)",
    "DIAM": "diameter D(G)",
    "RAD": "radius r(G)",
    "WIENER": "Wiener index W(G)",
    "RANDIC": "Randić index R(G)",
    "HARMONIC": "Harmonic index H(G)",
    "ZAGREB_1": "first Zagreb index M₁(G)",
    "MATCHING": "matching number ν(G)",
    "TRIANGLES": "triangle count T(G)",
    "ALPHA": "independence number α(G)",
    "OMEGA": "clique number ω(G)",
    "CHI": "chromatic number χ(G)",
    "DOM": "domination number γ(G)",
    "ZERO_FORCE": "zero forcing number Z(G)",
}

_HUMAN_TACTIC_NAME: dict[str, str] = {
    "TAC_HANDSHAKE": "Handshaking lemma (average degree = 2m/n)",
    "TAC_RAYLEIGH_LOW": "Rayleigh quotient bound (spectral radius >= average degree)",
    "TAC_SPEC_DELTA_UP": "Perron-Frobenius bound (spectral radius <= maximum degree)",
    "TAC_SPEC_EDGE_UP": "Spectral edge bound (spectral radius <= sqrt(2m))",
    "TAC_DEG_ORDER": "Degree ordering (delta <= average degree <= Delta)",
    "TAC_EDGE_COMPLETE": "Simple graph edge cap (2m <= n(n - 1))",
    "TAC_TREE_LOWER": "Connectivity edge bound (m >= n - 1)",
    "TAC_WILF_UP": "Wilf's theorem (chromatic number <= spectral radius + 1)",
    "TAC_CLIQUE_CHI": "Clique-chromatic bound (omega <= chi)",
    "TAC_ALPHA_CHI": "Independence-chromatic bound (alpha * chi >= n)",
    "TAC_MATCH_ORDER": "Matching upper bound (2 * nu <= n)",
    "TAC_DIAM_RAD": "Radius-diameter inequality (r <= D <= 2r)",
    "TAC_MCCLELLAND": "McClelland's energy bound (E(G) <= sqrt(2mn))",
    "TAC_ZAGREB_CS": "Cauchy-Schwarz Zagreb lower bound (M_1 >= 4m^2 / n)",
    "TAC_RANDIC_BOUND": "Randic upper bound (R(G) <= n / 2)",
    "TAC_MANTEL": "Mantel's theorem (m <= n^2 / 4)",
    "TAC_AM_GM": "AM-GM inequality",
    "TAC_SQUARE_POS": "Square both non-negative sides",
    "TAC_DIFF_EXPAND": "Algebraic expansion & common denominator",
    "TAC_TRANSITIVE_UB": "Regular graph spectral identity",
    "TAC_TRANSITIVE_LB": "Tree edge identity (m = n - 1)",
    "TAC_CLOSE_DOMAIN": "Domain positivity closure (QED)",
}


def _detect_graph_class(text: str) -> str:
    low = text.lower()
    for kw, cls_tok in _CLASS_KEYWORDS:
        if kw in low:
            return cls_tok
    return "CLASS_CONN"


def _normalize_math_phrase(raw: str) -> str:
    s = raw.strip()
    # Preserve case-sensitive Greek symbols before lowercasing
    s = re.sub(r"\bDelta\b", " D_MAX ", s)
    s = re.sub(r"\bdelta\b", " D_MIN ", s)
    s = s.lower()

    # Strip conversational framing and sentence punctuation (preserve decimal points)
    s = re.sub(r"[?!]", " ", s)
    s = re.sub(r"\.(?!\d)", " ", s)
    s = re.sub(r"(?<!\d)\.(\d+)", r"0.\1", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*x\s+", r"\1 * ", s)
    s = re.sub(
        r"\b(?:(?:for|in)\s+(?:any|every|all)|for|on)\s+"
        r"(?:(?:connected|simple|finite|undirected|cubic|3-regular|regular|bipartite|"
        r"triangle-free|triangle free|claw-free|claw free|planar)\s+)*"
        r"(?:graphs?|trees?)\b",
        " ",
        s,
    )
    for phrase in (
        "prove or disprove that",
        "prove or disprove",
        "verify whether",
        "is it true that",
        "show that",
        "prove that",
        "disprove that",
        "for any connected simple graph",
        "for every connected simple graph",
        "for all connected simple graphs",
        "for connected triangle-free graphs",
        "for any triangle-free graph",
        "for connected bipartite graphs",
        "for any bipartite graph",
        "for connected cubic graphs",
        "for any 3-regular graph",
        "for connected regular graphs",
        "for any regular graph",
        "for connected planar graphs",
        "for any planar graph",
        "for connected graphs",
        "for any connected graph",
        "for every connected graph",
        "for all connected graphs",
        "in any connected graph",
        "in every connected graph",
        "for every tree",
        "for any tree",
        "for trees",
        "on connected graphs",
        "for all graphs",
        "is ",
        "does ",
        "are ",
        "the ",
        "a ",
        "an ",
        "in any graph",
        "of a graph",
        "of the graph",
        "of g",
        "(g)",
    ):
        s = re.sub(r"\b" + re.escape(phrase.strip()) + r"\b", " ", s) if phrase.strip().isalpha() else s.replace(phrase, " ")
    # Remove commas left by stripped preambles unless inside min()/max()
    if "min(" not in s and "max(" not in s:
        s = s.replace(",", " ")
    s = s.strip(" ,")

    # Normalize English arithmetic & fractions
    s = s.replace("square root of", " sqrt ")
    s = s.replace("natural log of", " log ")
    s = s.replace("absolute value of", " abs ")
    s = s.replace("one half", " (1 / 2) ")
    s = s.replace("one third", " (1 / 3) ")
    s = s.replace("one quarter", " (1 / 4) ")
    s = s.replace("two thirds", " (2 / 3) ")
    s = s.replace("three halves", " (3 / 2) ")
    s = re.sub(r"\bhalf of\b", " (1 / 2) * ", s)
    s = re.sub(r"\btwice\b", " 2 * ", s)
    s = s.replace("divided by", " / ")
    s = s.replace("multiplied by", " * ")
    s = re.sub(r"\bplus\b", " + ", s)
    s = re.sub(r"\bminus\b", " - ", s)
    s = re.sub(r"\btimes\b", " * ", s)
    s = re.sub(r"\bover\b", " / ", s)
    s = re.sub(r"\bsquared\b", " ^ 2 ", s)

    # Longest-match invariant names
    for syn, tok in _INV_SYNONYMS:
        s = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(syn) + r"(?![A-Za-z0-9_])", f" {tok} ", s)

    # Handle shorthand single-letter symbols n, m, e(g), r, d
    s = re.sub(r"\bd_max\b", " D_MAX ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bd_min\b", " D_MIN ", s, flags=re.IGNORECASE)

    # Expand implicit multiplication like 2m, 2mn, 4(n-1)^2, (n-1)n
    # First separate digits followed by letters/parens: 2m -> 2 * m, 4( -> 4 * (
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1 * \2", s)
    s = re.sub(r"(\))([a-zA-Z0-9(])", r"\1 * \2", s)

    # Map lowercase m, n, r, e after expansion (only standalone single letters)
    def _expand_short_ident(m_obj: re.Match[str]) -> str:
        word = m_obj.group(0)
        if word in {"n", "m", "e"}:
            return {"n": "N", "m": "M", "e": "ENERGY"}[word]
        if word == "mn":
            return "M * N"
        return word

    s = re.sub(r"\b[a-z]+\b", _expand_short_ident, s)
    s = s.replace("d(g)", " DIAM ").replace("r(g)", " RAD ")
    return " ".join(s.split())


_EXPR_TOKEN_RE = re.compile(r"\^2|\^|[A-Z][A-Z0-9_]*|\d+(?:\.\d+)?|[+\-*/(),|]")


def _const_node(num: int, den: int = 1) -> ExprNode:
    rat_map = {
        (0, 1): "C_0",
        (1, 1): "C_1",
        (2, 1): "C_2",
        (3, 1): "C_3",
        (4, 1): "C_4",
        (5, 1): "C_5",
        (6, 1): "C_6",
        (1, 2): "C_HALF",
        (1, 3): "C_THIRD",
        (1, 4): "C_QUARTER",
        (2, 3): "C_TWOTHIRDS",
        (3, 2): "C_THREEHALVES",
    }
    if (num, den) in rat_map:
        return ExprNode(rat_map[(num, den)])
    if den != 1:
        return ExprNode("DIV", (_const_node(num, 1), _const_node(den, 1)))
    if num < 0:
        return ExprNode("NEG", (_const_node(-num, 1),))
    for f in (6, 5, 4, 3, 2):
        if num % f == 0:
            return ExprNode("MUL", (_const_node(f, 1), _const_node(num // f, 1)))
    return ExprNode("ADD", (ExprNode("C_6"), _const_node(num - 6, 1)))


class _ExprParser:
    def __init__(self, tokens: list[str], valid_invs: set[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.valid_invs = valid_invs

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise DSLParseError("Unexpected end of expression")
        if expected is not None and tok != expected:
            raise DSLParseError(f"Expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> ExprNode:
        node = self._parse_add_sub()
        if self.pos != len(self.tokens):
            raise DSLParseError(f"Unparsed trailing expression tokens: {self.tokens[self.pos:]}")
        return node

    def _parse_add_sub(self) -> ExprNode:
        node = self._parse_mul_div()
        while self.peek() in {"+", "-"}:
            op = self.consume()
            rhs = self._parse_mul_div()
            node = ExprNode("ADD" if op == "+" else "SUB", (node, rhs))
        return node

    def _parse_mul_div(self) -> ExprNode:
        node = self._parse_unary()
        while self.peek() in {"*", "/"}:
            op = self.consume()
            rhs = self._parse_unary()
            if op == "/":
                # Collapse simple rational literals like 1/2 -> C_HALF
                if node.token == "C_1" and rhs.token in {"C_2", "C_3", "C_4"}:
                    den = int(rhs.token.split("_")[1])
                    node = _const_node(1, den)
                    continue
                if node.token == "C_2" and rhs.token == "C_3":
                    node = ExprNode("C_TWOTHIRDS")
                    continue
                if node.token == "C_3" and rhs.token == "C_2":
                    node = ExprNode("C_THREEHALVES")
                    continue
                node = ExprNode("DIV", (node, rhs))
            else:
                node = ExprNode("MUL", (node, rhs))
        return node

    def _parse_unary(self) -> ExprNode:
        tok = self.peek()
        if tok == "-":
            self.consume("-")
            return ExprNode("NEG", (self._parse_unary(),))
        if tok in {"SQRT", "LOG", "ABS"}:
            self.consume()
            if self.peek() == "(":
                self.consume("(")
                inner = self._parse_add_sub()
                self.consume(")")
            else:
                inner = self._parse_postfix()
            return ExprNode(tok, (inner,))
        return self._parse_postfix()

    def _parse_postfix(self) -> ExprNode:
        node = self._parse_primary()
        while self.peek() in {"^2", "^"}:
            tok = self.consume()
            if tok == "^":
                exp = self.consume()
                if exp != "2":
                    raise DSLParseError(f"Only ^2 power is supported in DSL, got ^{exp}")
            node = ExprNode("POW2", (node,))
        return node

    def _parse_primary(self) -> ExprNode:
        tok = self.peek()
        if tok is None:
            raise DSLParseError("Unexpected end of expression")
        if tok == "(":
            self.consume("(")
            inner = self._parse_add_sub()
            self.consume(")")
            return inner
        if tok in {"MIN", "MAX"}:
            self.consume()
            self.consume("(")
            a = self._parse_add_sub()
            self.consume(",")
            b = self._parse_add_sub()
            self.consume(")")
            return ExprNode(tok, (a, b))
        if tok.isdigit():
            self.consume()
            return _const_node(int(tok))
        if re.fullmatch(r"\d+\.\d+", tok):
            self.consume()
            frac = Fraction(tok)
            return _const_node(frac.numerator, frac.denominator)
        if tok in self.valid_invs:
            self.consume()
            return ExprNode(tok)
        raise DSLParseError(f"Unrecognized token {tok!r} in English expression")


def _parse_english_expr(side_raw: str, valid_invs: set[str]) -> ExprNode:
    norm = _normalize_math_phrase(side_raw)
    # Uppercase function keywords sqrt, log, abs, min, max
    for fn in ("sqrt", "log", "abs", "min", "max"):
        norm = re.sub(rf"\b{fn}\b", fn.upper(), norm, flags=re.IGNORECASE)
    raw_tokens = _EXPR_TOKEN_RE.findall(norm)
    if not raw_tokens:
        raise DSLParseError(f"Empty expression side from {side_raw!r}")
    return canonicalize(_ExprParser(raw_tokens, valid_invs).parse())


def deterministic_english_to_spec(text: str) -> ConjectureSpec:
    """Deterministically translate an English graph-theory question into a validated ConjectureSpec."""
    graph_class = _detect_graph_class(text)
    vocab_tokens = load_vocab()["tokens"]
    valid_invs = {
        tok for tok, meta in vocab_tokens.items() if meta["category"] in {"inv_tier1", "inv_tier2"}
    }

    split_match = None
    matched_rel = ""
    flip_sides = False
    for pat, rel_tok, flip in _RELATION_PATTERNS:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m is not None:
            split_match = m
            matched_rel = rel_tok
            flip_sides = flip
            break

    if split_match is None:
        raise DSLParseError(f"Could not find a comparison relation (<=, >=, <, >, =) in: {text!r}")

    left_raw = text[: split_match.start()]
    right_raw = text[split_match.end() :]

    lhs = _parse_english_expr(left_raw, valid_invs)
    rhs = _parse_english_expr(right_raw, valid_invs)
    if flip_sides:
        lhs, rhs = rhs, lhs

    spec = ConjectureSpec(
        graph_class=graph_class,
        relation=matched_rel,
        lhs=lhs,
        rhs=rhs,
    )
    encode_conjecture(spec, mode="CONJECTURE")
    return spec


def _is_rewrite_faithful(original: str, rewritten: str) -> bool:
    """Verify an LLM English rewrite preserves every explicit numeric literal and graph class."""
    if not rewritten or len(rewritten.strip()) < 4:
        return False
    orig_cls = _detect_graph_class(original)
    if orig_cls != "CLASS_CONN" and _detect_graph_class(rewritten) != orig_cls:
        return False
    orig_nums = re.findall(r"(?<![A-Za-z_])\d+(?:\.\d+)?", original)
    for num_str in orig_nums:
        if re.search(r"(?<![A-Za-z_0-9.])" + re.escape(num_str) + r"(?![A-Za-z_0-9.])", rewritten):
            continue
        frac_str = str(Fraction(num_str))
        if "/" in frac_str and frac_str in rewritten:
            continue
        return False
    return True


class NarratorBrain:
    """Middleman combining neural translation (with strict DSL gate) and plain-English explanations."""

    def __init__(
        self,
        model: NarratorTransformer | None = None,
        tokenizer: NarratorTokenizer | None = None,
        device: str | torch.device = "cpu",
        discoveries_dir: str | Path | None = None,
        normalizer_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer if tokenizer is not None else NarratorTokenizer()
        self.device = torch.device(device)
        self.normalizer_fn = normalizer_fn
        self.lemma_bank = LemmaBank()
        disc_root = (
            Path(discoveries_dir)
            if discoveries_dir is not None
            else (Path(__file__).resolve().parents[2] / "data" / "discoveries")
        )
        if disc_root.is_dir():
            self.lemma_bank.load_discoveries_dir(disc_root)

    @staticmethod
    def _is_neural_aligned(text: str, neural_spec: ConjectureSpec) -> bool:
        """Verify neural DSL contains the expected graph class and every explicit invariant named in text."""
        if neural_spec.graph_class != _detect_graph_class(text):
            return False
        low = text.lower()
        spec_tokens = {neural_spec.relation, *to_prefix_tokens(neural_spec.lhs), *to_prefix_tokens(neural_spec.rhs)}
        covered_spans: list[tuple[int, int]] = []
        for syn, inv_tok in _INV_SYNONYMS:
            for match in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(syn) + r"(?![A-Za-z0-9_])", low):
                s0, s1 = match.span()
                if any(a <= s0 and s1 <= b for a, b in covered_spans):
                    continue
                covered_spans.append((s0, s1))
                if inv_tok not in spec_tokens:
                    return False
        return True

    @torch.no_grad()
    def english_to_spec(self, text: str) -> tuple[ConjectureSpec, str]:
        """Translate English to a strictly validated ConjectureSpec with a faithfulness gate."""
        det_spec: ConjectureSpec | None = None
        det_err: DSLParseError | None = None
        try:
            det_spec = deterministic_english_to_spec(text)
        except DSLParseError as exc:
            det_err = exc

        neural_spec: ConjectureSpec | None = None
        if self.model is not None:
            src_ids = torch.tensor(
                [self.tokenizer.encode_english(text, task_token="<TASK_EN2DSL>")],
                dtype=torch.long,
                device=self.device,
            )
            gen_ids = self.model.generate(src_ids, max_new_tokens=64)
            dsl_tokens = self.tokenizer.decode_dsl_tokens(gen_ids)
            if len(dsl_tokens) >= 8 and dsl_tokens[0] == "BOS" and dsl_tokens[-1] == "EOS":
                try:
                    cls_tok = dsl_tokens[2]
                    rel_toks = dsl_tokens[4:-1]
                    cand = parse_relation_prefix(rel_toks, graph_class=cls_tok)
                    encode_conjecture(cand, mode="CONJECTURE")
                    neural_spec = cand
                except (DSLParseError, IndexError, KeyError):
                    neural_spec = None

        if det_spec is not None:
            if neural_spec is not None and encode_conjecture(neural_spec, mode="CONJECTURE") == encode_conjecture(
                det_spec, mode="CONJECTURE"
            ):
                return neural_spec, "neural_verified"
            if self.model is not None and neural_spec is not None:
                return det_spec, "deterministic_verified"
            return det_spec, "deterministic"

        if neural_spec is not None and self._is_neural_aligned(text, neural_spec):
            return neural_spec, "neural"

        if self.normalizer_fn is not None:
            rewritten = self.normalizer_fn(text)
            if rewritten and _is_rewrite_faithful(text, rewritten):
                try:
                    norm_spec = deterministic_english_to_spec(rewritten)
                    return norm_spec, "llm_normalized_verified"
                except DSLParseError:
                    pass

        if det_err is not None:
            raise det_err
        raise DSLParseError(f"Could not faithfully translate question into DSL: {text!r}")

    def explain_spec(self, spec: ConjectureSpec) -> str:
        """Render a ConjectureSpec into clear human-readable text + prefix summary."""
        cls_names = {
            "CLASS_CONN": "all connected graphs (n >= 3)",
            "CLASS_TREE": "all trees (n >= 3)",
            "CLASS_BIP": "all connected bipartite graphs",
            "CLASS_REG": "all connected regular graphs",
            "CLASS_CUBIC": "all connected cubic (3-regular) graphs",
            "CLASS_TRIFREE": "all connected triangle-free graphs",
            "CLASS_CLAWFREE": "all connected claw-free graphs",
            "CLASS_PLANAR": "all connected planar graphs",
        }
        rel_words = {"LEQ": "<=", "LT": "<", "EQ": "="}[spec.relation]
        prefix = [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs)
        return (
            f"Domain: {cls_names.get(spec.graph_class, spec.graph_class)} | "
            f"LaTeX: {to_latex(spec)} | Prefix ({rel_words}): {' '.join(prefix)}"
        )

    def build_proof_steps(self, spec: ConjectureSpec, proof_res: ProofResult) -> list[dict[str, Any]]:
        """Build structured step-by-step proof data with clean LaTeX expressions."""
        if not proof_res.proved:
            return []
        env = ProofEnv(spec)
        steps: list[dict[str, Any]] = [
            {
                "step": 0,
                "title": "Rewrite inequality as a non-negative gap",
                "goal_latex": rf"{sympy.latex(env.goal)} \ge 0",
            }
        ]
        for i, tac in enumerate(proof_res.tactics, start=1):
            res = env.step(tac)
            if tac in {"TAC_TRANSITIVE_UB", "TAC_TRANSITIVE_LB", "TAC_EDGE_COMPLETE"} and res.message:
                desc = res.message
            else:
                desc = _HUMAN_TACTIC_NAME.get(tac, tac)
            steps.append(
                {
                    "step": i,
                    "title": desc,
                    "goal_latex": rf"{sympy.latex(res.goal)} \ge 0",
                }
            )
        return steps

    def explain_proof(self, spec: ConjectureSpec, proof_res: ProofResult) -> str:
        """Turn a verified ProofEnv tactic sequence into a step-by-step plain-English proof."""
        if not proof_res.proved:
            return "No formal proof was found within the search budget."
        cls_label = _HUMAN_CLASS_NAME.get(spec.graph_class, "connected graphs")
        env = ProofEnv(spec)
        lines = [
            f"Proved true for all {cls_label}.",
            f"Starting from the non-negative gap ${sympy.latex(env.goal)} \\ge 0$:",
        ]
        for i, tac in enumerate(proof_res.tactics, start=1):
            res = env.step(tac)
            if tac in {"TAC_TRANSITIVE_UB", "TAC_TRANSITIVE_LB", "TAC_EDGE_COMPLETE"} and res.message:
                desc = res.message
            else:
                desc = _HUMAN_TACTIC_NAME.get(tac, tac)
            lines.append(f"• Step {i} — {desc}: remaining gap ${sympy.latex(res.goal)} \\ge 0$")
        lines.append("Every step passed exact symbolic checks. QED.")
        return "\n".join(lines)

    def explain_disproof(self, spec: ConjectureSpec, refute_res: RefuteResult) -> str:
        """Turn a 50-digit audited counterexample into a plain-English explanation."""
        if not refute_res.refuted or refute_res.graph is None or refute_res.audit_verdict is None:
            return "No counterexample was found."
        g = refute_res.graph
        cls_label = _HUMAN_CLASS_NAME.get(spec.graph_class, "connected graphs")
        named = identify_named_graph(g)
        name_tag = f" ({named.name})" if named is not None else ""
        try:
            margin_approx = f"{float(refute_res.audit_verdict.margin_50dp):.6g}"
        except ValueError:
            margin_approx = str(refute_res.audit_verdict.margin_50dp)
        return (
            f"DISPROVED (FALSE) for {cls_label}.\n\n"
            f"Counterexample: a simple connected graph with {g.number_of_nodes()} vertices and "
            f"{g.number_of_edges()} edges{name_tag}, where the left side exceeds the right side by "
            f"≈ {margin_approx} (verified to 50 decimal places)."
        )

    def explain_extremal(self, spec: ConjectureSpec, ext_res: ExtremalResult) -> str:
        """Summarize extremal boundary findings and invariant drivers in plain English."""
        cls_label = _HUMAN_CLASS_NAME.get(spec.graph_class, "connected graphs")
        lines = [
            f"No counterexample was found across tested {cls_label}.",
            f"Closest observed margin to equality: {ext_res.best_margin:.6f}.",
        ]
        if ext_res.top_graphs:
            top0 = ext_res.top_graphs[0]
            named = identify_named_graph(top0["graph6"])
            tag = f" ({named.name})" if named is not None else ""
            lines.append(
                f"Sharpest witness graph has {top0['num_nodes']} vertices{tag} with margin {top0['margin']:.6f}."
            )
        if ext_res.saliency_ranking:
            top_invs = ", ".join(_HUMAN_INV_NAME.get(k, k) for k, _ in ext_res.saliency_ranking[:3])
            lines.append(f"Key properties driving the gap: {top_invs}.")
        return "\n".join(lines)

    @staticmethod
    def _counterexample_widgets(spec: ConjectureSpec, g: nx.Graph, graph6: str, margin_50dp: str) -> list[dict[str, Any]]:
        named = identify_named_graph(g)
        title = (
            f"Counterexample: {named.name}"
            if named is not None
            else f"Counterexample ({g.number_of_nodes()} vertices, {g.number_of_edges()} edges)"
        )
        evals = sorted((float(v) for v in np.linalg.eigvalsh(nx.to_numpy_array(g, dtype=float))), reverse=True)
        return [
            {
                "type": "network_graph",
                "title": title,
                "graph6": graph6,
                "num_nodes": g.number_of_nodes(),
                "num_edges": g.number_of_edges(),
                "named": named.name if named is not None else None,
                "margin_50dp": margin_50dp,
            },
            {
                "type": "spectrum_chart",
                "title": "Adjacency Eigenvalue Spectrum",
                "values": [round(v, 4) for v in evals],
            },
        ]

    def solve_english_question(
        self,
        text: str,
        math_model: torch.nn.Module | None = None,
        simulations: int = 64,
        max_generations: int = 10,
        node_schedule: tuple[int, ...] = (4, 6, 8, 10, 12),
        seed: int = 42,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Full middleman pipeline: English -> Math Brain -> Kernel Verification -> Plain English."""
        spec, translator_source = self.english_to_spec(text)
        spec_summary = self.explain_spec(spec)
        prefix_tokens = [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs)
        if on_progress is not None:
            on_progress(
                {
                    "stage": "translated",
                    "translator_source": translator_source,
                    "graph_class": spec.graph_class,
                    "prefix_tokens": prefix_tokens,
                }
            )

        # 1. Fast screen on canonical battery subset before MCTS
        if on_progress is not None:
            on_progress({"stage": "screening", "message": "Screening 64 canonical graphs..."})
        battery = build_screening_battery(seed=seed, target_size=64)
        screen_res = evaluate_batch(spec, battery, eps=1e-7)
        for g, r in zip(battery, screen_res, strict=True):
            if r.valid and r.is_counterexample:
                verdict = audit_counterexample(spec, g, eps=1e-9)
                if verdict.verified:
                    ref_res = RefuteResult(
                        refuted=True,
                        graph=g,
                        graph6=verdict.graph6,
                        margin=r.margin,
                        audit_verdict=verdict,
                        generations_used=0,
                    )
                    return {
                        "status": "disproved",
                        "translator_source": translator_source,
                        "graph_class": spec.graph_class,
                        "prefix_tokens": prefix_tokens,
                        "latex": to_latex(spec),
                        "spec_summary": spec_summary,
                        "graph6": verdict.graph6,
                        "margin_50dp": verdict.margin_50dp,
                        "explanation": self.explain_disproof(spec, ref_res),
                        "widgets": self._counterexample_widgets(spec, g, verdict.graph6, verdict.margin_50dp),
                    }

        # 2. Symbolic proof attempt via MCTS
        if spec.relation in {"LEQ", "LT"}:
            if on_progress is not None:
                on_progress({"stage": "proving", "message": f"Running MCTS proof search ({simulations} sims)..."})
            prover = MCTSProver(model=math_model, device=self.device, seed=seed, lemma_bank=self.lemma_bank)
            proof_res = prover.prove(spec, simulations=simulations)
            if proof_res.proved:
                return {
                    "status": "proved",
                    "translator_source": translator_source,
                    "graph_class": spec.graph_class,
                    "prefix_tokens": prefix_tokens,
                    "latex": to_latex(spec),
                    "spec_summary": spec_summary,
                    "tactics": proof_res.tactics,
                    "explanation": self.explain_proof(spec, proof_res),
                    "widgets": [
                        {
                            "type": "proof_steps",
                            "title": "Verified Proof Steps",
                            "steps": self.build_proof_steps(spec, proof_res),
                        }
                    ],
                }

        # 3. Deep Cross-Entropy RL counterexample hunt
        if on_progress is not None:
            on_progress({"stage": "ce_rl_start", "message": "Running Cross-Entropy RL counterexample search..."})
        refuter = CERefuter(
            model=math_model,
            device=self.device,
            population_size=64,
            generations_per_order=max_generations,
            seed=seed,
        )
        ref_res = refuter.refute(
            spec,
            node_schedule=node_schedule,
            max_generations=max_generations,
            on_progress=on_progress,
        )
        if ref_res.refuted and ref_res.audit_verdict is not None:
            return {
                "status": "disproved",
                "translator_source": translator_source,
                "graph_class": spec.graph_class,
                "prefix_tokens": prefix_tokens,
                "latex": to_latex(spec),
                "spec_summary": spec_summary,
                "graph6": ref_res.audit_verdict.graph6,
                "margin_50dp": ref_res.audit_verdict.margin_50dp,
                "explanation": self.explain_disproof(spec, ref_res),
                "widgets": self._counterexample_widgets(
                    spec,
                    ref_res.graph,
                    ref_res.audit_verdict.graph6,
                    ref_res.audit_verdict.margin_50dp,
                ),
            }

        # 4. Unbroken survivor -> Extremal & saliency summary
        opt = ExtremalOptimizer(top_k=5, generations=3, population_size=32, seed=seed)
        ext_res = opt.optimize(spec, order=6)
        ext_widgets: list[dict[str, Any]] = []
        if ext_res.top_graphs:
            top0 = ext_res.top_graphs[0]
            named0 = identify_named_graph(top0["graph6"])
            ext_widgets.append(
                {
                    "type": "network_graph",
                    "title": f"Sharpest Witness: {named0.name}" if named0 else f"Sharpest Witness ({top0['num_nodes']} vertices)",
                    "graph6": top0["graph6"],
                    "num_nodes": top0["num_nodes"],
                    "num_edges": None,
                    "named": named0.name if named0 else None,
                    "margin_50dp": f"{top0['margin']:.6f}",
                }
            )
        return {
            "status": "unbroken",
            "translator_source": translator_source,
            "graph_class": spec.graph_class,
            "prefix_tokens": prefix_tokens,
            "latex": to_latex(spec),
            "spec_summary": spec_summary,
            "best_margin": ext_res.best_margin,
            "top_graphs": ext_res.top_graphs,
            "explanation": self.explain_extremal(spec, ext_res),
            "widgets": ext_widgets,
        }
