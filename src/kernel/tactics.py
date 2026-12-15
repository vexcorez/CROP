"""Zero-hallucination SymPy symbolic proof engine (ProofEnv) for CROP."""

from __future__ import annotations

from dataclasses import dataclass

import sympy

from src.dsl.ast_nodes import ConjectureSpec
from src.dsl.tokenizer import get_vocab_tokens, to_sympy

_NONNEG_SYMBOLS_CACHE: dict[str, sympy.Symbol] = {}


def _get_shift_sym(name: str, positive: bool = False) -> sympy.Symbol:
    key = f"{name}_{'pos' if positive else 'nonneg'}"
    if key not in _NONNEG_SYMBOLS_CACHE:
        if positive:
            _NONNEG_SYMBOLS_CACHE[key] = sympy.Symbol(name, real=True, positive=True)
        else:
            _NONNEG_SYMBOLS_CACHE[key] = sympy.Symbol(name, real=True, nonnegative=True)
    return _NONNEG_SYMBOLS_CACHE[key]


def _build_domain_substitutions(
    symbols: dict[str, sympy.Symbol],
    graph_class: str,
) -> dict[sympy.Symbol, sympy.Expr]:
    """Build shifted non-negative parameterizations encoding graph-domain assumptions."""
    u_n = _get_shift_sym("u_n", positive=False)
    u_m = _get_shift_sym("u_m", positive=False)
    u_dmin = _get_shift_sym("u_dmin", positive=False)
    u_davg = _get_shift_sym("u_davg", positive=True)
    u_dmax = _get_shift_sym("u_dmax", positive=False)
    u_lam1 = _get_shift_sym("u_lam1", positive=True)
    u_mu2 = _get_shift_sym("u_mu2", positive=True)
    u_mun = _get_shift_sym("u_mun", positive=True)
    u_energy = _get_shift_sym("u_energy", positive=True)
    u_sgap = _get_shift_sym("u_sgap", positive=True)
    u_diam = _get_shift_sym("u_diam", positive=False)
    u_rad = _get_shift_sym("u_rad", positive=False)
    u_wiener = _get_shift_sym("u_wiener", positive=False)
    u_randic = _get_shift_sym("u_randic", positive=True)
    u_harm = _get_shift_sym("u_harm", positive=True)
    u_zagreb = _get_shift_sym("u_zagreb", positive=False)
    u_match = _get_shift_sym("u_match", positive=False)
    u_tri = _get_shift_sym("u_tri", positive=False)
    u_alpha = _get_shift_sym("u_alpha", positive=False)
    u_omega = _get_shift_sym("u_omega", positive=False)
    u_chi = _get_shift_sym("u_chi", positive=False)
    u_dom = _get_shift_sym("u_dom", positive=False)
    u_zf = _get_shift_sym("u_zf", positive=False)

    n_expr = u_n + 3
    m_expr = u_m + u_n + 2  # m >= n - 1 >= 2
    if graph_class == "CLASS_TREE":
        m_expr = u_n + 2
    elif graph_class == "CLASS_CUBIC":
        m_expr = sympy.Rational(3, 2) * n_expr

    subs: dict[sympy.Symbol, sympy.Expr] = {}
    mapping: dict[str, sympy.Expr] = {
        "N": n_expr,
        "M": m_expr,
        "D_MIN": (
            sympy.Integer(3)
            if graph_class == "CLASS_CUBIC"
            else (sympy.Integer(1) if graph_class == "CLASS_TREE" else (u_dmin + 1))
        ),
        "D_AVG": sympy.Integer(3) if graph_class == "CLASS_CUBIC" else (u_davg + 1),
        "D_MAX": sympy.Integer(3) if graph_class == "CLASS_CUBIC" else (u_dmax + 2),
        "LAM_1": sympy.Integer(3) if graph_class == "CLASS_CUBIC" else (u_lam1 + 1),
        "LAM_2": (
            _get_shift_sym("u_lam2", positive=False)
            if graph_class in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"}
            else sympy.Symbol("LAM_2", real=True)
        ),
        "MU_2": u_mu2,
        "MU_N": u_mun,
        "ENERGY": u_energy + 2,
        "SPEC_GAP": u_sgap,
        "DIAM": u_diam + 1,
        "RAD": u_rad + 1,
        "WIENER": u_wiener + 3,
        "RANDIC": u_randic,
        "HARMONIC": u_harm,
        "ZAGREB_1": u_zagreb + 6,
        "MATCHING": u_match + 1,
        "TRIANGLES": (
            sympy.Integer(0)
            if graph_class in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"}
            else u_tri
        ),
        "ALPHA": u_alpha + 1,
        "OMEGA": (
            sympy.Integer(2)
            if graph_class in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"}
            else (u_omega + 2)
        ),
        "CHI": (
            sympy.Integer(2)
            if graph_class in {"CLASS_TREE", "CLASS_BIP"}
            else (u_chi + 2)
        ),
        "DOM": u_dom + 1,
        "ZERO_FORCE": u_zf + 1,
    }
    for tok, sym in symbols.items():
        if tok in mapping:
            subs[sym] = mapping[tok]
    return subs


def _is_manifestly_nonnegative(
    expr: sympy.Expr,
    symbols: dict[str, sympy.Symbol],
    graph_class: str,
) -> bool:
    """Conservatively check if expr >= 0 holds everywhere on the graph domain."""
    if expr == 0:
        return True
    if expr.is_nonnegative is True:
        return True

    subs = _build_domain_substitutions(symbols, graph_class)
    shifted = expr.subs(subs)
    if shifted == 0 or shifted.is_nonnegative is True:
        return True

    # Reject if any unshifted unknown-sign symbols remain (e.g., LAM_2, LAM_N)
    if any(s in shifted.free_symbols for s in symbols.values()):
        return False

    combined = sympy.together(shifted)
    num, den = sympy.fraction(combined)
    num_exp = sympy.expand(num)
    den_exp = sympy.expand(den)

    return bool(_terms_all_nonnegative(num_exp) and _terms_all_positive(den_exp))


def _terms_all_nonnegative(expr: sympy.Expr) -> bool:
    if expr.is_nonnegative is True:
        return True
    terms = expr.as_ordered_terms()
    for term in terms:
        if term.is_nonnegative is True:
            continue
        return False
    return True


def _terms_all_positive(expr: sympy.Expr) -> bool:
    if expr.is_positive is True:
        return True
    terms = expr.as_ordered_terms()
    # Sum of nonnegative terms with at least one positive term
    has_pos = False
    for term in terms:
        if term.is_positive is True:
            has_pos = True
        elif term.is_nonnegative is True:
            continue
        else:
            return False
    return has_pos


def _split_pos_neg_terms(
    expr: sympy.Expr,
    symbols: dict[str, sympy.Symbol],
    graph_class: str,
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """Split expr = B - A where both B >= 0 and A >= 0 on the domain, if possible."""
    pos_parts: list[sympy.Expr] = []
    neg_parts: list[sympy.Expr] = []
    for term in expr.as_ordered_terms():
        if _is_manifestly_nonnegative(term, symbols, graph_class):
            pos_parts.append(term)
        elif _is_manifestly_nonnegative(-term, symbols, graph_class):
            neg_parts.append(-term)
        else:
            return None
    if not pos_parts or not neg_parts:
        return None
    return sympy.Add(*pos_parts), sympy.Add(*neg_parts)


@dataclass(frozen=True)
class StepResult:
    """Result of applying a tactic in ProofEnv."""

    goal: sympy.Expr
    done: bool
    valid: bool
    message: str


class ProofEnv:
    """Gym-like symbolic proof environment enforcing step-by-step soundness."""

    def __init__(self, spec: ConjectureSpec) -> None:
        if spec.relation not in {"LEQ", "LT"}:
            raise ValueError(f"ProofEnv supports LEQ/LT goals, got {spec.relation!r}")
        self.spec = spec
        self.symbols: dict[str, sympy.Symbol] = {}
        self._tactic_tokens = tuple(get_vocab_tokens("tactic"))
        self.goal: sympy.Expr = sympy.Integer(0)
        self.done: bool = False
        self.history: list[str] = []
        self.reset()

    def _sym(self, tok: str) -> sympy.Symbol:
        if tok not in self.symbols:
            self.symbols[tok] = sympy.Symbol(tok, real=True)
        return self.symbols[tok]

    def reset(self) -> sympy.Expr:
        """Reset proof state to initial gap D = RHS - LHS >= 0."""
        self.symbols = {}
        lhs_sym = to_sympy(self.spec.lhs, self.symbols)
        rhs_sym = to_sympy(self.spec.rhs, self.symbols)
        self.goal = rhs_sym - lhs_sym
        self.done = False
        self.history = []
        return self.goal

    def _can_substitute_lower(self, var_tok: str) -> bool:
        """Check if replacing var_tok with a smaller expression weakens D (dD/dvar >= 0)."""
        if var_tok not in self.symbols:
            return False
        sym = self.symbols[var_tok]
        if sym not in self.goal.free_symbols:
            return False
        deriv = sympy.diff(self.goal, sym)
        return _is_manifestly_nonnegative(deriv, self.symbols, self.spec.graph_class)

    def _can_substitute_upper(self, var_tok: str) -> bool:
        """Check if replacing var_tok with a larger expression weakens D (dD/dvar <= 0)."""
        if var_tok not in self.symbols:
            return False
        sym = self.symbols[var_tok]
        if sym not in self.goal.free_symbols:
            return False
        deriv = sympy.diff(self.goal, sym)
        return _is_manifestly_nonnegative(-deriv, self.symbols, self.spec.graph_class)

    def _try_apply(self, tactic_token: str, mutate: bool) -> tuple[bool, sympy.Expr, bool, str]:
        """Validate (and optionally apply) a tactic, returning (valid, new_goal, done, msg)."""
        if self.done:
            return False, self.goal, True, "Proof already closed"

        g = self.goal
        cls = self.spec.graph_class

        if tactic_token == "TAC_HANDSHAKE":
            if "D_AVG" not in self.symbols or self.symbols["D_AVG"] not in g.free_symbols:
                return False, g, False, "D_AVG not present in goal"
            new_g = g.subs(self._sym("D_AVG"), 2 * self._sym("M") / self._sym("N"))
            return True, new_g, False, "Applied Handshaking lemma"

        if tactic_token == "TAC_RAYLEIGH_LOW":
            if not self._can_substitute_lower("LAM_1"):
                return False, g, False, "Monotonicity check failed for LAM_1 >= D_AVG"
            new_g = g.subs(self._sym("LAM_1"), self._sym("D_AVG"))
            return True, new_g, False, "Applied Rayleigh lower bound"

        if tactic_token == "TAC_SPEC_DELTA_UP":
            if not self._can_substitute_upper("LAM_1"):
                return False, g, False, "Monotonicity check failed for LAM_1 <= D_MAX"
            new_g = g.subs(self._sym("LAM_1"), self._sym("D_MAX"))
            return True, new_g, False, "Applied Perron upper bound"

        if tactic_token == "TAC_SPEC_EDGE_UP":
            if not self._can_substitute_upper("LAM_1"):
                return False, g, False, "Monotonicity check failed for LAM_1 <= sqrt(2m)"
            new_g = g.subs(self._sym("LAM_1"), sympy.sqrt(2 * self._sym("M")))
            return True, new_g, False, "Applied spectral edge bound"

        if tactic_token == "TAC_DEG_ORDER":
            if self._can_substitute_lower("D_MAX"):
                new_g = g.subs(self._sym("D_MAX"), self._sym("D_AVG"))
                return True, new_g, False, "Applied D_MAX >= D_AVG"
            if self._can_substitute_upper("D_MIN"):
                new_g = g.subs(self._sym("D_MIN"), self._sym("D_AVG"))
                return True, new_g, False, "Applied D_MIN <= D_AVG"
            return False, g, False, "Degree order monotonicity check failed"

        if tactic_token == "TAC_EDGE_COMPLETE":
            if not self._can_substitute_upper("M"):
                return False, g, False, "Monotonicity check failed for simple edge cap"
            n = self._sym("N")
            if cls == "CLASS_PLANAR":
                new_g = g.subs(self._sym("M"), 3 * n - 6)
                return True, new_g, False, "Applied Euler's planar edge bound (m <= 3n - 6)"
            new_g = g.subs(self._sym("M"), n * (n - 1) / 2)
            return True, new_g, False, "Applied simple graph edge upper bound"

        if tactic_token == "TAC_TREE_LOWER":
            if not self._can_substitute_lower("M"):
                return False, g, False, "Monotonicity check failed for m >= n - 1"
            n = self._sym("N")
            new_g = g.subs(self._sym("M"), n - 1)
            return True, new_g, False, "Applied connected edge lower bound"

        if tactic_token == "TAC_WILF_UP":
            if not self._can_substitute_upper("CHI"):
                return False, g, False, "Monotonicity check failed for CHI <= LAM_1 + 1"
            new_g = g.subs(self._sym("CHI"), self._sym("LAM_1") + 1)
            return True, new_g, False, "Applied Wilf's theorem"

        if tactic_token == "TAC_CLIQUE_CHI":
            if not self._can_substitute_upper("OMEGA"):
                return False, g, False, "Monotonicity check failed for OMEGA <= CHI"
            new_g = g.subs(self._sym("OMEGA"), self._sym("CHI"))
            return True, new_g, False, "Applied omega <= chi"

        if tactic_token == "TAC_ALPHA_CHI":
            if not self._can_substitute_lower("ALPHA"):
                return False, g, False, "Monotonicity check failed for ALPHA >= N / CHI"
            new_g = g.subs(self._sym("ALPHA"), self._sym("N") / self._sym("CHI"))
            return True, new_g, False, "Applied alpha * chi >= n"

        if tactic_token == "TAC_MATCH_ORDER":
            if not self._can_substitute_upper("MATCHING"):
                return False, g, False, "Monotonicity check failed for MATCHING <= N/2"
            new_g = g.subs(self._sym("MATCHING"), self._sym("N") / 2)
            return True, new_g, False, "Applied 2*nu <= n"

        if tactic_token == "TAC_DIAM_RAD":
            if self._can_substitute_lower("DIAM"):
                new_g = g.subs(self._sym("DIAM"), self._sym("RAD"))
                return True, new_g, False, "Applied r <= D"
            if self._can_substitute_upper("DIAM"):
                new_g = g.subs(self._sym("DIAM"), 2 * self._sym("RAD"))
                return True, new_g, False, "Applied D <= 2r"
            return False, g, False, "Metric monotonicity check failed"

        if tactic_token == "TAC_MCCLELLAND":
            if not self._can_substitute_upper("ENERGY"):
                return False, g, False, "Monotonicity check failed for ENERGY <= sqrt(2mn)"
            new_g = g.subs(self._sym("ENERGY"), sympy.sqrt(2 * self._sym("M") * self._sym("N")))
            return True, new_g, False, "Applied McClelland bound"

        if tactic_token == "TAC_ZAGREB_CS":
            if not self._can_substitute_lower("ZAGREB_1"):
                return False, g, False, "Monotonicity check failed for M_1 >= 4m^2/n"
            new_g = g.subs(self._sym("ZAGREB_1"), 4 * (self._sym("M") ** 2) / self._sym("N"))
            return True, new_g, False, "Applied Zagreb Cauchy-Schwarz bound"

        if tactic_token == "TAC_RANDIC_BOUND":
            if not self._can_substitute_upper("RANDIC"):
                return False, g, False, "Monotonicity check failed for R <= n/2"
            new_g = g.subs(self._sym("RANDIC"), self._sym("N") / 2)
            return True, new_g, False, "Applied Randic upper bound"

        if tactic_token == "TAC_MANTEL":
            if cls not in {"CLASS_TRIFREE", "CLASS_BIP", "CLASS_TREE"}:
                return False, g, False, "Mantel requires triangle-free or bipartite class"
            if not self._can_substitute_upper("M"):
                return False, g, False, "Monotonicity check failed for m <= n^2/4"
            new_g = g.subs(self._sym("M"), (self._sym("N") ** 2) / 4)
            return True, new_g, False, "Applied Mantel's theorem"

        if tactic_token == "TAC_AM_GM":
            if self.history.count("TAC_AM_GM") >= 2 or sympy.count_ops(g) > 45:
                return False, g, False, "AM-GM step cap reached"
            for atom in g.atoms(sympy.Pow):
                if atom.exp == sympy.Rational(1, 2) and isinstance(atom.base, sympy.Mul):
                    factors = list(atom.base.args)
                    if len(factors) >= 2:
                        a_part = factors[0]
                        b_part = sympy.Mul(*factors[1:])
                        if _is_manifestly_nonnegative(a_part, self.symbols, cls) and _is_manifestly_nonnegative(
                            b_part, self.symbols, cls
                        ):
                            u_sub = sympy.Symbol("__amgm_u__", real=True)
                            deriv = sympy.diff(g.subs(atom, u_sub), u_sub).subs(u_sub, atom)
                            if _is_manifestly_nonnegative(-deriv, self.symbols, cls):
                                new_g = sympy.expand(g.subs(atom, (a_part + b_part) / 2))
                                if new_g != g and sympy.count_ops(new_g) <= 80:
                                    return True, new_g, False, f"Applied AM-GM ({atom} <= ({a_part} + {b_part})/2)"
            terms = list(g.as_ordered_terms())
            pos_terms = [t for t in terms if _is_manifestly_nonnegative(t, self.symbols, cls)]
            neg_rads = [t for t in terms if t.has(sympy.Pow) and _is_manifestly_nonnegative(-t, self.symbols, cls)]
            if len(pos_terms) >= 2 and neg_rads:
                for i in range(len(pos_terms)):
                    for j in range(i + 1, len(pos_terms)):
                        ta, tb = pos_terms[i], pos_terms[j]
                        gm_term = 2 * sympy.sqrt(ta * tb)
                        new_g = sympy.expand(g - ta - tb + gm_term)
                        if new_g != g and sympy.count_ops(new_g) <= 80:
                            return True, new_g, False, f"Applied AM-GM ({ta} + {tb} >= 2*sqrt({ta}*{tb}))"
            return False, g, False, "No applicable AM-GM pattern"

        if tactic_token == "TAC_SQUARE_POS":
            has_radical = any(
                isinstance(atom, sympy.Pow) and atom.exp.is_Rational and not atom.exp.is_Integer
                for atom in g.atoms(sympy.Pow)
            )
            sq_used = self.history.count("TAC_SQUARE_POS")
            if sq_used >= 2 or (not has_radical and sq_used >= 1) or sympy.count_ops(g) > 35:
                return False, g, False, "Squaring cap reached (prevents exponential degree blowup)"
            split = _split_pos_neg_terms(g, self.symbols, cls)
            if split is None:
                return False, g, False, "Cannot confirm both sides non-negative for squaring"
            b_expr, a_expr = split
            new_g = sympy.expand(b_expr**2 - a_expr**2)
            if new_g == g or sympy.count_ops(new_g) > 90:
                return False, g, False, "Squaring produced no useful simplification"
            return True, new_g, False, "Squared both non-negative sides"

        if tactic_token == "TAC_DIFF_EXPAND":
            new_g = sympy.expand(sympy.together(g))
            if new_g == g:
                return False, g, False, "Expression is already expanded"
            return True, new_g, False, "Expanded and combined fractions"

        if tactic_token == "TAC_TRANSITIVE_UB":
            if cls in {"CLASS_REG", "CLASS_CUBIC"} and "LAM_1" in self.symbols and self.symbols["LAM_1"] in g.free_symbols:
                new_g = g.subs(self._sym("LAM_1"), self._sym("D_AVG"))
                return True, new_g, False, "Applied regular graph spectral equality (lambda_1 = d_avg)"
            if cls in {"CLASS_REG", "CLASS_CUBIC"} and self._can_substitute_upper("ALPHA"):
                new_g = g.subs(self._sym("ALPHA"), self._sym("N") / 2)
                return True, new_g, False, "Applied regular graph independence bound (alpha <= n / 2)"
            if cls == "CLASS_CUBIC" and self._can_substitute_upper("CHI"):
                new_g = g.subs(self._sym("CHI"), sympy.Integer(4))
                return True, new_g, False, "Applied cubic chromatic bound (chi <= 4)"
            if cls == "CLASS_PLANAR" and self._can_substitute_upper("M"):
                new_g = g.subs(self._sym("M"), 3 * self._sym("N") - 6)
                return True, new_g, False, "Applied Euler's planar edge bound (m <= 3n - 6)"
            if cls == "CLASS_PLANAR" and self._can_substitute_upper("CHI"):
                new_g = g.subs(self._sym("CHI"), sympy.Integer(4))
                return True, new_g, False, "Applied Four-Color Theorem (chi <= 4)"
            if cls == "CLASS_PLANAR" and self._can_substitute_upper("D_MIN"):
                new_g = g.subs(self._sym("D_MIN"), sympy.Integer(5))
                return True, new_g, False, "Applied Euler's planar min-degree bound (delta <= 5)"
            if cls in {"CLASS_BIP", "CLASS_TREE"} and self._can_substitute_upper("CHI"):
                new_g = g.subs(self._sym("CHI"), sympy.Integer(2))
                return True, new_g, False, "Applied bipartite 2-colorability (chi = 2)"
            if cls in {"CLASS_BIP", "CLASS_TREE", "CLASS_TRIFREE"} and self._can_substitute_upper("OMEGA"):
                new_g = g.subs(self._sym("OMEGA"), sympy.Integer(2))
                return True, new_g, False, "Applied triangle-free clique bound (omega = 2)"
            if self._can_substitute_upper("MU_N"):
                if (
                    "N" in self.symbols
                    and self.symbols["N"] in g.free_symbols
                    and ("D_MAX" not in self.symbols or self.symbols["D_MAX"] not in g.free_symbols)
                ):
                    new_g = g.subs(self._sym("MU_N"), self._sym("N"))
                    return True, new_g, False, "Applied Laplacian order bound (mu_n <= n)"
                new_g = g.subs(self._sym("MU_N"), 2 * self._sym("D_MAX"))
                return True, new_g, False, "Applied Anderson-Morley Laplacian bound (mu_n <= 2*Delta)"
            if cls in {"CLASS_TRIFREE", "CLASS_BIP", "CLASS_TREE"} and self._can_substitute_upper("LAM_1"):
                new_g = g.subs(self._sym("LAM_1"), sympy.sqrt(self._sym("M")))
                return True, new_g, False, "Applied Nosal spectral bound (lambda_1 <= sqrt(m))"
            if self._can_substitute_upper("LAM_2"):
                new_g = g.subs(self._sym("LAM_2"), self._sym("LAM_1"))
                return True, new_g, False, "Applied spectral ordering (lambda_2 <= lambda_1)"
            if self._can_substitute_upper("HARMONIC"):
                new_g = g.subs(self._sym("HARMONIC"), self._sym("RANDIC"))
                return True, new_g, False, "Applied AM-GM edge bound (H(G) <= R(G))"
            if cls in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"} and self._can_substitute_upper("MU_2"):
                new_g = g.subs(self._sym("MU_2"), self._sym("D_MIN"))
                return True, new_g, False, "Applied Fiedler algebraic connectivity bound (mu_2 <= delta)"
            return False, g, False, "No transitive UB applicable"

        if tactic_token == "TAC_TRANSITIVE_LB":
            if cls == "CLASS_TREE" and "M" in self.symbols and self.symbols["M"] in g.free_symbols:
                new_g = g.subs(self._sym("M"), self._sym("N") - 1)
                return True, new_g, False, "Applied tree edge identity (m = n - 1)"
            if cls == "CLASS_CUBIC" and "M" in self.symbols and self.symbols["M"] in g.free_symbols:
                new_g = g.subs(self._sym("M"), sympy.Rational(3, 2) * self._sym("N"))
                return True, new_g, False, "Applied cubic edge identity (2m = 3n)"
            if cls == "CLASS_CUBIC" and self._can_substitute_lower("DOM"):
                new_g = g.subs(self._sym("DOM"), self._sym("N") / 4)
                return True, new_g, False, "Applied cubic domination bound (gamma >= n / 4)"
            if cls in {"CLASS_BIP", "CLASS_TREE"} and self._can_substitute_lower("ALPHA"):
                new_g = g.subs(self._sym("ALPHA"), self._sym("N") / 2)
                return True, new_g, False, "Applied bipartite independence bound (alpha >= n / 2)"
            if self._can_substitute_lower("DOM"):
                new_g = g.subs(self._sym("DOM"), self._sym("N") / (self._sym("D_MAX") + 1))
                return True, new_g, False, "Applied degree domination lower bound (gamma >= n / (Delta + 1))"
            if self._can_substitute_lower("WIENER"):
                new_g = g.subs(self._sym("WIENER"), self._sym("M"))
                return True, new_g, False, "Applied edge-distance Wiener lower bound (W(G) >= m)"
            return False, g, False, "No transitive LB applicable"

        if tactic_token == "TAC_CLOSE_DOMAIN":
            if _is_manifestly_nonnegative(g, self.symbols, cls):
                return True, g, True, "QED: goal is manifestly non-negative on domain"
            return False, g, False, "Goal is not manifestly non-negative on domain"

        return False, g, False, f"Unknown tactic token: {tactic_token!r}"

    def legal_actions(self) -> list[str]:
        """Return all tactic tokens whose soundness preconditions currently hold."""
        if self.done:
            return []
        legal: list[str] = []
        for tok in self._tactic_tokens:
            valid, _, _, _ = self._try_apply(tok, mutate=False)
            if valid:
                legal.append(tok)
        return legal

    def step(self, tactic_token: str) -> StepResult:
        """Apply a tactic token if sound, returning the updated StepResult."""
        valid, new_g, is_done, msg = self._try_apply(tactic_token, mutate=True)
        if valid:
            self.goal = new_g
            self.done = is_done
            self.history.append(tactic_token)
        return StepResult(goal=self.goal, done=self.done, valid=valid, message=msg)
