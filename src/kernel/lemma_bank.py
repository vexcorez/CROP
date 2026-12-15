"""Verified Symbolic Lemma Bank so newly proved theorems compound CROP's proof strength."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import sympy

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.tokenizer import (
    ast_hash,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
    to_sympy,
)
from src.kernel.tactics import ProofEnv, _is_manifestly_nonnegative

_SLOW_SYMPY_FUNCS = (sympy.Min, sympy.Max, sympy.log, sympy.Abs)


@dataclass(frozen=True)
class VerifiedLemma:
    """Immutable proved conjecture whose non-negative gap can close compatible goals."""

    lemma_id: str
    graph_class: str
    gap: sympy.Expr
    ast_key: str
    lhs_sym_tok: str | None = None
    rhs_expr: sympy.Expr | None = None
    lhs_expr: sympy.Expr | None = None
    rhs_sym_tok: str | None = None


class LemmaBank:
    """Stores proved theorems deterministically and reuses them inside MCTSProver."""

    def __init__(self) -> None:
        self._entries: dict[str, VerifiedLemma] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def register(self, spec: ConjectureSpec, source_id: str) -> None:
        """Register a verified proved spec into the symbolic lemma bank."""
        key = ast_hash(spec)
        if key in self._entries:
            return
        env = ProofEnv(spec)
        sym_map: dict[str, sympy.Symbol] = {}
        lhs_s = to_sympy(spec.lhs, sym_map)
        rhs_s = to_sympy(spec.rhs, sym_map)
        lhs_tok = spec.lhs.token if (not spec.lhs.children and not rhs_s.has(*_SLOW_SYMPY_FUNCS)) else None
        rhs_tok = spec.rhs.token if (not spec.rhs.children and not lhs_s.has(*_SLOW_SYMPY_FUNCS)) else None
        self._entries[key] = VerifiedLemma(
            lemma_id=source_id,
            graph_class=spec.graph_class,
            gap=env.goal,
            ast_key=key,
            lhs_sym_tok=lhs_tok,
            rhs_expr=rhs_s if lhs_tok is not None else None,
            lhs_expr=lhs_s if rhs_tok is not None else None,
            rhs_sym_tok=rhs_tok,
        )

    def load_discoveries_dir(
        self,
        discoveries_dir: str | Path,
        *,
        max_entries: int = 256,
        max_sec: float = 2.0,
    ) -> int:
        """Load verified theorems from lemma_bank.jsonl, created_and_proved.jsonl, and proved.jsonl."""
        root = Path(discoveries_dir)
        added = 0
        t0 = time.perf_counter()
        for fname in ("lemma_bank.jsonl", "created_and_proved.jsonl", "proved.jsonl"):
            if len(self._entries) >= max_entries or (time.perf_counter() - t0) >= max_sec:
                break
            fpath = root / fname
            if not fpath.is_file():
                continue
            try:
                lines = fpath.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                if len(self._entries) >= max_entries or (time.perf_counter() - t0) >= max_sec:
                    break
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    prefix = rec.get("prefix_tokens")
                    cls = str(rec.get("graph_class", "CLASS_CONN"))
                    lid = str(rec.get("id", "discovered"))
                    if not isinstance(prefix, list) or len(prefix) > 18:
                        continue
                    if any(tok in ("MIN", "MAX", "LOG", "ABS") for tok in prefix):
                        continue
                    spec = parse_relation_prefix(prefix, graph_class=cls)
                    if ast_hash(spec) in self._entries:
                        continue
                    # Re-verify tactic sequence deterministically before trusting any disk JSONL lemma
                    tactics = rec.get("tactics", [])
                    if isinstance(tactics, list) and tactics:
                        env = ProofEnv(spec)
                        for tac in tactics:
                            res = env.step(str(tac))
                            if not res.valid:
                                raise DSLParseError(f"Illegal stored tactic {tac}")
                        if not env.done:
                            continue
                    before = len(self._entries)
                    self.register(spec, source_id=lid)
                    if len(self._entries) > before:
                        added += 1
                except (json.JSONDecodeError, DSLParseError, TypeError, KeyError, ValueError):
                    continue
        return added

    def promote_if_useful(
        self,
        spec: ConjectureSpec,
        tactics: list[str],
        source_id: str,
        persist_path: str | Path | None = None,
    ) -> bool:
        """Re-verify a non-trivial proof (>=2 tactics), register it, and optionally append to disk."""
        if len(tactics) < 2:
            return False
        key = ast_hash(spec)
        if key in self._entries:
            return False

        env = ProofEnv(spec)
        for tac in tactics:
            res = env.step(str(tac))
            if not res.valid:
                return False
        if not env.done:
            return False

        self.register(spec, source_id=source_id)
        if persist_path is not None:
            p = Path(persist_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "id": source_id,
                "graph_class": spec.graph_class,
                "prefix_tokens": [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs),
                "latex": to_latex(spec),
                "tactics": list(tactics),
                "ast_hash": key,
            }
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return True

    def try_close_by_lemma(self, spec: ConjectureSpec, max_ms: float = 40.0) -> str | None:
        """Return verified lemma_id if target spec's gap is provably >= a stored compatible lemma."""
        if not self._entries:
            return None
        target_env = ProofEnv(spec)
        target_gap = target_env.goal
        target_syms = target_gap.free_symbols
        target_has_slow = target_gap.has(*_SLOW_SYMPY_FUNCS)
        target_hash = ast_hash(spec)
        deadline = time.perf_counter() + max(0.005, max_ms / 1000.0)

        for entry in self._entries.values():
            if entry.graph_class != "CLASS_CONN" and entry.graph_class != spec.graph_class:
                continue
            if entry.ast_key == target_hash:
                return entry.lemma_id
            if time.perf_counter() > deadline:
                break
            entry_syms = entry.gap.free_symbols
            if entry_syms and entry_syms.isdisjoint(target_syms):
                continue
            if target_has_slow or entry.gap.has(*_SLOW_SYMPY_FUNCS):
                continue
            try:
                diff = sympy.expand(target_gap - entry.gap)
                if diff == 0 or diff.is_nonnegative is True:
                    return entry.lemma_id
                if diff.is_polynomial() and len(diff.free_symbols) <= 3 and sympy.count_ops(diff) <= 24:
                    factored = sympy.factor(diff)
                    if factored == 0 or factored.is_nonnegative is True:
                        return entry.lemma_id
            except (TypeError, ValueError, ZeroDivisionError):
                continue
        return None

    def try_rewrite_goal(
        self,
        goal: sympy.Expr,
        symbols: dict[str, sympy.Symbol],
        graph_class: str,
        max_ms: float = 25.0,
    ) -> tuple[sympy.Expr, str] | None:
        """Rewrite a monotone symbol inside `goal` using a verified lemma if it closes or simplifies it."""
        if not self._entries or goal.has(*_SLOW_SYMPY_FUNCS):
            return None
        deadline = time.perf_counter() + max(0.005, max_ms / 1000.0)
        cur_ops = sympy.count_ops(goal)

        for entry in list(self._entries.values()):
            if entry.graph_class != "CLASS_CONN" and entry.graph_class != graph_class:
                continue
            if time.perf_counter() > deadline:
                break
            # Case A: lemma says lhs_sym_tok <= rhs_expr
            if entry.lhs_sym_tok and entry.rhs_expr is not None and entry.lhs_sym_tok in symbols:
                sym = symbols[entry.lhs_sym_tok]
                if sym in goal.free_symbols:
                    try:
                        deriv = sympy.diff(goal, sym)
                        if _is_manifestly_nonnegative(-deriv, symbols, graph_class):
                            sub_map = {sympy.Symbol(k, real=True): symbols[k] for k in symbols}
                            rhs_aligned = entry.rhs_expr.subs(
                                {s: sub_map.get(s, sympy.Symbol(s.name, real=True)) for s in entry.rhs_expr.free_symbols}
                            )
                            new_g = sympy.expand(goal.subs(sym, rhs_aligned))
                            local_syms = {**symbols, **{s.name: s for s in new_g.free_symbols if s.name not in symbols}}
                            if _is_manifestly_nonnegative(new_g, local_syms, graph_class):
                                return new_g, entry.lemma_id
                            if sympy.count_ops(new_g) < cur_ops and new_g != goal:
                                return new_g, entry.lemma_id
                    except (TypeError, ValueError, ZeroDivisionError):
                        pass
            # Case B: lemma says lhs_expr <= rhs_sym_tok
            if entry.rhs_sym_tok and entry.lhs_expr is not None and entry.rhs_sym_tok in symbols:
                sym = symbols[entry.rhs_sym_tok]
                if sym in goal.free_symbols:
                    try:
                        deriv = sympy.diff(goal, sym)
                        if _is_manifestly_nonnegative(deriv, symbols, graph_class):
                            sub_map = {sympy.Symbol(k, real=True): symbols[k] for k in symbols}
                            lhs_aligned = entry.lhs_expr.subs(
                                {s: sub_map.get(s, sympy.Symbol(s.name, real=True)) for s in entry.lhs_expr.free_symbols}
                            )
                            new_g = sympy.expand(goal.subs(sym, lhs_aligned))
                            local_syms = {**symbols, **{s.name: s for s in new_g.free_symbols if s.name not in symbols}}
                            if _is_manifestly_nonnegative(new_g, local_syms, graph_class):
                                return new_g, entry.lemma_id
                            if sympy.count_ops(new_g) < cur_ops and new_g != goal:
                                return new_g, entry.lemma_id
                    except (TypeError, ValueError, ZeroDivisionError):
                        pass
        return None
