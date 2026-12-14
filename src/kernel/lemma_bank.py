"""Verified Symbolic Lemma Bank so newly proved theorems compound CROP's proof strength."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import sympy

_SLOW_SYMPY_FUNCS = (sympy.Min, sympy.Max, sympy.log, sympy.Abs)

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.tokenizer import (
    ast_hash,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
)
from src.kernel.tactics import ProofEnv


@dataclass(frozen=True)
class VerifiedLemma:
    """Immutable proved conjecture whose non-negative gap can close compatible goals."""

    lemma_id: str
    graph_class: str
    gap: sympy.Expr
    ast_key: str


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
        self._entries[key] = VerifiedLemma(
            lemma_id=source_id,
            graph_class=spec.graph_class,
            gap=env.goal,
            ast_key=key,
        )

    def load_discoveries_dir(self, discoveries_dir: str | Path) -> int:
        """Load verified theorems from proved.jsonl, created_and_proved.jsonl, and lemma_bank.jsonl."""
        root = Path(discoveries_dir)
        added = 0
        for fname in ("proved.jsonl", "created_and_proved.jsonl", "lemma_bank.jsonl"):
            fpath = root / fname
            if not fpath.is_file():
                continue
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    prefix = rec.get("prefix_tokens")
                    cls = str(rec.get("graph_class", "CLASS_CONN"))
                    lid = str(rec.get("id", "discovered"))
                    if not isinstance(prefix, list):
                        continue
                    spec = parse_relation_prefix(prefix, graph_class=cls)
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
