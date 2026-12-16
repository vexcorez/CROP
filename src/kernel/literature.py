"""Known-literature dominance index for automated novelty triage (KNOWN/IMPLIED/STRONGER/NOVEL_CANDIDATE)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.tokenizer import ast_hash, parse_relation_prefix
from src.kernel.evaluator import evaluate_batch
from src.kernel.tactics import ProofEnv


@dataclass(frozen=True)
class _LitEntry:
    ref_id: str
    citation: str
    graph_class: str
    spec: ConjectureSpec
    ast_key: str
    lhs_tok: str | None


def _class_compatible(lit_cls: str, cand_cls: str) -> bool:
    if lit_cls == cand_cls or lit_cls == "CLASS_CONN":
        return True
    if lit_cls == "CLASS_TRIFREE" and cand_cls in {"CLASS_BIP", "CLASS_TREE"}:
        return True
    return bool(lit_cls == "CLASS_BIP" and cand_cls == "CLASS_TREE")


class LiteratureIndex:
    """Indexes known classical/AutoGraphiX/TxGraffiti bounds for Dalmatian novelty checks."""

    def __init__(
        self,
        *,
        lit_path: str | Path = "data/known_literature.json",
        targets_path: str | Path = "data/open_conjectures/targets.json",
    ) -> None:
        self.entries: list[_LitEntry] = []
        self._cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}

        lp = Path(lit_path)
        if lp.is_file():
            raw = json.loads(lp.read_text(encoding="utf-8"))
            for item in raw.get("bounds", []):
                try:
                    spec = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
                    self.entries.append(
                        _LitEntry(
                            ref_id=str(item["id"]),
                            citation=str(item.get("citation", "")),
                            graph_class=spec.graph_class,
                            spec=spec,
                            ast_key=ast_hash(spec),
                            lhs_tok=spec.lhs.token if not spec.lhs.children else None,
                        )
                    )
                except (KeyError, DSLParseError):
                    continue

        tp = Path(targets_path)
        if tp.is_file():
            raw_t = json.loads(tp.read_text(encoding="utf-8"))
            for item in raw_t.get("conjectures", []):
                if item.get("group") in {"benchmark_refutable"}:
                    continue
                try:
                    spec = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
                    self.entries.append(
                        _LitEntry(
                            ref_id=str(item["id"]),
                            citation=str(item.get("description", "")),
                            graph_class=spec.graph_class,
                            spec=spec,
                            ast_key=ast_hash(spec),
                            lhs_tok=spec.lhs.token if not spec.lhs.children else None,
                        )
                    )
                except (KeyError, DSLParseError):
                    continue

    def _get_rhs_vec(self, entry: _LitEntry, graphs: list[nx.Graph]) -> np.ndarray:
        key = (entry.ast_key, len(graphs))
        if key not in self._cache:
            res = evaluate_batch(entry.spec, graphs, eps=1e-7)
            vals = np.array(
                [float(r.rhs_val) if r.valid else float("nan") for r in res],
                dtype=np.float64,
            )
            self._cache[key] = {"rhs": vals}
        return self._cache[key]["rhs"]

    def classify_novelty(self, spec: ConjectureSpec, battery: list[nx.Graph]) -> dict[str, Any]:
        """Classify candidate against known literature as KNOWN, IMPLIED, STRONGER, or NOVEL_CANDIDATE."""
        h = ast_hash(spec)
        for entry in self.entries:
            if entry.ast_key == h or (
                entry.spec.lhs == spec.lhs
                and entry.spec.rhs == spec.rhs
                and _class_compatible(entry.graph_class, spec.graph_class)
            ):
                return {
                    "novelty_tag": "KNOWN",
                    "reference_id": entry.ref_id,
                    "note": entry.citation or f"Matches {entry.ref_id}",
                }

        if not battery or spec.relation not in {"LEQ", "LT"}:
            return {
                "novelty_tag": "NOVEL_CANDIDATE",
                "reference_id": None,
                "note": "No matching upper-bound baseline in Known-Literature Index",
            }

        # Domain-positivity check catches tautological compound shifts (e.g., lam_1 - lam_2 <= lam_1 on trees/bip)
        try:
            env = ProofEnv(spec)
            if "TAC_CLOSE_DOMAIN" in env.legal_actions() and env.step("TAC_CLOSE_DOMAIN").done:
                return {
                    "novelty_tag": "IMPLIED",
                    "reference_id": "DOMAIN_AXIOM",
                    "note": "Trivial domain consequence (closes in 1 ProofEnv step)",
                }
        except ValueError:
            pass

        if spec.lhs.children:
            # General compound-AST dominance check: RHS_cand - LHS_cand >= RHS_lit - LHS_lit everywhere on battery
            cand_res_c = evaluate_batch(spec, battery, eps=1e-7)
            cand_gaps = np.array(
                [float(r.rhs_val - r.lhs_val) if r.valid else float("nan") for r in cand_res_c],
                dtype=np.float64,
            )
            valid_c = ~np.isnan(cand_gaps)
            if np.any(valid_c):
                for entry in self.entries:
                    if not _class_compatible(entry.graph_class, spec.graph_class):
                        continue
                    e_res = evaluate_batch(entry.spec, battery, eps=1e-7)
                    e_gaps = np.array(
                        [float(r.rhs_val - r.lhs_val) if r.valid else float("nan") for r in e_res],
                        dtype=np.float64,
                    )
                    both = valid_c & (~np.isnan(e_gaps))
                    if np.any(both) and bool(np.all(cand_gaps[both] >= e_gaps[both] - 1e-6)):
                        return {
                            "novelty_tag": "IMPLIED",
                            "reference_id": entry.ref_id,
                            "note": f"Compound gap dominated by {entry.ref_id} ({entry.citation})",
                        }
            return {
                "novelty_tag": "NOVEL_CANDIDATE",
                "reference_id": None,
                "note": "No dominating classical baseline found for compound expression",
            }

        cand_lhs_tok = spec.lhs.token
        matching = [
            e
            for e in self.entries
            if e.lhs_tok == cand_lhs_tok and _class_compatible(e.graph_class, spec.graph_class)
        ]
        if not matching:
            return {
                "novelty_tag": "NOVEL_CANDIDATE",
                "reference_id": None,
                "note": f"No known upper bound for {cand_lhs_tok} in {spec.graph_class}",
            }

        cand_res = evaluate_batch(spec, battery, eps=1e-7)
        cand_rhs = np.array(
            [float(r.rhs_val) if r.valid else float("nan") for r in cand_res],
            dtype=np.float64,
        )
        valid_mask = ~np.isnan(cand_rhs)

        for entry in matching:
            ref_rhs = self._get_rhs_vec(entry, battery)
            both = valid_mask & (~np.isnan(ref_rhs))
            if not np.any(both):
                continue
            if bool(np.all(cand_rhs[both] >= ref_rhs[both] - 1e-6)):
                return {
                    "novelty_tag": "IMPLIED",
                    "reference_id": entry.ref_id,
                    "note": f"Implied by {entry.ref_id} ({entry.citation})",
                }
            if bool(np.all(cand_rhs[both] <= ref_rhs[both] + 1e-6)) and bool(
                np.any(cand_rhs[both] < ref_rhs[both] - 1e-6)
            ):
                return {
                    "novelty_tag": "STRONGER",
                    "reference_id": entry.ref_id,
                    "note": f"Strictly tightens {entry.ref_id} ({entry.citation})",
                }

        return {
            "novelty_tag": "NOVEL_CANDIDATE",
            "reference_id": matching[0].ref_id,
            "note": f"Incomparable / sharp alternative to {matching[0].ref_id}",
        }
