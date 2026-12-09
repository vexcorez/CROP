"""Zero-ML subprocess audit worker (forbids importing torch or src.model)."""

from __future__ import annotations

import importlib.abc
import sys


class _ForbidMLImports(importlib.abc.MetaPathFinder):
    """Import hook guaranteeing zero neural-model imports during verification."""

    _FORBIDDEN = ("torch", "src.model")

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        for prefix in self._FORBIDDEN:
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise ImportError(
                    f"Zero-ML isolation violation: importing {fullname!r} is forbidden in audit worker"
                )


sys.meta_path.insert(0, _ForbidMLImports())

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx

from src.audit.hog_check import identify_named_graph
from src.dsl.ast_nodes import DSLParseError
from src.dsl.tokenizer import (
    ast_hash,
    encode_conjecture,
    parse_relation_prefix,
    to_latex,
)
from src.kernel.evaluator import audit_counterexample
from src.kernel.predicates import check_predicate
from src.kernel.tactics import ProofEnv


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_isolated_audit(discoveries_dir: Path, verified_dir: Path) -> dict[str, Any]:
    """Verify disproved, proved, and extremal discovery records without ML imports."""
    assert "torch" not in sys.modules and "src.model" not in sys.modules

    verified_dir.mkdir(parents=True, exist_ok=True)
    accepted_disproved: list[dict[str, Any]] = []
    accepted_proved: list[dict[str, Any]] = []
    accepted_extremal: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    seen_disproved_hashes: set[str] = set()
    for row in _read_jsonl(discoveries_dir / "disproved.jsonl"):
        try:
            spec = parse_relation_prefix(row["prefix_tokens"], graph_class=row["graph_class"])
            encode_conjecture(spec, mode="DISPROVE")
            g6 = str(row["graph6"]).strip()
            excl = set(row.get("exclude_graph6", []))
            if g6 in excl:
                rejected.append({"id": row.get("id"), "type": "disproved", "reason": f"Excluded graph6 {g6}"})
                continue
            G = nx.from_graph6_bytes(g6.encode("ascii"))
            if not check_predicate(G, spec.graph_class):
                rejected.append({"id": row.get("id"), "type": "disproved", "reason": f"Fails {spec.graph_class}"})
                continue
            verdict = audit_counterexample(spec, G, eps=1e-9)
            if not verdict.verified:
                rejected.append({"id": row.get("id"), "type": "disproved", "reason": verdict.reason})
                continue

            h = ast_hash(spec)
            dedup_key = f"{h}:{verdict.graph6}"
            if dedup_key in seen_disproved_hashes:
                continue
            seen_disproved_hashes.add(dedup_key)

            named = identify_named_graph(G)
            enriched = dict(row)
            enriched["ast_hash"] = h
            enriched["latex"] = to_latex(spec)
            enriched["margin_50dp"] = verdict.margin_50dp
            enriched["graph6"] = verdict.graph6
            enriched["num_nodes"] = G.number_of_nodes()
            enriched["num_edges"] = G.number_of_edges()
            if named is not None:
                enriched["named_graph"] = {"name": named.name, "hog_id": named.hog_id, "description": named.description}
            accepted_disproved.append(enriched)
        except (KeyError, ValueError, DSLParseError, nx.NetworkXError) as exc:
            rejected.append({"id": row.get("id"), "type": "disproved", "reason": str(exc)})

    seen_proved_hashes: set[str] = set()
    for fname in ("proved.jsonl", "created_and_proved.jsonl"):
        for row in _read_jsonl(discoveries_dir / fname):
            try:
                spec = parse_relation_prefix(row["prefix_tokens"], graph_class=row["graph_class"])
                encode_conjecture(spec, mode="PROVE")
                tactics = list(row["tactics"])
                env = ProofEnv(spec)
                ok = True
                fail_reason = ""
                for tac in tactics:
                    if tac not in env.legal_actions():
                        ok = False
                        fail_reason = f"Illegal tactic {tac} at goal {env.goal}"
                        break
                    step_res = env.step(tac)
                    if not step_res.valid:
                        ok = False
                        fail_reason = step_res.message
                        break
                if not ok or not env.done:
                    rejected.append(
                        {
                            "id": row.get("id"),
                            "type": "proved",
                            "reason": fail_reason or f"Proof did not close (remaining={env.goal})",
                        }
                    )
                    continue

                h = ast_hash(spec)
                if h in seen_proved_hashes:
                    continue
                seen_proved_hashes.add(h)

                depth = len(tactics)
                enriched = dict(row)
                enriched["ast_hash"] = h
                enriched["latex"] = to_latex(spec)
                enriched["proof_depth"] = depth
                enriched["is_trivial_rewrite"] = bool(depth <= 1)
                enriched["is_multi_step_synthesis"] = bool(depth >= 3)
                enriched["source_file"] = fname
                accepted_proved.append(enriched)
            except (KeyError, ValueError, DSLParseError) as exc:
                rejected.append({"id": row.get("id"), "type": "proved", "reason": str(exc)})

    for row in _read_jsonl(discoveries_dir / "extremal.jsonl"):
        try:
            spec = parse_relation_prefix(row["prefix_tokens"], graph_class=row["graph_class"])
            enriched = dict(row)
            enriched["ast_hash"] = ast_hash(spec)
            enriched["latex"] = to_latex(spec)
            accepted_extremal.append(enriched)
        except (KeyError, ValueError, DSLParseError) as exc:
            rejected.append({"id": row.get("id"), "type": "extremal", "reason": str(exc)})

    _write_jsonl(verified_dir / "disproved.jsonl", accepted_disproved)
    _write_jsonl(verified_dir / "proved.jsonl", accepted_proved)
    _write_jsonl(verified_dir / "extremal.jsonl", accepted_extremal)
    _write_jsonl(verified_dir / "rejected.jsonl", rejected)

    checklist_lines = [
        "# CROP Novelty & Literature Verification Checklist",
        "",
        "Before claiming novelty on any verified hit, cross-check:",
        "- [ ] House of Graphs (https://houseofgraphs.org) using canonical `graph6` / HoG ID",
        "- [ ] TxGraffiti published conjecture tables",
        "- [ ] arXiv spectral/extremal graph theory preprints",
        "",
        f"Verified Disproofs: {len(accepted_disproved)}",
        f"Verified Proofs: {len(accepted_proved)} (multi-step depth>=3: {sum(1 for r in accepted_proved if r.get('is_multi_step_synthesis'))})",
        f"Rejected Records: {len(rejected)}",
    ]
    (verified_dir / "novelty_checklist.md").write_text("\n".join(checklist_lines) + "\n", encoding="utf-8")

    return {
        "accepted_disproved": len(accepted_disproved),
        "accepted_proved": len(accepted_proved),
        "accepted_extremal": len(accepted_extremal),
        "rejected": len(rejected),
        "rejected_details": rejected,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Zero-ML isolated audit worker.")
    parser.add_argument("--discoveries-dir", type=str, required=True)
    parser.add_argument("--verified-dir", type=str, required=True)
    args = parser.parse_args(argv)
    summary = run_isolated_audit(Path(args.discoveries_dir), Path(args.verified_dir))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
