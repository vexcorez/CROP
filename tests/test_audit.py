"""Unit tests for isolated zero-ML verification gate and LaTeX export (src/audit/)."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from src.audit.export_latex import export_latex_dossier
from src.audit.verify_all import verify_discoveries


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_verify_all_accepts_valid_and_rejects_corrupted(tmp_path: Path) -> None:
    """verify_all.py accepts valid hits and strictly rejects bad graph6 / illegal tactics."""
    disc = tmp_path / "discoveries"
    ver = tmp_path / "verified"

    k4_g6 = nx.to_graph6_bytes(nx.complete_graph(4), header=False).decode("ascii").strip()
    p4_g6 = nx.to_graph6_bytes(nx.path_graph(4), header=False).decode("ascii").strip()

    _write_jsonl(
        disc / "disproved.jsonl",
        [
            {
                "id": "R01_valid",
                "graph_class": "CLASS_CONN",
                "prefix_tokens": ["LEQ", "LAM_1", "SQRT", "M"],
                "graph6": k4_g6,
            },
            {
                "id": "R01_corrupted_non_ce",
                "graph_class": "CLASS_CONN",
                "prefix_tokens": ["LEQ", "LAM_1", "SQRT", "M"],
                "graph6": p4_g6,
            },
            {
                "id": "F01_excluded_k4",
                "graph_class": "CLASS_CUBIC",
                "prefix_tokens": ["LEQ", "ZERO_FORCE", "ADD", "ALPHA", "C_1"],
                "graph6": k4_g6,
                "exclude_graph6": [k4_g6],
            },
        ],
    )

    _write_jsonl(
        disc / "proved.jsonl",
        [
            {
                "id": "T01_valid",
                "graph_class": "CLASS_CONN",
                "prefix_tokens": ["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"],
                "tactics": ["TAC_RAYLEIGH_LOW", "TAC_HANDSHAKE", "TAC_CLOSE_DOMAIN"],
            },
            {
                "id": "T01_illegal_tactic",
                "graph_class": "CLASS_CONN",
                "prefix_tokens": ["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"],
                "tactics": ["TAC_SPEC_DELTA_UP", "TAC_CLOSE_DOMAIN"],
            },
        ],
    )

    summary = verify_discoveries(disc, ver)
    assert summary["accepted_disproved"] == 1
    assert summary["accepted_proved"] == 1
    assert summary["rejected"] == 3
    assert (ver / "novelty_checklist.md").exists()

    tex_path = export_latex_dossier(ver, tmp_path / "reports" / "crop_discoveries.tex", tmp_path / "reports" / "figures")
    assert tex_path.exists()
    tex_text = tex_path.read_text(encoding="utf-8")
    assert r"\begin{theorem}" in tex_text
    assert r"\includegraphics" in tex_text
    assert (tmp_path / "reports" / "figures" / "disproof_1.png").exists()
