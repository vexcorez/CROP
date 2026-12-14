"""Tests for autonomous idle discovery loop, clean/frontier sampling, master log, and `crop discover` CLI."""

from __future__ import annotations

import json
from pathlib import Path

from src.cli import main as cli_main
from src.dsl.generator import is_clean_conjecture, sample_clean_inequality
from src.search.discover import run_discovery_loop


def test_clean_and_frontier_sampler() -> None:
    """Verify shallow clean and richer frontier samplers enforce structural simplicity rules."""
    import numpy as np

    rng = np.random.default_rng(7)
    for _ in range(15):
        spec_c = sample_clean_inequality(rng, tier="clean", graph_class="CLASS_CONN")
        assert is_clean_conjecture(spec_c, max_complexity=9)
        spec_f = sample_clean_inequality(rng, tier="frontier", graph_class="CLASS_CUBIC")
        assert is_clean_conjecture(spec_f, max_complexity=13)


def test_run_discovery_loop_master_log_and_cli(tmp_path: Path, capsys) -> None:
    """Verify autonomous discovery mines clean/frontier conjectures and writes AI-ready master log + report."""
    disc_dir = tmp_path / "discoveries"
    summary = run_discovery_loop(
        minutes=1.0,
        max_candidates=4,
        mode="mixed",
        cooldown_ms=0,
        discoveries_dir=disc_dir,
        weights_path=None,
        simulations=16,
        ce_generations=2,
        seed=42,
        verbose=False,
    )
    assert summary["candidates_tested"] == 4
    assert summary["proved"] + summary["disproved"] + summary["open_created"] == 4

    master_log = disc_dir / "discoveries_master_log.jsonl"
    report_file = disc_dir / "discovery_report.json"
    assert master_log.is_file()
    assert report_file.is_file()

    rows = [json.loads(ln) for ln in master_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 4
    for row in rows:
        assert "interestingness_score" in row
        assert "pipeline_trace" in row and len(row["pipeline_trace"]) >= 2
        assert "latex" in row and "graph_class_human" in row

    report = json.loads(report_file.read_text(encoding="utf-8"))
    top = report["top_noteworthy_discoveries"]
    assert len(top) == 4
    assert all(top[i]["interestingness_score"] >= top[i + 1]["interestingness_score"] for i in range(len(top) - 1))

    rc = cli_main(
        [
            "discover",
            "--max-candidates",
            "2",
            "--minutes",
            "1",
            "--mode",
            "clean",
            "--cooldown-ms",
            "0",
            "--discoveries-dir",
            str(disc_dir),
            "--weights",
            "nonexistent.pt",
            "--simulations",
            "16",
            "--ce-generations",
            "2",
            "--seed",
            "99",
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["candidates_tested"] == 2


def test_extremal_battery_and_trivial_ast_gate() -> None:
    """Verify stratified battery covers extremal families and AST gate filters trivialities."""
    from src.dsl.ast_nodes import ConjectureSpec, ExprNode
    from src.kernel.evaluator import build_screening_battery
    from src.kernel.predicates import check_predicate

    bat = build_screening_battery(seed=42, target_size=128)
    assert len(bat) == 128
    assert sum(1 for g in bat if check_predicate(g, "CLASS_CUBIC")) >= 8
    assert sum(1 for g in bat if check_predicate(g, "CLASS_BIP")) >= 15
    assert sum(1 for g in bat if check_predicate(g, "CLASS_PLANAR")) >= 15
    assert sum(1 for g in bat if check_predicate(g, "CLASS_TREE")) >= 10
    assert any(g.number_of_nodes() >= 14 for g in bat)

    trivial_specs = [
        ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("SUB", (ExprNode("LAM_1"), ExprNode("LAM_1"))), ExprNode("N")),
        ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("DIV", (ExprNode("M"), ExprNode("M"))), ExprNode("N")),
        ConjectureSpec("CLASS_CONN", "LEQ", ExprNode("SQRT", (ExprNode("POW2", (ExprNode("N"),)),)), ExprNode("M")),
        ConjectureSpec("CLASS_TREE", "LEQ", ExprNode("TRIANGLES"), ExprNode("N")),
        ConjectureSpec("CLASS_BIP", "LEQ", ExprNode("TRIANGLES"), ExprNode("M")),
        ConjectureSpec("CLASS_TRIFREE", "LEQ", ExprNode("TRIANGLES"), ExprNode("C_1")),
        ConjectureSpec("CLASS_CUBIC", "LEQ", ExprNode("D_MIN"), ExprNode("LAM_1")),
    ]
    for sp in trivial_specs:
        assert not is_clean_conjecture(sp), f"Expected trivial/degenerate AST rejection for {sp}"


def test_research_mode_discovery_and_non_saturated_scores(tmp_path: Path) -> None:
    """Verify hypothesis-driven research mode runs cleanly with differentiated interestingness scores."""
    disc_dir = tmp_path / "research_disc"
    summary = run_discovery_loop(
        minutes=0.5,
        max_candidates=12,
        mode="research",
        cooldown_ms=0,
        discoveries_dir=disc_dir,
        weights_path=None,
        simulations=16,
        ce_generations=2,
        seed=77,
        verbose=False,
    )
    assert summary["candidates_tested"] == 12
    assert (disc_dir / "discovery_report.json").is_file()
    assert (disc_dir / "discovery_report.md").is_file()
    rows = [json.loads(ln) for ln in (disc_dir / "discoveries_master_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 12
    scores = [float(r["interestingness_score"]) for r in rows]
    assert all(1.0 <= sc <= 99.9 for sc in scores)
    assert len(set(scores)) >= 2


def test_dalmatian_proposer_handles_dynamic_graph_growth() -> None:
    """Verify _DalmatianProposer safely handles live battery growth without shape mismatch."""
    import networkx as nx
    import numpy as np

    from src.dsl.tokenizer import ast_hash
    from src.kernel.evaluator import build_screening_battery
    from src.search.discover import _DalmatianProposer

    bat = build_screening_battery(seed=42, target_size=64)
    proposer = _DalmatianProposer(bat, ("CLASS_CONN", "CLASS_CUBIC"))
    rng = np.random.default_rng(123)
    seen: set[str] = set()
    first = proposer.propose(rng, "CLASS_CONN", seen)
    assert first is not None
    seen.add(ast_hash(first))

    proposer.add_graph(nx.cycle_graph(7), ("CLASS_CONN", "CLASS_CUBIC"))
    second = proposer.propose(rng, "CLASS_CONN", seen)
    assert second is not None
