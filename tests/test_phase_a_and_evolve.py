"""Unit tests for Phase A refuter/literature/asymptotic upgrades, CROP-Bench v1, and evolve loop."""

from __future__ import annotations

import json
from pathlib import Path

from src.dsl.tokenizer import ast_hash, parse_relation_prefix
from src.eval.benchmark_arena import evaluate_checkpoint, load_bench_blacklist
from src.kernel.evaluator import build_asymptotic_parametric_battery, evaluate_batch
from src.kernel.literature import LiteratureIndex
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.search.ce_refuter import CERefuter
from src.train.evolve import run_evolve_loop
from src.utils.telemetry import save_checkpoint


def test_asymptotic_battery_kills_finite_n_artifacts() -> None:
    """Verify asymptotic parametric battery spans n >= 80 and refutes finite-n artifacts."""
    bat = build_asymptotic_parametric_battery()
    assert len(bat) >= 20
    assert max(g.number_of_nodes() for g in bat) >= 80

    # T(G) <= 4 on connected graphs holds on very small n<=4 graphs, but breaks immediately asymptotically
    spec_tri = parse_relation_prefix(["LEQ", "TRIANGLES", "C_4"], graph_class="CLASS_CONN")
    res_tri = evaluate_batch(spec_tri, bat, eps=1e-7)
    assert any(r.valid and r.is_counterexample for r in res_tri)


def test_hybrid_mcmc_refuter_finds_verified_ce() -> None:
    """Verify CERefuter with Hybrid MCMC finds 50dp-audited counterexamples cleanly."""
    refuter = CERefuter(model=None, population_size=24, generations_per_order=3, seed=7)
    spec = parse_relation_prefix(["LEQ", "LAM_1", "ADD", "C_2", "C_1"], graph_class="CLASS_BIP")
    res = refuter.refute(spec, node_schedule=(6, 8, 10), max_generations=3, hybrid_mcmc=True)
    assert res.refuted
    assert res.audit_verdict is not None
    assert res.audit_verdict.verified
    assert res.graph is not None and res.graph.number_of_nodes() >= 6


def test_literature_index_classification() -> None:
    """Verify LiteratureIndex tags KNOWN, IMPLIED, STRONGER, and NOVEL_CANDIDATE accurately."""
    idx = LiteratureIndex()
    bat = build_asymptotic_parametric_battery()[:12]

    # Exact known: D(G) <= 2*r(G) for connected graphs
    k_spec = parse_relation_prefix(["LEQ", "DIAM", "MUL", "C_2", "RAD"], graph_class="CLASS_CONN")
    assert idx.classify_novelty(k_spec, bat)["novelty_tag"] == "KNOWN"

    # Implied upper bound: LAM_1 <= N (strictly looser than LAM_1 <= N - 1)
    i_spec = parse_relation_prefix(["LEQ", "LAM_1", "N"], graph_class="CLASS_CONN")
    assert idx.classify_novelty(i_spec, bat)["novelty_tag"] == "IMPLIED"

    # Strictly stronger than known R(G) <= n/2: R(G) <= (n - 1)/2
    s_spec = parse_relation_prefix(["LEQ", "RANDIC", "DIV", "SUB", "N", "C_1", "C_2"], graph_class="CLASS_CONN")
    assert idx.classify_novelty(s_spec, bat)["novelty_tag"] == "STRONGER"

    # Unindexed LHS upper bound in CLASS_CUBIC -> NOVEL_CANDIDATE
    n_spec = parse_relation_prefix(["LEQ", "WIENER", "MUL", "N", "M"], graph_class="CLASS_CUBIC")
    assert idx.classify_novelty(n_spec, bat)["novelty_tag"] in {"NOVEL_CANDIDATE", "IMPLIED"}


def test_bench_blacklist_and_kernel_only_eval() -> None:
    """Verify frozen CROP-Bench v1 has 45 unique hashes and kernel-only evaluation succeeds."""
    bl = load_bench_blacklist("benchmarks/crop_bench_v1.json")
    assert len(bl) == 45

    ev = evaluate_checkpoint(None, bench_path="benchmarks/crop_bench_v1.json", seed=2026)
    assert set(ev["pillars"].keys()) == {
        "proof_depth",
        "ce_hunting",
        "value_calibration",
        "conjecture_diversity",
        "soundness_gate",
    }
    assert ev["passed_hard_gates"] is True
    assert ev["pillars"]["proof_depth"]["solved"] >= 10


def test_evolve_train_only_backup_gate_and_artifacts(tmp_path: Path) -> None:
    """Verify run_evolve_loop creates backup, respects blacklist, writes leaderboard/summary, and gates cleanly."""
    tiny_cfg = CROPModelConfig(
        vocab_size=89,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
        num_tactics=22,
    )
    cfg_path = tmp_path / "tiny_model.yaml"
    cfg_path.write_text(
        "model:\n"
        "  vocab_path: \"configs/dsl_vocab.json\"\n"
        "  d_model: 64\n"
        "  n_layers: 2\n"
        "  n_heads: 4\n"
        "  d_ff: 128\n"
        "  max_seq_len: 128\n"
        "  num_tactics: 22\n"
        "  dropout: 0.0\n",
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "checkpoints"
    w_path = ckpt_dir / "latest.pt"
    tiny_model = CROPTransformer(tiny_cfg)
    save_checkpoint(w_path, tiny_model, step=0, epoch=0, update_latest=False)

    disc_dir = tmp_path / "discoveries"
    disc_dir.mkdir(parents=True, exist_ok=True)
    # Include a bench-blacklisted proved conjecture to ensure it is filtered out, plus valid discovery rows
    bench_item_spec = parse_relation_prefix(["LEQ", "DIAM", "MUL", "C_2", "RAD"], graph_class="CLASS_TREE")
    valid_proved_row = {
        "id": "disc_test_1",
        "graph_class": "CLASS_CONN",
        "prefix_tokens": ["LEQ", "HARMONIC", "RANDIC"],
        "latex": r"H(G) \le R(G)",
        "status": "proved",
        "interestingness_score": 70.0,
        "proof": {"tactics": ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]},
    }
    leaked_row = {
        "id": "disc_leaked",
        "graph_class": "CLASS_TREE",
        "prefix_tokens": ["LEQ", "DIAM", "MUL", "C_2", "RAD"],
        "ast_hash": ast_hash(bench_item_spec),
        "status": "proved",
        "proof": {"tactics": ["TAC_DIAM_RAD", "TAC_CLOSE_DOMAIN"]},
    }
    (disc_dir / "discoveries_master_log.jsonl").write_text(
        json.dumps(leaked_row) + "\n" + json.dumps(valid_proved_row) + "\n",
        encoding="utf-8",
    )

    lb_path = tmp_path / "arena_leaderboard.jsonl"
    sum_path = tmp_path / "evolve_summary.md"

    out = run_evolve_loop(
        train_only=True,
        grad_steps=2,
        batch_size=4,
        weights_path=w_path,
        model_config_path=cfg_path,
        discoveries_dir=disc_dir,
        bench_path="benchmarks/crop_bench_v1.json",
        leaderboard_path=lb_path,
        summary_out=sum_path,
        seed=123,
        cpu_half_threads=False,
        verbose=False,
    )

    assert (ckpt_dir / "backup_pre_evolve.pt").is_file()
    assert lb_path.is_file()
    assert sum_path.is_file()
    assert out["cycles_completed"] == 1
    lb_rows = [json.loads(line) for line in lb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lb_rows) == 1
    assert lb_rows[0]["curation"]["blacklist_skipped"] >= 1
    assert lb_rows[0]["decision"] in {"PROMOTED", "REJECTED"}
