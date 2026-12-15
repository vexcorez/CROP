"""Unit tests for the zero-hallucination SymPy ProofEnv (src/kernel/tactics.py)."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from src.dsl.ast_nodes import ConjectureSpec
from src.dsl.tokenizer import parse_relation_prefix
from src.kernel.tactics import ProofEnv

TARGETS_PATH = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"


def _load_targets() -> dict[str, ConjectureSpec]:
    with TARGETS_PATH.open("r", encoding="utf-8") as f:
        entries = json.load(f)["conjectures"]
    return {
        e["id"]: parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"])
        for e in entries
    }


def test_prove_t01_to_t05_explicit_tactics() -> None:
    """All 5 benchmark_true targets (T01-T05) close cleanly with explicit tactic sequences."""
    targets = _load_targets()

    proof_plans: dict[str, list[str]] = {
        "T01_rayleigh_handshake": ["TAC_RAYLEIGH_LOW", "TAC_HANDSHAKE", "TAC_CLOSE_DOMAIN"],
        "T02_wilf_delta": ["TAC_WILF_UP", "TAC_SPEC_DELTA_UP", "TAC_CLOSE_DOMAIN"],
        "T03_clique_wilf": ["TAC_CLIQUE_CHI", "TAC_WILF_UP", "TAC_CLOSE_DOMAIN"],
        "T04_energy_2m": ["TAC_MCCLELLAND", "TAC_SQUARE_POS", "TAC_TREE_LOWER", "TAC_CLOSE_DOMAIN"],
        "T05_zagreb_lower": ["TAC_ZAGREB_CS", "TAC_TREE_LOWER", "TAC_CLOSE_DOMAIN"],
    }

    for tid, plan in proof_plans.items():
        env = ProofEnv(targets[tid])
        for tac in plan:
            assert tac in env.legal_actions(), f"{tac} not legal on {tid} (goal={env.goal})"
            res = env.step(tac)
            assert res.valid, f"Step {tac} failed on {tid}: {res.message}"
        assert env.done, f"{tid} did not close (remaining goal={env.goal})"


def test_refuse_refutable_targets_r01_to_r03() -> None:
    """ProofEnv refuses to close any of the benchmark_refutable targets (R01-R03)."""
    targets = _load_targets()

    for rid in ("R01_spec_sqrt_m", "R02_spec_avg_plus_half", "R03_hyperenergetic_gutman"):
        env = ProofEnv(targets[rid])
        # BFS over legal tactics up to depth 4 to confirm no tactic sequence can close it
        visited = {str(env.goal)}
        queue: deque[tuple[ProofEnv, int]] = deque([(env, 0)])
        while queue:
            cur_env, depth = queue.popleft()
            assert not cur_env.done, f"Unsound closure on refutable target {rid}!"
            assert "TAC_CLOSE_DOMAIN" not in cur_env.legal_actions()
            if depth >= 4:
                continue
            for tac in cur_env.legal_actions():
                if tac == "TAC_DIFF_EXPAND":
                    continue
                nxt = ProofEnv(targets[rid])
                for h in cur_env.history:
                    nxt.step(h)
                res = nxt.step(tac)
                assert not res.done, f"Unsound closure on {rid} via {nxt.history}"
                key = str(nxt.goal)
                if key not in visited:
                    visited.add(key)
                    queue.append((nxt, depth + 1))


def test_class_specific_tactics_close_formally() -> None:
    """Verify planar, cubic, bipartite, and domination class tactics prove real theorems cleanly."""
    targets = _load_targets()

    # F11_cubic_alpha_twice_dom: alpha(G) <= 2*gamma(G) for cubic graphs
    env_cubic = ProofEnv(targets["F11_cubic_alpha_twice_dom"])
    for tac in ("TAC_TRANSITIVE_UB", "TAC_TRANSITIVE_LB", "TAC_CLOSE_DOMAIN"):
        assert tac in env_cubic.legal_actions()
        assert env_cubic.step(tac).valid
    assert env_cubic.done

    class_cases: list[tuple[list[str], str, list[str]]] = [
        (["LEQ", "M", "SUB", "MUL", "C_3", "N", "C_6"], "CLASS_PLANAR", ["TAC_EDGE_COMPLETE", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "CHI", "C_4"], "CLASS_PLANAR", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "D_MIN", "C_5"], "CLASS_PLANAR", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "DIV", "N", "C_2", "ALPHA"], "CLASS_BIP", ["TAC_TRANSITIVE_LB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "DIV", "N", "ADD", "D_MAX", "C_1", "DOM"], "CLASS_CONN", ["TAC_TRANSITIVE_LB", "TAC_CLOSE_DOMAIN"]),
    ]
    for prefix, cls_tok, plan in class_cases:
        spec = parse_relation_prefix(prefix, graph_class=cls_tok)
        env = ProofEnv(spec)
        for tac in plan:
            assert tac in env.legal_actions(), f"{tac} not legal on {cls_tok} {prefix} (goal={env.goal})"
            assert env.step(tac).valid
        assert env.done, f"Failed to close {cls_tok} {prefix} (goal={env.goal})"


def test_new_classical_bounds_sound_across_500_graphs() -> None:
    """Verify all newly added ProofEnv axioms hold on the 500-graph battery and close formally."""
    from src.kernel.evaluator import build_screening_battery, evaluate_batch

    battery = build_screening_battery(seed=42, target_size=500)
    sound_cases: list[tuple[list[str], str, list[str]]] = [
        (["LEQ", "MU_N", "MUL", "C_2", "D_MAX"], "CLASS_CONN", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "HARMONIC", "RANDIC"], "CLASS_CONN", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "M", "WIENER"], "CLASS_CONN", ["TAC_TRANSITIVE_LB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "C_2", "ENERGY"], "CLASS_CONN", ["TAC_CLOSE_DOMAIN"]),
        (["LEQ", "LAM_2", "LAM_1"], "CLASS_CONN", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "D_MIN", "C_1"], "CLASS_TREE", ["TAC_CLOSE_DOMAIN"]),
        (["LEQ", "MU_2", "D_MIN"], "CLASS_TREE", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "MU_2", "D_MIN"], "CLASS_BIP", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "MU_2", "D_MIN"], "CLASS_TRIFREE", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
    ]

    for prefix, cls_tok, plan in sound_cases:
        spec = parse_relation_prefix(prefix, graph_class=cls_tok)
        res = evaluate_batch(spec, battery, eps=1e-7)
        ce = [r for r in res if r.valid and r.is_counterexample]
        assert not ce, f"Unsound bound {cls_tok} {prefix} refuted on 500-graph battery!"
        env = ProofEnv(spec)
        for tac in plan:
            assert tac in env.legal_actions(), f"{tac} missing on {cls_tok} {prefix} (goal={env.goal})"
            assert env.step(tac).valid
        assert env.done, f"Failed to close sound bound {cls_tok} {prefix}"


def test_phase_a_am_gm_nosal_smith_and_lemma_rewrite() -> None:
    """Verify Phase A tactics (AM-GM, Nosal, Smith lambda_2>=0, mu_n<=n) and LemmaBank rewrite."""
    from src.kernel.evaluator import build_screening_battery, evaluate_batch
    from src.kernel.lemma_bank import LemmaBank

    battery = build_screening_battery(seed=42, target_size=250)
    phase_a_cases: list[tuple[list[str], str, list[str]]] = [
        (["LEQ", "MUL", "C_2", "SQRT", "MUL", "D_MIN", "D_MAX", "ADD", "D_MIN", "D_MAX"], "CLASS_CONN", ["TAC_AM_GM", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "LAM_1", "SQRT", "M"], "CLASS_TRIFREE", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "LAM_1", "SQRT", "M"], "CLASS_BIP", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
        (["LEQ", "C_0", "LAM_2"], "CLASS_TREE", ["TAC_CLOSE_DOMAIN"]),
        (["LEQ", "C_0", "LAM_2"], "CLASS_BIP", ["TAC_CLOSE_DOMAIN"]),
        (["LEQ", "C_0", "LAM_2"], "CLASS_TRIFREE", ["TAC_CLOSE_DOMAIN"]),
        (["LEQ", "MU_N", "N"], "CLASS_CONN", ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]),
    ]

    for prefix, cls_tok, plan in phase_a_cases:
        spec = parse_relation_prefix(prefix, graph_class=cls_tok)
        res = evaluate_batch(spec, battery, eps=1e-7)
        ce = [r for r in res if r.valid and r.is_counterexample]
        assert not ce, f"Unsound Phase A bound {cls_tok} {prefix} refuted!"
        env = ProofEnv(spec)
        for tac in plan:
            assert tac in env.legal_actions(), f"{tac} missing on {cls_tok} {prefix} (goal={env.goal})"
            assert env.step(tac).valid
        assert env.done, f"Failed to close Phase A bound {cls_tok} {prefix}"

    # Verify subexpression rewriting via LemmaBank
    bank = LemmaBank()
    lemma_spec = parse_relation_prefix(["LEQ", "M", "N"], graph_class="CLASS_TREE")
    bank.register(lemma_spec, source_id="L_TREE_MN")
    target_spec = parse_relation_prefix(["LEQ", "MUL", "C_2", "M", "ADD", "MUL", "C_2", "N", "C_1"], graph_class="CLASS_TREE")
    target_env = ProofEnv(target_spec)
    rewritten = bank.try_rewrite_goal(target_env.goal, target_env.symbols, "CLASS_TREE")
    assert rewritten is not None
    new_goal, lemma_id = rewritten
    assert lemma_id == "L_TREE_MN"
    assert int(new_goal) == 1

    # Regression check: transposition table must safely handle history-capped actions like TAC_AM_GM
    from src.search.mcts_prover import MCTSProver

    prover = MCTSProver(model=None, timeout_sec=1.5, seed=42)
    mcts_res = prover.prove(
        parse_relation_prefix(["LEQ", "MUL", "D_MIN", "RAD", "ENERGY"], graph_class="CLASS_CONN"),
        simulations=120,
    )
    assert isinstance(mcts_res.proved, bool)
