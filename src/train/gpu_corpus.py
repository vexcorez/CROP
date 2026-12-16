"""GPU training corpus builder: multi-step proof curriculum, Hindsight Experience Replay, and 50/50 contrastive value pairs."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from src.data.synthetic_factory import sympy_goal_to_tokens, tactic_token_to_index
from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode
from src.dsl.generator import ast_complexity, is_clean_conjecture, uses_tier2
from src.dsl.tokenizer import (
    ast_hash,
    canonicalize,
    encode_conjecture,
    parse_relation_prefix,
)
from src.eval.benchmark_arena import load_bench_blacklist
from src.kernel.evaluator import build_screening_battery, evaluate_batch
from src.kernel.tactics import ProofEnv
from src.search.mcts_prover import MCTSProver
from src.search.selfplay_orchestrator import _graph_to_edges


def _canon_spec(spec: ConjectureSpec) -> ConjectureSpec:
    return ConjectureSpec(
        graph_class=spec.graph_class,
        relation=spec.relation,
        lhs=canonicalize(spec.lhs),
        rhs=canonicalize(spec.rhs),
    )


def _curated_multistep_specs() -> list[tuple[str, list[str]]]:
    """Handcrafted + compositional multi-step transitive chains across all 6 classes & 22 tactics."""
    return [
        # Degree & spectral transitive chains
        ("CLASS_CONN", ["LEQ", "D_AVG", "SQRT", "MUL", "C_2", "M"]),
        ("CLASS_CONN", ["LEQ", "D_MIN", "SQRT", "MUL", "C_2", "M"]),
        ("CLASS_CONN", ["LEQ", "D_MIN", "D_MAX"]),
        ("CLASS_CONN", ["LEQ", "D_AVG", "DIV", "MUL", "C_2", "M", "N"]),
        ("CLASS_CONN", ["LEQ", "LAM_1", "ADD", "D_MAX", "C_1"]),
        ("CLASS_CONN", ["LEQ", "D_MIN", "LAM_1"]),
        ("CLASS_CONN", ["LEQ", "HARMONIC", "DIV", "N", "C_2"]),
        ("CLASS_CONN", ["LEQ", "HARMONIC", "ADD", "RANDIC", "C_1"]),
        ("CLASS_CONN", ["LEQ", "RAD", "MUL", "C_2", "RAD"]),
        ("CLASS_CONN", ["LEQ", "MUL", "C_2", "RAD", "MUL", "C_2", "DIAM"]),
        ("CLASS_CONN", ["LEQ", "M", "DIV", "MUL", "N", "N", "C_2"]),
        ("CLASS_CONN", ["LEQ", "ENERGY", "ADD", "SQRT", "MUL", "MUL", "C_2", "M", "N", "C_1"]),
        ("CLASS_CONN", ["LEQ", "DIV", "MUL", "C_4", "POW2", "M", "N", "ZAGREB_1"]),
        ("CLASS_CONN", ["LEQ", "DIV", "MUL", "C_4", "POW2", "M", "N", "ADD", "ZAGREB_1", "M"]),
        ("CLASS_CONN", ["LEQ", "M", "ADD", "WIENER", "D_MAX"]),
        ("CLASS_CONN", ["LEQ", "MUL", "C_2", "SQRT", "MUL", "D_MIN", "D_MAX", "ADD", "D_MIN", "D_MAX"]),
        ("CLASS_CONN", ["LEQ", "MUL", "C_2", "SQRT", "MUL", "RAD", "DIAM", "ADD", "RAD", "DIAM"]),
        ("CLASS_CONN", ["LEQ", "MUL", "C_2", "SQRT", "MUL", "RANDIC", "HARMONIC", "ADD", "RANDIC", "HARMONIC"]),
        ("CLASS_CONN", ["LEQ", "MUL", "D_MIN", "RANDIC", "DIV", "MUL", "D_AVG", "N", "C_2"]),
        ("CLASS_CONN", ["LEQ", "MUL", "D_AVG", "HARMONIC", "M"]),
        ("CLASS_CONN", ["LEQ", "CHI", "ADD", "SQRT", "MUL", "C_2", "M", "C_1"]),
        ("CLASS_CONN", ["LEQ", "OMEGA", "ADD", "D_MAX", "C_1"]),
        ("CLASS_CONN", ["LEQ", "DIV", "N", "ADD", "D_MAX", "C_1", "ALPHA"]),
        ("CLASS_CONN", ["LEQ", "MUL", "C_2", "MATCHING", "N"]),
        # Triangle-free & Bipartite Nosal + Mantel + Smith + Fiedler chains
        ("CLASS_TRIFREE", ["LEQ", "D_AVG", "SQRT", "M"]),
        ("CLASS_TRIFREE", ["LEQ", "D_MIN", "SQRT", "M"]),
        ("CLASS_TRIFREE", ["LEQ", "LAM_1", "DIV", "N", "C_2"]),
        ("CLASS_TRIFREE", ["LEQ", "D_AVG", "DIV", "N", "C_2"]),
        ("CLASS_TRIFREE", ["LEQ", "MU_2", "SQRT", "M"]),
        ("CLASS_TRIFREE", ["LEQ", "MU_2", "D_AVG"]),
        ("CLASS_TRIFREE", ["LEQ", "MU_2", "LAM_1"]),
        ("CLASS_TRIFREE", ["LEQ", "LAM_2", "SQRT", "M"]),
        ("CLASS_TRIFREE", ["LEQ", "C_0", "ADD", "LAM_2", "MU_2"]),
        ("CLASS_BIP", ["LEQ", "LAM_1", "DIV", "N", "C_2"]),
        ("CLASS_BIP", ["LEQ", "D_AVG", "DIV", "N", "C_2"]),
        ("CLASS_BIP", ["LEQ", "D_MIN", "SQRT", "M"]),
        ("CLASS_BIP", ["LEQ", "MU_2", "D_AVG"]),
        ("CLASS_BIP", ["LEQ", "CHI", "C_2"]),
        ("CLASS_BIP", ["LEQ", "OMEGA", "C_2"]),
        ("CLASS_BIP", ["LEQ", "MUL", "D_MIN", "HARMONIC", "M"]),
        # Tree multi-step identities & bounds
        ("CLASS_TREE", ["LEQ", "M", "SUB", "N", "C_1"]),
        ("CLASS_TREE", ["LEQ", "LAM_1", "SQRT", "SUB", "N", "C_1"]),
        ("CLASS_TREE", ["LEQ", "D_AVG", "SQRT", "M"]),
        ("CLASS_TREE", ["LEQ", "MU_2", "C_1"]),
        ("CLASS_TREE", ["LEQ", "C_0", "LAM_2"]),
        ("CLASS_TREE", ["LEQ", "RAD", "SUB", "N", "C_1"]),
        ("CLASS_TREE", ["LEQ", "DIV", "N", "C_2", "ALPHA"]),
        # Planar Euler & Four-Color chains
        ("CLASS_PLANAR", ["LEQ", "M", "SUB", "MUL", "C_3", "N", "C_6"]),
        ("CLASS_PLANAR", ["LEQ", "D_MIN", "C_5"]),
        ("CLASS_PLANAR", ["LEQ", "CHI", "C_4"]),
        ("CLASS_PLANAR", ["LEQ", "D_AVG", "C_6"]),
        ("CLASS_PLANAR", ["LEQ", "OMEGA", "C_4"]),
        # Cubic exact & spectral chains
        ("CLASS_CUBIC", ["LEQ", "LAM_1", "C_3"]),
        ("CLASS_CUBIC", ["LEQ", "D_AVG", "C_3"]),
        ("CLASS_CUBIC", ["LEQ", "M", "DIV", "MUL", "C_3", "N", "C_2"]),
        ("CLASS_CUBIC", ["LEQ", "CHI", "C_4"]),
        ("CLASS_CUBIC", ["LEQ", "ALPHA", "DIV", "N", "C_2"]),
        ("CLASS_CUBIC", ["LEQ", "DIV", "N", "C_4", "DOM"]),
    ]


def _replay_proof_to_her(spec: ConjectureSpec, tactics: list[str]) -> list[dict[str, Any]]:
    """Verify every step in ProofEnv and return Hindsight Experience Replay examples."""
    if not tactics:
        return []
    env = ProofEnv(spec)
    out: list[dict[str, Any]] = []
    for step_idx, tac in enumerate(tactics):
        if tac not in env.legal_actions():
            return []
        ids = (
            encode_conjecture(spec, mode="PROVE")
            if step_idx == 0
            else sympy_goal_to_tokens(env.goal, spec.graph_class, fallback_spec=spec, mode="PROVE")
        )
        try:
            t_idx = tactic_token_to_index(tac)
        except KeyError:
            return []
        out.append({"input_ids": ids, "tactic_idx": t_idx, "value": 1.0})
        if not env.step(tac).valid:
            return []
    return out if env.done else []


def generate_multistep_proof_curriculum(
    *,
    seed: int = 42,
    bench_blacklist: set[str] | None = None,
    max_examples: int = 800,
) -> tuple[list[dict[str, Any]], list[ConjectureSpec]]:
    """Synthesize and deterministically verify 2-to-6-step proof chains with Hindsight Experience Replay."""
    bl = bench_blacklist or set()
    prover = MCTSProver(model=None, timeout_sec=1.2, seed=seed, lemma_bank=None)
    battery = build_screening_battery(seed=seed, target_size=64)

    seed_specs: list[ConjectureSpec] = []
    for cls_tok, toks in _curated_multistep_specs():
        try:
            sp = parse_relation_prefix(toks, graph_class=cls_tok)
        except DSLParseError:
            continue
        seed_specs.append(sp)

    # Also synthesize structural weakenings/compositions of verified base theorems (keeps depth <= 7)
    expanded: list[ConjectureSpec] = list(seed_specs)
    shift_toks = ("C_HALF", "C_1", "C_2")
    for sp in seed_specs:
        if not uses_tier2(sp) and ast_complexity(sp) <= 7:
            for sh in shift_toks:
                expanded.append(
                    ConjectureSpec(
                        graph_class=sp.graph_class,
                        relation="LEQ",
                        lhs=sp.lhs,
                        rhs=ExprNode("ADD", (sp.rhs, ExprNode(sh))),
                    )
                )

    her_rows: list[dict[str, Any]] = []
    proved_specs: list[ConjectureSpec] = []
    seen_hashes: set[str] = set()

    for sp in expanded:
        if len(her_rows) >= max_examples:
            break
        canon = _canon_spec(sp)
        h_raw, h_can = ast_hash(sp), ast_hash(canon)
        if h_raw in bl or h_can in bl or h_can in seen_hashes:
            continue
        seen_hashes.add(h_can)

        pool = [g for g in battery if g.number_of_nodes() <= 14] if uses_tier2(sp) else battery
        ev = evaluate_batch(sp, pool, eps=1e-7)
        if any(r.valid and r.is_counterexample for r in ev):
            continue

        res = prover.prove(sp, simulations=96, timeout_sec=1.2)
        if not res.proved or not res.tactics:
            continue
        step_rows = _replay_proof_to_her(sp, res.tactics)
        if not step_rows:
            continue
        her_rows.extend(step_rows)
        proved_specs.append(sp)

    return her_rows, proved_specs


def build_contrastive_value_pairs(
    true_specs: list[ConjectureSpec],
    disproved_specs: list[ConjectureSpec],
    battery: list[nx.Graph],
    rng: np.random.Generator,
    *,
    bench_blacklist: set[str] | None = None,
    max_per_class: int = 3000,
) -> list[dict[str, Any]]:
    """Build strictly 50/50 True (+1) / False (-1) PROVE-mode examples with verified contrastive negatives."""
    bl = bench_blacklist or set()
    tier1_bat = battery[:48]
    tier2_bat = [g for g in battery[:48] if g.number_of_nodes() <= 14]

    pos_map: dict[str, list[int]] = {}
    neg_map: dict[str, list[int]] = {}

    def _allowed(sp: ConjectureSpec) -> bool:
        return ast_hash(sp) not in bl and ast_hash(_canon_spec(sp)) not in bl

    for sp in true_specs:
        if len(pos_map) >= max_per_class:
            break
        if not _allowed(sp):
            continue
        k = f"{sp.graph_class}::{ast_hash(_canon_spec(sp))}"
        if k not in pos_map:
            pos_map[k] = encode_conjecture(sp, mode="PROVE")

    for sp in disproved_specs:
        if len(neg_map) >= max_per_class:
            break
        if not _allowed(sp):
            continue
        k = f"{sp.graph_class}::{ast_hash(_canon_spec(sp))}"
        if k not in neg_map:
            neg_map[k] = encode_conjecture(sp, mode="PROVE")

    # Generate hard contrastive perturbations of True statements (only kept if battery actually refutes them!)
    perturb_ops = ("SUB_C1", "SUB_HALF", "FLIP")
    shuffled_true = list(true_specs)
    rng.shuffle(shuffled_true)  # type: ignore[arg-type]
    for sp in shuffled_true:
        if len(neg_map) >= max(len(pos_map), max_per_class):
            break
        for mode_p in perturb_ops:
            if mode_p == "SUB_C1":
                cand = ConjectureSpec(sp.graph_class, "LEQ", sp.lhs, ExprNode("SUB", (sp.rhs, ExprNode("C_1"))))
            elif mode_p == "SUB_HALF":
                cand = ConjectureSpec(sp.graph_class, "LEQ", sp.lhs, ExprNode("SUB", (sp.rhs, ExprNode("C_HALF"))))
            else:
                cand = ConjectureSpec(sp.graph_class, "LEQ", sp.rhs, sp.lhs)
            if ast_complexity(cand) > 13 or not _allowed(cand):
                continue
            k = f"{cand.graph_class}::{ast_hash(_canon_spec(cand))}"
            if k in pos_map or k in neg_map:
                continue
            pool = tier2_bat if uses_tier2(cand) else tier1_bat
            ev = evaluate_batch(cand, pool, eps=1e-7)
            if any(r.valid and r.is_counterexample for r in ev):
                neg_map[k] = encode_conjecture(cand, mode="PROVE")
                break

    pos_list = list(pos_map.values())
    neg_list = list(neg_map.values())
    n_pair = min(len(pos_list), len(neg_list))
    if n_pair == 0:
        return []

    p_idx = rng.choice(len(pos_list), size=n_pair, replace=False)
    n_idx = rng.choice(len(neg_list), size=n_pair, replace=False)
    balanced: list[dict[str, Any]] = []
    for idx in p_idx:
        balanced.append({"input_ids": pos_list[int(idx)], "value": 1.0})
    for idx in n_idx:
        balanced.append({"input_ids": neg_list[int(idx)], "value": -1.0})
    rng.shuffle(balanced)  # type: ignore[arg-type]
    return balanced


def _read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as f:  # type: ignore[call-overload]
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def export_compact_seed_corpus(
    *,
    discoveries_dir: str | Path = "data/discoveries",
    out_gz_path: str | Path = "data/curated_discoveries_seed.jsonl.gz",
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
    max_proved: int = 2000,
    max_disproved: int = 1200,
    max_open: int = 1000,
) -> dict[str, Any]:
    """Export a compact (<1 MB), deduplicated, bench-clean gzipped JSONL seed corpus for GitHub/Colab."""
    disc_dir = Path(discoveries_dir)
    out_p = Path(out_gz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bl = load_bench_blacklist(bench_path)

    seen: set[tuple[str, str]] = set()
    selected: list[dict[str, Any]] = []
    counts = {"proved": 0, "disproved": 0, "open": 0, "blacklist_skipped": 0}

    def _keep_unique(toks: list[str], cls: str) -> ConjectureSpec | None:
        try:
            sp = parse_relation_prefix(toks, graph_class=cls)
        except (KeyError, DSLParseError):
            return None
        canon = _canon_spec(sp)
        if ast_hash(sp) in bl or ast_hash(canon) in bl:
            counts["blacklist_skipped"] += 1
            return None
        key = (cls, ast_hash(canon))
        if key in seen:
            return None
        seen.add(key)
        return sp

    master_rows = _read_jsonl_any(disc_dir / "discoveries_master_log.jsonl")
    proved_raw = (
        [r for r in master_rows if str(r.get("status", "")) == "proved"]
        + _read_jsonl_any(disc_dir / "created_and_proved.jsonl")
        + _read_jsonl_any(disc_dir / "proved.jsonl")
    )
    # Prioritize multi-step proofs (>=2 tactics) first
    proved_raw.sort(
        key=lambda r: len((r.get("proof") or {}).get("tactics") or r.get("tactics") or []),
        reverse=True,
    )
    for rec in proved_raw:
        if counts["proved"] >= max_proved:
            break
        toks = rec.get("prefix_tokens")
        cls = str(rec.get("graph_class", ""))
        if not isinstance(toks, list) or not cls or len(toks) > 22:
            continue
        tactics = (rec.get("proof") or {}).get("tactics") if isinstance(rec.get("proof"), dict) else rec.get("tactics")
        if not isinstance(tactics, list) or not tactics:
            continue
        sp = _keep_unique(toks, cls)
        if sp is None:
            continue
        selected.append(
            {
                "kind": "proved",
                "graph_class": cls,
                "prefix_tokens": toks,
                "tactics": [str(t) for t in tactics],
            }
        )
        counts["proved"] += 1

    disproved_raw = (
        [r for r in master_rows if str(r.get("status", "")).startswith("disproved")]
        + _read_jsonl_any(disc_dir / "disproved.jsonl")
    )
    disproved_raw.sort(
        key=lambda r: (
            str((r.get("counterexample") or {}).get("discovery_method", "")) in {"ce_rl", "deep_extremal_30", "hybrid_mcmc"},
            6 <= int((r.get("counterexample") or {}).get("num_nodes", 0) or 0) <= 32,
        ),
        reverse=True,
    )
    for rec in disproved_raw:
        if counts["disproved"] >= max_disproved:
            break
        toks = rec.get("prefix_tokens")
        cls = str(rec.get("graph_class", ""))
        ce_obj = rec.get("counterexample") if isinstance(rec.get("counterexample"), dict) else rec
        g6 = ce_obj.get("graph6")
        if not isinstance(toks, list) or not cls or not g6 or len(toks) > 24:
            continue
        try:
            g = nx.from_graph6_bytes(str(g6).encode("ascii"))
        except (ValueError, nx.NetworkXError):
            continue
        if not (3 <= g.number_of_nodes() <= 32):
            continue
        sp = _keep_unique(toks, cls)
        if sp is None:
            continue
        selected.append(
            {
                "kind": "disproved",
                "graph_class": cls,
                "prefix_tokens": toks,
                "graph6": str(g6),
                "num_nodes": g.number_of_nodes(),
            }
        )
        counts["disproved"] += 1

    ext_margins: dict[str, float] = {}
    for er in _read_jsonl_any(disc_dir / "extremal.jsonl"):
        eh, ebm = er.get("ast_hash"), er.get("best_margin")
        if eh and ebm is not None:
            try:
                ext_margins[str(eh)] = float(ebm)
            except (TypeError, ValueError):
                continue

    open_raw = [r for r in master_rows if str(r.get("status", "")).startswith("unbroken")] + _read_jsonl_any(
        disc_dir / "open_created.jsonl"
    )
    for rec in open_raw:
        if counts["open"] >= max_open:
            break
        toks = rec.get("prefix_tokens")
        cls = str(rec.get("graph_class", ""))
        if not isinstance(toks, list) or not cls or len(toks) > 18:
            continue
        bm = (rec.get("extremal") or {}).get("best_margin") if isinstance(rec.get("extremal"), dict) else rec.get("best_margin")
        if bm is None:
            bm = ext_margins.get(str(rec.get("ast_hash", "")))
        if bm is None or abs(float(bm)) > 0.15:
            continue
        sp = _keep_unique(toks, cls)
        if sp is None or not is_clean_conjecture(sp, max_complexity=11):
            continue
        selected.append({"kind": "open", "graph_class": cls, "prefix_tokens": toks})
        counts["open"] += 1

    with gzip.open(out_p, "wt", encoding="utf-8") as gz:
        for row in selected:
            gz.write(json.dumps(row) + "\n")

    size_kb = round(out_p.stat().st_size / 1024.0, 2)
    return {"out_path": str(out_p), "size_kb": size_kb, "counts": counts}


def build_gpu_training_corpus(
    *,
    seed_corpus_path: str | Path = "data/curated_discoveries_seed.jsonl.gz",
    targets_path: str | Path = "data/open_conjectures/targets.json",
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build balanced multi-task dataset (LM, HER proof steps, edge policy <=32, 50/50 contrastive values)."""
    rng = np.random.default_rng(seed)
    bl = load_bench_blacklist(bench_path)
    battery = build_screening_battery(seed=seed, target_size=64)

    lm_samples: list[dict[str, Any]] = []
    prove_samples: list[dict[str, Any]] = []
    edge_samples: list[dict[str, Any]] = []
    true_specs: list[ConjectureSpec] = []
    disproved_specs: list[ConjectureSpec] = []

    # 1. Multi-step proof curriculum + Hindsight Experience Replay
    her_rows, curr_specs = generate_multistep_proof_curriculum(
        seed=seed,
        bench_blacklist=bl,
        max_examples=80 if dry_run else 1200,
    )
    prove_samples.extend(her_rows)
    true_specs.extend(curr_specs)
    for sp in curr_specs:
        if is_clean_conjecture(sp, max_complexity=13):
            lm_samples.append({"input_ids": encode_conjecture(sp, mode="CONJECTURE")})

    # 2. Mined seed corpus (gzipped GitHub-friendly export)
    sc_path = Path(seed_corpus_path)
    seed_rows = _read_jsonl_any(sc_path)
    if dry_run:
        seed_rows = seed_rows[:120]
    for rec in seed_rows:
        kind = str(rec.get("kind", ""))
        toks = rec.get("prefix_tokens")
        cls = str(rec.get("graph_class", ""))
        if not isinstance(toks, list) or not cls:
            continue
        try:
            sp = parse_relation_prefix(toks, graph_class=cls)
        except DSLParseError:
            continue
        if ast_hash(sp) in bl or ast_hash(_canon_spec(sp)) in bl:
            continue

        if kind == "proved":
            tactics = [str(t) for t in rec.get("tactics", [])]
            her = _replay_proof_to_her(sp, tactics)
            if her:
                prove_samples.extend(her)
                true_specs.append(sp)
                if is_clean_conjecture(sp, max_complexity=13):
                    lm_samples.append({"input_ids": encode_conjecture(sp, mode="CONJECTURE")})
        elif kind == "disproved":
            g6 = rec.get("graph6")
            if g6:
                try:
                    g = nx.from_graph6_bytes(str(g6).encode("ascii"))
                except (ValueError, nx.NetworkXError):
                    continue
                if 3 <= g.number_of_nodes() <= 32:
                    nn, ed = _graph_to_edges(g)
                    edge_samples.append(
                        {
                            "input_ids": encode_conjecture(sp, mode="DISPROVE"),
                            "num_nodes": nn,
                            "edges": ed,
                            "value": -1.0,
                        }
                    )
                    disproved_specs.append(sp)
        elif kind == "open" and is_clean_conjecture(sp, max_complexity=13):
            lm_samples.append({"input_ids": encode_conjecture(sp, mode="CONJECTURE")})

    # 3. Verified targets.json anchors
    t_path = Path(targets_path)
    if t_path.is_file():
        prover_t = MCTSProver(model=None, timeout_sec=0.8, seed=seed)
        entries = json.loads(t_path.read_text(encoding="utf-8")).get("conjectures", [])
        if dry_run:
            entries = entries[:10]
        for e in entries:
            try:
                sp = parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"])
            except (KeyError, DSLParseError):
                continue
            if ast_hash(sp) in bl or ast_hash(_canon_spec(sp)) in bl:
                continue
            grp = str(e.get("group", ""))
            if grp == "benchmark_true":
                true_specs.append(sp)
                if is_clean_conjecture(sp, max_complexity=13):
                    lm_samples.append({"input_ids": encode_conjecture(sp, mode="CONJECTURE")})
                pr = prover_t.prove(sp, simulations=32, timeout_sec=0.6)
                if pr.proved and pr.tactics:
                    prove_samples.extend(_replay_proof_to_her(sp, pr.tactics))
            elif grp == "benchmark_refutable":
                disproved_specs.append(sp)
                for g6 in e.get("exclude_graph6", []):
                    try:
                        g = nx.from_graph6_bytes(str(g6).encode("ascii"))
                        if 3 <= g.number_of_nodes() <= 32:
                            nn, ed = _graph_to_edges(g)
                            edge_samples.append(
                                {
                                    "input_ids": encode_conjecture(sp, mode="DISPROVE"),
                                    "num_nodes": nn,
                                    "edges": ed,
                                    "value": -1.0,
                                }
                            )
                            break
                    except (ValueError, nx.NetworkXError):
                        continue

    # 4. Strict 50/50 contrastive value corpus (all PROVE mode)
    value_samples = build_contrastive_value_pairs(
        true_specs,
        disproved_specs,
        battery,
        rng,
        bench_blacklist=bl,
        max_per_class=80 if dry_run else 3500,
    )

    return {
        "lm_samples": lm_samples,
        "prove_samples": prove_samples,
        "edge_samples": edge_samples,
        "value_samples": value_samples,
        "true_specs": true_specs,
        "disproved_specs": disproved_specs,
        "stats": {
            "lm_samples": len(lm_samples),
            "prove_samples": len(prove_samples),
            "edge_samples": len(edge_samples),
            "value_samples": len(value_samples),
            "curriculum_specs": len(curr_specs),
        },
    }
