"""Collapse-proof AFK recursive self-play evolution engine (`crop evolve`)."""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import sympy
import torch
import torch.nn.functional as F

from src.data.synthetic_factory import sympy_goal_to_tokens, tactic_token_to_index
from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.generator import is_clean_conjecture
from src.dsl.tokenizer import (
    ast_hash,
    canonicalize,
    encode_conjecture,
    get_vocab_tokens,
    parse_relation_prefix,
)
from src.eval.benchmark_arena import evaluate_checkpoint, load_bench_blacklist
from src.kernel.evaluator import build_screening_battery, evaluate_batch
from src.kernel.literature import LiteratureIndex
from src.kernel.tactics import ProofEnv
from src.model.transformer import (
    CROPModelConfig,
    CROPTransformer,
    compute_multitask_loss,
)
from src.search.ce_refuter import CERefuter
from src.search.discover import _ranked_noteworthy, run_discovery_loop
from src.search.mcts_prover import MCTSProver
from src.search.selfplay_orchestrator import (
    ReplayBuffer,
    _graph_to_edges,
    _pad_sequences,
)
from src.utils.telemetry import (
    save_checkpoint,
    set_deterministic_seeds,
    strip_compiled_prefix,
)

_NUM_TACTICS = len(get_vocab_tokens("tactic"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return rows
    return rows


def _append_jsonl_atomic_line(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_backup(src_weights: Path, backup_path: Path) -> bool:
    if not src_weights.is_file() or backup_path.is_file():
        return False
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = backup_path.with_suffix(".pt.tmp")
    shutil.copy2(src_weights, tmp)
    os.replace(tmp, backup_path)
    return True


def _canonical_spec(spec: ConjectureSpec) -> ConjectureSpec:
    return ConjectureSpec(
        graph_class=spec.graph_class,
        relation=spec.relation,
        lhs=canonicalize(spec.lhs),
        rhs=canonicalize(spec.rhs),
    )


def _sympy_gap_signature(spec: ConjectureSpec) -> str:
    env = ProofEnv(spec)
    try:
        if env.goal.has(sympy.Min, sympy.Max, sympy.log, sympy.Abs) or sympy.count_ops(env.goal) > 20:
            return f"{spec.graph_class}::{ast_hash(_canonical_spec(spec))}"
        return f"{spec.graph_class}::{sympy.expand(env.goal)}"
    except (ValueError, TypeError, ZeroDivisionError, sympy.SympifyError):
        return f"{spec.graph_class}::{ast_hash(_canonical_spec(spec))}"


def _replay_proof_to_items(
    spec: ConjectureSpec,
    tactics: list[str],
) -> list[tuple[list[int], list[float], float]]:
    """Verify a tactic trace step-by-step in ProofEnv and return training (ids, policy, val) rows."""
    if not tactics:
        return []
    env = ProofEnv(spec)
    rows: list[tuple[list[int], list[float], float]] = []
    for step_idx, tac in enumerate(tactics):
        if tac not in env.legal_actions():
            return []
        if step_idx == 0:
            inp_ids = encode_conjecture(spec, mode="PROVE")
        else:
            inp_ids = sympy_goal_to_tokens(env.goal, spec.graph_class, fallback_spec=spec, mode="PROVE")
        try:
            t_idx = tactic_token_to_index(tac)
        except KeyError:
            return []
        target = [0.0] * _NUM_TACTICS
        target[t_idx] = 1.0
        rows.append((inp_ids, target, 1.0))
        outcome = env.step(tac)
        if not outcome.valid:
            return []
    return rows if env.done else []


def curate_evolve_dataset(
    *,
    discoveries_dir: str | Path = "data/discoveries",
    targets_path: str | Path = "data/open_conjectures/targets.json",
    bench_blacklist: set[str] | None = None,
    seed: int = 42,
    max_anchor_prove: int = 24,
    max_anchor_refute: int = 24,
) -> dict[str, Any]:
    """Curate deduplicated, leakage-free, 50/50-balanced training data from discoveries and anchors."""
    rng = np.random.default_rng(seed)
    disc_dir = Path(discoveries_dir)
    blacklist = bench_blacklist or set()

    replay = ReplayBuffer(max_size=30000)
    pos_value_anchors: list[list[int]] = []
    neg_value_anchors: list[list[int]] = []
    pos_value_disc: list[list[int]] = []
    neg_value_disc: list[list[int]] = []

    seen_keys: set[tuple[str, str]] = set()
    seen_sympy: set[str] = set()
    stats = {
        "proved_curated": 0,
        "disproved_curated": 0,
        "sharp_open_lm": 0,
        "anchors_pos": 0,
        "anchors_neg": 0,
        "dedup_skipped": 0,
        "blacklist_skipped": 0,
    }

    def _register_unique(spec: ConjectureSpec) -> bool:
        canon = _canonical_spec(spec)
        h_raw = ast_hash(spec)
        h_can = ast_hash(canon)
        if h_raw in blacklist or h_can in blacklist:
            stats["blacklist_skipped"] += 1
            return False
        k = (spec.graph_class, h_can)
        if k in seen_keys:
            stats["dedup_skipped"] += 1
            return False
        sig = _sympy_gap_signature(spec)
        if sig in seen_sympy:
            stats["dedup_skipped"] += 1
            return False
        seen_keys.add(k)
        seen_sympy.add(sig)
        return True

    # 1. Verified Anchor Pool (targets.json) to prevent distribution collapse (~40% calibration mix)
    t_path = Path(targets_path)
    if t_path.is_file():
        try:
            t_raw = json.loads(t_path.read_text(encoding="utf-8")).get("conjectures", [])
        except (OSError, json.JSONDecodeError):
            t_raw = []
        prover_anchor = MCTSProver(model=None, timeout_sec=0.8, seed=seed)
        refuter_anchor = CERefuter(model=None, population_size=16, generations_per_order=2, seed=seed)
        anchor_bat = build_screening_battery(seed=seed, target_size=32)

        for entry in t_raw:
            try:
                sp = parse_relation_prefix(entry["prefix_tokens"], graph_class=entry["graph_class"])
            except (KeyError, DSLParseError):
                continue
            if not _register_unique(sp):
                continue
            grp = str(entry.get("group", ""))
            if grp == "benchmark_true" and stats["anchors_pos"] < max_anchor_prove:
                stats["anchors_pos"] += 1
                pos_value_anchors.append(encode_conjecture(sp, mode="PROVE"))
                if is_clean_conjecture(sp, max_complexity=13):
                    replay.add_lm(encode_conjecture(sp, mode="CONJECTURE"))
                pres = prover_anchor.prove(sp, simulations=24, timeout_sec=0.6)
                if pres.proved and pres.tactics:
                    for ids, pol, val in _replay_proof_to_items(sp, pres.tactics):
                        replay.add_prove(ids, pol, val)
            elif grp == "benchmark_refutable" and stats["anchors_neg"] < max_anchor_refute:
                stats["anchors_neg"] += 1
                neg_value_anchors.append(encode_conjecture(sp, mode="PROVE"))
                ce_g: nx.Graph | None = None
                for g6 in entry.get("exclude_graph6", []):
                    try:
                        ce_g = nx.from_graph6_bytes(str(g6).encode("ascii"))
                        break
                    except (ValueError, nx.NetworkXError):
                        continue
                if ce_g is None:
                    ev = evaluate_batch(sp, anchor_bat, eps=1e-7)
                    for g_cand, r in zip(anchor_bat, ev, strict=True):
                        if r.valid and r.is_counterexample:
                            ce_g = g_cand
                            break
                if ce_g is None:
                    rr = refuter_anchor.refute(sp, node_schedule=(4, 6, 8), max_generations=2, hybrid_mcmc=False)
                    if rr.refuted and rr.graph is not None:
                        ce_g = rr.graph
                if ce_g is not None:
                    nn, ed = _graph_to_edges(ce_g)
                    replay.add_edge(encode_conjecture(sp, mode="DISPROVE"), nn, ed, value=-1.0)

    # 2. Fresh Discovery Logs
    master_rows = _read_jsonl(disc_dir / "discoveries_master_log.jsonl")
    proved_rows = _read_jsonl(disc_dir / "proved.jsonl")
    disproved_rows = _read_jsonl(disc_dir / "disproved.jsonl")
    open_rows = _read_jsonl(disc_dir / "open_created.jsonl")

    # Prefer master log entries (richer proof/CE traces), then standalone files
    combined_proved = [r for r in master_rows if str(r.get("status", "")) == "proved"] + proved_rows
    rng.shuffle(combined_proved)  # type: ignore[arg-type]
    for rec in combined_proved:
        if stats["proved_curated"] >= 600:
            break
        prefix_toks = rec.get("prefix_tokens")
        if not isinstance(prefix_toks, list) or len(prefix_toks) > 20:
            continue
        try:
            sp = parse_relation_prefix(prefix_toks, graph_class=rec["graph_class"])
        except (KeyError, DSLParseError):
            continue
        if not _register_unique(sp):
            continue
        tactics = rec.get("proof", {}).get("tactics") if isinstance(rec.get("proof"), dict) else rec.get("tactics")
        if not isinstance(tactics, list):
            continue
        items = _replay_proof_to_items(sp, [str(t) for t in tactics])
        if not items:
            continue
        # Emphasize >= 2 step multi-lemma/tactic traces; allow some 1-step if sparse
        if len(tactics) < 2 and stats["proved_curated"] >= 60:
            continue
        for ids, pol, val in items:
            replay.add_prove(ids, pol, val)
        if is_clean_conjecture(sp, max_complexity=13):
            replay.add_lm(encode_conjecture(sp, mode="CONJECTURE"))
        pos_value_disc.append(encode_conjecture(sp, mode="PROVE"))
        stats["proved_curated"] += 1

    combined_disproved = [r for r in master_rows if str(r.get("status", "")).startswith("disproved")] + disproved_rows
    # Sort so larger counterexamples (n >= 6) and tighter violations are curated first
    combined_disproved.sort(
        key=lambda r: (
            int((r.get("counterexample") or {}).get("num_nodes", 0) or 0) >= 6,
            str((r.get("counterexample") or {}).get("discovery_method", "")) in {"ce_rl", "deep_extremal_30", "hybrid_mcmc"},
        ),
        reverse=True,
    )
    for rec in combined_disproved:
        if stats["disproved_curated"] >= 600:
            break
        try:
            sp = parse_relation_prefix(rec["prefix_tokens"], graph_class=rec["graph_class"])
        except (KeyError, DSLParseError):
            continue
        ce_obj = rec.get("counterexample") if isinstance(rec.get("counterexample"), dict) else rec
        g6 = ce_obj.get("graph6")
        if not g6:
            continue
        if not _register_unique(sp):
            continue
        try:
            g = nx.from_graph6_bytes(str(g6).encode("ascii"))
        except (ValueError, nx.NetworkXError):
            continue
        if g.number_of_nodes() < 3:
            continue
        nn, ed = _graph_to_edges(g)
        replay.add_edge(encode_conjecture(sp, mode="DISPROVE"), nn, ed, value=-1.0)
        neg_value_disc.append(encode_conjecture(sp, mode="PROVE"))
        stats["disproved_curated"] += 1

    # Sharp Open/Extremal survivors reinforce generator quality (join best_margin from extremal.jsonl)
    ext_margins: dict[str, float] = {}
    for erow in _read_jsonl(disc_dir / "extremal.jsonl"):
        eh = erow.get("ast_hash")
        ebm = erow.get("best_margin")
        if eh and ebm is not None:
            try:
                ext_margins[str(eh)] = float(ebm)
            except (TypeError, ValueError):
                continue

    combined_open = [r for r in master_rows if str(r.get("status", "")).startswith("open")] + open_rows
    for rec in combined_open:
        if stats["sharp_open_lm"] >= 400:
            break
        try:
            sp = parse_relation_prefix(rec["prefix_tokens"], graph_class=rec["graph_class"])
        except (KeyError, DSLParseError):
            continue
        ext = rec.get("extremal") if isinstance(rec.get("extremal"), dict) else {}
        best_gap = ext.get("best_margin", rec.get("best_margin"))
        if best_gap is None:
            best_gap = ext_margins.get(str(rec.get("ast_hash", ""))) or ext_margins.get(ast_hash(sp))
        if best_gap is None:
            continue
        try:
            gap_f = float(best_gap)
        except (TypeError, ValueError):
            continue
        if abs(gap_f) > 0.15 or not is_clean_conjecture(sp, max_complexity=13):
            continue
        if not _register_unique(sp):
            continue
        replay.add_lm(encode_conjecture(sp, mode="CONJECTURE"))
        stats["sharp_open_lm"] += 1

    # 3. Strict 50/50 Value Calibration Pool (~40% anchor, ~60% fresh discovery)
    # Build balanced pos/neg lists
    n_disc_pair = min(len(pos_value_disc), len(neg_value_disc))
    n_anch_pair = min(len(pos_value_anchors), len(neg_value_anchors))
    target_anch = max(n_anch_pair, int(0.67 * n_disc_pair)) if n_disc_pair > 0 else n_anch_pair
    pos_pool: list[list[int]] = []
    neg_pool: list[list[int]] = []
    if n_disc_pair > 0:
        d_pos_idx = rng.choice(len(pos_value_disc), size=n_disc_pair, replace=False)
        d_neg_idx = rng.choice(len(neg_value_disc), size=n_disc_pair, replace=False)
        pos_pool.extend(pos_value_disc[int(i)] for i in d_pos_idx)
        neg_pool.extend(neg_value_disc[int(i)] for i in d_neg_idx)
    if n_anch_pair > 0 and target_anch > 0:
        # Repeat/sample anchor pool symmetrically to preserve ~40% anchor ratio
        a_pos_idx = rng.integers(0, len(pos_value_anchors), size=target_anch)
        a_neg_idx = rng.integers(0, len(neg_value_anchors), size=target_anch)
        pos_pool.extend(pos_value_anchors[int(i)] for i in a_pos_idx)
        neg_pool.extend(neg_value_anchors[int(i)] for i in a_neg_idx)
    # Top up one side from anchors if one discovery bucket was empty
    if not pos_pool and pos_value_anchors:
        pos_pool.extend(pos_value_anchors)
    if not neg_pool and neg_value_anchors:
        neg_pool.extend(neg_value_anchors)

    stats["value_pos_count"] = len(pos_pool)
    stats["value_neg_count"] = len(neg_pool)
    return {
        "replay": replay,
        "pos_value_ids": pos_pool,
        "neg_value_ids": neg_pool,
        "stats": stats,
    }


def _micro_train_candidate(
    champion: CROPTransformer,
    curated: dict[str, Any],
    *,
    grad_steps: int,
    batch_size: int,
    lr: float,
    entropy_coef: float,
    device: torch.device,
    seed: int,
) -> tuple[CROPTransformer, dict[str, float]]:
    """Clone champion weights, run AdamW micro-steps on curated balanced batches, return candidate."""
    candidate = CROPTransformer(copy.deepcopy(champion.config)).to(device)
    candidate.load_state_dict(copy.deepcopy(champion.state_dict()))
    candidate.train()

    optimizer = torch.optim.AdamW(candidate.parameters(), lr=lr, weight_decay=0.01)
    replay: ReplayBuffer = curated["replay"]
    pos_ids: list[list[int]] = curated["pos_value_ids"]
    neg_ids: list[list[int]] = curated["neg_value_ids"]
    rng = np.random.default_rng(seed)

    losses: list[float] = []
    half_v = max(1, batch_size // 2)
    use_amp = device.type == "cuda"

    for _ in range(max(1, grad_steps)):
        batch = replay.sample_batch(batch_size, rng)
        # Strip ReplayBuffer's mode-coupled prove/edge values so 100% of value supervision is strict 50/50 PROVE-mode balanced
        batch.pop("prove_values", None)
        for eb in batch.get("edge_batches", []):
            eb.pop("values", None)

        if pos_ids and neg_ids:
            p_idx = rng.integers(0, len(pos_ids), size=min(half_v, len(pos_ids)))
            n_idx = rng.integers(0, len(neg_ids), size=min(half_v, len(neg_ids)))
            v_seqs = [pos_ids[int(i)] for i in p_idx] + [neg_ids[int(i)] for i in n_idx]
            v_targs = [1.0] * len(p_idx) + [-1.0] * len(n_idx)
            batch["value_input_ids"] = _pad_sequences(v_seqs)
            batch["value_targets"] = torch.tensor(v_targs, dtype=torch.float32)

        if not batch:
            continue

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, _metrics = compute_multitask_loss(
                candidate,
                batch,
                loss_weights={"lm_conjecture": 0.4, "tactic_policy": 1.0, "edge_policy": 0.5, "value_mse": 3.0},
            )
            if entropy_coef > 0.0 and "prove_input_ids" in batch and batch["prove_input_ids"].numel() > 0:
                p_in = batch["prove_input_ids"].to(device)
                p_out = candidate(p_in, attention_mask=p_in.ne(0), is_causal=False)
                probs = F.softmax(p_out.tactic_logits.float(), dim=-1).clamp(min=1e-9)
                ent = -(probs * probs.log()).sum(dim=-1).mean()
                loss = loss - float(entropy_coef) * ent

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    candidate.eval()
    return candidate, {
        "steps_run": len(losses),
        "mean_loss": round(float(np.mean(losses)), 4) if losses else 0.0,
    }


def _render_evolve_summary(
    *,
    cycles: list[dict[str, Any]],
    baseline_eval: dict[str, Any],
    champion_eval: dict[str, Any],
    discoveries_dir: Path,
    elapsed_sec: float,
    hours_target: float,
    train_only: bool,
) -> str:
    lit_idx = LiteratureIndex()
    lit_bat = build_screening_battery(seed=2026, target_size=24)
    master_rows = _read_jsonl(discoveries_dir / "discoveries_master_log.jsonl")
    top_noteworthy = _ranked_noteworthy(master_rows, limit=15)

    lines = [
        "# CROP Recursive Evolution (`crop evolve`) Summary",
        "",
        f"Updated: `{datetime.now(UTC).isoformat()}`",
        f"- **Mode**: `{'train-only' if train_only else f'{hours_target:.1f}h AFK discovery + self-play'}`",
        f"- **Elapsed**: {elapsed_sec / 60.0:.1f} min ({len(cycles)} cycle(s))",
        f"- **Baseline Score**: **{baseline_eval['total_score']:.2f} / 100** (Gate: `{'PASS' if baseline_eval['passed_hard_gates'] else ','.join(baseline_eval['collapse_flags'])}`)",
        f"- **Current Champion Score**: **{champion_eval['total_score']:.2f} / 100** (Gate: `{'PASS' if champion_eval['passed_hard_gates'] else ','.join(champion_eval['collapse_flags'])}`)",
        "",
        "## Champion 5-Pillar Breakdown",
        "",
        "| Pillar | Baseline | Current Champion | Max |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("proof_depth", "Proof Depth & Efficiency"),
        ("ce_hunting", "Adversarial CE Hunting"),
        ("value_calibration", "Value Calibration"),
        ("conjecture_diversity", "Conjecture Sharpness & Diversity"),
        ("soundness_gate", "Soundness & Anti-Collapse Gate"),
    ):
        b_p = baseline_eval["pillars"][key]
        c_p = champion_eval["pillars"][key]
        lines.append(f"| {label} | {b_p['score']:.2f} | **{c_p['score']:.2f}** | {c_p['max']:.1f} |")

    lines.extend([
        "",
        "## Evolution Cycle History",
        "",
        "| Cycle | Mined (P / D / O) | Curated (P / D) | Candidate Score | Gate | Decision |",
        "| ---: | :--- | :--- | ---: | :--- | :--- |",
    ])
    for cyc in cycles:
        disc = cyc.get("discovery") or {}
        cur = cyc.get("curation", {})
        ev = cyc.get("candidate_eval", {})
        gate_str = "PASS" if ev.get("passed_hard_gates") else ",".join(ev.get("collapse_flags", []))
        lines.append(
            f"| {cyc['cycle']} | "
            f"{disc.get('proved', 0)}P / {disc.get('disproved', 0)}D / {disc.get('open_created', 0)}O | "
            f"{cur.get('proved_curated', 0)}P / {cur.get('disproved_curated', 0)}D | "
            f"{ev.get('total_score', 0.0):.2f} | `{gate_str}` | **{cyc['decision']}** |"
        )

    lines.extend(["", "## Top Verified Novel / Stronger Candidates in Master Log", ""])
    novel_count = 0
    for rec in top_noteworthy:
        cls_str = str(rec.get("graph_class", ""))
        toks = rec.get("prefix_tokens")
        lit_tag = str((rec.get("literature") or {}).get("novelty_tag", ""))
        if not lit_tag and isinstance(toks, list) and cls_str:
            try:
                sp = parse_relation_prefix(toks, graph_class=cls_str)
                lit_tag = str(lit_idx.classify_novelty(sp, lit_bat).get("novelty_tag", "UNKNOWN"))
            except (DSLParseError, ValueError):
                lit_tag = "UNKNOWN"
        status = str(rec.get("status", "")).upper()
        score = float(rec.get("interestingness_score", 0.0))
        tex = str(rec.get("latex", ""))
        lines.append(f"- **[{status} | {lit_tag or 'CHECKED'} | score={score:.1f}]** `{cls_str}`: $${tex}$$")
        novel_count += 1
        if novel_count >= 12:
            break
    if novel_count == 0:
        lines.append("_No open or proved candidates recorded yet._")

    lines.append("")
    return "\n".join(lines)


def run_evolve_loop(
    *,
    hours: float = 12.0,
    cycle_minutes: float = 45.0,
    train_only: bool = False,
    grad_steps: int = 80,
    lr: float = 8e-5,
    batch_size: int = 12,
    entropy_coef: float = 0.01,
    cooldown_ms: int = 30,
    weights_path: str | Path = "checkpoints/latest.pt",
    model_config_path: str | Path = "configs/model_20m.yaml",
    discoveries_dir: str | Path = "data/discoveries",
    targets_path: str | Path = "data/open_conjectures/targets.json",
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
    leaderboard_path: str | Path = "benchmarks/arena_leaderboard.jsonl",
    summary_out: str | Path = "reports/evolve_12h_summary.md",
    seed: int = 42,
    max_cycles: int = 0,
    cpu_half_threads: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run collapse-proof recursive self-play gated by CROP-Bench v1."""
    set_deterministic_seeds(seed)
    t_start = time.perf_counter()
    w_path = Path(weights_path)
    ckpt_dir = w_path.parent
    disc_dir = Path(discoveries_dir)
    disc_dir.mkdir(parents=True, exist_ok=True)
    lb_path = Path(leaderboard_path)
    sum_path = Path(summary_out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and cpu_half_threads:
        half_cores = max(1, (os.cpu_count() or 4) // 2)
        torch.set_num_threads(half_cores)

    # Permanent untouched backup before any self-play update
    _atomic_backup(w_path, ckpt_dir / "backup_pre_evolve.pt")

    cfg = CROPModelConfig.from_yaml(model_config_path)
    champion = CROPTransformer(cfg).to(device)
    if w_path.is_file():
        raw = torch.load(w_path, map_location=device, weights_only=False)
        state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        champion.load_state_dict(strip_compiled_prefix(state))
    champion.eval()

    blacklist = load_bench_blacklist(bench_path)
    baseline_eval = evaluate_checkpoint(
        w_path,
        bench_path=bench_path,
        model_config_path=model_config_path,
        seed=seed,
        loaded_model=champion,
    )
    champ_eval = copy.deepcopy(baseline_eval)

    if verbose:
        print(
            f"[evolve] Baseline {w_path.name}: {baseline_eval['total_score']:.2f}/100 "
            f"(gate={'PASS' if baseline_eval['passed_hard_gates'] else baseline_eval['collapse_flags']})"
        )

    deadline = t_start + max(0.01, float(hours)) * 3600.0
    cycles: list[dict[str, Any]] = []
    cycle_num = 0
    promoted_count = 0
    rejected_count = 0

    while True:
        cycle_num += 1
        disc_summary: dict[str, Any] | None = None
        if not train_only:
            rem_min = max(0.05, (deadline - time.perf_counter()) / 60.0)
            c_min = min(float(cycle_minutes), rem_min)
            disc_summary = run_discovery_loop(
                minutes=c_min,
                mode="research",
                cooldown_ms=cooldown_ms,
                discoveries_dir=disc_dir,
                model_config_path=model_config_path,
                use_loaded_model=champion,
                blacklist_hashes=blacklist,
                seed=seed + cycle_num,
                verbose=verbose,
            )

        curated = curate_evolve_dataset(
            discoveries_dir=disc_dir,
            targets_path=targets_path,
            bench_blacklist=blacklist,
            seed=seed + cycle_num,
        )
        candidate, train_metrics = _micro_train_candidate(
            champion,
            curated,
            grad_steps=grad_steps,
            batch_size=batch_size,
            lr=lr,
            entropy_coef=entropy_coef,
            device=device,
            seed=seed + cycle_num,
        )
        cand_eval = evaluate_checkpoint(
            None,
            bench_path=bench_path,
            model_config_path=model_config_path,
            seed=seed,
            loaded_model=candidate,
        )

        can_promote = bool(cand_eval["passed_hard_gates"]) and (
            float(cand_eval["total_score"]) >= float(champ_eval["total_score"])
            or not bool(champ_eval["passed_hard_gates"])
        )

        if can_promote:
            decision = "PROMOTED"
            promoted_count += 1
            champion.load_state_dict(copy.deepcopy(candidate.state_dict()))
            champion.eval()
            champ_eval = copy.deepcopy(cand_eval)
            cycle_ckpt = ckpt_dir / f"evolve_cycle_{cycle_num}.pt"
            save_checkpoint(
                cycle_ckpt,
                champion,
                step=cycle_num,
                epoch=cycle_num,
                extra={"bench": cand_eval, "train_metrics": train_metrics},
                update_latest=True,
            )
            if w_path.resolve() != (ckpt_dir / "latest.pt").resolve():
                save_checkpoint(
                    w_path,
                    champion,
                    step=cycle_num,
                    epoch=cycle_num,
                    extra={"bench": cand_eval},
                    update_latest=False,
                )
        else:
            decision = "REJECTED"
            rejected_count += 1

        cycle_row = {
            "cycle": cycle_num,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "decision": decision,
            "champion_score_before": baseline_eval["total_score"] if cycle_num == 1 else cycles[-1]["champion_score_after"],
            "champion_score_after": champ_eval["total_score"],
            "candidate_eval": cand_eval,
            "train_metrics": train_metrics,
            "curation": curated["stats"],
            "discovery": disc_summary,
        }
        cycles.append(cycle_row)
        _append_jsonl_atomic_line(lb_path, cycle_row)

        elapsed_now = time.perf_counter() - t_start
        md_text = _render_evolve_summary(
            cycles=cycles,
            baseline_eval=baseline_eval,
            champion_eval=champ_eval,
            discoveries_dir=disc_dir,
            elapsed_sec=elapsed_now,
            hours_target=hours,
            train_only=train_only,
        )
        _write_text_atomic(sum_path, md_text)

        if verbose:
            print(
                f"[evolve] Cycle {cycle_num} -> {decision} | "
                f"Candidate={cand_eval['total_score']:.2f}/100 (gate={'PASS' if cand_eval['passed_hard_gates'] else cand_eval['collapse_flags']}) | "
                f"Champion={champ_eval['total_score']:.2f}/100 | loss={train_metrics['mean_loss']}"
            )

        if train_only:
            break
        if max_cycles > 0 and cycle_num >= max_cycles:
            break
        if time.perf_counter() >= deadline - 60.0:
            break

    return {
        "train_only": train_only,
        "cycles_completed": len(cycles),
        "promoted": promoted_count,
        "rejected": rejected_count,
        "baseline_eval": baseline_eval,
        "final_champion_eval": champ_eval,
        "summary_out": str(sum_path),
        "leaderboard_path": str(lb_path),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
