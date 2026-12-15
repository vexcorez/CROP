"""CROP-Bench v1 frozen 5-pillar evaluation arena and controlled ablation runner."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.dsl.ast_nodes import DSLParseError
from src.dsl.generator import is_clean_conjecture
from src.dsl.tokenizer import (
    ast_hash,
    encode_conjecture,
    load_vocab,
    parse_relation_prefix,
)
from src.kernel.evaluator import build_screening_battery, evaluate_batch
from src.kernel.lemma_bank import LemmaBank
from src.kernel.tactics import ProofEnv
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.search.ce_refuter import CERefuter
from src.search.mcts_prover import MCTSProver
from src.utils.telemetry import strip_compiled_prefix

try:
    from rich.console import Console
    from rich.table import Table
except ImportError:  # pragma: no cover - optional fallback
    Console = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]


def load_bench_blacklist(bench_path: str | Path = "benchmarks/crop_bench_v1.json") -> set[str]:
    """Return all AST hashes in CROP-Bench v1 so evaluation problems never leak into training/discovery."""
    p = Path(bench_path)
    if not p.is_file():
        return set()
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: set[str] = set()
    for sec in ("proof_items", "refute_items", "calibration_items"):
        for item in raw.get(sec, []):
            try:
                sp = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
                out.add(ast_hash(sp))
            except (KeyError, DSLParseError):
                continue
    return out


def _load_model(
    weights_path: str | Path | None,
    model_config_path: str | Path,
    device: torch.device,
) -> CROPTransformer | None:
    if not weights_path:
        return None
    p = Path(weights_path)
    if not p.is_file():
        return None
    raw = torch.load(p, map_location=device, weights_only=False)
    state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
    state = strip_compiled_prefix(state)
    cfg = CROPModelConfig.from_yaml(model_config_path)
    model = CROPTransformer(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_checkpoint(
    weights_path: str | Path | None,
    *,
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
    model_config_path: str | Path = "configs/model_20m.yaml",
    seed: int = 2026,
    loaded_model: CROPTransformer | None = None,
) -> dict[str, Any]:
    """Grade a 20M CROP checkpoint across the 5 pillars of CROP-Bench v1 (0..100 + Hard Gates)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = loaded_model if loaded_model is not None else _load_model(weights_path, model_config_path, device)
    bench = json.loads(Path(bench_path).read_text(encoding="utf-8"))

    # Pillar 1: Proof Depth & Efficiency (30 pts max)
    tier_weights_p = {"easy": 1.5, "medium": 2.0, "stretch": 2.5}
    prover = MCTSProver(model=model, device=device, timeout_sec=1.5, seed=seed, lemma_bank=None)
    p1_pts = 0.0
    p1_solved = 0
    p1_steps: list[int] = []
    for item in bench.get("proof_items", []):
        sp = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
        res = prover.prove(sp, simulations=32, timeout_sec=1.5)
        if res.proved:
            env = ProofEnv(sp)
            if all(env.step(tac).valid for tac in res.tactics) and env.done:
                p1_solved += 1
                p1_steps.append(len(res.tactics))
                p1_pts += float(tier_weights_p.get(item.get("tier", "medium"), 2.0))
    p1_score = round(min(30.0, p1_pts), 2)

    # Pillar 2: Adversarial Counterexample Hunting (25 pts max)
    tier_weights_r = {"small": 1.5, "medium": 2.5, "hard": 3.5}
    refuter = CERefuter(model=model, device=device, population_size=28, generations_per_order=4, seed=seed)
    p2_pts = 0.0
    p2_refuted = 0
    for item in bench.get("refute_items", []):
        sp = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
        r_res = refuter.refute(
            sp,
            node_schedule=(4, 6, 8, 12),
            max_generations=4,
            deadline=time.perf_counter() + 1.5,
        )
        if r_res.refuted and r_res.audit_verdict is not None and r_res.audit_verdict.verified:
            p2_refuted += 1
            p2_pts += float(tier_weights_r.get(item.get("tier", "medium"), 2.5))
    p2_score = round(min(25.0, p2_pts), 2)

    # Pillar 3: Pure Neural Intuition / Value Calibration (20 pts max) + Policy Entropy
    cal_items = bench.get("calibration_items", [])
    val_preds: list[float] = []
    val_labels: list[float] = []
    entropies: list[float] = []
    if model is not None and cal_items:
        model.eval()
        with torch.no_grad():
            for item in cal_items:
                sp = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
                ids = encode_conjecture(sp, mode="PROVE")
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                out = model(inp, is_causal=False)
                val_preds.append(float(out.value[0, 0].item()))
                val_labels.append(float(item["label"]))
                probs = F.softmax(out.tactic_logits[0].float(), dim=-1).clamp(min=1e-9)
                entropies.append(float(-(probs * probs.log()).sum().item()))
    else:
        val_preds = [0.0] * len(cal_items)
        val_labels = [float(item["label"]) for item in cal_items]
        entropies = [math.log(22.0)] * len(cal_items)

    pos_frac = sum(1 for v in val_preds if v >= 0.0) / max(1, len(val_preds))
    same_sign_frac = max(pos_frac, 1.0 - pos_frac)
    correct_cal = sum(1 for vp, vl in zip(val_preds, val_labels, strict=True) if (vp >= 0.0) == (vl >= 0.0))
    cal_acc = correct_cal / max(1, len(val_labels))
    mean_ent = float(np.mean(entropies)) if entropies else 0.0
    p3_score = round(20.0 * cal_acc if model is not None else 0.0, 2)

    # Pillar 4: Conjecture Sharpness & Diversity (15 pts max)
    vocab = load_vocab()["tokens"]
    id_to_tok = {meta["id"]: tok for tok, meta in vocab.items()}
    classes = ("CLASS_CONN", "CLASS_TREE", "CLASS_BIP", "CLASS_CUBIC", "CLASS_PLANAR", "CLASS_TRIFREE")
    bat = build_screening_battery(seed=seed, target_size=64)
    gen_valid = 0
    gen_clean = 0
    gen_hashes: set[str] = set()
    sharp_hits = 0
    if model is not None:
        torch_gen = torch.Generator(device=device.type).manual_seed(seed)
        for i in range(30):
            cls_tok = classes[i % len(classes)]
            seq = model.generate_conjecture(class_token=cls_tok, max_new_tokens=36, generator=torch_gen)
            toks = [id_to_tok.get(tid, "PAD") for tid in seq]
            if "SEP" in toks:
                toks = toks[toks.index("SEP") + 1 :]
            if "EOS" in toks:
                toks = toks[: toks.index("EOS")]
            try:
                sp = parse_relation_prefix(toks, graph_class=cls_tok)
                gen_valid += 1
                if is_clean_conjecture(sp, max_complexity=13):
                    gen_clean += 1
                gen_hashes.add(ast_hash(sp))
                ev = evaluate_batch(sp, bat[:24], eps=1e-7)
                valid_m = [float(r.margin) for r in ev if r.valid]
                if valid_m and not any(r.is_counterexample for r in ev if r.valid) and max(valid_m) >= -0.5:
                    sharp_hits += 1
            except DSLParseError:
                continue
        div_ratio = min(1.0, len(gen_hashes) / 15.0)
        clean_ratio = gen_clean / 30.0
        sharp_ratio = min(1.0, sharp_hits / 6.0)
        p4_score = round(5.0 * clean_ratio + 6.0 * div_ratio + 4.0 * sharp_ratio, 2)
    else:
        p4_score = 0.0

    # Pillar 5: Soundness & Anti-Collapse Hard Gate (10 pts max)
    unsound = False
    for item in bench.get("refute_items", [])[:3]:
        sp = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
        env_chk = ProofEnv(sp)
        if "TAC_CLOSE_DOMAIN" in env_chk.legal_actions() and env_chk.step("TAC_CLOSE_DOMAIN").done:
            unsound = True

    collapse_flags: list[str] = []
    if unsound:
        collapse_flags.append("UNSOUND_CLOSURE")
    if model is not None:
        if same_sign_frac > 0.85:
            collapse_flags.append(f"VALUE_COLLAPSE({same_sign_frac:.2f})")
        if mean_ent < 0.25:
            collapse_flags.append(f"POLICY_ENTROPY_COLLAPSE({mean_ent:.2f})")
        if len(gen_hashes) < 3:
            collapse_flags.append(f"GENERATOR_COLLAPSE(uniq={len(gen_hashes)})")

    passed_hard_gates = len(collapse_flags) == 0
    p5_score = 10.0 if passed_hard_gates else 0.0
    total_score = round(p1_score + p2_score + p3_score + p4_score + p5_score, 2)

    return {
        "weights_path": str(weights_path) if weights_path else "kernel-only",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_score": total_score,
        "passed_hard_gates": passed_hard_gates,
        "collapse_flags": collapse_flags,
        "pillars": {
            "proof_depth": {"score": p1_score, "max": 30.0, "solved": p1_solved, "total": len(bench.get("proof_items", [])), "avg_steps": round(float(np.mean(p1_steps)), 2) if p1_steps else 0.0},
            "ce_hunting": {"score": p2_score, "max": 25.0, "refuted": p2_refuted, "total": len(bench.get("refute_items", []))},
            "value_calibration": {"score": p3_score, "max": 20.0, "accuracy": round(cal_acc, 3), "same_sign_frac": round(same_sign_frac, 3)},
            "conjecture_diversity": {"score": p4_score, "max": 15.0, "valid": gen_valid, "clean": gen_clean, "unique": len(gen_hashes), "sharp_hits": sharp_hits},
            "soundness_gate": {"score": p5_score, "max": 10.0, "policy_entropy": round(mean_ent, 3)},
        },
    }


def compare_checkpoints(
    weights_paths: list[str | Path],
    *,
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
    model_config_path: str | Path = "configs/model_20m.yaml",
    seed: int = 2026,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate and rank multiple snapshots on CROP-Bench v1."""
    results = [
        evaluate_checkpoint(p, bench_path=bench_path, model_config_path=model_config_path, seed=seed)
        for p in weights_paths
    ]
    if verbose and Console is not None and Table is not None:
        console = Console()
        tbl = Table(title="CROP-Bench v1 Snapshot Scoreboard", border_style="bright_black")
        tbl.add_column("Snapshot", style="bold")
        tbl.add_column("Total / 100", justify="right", style="cyan")
        tbl.add_column("Proofs /30", justify="right")
        tbl.add_column("CE Hunt /25", justify="right")
        tbl.add_column("Val Cal /20", justify="right")
        tbl.add_column("Gen Div /15", justify="right")
        tbl.add_column("Gate", style="bold")
        for r in results:
            pl = r["pillars"]
            gate = "[green]PASS[/green]" if r["passed_hard_gates"] else f"[red]{','.join(r['collapse_flags'])}[/red]"
            tbl.add_row(
                Path(r["weights_path"]).name,
                f"{r['total_score']:.1f}",
                f"{pl['proof_depth']['score']:.1f} ({pl['proof_depth']['solved']}/{pl['proof_depth']['total']})",
                f"{pl['ce_hunting']['score']:.1f} ({pl['ce_hunting']['refuted']}/{pl['ce_hunting']['total']})",
                f"{pl['value_calibration']['score']:.1f} ({pl['value_calibration']['accuracy']:.0%})",
                f"{pl['conjecture_diversity']['score']:.1f} ({pl['conjecture_diversity']['unique']} uniq)",
                gate,
            )
        console.print(tbl)
    return results


def run_ablation_suite(
    *,
    targets_path: str | Path = "data/open_conjectures/targets.json",
    out_dir: str | Path = "reports",
    seed: int = 42,
) -> dict[str, Any]:
    """Run controlled prover & refuter ablations on targets.json for rigorous benchmarking."""
    raw = json.loads(Path(targets_path).read_text(encoding="utf-8"))
    entries = raw.get("conjectures", [])
    true_specs = [
        (e["id"], parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"]))
        for e in entries
        if e.get("group") == "benchmark_true"
    ][:12]
    ref_specs = [
        (e["id"], parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"]))
        for e in entries
        if e.get("group") == "benchmark_refutable"
    ][:10]

    # Prover ablation: MCTS (no LemmaBank, 32 sims) vs MCTS + LemmaBank (64 sims)
    p_raw = MCTSProver(model=None, timeout_sec=1.5, seed=seed, lemma_bank=None)
    lb = LemmaBank()
    lb.load_discoveries_dir("data/discoveries")
    p_full = MCTSProver(model=None, timeout_sec=1.5, seed=seed, lemma_bank=lb)

    raw_solved = sum(1 for _, sp in true_specs if p_raw.prove(sp, simulations=32).proved)
    full_solved = sum(1 for _, sp in true_specs if p_full.prove(sp, simulations=64).proved)

    # Refuter ablation: Pure CE-RL vs Hybrid MCMC + CE-RL
    ref_ce = CERefuter(model=None, population_size=28, generations_per_order=4, seed=seed)
    pure_ref = sum(
        1
        for _, sp in ref_specs
        if ref_ce.refute(sp, node_schedule=(4, 6, 8, 12), max_generations=4, deadline=time.perf_counter() + 1.5, hybrid_mcmc=False).refuted
    )
    hybrid_ref = sum(
        1
        for _, sp in ref_specs
        if ref_ce.refute(sp, node_schedule=(4, 6, 8, 12), max_generations=4, deadline=time.perf_counter() + 1.5, hybrid_mcmc=True).refuted
    )

    out = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prover_ablation": {
            "total": len(true_specs),
            "mcts_32_raw": raw_solved,
            "mcts_64_lemmabank": full_solved,
        },
        "refuter_ablation": {
            "total": len(ref_specs),
            "ce_rl_only": pure_ref,
            "hybrid_mcmc_plus_ce_rl": hybrid_ref,
        },
    }
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "ablation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    md = "\n".join(
        [
            "# CROP Controlled Ablation Benchmark",
            "",
            "| Component | Baseline | Upgraded |",
            "| :--- | :--- | :--- |",
            f"| Prover (`benchmark_true`, n={len(true_specs)}) | MCTS-32 raw: **{raw_solved}/{len(true_specs)}** | MCTS-64 + LemmaBank + AM-GM/Nosal: **{full_solved}/{len(true_specs)}** |",
            f"| Refuter (`benchmark_refutable`, n={len(ref_specs)}) | CE-RL only: **{pure_ref}/{len(ref_specs)}** | Hybrid MCMC + CE-RL: **{hybrid_ref}/{len(ref_specs)}** |",
            "",
        ]
    )
    (od / "ablation_results.md").write_text(md, encoding="utf-8")
    return out
