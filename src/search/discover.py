"""Autonomous idle / overnight discovery loop for mining, scoring, and logging math discoveries."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audit.hog_check import identify_named_graph
from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.generator import (
    ast_complexity,
    is_clean_conjecture,
    sample_clean_inequality,
    sample_random_inequality,
)
from src.dsl.tokenizer import ast_hash, to_latex, to_prefix_tokens
from src.kernel.evaluator import (
    audit_counterexample,
    build_screening_battery,
    evaluate_batch,
)
from src.kernel.lemma_bank import LemmaBank
from src.kernel.tactics import ProofEnv
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.narrator.translator import (
    _HUMAN_CLASS_NAME,
    _HUMAN_INV_NAME,
    _HUMAN_TACTIC_NAME,
)
from src.search.ce_refuter import CERefuter
from src.search.extremal_opt import ExtremalOptimizer
from src.search.mcts_prover import MCTSProver
from src.utils.telemetry import strip_compiled_prefix

_DEFAULT_DISCOVERY_CLASSES: tuple[str, ...] = (
    "CLASS_CONN",
    "CLASS_TREE",
    "CLASS_BIP",
    "CLASS_CUBIC",
    "CLASS_PLANAR",
    "CLASS_TRIFREE",
)


def _load_seen_hashes(discoveries_dir: Path) -> set[str]:
    seen: set[str] = set()
    for fname in (
        "proved.jsonl",
        "created_and_proved.jsonl",
        "disproved.jsonl",
        "extremal.jsonl",
        "open_created.jsonl",
        "discoveries_master_log.jsonl",
    ):
        fpath = discoveries_dir / fname
        if not fpath.is_file():
            continue
        for line in fpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("ast_hash"):
                    seen.add(str(rec["ast_hash"]))
            except json.JSONDecodeError:
                continue
    return seen


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _load_optional_math_model(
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
    emb = state.get("tok_emb.weight")
    if emb is not None and tuple(emb.shape) != (89, 384):
        raise ValueError(f"Expected 20M Math Brain weights (89, 384), got {tuple(emb.shape)} from {p}")
    cfg = CROPModelConfig.from_yaml(model_config_path)
    model = CROPTransformer(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def _base_record(spec: ConjectureSpec, cid: str) -> dict[str, Any]:
    return {
        "id": cid,
        "graph_class": spec.graph_class,
        "graph_class_human": _HUMAN_CLASS_NAME.get(spec.graph_class, spec.graph_class),
        "prefix_tokens": [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs),
        "latex": to_latex(spec),
        "ast_hash": ast_hash(spec),
        "ast_complexity": ast_complexity(spec),
    }


def _human_proof_trace(spec: ConjectureSpec, tactics: list[str]) -> list[str]:
    env = ProofEnv(spec)
    out: list[str] = []
    for i, tac in enumerate(tactics, start=1):
        res = env.step(tac)
        desc = (
            res.message
            if tac in {"TAC_TRANSITIVE_UB", "TAC_TRANSITIVE_LB", "TAC_EDGE_COMPLETE"} and res.message
            else _HUMAN_TACTIC_NAME.get(tac, tac)
        )
        out.append(f"Step {i}: {desc} -> remaining gap: {res.goal} >= 0")
    return out


def _score_discovery(
    *,
    status: str,
    complexity: int,
    graph_class: str,
    proof_steps: int = 0,
    screen_violations: int = 0,
    ce_nodes: int = 0,
    best_margin: float = -10.0,
) -> float:
    """Rank discoveries by mathematical interestingness (0..100) for AI/mathematician review."""
    class_bonus = 8.0 if graph_class != "CLASS_CONN" else 0.0
    comp_pen = max(0.0, (complexity - 5) * 1.5)
    if status == "proved":
        base = 65.0 + 7.5 * proof_steps if proof_steps >= 2 else 36.0
        return round(float(np.clip(base + class_bonus - comp_pen, 5.0, 99.0)), 2)
    if status == "disproved_cerl":
        # Passed 64-graph battery and was only broken by deeper evolution -> high-value counterexample
        return round(float(np.clip(76.0 + 2.2 * ce_nodes + class_bonus - comp_pen, 15.0, 99.0)), 2)
    if status == "disproved_screen":
        return round(float(np.clip(28.0 - 0.6 * screen_violations - 0.5 * comp_pen, 2.0, 35.0)), 2)
    # unbroken_extremal
    tightness = max(0.0, 22.0 - 10.0 * abs(best_margin))
    return round(float(np.clip(58.0 + tightness + class_bonus - comp_pen, 15.0, 96.0)), 2)


def _write_report(
    disc_dir: Path,
    master_records: list[dict[str, Any]],
    stats: dict[str, Any],
    device: torch.device,
) -> Path:
    report_path = disc_dir / "discovery_report.json"
    ranked = sorted(master_records, key=lambda r: float(r.get("interestingness_score", 0.0)), reverse=True)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": str(device),
        "run_summary": stats,
        "master_log_path": str(disc_dir / "discoveries_master_log.jsonl"),
        "top_noteworthy_discoveries": ranked[:50],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


def run_discovery_loop(
    *,
    minutes: float = 30.0,
    max_candidates: int = 0,
    mode: str = "mixed",
    cooldown_ms: int = 15,
    graph_classes: tuple[str, ...] = _DEFAULT_DISCOVERY_CLASSES,
    discoveries_dir: str | Path = "data/discoveries",
    weights_path: str | Path | None = None,
    model_config_path: str | Path = "configs/model_20m.yaml",
    simulations: int = 48,
    ce_generations: int = 6,
    allow_tier2: bool = False,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Continuously propose, screen, prove/refute, score, and log discoveries into a master AI-ready dossier."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.01, float(minutes)) * 60.0
    disc_dir = Path(discoveries_dir)
    disc_dir.mkdir(parents=True, exist_ok=True)
    master_log_path = disc_dir / "discoveries_master_log.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    math_model = _load_optional_math_model(weights_path, model_config_path, device)
    lemma_bank = LemmaBank()
    lemma_bank.load_discoveries_dir(disc_dir)
    seen = _load_seen_hashes(disc_dir)

    rng = np.random.default_rng(seed)
    battery = build_screening_battery(seed=seed, target_size=64)
    prover = MCTSProver(model=math_model, device=device, seed=seed, lemma_bank=lemma_bank)
    refuter = CERefuter(
        model=math_model,
        device=device,
        population_size=48,
        generations_per_order=ce_generations,
        seed=seed,
    )
    ext_opt = ExtremalOptimizer(top_k=3, generations=2, population_size=24, seed=seed)

    stats: dict[str, Any] = {
        "candidates_tested": 0,
        "proved": 0,
        "disproved": 0,
        "disproved_cerl": 0,
        "open_created": 0,
        "lemmas_promoted": 0,
        "mode": mode,
    }
    master_records: list[dict[str, Any]] = []
    cls_list = tuple(graph_classes) or _DEFAULT_DISCOVERY_CLASSES
    stamp = int(time.time())

    try:
        while True:
            if max_candidates > 0 and stats["candidates_tested"] >= max_candidates:
                break
            if time.perf_counter() >= deadline and stats["candidates_tested"] > 0:
                break

            cls_name = cls_list[stats["candidates_tested"] % len(cls_list)]
            tier_choice = (
                "clean"
                if mode == "clean"
                else ("frontier" if mode == "frontier" else ("clean" if rng.random() < 0.7 else "frontier"))
            )
            spec: ConjectureSpec | None = None
            for _ in range(25):
                try:
                    if mode == "raw":
                        cand = sample_random_inequality(rng, max_depth=3, allow_tier2=allow_tier2, graph_class=cls_name)
                    else:
                        cand = sample_clean_inequality(
                            rng, tier=tier_choice, allow_tier2=allow_tier2, graph_class=cls_name
                        )
                        if not is_clean_conjecture(cand, max_complexity=13):
                            continue
                    h = ast_hash(cand)
                    if h not in seen:
                        seen.add(h)
                        spec = cand
                        break
                except DSLParseError:
                    continue
            if spec is None:
                break

            stats["candidates_tested"] += 1
            cid = f"disc_{stamp}_{stats['candidates_tested']:04d}"
            base = _base_record(spec, cid)
            trace: list[str] = [
                f"Proposed {tier_choice} conjecture (AST complexity={base['ast_complexity']}) for {base['graph_class_human']}",
                "Passed simplicity & uniqueness gate",
            ]

            # 1. Fast canonical 64-graph battery screen
            screen_res = evaluate_batch(spec, battery, eps=1e-7)
            violations = [
                (g, r) for g, r in zip(battery, screen_res, strict=True) if r.valid and r.is_counterexample
            ]
            if violations:
                g0, _r0 = min(violations, key=lambda pair: pair[0].number_of_nodes())
                verdict = audit_counterexample(spec, g0, eps=1e-9)
                if verdict.verified:
                    named = identify_named_graph(g0)
                    score = _score_discovery(
                        status="disproved_screen",
                        complexity=base["ast_complexity"],
                        graph_class=spec.graph_class,
                        screen_violations=len(violations),
                    )
                    trace.append(
                        f"Refuted on 64-graph battery ({len(violations)}/64 violations; smallest={verdict.graph6}, n={g0.number_of_nodes()})"
                    )
                    trace.append("Re-verified counterexample at 50-digit mpmath precision")
                    _append_jsonl(
                        disc_dir / "disproved.jsonl",
                        {
                            **base,
                            "graph6": verdict.graph6,
                            "margin_50dp": verdict.margin_50dp,
                            "source": "autonomous_discover_screen",
                        },
                    )
                    master_row = {
                        **base,
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "status": "disproved_screen",
                        "tier": tier_choice,
                        "interestingness_score": score,
                        "pipeline_trace": trace,
                        "counterexample": {
                            "graph6": verdict.graph6,
                            "num_nodes": g0.number_of_nodes(),
                            "num_edges": g0.number_of_edges(),
                            "named_graph": named.name if named else None,
                            "margin_50dp": verdict.margin_50dp,
                            "screen_violations": len(violations),
                            "discovery_method": "canonical_64_screen",
                        },
                    }
                    _append_jsonl(master_log_path, master_row)
                    master_records.append(master_row)
                    stats["disproved"] += 1
                    if verbose:
                        print(f"[{cid}] DISPROVED (screen, score={score}) {cls_name}: {base['latex']}")
                    if cooldown_ms > 0:
                        time.sleep(cooldown_ms / 1000.0)
                    continue

            trace.append("Passed 64-graph canonical battery (0/64 violations)")

            # 2. Symbolic proof search via PUCT MCTS + LemmaBank
            if spec.relation in {"LEQ", "LT"}:
                proof_res = prover.prove(spec, simulations=simulations)
                if proof_res.proved:
                    env = ProofEnv(spec)
                    ok = all(env.step(tac).valid for tac in proof_res.tactics) and env.done
                    if ok:
                        promoted = lemma_bank.promote_if_useful(
                            spec,
                            proof_res.tactics,
                            source_id=cid,
                            persist_path=disc_dir / "lemma_bank.jsonl",
                        )
                        if promoted:
                            stats["lemmas_promoted"] += 1
                        human_steps = _human_proof_trace(spec, proof_res.tactics)
                        score = _score_discovery(
                            status="proved",
                            complexity=base["ast_complexity"],
                            graph_class=spec.graph_class,
                            proof_steps=len(proof_res.tactics),
                        )
                        trace.append(f"Closed symbolic proof via MCTS in {len(proof_res.tactics)} verified step(s)")
                        if promoted:
                            trace.append("Promoted non-trivial theorem into LemmaBank for future proofs")
                        _append_jsonl(
                            disc_dir / "created_and_proved.jsonl",
                            {**base, "tactics": list(proof_res.tactics), "source": "autonomous_discover"},
                        )
                        master_row = {
                            **base,
                            "timestamp_utc": datetime.now(UTC).isoformat(),
                            "status": "proved",
                            "tier": tier_choice,
                            "interestingness_score": score,
                            "pipeline_trace": trace,
                            "proof": {
                                "proved_in_steps": len(proof_res.tactics),
                                "tactics": list(proof_res.tactics),
                                "human_steps": human_steps,
                                "promoted_to_lemma_bank": promoted,
                            },
                        }
                        _append_jsonl(master_log_path, master_row)
                        master_records.append(master_row)
                        stats["proved"] += 1
                        if verbose:
                            print(f"[{cid}] PROVED (score={score}, {len(proof_res.tactics)} steps) {cls_name}: {base['latex']}")
                        if cooldown_ms > 0:
                            time.sleep(cooldown_ms / 1000.0)
                        continue

            trace.append("MCTS did not close proof; launching CE-RL counterexample evolution (n=4..10)")

            # 3. Cross-Entropy RL counterexample hunt
            ref_res = refuter.refute(spec, node_schedule=(4, 6, 8, 10), max_generations=ce_generations)
            if ref_res.refuted and ref_res.audit_verdict is not None and ref_res.graph is not None:
                named = identify_named_graph(ref_res.graph)
                n_ce = ref_res.graph.number_of_nodes()
                score = _score_discovery(
                    status="disproved_cerl",
                    complexity=base["ast_complexity"],
                    graph_class=spec.graph_class,
                    ce_nodes=n_ce,
                )
                trace.append(
                    f"CE-RL evolved {n_ce}-vertex counterexample ({ref_res.audit_verdict.graph6}) in {ref_res.generations_used} gen(s)"
                )
                trace.append("Verified counterexample violation at 50-digit mpmath precision")
                _append_jsonl(
                    disc_dir / "disproved.jsonl",
                    {
                        **base,
                        "graph6": ref_res.audit_verdict.graph6,
                        "margin_50dp": ref_res.audit_verdict.margin_50dp,
                        "source": "autonomous_discover_cerl",
                    },
                )
                master_row = {
                    **base,
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "status": "disproved_cerl",
                    "tier": tier_choice,
                    "interestingness_score": score,
                    "pipeline_trace": trace,
                    "counterexample": {
                        "graph6": ref_res.audit_verdict.graph6,
                        "num_nodes": n_ce,
                        "num_edges": ref_res.graph.number_of_edges(),
                        "named_graph": named.name if named else None,
                        "margin_50dp": ref_res.audit_verdict.margin_50dp,
                        "generations_used": ref_res.generations_used,
                        "discovery_method": "ce_rl_evolution",
                    },
                }
                _append_jsonl(master_log_path, master_row)
                master_records.append(master_row)
                stats["disproved"] += 1
                stats["disproved_cerl"] += 1
                if verbose:
                    print(f"[{cid}] DISPROVED (CE-RL n={n_ce}, score={score}) {cls_name}: {base['latex']}")
                if cooldown_ms > 0:
                    time.sleep(cooldown_ms / 1000.0)
                continue

            # 4. Extremal witness + open candidate log
            ext_res = ext_opt.optimize(spec, order=6)
            top0 = ext_res.top_graphs[0] if ext_res.top_graphs else {}
            saliency_human = [_HUMAN_INV_NAME.get(k, k) for k, _ in ext_res.saliency_ranking[:3]]
            score = _score_discovery(
                status="unbroken_extremal",
                complexity=base["ast_complexity"],
                graph_class=spec.graph_class,
                best_margin=ext_res.best_margin,
            )
            trace.append(
                f"Survived CE-RL search; extremal probe best margin = {ext_res.best_margin:.4f}"
            )
            _append_jsonl(
                disc_dir / "extremal.jsonl",
                {
                    **base,
                    "best_margin": ext_res.best_margin,
                    "top_graphs": ext_res.top_graphs,
                    "source": "autonomous_discover",
                },
            )
            _append_jsonl(disc_dir / "open_created.jsonl", {**base, "source": "autonomous_discover"})
            master_row = {
                **base,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "status": "unbroken_extremal",
                "tier": tier_choice,
                "interestingness_score": score,
                "pipeline_trace": trace,
                "extremal": {
                    "best_margin": round(float(ext_res.best_margin), 6),
                    "sharpest_witness_graph6": top0.get("graph6"),
                    "sharpest_witness_nodes": top0.get("num_nodes"),
                    "saliency_drivers": saliency_human,
                },
            }
            _append_jsonl(master_log_path, master_row)
            master_records.append(master_row)
            stats["open_created"] += 1
            if verbose:
                print(
                    f"[{cid}] OPEN/EXTREMAL (score={score}, margin={ext_res.best_margin:.4f}) "
                    f"{cls_name}: {base['latex']}"
                )

            if len(master_records) % 10 == 0:
                _write_report(disc_dir, master_records, stats, device)
            if cooldown_ms > 0:
                time.sleep(cooldown_ms / 1000.0)
    except KeyboardInterrupt:
        if verbose:
            print("\nInterrupted cleanly — saving discovery_report.json...")

    stats["lemma_bank_size"] = len(lemma_bank)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["discoveries_dir"] = str(disc_dir)
    report_path = _write_report(disc_dir, master_records, stats, device)
    stats["master_log_path"] = str(master_log_path)
    stats["report_path"] = str(report_path)
    return stats
