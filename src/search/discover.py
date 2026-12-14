"""Autonomous idle / overnight discovery loop for mining and verifying new theorems."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.generator import sample_random_inequality
from src.dsl.tokenizer import ast_hash, to_latex, to_prefix_tokens
from src.kernel.evaluator import (
    audit_counterexample,
    build_screening_battery,
    evaluate_batch,
)
from src.kernel.lemma_bank import LemmaBank
from src.kernel.tactics import ProofEnv
from src.model.transformer import CROPModelConfig, CROPTransformer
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
        "prefix_tokens": [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs),
        "latex": to_latex(spec),
        "ast_hash": ast_hash(spec),
    }


def run_discovery_loop(
    *,
    minutes: float = 30.0,
    max_candidates: int = 0,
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
    """Continuously sample, verify, and log conjectures across graph classes until time/count budget."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.01, float(minutes)) * 60.0
    disc_dir = Path(discoveries_dir)
    disc_dir.mkdir(parents=True, exist_ok=True)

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
        "open_created": 0,
        "lemmas_promoted": 0,
    }
    cls_list = tuple(graph_classes) or _DEFAULT_DISCOVERY_CLASSES
    stamp = int(time.time())

    while True:
        if max_candidates > 0 and stats["candidates_tested"] >= max_candidates:
            break
        if time.perf_counter() >= deadline and stats["candidates_tested"] > 0:
            break

        cls_name = cls_list[stats["candidates_tested"] % len(cls_list)]
        spec: ConjectureSpec | None = None
        for _ in range(20):
            try:
                cand = sample_random_inequality(rng, max_depth=3, allow_tier2=allow_tier2, graph_class=cls_name)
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

        # 1. Fast canonical battery screen
        screen_res = evaluate_batch(spec, battery, eps=1e-7)
        refuted_fast = False
        for g, r in zip(battery, screen_res, strict=True):
            if r.valid and r.is_counterexample:
                verdict = audit_counterexample(spec, g, eps=1e-9)
                if verdict.verified:
                    _append_jsonl(
                        disc_dir / "disproved.jsonl",
                        {
                            **base,
                            "graph6": verdict.graph6,
                            "margin_50dp": verdict.margin_50dp,
                            "source": "autonomous_discover_screen",
                        },
                    )
                    stats["disproved"] += 1
                    refuted_fast = True
                    if verbose:
                        print(f"[{cid}] DISPROVED (screen) {cls_name}: {base['latex']}")
                    break
        if refuted_fast:
            continue

        # 2. Symbolic proof search via MCTS + LemmaBank
        if spec.relation in {"LEQ", "LT"}:
            proof_res = prover.prove(spec, simulations=simulations)
            if proof_res.proved:
                env = ProofEnv(spec)
                ok = all(env.step(tac).valid for tac in proof_res.tactics) and env.done
                if ok:
                    _append_jsonl(
                        disc_dir / "created_and_proved.jsonl",
                        {**base, "tactics": list(proof_res.tactics), "source": "autonomous_discover"},
                    )
                    stats["proved"] += 1
                    if lemma_bank.promote_if_useful(
                        spec,
                        proof_res.tactics,
                        source_id=cid,
                        persist_path=disc_dir / "lemma_bank.jsonl",
                    ):
                        stats["lemmas_promoted"] += 1
                    if verbose:
                        print(f"[{cid}] PROVED {cls_name}: {base['latex']} ({len(proof_res.tactics)} steps)")
                    continue

        # 3. Cross-Entropy RL counterexample hunt
        ref_res = refuter.refute(spec, node_schedule=(4, 6, 8, 10), max_generations=ce_generations)
        if ref_res.refuted and ref_res.audit_verdict is not None:
            _append_jsonl(
                disc_dir / "disproved.jsonl",
                {
                    **base,
                    "graph6": ref_res.audit_verdict.graph6,
                    "margin_50dp": ref_res.audit_verdict.margin_50dp,
                    "source": "autonomous_discover_cerl",
                },
            )
            stats["disproved"] += 1
            if verbose:
                print(f"[{cid}] DISPROVED (CE-RL) {cls_name}: {base['latex']}")
            continue

        # 4. Extremal witness + open candidate log
        ext_res = ext_opt.optimize(spec, order=6)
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
        stats["open_created"] += 1
        if verbose:
            print(f"[{cid}] OPEN/EXTREMAL {cls_name}: {base['latex']} (best_margin={ext_res.best_margin:.4f})")

    stats["lemma_bank_size"] = len(lemma_bank)
    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    stats["discoveries_dir"] = str(disc_dir)
    return stats
