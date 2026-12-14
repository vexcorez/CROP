"""Autonomous idle / overnight discovery loop for mining, scoring, and logging math discoveries."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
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

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
except ImportError:  # pragma: no cover - optional fallback
    Console = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]

_DEFAULT_DISCOVERY_CLASSES: tuple[str, ...] = (
    "CLASS_CONN",
    "CLASS_TREE",
    "CLASS_BIP",
    "CLASS_CUBIC",
    "CLASS_PLANAR",
    "CLASS_TRIFREE",
)


def _pretty_math_from_latex(tex: str) -> str:
    """Convert LaTeX inequality string into clean readable Unicode for terminal logs."""
    s = tex
    s = s.replace(r"\text{connected}:\;", "connected: ")
    s = s.replace(r"\text{tree}:\;", "tree: ")
    s = s.replace(r"\text{bipartite}:\;", "bipartite: ")
    s = s.replace(r"\text{cubic}:\;", "cubic: ")
    s = s.replace(r"\text{planar}:\;", "planar: ")
    s = s.replace(r"\text{triangle-free}:\;", "triangle-free: ")
    for src, dst in (
        (r"\lambda_1", "λ₁"),
        (r"\lambda_2", "λ₂"),
        (r"\lambda_n", "λₙ"),
        (r"\mu_2", "μ₂"),
        (r"\mu_n", "μₙ"),
        (r"\bar{d}", "d̄"),
        (r"\Delta", "Δ"),
        (r"\delta", "δ"),
        (r"\alpha", "α"),
        (r"\omega", "ω"),
        (r"\chi", "χ"),
        (r"\gamma", "γ"),
        (r"\nu", "ν"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\cdot", "·"),
        (r"\sqrt", "√"),
        (r"\left|", "|"),
        (r"\right|", "|"),
        (r"\min", "min"),
        (r"\max", "max"),
    ):
        s = s.replace(src, dst)
    return " ".join(s.split())


def _fmt_duration(sec: float) -> str:
    total = max(0, int(sec))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins:02d}m {secs:02d}s"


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
        return round(float(np.clip(76.0 + 2.2 * ce_nodes + class_bonus - comp_pen, 15.0, 99.0)), 2)
    if status == "disproved_screen":
        return round(float(np.clip(28.0 - 0.6 * screen_violations - 0.5 * comp_pen, 2.0, 35.0)), 2)
    tightness = max(0.0, 22.0 - 10.0 * abs(best_margin))
    return round(float(np.clip(58.0 + tightness + class_bonus - comp_pen, 15.0, 96.0)), 2)


def render_discovery_markdown(
    records: list[dict[str, Any]],
    stats: dict[str, Any],
    *,
    title: str = "CROP Discovery Log",
    top_n: int = 25,
) -> str:
    """Render a structured Markdown summary of verified discoveries."""
    ranked = sorted(records, key=lambda r: float(r.get("interestingness_score", 0.0)), reverse=True)
    lines: list[str] = [
        f"# {title}",
        "",
        f"Generated: `{datetime.now(UTC).isoformat()}`",
        "",
        "## Run Summary",
        "",
        f"- **Candidates tested**: {stats.get('candidates_tested', len(records))}",
        f"- **Proved theorems**: {stats.get('proved', 0)} (Lemmas promoted: +{stats.get('lemmas_promoted', 0)}, LemmaBank size: {stats.get('lemma_bank_size', 0)})",
        f"- **Disproved conjectures**: {stats.get('disproved', 0)} (Hidden CE-RL counterexamples: {stats.get('disproved_cerl', 0)})",
        f"- **Open / Extremal survivors**: {stats.get('open_created', 0)}",
        f"- **Mode**: `{stats.get('mode', 'mixed')}`",
        "",
        f"## Top {min(top_n, len(ranked))} Noteworthy Discoveries",
        "",
    ]
    if not ranked:
        lines.append("_No discoveries recorded yet._")
        return "\n".join(lines) + "\n"

    for idx, rec in enumerate(ranked[:top_n], 1):
        status = str(rec.get("status", "unknown")).upper()
        score = float(rec.get("interestingness_score", 0.0))
        cls_h = rec.get("graph_class_human", rec.get("graph_class", "connected graphs"))
        tex = str(rec.get("latex", ""))
        lines.append(f"### {idx}. [{status}] Score {score:.1f} — {cls_h}")
        lines.append("")
        lines.append(f"$$ {tex} $$")
        lines.append("")
        if rec.get("proof"):
            pr = rec["proof"]
            promo = " · Promoted to LemmaBank" if pr.get("promoted_to_lemma_bank") else ""
            lines.append(f"- **Proof**: Closed in {pr.get('proved_in_steps', 0)} verified step(s){promo}")
            for step in pr.get("human_steps", []):
                lines.append(f"  - {step}")
        if rec.get("counterexample"):
            ce = rec["counterexample"]
            named = f" ({ce['named_graph']})" if ce.get("named_graph") else ""
            lines.append(
                f"- **Counterexample**: `{ce.get('graph6', '')}`{named} "
                f"({ce.get('num_nodes', '?')} vertices, {ce.get('num_edges', '?')} edges, "
                f"method: `{ce.get('discovery_method', 'screen')}`)"
            )
            if ce.get("margin_50dp"):
                lines.append(f"- **50-digit violation margin**: `{ce['margin_50dp']}`")
        if rec.get("extremal"):
            ex = rec["extremal"]
            lines.append(
                f"- **Extremal sharpness**: best gap `{ex.get('best_margin')}` "
                f"(witness `{ex.get('sharpest_witness_graph6', '')}`, n={ex.get('sharpest_witness_nodes', '?')})"
            )
            if ex.get("saliency_drivers"):
                lines.append(f"- **Key spectral/structural drivers**: {', '.join(ex['saliency_drivers'])}")
        if rec.get("pipeline_trace"):
            lines.append("- **Verification trace**: " + " → ".join(rec["pipeline_trace"]))
        lines.append("")
    return "\n".join(lines) + "\n"


def _write_report(
    disc_dir: Path,
    master_records: list[dict[str, Any]],
    stats: dict[str, Any],
    device: torch.device,
) -> Path:
    report_path = disc_dir / "discovery_report.json"
    md_path = disc_dir / "discovery_report.md"
    ranked = sorted(master_records, key=lambda r: float(r.get("interestingness_score", 0.0)), reverse=True)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": str(device),
        "run_summary": stats,
        "master_log_path": str(disc_dir / "discoveries_master_log.jsonl"),
        "markdown_report_path": str(md_path),
        "top_noteworthy_discoveries": ranked[:50],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_discovery_markdown(master_records, stats), encoding="utf-8")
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
    stop_event: threading.Event | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    use_loaded_model: CROPTransformer | None = None,
) -> dict[str, Any]:
    """Continuously propose, screen, prove/refute, score, and log verified discoveries."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.01, float(minutes)) * 60.0
    disc_dir = Path(discoveries_dir)
    disc_dir.mkdir(parents=True, exist_ok=True)
    master_log_path = disc_dir / "discoveries_master_log.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    math_model = (
        use_loaded_model
        if use_loaded_model is not None
        else _load_optional_math_model(weights_path, model_config_path, device)
    )
    lemma_bank = LemmaBank()
    lemma_bank.load_discoveries_dir(disc_dir)
    seen = _load_seen_hashes(disc_dir)

    rng = np.random.default_rng(seed)
    battery = build_screening_battery(seed=seed, target_size=64)
    effective_sims = min(simulations, 32) if device.type == "cpu" else simulations
    effective_ce_gens = min(ce_generations, 4) if device.type == "cpu" else ce_generations
    prover = MCTSProver(model=math_model, device=device, timeout_sec=2.5, seed=seed, lemma_bank=lemma_bank)
    refuter = CERefuter(
        model=math_model,
        device=device,
        population_size=32,
        generations_per_order=effective_ce_gens,
        seed=seed,
    )
    ext_opt = ExtremalOptimizer(top_k=3, generations=2, population_size=20, seed=seed)

    stats: dict[str, Any] = {
        "candidates_tested": 0,
        "proved": 0,
        "disproved": 0,
        "disproved_cerl": 0,
        "open_created": 0,
        "lemmas_promoted": 0,
        "lemma_bank_size": len(lemma_bank),
        "mode": mode,
    }
    master_records: list[dict[str, Any]] = []
    cls_list = tuple(graph_classes) or _DEFAULT_DISCOVERY_CLASSES
    stamp = int(time.time())

    console = Console() if (verbose and Console is not None) else None
    if console is not None and Panel is not None:
        brain_txt = "20M Math Brain + Kernel" if math_model is not None else "Exact Symbolic Kernel"
        console.print(
            Panel.fit(
                f"[bold white]CROP Autonomous Discovery[/bold white]\n"
                f"Mode: [cyan]{mode}[/cyan]  |  Budget: [cyan]{minutes:g} min[/cyan]  |  "
                f"Engine: [green]{brain_txt}[/green] ({device})\n"
                f"LemmaBank: [yellow]{len(lemma_bank)}[/yellow] verified lemmas  |  "
                f"Known hashes: [dim]{len(seen)}[/dim]",
                border_style="bright_black",
            )
        )

    def _emit(ev: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(ev)

    def _should_stop() -> bool:
        return bool(stop_event is not None and stop_event.is_set())

    try:
        while True:
            if _should_stop():
                break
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
            pretty_stmt = _pretty_math_from_latex(base["latex"])
            elapsed_now = time.perf_counter() - t0
            rate = (stats["candidates_tested"] / max(elapsed_now / 60.0, 1e-3))

            _emit(
                {
                    "stage": "thinking",
                    "stage_tag": "screen",
                    "thought": f"Screening {base['graph_class_human']} candidate #{stats['candidates_tested']} on 64 graphs...",
                    "latex": base["latex"],
                    "stats": dict(stats),
                }
            )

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
                    stats["lemma_bank_size"] = len(lemma_bank)
                    _emit({"stage": "discovered", "record": master_row, "stats": dict(stats)})
                    if console is not None:
                        console.print(
                            f"[dim]#{stats['candidates_tested']:04d} | {_fmt_duration(elapsed_now)} | {rate:.1f}/m[/dim] "
                            f"[red]DISPROVED (screen)[/red] [dim]score={score:>5.1f}[/dim]  {pretty_stmt}  "
                            f"[dim]({verdict.graph6}, n={g0.number_of_nodes()})[/dim]"
                        )
                    elif verbose:
                        print(f"[{cid}] DISPROVED (screen, score={score}) {cls_name}: {base['latex']}")
                    if cooldown_ms > 0:
                        time.sleep(cooldown_ms / 1000.0)
                    continue

            trace.append("Passed 64-graph canonical battery (0/64 violations)")
            if _should_stop() or time.perf_counter() >= deadline:
                break

            # 2. Symbolic proof search via PUCT MCTS + LemmaBank
            if spec.relation in {"LEQ", "LT"}:
                _emit(
                    {
                        "stage": "thinking",
                        "stage_tag": "prove",
                        "thought": f"Passed 64-graph screen! Searching symbolic proof via MCTS ({effective_sims} sims)...",
                        "latex": base["latex"],
                        "stats": dict(stats),
                    }
                )
                rem_budget = max(0.25, min(2.5, deadline - time.perf_counter()))
                proof_res = prover.prove(
                    spec,
                    simulations=effective_sims,
                    timeout_sec=rem_budget,
                    stop_event=stop_event,
                )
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
                        stats["lemma_bank_size"] = len(lemma_bank)
                        _emit({"stage": "discovered", "record": master_row, "stats": dict(stats)})
                        if console is not None:
                            promo_tag = " [yellow]+LEMMA[/yellow]" if promoted else ""
                            console.print(
                                f"[dim]#{stats['candidates_tested']:04d} | {_fmt_duration(elapsed_now)} | {rate:.1f}/m[/dim] "
                                f"[green bold]PROVED ({len(proof_res.tactics)} steps)[/green bold]{promo_tag} "
                                f"[cyan]score={score:>5.1f}[/cyan]  {pretty_stmt}"
                            )
                        elif verbose:
                            print(f"[{cid}] PROVED (score={score}, {len(proof_res.tactics)} steps) {cls_name}: {base['latex']}")
                        if cooldown_ms > 0:
                            time.sleep(cooldown_ms / 1000.0)
                        continue

            if _should_stop() or time.perf_counter() >= deadline:
                break
            trace.append("MCTS did not close proof; launching CE-RL counterexample evolution (n=4..10)")
            _emit(
                {
                    "stage": "thinking",
                    "stage_tag": "refute",
                    "thought": "Unclosed in MCTS — evolving counterexamples via CE-RL (4 to 10 vertices)...",
                    "latex": base["latex"],
                    "stats": dict(stats),
                }
            )

            # 3. Cross-Entropy RL counterexample hunt
            ce_deadline = min(deadline, time.perf_counter() + 3.5)
            ref_res = refuter.refute(
                spec,
                node_schedule=(4, 6, 8, 10),
                max_generations=effective_ce_gens,
                deadline=ce_deadline,
                stop_event=stop_event,
            )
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
                stats["lemma_bank_size"] = len(lemma_bank)
                _emit({"stage": "discovered", "record": master_row, "stats": dict(stats)})
                if console is not None:
                    console.print(
                        f"[dim]#{stats['candidates_tested']:04d} | {_fmt_duration(elapsed_now)} | {rate:.1f}/m[/dim] "
                        f"[magenta bold]HIDDEN CE (n={n_ce})[/magenta bold] [cyan]score={score:>5.1f}[/cyan]  "
                        f"{pretty_stmt}  [dim]({ref_res.audit_verdict.graph6})[/dim]"
                    )
                elif verbose:
                    print(f"[{cid}] DISPROVED (CE-RL n={n_ce}, score={score}) {cls_name}: {base['latex']}")
                if cooldown_ms > 0:
                    time.sleep(cooldown_ms / 1000.0)
                continue

            if _should_stop() or time.perf_counter() >= deadline:
                break

            # 4. Extremal witness + open candidate log
            _emit(
                {
                    "stage": "thinking",
                    "stage_tag": "extremal",
                    "thought": "Survived CE-RL — running extremal sharpness & spectral saliency probe...",
                    "latex": base["latex"],
                    "stats": dict(stats),
                }
            )
            ext_res = ext_opt.optimize(spec, order=6)
            top0 = ext_res.top_graphs[0] if ext_res.top_graphs else {}
            saliency_human = [_HUMAN_INV_NAME.get(k, k) for k, _ in ext_res.saliency_ranking[:3]]
            score = _score_discovery(
                status="unbroken_extremal",
                complexity=base["ast_complexity"],
                graph_class=spec.graph_class,
                best_margin=ext_res.best_margin,
            )
            trace.append(f"Survived CE-RL search; extremal probe best margin = {ext_res.best_margin:.4f}")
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
            stats["lemma_bank_size"] = len(lemma_bank)
            _emit({"stage": "discovered", "record": master_row, "stats": dict(stats)})
            if console is not None:
                console.print(
                    f"[dim]#{stats['candidates_tested']:04d} | {_fmt_duration(elapsed_now)} | {rate:.1f}/m[/dim] "
                    f"[yellow]OPEN/EXTREMAL[/yellow] [cyan]score={score:>5.1f}[/cyan]  {pretty_stmt}  "
                    f"[dim](gap={ext_res.best_margin:.4f})[/dim]"
                )
            elif verbose:
                print(
                    f"[{cid}] OPEN/EXTREMAL (score={score}, margin={ext_res.best_margin:.4f}) "
                    f"{cls_name}: {base['latex']}"
                )

            if len(master_records) % 10 == 0:
                _write_report(disc_dir, master_records, stats, device)
                if console is not None:
                    rem_sec = max(0.0, deadline - time.perf_counter())
                    top_sc = max((float(r.get("interestingness_score", 0.0)) for r in master_records), default=0.0)
                    console.rule(
                        f"[dim]Checkpoint · {_fmt_duration(elapsed_now)} elapsed · {_fmt_duration(rem_sec)} left · "
                        f"{rate:.1f}/m · P:{stats['proved']} D:{stats['disproved']} (CE:{stats['disproved_cerl']}) "
                        f"O:{stats['open_created']} · Top:{top_sc:.1f} · Bank:{len(lemma_bank)}[/dim]",
                        style="bright_black",
                    )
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
    stats["report_md_path"] = str(disc_dir / "discovery_report.md")

    if console is not None and Table is not None and master_records:
        top10 = sorted(master_records, key=lambda r: float(r.get("interestingness_score", 0.0)), reverse=True)[:10]
        tbl = Table(title=f"Top Noteworthy Discoveries ({_fmt_duration(stats['elapsed_sec'])})", border_style="bright_black")
        tbl.add_column("#", justify="right", style="dim")
        tbl.add_column("Score", justify="right", style="cyan")
        tbl.add_column("Outcome", style="bold")
        tbl.add_column("Class", style="dim")
        tbl.add_column("Mathematical Statement")
        for idx, rec in enumerate(top10, 1):
            st_lbl = {
                "proved": "[green]PROVED[/green]",
                "disproved_cerl": "[magenta]HIDDEN CE[/magenta]",
                "unbroken_extremal": "[yellow]OPEN[/yellow]",
                "disproved_screen": "[red]DISPROVED[/red]",
            }.get(rec["status"], rec["status"])
            tbl.add_row(
                str(idx),
                f"{rec['interestingness_score']:.1f}",
                st_lbl,
                rec.get("graph_class_human", rec["graph_class"]),
                _pretty_math_from_latex(rec["latex"]),
            )
        console.print()
        console.print(tbl)
        console.print(
            f"[dim]Master Log: {master_log_path}  |  Report: {report_path}  |  Summary: {stats['report_md_path']}[/dim]"
        )

    return stats
