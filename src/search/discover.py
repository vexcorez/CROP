"""Autonomous idle / overnight discovery loop for mining, scoring, and logging math discoveries."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audit.hog_check import identify_named_graph
from src.dsl.ast_nodes import ConjectureSpec, DSLParseError, ExprNode
from src.dsl.generator import (
    ast_complexity,
    is_clean_conjecture,
    sample_clean_inequality,
    sample_random_inequality,
    uses_tier2,
)
from src.dsl.tokenizer import (
    ast_hash,
    canonicalize,
    encode_conjecture,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
)
from src.kernel.evaluator import (
    audit_counterexample,
    build_asymptotic_parametric_battery,
    build_deep_extremal_battery,
    build_screening_battery,
    evaluate_batch,
    load_adversarial_battery,
    save_adversarial_graph,
)
from src.kernel.invariants_fast import compute_tier1
from src.kernel.lemma_bank import LemmaBank
from src.kernel.literature import LiteratureIndex
from src.kernel.predicates import check_predicate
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
    ce_margin: float | None = None,
    best_margin: float = -10.0,
    sharpness_gap: float | None = None,
    touch_count: int = 0,
    nontrivial_touches: int = 0,
    survived_deep: bool = False,
    novelty_tag: str | None = None,
) -> float:
    """Rank discoveries by mathematical interestingness (0..99.9) without saturating on trivialities."""
    class_bonus = 5.0 if graph_class != "CLASS_CONN" else 0.0
    comp_pen = max(0.0, (complexity - 4) * 1.8)
    if status == "proved":
        if proof_steps < 2:
            return round(float(np.clip(32.0 + class_bonus - comp_pen, 5.0, 38.0)), 2)
        tight_bonus = 16.0 * math.exp(-1.5 * abs(sharpness_gap if sharpness_gap is not None else 5.0))
        step_bonus = min(18.0, 5.0 * proof_steps)
        sc = float(np.clip(56.0 + step_bonus + tight_bonus + class_bonus - comp_pen, 20.0, 97.5))
        if novelty_tag in {"KNOWN", "IMPLIED"}:
            sc = min(sc, 55.0)
        return round(sc, 2)
    if status == "disproved_cerl":
        near_miss_bonus = 26.0 * math.exp(-3.5 * max(0.0, ce_margin)) if ce_margin is not None else 4.0
        size_bonus = min(14.0, 1.5 * max(0, ce_nodes - 4))
        return round(float(np.clip(50.0 + near_miss_bonus + size_bonus + class_bonus - comp_pen, 20.0, 97.5)), 2)
    if status == "disproved_screen":
        return round(float(np.clip(24.0 - 0.5 * screen_violations - 0.5 * comp_pen, 2.0, 28.0)), 2)
    sharp_bonus = 42.0 * math.exp(-2.2 * abs(best_margin))
    if nontrivial_touches <= 0:
        sharp_bonus *= 0.6
        touch_bonus = min(2.0, 1.0 * touch_count)
    else:
        touch_bonus = min(10.0, 3.0 * nontrivial_touches)
    deep_bonus = 8.0 if survived_deep else 0.0
    sc = float(np.clip(34.0 + sharp_bonus + touch_bonus + deep_bonus + class_bonus - comp_pen, 15.0, 99.9))
    if novelty_tag in {"KNOWN", "IMPLIED"}:
        sc = min(sc, 55.0)
    return round(sc, 2)


_DALMATIAN_SCALES: tuple[tuple[str, float], ...] = (
    ("C_QUARTER", 0.25),
    ("C_THIRD", 1.0 / 3.0),
    ("C_HALF", 0.5),
    ("C_TWOTHIRDS", 2.0 / 3.0),
    ("C_1", 1.0),
    ("C_THREEHALVES", 1.5),
    ("C_2", 2.0),
    ("C_3", 3.0),
)
_DALMATIAN_OFFSETS: tuple[tuple[str, str, float], ...] = (
    ("", "", 0.0),
    ("ADD", "C_HALF", 0.5),
    ("ADD", "C_1", 1.0),
    ("ADD", "C_THREEHALVES", 1.5),
    ("ADD", "C_2", 2.0),
    ("SUB", "C_HALF", -0.5),
    ("SUB", "C_1", -1.0),
    ("SUB", "C_2", -2.0),
)
_DALMATIAN_TARGETS: tuple[str, ...] = (
    "LAM_1",
    "ENERGY",
    "MU_2",
    "MU_N",
    "SPEC_GAP",
    "RANDIC",
    "HARMONIC",
    "DIAM",
    "RAD",
    "MATCHING",
    "ZAGREB_1",
    "WIENER",
    "M",
)
_DALMATIAN_SOURCES: tuple[str, ...] = (
    "N",
    "M",
    "D_MAX",
    "D_MIN",
    "D_AVG",
    "LAM_1",
    "MU_2",
    "MU_N",
    "ENERGY",
    "RANDIC",
    "HARMONIC",
    "DIAM",
    "RAD",
    "MATCHING",
)


class _DalmatianProposer:
    """Data-driven extremal bound fitter with Dalmatian non-dominance filtering."""

    def __init__(self, graphs: list[Any], graph_classes: tuple[str, ...]) -> None:
        self._invs: list[dict[str, float]] = []
        self._class_indices: dict[str, list[int]] = {cls: [] for cls in graph_classes}
        self._accepted_bounds: dict[tuple[str, str], list[np.ndarray]] = {}
        for g in graphs[:96]:
            self.add_graph(g, graph_classes)

    def add_graph(self, g: Any, graph_classes: tuple[str, ...]) -> None:
        if len(self._invs) >= 192:
            return
        try:
            inv = compute_tier1(g)
        except ValueError:
            return
        idx = len(self._invs)
        self._invs.append(inv)
        for cls in graph_classes:
            if check_predicate(g, cls):
                self._class_indices.setdefault(cls, []).append(idx)
                stale_keys = [k for k in self._accepted_bounds if k[0] == cls]
                for k in stale_keys:
                    del self._accepted_bounds[k]

    @staticmethod
    def _class_degen(graph_class: str) -> set[str]:
        if graph_class == "CLASS_CUBIC":
            return {"D_MIN", "D_AVG", "D_MAX", "LAM_1"}
        if graph_class == "CLASS_TREE":
            return {"D_MIN"}
        return set()

    def _is_dominated(self, graph_class: str, target_tok: str, rhs_vals: np.ndarray) -> bool:
        n = len(rhs_vals)
        for prev in self._accepted_bounds.get((graph_class, target_tok), []):
            if len(prev) == n and bool(np.all(prev <= rhs_vals + 1e-7)):
                return True
        return False

    def _register_bound(self, graph_class: str, target_tok: str, rhs_vals: np.ndarray) -> None:
        arr = self._accepted_bounds.setdefault((graph_class, target_tok), [])
        arr.append(rhs_vals)
        if len(arr) > 48:
            del arr[0]

    def propose(
        self,
        rng: np.random.Generator,
        graph_class: str,
        seen: set[str],
    ) -> ConjectureSpec | None:
        idxs = self._class_indices.get(graph_class, [])
        if len(idxs) < 5:
            return None
        degen = self._class_degen(graph_class)
        targets = [t for t in _DALMATIAN_TARGETS if t not in degen]
        sources = [s for s in _DALMATIAN_SOURCES if s not in degen]
        if not targets or not sources:
            return None

        order_targets = list(targets)
        rng.shuffle(order_targets)
        for y_tok in order_targets[:4]:
            y_vec = np.array([self._invs[i][y_tok] for i in idxs], dtype=np.float64)
            order_sources = [s for s in sources if s != y_tok]
            rng.shuffle(order_sources)

            # 1) Scaled + shifted single-invariant sharp bounds: y <= c * x + b
            for x_tok in order_sources[:6]:
                x_vec = np.array([self._invs[i][x_tok] for i in idxs], dtype=np.float64)
                scales = list(_DALMATIAN_SCALES)
                rng.shuffle(scales)
                for c_tok, c_val in scales:
                    scaled = c_val * x_vec
                    for off_op, off_tok, off_val in _DALMATIAN_OFFSETS:
                        rhs_vec = scaled + off_val
                        max_diff = float(np.max(y_vec - rhs_vec))
                        if not (-0.15 <= max_diff <= 0.0):
                            continue
                        if self._is_dominated(graph_class, y_tok, rhs_vec):
                            continue
                        core = (
                            ExprNode(x_tok)
                            if c_tok == "C_1"
                            else ExprNode("MUL", (ExprNode(c_tok), ExprNode(x_tok)))
                        )
                        rhs_node = core if not off_op else ExprNode(off_op, (core, ExprNode(off_tok)))
                        spec = ConjectureSpec(
                            graph_class=graph_class,
                            relation="LEQ",
                            lhs=ExprNode(y_tok),
                            rhs=canonicalize(rhs_node),
                        )
                        if not is_clean_conjecture(spec, max_complexity=11):
                            continue
                        try:
                            encode_conjecture(spec, mode="CONJECTURE")
                        except DSLParseError:
                            continue
                        if ast_hash(spec) not in seen:
                            self._register_bound(graph_class, y_tok, rhs_vec)
                            return spec

            # 2) Sharp two-invariant & radical combinations: y <= x1+x2, y <= min(x1,x2), y <= sqrt(2*x1)
            for _ in range(8):
                x1, x2 = str(rng.choice(order_sources)), str(rng.choice(order_sources))
                if x1 == x2:
                    continue
                v1 = np.array([self._invs[i][x1] for i in idxs], dtype=np.float64)
                v2 = np.array([self._invs[i][x2] for i in idxs], dtype=np.float64)
                combos: list[tuple[ExprNode, np.ndarray]] = [
                    (ExprNode("ADD", (ExprNode(x1), ExprNode(x2))), v1 + v2),
                    (ExprNode("MIN", (ExprNode(x1), ExprNode(x2))), np.minimum(v1, v2)),
                    (
                        ExprNode("SQRT", (ExprNode("MUL", (ExprNode("C_2"), ExprNode(x1))),)),
                        np.sqrt(np.maximum(0.0, 2.0 * v1)),
                    ),
                ]
                for node, rhs_vec in combos:
                    max_diff = float(np.max(y_vec - rhs_vec))
                    if not (-0.15 <= max_diff <= 0.0):
                        continue
                    if self._is_dominated(graph_class, y_tok, rhs_vec):
                        continue
                    spec = ConjectureSpec(
                        graph_class=graph_class,
                        relation="LEQ",
                        lhs=ExprNode(y_tok),
                        rhs=canonicalize(node),
                    )
                    if not is_clean_conjecture(spec, max_complexity=11):
                        continue
                    try:
                        encode_conjecture(spec, mode="CONJECTURE")
                    except DSLParseError:
                        continue
                    if ast_hash(spec) not in seen:
                        self._register_bound(graph_class, y_tok, rhs_vec)
                        return spec
        return None


def _propose_gap_refinement(
    rng: np.random.Generator,
    near_miss_pool: deque[tuple[ConjectureSpec, float]],
    loose_pool: deque[tuple[ConjectureSpec, float]],
    target_class: str,
    seen: set[str],
) -> tuple[ConjectureSpec, str] | None:
    """Tighten loose survivors or relax near-miss refutations using observed violation gaps."""
    candidates: list[tuple[ConjectureSpec, str]] = []
    for base_spec, margin in list(near_miss_pool):
        if base_spec.graph_class != target_class:
            continue
        bump = "C_HALF" if margin <= 0.45 else "C_1"
        candidates.append(
            (
                ConjectureSpec(
                    graph_class=base_spec.graph_class,
                    relation="LEQ",
                    lhs=canonicalize(base_spec.lhs),
                    rhs=canonicalize(ExprNode("ADD", (base_spec.rhs, ExprNode(bump)))),
                ),
                f"gap_relax(+{margin:.4f})",
            )
        )
    for base_spec, gap in list(loose_pool):
        if base_spec.graph_class != target_class:
            continue
        trim = "C_1" if gap < -1.5 else "C_HALF"
        candidates.append(
            (
                ConjectureSpec(
                    graph_class=base_spec.graph_class,
                    relation="LEQ",
                    lhs=canonicalize(base_spec.lhs),
                    rhs=canonicalize(ExprNode("SUB", (base_spec.rhs, ExprNode(trim)))),
                ),
                f"gap_tighten({gap:.2f})",
            )
        )
    if not candidates:
        return None
    rng.shuffle(candidates)  # type: ignore[arg-type]
    for cand, tag in candidates:
        if not is_clean_conjecture(cand, max_complexity=13):
            continue
        try:
            encode_conjecture(cand, mode="CONJECTURE")
        except DSLParseError:
            continue
        if ast_hash(cand) not in seen:
            return cand, tag
    return None


def _propose_lemma_composition(
    rng: np.random.Generator,
    graph_class: str,
    seen: set[str],
    specs_cache: list[ConjectureSpec],
) -> ConjectureSpec | None:
    """Compose two verified LemmaBank theorems into a higher-order connected conjecture."""
    compatible = [s for s in specs_cache if s.graph_class in {"CLASS_CONN", graph_class}]
    if len(compatible) < 2:
        return None
    for _ in range(12):
        i, j = rng.choice(len(compatible), size=2, replace=False)
        a, b = compatible[int(i)], compatible[int(j)]
        lhs = canonicalize(ExprNode("ADD", (a.lhs, b.lhs)))
        rhs = canonicalize(ExprNode("ADD", (a.rhs, b.rhs)))
        cand = ConjectureSpec(graph_class=graph_class, relation="LEQ", lhs=lhs, rhs=rhs)
        if not is_clean_conjecture(cand, max_complexity=13):
            continue
        try:
            encode_conjecture(cand, mode="CONJECTURE")
        except DSLParseError:
            continue
        if ast_hash(cand) not in seen:
            return cand
    return None


def _ranked_noteworthy(master_records: list[dict[str, Any]], limit: int = 50) -> list[dict[str, Any]]:
    """Select a diverse top-N ranking across open extremals, hidden counterexamples, and proofs."""
    def _sort_key(rec: dict[str, Any]) -> tuple[float, int]:
        return (float(rec.get("interestingness_score", 0.0)), -int(rec.get("ast_complexity", 99)))

    open_recs = sorted([r for r in master_records if r.get("status") == "unbroken_extremal"], key=_sort_key, reverse=True)
    cerl_recs = sorted([r for r in master_records if r.get("status") == "disproved_cerl"], key=_sort_key, reverse=True)
    proved_recs = sorted([r for r in master_records if r.get("status") == "proved"], key=_sort_key, reverse=True)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for bucket, cap in ((open_recs, 20), (cerl_recs, 15), (proved_recs, 15)):
        for rec in bucket[:cap]:
            rid = str(rec.get("id", rec.get("ast_hash", "")))
            if rid not in seen_ids:
                seen_ids.add(rid)
                selected.append(rec)

    if len(selected) < limit:
        for rec in sorted(master_records, key=_sort_key, reverse=True):
            rid = str(rec.get("id", rec.get("ast_hash", "")))
            if rid not in seen_ids:
                seen_ids.add(rid)
                selected.append(rec)
                if len(selected) >= limit:
                    break

    selected.sort(key=_sort_key, reverse=True)
    return selected[:limit]


def render_discovery_markdown(
    records: list[dict[str, Any]],
    stats: dict[str, Any],
    *,
    title: str = "CROP Discovery Log",
    top_n: int = 25,
) -> str:
    """Render a structured Markdown summary of verified discoveries."""
    ranked = _ranked_noteworthy(records, limit=top_n)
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
        if rec.get("novelty"):
            nov = rec["novelty"]
            ref = f" ({nov['reference_id']})" if nov.get("reference_id") else ""
            lines.append(f"- **Literature status**: `{nov.get('novelty_tag', 'NOVEL_CANDIDATE')}`{ref} — {nov.get('note', '')}")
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
    ranked = _ranked_noteworthy(master_records, limit=50)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": str(device),
        "run_summary": stats,
        "master_log_path": str(disc_dir / "discoveries_master_log.jsonl"),
        "markdown_report_path": str(md_path),
        "top_noteworthy_discoveries": ranked,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_discovery_markdown(master_records, stats), encoding="utf-8")
    return report_path


def run_discovery_loop(
    *,
    minutes: float = 30.0,
    max_candidates: int = 0,
    mode: str = "research",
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
    blacklist_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Continuously propose, screen, prove/refute, score, and log verified discoveries."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.01, float(minutes)) * 60.0
    disc_dir = Path(discoveries_dir)
    disc_dir.mkdir(parents=True, exist_ok=True)
    master_log_path = disc_dir / "discoveries_master_log.jsonl"
    adv_path = disc_dir.parent / "adversarial_battery.g6"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    math_model = (
        use_loaded_model
        if use_loaded_model is not None
        else _load_optional_math_model(weights_path, model_config_path, device)
    )
    lemma_bank = LemmaBank()
    lemma_bank.load_discoveries_dir(disc_dir)
    seen = _load_seen_hashes(disc_dir)
    if blacklist_hashes:
        seen.update(blacklist_hashes)
    else:
        bench_file = Path(__file__).resolve().parents[2] / "benchmarks" / "crop_bench_v1.json"
        if bench_file.is_file():
            try:
                braw = json.loads(bench_file.read_text(encoding="utf-8"))
                for sec_key in ("proof_items", "refute_items", "calibration_items"):
                    for item in braw.get(sec_key, []):
                        sp = parse_relation_prefix(item["prefix_tokens"], graph_class=item["graph_class"])
                        seen.add(ast_hash(sp))
            except (OSError, json.JSONDecodeError, KeyError, DSLParseError):
                pass

    rng = np.random.default_rng(seed)
    cls_list = tuple(graph_classes) or _DEFAULT_DISCOVERY_CLASSES
    battery = build_screening_battery(seed=seed, target_size=128)
    adv_graphs = load_adversarial_battery(adv_path, max_graphs=64)
    if adv_graphs:
        battery.extend(adv_graphs)
    deep_battery = build_deep_extremal_battery(seed=seed)
    asym_battery = build_asymptotic_parametric_battery()
    lit_index = LiteratureIndex()
    dalmatian = _DalmatianProposer(battery, cls_list)
    near_miss_pool: deque[tuple[ConjectureSpec, float]] = deque(maxlen=64)
    loose_pool: deque[tuple[ConjectureSpec, float]] = deque(maxlen=64)
    proved_specs_cache: list[ConjectureSpec] = []
    for fname in ("proved.jsonl", "created_and_proved.jsonl", "lemma_bank.jsonl"):
        fpath = disc_dir / fname
        if not fpath.is_file():
            continue
        for line in fpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec.get("prefix_tokens"), list):
                    proved_specs_cache.append(
                        parse_relation_prefix(rec["prefix_tokens"], graph_class=str(rec.get("graph_class", "CLASS_CONN")))
                    )
            except (json.JSONDecodeError, DSLParseError, TypeError, KeyError):
                continue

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
        "trivial_skipped": 0,
        "lemma_bank_size": len(lemma_bank),
        "mode": mode,
    }
    master_records: list[dict[str, Any]] = []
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
            proposal_origin = tier_choice
            spec: ConjectureSpec | None = None

            if mode == "research":
                roll = float(rng.random())
                if roll < 0.45:
                    dal_cand = dalmatian.propose(rng, cls_name, seen)
                    if dal_cand is not None:
                        seen.add(ast_hash(dal_cand))
                        spec = dal_cand
                        proposal_origin = "dalmatian_sharp"
                elif roll < 0.70:
                    gap_pair = _propose_gap_refinement(rng, near_miss_pool, loose_pool, cls_name, seen)
                    if gap_pair is not None:
                        spec, proposal_origin = gap_pair
                        seen.add(ast_hash(spec))
                elif roll < 0.80:
                    comp_cand = _propose_lemma_composition(rng, cls_name, seen, proved_specs_cache)
                    if comp_cand is not None:
                        spec = comp_cand
                        proposal_origin = "lemma_compose"
                        seen.add(ast_hash(spec))

            if spec is None:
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

            # Pre-MCTS 1-step trivial-domain tautology gate
            env_gate = ProofEnv(spec)
            if "TAC_CLOSE_DOMAIN" in env_gate.legal_actions() and env_gate.step("TAC_CLOSE_DOMAIN").done:
                stats["trivial_skipped"] += 1
                continue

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
                    "thought": f"Screening {base['graph_class_human']} [{proposal_origin}] #{stats['candidates_tested']} on {len(battery)} extremal graphs...",
                    "latex": base["latex"],
                    "stats": dict(stats),
                }
            )

            trace: list[str] = [
                f"Proposed {proposal_origin} conjecture (AST complexity={base['ast_complexity']}) for {base['graph_class_human']}",
                "Passed simplicity, non-triviality & uniqueness gate",
            ]

            # 1. Stratified Extremal Library battery screen
            screen_res = evaluate_batch(spec, battery, eps=1e-7)
            violations = [
                (g, r) for g, r in zip(battery, screen_res, strict=True) if r.valid and r.is_counterexample
            ]
            if violations:
                g0, r0 = min(violations, key=lambda pair: pair[0].number_of_nodes())
                verdict = audit_counterexample(spec, g0, eps=1e-9)
                if verdict.verified:
                    named = identify_named_graph(g0)
                    ce_m_float = abs(float(r0.margin))
                    if 0.0 < ce_m_float < 0.5 and spec.relation in {"LEQ", "LT"}:
                        near_miss_pool.append((spec, ce_m_float))
                    score = _score_discovery(
                        status="disproved_screen",
                        complexity=base["ast_complexity"],
                        graph_class=spec.graph_class,
                        screen_violations=len(violations),
                    )
                    trace.append(
                        f"Refuted on {len(battery)}-graph extremal battery ({len(violations)} violations; smallest={verdict.graph6}, n={g0.number_of_nodes()})"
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
                        "tier": proposal_origin,
                        "interestingness_score": score,
                        "pipeline_trace": trace,
                        "counterexample": {
                            "graph6": verdict.graph6,
                            "num_nodes": g0.number_of_nodes(),
                            "num_edges": g0.number_of_edges(),
                            "named_graph": named.name if named else None,
                            "margin_50dp": verdict.margin_50dp,
                            "screen_violations": len(violations),
                            "discovery_method": "extremal_battery_screen",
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

            valid_screen_margins = [float(r.margin) for r in screen_res if r.valid]
            screen_sharpness = max(valid_screen_margins) if valid_screen_margins else -10.0
            touch_count = sum(1 for m in valid_screen_margins if abs(m) <= 1e-5)
            nontrivial_touches = sum(
                1
                for g, r in zip(battery, screen_res, strict=True)
                if r.valid and g.number_of_nodes() >= 6 and abs(float(r.margin)) <= 1e-5
            )

            trace.append(f"Passed {len(battery)}-graph extremal battery (0 violations, touches={touch_count})")
            if _should_stop() or time.perf_counter() >= deadline:
                break

            # 2. Symbolic proof search via PUCT MCTS + LemmaBank
            if spec.relation in {"LEQ", "LT"}:
                _emit(
                    {
                        "stage": "thinking",
                        "stage_tag": "prove",
                        "thought": f"Passed {len(battery)}-graph screen! Searching symbolic proof via MCTS ({effective_sims} sims)...",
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
                            proved_specs_cache.append(spec)
                        human_steps = _human_proof_trace(spec, proof_res.tactics)
                        score = _score_discovery(
                            status="proved",
                            complexity=base["ast_complexity"],
                            graph_class=spec.graph_class,
                            proof_steps=len(proof_res.tactics),
                            sharpness_gap=screen_sharpness,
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
                            "tier": proposal_origin,
                            "interestingness_score": score,
                            "pipeline_trace": trace,
                            "proof": {
                                "proved_in_steps": len(proof_res.tactics),
                                "tactics": list(proof_res.tactics),
                                "human_steps": human_steps,
                                "promoted_to_lemma_bank": promoted,
                                "sharpness_gap": round(screen_sharpness, 6),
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
                ce_m = float(ref_res.audit_verdict.margin_50dp)
                if 0.0 < ce_m < 0.5 and spec.relation in {"LEQ", "LT"}:
                    near_miss_pool.append((spec, ce_m))
                if len(battery) < 256:
                    battery.append(ref_res.graph)
                    dalmatian.add_graph(ref_res.graph, cls_list)
                save_adversarial_graph(ref_res.graph, adv_path)
                score = _score_discovery(
                    status="disproved_cerl",
                    complexity=base["ast_complexity"],
                    graph_class=spec.graph_class,
                    ce_nodes=n_ce,
                    ce_margin=ce_m,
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
                    "tier": proposal_origin,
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
                        f"{pretty_stmt}  [dim]({ref_res.audit_verdict.graph6}, margin={ce_m:.4g})[/dim]"
                    )
                elif verbose:
                    print(f"[{cid}] DISPROVED (CE-RL n={n_ce}, score={score}) {cls_name}: {base['latex']}")
                if cooldown_ms > 0:
                    time.sleep(cooldown_ms / 1000.0)
                continue

            if _should_stop() or time.perf_counter() >= deadline:
                break

            # 4. Extremal witness + Deep n<=30 survivor confirmation gate
            _emit(
                {
                    "stage": "thinking",
                    "stage_tag": "extremal",
                    "thought": "Survived CE-RL — running extremal probe & n<=30 confirmation battery...",
                    "latex": base["latex"],
                    "stats": dict(stats),
                }
            )
            ext_res = ext_opt.optimize(spec, order=6)
            best_gap = float(max(ext_res.best_margin, screen_sharpness))
            survived_deep = False
            deep_refuted = False
            deep_pool = [g for g in deep_battery if g.number_of_nodes() <= 16] if uses_tier2(spec) else deep_battery
            if abs(best_gap) <= 1.0 and deep_pool:
                deep_res = evaluate_batch(spec, deep_pool, eps=1e-7)
                deep_viol = [
                    (g, r) for g, r in zip(deep_pool, deep_res, strict=True) if r.valid and r.is_counterexample
                ]
                if deep_viol:
                    g_deep, _r_deep = min(deep_viol, key=lambda pair: pair[0].number_of_nodes())
                    verdict_d = audit_counterexample(spec, g_deep, eps=1e-9)
                    if verdict_d.verified:
                        deep_refuted = True
                        named_d = identify_named_graph(g_deep)
                        n_ce = g_deep.number_of_nodes()
                        ce_m = float(verdict_d.margin_50dp)
                        if 0.0 < ce_m < 0.5 and spec.relation in {"LEQ", "LT"}:
                            near_miss_pool.append((spec, ce_m))
                        if len(battery) < 256:
                            battery.append(g_deep)
                            dalmatian.add_graph(g_deep, cls_list)
                        save_adversarial_graph(g_deep, adv_path)
                        score = _score_discovery(
                            status="disproved_cerl",
                            complexity=base["ast_complexity"],
                            graph_class=spec.graph_class,
                            ce_nodes=n_ce,
                            ce_margin=ce_m,
                        )
                        trace.append(f"Refuted on deep n<=30 extremal battery ({verdict_d.graph6}, n={n_ce})")
                        _append_jsonl(
                            disc_dir / "disproved.jsonl",
                            {
                                **base,
                                "graph6": verdict_d.graph6,
                                "margin_50dp": verdict_d.margin_50dp,
                                "source": "autonomous_discover_deep30",
                            },
                        )
                        master_row = {
                            **base,
                            "timestamp_utc": datetime.now(UTC).isoformat(),
                            "status": "disproved_cerl",
                            "tier": proposal_origin,
                            "interestingness_score": score,
                            "pipeline_trace": trace,
                            "counterexample": {
                                "graph6": verdict_d.graph6,
                                "num_nodes": n_ce,
                                "num_edges": g_deep.number_of_edges(),
                                "named_graph": named_d.name if named_d else None,
                                "margin_50dp": verdict_d.margin_50dp,
                                "generations_used": 0,
                                "discovery_method": "deep_extremal_30",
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
                                f"[magenta bold]DEEP CE (n={n_ce})[/magenta bold] [cyan]score={score:>5.1f}[/cyan]  "
                                f"{pretty_stmt}  [dim]({verdict_d.graph6}, margin={ce_m:.4g})[/dim]"
                            )
                else:
                    deep_margins = [float(r.margin) for r in deep_res if r.valid]
                    if deep_margins:
                        best_gap = float(max(best_gap, max(deep_margins)))
                        touch_count = max(touch_count, sum(1 for m in deep_margins if abs(m) <= 1e-5))
                        nontrivial_touches = max(
                            nontrivial_touches,
                            sum(
                                1
                                for g, r in zip(deep_battery, deep_res, strict=True)
                                if r.valid and g.number_of_nodes() >= 6 and abs(float(r.margin)) <= 1e-5
                            ),
                        )
                    survived_deep = True
                    trace.append(f"Survived deep n<=30 extremal confirmation ({len(deep_battery)} graphs, touches={touch_count})")

            if deep_refuted:
                if cooldown_ms > 0:
                    time.sleep(cooldown_ms / 1000.0)
                continue

            # Asymptotic parametric scaling sweep (n=32..100) + Stage-2 Deep Prover on sharpest survivors
            if (
                not uses_tier2(spec)
                and abs(best_gap) <= 0.5
                and asym_battery
                and not _should_stop()
                and time.perf_counter() < deadline
            ):
                asym_res = evaluate_batch(spec, asym_battery, eps=1e-7)
                asym_viol = [
                    (g, r) for g, r in zip(asym_battery, asym_res, strict=True) if r.valid and r.is_counterexample
                ]
                if asym_viol:
                    g_as, _r_as = min(asym_viol, key=lambda pair: pair[0].number_of_nodes())
                    verdict_a = audit_counterexample(spec, g_as, eps=1e-9)
                    if verdict_a.verified:
                        n_ce = g_as.number_of_nodes()
                        ce_m = float(verdict_a.margin_50dp)
                        if 0.0 < ce_m < 0.5 and spec.relation in {"LEQ", "LT"}:
                            near_miss_pool.append((spec, ce_m))
                        score = _score_discovery(
                            status="disproved_cerl",
                            complexity=base["ast_complexity"],
                            graph_class=spec.graph_class,
                            ce_nodes=n_ce,
                            ce_margin=ce_m,
                        )
                        trace.append(f"Refuted on asymptotic n<=100 parametric family ({verdict_a.graph6}, n={n_ce})")
                        _append_jsonl(
                            disc_dir / "disproved.jsonl",
                            {**base, "graph6": verdict_a.graph6, "margin_50dp": verdict_a.margin_50dp, "source": "autonomous_discover_asym100"},
                        )
                        master_row = {
                            **base,
                            "timestamp_utc": datetime.now(UTC).isoformat(),
                            "status": "disproved_cerl",
                            "tier": proposal_origin,
                            "interestingness_score": score,
                            "pipeline_trace": trace,
                            "counterexample": {
                                "graph6": verdict_a.graph6,
                                "num_nodes": n_ce,
                                "num_edges": g_as.number_of_edges(),
                                "named_graph": None,
                                "margin_50dp": verdict_a.margin_50dp,
                                "generations_used": 0,
                                "discovery_method": "asymptotic_100",
                            },
                        }
                        _append_jsonl(master_log_path, master_row)
                        master_records.append(master_row)
                        stats["disproved"] += 1
                        stats["disproved_cerl"] += 1
                        _emit({"stage": "discovered", "record": master_row, "stats": dict(stats)})
                        if console is not None:
                            console.print(
                                f"[dim]#{stats['candidates_tested']:04d} | {_fmt_duration(elapsed_now)} | {rate:.1f}/m[/dim] "
                                f"[magenta bold]ASYM CE (n={n_ce})[/magenta bold] [cyan]score={score:>5.1f}[/cyan]  {pretty_stmt}"
                            )
                        if cooldown_ms > 0:
                            time.sleep(cooldown_ms / 1000.0)
                        continue
                else:
                    trace.append(f"Survived asymptotic parametric scaling up to n=100 ({len(asym_battery)} graphs)")

            if (
                spec.relation in {"LEQ", "LT"}
                and abs(best_gap) <= 0.15
                and not _should_stop()
                and (deadline - time.perf_counter()) > 6.5
            ):
                deep_proof = prover.prove(spec, simulations=400, timeout_sec=6.0, stop_event=stop_event)
                if deep_proof.proved:
                    env_dp = ProofEnv(spec)
                    if all(env_dp.step(tac).valid for tac in deep_proof.tactics) and env_dp.done:
                        promoted = lemma_bank.promote_if_useful(
                            spec, deep_proof.tactics, source_id=cid, persist_path=disc_dir / "lemma_bank.jsonl"
                        )
                        if promoted:
                            stats["lemmas_promoted"] += 1
                            proved_specs_cache.append(spec)
                        human_steps = _human_proof_trace(spec, deep_proof.tactics)
                        score = _score_discovery(
                            status="proved",
                            complexity=base["ast_complexity"],
                            graph_class=spec.graph_class,
                            proof_steps=len(deep_proof.tactics),
                            sharpness_gap=best_gap,
                        )
                        novelty_info = lit_index.classify_novelty(spec, battery)
                        trace.append(f"Stage-2 Deep Prover closed proof in {len(deep_proof.tactics)} verified step(s)")
                        _append_jsonl(
                            disc_dir / "created_and_proved.jsonl",
                            {**base, "tactics": list(deep_proof.tactics), "source": "autonomous_discover_deep_prover"},
                        )
                        master_row = {
                            **base,
                            "timestamp_utc": datetime.now(UTC).isoformat(),
                            "status": "proved",
                            "tier": proposal_origin,
                            "interestingness_score": score,
                            "novelty": novelty_info,
                            "pipeline_trace": trace,
                            "proof": {
                                "proved_in_steps": len(deep_proof.tactics),
                                "tactics": list(deep_proof.tactics),
                                "human_steps": human_steps,
                                "promoted_to_lemma_bank": promoted,
                                "sharpness_gap": round(best_gap, 6),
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
                                f"[green bold]DEEP PROVED ({len(deep_proof.tactics)} steps)[/green bold]{promo_tag} "
                                f"[cyan]score={score:>5.1f}[/cyan]  {pretty_stmt}"
                            )
                        if cooldown_ms > 0:
                            time.sleep(cooldown_ms / 1000.0)
                        continue

            if best_gap < -1.0 and spec.relation in {"LEQ", "LT"}:
                loose_pool.append((spec, best_gap))

            top0 = ext_res.top_graphs[0] if ext_res.top_graphs else {}
            saliency_human = [_HUMAN_INV_NAME.get(k, k) for k, _ in ext_res.saliency_ranking[:3]]
            novelty_info = lit_index.classify_novelty(spec, battery)
            score = _score_discovery(
                status="unbroken_extremal",
                complexity=base["ast_complexity"],
                graph_class=spec.graph_class,
                best_margin=best_gap,
                touch_count=touch_count,
                nontrivial_touches=nontrivial_touches,
                survived_deep=survived_deep,
                novelty_tag=str(novelty_info.get("novelty_tag", "")),
            )
            trace.append(f"Survived CE-RL search; extremal best gap = {best_gap:.4f} (touches={touch_count})")
            _append_jsonl(
                disc_dir / "extremal.jsonl",
                {
                    **base,
                    "best_margin": best_gap,
                    "touch_count": touch_count,
                    "survived_deep": survived_deep,
                    "top_graphs": ext_res.top_graphs,
                    "source": "autonomous_discover",
                },
            )
            _append_jsonl(disc_dir / "open_created.jsonl", {**base, "source": "autonomous_discover"})
            master_row = {
                **base,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "status": "unbroken_extremal",
                "tier": proposal_origin,
                "interestingness_score": score,
                "novelty": novelty_info,
                "pipeline_trace": trace,
                "extremal": {
                    "best_margin": round(float(best_gap), 6),
                    "touch_count": touch_count,
                    "survived_deep_30": survived_deep,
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
                    f"[dim](gap={best_gap:.4f}, touches={touch_count})[/dim]"
                )
            elif verbose:
                print(
                    f"[{cid}] OPEN/EXTREMAL (score={score}, margin={best_gap:.4f}) "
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
        top10 = _ranked_noteworthy(master_records, limit=10)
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
