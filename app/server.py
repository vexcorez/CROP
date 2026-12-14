"""Lightweight local HTTP server and JSON API backing the CROP Glassmorphic Web UI."""

from __future__ import annotations

import io
import json
import math
import mimetypes
import re
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch

from app.dashboard import load_discovery_logs, load_metrics_jsonl
from src.audit.hog_check import identify_named_graph
from src.chat.model import ChatBrain, ChatBrainTransformer, ChatConfig, ChatTokenizer
from src.controller.model import ControllerConfig, ControllerNet, ControllerTokenizer
from src.controller.router import ControllerRouter
from src.dsl.ast_nodes import DSLParseError
from src.dsl.tokenizer import to_latex, to_prefix_tokens
from src.kernel.evaluator import audit_counterexample, evaluate_batch
from src.kernel.invariants_exact import compute_tier2
from src.kernel.invariants_fast import compute_tier1
from src.kernel.predicates import PREDICATES
from src.language.engine import LocalLanguageBrain
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.translator import NarratorBrain, deterministic_english_to_spec
from src.narrator.vocab import NarratorTokenizer
from src.search.discover import render_discovery_markdown, run_discovery_loop
from src.utils.telemetry import strip_compiled_prefix

_EFFORT_BUDGET: dict[str, tuple[int, int]] = {
    "Low": (32, 5),
    "Medium": (64, 10),
    "High": (96, 15),
    "Extra": (128, 20),
    "Max": (192, 25),
}

_CLASS_TAG_MAP: dict[str, str] = {
    "@connected": "CLASS_CONN",
    "@tree": "CLASS_TREE",
    "@bipartite": "CLASS_BIP",
    "@cubic": "CLASS_CUBIC",
    "@triangle-free": "CLASS_TRIFREE",
    "@planar": "CLASS_PLANAR",
    "@regular": "CLASS_REG",
    "@claw-free": "CLASS_CLAWFREE",
}


class CROPEngineState:
    """Thread-safe container for loaded Controller, Chat, Narrator, and 20M Math weights."""

    def __init__(self, repo_root: Path | None = None, *, auto_load: bool = False) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.math_model: CROPTransformer | None = None
        self.narrator_model: NarratorTransformer | None = None
        self.narrator_tokenizer = NarratorTokenizer()
        self.controller_model: ControllerNet | None = None
        self.controller_tokenizer = ControllerTokenizer()
        self.chat_model: ChatBrainTransformer | None = None
        self.chat_tokenizer = ChatTokenizer()
        self.lora_adapter_path: str | None = None
        self.language_brain: LocalLanguageBrain | None = None
        self.math_weights_path: str | None = None
        self.narrator_weights_path: str | None = None
        self.controller_weights_path: str | None = None
        self.chat_weights_path: str | None = None
        self.static_dir = self.repo_root / "app" / "static"
        self.discovery_manager = DiscoverySessionManager(self)
        if auto_load:
            self.auto_load_defaults()

    def auto_load_defaults(self) -> None:
        """Auto-load compatible local weights from checkpoints/ or checkpoints/unified/ if present."""
        epoch_pts = sorted(
            [
                str(p.relative_to(self.repo_root)).replace("\\", "/")
                for p in (self.repo_root / "checkpoints").glob("epoch_*.pt")
            ],
            reverse=True,
        )
        candidates = {
            "math_weights": [
                *epoch_pts,
                "checkpoints/latest.pt",
                "checkpoints/unified/latest.pt",
                "checkpoints/crop_v0_pretrained.pt",
                "checkpoints/pretrain/crop_v0_pretrained.pt",
            ],
            "narrator_weights": ["checkpoints/narrator_weights.pt", "checkpoints/unified/narrator_weights.pt"],
            "controller_weights": ["checkpoints/controller_weights.pt", "checkpoints/unified/controller_weights.pt"],
            "chat_weights": ["checkpoints/chat_weights.pt", "checkpoints/unified/chat_weights.pt"],
        }
        for key, rels in candidates.items():
            for rel in rels:
                if (self.repo_root / rel).is_file():
                    try:
                        self.load_weights(**{key: rel})
                        break
                    except (ValueError, RuntimeError, FileNotFoundError):
                        continue

        for rel_lora in ("checkpoints/language_lora", "checkpoints/unified/language_lora"):
            cand_dir = self.repo_root / rel_lora
            if (cand_dir / "adapter_config.json").is_file():
                brain = LocalLanguageBrain(
                    adapter_dir=cand_dir,
                    chat_model=self.chat_model,
                    tokenizer=self.chat_tokenizer,
                    device=self.device,
                )
                if brain.load():
                    self.language_brain = brain
                    self.lora_adapter_path = str(cand_dir)
                    print(f"[CROP] Loaded Language Brain ({brain.base_model} + LoRA from {rel_lora})")
                    break
                print(f"[CROP] Warning: could not load LoRA Language Brain from {rel_lora}; using fallback ChatBrain.")

        print(
            "[CROP] Active brains -> "
            f"Math={'20M' if self.math_model else 'Kernel'}, "
            f"Controller={'Neural' if self.controller_model else 'Guard'}, "
            f"Narrator={'Neural' if self.narrator_model else 'Exact'}, "
            f"Language={'Qwen2.5-LoRA' if self.language_brain else ('ChatNet' if self.chat_model else 'Grounded')}"
        )

    def scan_checkpoints(self) -> list[str]:
        found: list[str] = []
        for folder_name in ("checkpoints", "data", "models"):
            folder = self.repo_root / folder_name
            if folder.exists():
                for pt in sorted(folder.rglob("*.pt")):
                    found.append(str(pt.relative_to(self.repo_root)).replace("\\", "/"))
        return found

    def get_status(self) -> dict[str, Any]:
        logs = load_discovery_logs(self.repo_root / "data" / "discoveries")
        math_p = self.math_model.count_parameters() if self.math_model else 19_823_255
        ctrl_p = self.controller_model.count_parameters() if self.controller_model else 1_450_000
        chat_p = self.chat_model.count_parameters() if self.chat_model else 7_600_000
        nar_p = self.narrator_model.count_parameters() if self.narrator_model else 7_600_000
        return {
            "math_loaded": self.math_model is not None,
            "narrator_loaded": self.narrator_model is not None,
            "controller_loaded": self.controller_model is not None,
            "chat_loaded": self.chat_model is not None,
            "lora_language_loaded": bool(self.language_brain and self.language_brain.is_loaded),
            "lora_adapter_path": self.lora_adapter_path,
            "lora_base_model": self.language_brain.base_model if self.language_brain else None,
            "math_weights": self.math_weights_path,
            "narrator_weights": self.narrator_weights_path,
            "controller_weights": self.controller_weights_path,
            "chat_weights": self.chat_weights_path,
            "device": str(self.device),
            "math_params": math_p,
            "controller_params": ctrl_p,
            "chat_params": chat_p,
            "narrator_params": nar_p,
            "total_params": math_p + ctrl_p + chat_p + nar_p,
            "detected_checkpoints": self.scan_checkpoints(),
            "discovery_counts": {k: len(v) for k, v in logs.items()},
        }

    def load_weights(
        self,
        math_weights: str | None = None,
        narrator_weights: str | None = None,
        controller_weights: str | None = None,
        chat_weights: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if math_weights:
                p = Path(math_weights)
                if not p.is_absolute():
                    p = self.repo_root / p
                if not p.exists():
                    raise FileNotFoundError(f"Math weights not found: {p}")
                raw = torch.load(p, map_location=self.device, weights_only=False)
                state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
                state = strip_compiled_prefix(state)
                emb = state.get("tok_emb.weight")
                if emb is not None and tuple(emb.shape) != (89, 384):
                    raise ValueError(
                        f"{p.name} has embedding shape {tuple(emb.shape)} (expected (89, 384) for 20M Math Brain; "
                        "do not pass narrator/chat weights as Math Brain)."
                    )
                cfg = CROPModelConfig.from_yaml(self.repo_root / "configs" / "model_20m.yaml")
                m = CROPTransformer(cfg).to(self.device)
                m.load_state_dict(state)
                m.eval()
                self.math_model = m
                self.math_weights_path = str(p)

            if narrator_weights:
                p = Path(narrator_weights)
                if not p.is_absolute():
                    p = self.repo_root / p
                if not p.exists():
                    raise FileNotFoundError(f"Narrator weights not found: {p}")
                raw = torch.load(p, map_location=self.device, weights_only=False)
                state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
                state = strip_compiled_prefix(state)
                n_cfg = NarratorConfig(vocab_size=self.narrator_tokenizer.vocab_size)
                nm = NarratorTransformer(n_cfg).to(self.device)
                nm.load_state_dict(state)
                nm.eval()
                self.narrator_model = nm
                self.narrator_weights_path = str(p)

            if controller_weights:
                p = Path(controller_weights)
                if not p.is_absolute():
                    p = self.repo_root / p
                if not p.exists():
                    raise FileNotFoundError(f"Controller weights not found: {p}")
                raw = torch.load(p, map_location=self.device, weights_only=False)
                state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
                state = strip_compiled_prefix(state)
                c_cfg = ControllerConfig(vocab_size=self.controller_tokenizer.vocab_size)
                cm = ControllerNet(c_cfg).to(self.device)
                cm.load_state_dict(state)
                cm.eval()
                self.controller_model = cm
                self.controller_weights_path = str(p)

            if chat_weights:
                p = Path(chat_weights)
                if not p.is_absolute():
                    p = self.repo_root / p
                if not p.exists():
                    raise FileNotFoundError(f"Chat weights not found: {p}")
                raw = torch.load(p, map_location=self.device, weights_only=False)
                state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
                state = strip_compiled_prefix(state)
                ch_cfg = ChatConfig(vocab_size=self.chat_tokenizer.vocab_size)
                chm = ChatBrainTransformer(ch_cfg).to(self.device)
                chm.load_state_dict(state)
                chm.eval()
                self.chat_model = chm
                self.chat_weights_path = str(p)

        return self.get_status()

    def handle_ask(
        self,
        payload: dict[str, Any],
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        raw_q = str(payload.get("question", "")).strip()
        if not raw_q:
            raise ValueError("Question cannot be empty.")

        effort = str(payload.get("effort", "Medium"))
        model_choice = str(payload.get("model", "crop-20m"))
        use_ctrl = self.controller_model if model_choice != "kernel-only" else None
        use_chat = self.chat_model if model_choice != "kernel-only" else None
        use_nar = self.narrator_model if model_choice != "kernel-only" else None
        use_math = self.math_model if model_choice != "kernel-only" else None

        active_chat_brain = (
            self.language_brain
            if (self.language_brain is not None and model_choice != "kernel-only")
            else ChatBrain(model=use_chat, tokenizer=self.chat_tokenizer, device=self.device)
        )

        raw_hist = payload.get("history")
        clean_hist: list[dict[str, str]] = []
        if isinstance(raw_hist, list):
            for item in raw_hist[-6:]:
                if isinstance(item, dict) and item.get("content"):
                    role = "assistant" if str(item.get("role", "")).lower() == "assistant" else "user"
                    clean_hist.append({"role": role, "content": str(item["content"])[:400]})

        router = ControllerRouter(
            controller_model=use_ctrl,
            controller_tokenizer=self.controller_tokenizer,
            chat_brain=active_chat_brain,
            narrator_brain=NarratorBrain(model=use_nar, tokenizer=self.narrator_tokenizer, device=self.device),
            math_model=use_math,
            repo_root=self.repo_root,
        )
        return router.handle(raw_q, effort=effort, model_choice=model_choice, history=clean_hist, on_progress=on_progress)


class DiscoverySessionManager:
    """Manages background autonomous discovery sessions with live thinking & telemetry."""

    def __init__(self, engine: CROPEngineState) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._stops: dict[str, threading.Event] = {}

    @staticmethod
    def _fmt_label(minutes: float) -> str:
        if minutes >= 60 and minutes % 60 == 0:
            return f"{int(minutes // 60)}h"
        if minutes >= 60:
            return f"{minutes / 60:.1f}h"
        return f"{round(minutes)}m"

    def _snapshot(self, s: dict[str, Any], *, include_discoveries: bool = False) -> dict[str, Any]:
        now = s["ended_at"] or time.time()
        elapsed = max(0.0, now - s["started_at"])
        allotted_sec = max(1.0, s["minutes_allotted"] * 60.0)
        remaining = max(0.0, allotted_sec - elapsed) if s["status"] == "running" else 0.0
        tested = int(s["stats"].get("candidates_tested", 0))
        rate_per_min = round(tested / max(elapsed / 60.0, 1e-3), 1) if tested > 0 else 0.0
        scores = [float(r.get("interestingness_score", 0.0)) for r in s["discoveries"]]
        avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0
        top_score = round(max(scores), 1) if scores else 0.0
        class_counts: dict[str, int] = {}
        for r in s["discoveries"]:
            cls_key = str(r.get("graph_class_human") or r.get("graph_class") or "connected")
            class_counts[cls_key] = class_counts.get(cls_key, 0) + 1
        out = {
            "id": s["id"],
            "title": s["title"],
            "status": s["status"],
            "mode": s["mode"],
            "minutes_allotted": s["minutes_allotted"],
            "elapsed_sec": round(elapsed, 1),
            "remaining_sec": round(remaining, 1),
            "progress_pct": round(min(100.0, (elapsed / allotted_sec) * 100.0), 1),
            "candidates_per_min": rate_per_min,
            "avg_score": avg_score,
            "top_score": top_score,
            "class_counts": class_counts,
            "score_history": [round(sc, 1) for sc in scores[-40:]],
            "current_thought": s["current_thought"],
            "current_latex": s["current_latex"],
            "stats": dict(s["stats"]),
            "report_path": s.get("report_path"),
            "error": s.get("error"),
            "discovery_count": len(s["discoveries"]),
        }
        if include_discoveries:
            out["discoveries"] = list(reversed(s["discoveries"]))
            out["thought_log"] = list(reversed(s["thought_log"]))
        return out

    def start_session(
        self,
        *,
        minutes: float = 30.0,
        mode: str = "research",
        allow_tier2: bool = False,
        cooldown_ms: int = 15,
    ) -> dict[str, Any]:
        minutes_clamped = max(0.25, min(720.0, float(minutes)))
        mode_clean = mode if mode in {"research", "clean", "frontier", "mixed", "raw"} else "research"
        sid = f"disc-{int(time.time() * 1000)}"
        stop_ev = threading.Event()
        session: dict[str, Any] = {
            "id": sid,
            "title": f"Discovery · {self._fmt_label(minutes_clamped)}",
            "status": "running",
            "mode": mode_clean,
            "minutes_allotted": minutes_clamped,
            "started_at": time.time(),
            "ended_at": None,
            "current_thought": "Initializing conjecture generator & LemmaBank...",
            "current_latex": "",
            "stats": {
                "candidates_tested": 0,
                "proved": 0,
                "disproved": 0,
                "disproved_cerl": 0,
                "open_created": 0,
                "lemmas_promoted": 0,
                "lemma_bank_size": 0,
            },
            "discoveries": [],
            "thought_log": [
                {
                    "ts": round(0.0, 1),
                    "tag": "init",
                    "text": f"Started {mode_clean} discovery session ({self._fmt_label(minutes_clamped)} budget)",
                }
            ],
            "report_path": None,
            "error": None,
        }
        with self._lock:
            self._sessions[sid] = session
            self._stops[sid] = stop_ev
            snap = self._snapshot(session, include_discoveries=True)

        def _on_event(ev: dict[str, Any]) -> None:
            with self._lock:
                cur = self._sessions.get(sid)
                if cur is None:
                    return
                if "stats" in ev:
                    cur["stats"] = dict(ev["stats"])
                elapsed_ev = round(max(0.0, time.time() - cur["started_at"]), 1)
                if ev.get("stage") == "thinking":
                    thought_txt = str(ev.get("thought", ""))
                    cur["current_thought"] = thought_txt
                    cur["current_latex"] = str(ev.get("latex", ""))
                    cur["thought_log"].append(
                        {
                            "ts": elapsed_ev,
                            "tag": str(ev.get("stage_tag", "think")),
                            "text": thought_txt,
                        }
                    )
                    if len(cur["thought_log"]) > 30:
                        cur["thought_log"] = cur["thought_log"][-30:]
                elif ev.get("stage") == "discovered":
                    rec = ev.get("record")
                    if isinstance(rec, dict):
                        cur["discoveries"].append(rec)
                        if len(cur["discoveries"]) > 250:
                            cur["discoveries"] = cur["discoveries"][-250:]
                        st_lbl = str(rec.get("status", "found"))
                        sc = rec.get("interestingness_score", 0)
                        cur["thought_log"].append(
                            {
                                "ts": elapsed_ev,
                                "tag": st_lbl,
                                "text": f"{st_lbl.upper()} (score {sc}) — {rec.get('graph_class_human', '')}",
                            }
                        )
                        if len(cur["thought_log"]) > 30:
                            cur["thought_log"] = cur["thought_log"][-30:]

        def _worker() -> None:
            try:
                summary = run_discovery_loop(
                    minutes=minutes_clamped,
                    mode=mode_clean,
                    cooldown_ms=cooldown_ms,
                    discoveries_dir=self.engine.repo_root / "data" / "discoveries",
                    allow_tier2=allow_tier2,
                    verbose=False,
                    stop_event=stop_ev,
                    on_event=_on_event,
                    use_loaded_model=self.engine.math_model,
                )
                with self._lock:
                    cur = self._sessions.get(sid)
                    if cur is None:
                        return
                    cur["ended_at"] = time.time()
                    cur["status"] = "stopped" if stop_ev.is_set() else "completed"
                    cur["report_path"] = summary.get("report_path")
                    cur["current_thought"] = (
                        "Session stopped cleanly; report saved."
                        if stop_ev.is_set()
                        else "Allotted discovery session completed!"
                    )
            except (RuntimeError, ValueError, OSError) as exc:
                with self._lock:
                    cur = self._sessions.get(sid)
                    if cur is None:
                        return
                    cur["ended_at"] = time.time()
                    cur["status"] = "error"
                    cur["error"] = str(exc)
                    cur["current_thought"] = f"Error: {exc}"

        threading.Thread(target=_worker, daemon=True, name=f"crop-{sid}").start()
        return snap

    def stop_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                raise KeyError(f"Unknown discovery session: {session_id}")
            ev = self._stops.get(session_id)
            if ev is not None:
                ev.set()
            if s["status"] == "running":
                s["status"] = "stopped"
                s["ended_at"] = time.time()
                s["current_thought"] = "Stopping after current candidate..."
            return self._snapshot(s, include_discoveries=True)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [self._snapshot(s, include_discoveries=False) for s in self._sessions.values()]
        items.sort(key=lambda x: x["id"], reverse=True)
        return items

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                raise KeyError(f"Unknown discovery session: {session_id}")
            return self._snapshot(s, include_discoveries=True)

    def delete_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Unknown discovery session: {session_id}")
            ev = self._stops.pop(session_id, None)
            if ev is not None:
                ev.set()
            self._sessions.pop(session_id, None)
        return {"deleted": session_id}

    def get_markdown_report(self, session_id: str | None = None) -> str:
        with self._lock:
            if session_id and session_id in self._sessions:
                s = self._sessions[session_id]
                return render_discovery_markdown(
                    list(s["discoveries"]),
                    dict(s["stats"]),
                    title=f"CROP {s['title']} ({s['mode']})",
                )
        md_disk = self.engine.repo_root / "data" / "discoveries" / "discovery_report.md"
        if md_disk.is_file():
            return md_disk.read_text(encoding="utf-8")
        return render_discovery_markdown([], {}, title="CROP Autonomous Discovery Dossier")

    def get_report_payload(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if session_id and session_id in self._sessions:
                s = self._sessions[session_id]
                ranked = sorted(
                    s["discoveries"],
                    key=lambda r: float(r.get("interestingness_score", 0.0)),
                    reverse=True,
                )
                return {
                    "session": self._snapshot(s, include_discoveries=False),
                    "top_noteworthy_discoveries": ranked[:50],
                    "all_session_discoveries": ranked,
                }
        disk_report = self.engine.repo_root / "data" / "discoveries" / "discovery_report.json"
        if disk_report.is_file():
            return dict(json.loads(disk_report.read_text(encoding="utf-8")))
        return {"top_noteworthy_discoveries": [], "run_summary": {}}


def render_dark_graph_png(g6: str) -> bytes:
    """Render a canonical graph6 string into a flat charcoal & off-white PNG buffer."""
    G = nx.from_graph6_bytes(g6.strip().encode("ascii"))
    named = identify_named_graph(G)
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=160)
    fig.patch.set_facecolor("#18191c")
    ax.set_facecolor("#18191c")

    pos = nx.spring_layout(G, seed=42) if G.number_of_nodes() > 6 else nx.circular_layout(G)
    nx.draw_networkx_edges(G, pos=pos, ax=ax, edge_color="#6b7280", width=1.6, alpha=0.88)
    nx.draw_networkx_nodes(
        G,
        pos=pos,
        ax=ax,
        node_color="#e5e7eb",
        edgecolors="#525760",
        linewidths=1.4,
        node_size=360,
    )
    nx.draw_networkx_labels(G, pos=pos, ax=ax, font_color="#111214", font_size=8, font_weight="bold")
    title = f"{g6}  (n={G.number_of_nodes()}, m={G.number_of_edges()})"
    if named is not None:
        pretty_name = (
            f"${named.name}$"
            if (re.search(r"[_^{}]", named.name) and "$" not in named.name)
            else named.name
        )
        title += f"  •  {pretty_name}"
    ax.set_title(title, color="#e5e7eb", fontsize=9.5, pad=8)
    ax.axis("off")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _normalize_positions(G: nx.Graph, layout: str = "spring") -> list[dict[str, float]]:
    if G.number_of_nodes() == 0:
        return []
    if layout == "circular" or G.number_of_nodes() <= 6:
        pos = nx.circular_layout(G)
    elif layout == "bipartite":
        pos = nx.spring_layout(G, seed=42)
    else:
        pos = nx.spring_layout(G, seed=42)
    xs = [float(pos[v][0]) for v in sorted(G.nodes())]
    ys = [float(pos[v][1]) for v in sorted(G.nodes())]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)
    coords: list[dict[str, float]] = []
    for v in sorted(G.nodes()):
        nx_val = 0.14 + 0.72 * ((float(pos[v][0]) - min_x) / span_x)
        ny_val = 0.14 + 0.72 * ((float(pos[v][1]) - min_y) / span_y)
        coords.append({"id": float(v), "x": round(nx_val, 4), "y": round(ny_val, 4)})
    return coords


def get_graph_presets() -> list[dict[str, Any]]:
    """Return canonical preset graphs with normalized coordinates for the Graph Lab editor."""
    specs: list[tuple[str, str, str, nx.Graph, str]] = [
        ("k4", "K_4", "Complete graph on 4 vertices (lambda_1=3, breaks sqrt(m))", nx.complete_graph(4), "circular"),
        ("petersen", "Petersen", "Classic cubic snark (n=10, m=15, alpha=4)", nx.petersen_graph(), "circular"),
        ("k33", "K_{3,3}", "Complete bipartite cubic graph (sharp witness for Nosal)", nx.complete_bipartite_graph(3, 3), "circular"),
        ("star8", "Star K_{1,7}", "8-vertex hub star (breaks lambda_1 <= 1.5*d_avg)", nx.star_graph(7), "spring"),
        ("cube", "Cube Q_3", "3-cube regular bipartite graph (n=8, m=12)", nx.hypercube_graph(3), "spring"),
        ("wheel7", "Wheel W_7", "Hub connected to 6-cycle (n=7, m=12)", nx.wheel_graph(7), "spring"),
        ("cycle6", "Cycle C_6", "2-regular bipartite cycle (n=6, m=6)", nx.cycle_graph(6), "circular"),
        ("barbell", "Barbell(4,2)", "Two K_4 cliques joined by P_2 (small mu_2)", nx.barbell_graph(4, 2), "spring"),
    ]
    presets: list[dict[str, Any]] = []
    for pid, name, desc, raw_g, lay in specs:
        G = nx.convert_node_labels_to_integers(raw_g, ordering="sorted")
        if pid == "petersen":
            # Crisp concentric 5-star Petersen layout
            coords = []
            for i in range(5):
                ang = -math.pi / 2 + 2 * math.pi * i / 5
                coords.append({"id": i, "x": round(0.5 + 0.36 * math.cos(ang), 4), "y": round(0.5 + 0.36 * math.sin(ang), 4)})
            for i in range(5):
                ang = -math.pi / 2 + 2 * math.pi * i / 5
                coords.append({"id": 5 + i, "x": round(0.5 + 0.17 * math.cos(ang), 4), "y": round(0.5 + 0.17 * math.sin(ang), 4)})
        else:
            coords = [
                {"id": int(item["id"]), "x": item["x"], "y": item["y"]}
                for item in _normalize_positions(G, layout=lay)
            ]
        presets.append(
            {
                "id": pid,
                "name": name,
                "description": desc,
                "num_nodes": G.number_of_nodes(),
                "nodes": coords,
                "edges": [[int(u), int(v)] for u, v in G.edges()],
            }
        )
    return presets


def analyze_custom_graph(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute graph6, class predicates, all 25 Tier-1/Tier-2 invariants, and optional live claim audit."""
    num_nodes = int(payload.get("num_nodes", 0))
    if num_nodes < 0 or num_nodes > 40:
        raise ValueError("Graph Lab supports 0 to 40 vertices.")

    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    for edge in payload.get("edges", []):
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ValueError(f"Invalid edge entry: {edge!r}")
        u, v = int(edge[0]), int(edge[1])
        if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
            raise ValueError(f"Edge ({u}, {v}) out of range for {num_nodes} vertices.")
        if u == v:
            raise ValueError("Self-loops are not permitted in simple graphs.")
        G.add_edge(u, v)

    g6 = nx.to_graph6_bytes(G, header=False).decode("ascii").strip() if num_nodes >= 1 else ""
    named = identify_named_graph(G) if num_nodes >= 3 else None

    predicates = {
        cls_tok.removeprefix("CLASS_").lower(): bool(fn(G))
        for cls_tok, fn in PREDICATES.items()
    }
    connected_ok = bool(predicates.get("conn", False))

    invariants: dict[str, float | int | None] = {}
    if connected_ok:
        tier1 = compute_tier1(G)
        for k, val in tier1.items():
            invariants[k] = (
                round(val) if k in {"N", "M", "D_MAX", "D_MIN", "DIAM", "RAD", "MATCHING", "TRIANGLES"} else round(val, 6)
            )
        if num_nodes <= 18:
            tier2 = compute_tier2(G, timeout_sec=2.0)
            invariants.update(tier2)

    claim_eval: dict[str, Any] | None = None
    claim_raw = str(payload.get("claim", "")).strip()
    if claim_raw:
        spec = deterministic_english_to_spec(claim_raw)
        pred_fn = PREDICATES[spec.graph_class]
        matches_cls = bool(pred_fn(G))
        claim_eval = {
            "latex": to_latex(spec),
            "graph_class": spec.graph_class,
            "prefix_tokens": [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs),
            "predicate_match": matches_cls,
            "satisfied": True,
            "margin": 0.0,
            "margin_50dp": "0",
            "reason": "",
        }
        if not connected_ok:
            claim_eval["predicate_match"] = False
            claim_eval["reason"] = "Graph must be connected with at least 3 vertices to evaluate CROP conjectures."
        elif not matches_cls:
            claim_eval["reason"] = f"Precondition unmet: graph does not satisfy {spec.graph_class} (trivially vacuous)."
        else:
            eval_res = evaluate_batch(spec, [G], eps=1e-7)[0]
            if not eval_res.valid:
                claim_eval["reason"] = "Invariant domain or solver timeout prevented evaluating this formula on G."
            elif eval_res.is_counterexample:
                verdict = audit_counterexample(spec, G, eps=1e-9)
                claim_eval["satisfied"] = not verdict.verified
                claim_eval["margin"] = float(eval_res.margin)
                claim_eval["margin_50dp"] = verdict.margin_50dp if verdict.verified else f"{eval_res.margin:.6f}"
                claim_eval["reason"] = (
                    f"COUNTEREXAMPLE FOUND: LHS - RHS = {verdict.margin_50dp} (50-dp verified)."
                    if verdict.verified
                    else f"Near-violation (margin {eval_res.margin:.6e} within numerical tolerance)."
                )
            else:
                claim_eval["satisfied"] = True
                claim_eval["margin"] = float(eval_res.margin)
                claim_eval["reason"] = f"SATISFIED on {g6}: LHS - RHS = {eval_res.margin:+.6f} (slack {-eval_res.margin:+.6f})."

    return {
        "num_nodes": num_nodes,
        "num_edges": G.number_of_edges(),
        "graph6": g6,
        "famous_name": named.name if named is not None else None,
        "connected_ok": connected_ok,
        "predicates": predicates,
        "invariants": invariants,
        "claim_eval": claim_eval,
    }


def _make_handler(engine: CROPEngineState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return dict(json.loads(raw.decode("utf-8")))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/status":
                self._send_json(HTTPStatus.OK, engine.get_status())
                return

            if path == "/api/discoveries":
                logs = load_discovery_logs(engine.repo_root / "data" / "discoveries")
                metrics = load_metrics_jsonl(engine.repo_root / "checkpoints" / "selfplay" / "metrics.jsonl")
                targets_file = engine.repo_root / "data" / "open_conjectures" / "targets.json"
                targets = []
                if targets_file.exists():
                    targets = json.loads(targets_file.read_text(encoding="utf-8")).get("conjectures", [])
                self._send_json(HTTPStatus.OK, {"logs": logs, "metrics": metrics, "targets": targets})
                return

            if path == "/api/graph.png":
                qs = urllib.parse.parse_qs(parsed.query)
                g6 = qs.get("g6", [""])[0]
                if not g6:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing g6 query param"})
                    return
                try:
                    png_bytes = render_dark_graph_png(g6)
                    self._send_bytes(HTTPStatus.OK, "image/png", png_bytes)
                except (ValueError, nx.NetworkXError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/graph/presets":
                self._send_json(HTTPStatus.OK, {"presets": get_graph_presets()})
                return

            if path == "/api/discovery/sessions":
                self._send_json(HTTPStatus.OK, {"sessions": engine.discovery_manager.list_sessions()})
                return

            if path == "/api/discovery/session":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = qs.get("id", [""])[0]
                try:
                    self._send_json(HTTPStatus.OK, engine.discovery_manager.get_session(sid))
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            if path == "/api/discovery/report":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = qs.get("id", [""])[0] or None
                payload = engine.discovery_manager.get_report_payload(sid)
                data = json.dumps(payload, indent=2).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="crop_discovery_report.json"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/discovery/export_md":
                qs = urllib.parse.parse_qs(parsed.query)
                sid = qs.get("id", [""])[0] or None
                md_text = engine.discovery_manager.get_markdown_report(sid)
                data = md_text.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="crop_discovery_report.md"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            # Serve built static bundle from app/static/
            rel = path.lstrip("/") or "index.html"
            target = (engine.static_dir / rel).resolve()
            if not str(target).startswith(str(engine.static_dir.resolve())) or not target.is_file():
                target = engine.static_dir / "index.html"
            if not target.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "Frontend bundle not built in app/static/. Run npm run build in app/web/."},
                )
                return
            mime, _ = mimetypes.guess_type(str(target))
            self._send_bytes(HTTPStatus.OK, mime or "application/octet-stream", target.read_bytes())

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/ask":
                try:
                    body = self._read_json()
                    res = engine.handle_ask(body)
                    self._send_json(HTTPStatus.OK, res)
                except (DSLParseError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/ask-stream":
                try:
                    body = self._read_json()
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                def _emit(event_name: str, payload: dict[str, Any]) -> None:
                    chunk = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode()
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass

                try:
                    res = engine.handle_ask(body, on_progress=lambda ev: _emit("step", ev))
                    _emit("result", res)
                except (DSLParseError, ValueError, RuntimeError) as exc:
                    _emit("error", {"error": str(exc)})
                return

            if parsed.path == "/api/graph/analyze":
                try:
                    body = self._read_json()
                    res = analyze_custom_graph(body)
                    self._send_json(HTTPStatus.OK, res)
                except (DSLParseError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/discovery/start":
                try:
                    body = self._read_json()
                    snap = engine.discovery_manager.start_session(
                        minutes=float(body.get("minutes", 30.0)),
                        mode=str(body.get("mode", "research")),
                        allow_tier2=bool(body.get("allow_tier2", False)),
                        cooldown_ms=int(body.get("cooldown_ms", 15)),
                    )
                    self._send_json(HTTPStatus.OK, snap)
                except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/discovery/stop":
                try:
                    body = self._read_json()
                    snap = engine.discovery_manager.stop_session(str(body.get("session_id", "")))
                    self._send_json(HTTPStatus.OK, snap)
                except (KeyError, ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/discovery/delete":
                try:
                    body = self._read_json()
                    res = engine.discovery_manager.delete_session(str(body.get("session_id", "")))
                    self._send_json(HTTPStatus.OK, res)
                except (KeyError, ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path == "/api/load-weights":
                try:
                    body = self._read_json()
                    status = engine.load_weights(
                        math_weights=body.get("math_weights") or None,
                        narrator_weights=body.get("narrator_weights") or None,
                        controller_weights=body.get("controller_weights") or None,
                        chat_weights=body.get("chat_weights") or None,
                    )
                    self._send_json(HTTPStatus.OK, status)
                except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})

    return _Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
    *,
    auto_load: bool = False,
) -> tuple[ThreadingHTTPServer, CROPEngineState]:
    """Create a configured ThreadingHTTPServer for CROP UI."""
    engine = CROPEngineState(repo_root=repo_root, auto_load=auto_load)
    server = ThreadingHTTPServer((host, port), _make_handler(engine))
    return server, engine


def start_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Launch the CROP web UI server and optionally open the browser."""
    server, _ = create_server(host=host, port=port, auto_load=True)
    url = f"http://{host}:{port}"
    print(f"CROP Glassmorphic UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    start_server()
