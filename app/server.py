"""Lightweight local HTTP server and JSON API backing the CROP Glassmorphic Web UI."""

from __future__ import annotations

import io
import json
import mimetypes
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from app.dashboard import load_discovery_logs, load_metrics_jsonl
from src.audit.hog_check import identify_named_graph
from src.audit.verify_all import verify_discoveries
from src.dsl.ast_nodes import DSLParseError
from src.dsl.generator import sample_random_inequality
from src.dsl.tokenizer import ast_hash, to_latex, to_prefix_tokens
from src.kernel.evaluator import build_screening_battery, evaluate_batch
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.translator import NarratorBrain
from src.narrator.vocab import NarratorTokenizer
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
    """Thread-safe container for loaded Math & Narrator weights and runtime paths."""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.math_model: CROPTransformer | None = None
        self.narrator_model: NarratorTransformer | None = None
        self.narrator_tokenizer = NarratorTokenizer()
        self.math_weights_path: str | None = None
        self.narrator_weights_path: str | None = None
        self.static_dir = self.repo_root / "app" / "static"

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
        return {
            "math_loaded": self.math_model is not None,
            "narrator_loaded": self.narrator_model is not None,
            "math_weights": self.math_weights_path,
            "narrator_weights": self.narrator_weights_path,
            "device": str(self.device),
            "math_params": self.math_model.count_parameters() if self.math_model else 19_823_255,
            "detected_checkpoints": self.scan_checkpoints(),
            "discovery_counts": {k: len(v) for k, v in logs.items()},
        }

    def load_weights(
        self,
        math_weights: str | None = None,
        narrator_weights: str | None = None,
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

        return self.get_status()

    def handle_ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_q = str(payload.get("question", "")).strip()
        if not raw_q:
            raise ValueError("Question cannot be empty.")

        effort = str(payload.get("effort", "Medium"))
        sims, gens = _EFFORT_BUDGET.get(effort, (64, 10))
        model_choice = str(payload.get("model", "crop-20m"))
        use_math = self.math_model if model_choice != "kernel-only" else None
        use_nar = self.narrator_model if model_choice != "kernel-only" else None

        # Extract optional @class tag
        detected_class = None
        clean_q = raw_q
        for tag, cls_tok in _CLASS_TAG_MAP.items():
            if tag in clean_q.lower():
                detected_class = cls_tok
                clean_q = clean_q.replace(tag, "").replace(tag.title(), "").strip()

        lower_q = clean_q.lower()
        if lower_q.startswith("/conjecture"):
            rng = np.random.default_rng(int(time.time() * 1000) % (2**31 - 1))
            battery = build_screening_battery(seed=42, target_size=64)
            cls_use = detected_class or "CLASS_CONN"
            cards = []
            for _ in range(5):
                spec = sample_random_inequality(rng, max_depth=3, allow_tier2=False, graph_class=cls_use)
                res = evaluate_batch(spec, battery, eps=1e-7)
                violations = sum(1 for r in res if r.valid and r.is_counterexample)
                cards.append(
                    {
                        "latex": to_latex(spec),
                        "prefix_tokens": [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs),
                        "graph_class": spec.graph_class,
                        "ast_hash": ast_hash(spec)[:12],
                        "screen_violations": violations,
                    }
                )
            elapsed = round(time.perf_counter() - t0, 2)
            lines = ["Generated 5 domain-safe graph conjectures and screened them on 64 canonical graphs:"]
            for idx, c in enumerate(cards, 1):
                status_txt = "UNBROKEN (candidate)" if c["screen_violations"] == 0 else f"Refuted on {c['screen_violations']} test graphs"
                lines.append(f"  {idx}. {' '.join(c['prefix_tokens'])}  —  {status_txt}")
            return {
                "status": "conjectures",
                "translator_source": "generator",
                "graph_class": cls_use,
                "latex": cards[0]["latex"],
                "prefix_tokens": cards[0]["prefix_tokens"],
                "spec_summary": f"Generated {len(cards)} conjectures for {cls_use}",
                "explanation": "\n".join(lines),
                "conjectures": cards,
                "thought_steps": [
                    f"Sampled 5 valid ASTs for {cls_use}",
                    "Screened each against 64 canonical graphs",
                    "Ranked unbroken vs refuted candidates",
                ],
                "elapsed_sec": elapsed,
            }

        if lower_q.startswith("/audit"):
            summary = verify_discoveries(
                self.repo_root / "data" / "discoveries",
                self.repo_root / "data" / "discoveries" / "verified",
            )
            elapsed = round(time.perf_counter() - t0, 2)
            return {
                "status": "audited",
                "translator_source": "isolated-worker",
                "graph_class": "ALL",
                "latex": r"\text{Zero-ML Subprocess Verification}",
                "prefix_tokens": [],
                "spec_summary": "Independent zero-ML subprocess verification complete",
                "explanation": (
                    f"Verified {summary['accepted_proved']} proofs and "
                    f"{summary['accepted_disproved']} counterexamples at 50-digit precision "
                    f"(rejected {summary['rejected']} invalid entries)."
                ),
                "audit_summary": summary,
                "thought_steps": [
                    "Spawned clean subprocess blocking torch/src.model",
                    "Replayed all symbolic proofs in ProofEnv",
                    "Recomputed counterexamples at 50-digit mpmath precision",
                ],
                "elapsed_sec": elapsed,
            }

        for cmd_prefix in ("/prove", "/disprove"):
            if lower_q.startswith(cmd_prefix):
                clean_q = clean_q[len(cmd_prefix) :].strip()
                break

        if detected_class and detected_class != "CLASS_CONN":
            # Inject class hint into phrasing if user used @tag
            hint = detected_class.replace("CLASS_", "").lower()
            if hint not in clean_q.lower():
                clean_q = f"For {hint} graphs, {clean_q}"

        brain = NarratorBrain(model=use_nar, tokenizer=self.narrator_tokenizer, device=self.device)
        res = brain.solve_english_question(
            clean_q,
            math_model=use_math,
            simulations=sims,
            max_generations=gens,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        steps = [
            f"Translated English to DSL ({res['translator_source']} parser)",
            "Screened canonical 64-graph battery",
        ]
        if res["status"] == "proved":
            steps.append(f"Closed symbolic proof in ProofEnv ({len(res.get('tactics', []))} steps)")
        elif res["status"] == "disproved":
            steps.append(f"Verified counterexample {res.get('graph6')} at 50-digit mpmath precision")
        else:
            steps.append(f"Ran CE-RL search & extremal bound probe ({effort} effort)")

        res["thought_steps"] = steps
        res["elapsed_sec"] = elapsed
        return res


def render_dark_graph_png(g6: str) -> bytes:
    """Render a canonical graph6 string into a dark-theme PNG buffer."""
    G = nx.from_graph6_bytes(g6.strip().encode("ascii"))
    named = identify_named_graph(G)
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=160)
    fig.patch.set_facecolor("#121118")
    ax.set_facecolor("#121118")

    pos = nx.spring_layout(G, seed=42) if G.number_of_nodes() > 6 else nx.circular_layout(G)
    nx.draw_networkx_edges(G, pos=pos, ax=ax, edge_color="#64748b", width=1.6, alpha=0.85)
    nx.draw_networkx_nodes(
        G,
        pos=pos,
        ax=ax,
        node_color="#8b5cf6",
        edgecolors="#ddd6fe",
        linewidths=1.2,
        node_size=360,
    )
    nx.draw_networkx_labels(G, pos=pos, ax=ax, font_color="#ffffff", font_size=8, font_weight="bold")
    title = f"{g6}  (n={G.number_of_nodes()}, m={G.number_of_edges()})"
    if named is not None:
        title += f"  •  {named.name}"
    ax.set_title(title, color="#e4e4e7", fontsize=9.5, pad=8)
    ax.axis("off")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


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

            if parsed.path == "/api/load-weights":
                try:
                    body = self._read_json()
                    status = engine.load_weights(
                        math_weights=body.get("math_weights") or None,
                        narrator_weights=body.get("narrator_weights") or None,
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
) -> tuple[ThreadingHTTPServer, CROPEngineState]:
    """Create a configured ThreadingHTTPServer for CROP UI."""
    engine = CROPEngineState(repo_root=repo_root)
    server = ThreadingHTTPServer((host, port), _make_handler(engine))
    return server, engine


def start_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Launch the CROP web UI server and optionally open the browser."""
    server, _ = create_server(host=host, port=port)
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
