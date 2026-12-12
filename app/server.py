"""Lightweight local HTTP server and JSON API backing the CROP Glassmorphic Web UI."""

from __future__ import annotations

import io
import json
import mimetypes
import threading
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
import torch

from app.dashboard import load_discovery_logs, load_metrics_jsonl
from src.audit.hog_check import identify_named_graph
from src.chat.model import ChatBrain, ChatBrainTransformer, ChatConfig, ChatTokenizer
from src.controller.model import ControllerConfig, ControllerNet, ControllerTokenizer
from src.controller.router import ControllerRouter
from src.dsl.ast_nodes import DSLParseError
from src.language.engine import LocalLanguageBrain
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
                    break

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

    def handle_ask(self, payload: dict[str, Any]) -> dict[str, Any]:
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

        router = ControllerRouter(
            controller_model=use_ctrl,
            controller_tokenizer=self.controller_tokenizer,
            chat_brain=active_chat_brain,
            narrator_brain=NarratorBrain(model=use_nar, tokenizer=self.narrator_tokenizer, device=self.device),
            math_model=use_math,
            repo_root=self.repo_root,
        )
        return router.handle(raw_q, effort=effort, model_choice=model_choice)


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
