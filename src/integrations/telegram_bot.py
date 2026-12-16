"""Two-way Antigravity & CROP remote bridge and notification client over Telegram."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from src.controller.model import ControllerConfig, ControllerNet, ControllerTokenizer
from src.controller.router import ControllerRouter
from src.dsl.ast_nodes import DSLParseError
from src.eval.benchmark_arena import evaluate_checkpoint
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.search.discover import _pretty_math_from_latex, run_discovery_loop
from src.train.evolve import run_evolve_loop
from src.utils.telemetry import strip_compiled_prefix

_COLAB_URL = "https://colab.research.google.com/github/vexcorez/CROP/blob/main/notebooks/04_crop_v3_gpu_max.ipynb"


def load_env_file(env_path: str | Path = ".env") -> dict[str, str]:
    """Parse KEY=VALUE entries from a local .env file without external dependencies."""
    env_map: dict[str, str] = {}
    p = Path(env_path)
    if not p.is_file():
        return env_map
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            env_map[k] = v
    return env_map


def resolve_telegram_config(env_path: str | Path = ".env") -> tuple[str, int | None]:
    """Return (bot_token, optional_allowed_chat_id) from .env or environment variables."""
    file_env = load_env_file(env_path)
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or file_env.get("TELEGRAM_BOT_TOKEN", "")
    raw_chat = os.environ.get("TELEGRAM_ALLOWED_CHAT_ID") or file_env.get("TELEGRAM_ALLOWED_CHAT_ID", "")
    allowed_id: int | None = None
    if raw_chat.strip():
        try:
            allowed_id = int(raw_chat.strip())
        except ValueError:
            allowed_id = None
    return token.strip(), allowed_id


def _disk_free_gb(drive_path: str) -> float | None:
    try:
        return round(shutil.disk_usage(drive_path).free / float(1024**3), 2)
    except OSError:
        return None


class TelegramClient:
    """Minimal stdlib HTTP client for Telegram Bot API long polling & messaging."""

    def __init__(self, token: str) -> None:
        self.token = token.strip()
        if not self.token:
            raise ValueError("Missing TELEGRAM_BOT_TOKEN")
        self._base = f"https://api.telegram.org/bot{self.token}"

    def _request(self, method: str, payload: dict[str, Any] | None = None, timeout: float = 35.0) -> dict[str, Any]:
        url = f"{self._base}/{method}"
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not body.get("ok"):
            raise RuntimeError(f"Telegram API error on {method}: {body}")
        return body

    def get_me(self) -> dict[str, Any]:
        return dict(self._request("getMe", {}, timeout=10.0).get("result", {}))

    def get_updates(self, offset: int | None = None, timeout: int = 25) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": int(timeout), "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = int(offset)
        res = self._request("getUpdates", payload, timeout=float(timeout) + 10.0).get("result", [])
        return list(res) if isinstance(res, list) else []

    def send_message(self, chat_id: int, text: str) -> None:
        """Send a message cleanly, splitting into <=3900-char chunks if needed."""
        msg = text.strip() or "(empty response)"
        chunks = [msg[i : i + 3900] for i in range(0, len(msg), 3900)]
        for part in chunks:
            try:
                self._request("sendMessage", {"chat_id": int(chat_id), "text": part}, timeout=15.0)
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError):
                return


def send_telegram_alert(
    text: str,
    *,
    env_path: str | Path = ".env",
    state_path: str | Path = "data/telegram_state.json",
) -> bool:
    """Push a proactive notification to the owner chat_id if bound and configured."""
    token, allowed_id = resolve_telegram_config(env_path)
    if not token:
        return False
    sp = Path(state_path)
    if allowed_id is None and sp.is_file():
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
            if st.get("allowed_chat_id") is not None:
                allowed_id = int(st["allowed_chat_id"])
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            allowed_id = None
    if allowed_id is None:
        return False
    TelegramClient(token).send_message(allowed_id, text)
    return True


def dispatch_to_antigravity(
    user_text: str,
    *,
    model: str = "flash",
    env_map: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Create an Antigravity agent conversation via ConversationService for a Telegram message."""
    src = env_map if env_map is not None else os.environ
    ls_addr = str(src.get("ANTIGRAVITY_LS_ADDRESS", "")).strip()
    csrf = str(src.get("ANTIGRAVITY_CSRF_TOKEN", "")).strip()
    proj_id = str(src.get("ANTIGRAVITY_PROJECT_ID", "")).strip()

    if not ls_addr or not csrf:
        return False, "ANTIGRAVITY_LS_ADDRESS / ANTIGRAVITY_CSRF_TOKEN unavailable in daemon environment."

    url = f"http://{ls_addr}/product.v1.ConversationService/CreateConversation"
    prompt_text = (
        "The project owner just sent this message from Telegram (@alawillmbot):\n"
        f"{user_text}\n\n"
        "Work in d:\\Awen to answer or carry out the request, then ALWAYS send your concise final reply back "
        "to the owner's phone via:\n"
        ".\\.venv\\Scripts\\python.exe -c \"from src.integrations.telegram_bot import send_telegram_alert; "
        "send_telegram_alert('YOUR MESSAGE')\""
    )
    payload: dict[str, Any] = {
        "title": f"Telegram: {user_text[:48]}",
        "model": model,
        "tags": ["telegram"],
        "prompt": [{"text": prompt_text}],
    }
    if proj_id:
        payload["projectId"] = proj_id

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        conv_id = str((body.get("conversation") or {}).get("id", "unknown"))
        return True, conv_id
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        return False, str(exc)


class CROPTelegramBot:
    """Owner-locked two-way command & Antigravity agent router over Telegram."""

    def __init__(
        self,
        client: Any,
        *,
        state_path: str | Path = "data/telegram_state.json",
        inbox_path: str | Path = "data/telegram_inbox.jsonl",
        weights_path: str | Path = "checkpoints/latest.pt",
        model_config_path: str | Path = "configs/model_20m.yaml",
        discoveries_dir: str | Path = "data/discoveries",
        leaderboard_path: str | Path = "benchmarks/arena_leaderboard.jsonl",
        bench_path: str | Path = "benchmarks/crop_bench_v1.json",
        allowed_chat_id: int | None = None,
        router: ControllerRouter | None = None,
        agent_dispatcher: Callable[[str, str], tuple[bool, str]] | None = None,
    ) -> None:
        self.client = client
        self.state_path = Path(state_path)
        self.inbox_path = Path(inbox_path)
        self.weights_path = Path(weights_path)
        self.model_config_path = Path(model_config_path)
        self.discoveries_dir = Path(discoveries_dir)
        self.leaderboard_path = Path(leaderboard_path)
        self.bench_path = Path(bench_path)

        self.allowed_chat_id: int | None = allowed_chat_id
        self.mode: str = "agent"
        self._load_state()
        self._router: ControllerRouter | None = router
        self._agent_dispatcher = agent_dispatcher or (lambda txt, mdl: dispatch_to_antigravity(txt, model=mdl))
        self._job_lock = threading.Lock()
        self._active_job_name: str | None = None
        self._active_stop_event: threading.Event | None = None

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.allowed_chat_id is None and data.get("allowed_chat_id") is not None:
                self.allowed_chat_id = int(data["allowed_chat_id"])
            if data.get("mode") in {"agent", "crop"}:
                self.mode = str(data["mode"])
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        payload = {"allowed_chat_id": self.allowed_chat_id, "mode": self.mode}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _log_inbox(self, chat_id: int, mode: str, text: str) -> None:
        try:
            self.inbox_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "chat_id": int(chat_id),
                "mode": mode,
                "text": text,
            }
            with self.inbox_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            return

    def _get_router(self) -> ControllerRouter:
        if self._router is not None:
            return self._router
        device = torch.device("cpu")
        math_model: CROPTransformer | None = None
        if self.weights_path.is_file():
            cfg = CROPModelConfig.from_yaml(self.model_config_path)
            math_model = CROPTransformer(cfg).to(device)
            raw = torch.load(self.weights_path, map_location=device, weights_only=False)
            state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
            math_model.load_state_dict(strip_compiled_prefix(state))
            math_model.eval()
        ctrl_model: ControllerNet | None = None
        ctrl_tok = ControllerTokenizer()
        ctrl_w = self.weights_path.parent / "controller_weights.pt"
        if ctrl_w.is_file():
            ctrl_model = ControllerNet(ControllerConfig(vocab_size=ctrl_tok.vocab_size)).to(device)
            ctrl_model.load_state_dict(strip_compiled_prefix(torch.load(ctrl_w, map_location=device, weights_only=True)))
        self._router = ControllerRouter(
            controller_model=ctrl_model,
            controller_tokenizer=ctrl_tok,
            math_model=math_model,
        )
        return self._router

    def _format_status(self) -> str:
        lines = [f"CROP + Antigravity Live Status (mode={self.mode})"]
        with self._job_lock:
            lines.append(f"- Active background job: {self._active_job_name or 'idle'}")

        if self.leaderboard_path.is_file():
            rows = [
                json.loads(ln)
                for ln in self.leaderboard_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if rows:
                last = rows[-1]
                ev = last.get("candidate_eval", {})
                lines.append(
                    f"- Latest Champion Score: {last.get('champion_score_after', '?')}/100 "
                    f"(cycles logged: {len(rows)}, last cycle: {last.get('decision', '?')}, "
                    f"gate={'PASS' if ev.get('passed_hard_gates') else ev.get('collapse_flags')})"
                )
        rep_path = self.discoveries_dir / "discovery_report.json"
        if rep_path.is_file():
            try:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                rs = rep.get("run_summary", {})
                lines.append(
                    f"- Last discovery cycle: tested={rs.get('candidates_tested', 0)}, "
                    f"proved={rs.get('proved', 0)}, disproved={rs.get('disproved', 0)}, open={rs.get('open_created', 0)}"
                )
            except (OSError, json.JSONDecodeError):
                pass

        master_p = self.discoveries_dir / "discoveries_master_log.jsonl"
        if master_p.is_file():
            try:
                n_lines = sum(1 for _ in master_p.open("rb"))
                lines.append(f"- Master discovery log: {n_lines} total records")
            except OSError:
                pass

        c_free = _disk_free_gb("C:/")
        d_free = _disk_free_gb("D:/")
        lines.append(f"- Disk free: C:={c_free} GB | D:={d_free} GB")
        if c_free is not None and c_free < 1.0:
            lines.append("Warning: C: is critically low — free ~2-5 GB if Chrome/Colab stalls.")
        return "\n".join(lines)

    def _format_top(self, limit: int = 5) -> str:
        n = max(1, min(12, limit))
        rep_path = self.discoveries_dir / "discovery_report.json"
        if rep_path.is_file():
            try:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                ranked = rep.get("top_noteworthy_discoveries", [])[:n]
                if ranked:
                    out = [f"Top {len(ranked)} Discoveries:"]
                    for i, rec in enumerate(ranked, 1):
                        st = str(rec.get("status", "")).upper()
                        sc = float(rec.get("interestingness_score", 0.0))
                        lit_tag = str((rec.get("novelty") or {}).get("novelty_tag", ""))
                        pretty = _pretty_math_from_latex(str(rec.get("latex", "")))
                        tag = f" | {lit_tag}" if lit_tag else ""
                        out.append(f"{i}. [{st}{tag} | {sc:.1f}] {pretty}")
                    return "\n".join(out)
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass
        return "No ranked discoveries found yet in discovery_report.json."

    def _start_background(self, chat_id: int, job_name: str, worker: Any) -> str:
        stop_ev = threading.Event()
        with self._job_lock:
            if self._active_job_name is not None:
                return f"Busy: '{self._active_job_name}' is already running. Send /stop first."
            self._active_job_name = job_name
            self._active_stop_event = stop_ev

        def _runner() -> None:
            try:
                msg = worker(stop_ev)
                self.client.send_message(chat_id, msg)
            except Exception as exc:  # noqa: BLE001 - report background job errors cleanly to owner
                self.client.send_message(chat_id, f"Job '{job_name}' failed: {exc}")
            finally:
                with self._job_lock:
                    self._active_job_name = None
                    self._active_stop_event = None

        threading.Thread(target=_runner, daemon=True).start()
        return f"Started '{job_name}' in background. Send /status anytime or /stop to halt it."

    def _run_crop_router(self, query: str) -> str:
        try:
            res = self._get_router().handle(query)
        except (DSLParseError, ValueError, RuntimeError) as exc:
            return f"CROP error: {exc}"
        route = res.get("route", "GRAPH_MATH")
        stmt = res.get("spec_summary", "")
        expl = res.get("explanation", "")
        return f"[{route}] {stmt}\n\n{expl}".strip()

    def _run_antigravity_dispatch(self, chat_id: int, prompt_text: str, model: str) -> str:
        self._log_inbox(chat_id, f"agent:{model}", prompt_text)
        ok, detail = self._agent_dispatcher(prompt_text, model)
        if ok:
            return f"Sent to Antigravity ({model}, conversation {detail}). I'll message you back here as soon as it's done!"
        return f"Could not reach Antigravity ConversationService ({detail}). Use /crop <question> or /status meanwhile."

    def handle_message(self, chat_id: int, text: str) -> str:
        """Process one incoming Telegram message and return the response string."""
        raw = (text or "").strip()
        if not raw:
            return "Send a command (/help) or message me anything."

        if self.allowed_chat_id is None:
            self.allowed_chat_id = int(chat_id)
            self._save_state()
        elif int(chat_id) != int(self.allowed_chat_id):
            return "Unauthorized: this CROP bot is locked to its owner."

        parts = raw.split()
        cmd = parts[0].lower().split("@", 1)[0]

        if cmd in {"/start", "/help"}:
            return (
                f"CROP + Antigravity Two-Way Bridge connected (owner locked, default mode: {self.mode}).\n\n"
                "Chat Directly With Me (Antigravity):\n"
                "- Any plain message goes straight to Antigravity to run tasks & reply here!\n"
                "- /agent <msg> — Send task to Antigravity (fast)\n"
                "- /pro <msg> — Send complex coding/research task to Antigravity (pro)\n"
                "- /mode [agent|crop] — Switch plain-text default between Antigravity & CROP\n\n"
                "Direct CROP Controls:\n"
                "- /crop <question> — Ask CROP's local math/chat brain directly\n"
                "- /status — Champion score, active job, log counts & disk space\n"
                "- /top [N] — Top N verified proofs & sharp open conjectures\n"
                "- /bench — Run CROP-Bench v1 on latest.pt\n"
                "- /discover [mins] — Launch local discovery session\n"
                "- /evolve [hours] — Launch local AFK evolve session\n"
                "- /stop — Stop active background job\n"
                "- /colab — Get 1-click Colab GPU notebook URL"
            )

        if cmd == "/mode":
            if len(parts) > 1 and parts[1].lower() in {"agent", "crop"}:
                self.mode = parts[1].lower()
                self._save_state()
                return f"Default plain-text mode set to: {self.mode}"
            return f"Current mode: {self.mode}. Usage: /mode agent or /mode crop"

        if cmd in {"/agent", "/pro"}:
            body = raw.split(None, 1)[1].strip() if len(parts) > 1 else ""
            if not body:
                return f"Usage: {cmd} <instruction or message>"
            return self._run_antigravity_dispatch(chat_id, body, model="pro" if cmd == "/pro" else "flash")

        if cmd == "/crop":
            body = raw.split(None, 1)[1].strip() if len(parts) > 1 else ""
            if not body:
                return "Usage: /crop <math question or chat>"
            return self._run_crop_router(body)

        if cmd == "/status":
            return self._format_status()

        if cmd == "/top":
            lim = 5
            if len(parts) > 1:
                try:
                    lim = int(parts[1])
                except ValueError:
                    lim = 5
            return self._format_top(lim)

        if cmd == "/colab":
            c_free = _disk_free_gb("C:/")
            note = f" (C: free={c_free} GB)" if c_free is not None else ""
            return f"Open CROP v3 GPU Max notebook directly in Google Colab:\n{_COLAB_URL}{note}"

        if cmd == "/stop":
            with self._job_lock:
                if self._active_job_name is None or self._active_stop_event is None:
                    return "No active background job to stop."
                self._active_stop_event.set()
                return f"Stop signal sent to '{self._active_job_name}'."

        if cmd == "/bench":
            def _do_bench(_stop: threading.Event) -> str:
                res = evaluate_checkpoint(
                    self.weights_path if self.weights_path.is_file() else None,
                    bench_path=self.bench_path,
                    model_config_path=self.model_config_path,
                )
                pl = res["pillars"]
                gate = "PASS" if res["passed_hard_gates"] else ",".join(res["collapse_flags"])
                return (
                    f"CROP-Bench v1 Result: {res['total_score']:.2f}/100 (Gate: {gate})\n"
                    f"- Proofs: {pl['proof_depth']['score']}/30 ({pl['proof_depth']['solved']}/{pl['proof_depth']['total']})\n"
                    f"- CE Hunting: {pl['ce_hunting']['score']}/25 ({pl['ce_hunting']['refuted']}/{pl['ce_hunting']['total']})\n"
                    f"- Value Cal: {pl['value_calibration']['score']}/20 ({pl['value_calibration']['accuracy']:.0%})\n"
                    f"- Diversity: {pl['conjecture_diversity']['score']}/15 ({pl['conjecture_diversity']['unique']} unique)"
                )

            return self._start_background(chat_id, "bench", _do_bench)

        if cmd == "/discover":
            mins = 20.0
            if len(parts) > 1:
                try:
                    mins = max(0.5, min(180.0, float(parts[1].rstrip("m"))))
                except ValueError:
                    mins = 20.0

            def _do_disc(stop_ev: threading.Event) -> str:
                s = run_discovery_loop(
                    minutes=mins,
                    mode="research",
                    discoveries_dir=self.discoveries_dir,
                    weights_path=self.weights_path,
                    model_config_path=self.model_config_path,
                    stop_event=stop_ev,
                    verbose=False,
                )
                return (
                    f"Discovery finished ({s.get('elapsed_sec', 0)}s):\n"
                    f"Tested={s.get('candidates_tested', 0)}, Proved={s.get('proved', 0)}, "
                    f"Disproved={s.get('disproved', 0)}, Open={s.get('open_created', 0)}"
                )

            return self._start_background(chat_id, f"discover({mins:.1f}m)", _do_disc)

        if cmd == "/evolve":
            hrs = 2.0
            if len(parts) > 1:
                try:
                    hrs = max(0.05, min(12.0, float(parts[1].rstrip("h"))))
                except ValueError:
                    hrs = 2.0

            def _do_evo(_stop: threading.Event) -> str:
                res = run_evolve_loop(
                    hours=hrs,
                    cycle_minutes=45.0,
                    weights_path=self.weights_path,
                    model_config_path=self.model_config_path,
                    discoveries_dir=self.discoveries_dir,
                    bench_path=self.bench_path,
                    verbose=False,
                )
                fc = res["final_champion_eval"]
                return (
                    f"Evolve finished ({res['cycles_completed']} cycles): "
                    f"Champion={fc['total_score']}/100, promoted={res['promoted']}, rejected={res['rejected']}"
                )

            return self._start_background(chat_id, f"evolve({hrs:.1f}h)", _do_evo)

        if self.mode == "agent":
            return self._run_antigravity_dispatch(chat_id, raw, model="flash")
        return self._run_crop_router(raw)

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        """Poll Telegram updates until stopped."""
        me = self.client.get_me()
        username = me.get("username", "bot")
        print(f"[telegram] Connected as @{username} (owner={self.allowed_chat_id or 'unbound'}, mode={self.mode})")
        offset: int | None = None
        while not (stop_event is not None and stop_event.is_set()):
            try:
                updates = self.client.get_updates(offset=offset, timeout=25)
                for upd in updates:
                    offset = int(upd["update_id"]) + 1
                    msg = upd.get("message") or {}
                    text = msg.get("text")
                    chat = msg.get("chat") or {}
                    chat_id = chat.get("id")
                    if chat_id is None or not isinstance(text, str):
                        continue
                    reply = self.handle_message(int(chat_id), text)
                    self.client.send_message(int(chat_id), reply)
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                print(f"[telegram] transient poll error: {exc}")
                time.sleep(3.0)


def run_telegram_bot(
    *,
    env_path: str | Path = ".env",
    state_path: str | Path = "data/telegram_state.json",
    weights_path: str | Path = "checkpoints/latest.pt",
    model_config_path: str | Path = "configs/model_20m.yaml",
    discoveries_dir: str | Path = "data/discoveries",
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
) -> None:
    """Entry point for `crop telegram` CLI command."""
    token, allowed_id = resolve_telegram_config(env_path)
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN not found in .env or environment variables.")
    bot = CROPTelegramBot(
        TelegramClient(token),
        state_path=state_path,
        weights_path=weights_path,
        model_config_path=model_config_path,
        discoveries_dir=discoveries_dir,
        bench_path=bench_path,
        allowed_chat_id=allowed_id,
    )
    bot.run_forever()
