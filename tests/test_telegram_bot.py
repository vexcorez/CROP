"""Unit tests for the owner-locked CROP Telegram remote bridge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.integrations.telegram_bot import CROPTelegramBot, load_env_file


class _FakeClient:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []

    def send_message(self, chat_id: int, text: str) -> None:
        self.sent.append((chat_id, text))


class _FakeRouter:
    def handle(self, text: str) -> dict[str, Any]:
        return {
            "route": "CHAT",
            "spec_summary": "Conversation",
            "explanation": f"Echo verified: {text}",
        }


def test_env_loader_and_owner_lock(tmp_path: Path) -> None:
    """Verify .env parsing, first-sender owner binding, and unauthorized sender rejection."""
    env_p = tmp_path / ".env"
    env_p.write_text("# comment\nTELEGRAM_BOT_TOKEN=fake_tok_123\n", encoding="utf-8")
    parsed = load_env_file(env_p)
    assert parsed["TELEGRAM_BOT_TOKEN"] == "fake_tok_123"

    state_p = tmp_path / "tg_state.json"
    bot = CROPTelegramBot(
        _FakeClient(),
        state_path=state_p,
        discoveries_dir=tmp_path,
        leaderboard_path=tmp_path / "lb.jsonl",
        router=_FakeRouter(),  # type: ignore[arg-type]
    )

    welcome = bot.handle_message(1001, "/start")
    assert "owner locked" in welcome.lower()
    assert bot.allowed_chat_id == 1001
    assert json.loads(state_p.read_text(encoding="utf-8"))["allowed_chat_id"] == 1001

    unauth = bot.handle_message(9999, "/status")
    assert "unauthorized" in unauth.lower()


def test_telegram_commands_and_chat(tmp_path: Path) -> None:
    """Verify /status, /top, /colab, /stop, and plain-text routing work cleanly."""
    lb_p = tmp_path / "arena_leaderboard.jsonl"
    lb_p.write_text(
        json.dumps(
            {
                "cycle": 1,
                "decision": "PROMOTED",
                "champion_score_after": 76.0,
                "candidate_eval": {"passed_hard_gates": True, "collapse_flags": []},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    disc_dir = tmp_path / "discoveries"
    disc_dir.mkdir(parents=True, exist_ok=True)
    (disc_dir / "discovery_report.json").write_text(
        json.dumps(
            {
                "run_summary": {"candidates_tested": 100, "proved": 10, "disproved": 70, "open_created": 20},
                "top_noteworthy_discoveries": [
                    {
                        "status": "proved",
                        "interestingness_score": 95.0,
                        "latex": r"\delta \le \Delta",
                        "novelty": {"novelty_tag": "KNOWN"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    bot = CROPTelegramBot(
        _FakeClient(),
        state_path=tmp_path / "tg.json",
        discoveries_dir=disc_dir,
        leaderboard_path=lb_p,
        allowed_chat_id=42,
        router=_FakeRouter(),  # type: ignore[arg-type]
    )

    st = bot.handle_message(42, "/status")
    assert "76.0/100" in st
    assert "candidates" not in st or "tested=100" in st

    top = bot.handle_message(42, "/top 1")
    assert "δ ≤ Δ" in top

    colab = bot.handle_message(42, "/colab")
    assert "04_crop_v3_gpu_max.ipynb" in colab

    stop = bot.handle_message(42, "/stop")
    assert "no active background job" in stop.lower()

    chat = bot.handle_message(42, "hello crop")
    assert "[CHAT]" in chat
    assert "Echo verified: hello crop" in chat
