"""Unit tests for the owner-locked two-way Antigravity & CROP Telegram bridge."""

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
        inbox_path=tmp_path / "inbox.jsonl",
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


def test_telegram_two_way_agent_and_crop_modes(tmp_path: Path) -> None:
    """Verify default agent dispatch, /pro, /crop, /mode persistence, and direct commands."""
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

    dispatched: list[tuple[str, str]] = []

    def _fake_dispatch(msg: str, model: str) -> tuple[bool, str]:
        dispatched.append((msg, model))
        return True, "conv_test_123"

    state_p = tmp_path / "tg.json"
    inbox_p = tmp_path / "inbox.jsonl"
    bot = CROPTelegramBot(
        _FakeClient(),
        state_path=state_p,
        inbox_path=inbox_p,
        discoveries_dir=disc_dir,
        leaderboard_path=lb_p,
        allowed_chat_id=42,
        router=_FakeRouter(),  # type: ignore[arg-type]
        agent_dispatcher=_fake_dispatch,
    )

    # Default mode='agent' sends plain text straight to Antigravity ConversationService
    ag_reply = bot.handle_message(42, "check colab progress and fix any error")
    assert "conv_test_123" in ag_reply
    assert dispatched[-1] == ("check colab progress and fix any error", "flash")
    assert "check colab progress" in inbox_p.read_text(encoding="utf-8")

    # /pro forces model='pro'
    pro_reply = bot.handle_message(42, "/pro audit the best theorem")
    assert "pro" in pro_reply and dispatched[-1] == ("audit the best theorem", "pro")

    # /crop always hits local ControllerRouter even while mode='agent'
    crop_direct = bot.handle_message(42, "/crop hello crop")
    assert "[CHAT]" in crop_direct and "Echo verified: hello crop" in crop_direct

    # /mode crop persists mode='crop' and routes plain text to ControllerRouter
    assert "crop" in bot.handle_message(42, "/mode crop").lower()
    assert json.loads(state_p.read_text(encoding="utf-8"))["mode"] == "crop"
    assert "[CHAT]" in bot.handle_message(42, "hello local")
    assert "agent" in bot.handle_message(42, "/mode agent").lower()

    st = bot.handle_message(42, "/status")
    assert "76.0/100" in st and "tested=100" in st

    top = bot.handle_message(42, "/top 1")
    assert "δ ≤ Δ" in top

    colab = bot.handle_message(42, "/colab")
    assert "04_crop_v3_gpu_max.ipynb" in colab

    stop = bot.handle_message(42, "/stop")
    assert "no active background job" in stop.lower()
