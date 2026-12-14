"""Tests for autonomous idle discovery loop and `crop discover` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

from src.cli import main as cli_main
from src.search.discover import run_discovery_loop


def test_run_discovery_loop_and_cli(tmp_path: Path, capsys) -> None:
    """Verify autonomous discovery mines valid conjectures, persists JSONL logs, and passes CLI run."""
    disc_dir = tmp_path / "discoveries"
    summary = run_discovery_loop(
        minutes=1.0,
        max_candidates=3,
        discoveries_dir=disc_dir,
        weights_path=None,
        simulations=16,
        ce_generations=2,
        seed=42,
        verbose=False,
    )
    assert summary["candidates_tested"] == 3
    assert summary["proved"] + summary["disproved"] + summary["open_created"] == 3
    assert (disc_dir).is_dir()

    rc = cli_main(
        [
            "discover",
            "--max-candidates",
            "2",
            "--minutes",
            "1",
            "--discoveries-dir",
            str(disc_dir),
            "--weights",
            "nonexistent.pt",
            "--simulations",
            "16",
            "--ce-generations",
            "2",
            "--seed",
            "99",
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["candidates_tested"] == 2
