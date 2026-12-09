"""End-to-end regression test for closed-loop self-play orchestrator (src/search/selfplay_orchestrator.py)."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.model.transformer import CROPModelConfig, CROPTransformer
from src.search.selfplay_orchestrator import SelfPlayOrchestrator

MODEL_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_20m.yaml"
SP_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "selfplay_loop.yaml"
TARGETS_PATH = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"


def test_selfplay_dry_run_one_epoch(tmp_path: Path) -> None:
    """CPU --dry-run --epochs 1 --samples 10 runs all 4 pillars cleanly."""
    with SP_CFG_PATH.open("r", encoding="utf-8") as f:
        sp_cfg = yaml.safe_load(f)

    model = CROPTransformer(CROPModelConfig.from_yaml(MODEL_CFG_PATH))
    disc_dir = tmp_path / "discoveries"
    ckpt_dir = tmp_path / "checkpoints"

    orch = SelfPlayOrchestrator(
        model=model,
        selfplay_cfg=sp_cfg,
        device="cpu",
        discoveries_dir=disc_dir,
        checkpoint_dir=ckpt_dir,
        targets_path=TARGETS_PATH,
    )
    summary = orch.run(epochs=1, samples_per_epoch=10, mode="benchmark", dry_run=True)

    assert summary["epochs_completed"] == 1
    ep = summary["summaries"][0]
    assert ep["candidates"] >= 10
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "metrics.jsonl").exists()
    assert (disc_dir / "proved.jsonl").exists() or (disc_dir / "disproved.jsonl").exists()
