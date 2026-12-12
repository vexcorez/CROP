"""Smoke integration test for unified single-run multi-brain training."""

from __future__ import annotations

from pathlib import Path

import torch

from src.model.transformer import CROPModelConfig, CROPTransformer
from src.train.unified_trainer import run_unified_training
from src.utils.telemetry import strip_compiled_prefix


def test_unified_training_dry_run(tmp_path: Path) -> None:
    """Verify unified trainer saves Controller, Chat, Math, and Narrator weights in one run."""
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = tmp_path / "unified"
    disc_dir = tmp_path / "discoveries"

    manifest = run_unified_training(
        selfplay_config_path=repo_root / "configs" / "selfplay_loop.yaml",
        model_config_path=repo_root / "configs" / "model_20m.yaml",
        checkpoint_dir=ckpt_dir,
        discoveries_dir=disc_dir,
        targets_path=repo_root / "data" / "open_conjectures" / "targets.json",
        dry_run=True,
        seed=42,
    )

    assert (ckpt_dir / "controller_weights.pt").exists()
    assert (ckpt_dir / "chat_weights.pt").exists()
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "narrator_weights.pt").exists()
    assert (ckpt_dir / "unified_manifest.json").exists()
    assert manifest["param_counts"]["total_params"] > 20_000_000

    # Ensure latest.pt holds the 20M Math Brain weights (never overwritten by narrator_latest.pt)
    latest_ckpt = torch.load(ckpt_dir / "latest.pt", map_location="cpu", weights_only=False)
    math_model = CROPTransformer(CROPModelConfig.from_yaml(repo_root / "configs" / "model_20m.yaml"))
    math_model.load_state_dict(strip_compiled_prefix(latest_ckpt["model_state_dict"]))
