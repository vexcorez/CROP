"""Integration test for synthetic data generation and 2-step CPU pre-training dry run."""

from __future__ import annotations

import math
from pathlib import Path

from src.data.synthetic_factory import build_synthetic_dataset
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.train.pretrain import run_pretrain
from src.utils.telemetry import load_checkpoint

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_20m.yaml"


def test_synthetic_200_and_dryrun_pretrain(tmp_path: Path) -> None:
    """Generate 200 synthetic samples, run 2-step CPU pretrain, and reload checkpoint."""
    data_file = tmp_path / "pretrain_200.pt"
    ds = build_synthetic_dataset(num_samples=200, seed=42, out_path=data_file)
    assert data_file.exists()
    assert len(ds["lm_samples"]) > 0
    assert len(ds["prove_samples"]) > 0
    assert len(ds["edge_samples"]) > 0

    ckpt_dir = tmp_path / "ckpts"
    weights_file = tmp_path / "crop_v0.pt"
    summary = run_pretrain(
        config_path=CONFIG_PATH,
        data_path=data_file,
        checkpoint_dir=ckpt_dir,
        out_weights=weights_file,
        dry_run=True,
        steps=2,
        batch_size=4,
    )

    assert summary["final_step"] == 2
    assert math.isfinite(summary["last_metrics"]["total_loss"])
    assert weights_file.exists()
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "metrics.jsonl").exists()

    # Verify clean reload from saved checkpoint
    reloaded = CROPTransformer(CROPModelConfig.from_yaml(CONFIG_PATH))
    info = load_checkpoint(ckpt_dir / "latest.pt", reloaded, map_location="cpu")
    assert info["step"] == 2
