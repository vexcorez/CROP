"""Deterministic seeding, full-state checkpointing, and optional webhook alerts."""

from __future__ import annotations

import json
import os
import random
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_deterministic_seeds(seed: int) -> None:
    """Set deterministic seeds across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    step: int = 0,
    epoch: int = 0,
    extra: dict[str, Any] | None = None,
    update_latest: bool = True,
) -> Path:
    """Atomically save model, optimizer, scheduler, and RNG states to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "step": int(step),
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "extra": extra or {},
    }

    tmp_path = target.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)

    # Also update a sibling latest.pt pointer copy when saving step/epoch checkpoints
    if update_latest and target.name != "latest.pt" and "narrator" not in target.name:
        latest_path = target.parent / "latest.pt"
        tmp_latest = target.parent / "latest.pt.tmp"
        torch.save(payload, tmp_latest)
        os.replace(tmp_latest, latest_path)

    return target


def strip_compiled_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip '_orig_mod.' prefix added by torch.compile() if present."""
    if not any(k.startswith("_orig_mod.") for k in state_dict):
        return state_dict
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load checkpoint and restore model, optimizer, scheduler, and RNG states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    state = strip_compiled_prefix(ckpt["model_state_dict"])
    target_model = getattr(model, "_orig_mod", model)
    target_model.load_state_dict(state)

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if restore_rng and "rng_state" in ckpt:
        rng = ckpt["rng_state"]
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("torch") is not None:
            t_state = rng["torch"]
            if isinstance(t_state, torch.Tensor):
                t_state = t_state.cpu().to(dtype=torch.uint8)
            torch.set_rng_state(t_state)
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            cuda_states = [
                s.cpu().to(dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
                for s in rng["cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)

    return {
        "step": int(ckpt.get("step", 0)),
        "epoch": int(ckpt.get("epoch", 0)),
        "extra": ckpt.get("extra", {}),
    }


def resolve_resume_path(checkpoint_dir: str | Path, resume_arg: str | None) -> Path | None:
    """Resolve '--resume latest' or an explicit checkpoint path, returning None if absent."""
    if not resume_arg:
        return None
    if resume_arg.lower() == "latest":
        cdir = Path(checkpoint_dir)
        if not cdir.exists():
            return None
        latest = cdir / "latest.pt"
        if latest.exists():
            return latest
        pts = sorted(
            (p for p in cdir.glob("*.pt") if p.name.startswith(("step_", "epoch_"))),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return pts[0] if pts else None
    p = Path(resume_arg)
    return p if p.exists() else None


def _post_webhook_sync(url: str, body: bytes) -> None:
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0):
            pass
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        # Alerts must never crash or block training/search runs
        return


def notify_webhook(
    event: str,
    payload: dict[str, Any],
    webhook_url: str | None = None,
    wait: bool = False,
) -> bool:
    """Send a non-blocking JSON webhook alert if CROP_WEBHOOK_URL (or webhook_url) is set."""
    url = webhook_url if webhook_url is not None else os.environ.get("CROP_WEBHOOK_URL", "")
    url = url.strip()
    if not url:
        return False

    body = json.dumps({"event": event, "payload": payload}).encode("utf-8")
    thread = threading.Thread(target=_post_webhook_sync, args=(url, body), daemon=True)
    thread.start()
    if wait:
        thread.join(timeout=6.0)
    return True
