"""Unified single-run training pipeline for all 4 custom CROP AI brains.

Trains in one sequential run under one checkpoint directory:
1. ControllerNet (`controller_weights.pt`) — Domain & Hybrid Firewall Router
2. ChatBrainTransformer (`chat_weights.pt`) — Conversational & Grounded Concept Tutor
3. 20M Math Brain + NarratorTransformer (`latest.pt` + `narrator_weights.pt`) — Closed-Loop Self-Play
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.chat.model import (
    ChatBrainTransformer,
    ChatConfig,
    ChatTokenizer,
    build_chat_training_pairs,
)
from src.controller.dataset import build_controller_dataset
from src.controller.model import (
    ControllerConfig,
    ControllerNet,
    ControllerTokenizer,
)
from src.language.train_lora import DEFAULT_BASE_MODEL, train_lora_language_brain
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.vocab import NarratorTokenizer
from src.search.selfplay_orchestrator import SelfPlayOrchestrator
from src.utils.telemetry import set_deterministic_seeds, strip_compiled_prefix


def _pad_ids(seqs: list[list[int]], pad_id: int = 0) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def train_controller_brain(
    *,
    device: torch.device,
    epochs: int = 8,
    num_per_class: int = 300,
    batch_size: int = 64,
    lr: float = 4e-4,
    seed: int = 42,
    use_amp: bool = False,
) -> tuple[ControllerNet, dict[str, float]]:
    """Train ControllerNet on balanced 5-class routing examples with held-out validation."""
    tok = ControllerTokenizer()
    cfg = ControllerConfig(vocab_size=tok.vocab_size)
    model = ControllerNet(cfg).to(device)
    records = build_controller_dataset(num_per_class=num_per_class, seed=seed)

    split = max(1, int(0.85 * len(records)))
    train_rec = records[:split]
    val_rec = records[split:] if split < len(records) else records[:20]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    last_loss = 0.0

    for _ in range(epochs):
        model.train()
        rng.shuffle(train_rec)
        losses: list[float] = []
        for i in range(0, len(train_rec), batch_size):
            chunk = train_rec[i : i + batch_size]
            x = _pad_ids([r["input_ids"] for r in chunk], pad_id=tok.pad_id).to(device)
            y = torch.tensor([r["label"] for r in chunk], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.compute_loss(x, y)
            else:
                loss = model.compute_loss(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
        if losses:
            last_loss = float(np.mean(losses))

    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(val_rec), batch_size):
            chunk = val_rec[i : i + batch_size]
            x = _pad_ids([r["input_ids"] for r in chunk], pad_id=tok.pad_id).to(device)
            y = torch.tensor([r["label"] for r in chunk], dtype=torch.long, device=device)
            preds = torch.argmax(model(x), dim=-1)
            correct += int((preds == y).sum().item())
    val_acc = correct / max(1, len(val_rec))
    return model, {"loss": last_loss, "val_accuracy": val_acc}


def train_chat_brain(
    *,
    device: torch.device,
    epochs: int = 8,
    repeats: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
    use_amp: bool = False,
) -> tuple[ChatBrainTransformer, dict[str, float]]:
    """Train ChatBrainTransformer on conversational greetings, grounded math concepts, and receipt intros."""
    tok = ChatTokenizer()
    cfg = ChatConfig(vocab_size=tok.vocab_size)
    model = ChatBrainTransformer(cfg).to(device)
    pairs = build_chat_training_pairs(seed=seed, repeats=repeats)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    last_loss = 0.0

    for _ in range(epochs):
        model.train()
        rng.shuffle(pairs)
        losses: list[float] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            src = _pad_ids([p["src_ids"] for p in chunk], pad_id=tok.pad_id).to(device)
            tgt = _pad_ids([p["tgt_ids"] for p in chunk], pad_id=tok.pad_id).to(device)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.compute_loss(src, tgt)
            else:
                loss = model.compute_loss(src, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))
        if losses:
            last_loss = float(np.mean(losses))

    model.eval()
    return model, {"loss": last_loss, "num_pairs": float(len(pairs))}


def run_unified_training(
    *,
    selfplay_config_path: str | Path = "configs/selfplay_loop.yaml",
    model_config_path: str | Path = "configs/model_20m.yaml",
    weights_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints/unified",
    discoveries_dir: str | Path = "data/discoveries",
    targets_path: str | Path = "data/open_conjectures/targets.json",
    controller_epochs: int = 8,
    chat_epochs: int = 8,
    selfplay_epochs: int = 3,
    max_wall_minutes: float | None = 60.0,
    resume: str | None = "latest",
    skip_selfplay: bool = False,
    train_lora_language: bool = False,
    lora_base_model: str = DEFAULT_BASE_MODEL,
    lora_epochs: int = 3,
    lora_samples: int = 1600,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run unified single-pipeline training for Controller, Chat, Narrator, and 20M Math brains."""
    set_deterministic_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with Path(selfplay_config_path).open("r", encoding="utf-8") as f:
        sp_cfg = yaml.safe_load(f)
    use_amp = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and sp_cfg.get("selfplay", sp_cfg).get("precision", "bfloat16") == "bfloat16"
    )

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Controller Brain
    ctrl_model, ctrl_metrics = train_controller_brain(
        device=device,
        epochs=2 if dry_run else controller_epochs,
        num_per_class=20 if dry_run else 300,
        batch_size=8 if dry_run else 64,
        seed=seed,
        use_amp=use_amp,
    )
    ctrl_path = ckpt_dir / "controller_weights.pt"
    torch.save(ctrl_model.state_dict(), ctrl_path)

    # 2. Chat & Concept Tutor Brain
    chat_model, chat_metrics = train_chat_brain(
        device=device,
        epochs=2 if dry_run else chat_epochs,
        repeats=2 if dry_run else 12,
        batch_size=8 if dry_run else 32,
        seed=seed,
        use_amp=use_amp,
    )
    chat_path = ckpt_dir / "chat_weights.pt"
    torch.save(chat_model.state_dict(), chat_path)

    # 3. 20M Math Brain + Narrator Brain (closed-loop self-play)
    m_cfg = CROPModelConfig.from_yaml(model_config_path)
    math_model = CROPTransformer(m_cfg).to(device)
    if weights_path is not None and Path(weights_path).exists():
        raw = torch.load(Path(weights_path), map_location=device, weights_only=False)
        state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        math_model.load_state_dict(strip_compiled_prefix(state))

    nar_tok = NarratorTokenizer()
    nar_model = NarratorTransformer(NarratorConfig(vocab_size=nar_tok.vocab_size)).to(device)
    nar_ckpt = ckpt_dir / "narrator_weights.pt"
    if nar_ckpt.exists() and resume is not None:
        raw_nar = torch.load(nar_ckpt, map_location=device, weights_only=True)
        nar_model.load_state_dict(strip_compiled_prefix(raw_nar))

    orch = SelfPlayOrchestrator(
        model=math_model,
        selfplay_cfg=sp_cfg,
        device=device,
        discoveries_dir=discoveries_dir,
        checkpoint_dir=ckpt_dir,
        targets_path=targets_path,
        train_narrator=True,
        narrator_model=nar_model,
    )
    if skip_selfplay:
        sp_summary: dict[str, Any] = {"skipped": True, "checkpoint_dir": str(ckpt_dir)}
    else:
        sp_summary = orch.run(
            epochs=1 if dry_run else selfplay_epochs,
            samples_per_epoch=4 if dry_run else None,
            mode="benchmark",
            dry_run=dry_run,
            max_wall_minutes=max_wall_minutes,
            resume=resume,
        )

    if train_lora_language:
        lora_summary = train_lora_language_brain(
            output_dir=ckpt_dir / "language_lora",
            base_model=lora_base_model,
            num_samples=32 if dry_run else lora_samples,
            epochs=1 if dry_run else lora_epochs,
            targets_path=Path(targets_path),
            dry_run=dry_run,
            seed=seed,
        )
    else:
        lora_summary = {"skipped": True}

    param_counts = {
        "controller_params": ctrl_model.count_parameters(),
        "chat_params": chat_model.count_parameters(),
        "narrator_params": nar_model.count_parameters(),
        "math_params": math_model.count_parameters(),
    }
    param_counts["total_params"] = sum(param_counts.values())

    manifest = {
        "device": str(device),
        "controller": ctrl_metrics,
        "chat": chat_metrics,
        "selfplay": sp_summary,
        "lora_language": lora_summary,
        "param_counts": param_counts,
        "artifacts": {
            "controller_weights": str(ctrl_path),
            "chat_weights": str(chat_path),
            "math_checkpoint": str(ckpt_dir / "latest.pt"),
            "narrator_weights": str(ckpt_dir / "narrator_weights.pt"),
            "language_lora": str(ckpt_dir / "language_lora") if train_lora_language else None,
        },
    }
    (ckpt_dir / "unified_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train all 4 custom CROP AI brains in one unified pipeline.")
    parser.add_argument("--config", type=str, default="configs/selfplay_loop.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/unified")
    parser.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    parser.add_argument("--targets-path", type=str, default="data/open_conjectures/targets.json")
    parser.add_argument("--controller-epochs", type=int, default=8)
    parser.add_argument("--chat-epochs", type=int, default=8)
    parser.add_argument("--selfplay-epochs", type=int, default=3)
    parser.add_argument("--max-wall-minutes", type=float, default=60.0)
    parser.add_argument("--resume", type=str, default="latest")
    parser.add_argument("--skip-selfplay", action="store_true")
    parser.add_argument("--train-lora-language", action="store_true")
    parser.add_argument("--lora-base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--lora-epochs", type=int, default=3)
    parser.add_argument("--lora-samples", type=int, default=1600)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = run_unified_training(
        selfplay_config_path=args.config,
        model_config_path=args.model_config,
        weights_path=args.weights,
        checkpoint_dir=args.checkpoint_dir,
        discoveries_dir=args.discoveries_dir,
        targets_path=args.targets_path,
        controller_epochs=args.controller_epochs,
        chat_epochs=args.chat_epochs,
        selfplay_epochs=args.selfplay_epochs,
        max_wall_minutes=args.max_wall_minutes,
        resume=args.resume,
        skip_selfplay=args.skip_selfplay,
        train_lora_language=args.train_lora_language,
        lora_base_model=args.lora_base_model,
        lora_epochs=args.lora_epochs,
        lora_samples=args.lora_samples,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
