"""Unified 2-phase GPU training & self-play runner (`python -m src.train.gpu_train`)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from src.eval.benchmark_arena import evaluate_checkpoint
from src.model.transformer import (
    CROPModelConfig,
    CROPTransformer,
    compute_multitask_loss,
)
from src.search.selfplay_orchestrator import SelfPlayOrchestrator
from src.train.gpu_corpus import build_gpu_training_corpus
from src.train.pretrain import _sample_multitask_batch
from src.utils.telemetry import (
    save_checkpoint,
    set_deterministic_seeds,
    strip_compiled_prefix,
)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_gpu_v3(
    *,
    weights_path: str | Path = "checkpoints/latest.pt",
    model_config_path: str | Path = "configs/model_20m.yaml",
    selfplay_config_path: str | Path = "configs/selfplay_loop.yaml",
    seed_corpus_path: str | Path = "data/curated_discoveries_seed.jsonl.gz",
    checkpoint_dir: str | Path = "checkpoints/v3_gpu",
    targets_path: str | Path = "data/open_conjectures/targets.json",
    bench_path: str | Path = "benchmarks/crop_bench_v1.json",
    phase1_steps: int = 1500,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    eval_every: int = 250,
    selfplay_epochs: int = 12,
    max_wall_minutes: float = 180.0,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 1 supervised contrastive+HER fine-tuning followed by gated Phase 2 self-play."""
    set_deterministic_seeds(seed)
    t_start = time.monotonic()
    wall_limit_sec = max(10.0, float(max_wall_minutes) * 60.0)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16

    cfg = CROPModelConfig.from_yaml(model_config_path)
    model = CROPTransformer(cfg).to(device)
    w_p = Path(weights_path)
    if w_p.is_file():
        raw = torch.load(w_p, map_location=device, weights_only=False)
        state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        model.load_state_dict(strip_compiled_prefix(state))
    model.eval()

    if dry_run:
        baseline_eval = {
            "total_score": 0.0,
            "passed_hard_gates": True,
            "collapse_flags": [],
            "pillars": {
                k: {"score": 0.0, "max": mx}
                for k, mx in (
                    ("proof_depth", 30.0),
                    ("ce_hunting", 25.0),
                    ("value_calibration", 20.0),
                    ("conjecture_diversity", 15.0),
                    ("soundness_gate", 10.0),
                )
            },
        }
    else:
        baseline_eval = evaluate_checkpoint(
            w_p if w_p.is_file() else None,
            bench_path=bench_path,
            model_config_path=model_config_path,
            seed=seed,
            loaded_model=model,
        )
    best_eval = copy.deepcopy(baseline_eval)
    best_state = copy.deepcopy(model.state_dict())
    save_checkpoint(
        ckpt_dir / "best_champion.pt",
        model,
        step=0,
        epoch=0,
        extra={"bench": best_eval},
        update_latest=True,
    )

    corpus = build_gpu_training_corpus(
        seed_corpus_path=seed_corpus_path,
        targets_path=targets_path,
        bench_path=bench_path,
        seed=seed,
        dry_run=dry_run,
    )
    print(
        f"[gpu_train] device={device} baseline={baseline_eval['total_score']:.2f}/100 "
        f"gate={'PASS' if baseline_eval['passed_hard_gates'] else baseline_eval['collapse_flags']} "
        f"corpus={corpus['stats']}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    eff_steps = 3 if dry_run else max(1, phase1_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=eff_steps,
        eta_min=max(1e-6, lr * 0.05),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    torch_rng = torch.Generator().manual_seed(seed)

    loss_weights = {
        "lm_conjecture": 0.6,
        "tactic_policy": 1.5,
        "edge_policy": 0.8,
        "value_mse": 2.5,
    }
    phase1_budget_sec = wall_limit_sec * 0.55
    phase1_history: list[dict[str, Any]] = []
    eff_bs = min(batch_size, 8) if dry_run else batch_size

    model.train()
    steps_run = 0
    for step in range(1, eff_steps + 1):
        if (time.monotonic() - t_start) >= phase1_budget_sec:
            break
        batch = _sample_multitask_batch(corpus, eff_bs, torch_rng)
        if not batch:
            continue

        optimizer.zero_grad(set_to_none=True)
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_bf16 or use_fp16):
            loss, metrics = compute_multitask_loss(model, batch, loss_weights)
            if "prove_input_ids" in batch and batch["prove_input_ids"].numel() > 0:
                p_in = batch["prove_input_ids"].to(device)
                p_out = model(p_in, attention_mask=p_in.ne(0), is_causal=False)
                probs = F.softmax(p_out.tactic_logits.float(), dim=-1).clamp(min=1e-9)
                ent = -(probs * probs.log()).sum(dim=-1).mean()
                loss = loss - 0.01 * ent

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue

        if use_fp16:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        steps_run = step

        should_eval = (not dry_run) and ((step % eval_every == 0) or (step == eff_steps))
        if should_eval:
            model.eval()
            ev = evaluate_checkpoint(
                None,
                bench_path=bench_path,
                model_config_path=model_config_path,
                seed=seed,
                loaded_model=model,
            )
            promoted = bool(ev["passed_hard_gates"]) and (
                float(ev["total_score"]) >= float(best_eval["total_score"])
                or not bool(best_eval["passed_hard_gates"])
            )
            if promoted:
                best_eval = copy.deepcopy(ev)
                best_state = copy.deepcopy(model.state_dict())
                save_checkpoint(
                    ckpt_dir / "best_champion.pt",
                    model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    extra={"bench": best_eval, "metrics": metrics},
                    update_latest=True,
                )
            phase1_history.append(
                {
                    "step": step,
                    "loss": round(float(loss.detach().item()), 4),
                    "bench_score": ev["total_score"],
                    "passed_gates": ev["passed_hard_gates"],
                    "promoted": promoted,
                }
            )
            print(
                f"[gpu_train] step={step}/{eff_steps} loss={float(loss.detach().item()):.4f} "
                f"bench={ev['total_score']:.2f}/100 gate={'PASS' if ev['passed_hard_gates'] else ev['collapse_flags']} "
                f"promoted={promoted}",
                flush=True,
            )
            model.train()

    # Restore Phase 1 best champion before starting gated Phase 2 self-play
    model.load_state_dict(copy.deepcopy(best_state))
    model.eval()

    remaining_min = max(0.25, (wall_limit_sec - (time.monotonic() - t_start)) / 60.0)
    selfplay_res: dict[str, Any] = {}
    if remaining_min > 0.2 and selfplay_epochs > 0:
        sp_raw = yaml.safe_load(Path(selfplay_config_path).read_text(encoding="utf-8"))
        if isinstance(sp_raw, dict) and isinstance(sp_raw.get("selfplay"), dict):
            sp_raw["selfplay"]["seed"] = seed
        orch = SelfPlayOrchestrator(
            model=model,
            selfplay_cfg=sp_raw,
            device=device,
            discoveries_dir=ckpt_dir / "discoveries",
            checkpoint_dir=ckpt_dir,
            targets_path=targets_path,
            train_narrator=False,
            battery_size=48 if dry_run else 500,
        )
        orch.best_bench_score = float(best_eval["total_score"]) if best_eval["passed_hard_gates"] else -1.0
        for it in corpus["lm_samples"][:1500]:
            orch.replay.add_lm(it["input_ids"])
        for it in corpus["edge_samples"][:1000]:
            orch.replay.add_edge(it["input_ids"], it["num_nodes"], it["edges"], -1.0)
        for it in corpus["value_samples"][:2000]:
            if float(it["value"]) >= 0.0:
                orch.pos_value_pool.append(it["input_ids"])
            else:
                orch.neg_value_pool.append(it["input_ids"])

        selfplay_res = orch.run(
            epochs=1 if dry_run else selfplay_epochs,
            samples_per_epoch=4 if dry_run else 240,
            mode="discovery",
            dry_run=dry_run,
            max_wall_minutes=remaining_min,
        )

    final_ckpt = ckpt_dir / "latest.pt"
    final_eval = evaluate_checkpoint(
        final_ckpt if final_ckpt.is_file() else None,
        bench_path=bench_path,
        model_config_path=model_config_path,
        seed=seed,
    )
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "device": str(device),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "corpus_stats": corpus["stats"],
        "phase1_steps": steps_run,
        "phase1_history": phase1_history,
        "baseline_eval": baseline_eval,
        "final_eval": final_eval,
        "selfplay": selfplay_res,
        "checkpoint_dir": str(ckpt_dir),
    }
    md_lines = [
        "# CROP v3 GPU Run Summary",
        "",
        f"- **Timestamp (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Device**: `{device}` | **Peak VRAM**: `{peak_vram_mb} MB` | **Elapsed**: `{summary['elapsed_sec']}s`",
        f"- **Corpus**: `{corpus['stats']}`",
        f"- **Baseline Score**: **{baseline_eval['total_score']:.2f} / 100** (`gate={'PASS' if baseline_eval['passed_hard_gates'] else baseline_eval['collapse_flags']}`)",
        f"- **Final Champion Score**: **{final_eval['total_score']:.2f} / 100** (`gate={'PASS' if final_eval['passed_hard_gates'] else final_eval['collapse_flags']}`)",
        "",
        "| Pillar | Baseline | Final Champion | Max |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for k, lbl in (
        ("proof_depth", "Proof Depth & Efficiency"),
        ("ce_hunting", "Adversarial CE Hunting"),
        ("value_calibration", "Value Calibration"),
        ("conjecture_diversity", "Conjecture Sharpness & Diversity"),
        ("soundness_gate", "Soundness & Anti-Collapse Gate"),
    ):
        md_lines.append(
            f"| {lbl} | {baseline_eval['pillars'][k]['score']:.2f} | **{final_eval['pillars'][k]['score']:.2f}** | {final_eval['pillars'][k]['max']:.1f} |"
        )
    _write_text_atomic(ckpt_dir / "gpu_run_summary.md", "\n".join(md_lines) + "\n")
    (ckpt_dir / "gpu_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run CROP v3 2-phase GPU training & self-play.")
    parser.add_argument("--weights", type=str, default="checkpoints/latest.pt")
    parser.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    parser.add_argument("--selfplay-config", type=str, default="configs/selfplay_loop.yaml")
    parser.add_argument("--seed-corpus", type=str, default="data/curated_discoveries_seed.jsonl.gz")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/v3_gpu")
    parser.add_argument("--targets-path", type=str, default="data/open_conjectures/targets.json")
    parser.add_argument("--bench-path", type=str, default="benchmarks/crop_bench_v1.json")
    parser.add_argument("--phase1-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--selfplay-epochs", type=int, default=12)
    parser.add_argument("--max-wall-minutes", type=float, default=180.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_gpu_v3(
        weights_path=args.weights,
        model_config_path=args.model_config,
        selfplay_config_path=args.selfplay_config,
        seed_corpus_path=args.seed_corpus,
        checkpoint_dir=args.checkpoint_dir,
        targets_path=args.targets_path,
        bench_path=args.bench_path,
        phase1_steps=args.phase1_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_every=args.eval_every,
        selfplay_epochs=args.selfplay_epochs,
        max_wall_minutes=args.max_wall_minutes,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
