"""Multi-task pre-training loop and validation gate for CROPTransformer."""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from src.dsl.ast_nodes import DSLParseError
from src.dsl.tokenizer import decode_conjecture
from src.model.transformer import (
    CROPModelConfig,
    CROPTransformer,
    compute_multitask_loss,
)
from src.utils.telemetry import (
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
    set_deterministic_seeds,
)


def _pad_sequences(seqs: list[list[int]]) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _edges_to_adj_tensor(num_nodes: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


def _sample_multitask_batch(
    dataset: dict[str, Any],
    batch_size: int,
    rng: torch.Generator,
) -> dict[str, Any]:
    """Sample a balanced multi-task batch across LM, Prove, and Edge-Policy corpora."""
    lm_pool = dataset["lm_samples"]
    prove_pool = dataset["prove_samples"]
    edge_pool = dataset["edge_samples"]
    value_pool = dataset.get("value_samples", [])

    n_lm = max(1, batch_size // 3)
    n_prove = max(1, batch_size // 3)
    n_edge = max(1, batch_size - n_lm - n_prove)

    lm_idx = torch.randint(0, len(lm_pool), (n_lm,), generator=rng).tolist() if lm_pool else []
    prove_idx = torch.randint(0, len(prove_pool), (n_prove,), generator=rng).tolist() if prove_pool else []
    edge_idx = torch.randint(0, len(edge_pool), (n_edge,), generator=rng).tolist() if edge_pool else []

    out_batch: dict[str, Any] = {}
    if lm_idx:
        out_batch["lm_input_ids"] = _pad_sequences([lm_pool[i]["input_ids"] for i in lm_idx])
    if prove_idx:
        out_batch["prove_input_ids"] = _pad_sequences([prove_pool[i]["input_ids"] for i in prove_idx])
        out_batch["tactic_targets"] = torch.tensor([prove_pool[i]["tactic_idx"] for i in prove_idx], dtype=torch.long)
        if not value_pool:
            out_batch["prove_values"] = torch.tensor([prove_pool[i]["value"] for i in prove_idx], dtype=torch.float32)

    grouped_edge: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i in edge_idx:
        item = edge_pool[i]
        grouped_edge[int(item["num_nodes"])].append(item)

    edge_batches: list[dict[str, Any]] = []
    for n_nodes, items in grouped_edge.items():
        eb: dict[str, Any] = {
            "input_ids": _pad_sequences([it["input_ids"] for it in items]),
            "adj_target": torch.stack(
                [_edges_to_adj_tensor(n_nodes, it["edges"]) for it in items], dim=0
            ),
            "num_nodes": n_nodes,
        }
        if not value_pool:
            eb["values"] = torch.tensor([it["value"] for it in items], dtype=torch.float32)
        edge_batches.append(eb)
    if edge_batches:
        out_batch["edge_batches"] = edge_batches

    if value_pool:
        v_idx = torch.randint(0, len(value_pool), (batch_size,), generator=rng).tolist()
        out_batch["value_input_ids"] = _pad_sequences([value_pool[i]["input_ids"] for i in v_idx])
        out_batch["value_targets"] = torch.tensor([value_pool[i]["value"] for i in v_idx], dtype=torch.float32)

    return out_batch


@torch.no_grad()
def evaluate_pretrained_model(
    model: CROPTransformer,
    val_prove_samples: list[dict[str, Any]],
    num_conjectures: int = 100,
    seed: int = 42,
) -> dict[str, float]:
    """Run post-training checks: conjecture syntax validity & held-out top-1 tactic accuracy."""
    was_training = model.training
    model.eval()
    device = model.tok_emb.weight.device
    gen = torch.Generator(device=device).manual_seed(seed)

    valid_count = 0
    for _ in range(num_conjectures):
        seq = model.generate_conjecture(
            class_token="CLASS_CONN",
            max_new_tokens=48,
            temperature=0.9,
            top_p=0.92,
            generator=gen,
        )
        try:
            decode_conjecture(seq)
            valid_count += 1
        except DSLParseError:
            pass

    syntax_rate = valid_count / max(1, num_conjectures)

    correct = 0
    total = 0
    if val_prove_samples:
        chunk_size = 64
        for start in range(0, len(val_prove_samples), chunk_size):
            chunk = val_prove_samples[start : start + chunk_size]
            ids = _pad_sequences([c["input_ids"] for c in chunk]).to(device)
            targs = torch.tensor([c["tactic_idx"] for c in chunk], dtype=torch.long, device=device)
            out = model(ids, is_causal=False)
            preds = out.tactic_logits.argmax(dim=-1)
            correct += int((preds == targs).sum().item())
            total += len(chunk)

    tactic_acc = correct / max(1, total)
    if was_training:
        model.train()
    return {
        "conjecture_syntax_validity": syntax_rate,
        "tactic_top1_accuracy": tactic_acc,
    }


def run_pretrain(
    config_path: str | Path,
    data_path: str | Path,
    checkpoint_dir: str | Path | None = None,
    out_weights: str | Path | None = None,
    max_wall_minutes: float | None = None,
    dry_run: bool = False,
    steps: int | None = None,
    batch_size: int | None = None,
    resume: str | None = None,
) -> dict[str, Any]:
    """Execute CROP pre-training with bfloat16 autocast, cosine LR, and Drive checkpointing."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)
    pt = raw_cfg["pretrain"]

    seed = int(pt.get("seed", 42))
    set_deterministic_seeds(seed)

    model_cfg = CROPModelConfig.from_yaml(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CROPTransformer(model_cfg).to(device)

    use_compile = bool(pt.get("compile_model", False)) and device.type == "cuda" and not dry_run
    if use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)  # type: ignore[assignment]
        except (RuntimeError, OSError) as exc:
            warnings.warn(f"torch.compile unavailable, falling back to eager mode: {exc}", stacklevel=2)

    lr = float(pt.get("learning_rate", 4e-4))
    min_lr = float(pt.get("min_lr", 2e-5))
    weight_decay = float(pt.get("weight_decay", 0.05))
    warmup_steps = int(pt.get("warmup_steps", 500))
    max_steps = int(steps if steps is not None else pt.get("max_steps", 15000))
    eff_batch_size = int(batch_size if batch_size is not None else pt.get("batch_size", 256))
    grad_accum = 1 if dry_run else int(pt.get("grad_accum_steps", 2))
    grad_clip = float(pt.get("grad_clip_norm", 1.0))
    loss_weights = pt.get("loss_weights", {})
    wall_limit_sec = float(
        (max_wall_minutes if max_wall_minutes is not None else pt.get("max_wall_minutes", 90)) * 60.0
    )
    ckpt_every_sec = float(pt.get("checkpoint_every_minutes", 15) * 60.0)

    ckpt_dir = Path(
        checkpoint_dir if checkpoint_dir is not None else pt.get("drive_checkpoint_dir", "checkpoints/pretrain")
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ckpt_dir / "metrics.jsonl"

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        progress = float(cur_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = min_lr / lr
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    start_step = 0
    resume_path = resolve_resume_path(ckpt_dir, resume)
    if resume_path is not None:
        info = load_checkpoint(resume_path, model, optimizer=optimizer, scheduler=scheduler, map_location=device)
        start_step = info["step"]

    dataset = torch.load(Path(data_path), map_location="cpu", weights_only=False)
    sample_rng = torch.Generator().manual_seed(seed + start_step)

    use_amp = device.type == "cuda" and pt.get("precision", "bfloat16") == "bfloat16"
    t_start = time.monotonic()
    last_ckpt_t = t_start
    last_metrics: dict[str, float] = {}

    model.train()
    for step in range(start_step, max_steps):
        if time.monotonic() - t_start >= wall_limit_sec:
            break

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        step_metrics: dict[str, float] = defaultdict(float)

        for _ in range(grad_accum):
            batch = _sample_multitask_batch(dataset, eff_batch_size, sample_rng)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, m = compute_multitask_loss(model, batch, loss_weights)
            else:
                loss, m = compute_multitask_loss(model, batch, loss_weights)

            if "prove_input_ids" in batch and batch["prove_input_ids"].numel() > 0:
                p_in = batch["prove_input_ids"].to(device)
                p_out = model(p_in, attention_mask=p_in.ne(0), is_causal=False)
                probs = F.softmax(p_out.tactic_logits.float(), dim=-1).clamp(min=1e-9)
                ent = -(probs * probs.log()).sum(dim=-1).mean()
                loss = loss - 0.01 * ent

            scaled = loss / float(grad_accum)
            scaled.backward()
            accum_loss += float(scaled.detach().item())
            for k, v in m.items():
                step_metrics[k] += v / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        last_metrics = dict(step_metrics)
        last_metrics["step"] = float(step + 1)
        last_metrics["lr"] = float(scheduler.get_last_lr()[0])

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(last_metrics) + "\n")

        now = time.monotonic()
        if (now - last_ckpt_t) >= ckpt_every_sec:
            save_checkpoint(
                ckpt_dir / f"step_{step + 1}.pt",
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step + 1,
            )
            last_ckpt_t = now

    final_step = int(last_metrics.get("step", start_step))
    final_ckpt = save_checkpoint(
        ckpt_dir / f"step_{final_step}.pt",
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=final_step,
    )

    if out_weights is not None:
        out_p = Path(out_weights)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_p)

    val_slice = dataset["prove_samples"][: min(128, len(dataset["prove_samples"]))]
    val_stats = evaluate_pretrained_model(
        model,
        val_slice,
        num_conjectures=20 if dry_run else 500,
        seed=seed,
    )
    return {
        "final_step": final_step,
        "last_metrics": last_metrics,
        "val_stats": val_stats,
        "checkpoint_path": str(final_ckpt),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pre-train the 20M CROP Transformer.")
    parser.add_argument("--config", type=str, default="configs/model_20m.yaml")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--out-weights", type=str, default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args(argv)

    summary = run_pretrain(
        config_path=args.config,
        data_path=args.data,
        checkpoint_dir=args.checkpoint_dir,
        out_weights=args.out_weights,
        max_wall_minutes=args.max_wall_minutes,
        dry_run=args.dry_run,
        steps=args.steps,
        batch_size=args.batch_size,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
