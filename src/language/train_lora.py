"""PEFT LoRA fine-tuning pipeline for CROP's open-weights Language & Hybrid Brain."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.language.dataset import build_lora_sft_dataset
from src.utils.telemetry import set_deterministic_seeds

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def train_lora_language_brain(
    *,
    output_dir: str | Path = "checkpoints/language_lora",
    base_model: str = DEFAULT_BASE_MODEL,
    num_samples: int = 1600,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_length: int = 384,
    targets_path: Path | None = None,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune an open-weights small LM with PEFT LoRA on CROP's grounded SFT dataset."""
    set_deterministic_seeds(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    records = build_lora_sft_dataset(
        num_samples=32 if dry_run else num_samples,
        seed=seed,
        targets_path=targets_path,
    )

    if dry_run:
        summary = {
            "dry_run": True,
            "base_model": base_model,
            "num_samples": len(records),
            "output_dir": str(out_path),
            "tasks": sorted({r["task"] for r in records}),
        }
        (out_path / "lora_dry_run_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        trust_remote_code=False,
    ).to(device)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    # Tokenize SFT pairs with assistant-only loss masking (-100 on system/user prompt tokens)
    encoded_pairs: list[tuple[list[int], list[int]]] = []
    for rec in records:
        msgs = rec["messages"]
        prompt_text = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_length).input_ids
        full_ids = tokenizer(full_text, truncation=True, max_length=max_length).input_ids
        if len(full_ids) <= len(prompt_ids):
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        encoded_pairs.append((full_ids, labels))

    if not encoded_pairs:
        raise RuntimeError("No valid tokenized SFT pairs remained after truncation.")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(encoded_pairs) / max(1, batch_size * grad_accum)))
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    pad_id = int(tokenizer.pad_token_id)
    last_loss = 0.0
    step_count = 0

    for ep in range(epochs):
        perm = torch.randperm(len(encoded_pairs)).tolist()
        ep_losses: list[float] = []
        opt.zero_grad(set_to_none=True)

        for accum_i, i in enumerate(range(0, len(perm), batch_size), start=1):
            batch_idx = perm[i : i + batch_size]
            max_l = max(len(encoded_pairs[j][0]) for j in batch_idx)
            input_t = torch.full((len(batch_idx), max_l), pad_id, dtype=torch.long, device=device)
            label_t = torch.full((len(batch_idx), max_l), -100, dtype=torch.long, device=device)
            attn_t = torch.zeros((len(batch_idx), max_l), dtype=torch.long, device=device)

            for b_row, j in enumerate(batch_idx):
                ids, lbls = encoded_pairs[j]
                seq_l = len(ids)
                input_t[b_row, :seq_l] = torch.tensor(ids, dtype=torch.long, device=device)
                label_t[b_row, :seq_l] = torch.tensor(lbls, dtype=torch.long, device=device)
                attn_t[b_row, :seq_l] = 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(input_ids=input_t, attention_mask=attn_t)
                logits = outputs.logits[:, :-1, :].float()
                targets = label_t[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
                scaled_loss = loss / float(grad_accum)

            scaled_loss.backward()
            ep_losses.append(float(loss.detach().item()))

            if accum_i % grad_accum == 0 or (i + batch_size) >= len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                step_count += 1

        if ep_losses:
            last_loss = sum(ep_losses) / len(ep_losses)
        print(json.dumps({"stage": "lora_language", "epoch": ep + 1, "loss": round(last_loss, 4)}))

    model.eval()
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)

    manifest = {
        "dry_run": False,
        "base_model": base_model,
        "output_dir": str(out_path),
        "num_samples": len(encoded_pairs),
        "epochs": epochs,
        "steps": step_count,
        "final_loss": last_loss,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }
    (out_path / "lora_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune CROP's local open-weights Qwen2.5-0.5B LoRA brain.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/language_lora")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--num-samples", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    res = train_lora_language_brain(
        output_dir=args.output_dir,
        base_model=args.base_model,
        num_samples=args.num_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
