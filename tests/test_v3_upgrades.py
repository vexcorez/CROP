"""Unit tests for v3 upgrades: grammar mask, compound LiteratureIndex, curriculum, contrastive pairs, and gpu_train dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.dsl.tokenizer import ast_hash, load_vocab, parse_relation_prefix
from src.eval.benchmark_arena import load_bench_blacklist
from src.kernel.evaluator import build_screening_battery
from src.kernel.literature import LiteratureIndex
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.train.gpu_corpus import (
    build_contrastive_value_pairs,
    generate_multistep_proof_curriculum,
)
from src.train.gpu_train import run_gpu_v3
from src.utils.telemetry import save_checkpoint


def test_grammar_masked_generator_100pct_valid() -> None:
    """Verify arity-masked generate_conjecture yields 100% syntactically valid prefix ASTs."""
    cfg = CROPModelConfig(vocab_size=89, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=128, num_tactics=22)
    model = CROPTransformer(cfg)
    model.eval()
    vocab = load_vocab()["tokens"]
    id_to_tok = {int(m["id"]): tok for tok, m in vocab.items()}
    gen = torch.Generator().manual_seed(7)

    classes = ("CLASS_CONN", "CLASS_TREE", "CLASS_BIP", "CLASS_CUBIC", "CLASS_PLANAR", "CLASS_TRIFREE")
    for i in range(24):
        cls_tok = classes[i % len(classes)]
        seq = model.generate_conjecture(
            class_token=cls_tok,
            max_new_tokens=36,
            temperature=1.1,
            top_p=0.95,
            generator=gen,
            grammar_mask=True,
            allow_tier2=False,
        )
        toks = [id_to_tok[tid] for tid in seq]
        assert "SEP" in toks and "EOS" in toks
        body = toks[toks.index("SEP") + 1 : toks.index("EOS")]
        spec = parse_relation_prefix(body, graph_class=cls_tok)
        if cls_tok in {"CLASS_TREE", "CLASS_BIP", "CLASS_TRIFREE"}:
            assert "TRIANGLES" not in body
        assert spec.relation in {"LEQ", "LT"}


def test_compound_literature_filtering() -> None:
    """Verify LiteratureIndex catches compound trivial bounds and ProofEnv 1-step consequences."""
    idx = LiteratureIndex()
    bat = build_screening_battery(seed=42, target_size=24)

    # Trivial 1-step domain consequence: lambda_1 - lambda_2 <= lambda_1 on trees (lambda_2 >= 0)
    taut = parse_relation_prefix(["LEQ", "SUB", "LAM_1", "LAM_2", "LAM_1"], graph_class="CLASS_TREE")
    assert idx.classify_novelty(taut, bat)["novelty_tag"] == "IMPLIED"

    # Compound gap dominated by known bound D(G) <= m: (D(G) + 0) <= m + 1
    dom_sp = parse_relation_prefix(["LEQ", "ADD", "DIAM", "C_1", "ADD", "M", "C_2"], graph_class="CLASS_CONN")
    assert idx.classify_novelty(dom_sp, bat)["novelty_tag"] == "IMPLIED"


def test_curriculum_and_contrastive_pairs_balanced_and_leakfree() -> None:
    """Verify multi-step curriculum + contrastive pairs are strictly 50/50 and exclude CROP-Bench hashes."""
    bl = load_bench_blacklist("benchmarks/crop_bench_v1.json")
    her_rows, curr_specs = generate_multistep_proof_curriculum(seed=42, bench_blacklist=bl, max_examples=120)
    assert len(her_rows) >= 20
    assert len(curr_specs) >= 10
    for sp in curr_specs:
        assert ast_hash(sp) not in bl

    bat = build_screening_battery(seed=42, target_size=48)
    rng = np.random.default_rng(42)
    val_rows = build_contrastive_value_pairs(curr_specs, [], bat, rng, bench_blacklist=bl, max_per_class=40)
    assert len(val_rows) >= 10
    pos = sum(1 for r in val_rows if r["value"] > 0)
    neg = sum(1 for r in val_rows if r["value"] < 0)
    assert pos == neg


def test_gpu_train_dry_run_cpu(tmp_path: Path) -> None:
    """Verify run_gpu_v3 executes Phase 1 + Phase 2 end-to-end on CPU in dry-run mode."""
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(
        'model:\n  vocab_path: "configs/dsl_vocab.json"\n  d_model: 64\n  n_layers: 2\n'
        "  n_heads: 4\n  d_ff: 128\n  max_seq_len: 128\n  num_tactics: 22\n  dropout: 0.0\n",
        encoding="utf-8",
    )
    cfg = CROPModelConfig.from_yaml(cfg_path)
    w_path = tmp_path / "start.pt"
    save_checkpoint(w_path, CROPTransformer(cfg), step=0, update_latest=False)

    # Empty seed corpus still exercises curriculum + contrastive pairs + targets.json
    seed_gz = tmp_path / "empty_seed.jsonl.gz"
    import gzip

    with gzip.open(seed_gz, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps({"kind": "proved", "graph_class": "CLASS_CONN", "prefix_tokens": ["LEQ", "HARMONIC", "RANDIC"], "tactics": ["TAC_TRANSITIVE_UB", "TAC_CLOSE_DOMAIN"]}) + "\n")

    ckpt_dir = tmp_path / "v3_out"
    res = run_gpu_v3(
        weights_path=w_path,
        model_config_path=cfg_path,
        seed_corpus_path=seed_gz,
        checkpoint_dir=ckpt_dir,
        phase1_steps=3,
        batch_size=4,
        eval_every=3,
        selfplay_epochs=1,
        max_wall_minutes=2.0,
        dry_run=True,
        seed=42,
    )
    assert (ckpt_dir / "best_champion.pt").is_file()
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "gpu_run_summary.md").is_file()
    assert res["phase1_steps"] == 3
    try:
        assert res["final_eval"]["total_score"] >= 0.0
    except KeyError as exc:
        raise AssertionError(f"Missing final_eval keys: {res}") from exc
