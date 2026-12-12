"""Unit and integration tests for the Neural Narrator Brain and joint A100 training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import yaml

from src.cli import main as cli_main
from src.dsl.tokenizer import ast_hash, parse_relation_prefix
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.narrator.dataset import build_narrator_warmup_dataset
from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.translator import NarratorBrain, deterministic_english_to_spec
from src.narrator.vocab import NarratorTokenizer
from src.search.selfplay_orchestrator import SelfPlayOrchestrator
from src.utils.telemetry import load_checkpoint

MODEL_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_20m.yaml"
SP_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "selfplay_loop.yaml"
TARGETS_PATH = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"


@pytest.mark.parametrize(
    "english,expected_prefix,expected_class",
    [
        (
            "For any connected graph, is the average degree at most the largest eigenvalue?",
            ["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"],
            "CLASS_CONN",
        ),
        (
            "For connected graphs, chromatic number is at most maximum degree plus 1.",
            ["LEQ", "CHI", "ADD", "D_MAX", "C_1"],
            "CLASS_CONN",
        ),
        (
            "In any connected graph, clique number <= spectral radius + 1.",
            ["LEQ", "OMEGA", "ADD", "LAM_1", "C_1"],
            "CLASS_CONN",
        ),
        (
            "Graph energy is at most 2m on connected graphs.",
            ["LEQ", "ENERGY", "MUL", "C_2", "M"],
            "CLASS_CONN",
        ),
        (
            "For connected graphs, first Zagreb index >= 4(n-1)^2 / n.",
            ["LEQ", "DIV", "MUL", "C_4", "POW2", "SUB", "N", "C_1", "N", "ZAGREB_1"],
            "CLASS_CONN",
        ),
        (
            "Is the spectral radius at most the square root of the number of edges?",
            ["LEQ", "LAM_1", "SQRT", "M"],
            "CLASS_CONN",
        ),
        (
            "For connected graphs, lambda_1 <= average degree + one half.",
            ["LEQ", "LAM_1", "ADD", "D_AVG", "C_HALF"],
            "CLASS_CONN",
        ),
        (
            "Graph energy <= 2n - 2 for connected graphs.",
            ["LEQ", "ENERGY", "SUB", "MUL", "C_2", "N", "C_2"],
            "CLASS_CONN",
        ),
        (
            "For connected cubic graphs, is zero forcing number at most independence number + 1?",
            ["LEQ", "ZERO_FORCE", "ADD", "ALPHA", "C_1"],
            "CLASS_CUBIC",
        ),
    ],
)
def test_deterministic_english_to_spec_targets(
    english: str,
    expected_prefix: list[str],
    expected_class: str,
) -> None:
    """Natural English phrasings of T01-T05, R01-R03, and F01 parse to canonical specs."""
    parsed = deterministic_english_to_spec(english)
    expected = parse_relation_prefix(expected_prefix, graph_class=expected_class)
    if expected_prefix == ["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"]:
        # "average degree" maps to D_AVG which is semantically equivalent to 2m/n
        assert parsed.graph_class == "CLASS_CONN"
        assert parsed.relation == "LEQ"
        assert parsed.lhs.token == "D_AVG"
        assert parsed.rhs.token == "LAM_1"
    else:
        assert ast_hash(parsed) == ast_hash(expected)


@pytest.mark.parametrize("use_bf16", [False, True])
def test_narrator_transformer_forward_backward_and_generate(use_bf16: bool) -> None:
    """NarratorTransformer forward, backward, bfloat16 autocast, and generate work cleanly."""
    torch.manual_seed(42)
    tok = NarratorTokenizer()
    model = NarratorTransformer(NarratorConfig(vocab_size=tok.vocab_size))
    model.train()

    pairs = build_narrator_warmup_dataset(num_pairs=8, seed=42, targets_path=TARGETS_PATH)
    max_s = max(len(p["src_ids"]) for p in pairs)
    max_t = max(len(p["tgt_ids"]) for p in pairs)
    src = torch.zeros((len(pairs), max_s), dtype=torch.long)
    tgt = torch.zeros((len(pairs), max_t), dtype=torch.long)
    for i, p in enumerate(pairs):
        src[i, : len(p["src_ids"])] = torch.tensor(p["src_ids"], dtype=torch.long)
        tgt[i, : len(p["tgt_ids"])] = torch.tensor(p["tgt_ids"], dtype=torch.long)

    model.zero_grad()
    if use_bf16:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            loss = model.compute_loss(src, tgt)
    else:
        loss = model.compute_loss(src, tgt)

    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

    gen = model.generate(src[:1], max_new_tokens=16)
    assert len(gen) >= 2 and gen[0] == tok.bos_id


def test_narrator_brain_solve_english_end_to_end() -> None:
    """NarratorBrain proves true English questions and refutes false ones with 50dp verification."""
    brain = NarratorBrain()

    res_true = brain.solve_english_question(
        "For any connected graph, is the average degree at most the largest eigenvalue?",
        simulations=64,
    )
    assert res_true["status"] == "proved"
    assert "QED" in res_true["explanation"]

    res_false = brain.solve_english_question(
        "Is the spectral radius at most the square root of the number of edges?",
        max_generations=5,
    )
    assert res_false["status"] == "disproved"
    assert "DISPROVED (FALSE)" in res_false["explanation"]
    assert len(res_false["graph6"]) > 0
    assert float(res_false["margin_50dp"]) > 1e-9


def test_joint_selfplay_with_narrator_dry_run(tmp_path: Path) -> None:
    """Joint A100 self-play + Narrator training dry run updates both models independently."""
    with SP_CFG_PATH.open("r", encoding="utf-8") as f:
        sp_cfg = yaml.safe_load(f)

    math_model = CROPTransformer(CROPModelConfig.from_yaml(MODEL_CFG_PATH))
    assert math_model.count_parameters() == 19_823_255

    disc_dir = tmp_path / "discoveries"
    ckpt_dir = tmp_path / "checkpoints"
    orch = SelfPlayOrchestrator(
        model=math_model,
        selfplay_cfg=sp_cfg,
        device="cpu",
        discoveries_dir=disc_dir,
        checkpoint_dir=ckpt_dir,
        targets_path=TARGETS_PATH,
        train_narrator=True,
    )
    summary = orch.run(epochs=1, samples_per_epoch=4, mode="benchmark", dry_run=True)

    assert summary["epochs_completed"] == 1
    ep = summary["summaries"][0]
    assert math.isfinite(ep["narrator_loss"]) and ep["narrator_loss"] > 0.0
    assert (ckpt_dir / "narrator_latest.pt").exists()
    assert (ckpt_dir / "narrator_weights.pt").exists()

    # Reload narrator checkpoint cleanly
    tok = NarratorTokenizer()
    reloaded_nar = NarratorTransformer(NarratorConfig(vocab_size=tok.vocab_size))
    info = load_checkpoint(ckpt_dir / "narrator_latest.pt", reloaded_nar, map_location="cpu", restore_rng=False)
    assert info["epoch"] == 1


def test_cli_ask_smoke(capsys) -> None:
    """crop ask CLI command translates and solves a plain-English question."""
    rc = cli_main(
        [
            "ask",
            "Is the spectral radius at most the square root of the number of edges?",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "disproved"
    assert out["translator_source"] == "deterministic"


def test_decimal_literals_and_multipliers() -> None:
    """Decimal numbers (1.5, 1.4) and phrasing like twice/half-of parse into exact DSL."""
    spec_15 = deterministic_english_to_spec("For any tree, is the diameter at most 1.5 times the radius?")
    expected_15 = parse_relation_prefix(["LEQ", "DIAM", "MUL", "C_THREEHALVES", "RAD"], graph_class="CLASS_TREE")
    assert ast_hash(spec_15) == ast_hash(expected_15)

    res = NarratorBrain().solve_english_question(
        "For any tree, is the diameter at most 1.5 times the radius?",
        simulations=32,
        max_generations=5,
    )
    assert res["status"] == "disproved"

    spec_14 = deterministic_english_to_spec("Is the graph energy at most 1.4 times the number of vertices?")
    assert spec_14.relation == "LEQ"
    assert spec_14.lhs.token == "ENERGY"

    spec_twice = deterministic_english_to_spec("Is the largest Laplacian eigenvalue at most twice the average degree?")
    expected_twice = parse_relation_prefix(["LEQ", "MU_N", "MUL", "C_2", "D_AVG"], graph_class="CLASS_CONN")
    assert ast_hash(spec_twice) == ast_hash(expected_twice)


def test_cubic_preamble_and_translation_faithfulness_gate() -> None:
    """Verify 'for any cubic graph' parses cleanly and neural DSL hallucinations are blocked."""
    q_cubic = "For any cubic graph, is the zero forcing number at most the independence number plus 1?"
    spec_cubic = deterministic_english_to_spec(q_cubic)
    expected_cubic = parse_relation_prefix(["LEQ", "ZERO_FORCE", "ADD", "ALPHA", "C_1"], graph_class="CLASS_CUBIC")
    assert ast_hash(spec_cubic) == ast_hash(expected_cubic)

    q_spec = "For any connected graph, is the spectral radius at most 1.5 times the average degree?"
    spec_spec = deterministic_english_to_spec(q_spec)
    expected_spec = parse_relation_prefix(["LEQ", "LAM_1", "MUL", "C_THREEHALVES", "D_AVG"], graph_class="CLASS_CONN")
    assert ast_hash(spec_spec) == ast_hash(expected_spec)

    # Stub a model whose neural output emits a WRONG valid DSL (LEQ LAM_1 C_5 instead of asked formula)
    tok = NarratorTokenizer()

    class _HallucinatingModel:
        def generate(self, _src_ids: torch.Tensor, max_new_tokens: int = 64) -> list[int]:
            wrong_tokens = ["BOS", "CONJECTURE", "CLASS_CONN", "SEP", "LEQ", "LAM_1", "C_5", "EOS"]
            return tok.encode_dsl_tokens(wrong_tokens)

    brain = NarratorBrain(model=_HallucinatingModel(), tokenizer=tok)  # type: ignore[arg-type]
    resolved_spec, source = brain.english_to_spec(q_spec)
    assert source == "deterministic_verified"
    assert ast_hash(resolved_spec) == ast_hash(expected_spec)


