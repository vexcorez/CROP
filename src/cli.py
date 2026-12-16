"""Local CLI entry point (`crop`) for conjecturing, disproving, proving, and auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audit.export_latex import export_latex_dossier
from src.audit.verify_all import verify_discoveries
from src.chat.model import ChatBrain, ChatBrainTransformer, ChatConfig, ChatTokenizer
from src.controller.model import ControllerConfig, ControllerNet, ControllerTokenizer
from src.controller.router import ControllerRouter
from src.dsl.ast_nodes import ConjectureSpec
from src.dsl.generator import sample_random_inequality
from src.dsl.tokenizer import (
    ast_hash,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
)
from src.eval.benchmark_arena import (
    compare_checkpoints,
    evaluate_checkpoint,
    run_ablation_suite,
)
from src.integrations.telegram_bot import run_telegram_bot
from src.model.transformer import CROPModelConfig, CROPTransformer
from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.translator import NarratorBrain
from src.narrator.vocab import NarratorTokenizer
from src.search.ce_refuter import CERefuter
from src.search.discover import run_discovery_loop
from src.search.mcts_prover import MCTSProver
from src.train.evolve import run_evolve_loop
from src.train.unified_trainer import run_unified_training
from src.utils.telemetry import strip_compiled_prefix


def _resolve_spec(
    target_id: str | None,
    prefix_tokens: list[str] | None,
    graph_class: str,
    targets_path: str | Path,
) -> tuple[ConjectureSpec, list[str]]:
    if prefix_tokens:
        return parse_relation_prefix(prefix_tokens, graph_class=graph_class), []
    if target_id:
        with Path(targets_path).open("r", encoding="utf-8") as f:
            entries = json.load(f).get("conjectures", [])
        for e in entries:
            if e["id"] == target_id:
                return (
                    parse_relation_prefix(e["prefix_tokens"], graph_class=e["graph_class"]),
                    list(e.get("exclude_graph6", [])),
                )
        raise ValueError(f"Target ID {target_id!r} not found in {targets_path}")
    raise ValueError("Provide either --target-id or --prefix-tokens")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crop", description="CROP Mathematical Discovery CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conj = sub.add_parser("conjecture", help="Sample random domain-safe conjectures.")
    p_conj.add_argument("--count", type=int, default=5)
    p_conj.add_argument("--class-name", type=str, default="CLASS_CONN")
    p_conj.add_argument("--seed", type=int, default=42)
    p_conj.add_argument("--allow-tier2", action="store_true")

    p_dis = sub.add_parser("disprove", help="Hunt a counterexample with CE-RL + 50dp audit.")
    p_dis.add_argument("--target-id", type=str, default=None)
    p_dis.add_argument("--prefix-tokens", nargs="+", default=None)
    p_dis.add_argument("--class-name", type=str, default="CLASS_CONN")
    p_dis.add_argument("--targets-path", type=str, default="data/open_conjectures/targets.json")
    p_dis.add_argument("--node-schedule", nargs="+", type=int, default=[4, 6, 8, 10])
    p_dis.add_argument("--max-generations", type=int, default=10)
    p_dis.add_argument("--population-size", type=int, default=64)
    p_dis.add_argument("--seed", type=int, default=42)

    p_prv = sub.add_parser("prove", help="Attempt symbolic proof via MCTS over ProofEnv.")
    p_prv.add_argument("--target-id", type=str, default=None)
    p_prv.add_argument("--prefix-tokens", nargs="+", default=None)
    p_prv.add_argument("--class-name", type=str, default="CLASS_CONN")
    p_prv.add_argument("--targets-path", type=str, default="data/open_conjectures/targets.json")
    p_prv.add_argument("--simulations", type=int, default=64)
    p_prv.add_argument("--seed", type=int, default=42)

    p_aud = sub.add_parser("audit", help="Run zero-ML isolated verification and optional LaTeX export.")
    p_aud.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    p_aud.add_argument("--verified-dir", type=str, default=None)
    p_aud.add_argument("--export-latex", action="store_true")
    p_aud.add_argument("--out-tex", type=str, default="reports/crop_discoveries.tex")
    p_aud.add_argument("--figures-dir", type=str, default="reports/figures")

    p_ask = sub.add_parser("ask", help="Ask any math or concept question in plain English.")
    p_ask.add_argument("question", type=str, help="Plain-English question, conjecture, or math problem.")
    p_ask.add_argument("--math-weights", type=str, default=None)
    p_ask.add_argument("--narrator-weights", type=str, default=None)
    p_ask.add_argument("--controller-weights", type=str, default=None)
    p_ask.add_argument("--chat-weights", type=str, default=None)
    p_ask.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    p_ask.add_argument("--simulations", type=int, default=64)
    p_ask.add_argument("--max-generations", type=int, default=10)
    p_ask.add_argument("--seed", type=int, default=42)
    p_ask.add_argument("--json", action="store_true", help="Output structured JSON.")

    p_train = sub.add_parser("train-all", help="Train all 4 custom CROP AI brains in one unified run.")
    p_train.add_argument("--config", type=str, default="configs/selfplay_loop.yaml")
    p_train.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    p_train.add_argument("--weights", type=str, default=None)
    p_train.add_argument("--checkpoint-dir", type=str, default="checkpoints/unified")
    p_train.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    p_train.add_argument("--targets-path", type=str, default="data/open_conjectures/targets.json")
    p_train.add_argument("--controller-epochs", type=int, default=8)
    p_train.add_argument("--chat-epochs", type=int, default=8)
    p_train.add_argument("--selfplay-epochs", type=int, default=3)
    p_train.add_argument("--max-wall-minutes", type=float, default=60.0)
    p_train.add_argument("--resume", type=str, default="latest")
    p_train.add_argument("--skip-selfplay", action="store_true")
    p_train.add_argument("--train-lora-language", action="store_true")
    p_train.add_argument("--lora-base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p_train.add_argument("--lora-epochs", type=int, default=3)
    p_train.add_argument("--lora-samples", type=int, default=1600)
    p_train.add_argument("--dry-run", action="store_true")
    p_train.add_argument("--seed", type=int, default=42)

    p_ui = sub.add_parser("ui", help="Launch the CROP Glassmorphic Web UI.")
    p_ui.add_argument("--host", type=str, default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true")

    p_disc = sub.add_parser("discover", help="Run idle/overnight autonomous conjecture discovery loop.")
    p_disc.add_argument("--minutes", type=float, default=30.0)
    p_disc.add_argument("--max-candidates", type=int, default=0)
    p_disc.add_argument(
        "--mode",
        type=str,
        default="research",
        choices=["research", "clean", "frontier", "mixed", "raw"],
    )
    p_disc.add_argument("--cooldown-ms", type=int, default=15)
    p_disc.add_argument(
        "--classes",
        nargs="+",
        default=["CLASS_CONN", "CLASS_TREE", "CLASS_BIP", "CLASS_CUBIC", "CLASS_PLANAR", "CLASS_TRIFREE"],
    )
    p_disc.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    p_disc.add_argument("--weights", type=str, default="checkpoints/latest.pt")
    p_disc.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    p_disc.add_argument("--simulations", type=int, default=48)
    p_disc.add_argument("--ce-generations", type=int, default=6)
    p_disc.add_argument("--allow-tier2", action="store_true")
    p_disc.add_argument("--seed", type=int, default=42)
    p_disc.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="Evaluate snapshot(s) on CROP-Bench v1 & optional ablations.")
    p_bench.add_argument("--weights", nargs="+", default=["checkpoints/latest.pt"])
    p_bench.add_argument("--bench-path", type=str, default="benchmarks/crop_bench_v1.json")
    p_bench.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    p_bench.add_argument("--ablation", action="store_true")
    p_bench.add_argument("--out-dir", type=str, default="reports")
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--json", action="store_true")

    p_evo = sub.add_parser("evolve", help="Run collapse-proof AFK recursive self-play evolution.")
    p_evo.add_argument("--hours", type=float, default=12.0)
    p_evo.add_argument("--cycle-minutes", type=float, default=45.0)
    p_evo.add_argument("--train-only", action="store_true")
    p_evo.add_argument("--grad-steps", type=int, default=80)
    p_evo.add_argument("--lr", type=float, default=8e-5)
    p_evo.add_argument("--batch-size", type=int, default=12)
    p_evo.add_argument("--cooldown-ms", type=int, default=30)
    p_evo.add_argument("--weights", type=str, default="checkpoints/latest.pt")
    p_evo.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    p_evo.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    p_evo.add_argument("--bench-path", type=str, default="benchmarks/crop_bench_v1.json")
    p_evo.add_argument("--summary-out", type=str, default="reports/evolve_12h_summary.md")
    p_evo.add_argument("--seed", type=int, default=42)
    p_evo.add_argument("--json", action="store_true")

    p_tg = sub.add_parser("telegram", help="Run owner-locked Telegram bot remote bridge.")
    p_tg.add_argument("--env-file", type=str, default=".env")
    p_tg.add_argument("--state-path", type=str, default="data/telegram_state.json")
    p_tg.add_argument("--weights", type=str, default="checkpoints/latest.pt")
    p_tg.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    p_tg.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    p_tg.add_argument("--bench-path", type=str, default="benchmarks/crop_bench_v1.json")

    args = parser.parse_args(argv)

    if args.command == "conjecture":
        rng = np.random.default_rng(args.seed)
        items: list[dict[str, Any]] = []
        for _ in range(args.count):
            spec = sample_random_inequality(
                rng, max_depth=3, allow_tier2=args.allow_tier2, graph_class=args.class_name
            )
            items.append(
                {
                    "graph_class": spec.graph_class,
                    "prefix_tokens": [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs),
                    "latex": to_latex(spec),
                    "ast_hash": ast_hash(spec),
                }
            )
        print(json.dumps(items, indent=2))
        return 0

    if args.command == "disprove":
        spec, excl = _resolve_spec(args.target_id, args.prefix_tokens, args.class_name, args.targets_path)
        refuter = CERefuter(
            model=None,
            population_size=args.population_size,
            generations_per_order=args.max_generations,
            seed=args.seed,
        )
        res = refuter.refute(
            spec,
            node_schedule=args.node_schedule,
            exclude_graph6=excl,
            max_generations=args.max_generations,
        )
        out = {
            "refuted": res.refuted,
            "graph6": res.graph6,
            "margin": res.margin if res.refuted else None,
            "margin_50dp": res.audit_verdict.margin_50dp if res.audit_verdict else None,
            "generations_used": res.generations_used,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "prove":
        spec, _ = _resolve_spec(args.target_id, args.prefix_tokens, args.class_name, args.targets_path)
        prover = MCTSProver(model=None, seed=args.seed)
        res = prover.prove(spec, simulations=args.simulations)
        out = {
            "proved": res.proved,
            "tactics": res.tactics,
            "simulations": res.simulations,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "audit":
        summary = verify_discoveries(args.discoveries_dir, args.verified_dir)
        if args.export_latex:
            vdir = args.verified_dir or str(Path(args.discoveries_dir) / "verified")
            tex = export_latex_dossier(vdir, args.out_tex, args.figures_dir)
            summary["tex_path"] = str(tex)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "ask":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        math_model: CROPTransformer | None = None
        if args.math_weights and Path(args.math_weights).exists():
            m_cfg = CROPModelConfig.from_yaml(args.model_config)
            math_model = CROPTransformer(m_cfg).to(device)
            math_model.load_state_dict(
                strip_compiled_prefix(
                    torch.load(Path(args.math_weights), map_location=device, weights_only=True)
                )
            )

        nar_model: NarratorTransformer | None = None
        tok = NarratorTokenizer()
        if args.narrator_weights and Path(args.narrator_weights).exists():
            nar_model = NarratorTransformer(NarratorConfig(vocab_size=tok.vocab_size)).to(device)
            nar_model.load_state_dict(
                strip_compiled_prefix(
                    torch.load(Path(args.narrator_weights), map_location=device, weights_only=True)
                )
            )

        ctrl_model: ControllerNet | None = None
        ctrl_tok = ControllerTokenizer()
        if args.controller_weights and Path(args.controller_weights).exists():
            ctrl_model = ControllerNet(ControllerConfig(vocab_size=ctrl_tok.vocab_size)).to(device)
            ctrl_model.load_state_dict(
                strip_compiled_prefix(
                    torch.load(Path(args.controller_weights), map_location=device, weights_only=True)
                )
            )

        chat_model: ChatBrainTransformer | None = None
        chat_tok = ChatTokenizer()
        if args.chat_weights and Path(args.chat_weights).exists():
            chat_model = ChatBrainTransformer(ChatConfig(vocab_size=chat_tok.vocab_size)).to(device)
            chat_model.load_state_dict(
                strip_compiled_prefix(
                    torch.load(Path(args.chat_weights), map_location=device, weights_only=True)
                )
            )

        router = ControllerRouter(
            controller_model=ctrl_model,
            controller_tokenizer=ctrl_tok,
            chat_brain=ChatBrain(model=chat_model, tokenizer=chat_tok, device=device),
            narrator_brain=NarratorBrain(model=nar_model, tokenizer=tok, device=device),
            math_model=math_model,
        )
        result = router.handle(args.question)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"[Route: {result.get('route', 'GRAPH_MATH')} | {result.get('translator_source', 'deterministic')}] {result['spec_summary']}")
            print(result["explanation"])
        return 0

    if args.command == "train-all":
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

    if args.command == "ui":
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from app.server import start_server

        start_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    if args.command == "discover":
        summary = run_discovery_loop(
            minutes=args.minutes,
            max_candidates=args.max_candidates,
            mode=args.mode,
            cooldown_ms=args.cooldown_ms,
            graph_classes=tuple(args.classes),
            discoveries_dir=args.discoveries_dir,
            weights_path=args.weights,
            model_config_path=args.model_config,
            simulations=args.simulations,
            ce_generations=args.ce_generations,
            allow_tier2=args.allow_tier2,
            seed=args.seed,
            verbose=not args.json,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "bench":
        if len(args.weights) == 1:
            res: dict[str, Any] = {
                "benchmark": evaluate_checkpoint(
                    args.weights[0],
                    bench_path=args.bench_path,
                    model_config_path=args.model_config,
                    seed=args.seed,
                )
            }
        else:
            res = {
                "leaderboard": compare_checkpoints(
                    list(args.weights),
                    bench_path=args.bench_path,
                    model_config_path=args.model_config,
                    seed=args.seed,
                    verbose=not args.json,
                )
            }
        if args.ablation:
            res["ablation"] = run_ablation_suite(out_dir=args.out_dir, seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "evolve":
        evo_res = run_evolve_loop(
            hours=args.hours,
            cycle_minutes=args.cycle_minutes,
            train_only=args.train_only,
            grad_steps=args.grad_steps,
            lr=args.lr,
            batch_size=args.batch_size,
            cooldown_ms=args.cooldown_ms,
            weights_path=args.weights,
            model_config_path=args.model_config,
            discoveries_dir=args.discoveries_dir,
            bench_path=args.bench_path,
            summary_out=args.summary_out,
            seed=args.seed,
            verbose=not args.json,
        )
        print(json.dumps(evo_res, indent=2))
        return 0

    if args.command == "telegram":
        run_telegram_bot(
            env_path=args.env_file,
            state_path=args.state_path,
            weights_path=args.weights,
            model_config_path=args.model_config,
            discoveries_dir=args.discoveries_dir,
            bench_path=args.bench_path,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
