"""Closed-loop 4-pillar self-play orchestrator and mixed replay buffer trainer."""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import sympy
import torch
import torch.nn.functional as F
import yaml

from src.dsl.ast_nodes import ConjectureSpec, DSLParseError
from src.dsl.generator import sample_random_inequality, uses_tier2
from src.dsl.tokenizer import (
    ast_hash,
    decode_conjecture,
    encode_conjecture,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
    to_sympy,
)
from src.kernel.evaluator import (
    audit_counterexample,
    build_asymptotic_parametric_battery,
    build_screening_battery,
    evaluate_batch,
)
from src.kernel.lemma_bank import LemmaBank
from src.model.transformer import (
    CROPModelConfig,
    CROPTransformer,
    compute_multitask_loss,
)
from src.narrator.dataset import build_narrator_pairs, build_narrator_warmup_dataset
from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.vocab import NarratorTokenizer
from src.search.ce_refuter import CERefuter
from src.search.extremal_opt import ExtremalOptimizer
from src.search.mcts_prover import MCTSProver
from src.utils.telemetry import (
    load_checkpoint,
    notify_webhook,
    resolve_resume_path,
    save_checkpoint,
    set_deterministic_seeds,
    strip_compiled_prefix,
)


def _pad_sequences(seqs: list[list[int]]) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _edges_to_adj(num_nodes: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


def _graph_to_edges(G: nx.Graph) -> tuple[int, list[tuple[int, int]]]:
    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in G.edges()]
    return len(nodes), edges


class ReplayBuffer:
    """Mixed multi-task replay buffer supporting full checkpoint serialization."""

    def __init__(self, max_size: int = 50000) -> None:
        self.max_size = max_size
        per_bucket = max(100, max_size // 3)
        self.lm_items: deque[dict[str, Any]] = deque(maxlen=per_bucket)
        self.prove_items: deque[dict[str, Any]] = deque(maxlen=per_bucket)
        self.edge_items: deque[dict[str, Any]] = deque(maxlen=per_bucket)

    def __len__(self) -> int:
        return len(self.lm_items) + len(self.prove_items) + len(self.edge_items)

    def add_lm(self, input_ids: list[int]) -> None:
        self.lm_items.append({"input_ids": list(input_ids)})

    def add_prove(self, input_ids: list[int], policy_target: list[float], value: float) -> None:
        self.prove_items.append(
            {
                "input_ids": list(input_ids),
                "policy_target": list(policy_target),
                "value": float(value),
            }
        )

    def add_edge(self, input_ids: list[int], num_nodes: int, edges: list[tuple[int, int]], value: float) -> None:
        self.edge_items.append(
            {
                "input_ids": list(input_ids),
                "num_nodes": int(num_nodes),
                "edges": [(int(u), int(v)) for u, v in edges],
                "value": float(value),
            }
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_size": self.max_size,
            "lm_items": list(self.lm_items),
            "prove_items": list(self.prove_items),
            "edge_items": list(self.edge_items),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        per_bucket = max(100, self.max_size // 3)
        self.lm_items = deque(state.get("lm_items", []), maxlen=per_bucket)
        self.prove_items = deque(state.get("prove_items", []), maxlen=per_bucket)
        self.edge_items = deque(state.get("edge_items", []), maxlen=per_bucket)

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> dict[str, Any]:
        batch: dict[str, Any] = {}
        sub_n = max(1, batch_size // 3)

        if self.lm_items:
            idx = rng.integers(0, len(self.lm_items), size=min(sub_n, len(self.lm_items)))
            batch["lm_input_ids"] = _pad_sequences([self.lm_items[int(i)]["input_ids"] for i in idx])

        if self.prove_items:
            idx = rng.integers(0, len(self.prove_items), size=min(sub_n, len(self.prove_items)))
            chosen = [self.prove_items[int(i)] for i in idx]
            batch["prove_input_ids"] = _pad_sequences([c["input_ids"] for c in chosen])
            batch["tactic_targets"] = torch.tensor([c["policy_target"] for c in chosen], dtype=torch.float32)
            batch["prove_values"] = torch.tensor([c["value"] for c in chosen], dtype=torch.float32)

        if self.edge_items:
            idx = rng.integers(0, len(self.edge_items), size=min(sub_n, len(self.edge_items)))
            grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for i in idx:
                it = self.edge_items[int(i)]
                grouped[int(it["num_nodes"])].append(it)
            edge_batches = []
            for n_nodes, items in grouped.items():
                edge_batches.append(
                    {
                        "input_ids": _pad_sequences([it["input_ids"] for it in items]),
                        "adj_target": torch.stack(
                            [_edges_to_adj(n_nodes, it["edges"]) for it in items], dim=0
                        ),
                        "num_nodes": n_nodes,
                        "values": torch.tensor([it["value"] for it in items], dtype=torch.float32),
                    }
                )
            batch["edge_batches"] = edge_batches

        return batch


class NarratorReplayBuffer:
    """Replay buffer of bidirectional (English <-> DSL) sequence pairs for Narrator training."""

    def __init__(self, max_size: int = 20000) -> None:
        self.max_size = max_size
        self.pairs: deque[dict[str, list[int]]] = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self.pairs)

    def add_pairs(self, items: list[dict[str, list[int]]]) -> None:
        for item in items:
            self.pairs.append(
                {
                    "src_ids": list(item["src_ids"]),
                    "tgt_ids": list(item["tgt_ids"]),
                }
            )

    def state_dict(self) -> dict[str, Any]:
        return {"max_size": self.max_size, "pairs": list(self.pairs)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pairs = deque(state.get("pairs", []), maxlen=self.max_size)

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        idx = rng.integers(0, len(self.pairs), size=min(batch_size, len(self.pairs)))
        src_seqs = [self.pairs[int(i)]["src_ids"] for i in idx]
        tgt_seqs = [self.pairs[int(i)]["tgt_ids"] for i in idx]
        return _pad_sequences(src_seqs), _pad_sequences(tgt_seqs)


def _is_symbolic_tautology(spec: ConjectureSpec) -> bool:
    """Reject constant tautologies like 0 <= 0."""
    if spec.lhs == spec.rhs:
        return True
    try:
        syms: dict[str, sympy.Symbol] = {}
        diff = sympy.simplify(to_sympy(spec.rhs, syms) - to_sympy(spec.lhs, syms))
        return bool(diff.is_number)
    except (DSLParseError, ValueError, TypeError, sympy.SympifyError):
        return False


def _token_jaccard(a: ConjectureSpec, b: ConjectureSpec) -> float:
    sa = set(to_prefix_tokens(a.lhs) + to_prefix_tokens(a.rhs))
    sb = set(to_prefix_tokens(b.lhs) + to_prefix_tokens(b.rhs))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / float(max(1, len(sa | sb)))


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class SelfPlayOrchestrator:
    """Closed-loop 4-pillar self-play runner: Conjecture -> Screen -> Refute -> Optimize/Prove -> Update."""

    def __init__(
        self,
        model: CROPTransformer,
        selfplay_cfg: dict[str, Any],
        device: str | torch.device = "cpu",
        discoveries_dir: str | Path = "data/discoveries",
        checkpoint_dir: str | Path | None = None,
        targets_path: str | Path = "data/open_conjectures/targets.json",
        train_narrator: bool = False,
        narrator_model: NarratorTransformer | None = None,
        battery_size: int = 500,
    ) -> None:
        self.model = model
        self.cfg = selfplay_cfg.get("selfplay", selfplay_cfg)
        self.device = torch.device(device)
        self.discoveries_dir = Path(discoveries_dir)
        self.discoveries_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = Path(
            checkpoint_dir if checkpoint_dir is not None else self.cfg.get("drive_checkpoint_dir", "checkpoints/selfplay")
        )
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.targets_path = Path(targets_path)

        seed = int(self.cfg.get("seed", 42))
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(seed)

        tr_cfg = self.cfg.get("trainer_update", {})
        self.replay = ReplayBuffer(max_size=int(tr_cfg.get("replay_buffer_size", 50000)))
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(tr_cfg.get("learning_rate", 1e-4)),
            weight_decay=0.01,
        )

        ref_cfg = self.cfg.get("refuter_rl", {})
        self.refuter = CERefuter(
            model=self.model,
            device=self.device,
            population_size=int(ref_cfg.get("population_size", 512)),
            elite_fraction=float(ref_cfg.get("elite_fraction", 0.10)),
            generations_per_order=int(ref_cfg.get("generations_per_order", 25)),
            smoothing_alpha=float(ref_cfg.get("smoothing_alpha", 0.70)),
            mutation_rate=float(ref_cfg.get("mutation_rate", 0.05)),
            max_tier2_nodes=int(ref_cfg.get("max_tier2_nodes", 22)),
            seed=seed,
        )

        ext_cfg = self.cfg.get("extremal_opt", {})
        self.extremal = ExtremalOptimizer(
            top_k=int(ext_cfg.get("top_k_sharp_graphs", 10)),
            sharpness_threshold=float(ext_cfg.get("sharpness_threshold", 0.05)),
            saliency_samples=int(ext_cfg.get("saliency_samples", 256)),
            seed=seed,
        )

        self.lemma_bank = LemmaBank()
        self.lemma_bank.load_discoveries_dir(self.discoveries_dir)
        mcts_cfg = self.cfg.get("mcts_prover", {})
        self.prover = MCTSProver(
            model=self.model,
            device=self.device,
            c_puct=float(mcts_cfg.get("c_puct", 1.5)),
            max_depth=int(mcts_cfg.get("max_proof_depth", 12)),
            dirichlet_alpha=float(mcts_cfg.get("dirichlet_alpha", 0.3)),
            dirichlet_eps=float(mcts_cfg.get("dirichlet_eps", 0.25)),
            timeout_sec=float(mcts_cfg.get("timeout_sec_per_conjecture", 15.0)),
            seed=seed,
            lemma_bank=self.lemma_bank,
        )
        self.battery = build_screening_battery(seed=seed, target_size=battery_size)
        self.asym_battery = build_asymptotic_parametric_battery() if battery_size >= 100 else []
        from src.eval.benchmark_arena import load_bench_blacklist

        self.bench_blacklist = load_bench_blacklist()
        self.seen_hashes: set[str] = set(self.bench_blacklist)
        self.pos_value_pool: deque[list[int]] = deque(maxlen=4000)
        self.neg_value_pool: deque[list[int]] = deque(maxlen=4000)
        self.best_bench_score: float = -1.0

        self.train_narrator = train_narrator
        self.narrator_tokenizer: NarratorTokenizer | None = None
        self.narrator_model: NarratorTransformer | None = narrator_model
        self.narrator_optimizer: torch.optim.AdamW | None = None
        self.narrator_replay: NarratorReplayBuffer | None = None
        if self.train_narrator:
            self.narrator_tokenizer = NarratorTokenizer()
            if self.narrator_model is None:
                self.narrator_model = NarratorTransformer(
                    NarratorConfig(vocab_size=self.narrator_tokenizer.vocab_size)
                )
            self.narrator_model = self.narrator_model.to(self.device)
            self.narrator_optimizer = torch.optim.AdamW(
                self.narrator_model.parameters(),
                lr=3.0e-4,
                weight_decay=0.01,
            )
            self.narrator_replay = NarratorReplayBuffer(max_size=20000)

    def _load_target_candidates(self, mode: str) -> list[dict[str, Any]]:
        if not self.targets_path.exists():
            return []
        with self.targets_path.open("r", encoding="utf-8") as f:
            entries = json.load(f).get("conjectures", [])
        candidates = []
        for entry in entries:
            grp = entry.get("group", "")
            if mode == "benchmark" and grp not in {"benchmark_true", "benchmark_refutable"}:
                continue
            spec = parse_relation_prefix(entry["prefix_tokens"], graph_class=entry["graph_class"])
            if ast_hash(spec) in self.bench_blacklist:
                continue
            candidates.append(
                {
                    "id": entry["id"],
                    "group": grp,
                    "spec": spec,
                    "exclude_graph6": entry.get("exclude_graph6", []),
                    "created_by_crop": False,
                }
            )
        return candidates

    def _sample_novel_conjectures(self, count: int, mode: str, dry_run: bool) -> list[dict[str, Any]]:
        c_cfg = self.cfg.get("conjecture_gen", {})
        temp = float(c_cfg.get("temperature", 0.95))
        top_p = float(c_cfg.get("top_p", 0.92))
        max_new = int(c_cfg.get("max_new_tokens", 48))
        allow_t2_prob = float(c_cfg.get("allow_tier2_prob", 0.20))
        min_jaccard_dist = float(c_cfg.get("min_novelty_jaccard", 0.25))

        candidates = self._load_target_candidates(mode)
        if dry_run:
            # Keep dry-run bounded and fast while exercising targets + novel sampling
            candidates = candidates[:4]

        accepted_specs: list[ConjectureSpec] = [c["spec"] for c in candidates]
        for sp in accepted_specs:
            self.seen_hashes.add(ast_hash(sp))

        attempts = 0
        target_total = len(candidates) + count
        while len(candidates) < target_total and attempts < count * 4:
            attempts += 1
            spec: ConjectureSpec | None = None
            # Try neural [CONJECTURE] generation first
            if attempts % 2 == 1:
                ids = self.model.generate_conjecture(
                    class_token="CLASS_CONN",
                    max_new_tokens=max_new,
                    temperature=temp,
                    top_p=top_p,
                    generator=self.torch_gen,
                )
                try:
                    spec = decode_conjecture(ids)
                except DSLParseError:
                    spec = None

            if spec is None:
                allow_t2 = bool(self.rng.random() < allow_t2_prob) and not dry_run
                spec = sample_random_inequality(
                    self.rng,
                    max_depth=3,
                    allow_tier2=allow_t2,
                    graph_class="CLASS_CONN",
                )

            if _is_symbolic_tautology(spec):
                continue
            h = ast_hash(spec)
            if h in self.seen_hashes:
                continue
            if any((1.0 - _token_jaccard(spec, prev)) < min_jaccard_dist for prev in accepted_specs[-20:]):
                continue

            self.seen_hashes.add(h)
            accepted_specs.append(spec)
            candidates.append(
                {
                    "id": f"CROP_{h[:10]}",
                    "group": "created",
                    "spec": spec,
                    "exclude_graph6": [],
                    "created_by_crop": True,
                }
            )
        return candidates

    def run(
        self,
        epochs: int | None = None,
        samples_per_epoch: int | None = None,
        mode: str = "benchmark",
        dry_run: bool = False,
        max_wall_minutes: float | None = None,
        resume: str | None = None,
    ) -> dict[str, Any]:
        """Execute closed-loop self-play epochs with checkpointing and JSONL discovery logging."""
        total_epochs = int(epochs if epochs is not None else self.cfg.get("epochs", 25))
        n_samples = int(
            samples_per_epoch
            if samples_per_epoch is not None
            else self.cfg.get("conjecture_gen", {}).get("samples_per_epoch", 400)
        )
        wall_limit_sec = float(
            (max_wall_minutes if max_wall_minutes is not None else self.cfg.get("max_wall_minutes", 60)) * 60.0
        )

        ref_cfg = self.cfg.get("refuter_rl", {})
        node_schedule = [6, 8] if dry_run else list(ref_cfg.get("node_schedule", [8, 10, 12, 16, 20]))
        max_gens = 4 if dry_run else int(ref_cfg.get("generations_per_order", 25))
        if dry_run:
            self.refuter.population_size = 32
            self.extremal.generations = 2
            self.extremal.population_size = 24

        mcts_sims = 32 if dry_run else int(self.cfg.get("mcts_prover", {}).get("simulations_per_move", 96))
        tr_cfg = self.cfg.get("trainer_update", {})
        grad_steps = 4 if dry_run else int(tr_cfg.get("gradient_steps_per_epoch", 200))
        batch_size = 8 if dry_run else int(tr_cfg.get("batch_size", 128))
        use_amp = (
            self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
            and self.cfg.get("precision", "bfloat16") == "bfloat16"
        )

        start_epoch = 0
        global_step = 0
        resume_path = resolve_resume_path(self.ckpt_dir, resume)
        if resume_path is not None:
            info = load_checkpoint(resume_path, self.model, optimizer=self.optimizer, map_location=self.device)
            start_epoch = info["epoch"]
            global_step = info["step"]
            if "replay_buffer" in info["extra"]:
                self.replay.load_state_dict(info["extra"]["replay_buffer"])

        if self.train_narrator and self.narrator_model is not None and self.narrator_optimizer is not None and self.narrator_replay is not None:
            nar_ckpt_path = self.ckpt_dir / "narrator_latest.pt"
            if resume is not None and nar_ckpt_path.exists():
                nar_info = load_checkpoint(
                    nar_ckpt_path,
                    self.narrator_model,
                    optimizer=self.narrator_optimizer,
                    map_location=self.device,
                    restore_rng=False,
                )
                if "narrator_replay" in nar_info["extra"]:
                    self.narrator_replay.load_state_dict(nar_info["extra"]["narrator_replay"])
            elif len(self.narrator_replay) == 0:
                warmup_n = 120 if dry_run else 16000
                warmup_pairs = build_narrator_warmup_dataset(
                    num_pairs=warmup_n,
                    seed=int(self.cfg.get("seed", 42)),
                    targets_path=self.targets_path,
                )
                self.narrator_replay.add_pairs(warmup_pairs)
                warmup_steps = 4 if dry_run else 300
                self.narrator_model.train()
                for _ in range(warmup_steps):
                    src_b, tgt_b = self.narrator_replay.sample_batch(batch_size, self.rng)
                    src_b, tgt_b = src_b.to(self.device), tgt_b.to(self.device)
                    self.narrator_optimizer.zero_grad(set_to_none=True)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            n_loss = self.narrator_model.compute_loss(src_b, tgt_b)
                    else:
                        n_loss = self.narrator_model.compute_loss(src_b, tgt_b)
                    n_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.narrator_model.parameters(), 1.0)
                    self.narrator_optimizer.step()

        t0 = time.monotonic()
        epoch_summaries: list[dict[str, Any]] = []

        for epoch in range(start_epoch, total_epochs):
            if time.monotonic() - t0 >= wall_limit_sec:
                break

            candidates = self._sample_novel_conjectures(n_samples, mode=mode, dry_run=dry_run)
            disproved_cnt = 0
            proved_cnt = 0
            extremal_cnt = 0

            for cand in candidates:
                if time.monotonic() - t0 >= wall_limit_sec:
                    break
                spec: ConjectureSpec = cand["spec"]
                excl = set(cand.get("exclude_graph6", []))
                prefix_toks = [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs)
                if self.train_narrator and self.narrator_tokenizer is not None and self.narrator_replay is not None:
                    self.narrator_replay.add_pairs(
                        build_narrator_pairs([spec], self.narrator_tokenizer, self.rng, variants_per_spec=1)
                    )

                # Stage 2: Fast 500-graph canonical screening
                screen_pool = (
                    [g for g in self.battery if g.number_of_nodes() <= (12 if dry_run else 18)]
                    if uses_tier2(spec)
                    else self.battery
                )
                if excl:
                    screen_pool = [
                        g
                        for g in screen_pool
                        if nx.to_graph6_bytes(g, header=False).decode("ascii").strip() not in excl
                    ]

                screen_res = evaluate_batch(spec, screen_pool, eps=1e-7)
                ce_graph: nx.Graph | None = None
                ce_verdict = None
                worst_margin = float("-inf")
                for g, r in zip(screen_pool, screen_res, strict=True):
                    if r.valid and r.is_counterexample and r.margin > worst_margin:
                        verdict = audit_counterexample(spec, g, eps=1e-9)
                        if verdict.verified:
                            worst_margin = r.margin
                            ce_graph = g
                            ce_verdict = verdict

                # Asymptotic parametric sweep (n=32..100) before expensive CE-RL search
                if not dry_run and not uses_tier2(spec) and self.asym_battery:
                    asym_res = evaluate_batch(spec, self.asym_battery, eps=1e-7)
                    for g, r in zip(self.asym_battery, asym_res, strict=True):
                        if r.valid and r.is_counterexample and r.margin > worst_margin:
                            verdict = audit_counterexample(spec, g, eps=1e-9)
                            if verdict.verified:
                                worst_margin = r.margin
                                ce_graph = g
                                ce_verdict = verdict
                                break

                # Stage 3: RL Refuter + Hybrid MCMC if survivor passed Stage 2 & asymptotic check
                if ce_graph is None:
                    ref_res = self.refuter.refute(
                        spec,
                        node_schedule=node_schedule,
                        exclude_graph6=list(excl),
                        max_generations=max_gens,
                        hybrid_mcmc=not dry_run,
                    )
                    if ref_res.refuted and ref_res.graph is not None and ref_res.audit_verdict is not None:
                        ce_graph = ref_res.graph
                        ce_verdict = ref_res.audit_verdict
                        worst_margin = ref_res.margin

                if ce_graph is not None and ce_verdict is not None:
                    disproved_cnt += 1
                    n_nodes, edges = _graph_to_edges(ce_graph)
                    if 3 <= n_nodes <= 32:
                        self.replay.add_edge(encode_conjecture(spec, mode="DISPROVE"), n_nodes, edges, value=-1.0)
                    self.neg_value_pool.append(encode_conjecture(spec, mode="PROVE"))
                    rec = {
                        "id": cand["id"],
                        "group": cand["group"],
                        "graph_class": spec.graph_class,
                        "prefix_tokens": prefix_toks,
                        "latex": to_latex(spec),
                        "ast_hash": ast_hash(spec),
                        "graph6": ce_verdict.graph6,
                        "margin_50dp": ce_verdict.margin_50dp,
                        "margin": float(worst_margin),
                        "exclude_graph6": list(excl),
                    }
                    _append_jsonl(self.discoveries_dir / "disproved.jsonl", rec)
                    if cand["group"] == "frontier_targets" or cand["created_by_crop"]:
                        notify_webhook("disproved", rec)
                    continue

                # Stage 4: Optimize & Prove unbroken survivors
                if self.cfg.get("extremal_opt", {}).get("enabled_on_survivors", True):
                    ext_res = self.extremal.optimize(spec, order=8 if dry_run else 10)
                    if ext_res.top_graphs:
                        extremal_cnt += 1
                        top0 = ext_res.top_graphs[0]
                        self.replay.add_edge(
                            encode_conjecture(spec, mode="EXTREMAL"),
                            int(top0["num_nodes"]),
                            [(int(u), int(v)) for u, v in top0["edges"]],
                            value=0.5,
                        )
                        _append_jsonl(
                            self.discoveries_dir / "extremal.jsonl",
                            {
                                "id": cand["id"],
                                "graph_class": spec.graph_class,
                                "prefix_tokens": prefix_toks,
                                "latex": to_latex(spec),
                                "ast_hash": ast_hash(spec),
                                "best_margin": ext_res.best_margin,
                                "top_graphs": ext_res.top_graphs[:5],
                                "saliency_ranking": ext_res.saliency_ranking[:5],
                            },
                        )

                proof_res = self.prover.prove(spec, simulations=mcts_sims)
                if proof_res.proved:
                    proved_cnt += 1
                    self.lemma_bank.register(spec, source_id=str(cand["id"]))
                    self.replay.add_lm(encode_conjecture(spec, mode="CONJECTURE"))
                    self.pos_value_pool.append(encode_conjecture(spec, mode="PROVE"))
                    for ex in proof_res.training_examples:
                        self.replay.add_prove(ex["input_ids"], ex["policy_target"], ex["value"])
                    rec = {
                        "id": cand["id"],
                        "group": cand["group"],
                        "graph_class": spec.graph_class,
                        "prefix_tokens": prefix_toks,
                        "latex": to_latex(spec),
                        "ast_hash": ast_hash(spec),
                        "tactics": proof_res.tactics,
                        "proof_depth": len(proof_res.tactics),
                    }
                    _append_jsonl(self.discoveries_dir / "proved.jsonl", rec)
                    if cand["created_by_crop"]:
                        _append_jsonl(self.discoveries_dir / "created_and_proved.jsonl", rec)
                        notify_webhook("created_and_proved", rec)
                elif cand["created_by_crop"]:
                    _append_jsonl(
                        self.discoveries_dir / "open_created.jsonl",
                        {
                            "id": cand["id"],
                            "graph_class": spec.graph_class,
                            "prefix_tokens": prefix_toks,
                            "latex": to_latex(spec),
                            "ast_hash": ast_hash(spec),
                        },
                    )

            # Stage 5: Policy-Value Update over mixed replay buffer
            mean_loss = 0.0
            if len(self.replay) > 0:
                self.model.train()
                losses: list[float] = []
                for _ in range(grad_steps):
                    batch = self.replay.sample_batch(batch_size, self.rng)
                    if self.pos_value_pool and self.neg_value_pool:
                        batch.pop("prove_values", None)
                        for eb in batch.get("edge_batches", []):
                            eb.pop("values", None)
                        half_v = max(1, batch_size // 2)
                        p_idx = self.rng.integers(0, len(self.pos_value_pool), size=min(half_v, len(self.pos_value_pool)))
                        n_idx = self.rng.integers(0, len(self.neg_value_pool), size=min(half_v, len(self.neg_value_pool)))
                        v_seqs = [self.pos_value_pool[int(i)] for i in p_idx] + [self.neg_value_pool[int(i)] for i in n_idx]
                        v_targs = [1.0] * len(p_idx) + [-1.0] * len(n_idx)
                        batch["value_input_ids"] = _pad_sequences(v_seqs)
                        batch["value_targets"] = torch.tensor(v_targs, dtype=torch.float32)
                    if not batch:
                        continue
                    self.optimizer.zero_grad(set_to_none=True)
                    loss_w = {"lm_conjecture": 0.6, "tactic_policy": 1.5, "edge_policy": 0.8, "value_mse": 2.5}
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss, _ = compute_multitask_loss(self.model, batch, loss_weights=loss_w)
                    else:
                        loss, _ = compute_multitask_loss(self.model, batch, loss_weights=loss_w)
                    if "prove_input_ids" in batch and batch["prove_input_ids"].numel() > 0:
                        p_in = batch["prove_input_ids"].to(self.device)
                        p_out = self.model(p_in, attention_mask=p_in.ne(0), is_causal=False)
                        probs = F.softmax(p_out.tactic_logits.float(), dim=-1).clamp(min=1e-9)
                        loss = loss - 0.01 * (-(probs * probs.log()).sum(dim=-1).mean())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    global_step += 1
                    losses.append(float(loss.detach().item()))
                if losses:
                    mean_loss = float(np.mean(losses))

            narrator_loss_val = 0.0
            if (
                self.train_narrator
                and self.narrator_model is not None
                and self.narrator_optimizer is not None
                and self.narrator_replay is not None
                and len(self.narrator_replay) > 0
            ):
                self.narrator_model.train()
                n_steps = 4 if dry_run else max(50, grad_steps // 2)
                n_losses: list[float] = []
                for _ in range(n_steps):
                    src_b, tgt_b = self.narrator_replay.sample_batch(batch_size, self.rng)
                    src_b, tgt_b = src_b.to(self.device), tgt_b.to(self.device)
                    self.narrator_optimizer.zero_grad(set_to_none=True)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            n_loss = self.narrator_model.compute_loss(src_b, tgt_b)
                    else:
                        n_loss = self.narrator_model.compute_loss(src_b, tgt_b)
                    n_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.narrator_model.parameters(), 1.0)
                    self.narrator_optimizer.step()
                    n_losses.append(float(n_loss.detach().item()))
                if n_losses:
                    narrator_loss_val = float(np.mean(n_losses))

            bench_eval: dict[str, Any] | None = None
            promoted_best = True
            if not dry_run:
                from src.eval.benchmark_arena import evaluate_checkpoint

                bench_eval = evaluate_checkpoint(
                    None,
                    bench_path="benchmarks/crop_bench_v1.json",
                    seed=int(self.cfg.get("seed", 42)),
                    loaded_model=self.model,
                )
                cand_score = float(bench_eval["total_score"])
                promoted_best = bool(bench_eval["passed_hard_gates"]) and cand_score >= self.best_bench_score
                if promoted_best:
                    self.best_bench_score = cand_score
                    save_checkpoint(
                        self.ckpt_dir / "best_champion.pt",
                        self.model,
                        optimizer=self.optimizer,
                        step=global_step,
                        epoch=epoch + 1,
                        extra={"bench": bench_eval, "replay_buffer": self.replay.state_dict()},
                        update_latest=True,
                    )

            ep_summary = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "candidates": len(candidates),
                "disproved": disproved_cnt,
                "proved": proved_cnt,
                "extremal": extremal_cnt,
                "replay_size": len(self.replay),
                "mean_loss": mean_loss,
                "narrator_loss": narrator_loss_val,
                "bench_score": bench_eval["total_score"] if bench_eval else None,
                "bench_gate": bench_eval["passed_hard_gates"] if bench_eval else None,
                "promoted_best": promoted_best,
            }
            epoch_summaries.append(ep_summary)
            _append_jsonl(self.ckpt_dir / "metrics.jsonl", ep_summary)

            save_checkpoint(
                self.ckpt_dir / f"epoch_{epoch + 1}.pt",
                self.model,
                optimizer=self.optimizer,
                step=global_step,
                epoch=epoch + 1,
                extra={"replay_buffer": self.replay.state_dict()},
                update_latest=bool(dry_run),
            )
            if not dry_run and not promoted_best and (self.ckpt_dir / "best_champion.pt").is_file():
                # Restore best champion state so self-play doesn't drift off a collapsed/worse epoch
                best_ckpt = torch.load(self.ckpt_dir / "best_champion.pt", map_location=self.device, weights_only=False)
                self.model.load_state_dict(copy.deepcopy(strip_compiled_prefix(best_ckpt["model_state_dict"])))
            if self.train_narrator and self.narrator_model is not None and self.narrator_optimizer is not None and self.narrator_replay is not None:
                save_checkpoint(
                    self.ckpt_dir / "narrator_latest.pt",
                    self.narrator_model,
                    optimizer=self.narrator_optimizer,
                    step=global_step,
                    epoch=epoch + 1,
                    extra={"narrator_replay": self.narrator_replay.state_dict()},
                    update_latest=False,
                )
                torch.save(self.narrator_model.state_dict(), self.ckpt_dir / "narrator_weights.pt")

        return {
            "epochs_completed": len(epoch_summaries),
            "summaries": epoch_summaries,
            "checkpoint_dir": str(self.ckpt_dir),
            "discoveries_dir": str(self.discoveries_dir),
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop CROP self-play.")
    parser.add_argument("--config", type=str, default="configs/selfplay_loop.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model_20m.yaml")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["benchmark", "discovery"], default="benchmark")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--max-wall-minutes", type=float, default=None)
    parser.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--train-narrator", action="store_true")
    parser.add_argument("--narrator-weights", type=str, default=None)
    args = parser.parse_args(argv)

    with Path(args.config).open("r", encoding="utf-8") as f:
        sp_cfg = yaml.safe_load(f)
    seed = int(sp_cfg.get("selfplay", {}).get("seed", 42))
    set_deterministic_seeds(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = CROPModelConfig.from_yaml(args.model_config)
    model = CROPTransformer(model_cfg).to(device)
    if args.weights and Path(args.weights).exists():
        state = strip_compiled_prefix(torch.load(Path(args.weights), map_location=device, weights_only=True))
        model.load_state_dict(state)

    nar_model: NarratorTransformer | None = None
    if args.train_narrator:
        tok = NarratorTokenizer()
        nar_model = NarratorTransformer(NarratorConfig(vocab_size=tok.vocab_size)).to(device)
        if args.narrator_weights and Path(args.narrator_weights).exists():
            nar_state = strip_compiled_prefix(
                torch.load(Path(args.narrator_weights), map_location=device, weights_only=True)
            )
            nar_model.load_state_dict(nar_state)

    orch = SelfPlayOrchestrator(
        model=model,
        selfplay_cfg=sp_cfg,
        device=device,
        discoveries_dir=args.discoveries_dir,
        checkpoint_dir=args.checkpoint_dir,
        train_narrator=args.train_narrator,
        narrator_model=nar_model,
    )
    out = orch.run(
        epochs=args.epochs,
        samples_per_epoch=args.samples,
        mode=args.mode,
        dry_run=args.dry_run,
        max_wall_minutes=args.max_wall_minutes,
        resume=args.resume,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
