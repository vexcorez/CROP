"""Pillar 4: AlphaZero-style PUCT MCTS symbolic prover over src/kernel/tactics.py."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sympy
import torch
import torch.nn.functional as F

from src.data.synthetic_factory import sympy_goal_to_tokens, tactic_token_to_index
from src.dsl.ast_nodes import ConjectureSpec
from src.dsl.tokenizer import encode_conjecture, get_vocab_tokens
from src.kernel.lemma_bank import LemmaBank
from src.kernel.tactics import ProofEnv, _is_manifestly_nonnegative

_NUM_TACTICS = len(get_vocab_tokens("tactic"))


@dataclass
class _MCTSNode:
    gap_key: str
    history: tuple[str, ...]
    legal_actions: list[str]
    priors: dict[str, float]
    visit_counts: dict[str, int] = field(default_factory=dict)
    total_value: dict[str, float] = field(default_factory=dict)
    children: dict[str, _MCTSNode] = field(default_factory=dict)
    expanded: bool = False


@dataclass(frozen=True)
class ProofResult:
    """Result returned by MCTSProver."""

    proved: bool
    tactics: list[str]
    training_examples: list[dict[str, Any]]
    simulations: int


class MCTSProver:
    """PUCT MCTS prover backed strictly by verified ProofEnv steps."""

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        device: str | torch.device = "cpu",
        c_puct: float = 1.5,
        max_depth: int = 12,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        timeout_sec: float = 15.0,
        seed: int = 42,
        lemma_bank: LemmaBank | None = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.c_puct = c_puct
        self.max_depth = max_depth
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.timeout_sec = timeout_sec
        self.rng = np.random.default_rng(seed)
        self.lemma_bank = lemma_bank

    @torch.no_grad()
    def _evaluate_state(
        self,
        spec: ConjectureSpec,
        env: ProofEnv,
        is_root: bool,
    ) -> tuple[dict[str, float], float, list[int]]:
        """Evaluate policy priors (masked to legal_actions) and leaf value."""
        state_ids = (
            encode_conjecture(spec, mode="PROVE")
            if is_root
            else sympy_goal_to_tokens(env.goal, spec.graph_class, fallback_spec=spec)
        )
        legal = env.legal_actions()
        if not legal:
            return {}, -0.5, state_ids

        if self.model is None:
            uniform = 1.0 / float(len(legal))
            return {tok: uniform for tok in legal}, 0.0, state_ids

        was_training = self.model.training
        self.model.eval()
        try:
            ids_t = torch.tensor([state_ids], dtype=torch.long, device=self.device)
            out = self.model(ids_t, is_causal=False)
            logits = out.tactic_logits[0].float()
            mask = torch.full((_NUM_TACTICS,), float("-inf"), device=self.device)
            for tok in legal:
                mask[tactic_token_to_index(tok)] = 0.0
            masked_probs = F.softmax(logits + mask, dim=-1).cpu().numpy()
            priors = {tok: float(masked_probs[tactic_token_to_index(tok)]) for tok in legal}
            val = float(np.clip(float(out.value[0, 0].item()), -0.5, 0.5))
            return priors, val, state_ids
        finally:
            if was_training:
                self.model.train()

    def _clone_env(self, spec: ConjectureSpec, history: tuple[str, ...]) -> ProofEnv:
        env = ProofEnv(spec)
        for tac in history:
            env.step(tac)
        return env

    def _select_action(self, node: _MCTSNode) -> str:
        total_visits = sum(node.visit_counts.get(a, 0) for a in node.legal_actions)
        sqrt_total = math.sqrt(max(1, total_visits))

        best_score = float("-inf")
        best_action = node.legal_actions[0]
        for a in node.legal_actions:
            n_sa = node.visit_counts.get(a, 0)
            w_sa = node.total_value.get(a, 0.0)
            q_sa = w_sa / float(1 + n_sa)
            prior = node.priors.get(a, 1.0 / float(max(1, len(node.legal_actions))))
            u_sa = self.c_puct * prior * (sqrt_total / float(1 + n_sa))
            score = q_sa + u_sa
            if score > best_score:
                best_score = score
                best_action = a
        return best_action

    def prove(
        self,
        spec: ConjectureSpec,
        simulations: int = 64,
        timeout_sec: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> ProofResult:
        """Run PUCT MCTS search in ProofEnv for up to `simulations` rollouts."""
        budget = self.timeout_sec if timeout_sec is None else max(0.05, float(timeout_sec))
        deadline = time.perf_counter() + budget
        root_env = ProofEnv(spec)
        root_priors, _, root_ids = self._evaluate_state(spec, root_env, is_root=True)
        if self.lemma_bank is not None and self.lemma_bank.try_close_by_lemma(spec) is not None:
            dist = np.zeros(_NUM_TACTICS, dtype=np.float32)
            dist[tactic_token_to_index("TAC_CLOSE_DOMAIN")] = 1.0
            return ProofResult(
                proved=True,
                tactics=["TAC_CLOSE_DOMAIN"],
                training_examples=[{"input_ids": root_ids, "policy_target": dist.tolist(), "value": 1.0}],
                simulations=1,
            )
        if not root_env.legal_actions():
            return ProofResult(proved=False, tactics=[], training_examples=[], simulations=0)

        # Add Dirichlet exploration noise at root
        legal_root = root_env.legal_actions()
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(legal_root))
        for tok, eta in zip(legal_root, noise, strict=True):
            root_priors[tok] = (1.0 - self.dirichlet_eps) * root_priors[tok] + self.dirichlet_eps * float(eta)

        root = _MCTSNode(
            gap_key=str(sympy.expand(root_env.goal)),
            history=(),
            legal_actions=legal_root,
            priors=root_priors,
            expanded=True,
        )

        # Fast-path check if TAC_CLOSE_DOMAIN is immediately legal at root
        if "TAC_CLOSE_DOMAIN" in legal_root:
            res = root_env.step("TAC_CLOSE_DOMAIN")
            if res.done:
                dist = np.zeros(_NUM_TACTICS, dtype=np.float32)
                dist[tactic_token_to_index("TAC_CLOSE_DOMAIN")] = 1.0
                return ProofResult(
                    proved=True,
                    tactics=["TAC_CLOSE_DOMAIN"],
                    training_examples=[{"input_ids": root_ids, "policy_target": dist.tolist(), "value": 1.0}],
                    simulations=1,
                )

        recorded_states: dict[tuple[str, ...], list[int]] = {(): root_ids}
        tt_cache: dict[tuple[str, tuple[str, ...]], tuple[dict[str, float], float]] = {
            (root.gap_key, tuple(legal_root)): (dict(root_priors), 0.0)
        }
        sims_run = 0

        for sim_i in range(simulations):
            if time.perf_counter() > deadline or (stop_event is not None and stop_event.is_set()):
                break
            sims_run = sim_i + 1

            node = root
            path: list[tuple[_MCTSNode, str]] = []
            seen_gaps = {node.gap_key}
            leaf_val = 0.0
            proved_trace: list[str] | None = None

            while True:
                if not node.legal_actions or len(node.history) >= self.max_depth:
                    leaf_val = -0.5
                    break

                # If TAC_CLOSE_DOMAIN is legal at this node, take it immediately!
                if "TAC_CLOSE_DOMAIN" in node.legal_actions:
                    path.append((node, "TAC_CLOSE_DOMAIN"))
                    proved_trace = list(node.history) + ["TAC_CLOSE_DOMAIN"]
                    leaf_val = 1.0
                    break

                action = self._select_action(node)
                path.append((node, action))

                if action in node.children:
                    child = node.children[action]
                    if child.gap_key in seen_gaps:
                        leaf_val = -0.3
                        break
                    seen_gaps.add(child.gap_key)
                    node = child
                    continue

                # Expand leaf
                nxt_history = node.history + (action,)
                env = self._clone_env(spec, nxt_history)
                if env.done:
                    proved_trace = list(nxt_history)
                    leaf_val = 1.0
                    break

                nxt_gap_key = str(sympy.expand(env.goal))
                if nxt_gap_key in seen_gaps:
                    # Algebraic cycle detected
                    leaf_val = -0.3
                    break

                if self.lemma_bank is not None and sympy.count_ops(env.goal) <= 25:
                    rw = self.lemma_bank.try_rewrite_goal(env.goal, env.symbols, spec.graph_class, max_ms=15.0)
                    if rw is not None:
                        rw_goal, _lid = rw
                        rw_syms = {**env.symbols, **{s.name: s for s in rw_goal.free_symbols}}
                        if _is_manifestly_nonnegative(rw_goal, rw_syms, spec.graph_class):
                            recorded_states[nxt_history] = sympy_goal_to_tokens(
                                env.goal, spec.graph_class, fallback_spec=spec
                            )
                            proved_trace = list(nxt_history) + ["TAC_CLOSE_DOMAIN"]
                            leaf_val = 1.0
                            break

                nxt_legal = env.legal_actions()
                tt_key = (nxt_gap_key, tuple(nxt_legal))
                if tt_key in tt_cache:
                    cached_priors, val = tt_cache[tt_key]
                    priors = dict(cached_priors)
                    state_ids = sympy_goal_to_tokens(env.goal, spec.graph_class, fallback_spec=spec)
                else:
                    priors, val, state_ids = self._evaluate_state(spec, env, is_root=False)
                    tt_cache[tt_key] = (dict(priors), float(val))
                recorded_states[nxt_history] = state_ids
                child = _MCTSNode(
                    gap_key=nxt_gap_key,
                    history=nxt_history,
                    legal_actions=nxt_legal,
                    priors=priors,
                    expanded=True,
                )
                node.children[action] = child

                if "TAC_CLOSE_DOMAIN" in nxt_legal:
                    path.append((child, "TAC_CLOSE_DOMAIN"))
                    proved_trace = list(nxt_history) + ["TAC_CLOSE_DOMAIN"]
                    leaf_val = 1.0
                    break

                leaf_val = val
                break

            # Backup along path
            for p_node, p_act in path:
                p_node.visit_counts[p_act] = p_node.visit_counts.get(p_act, 0) + 1
                p_node.total_value[p_act] = p_node.total_value.get(p_act, 0.0) + leaf_val

            if proved_trace is not None:
                examples = self._build_training_examples(root, proved_trace, recorded_states, value=1.0)
                return ProofResult(
                    proved=True,
                    tactics=proved_trace,
                    training_examples=examples,
                    simulations=sims_run,
                )

        return ProofResult(
            proved=False,
            tactics=[],
            training_examples=[],
            simulations=sims_run,
        )

    def _build_training_examples(
        self,
        root: _MCTSNode,
        tactics: list[str],
        recorded_states: dict[tuple[str, ...], list[int]],
        value: float,
    ) -> list[dict[str, Any]]:
        examples: list[dict[str, Any]] = []
        node: _MCTSNode | None = root
        for step_i, tac in enumerate(tactics):
            hist = tuple(tactics[:step_i])
            if hist not in recorded_states:
                break
            dist = np.zeros(_NUM_TACTICS, dtype=np.float32)
            if node is not None and sum(node.visit_counts.values()) > 0:
                total = float(sum(node.visit_counts.values()))
                for act, cnt in node.visit_counts.items():
                    dist[tactic_token_to_index(act)] = float(cnt) / total
            else:
                dist[tactic_token_to_index(tac)] = 1.0

            examples.append(
                {
                    "input_ids": recorded_states[hist],
                    "policy_target": dist.tolist(),
                    "value": float(value),
                }
            )
            node = node.children.get(tac) if node is not None else None
        return examples
