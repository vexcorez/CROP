"""Instruction-tuning dataset generator for CROP's local open-weights LoRA Language Brain."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.chat.knowledge import MATH_CONCEPTS
from src.dsl.tokenizer import parse_relation_prefix, to_latex

CROP_SYSTEM_PROMPT = (
    "You are CROP AI's fluent Language & Tutor interface. CROP pairs neural conjecture/proof discovery "
    "with deterministic SymPy + 50-digit mpmath verification. Never invent mathematical verdicts, "
    "eigenvalues, counterexample graph6 codes, or numbers. When given a [VERIFIED_RECEIPT], explain "
    "it clearly in plain English while preserving the exact verdict and figures."
)

_CHAT_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Hello!",
        (
            "Hi! I'm CROP AI — a neuro-symbolic math discovery engine. Ask me to prove or disprove a graph-theory conjecture, "
            "solve calculus, algebra, or linear-algebra problems, explain a theorem, or generate fresh conjectures with /conjecture."
        ),
    ),
    (
        "Hey CROP, what makes you different from ChatGPT?",
        (
            "Unlike pure chatbots that predict plausible text, CROP never treats neural output as truth. Every proof step is replayed "
            "inside a symbolic ProofEnv kernel, and every counterexample is independently checked at 50 decimal digits of precision."
        ),
    ),
    (
        "What math can you do?",
        (
            "My core specialty is spectral & extremal graph theory — inventing, refuting via RL search, and proving graph inequalities. "
            "I also handle High School through Graduate math deterministically: equations, systems, derivatives, integrals, ODEs, gradients, matrices, prime factorization, and real inequalities."
        ),
    ),
    (
        "I'm confused, give me something cool to test.",
        (
            "Try asking: 'Is the spectral radius at most the square root of the number of edges?' (I'll refute it with K_4 to 50 digits), "
            "then add 'For any triangle-free graph...' to watch Nosal's theorem hold across evolved graphs!"
        ),
    ),
    (
        "How does your hybrid mode work?",
        (
            "If you wrap a math problem in casual conversation, my Controller strips the filler, runs the deterministic Math Kernel first, "
            "locks an immutable verified receipt, and lets me explain the result in clear plain English without touching the math."
        ),
    ),
    (
        "Thanks, that makes sense!",
        "Happy to help! Try raising the Effort setting to High or Max on a tough conjecture or ask for /conjecture anytime.",
    ),
)

_HYBRID_WRAPPERS: tuple[tuple[str, str], ...] = (
    ("Hey CROP, I'm studying for my exam — {claim} Explain it simply!", "{claim}"),
    ("Hi! Quick homework check: {claim} Break it down please.", "{claim}"),
    ("Can you help me verify this? {claim} Tell me why in plain English.", "{claim}"),
    ("Honestly I keep mixing this up: {claim}", "{claim}"),
)


def build_lora_sft_dataset(
    num_samples: int = 1600,
    seed: int = 42,
    targets_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Build balanced chat-format SFT samples across chat, concepts, hybrid extraction, and receipt narration."""
    rng = random.Random(seed)
    t_path = targets_path or (Path(__file__).resolve().parents[2] / "data" / "open_conjectures" / "targets.json")
    targets: list[dict[str, Any]] = []
    if t_path.is_file():
        targets = json.loads(t_path.read_text(encoding="utf-8")).get("conjectures", [])

    records: list[dict[str, Any]] = []

    def _add(task: str, user_text: str, assistant_text: str) -> None:
        records.append(
            {
                "task": task,
                "messages": [
                    {"role": "system", "content": CROP_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ],
            }
        )

    math_claims = [
        "For any connected graph, is the average degree at most the largest eigenvalue?",
        "Is the spectral radius at most the square root of the number of edges?",
        "For any tree, is the diameter at most 2 times the radius?",
        "For any triangle-free graph, is the number of edges at most (n^2) / 4?",
        "derivative of x^3 * sin(x)",
        "integral of sin(x) from 0 to pi",
        "solve ode y' = 2*y",
        "eigenvalues of [[2, 1], [1, 2]]",
        "For all real a > 0, b > 0, is (a + b)/2 >= sqrt(a*b)?",
        "gradient of x^2*y + y^3",
    ]

    for idx in range(num_samples):
        bucket = idx % 4
        if bucket == 0:
            q, a = rng.choice(_CHAT_PAIRS)
            if idx % 8 == 0:
                q = q.rstrip("!?.") + " please"
            _add("chat", q, a)
        elif bucket == 1:
            entry = rng.choice(MATH_CONCEPTS)
            alias = rng.choice(entry.aliases)
            q = rng.choice(
                [
                    f"What is {alias}?",
                    f"Explain {alias} simply.",
                    f"Can you define {alias} and give intuition?",
                    f"Teach me {entry.title} for a test.",
                ]
            )
            a = (
                f"{entry.title} ({entry.level}): {entry.summary} "
                f"Intuition: {entry.intuition} Key formula: ${entry.latex}$. "
                f"Try testing: `{entry.try_prompt}`"
            )
            _add("concept", q, a)
        elif bucket == 2:
            claim = rng.choice(math_claims)
            head_t, ans_t = rng.choice(_HYBRID_WRAPPERS)
            _add(
                "hybrid_extract",
                f"[EXTRACT_MATH_CLAIM] {head_t.format(claim=claim)}",
                ans_t.format(claim=claim),
            )
        else:
            if targets:
                t = rng.choice(targets)
                spec = parse_relation_prefix(t["prefix_tokens"], graph_class=t["graph_class"])
                tex = to_latex(spec)
                grp = t.get("group", "benchmark_true")
                if "refutable" in grp:
                    receipt = {
                        "status": "disproved",
                        "domain": "graph_theory",
                        "latex": tex,
                        "graph6": "C~",
                        "margin_50dp": "0.5505102572168219018",
                    }
                    ans = (
                        f"This claim (${tex}$) is FALSE — CROP disproved it. "
                        "Counterexample graph `C~` violates the inequality with a 50-digit verified margin of 0.5505102572168219018."
                    )
                elif "true" in grp:
                    receipt = {
                        "status": "proved",
                        "domain": "graph_theory",
                        "latex": tex,
                        "proof_steps": 2,
                    }
                    ans = (
                        f"Verified PROVED TRUE! CROP closed `${tex}$` formally in 2 symbolic deduction steps "
                        "inside the verified ProofEnv kernel (QED)."
                    )
                else:
                    receipt = {
                        "status": "unbroken",
                        "domain": "graph_theory",
                        "latex": tex,
                        "best_graph6": "EiP?",
                        "margin": 0.0,
                    }
                    ans = (
                        f"After exhaustive screening and reinforcement-learning search, `${tex}$` remains UNBROKEN. "
                        "Sharpest observed near-equality graph: `EiP?` (margin 0.0)."
                    )
            else:
                receipt = {"status": "solved", "domain": "calculus", "latex": r"\int_0^\pi \sin(x)\,dx = 2"}
                ans = "Solved deterministically in the calculus kernel: $\\int_0^\\pi \\sin(x)\\,dx = 2$."
            _add("receipt_narrate", f"[VERIFIED_RECEIPT] {json.dumps(receipt)}", ans)

    rng.shuffle(records)
    return records
