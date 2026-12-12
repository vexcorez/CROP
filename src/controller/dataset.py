"""Synthetic training dataset generator for ControllerNet across all 5 routing classes."""

from __future__ import annotations

import random
from typing import Any

from src.chat.knowledge import MATH_CONCEPTS
from src.controller.model import ROUTE_LABELS, ControllerTokenizer

_CHAT_SAMPLES: tuple[str, ...] = (
    "hello",
    "hi",
    "hey crop",
    "good morning",
    "how are you",
    "who are you",
    "what can you do",
    "help me get started",
    "thanks a lot",
    "thank you!",
    "can we chat",
    "nice work",
)

_GRAPH_SAMPLES: tuple[str, ...] = (
    "For any connected graph, is the average degree at most the largest eigenvalue?",
    "Is the spectral radius at most the square root of the number of edges?",
    "For any triangle-free graph, is the spectral radius at most the square root of the number of edges?",
    "For any tree, is the diameter at most 2 times the radius?",
    "For any tree, is the diameter at most 1.5 times the radius?",
    "For any connected graph, is the chromatic number at most the spectral radius plus 1?",
    "For any connected graph, is the graph energy at most the square root of 2 * m * n?",
    "For any triangle-free graph, is the number of edges at most (n^2) / 4?",
    "For any bipartite graph, is the spectral radius plus 1 at most the number of edges?",
    "/conjecture",
    "/audit",
)

_GENERAL_SAMPLES: tuple[str, ...] = (
    "solve x^2 - 5*x + 6 = 0",
    "solve x + y = 5, x - y = 1",
    "factor x^3 - 6*x^2 + 11*x - 6",
    "derivative of x^3 * sin(x)",
    "partial derivative of x^2 * y with respect to x",
    "gradient of x^2*y + y^3",
    "integral of sin(x) from 0 to pi",
    "integral of x * exp(x)",
    "limit of sin(x) / x as x approaches 0",
    "taylor series of exp(x)",
    "solve ode y' = 2*y",
    "dsolve y'' + y = 0",
    "eigenvalues of [[2, 1], [1, 2]]",
    "determinant of [[3, 1], [2, 4]]",
    "inverse of [[1, 2], [3, 4]]",
    "rank of [[1, 2], [2, 4]]",
    "choose(10, 3)",
    "factorial(6)",
    "is 104729 prime?",
    "totient of 36",
    "factorize 2026",
    "gcd(48, 180)",
    "for all integers n >= 1, is n^2 + n + 41 prime?",
    "For all real x > 0, is x + 1/x >= 2?",
    "For all real a > 0, b > 0, is (a + b)/2 >= sqrt(a*b)?",
    "For all real x, is x^2 >= x?",
    "For all real x, is exp(x) >= 1 + x?",
)

_WRAPPERS_HEAD: tuple[str, ...] = (
    "Hey CROP, I'm studying for my exam —",
    "Hi! Quick homework check:",
    "Hey there, can you check if",
    "I'm confused about this problem,",
    "Please help me with this test question:",
)

_WRAPPERS_TAIL: tuple[str, ...] = (
    "Explain it simply!",
    "Explain in plain English please.",
    "Break it down simply for me.",
    "Can you explain why simply?",
)


def build_controller_dataset(num_per_class: int = 300, seed: int = 42) -> list[dict[str, Any]]:
    """Build balanced tokenized routing examples across CHAT, CONCEPT, GRAPH_MATH, GENERAL_MATH, HYBRID."""
    rng = random.Random(seed)
    tok = ControllerTokenizer()
    label_to_id = {name: i for i, name in enumerate(ROUTE_LABELS)}
    records: list[dict[str, Any]] = []

    def _add(text: str, route: str) -> None:
        records.append(
            {
                "text": text,
                "input_ids": tok.encode(text, max_len=96),
                "label": label_to_id[route],
                "route": route,
            }
        )

    for _ in range(num_per_class):
        base = rng.choice(_CHAT_SAMPLES)
        _add(rng.choice([base, f"{base}!", f"{base} CROP", f"{base}, can you talk?"]), "CHAT")

        entry = rng.choice(MATH_CONCEPTS)
        alias = rng.choice(entry.aliases)
        _add(
            rng.choice([f"what is {alias}?", f"explain {alias}", f"can you define {alias}?", f"intuition behind {alias}"]),
            "CONCEPT",
        )

        _add(rng.choice(_GRAPH_SAMPLES), "GRAPH_MATH")
        _add(rng.choice(_GENERAL_SAMPLES), "GENERAL_MATH")

        math_q = rng.choice(_GRAPH_SAMPLES[:-2] + _GENERAL_SAMPLES)
        _add(f"{rng.choice(_WRAPPERS_HEAD)} {math_q} {rng.choice(_WRAPPERS_TAIL)}", "HYBRID")

    rng.shuffle(records)
    return records
