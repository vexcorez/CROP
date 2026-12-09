# CROP Mathematical Discovery Engine — Workspace Rules

## 1. Mathematical Soundness (Non-Negotiable)
- NEVER treat neural network output as mathematical truth. Every generated conjecture, counterexample graph, extremal bound, and proof step MUST pass deterministic verification in `src/kernel/`.
- Fast floating-point tolerances (eps = 1e-7) are permitted ONLY during RL reward shaping. Before logging ANY counterexample or extremal claim to `data/discoveries/`, re-verify with exact integer/rational arithmetic or `mpmath` at 50 decimal digits of precision.
- Every counterexample graph MUST be verified as simple, undirected, loopless, finite, and matching all required class predicates (default: connected on n >= 3 vertices).
- Never allow infinite or NaN invariant values to enter neural inputs or evaluators. All Tier-1 invariants MUST be finite real numbers on all connected graphs with n >= 3.

## 2. Two-Tier Compute Hygiene
- Tier-1 invariants (`src/kernel/invariants_fast.py`) MUST run in polynomial time using vectorized NumPy/SciPy and NetworkX.
- Tier-2 NP-hard invariants (`src/kernel/invariants_exact.py`) MUST enforce explicit per-graph timeouts and MUST NEVER run inside the inner RL sampling loop over large batches—run them only on small graphs (n <= 28) or top-K filtered finalists.
- All PyTorch code MUST support `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and `torch.compile()` with seamless fallback to local CPU.
- Set deterministic random seeds across `random`, `numpy`, and `torch` in every benchmark, data generator, and training script.

## 3. Code Architecture & Testing Gate
- Keep all reusable logic inside `src/` as strictly typed Python 3.11+ modules with docstrings. Notebooks in `notebooks/` MUST remain thin orchestration wrappers.
- Never silently swallow numerical or symbolic exceptions. Catch domain errors (`ZeroDivisionError`, negative `sqrt`, solver timeouts) explicitly and return structured invalid flags.
- After implementing or editing any module in `src/`, ALWAYS create or update corresponding `pytest` unit tests in `tests/`, execute `pytest`, and verify 100% pass rate before reporting completion.
