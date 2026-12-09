---
name: math-verification-gate
description: Independently verifies candidate counterexamples, newly created conjectures, extremal bounds, and symbolic proofs before writing to data/discoveries/. Use whenever any search or self-play run produces a mathematical hit.
---

# Mathematical Verification Gate

1. **Counterexample Audit:** Reconstruct the graph from its canonical `graph6` string, verify all hypothesis predicates (e.g., `connected`, `cubic`, `triangle_free`), recompute LHS and RHS at 50-digit `mpmath` precision (or exact rational/MILP for integer invariants), and require violation margin > 1e-9.
2. **Created-Conjecture Non-Triviality Filter:** Reject any candidate inequality that simplifies symbolically to a constant tautology (0 <= 0), contains a domain singularity, or fails on the 500-graph canonical screening battery (paths, cycles, stars, complete, complete bipartite, trees, cages, Petersen, Paley, and random connected graphs).
3. **Independent Proof Replay:** Replay every tactic sequence from initial goal to `QED` inside a clean Python subprocess importing ONLY `src/dsl/` and `src/kernel/tactics.py` (no neural model imports).
4. **Deduplication:** Store canonical AST hashes for conjectures and canonical `graph6` hashes for counterexamples so duplicates are never logged.
