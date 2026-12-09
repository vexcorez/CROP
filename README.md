<p align="center">
  <img src="docs/assets/crop-logo.png" alt="CROP AI Logo" width="120" />
</p>

# CROP — Conjecture · Refute · Optimize · Prove

**CROP** is an open-source, zero-hallucination neuro-symbolic AI engine for **graph theory discovery**. You can ask it mathematical questions in **plain English**, and it will search for a formal symbolic proof, hunt for a counterexample graph verified to **50 decimal places**, or generate sharp new conjectures—without ever making up fake math.

---

## How the Two-Brain Architecture Works

CROP separates **language translation** from **mathematical truth** so human usability never compromises rigor:

1. **The Narrator Brain (`src/narrator/`) — The English Middleman:**
   - Reads your plain-English question (e.g. *"Is the largest eigenvalue at most the square root of the number of edges?"*).
   - Translates it into CROP's 89-token mathematical prefix tree (strictly checked by `src/dsl/tokenizer.py`).
   - Turns the Math Brain's result (proof steps or counterexample graph) back into a clear, readable explanation.
2. **The Math Brain (`src/model/`, `src/search/`, `src/kernel/`) — Zero Hallucination:**
   - A **19.82M-parameter Transformer** guides proof search (PUCT MCTS) and counterexample generation (Cross-Entropy RL).
   - **Every claim is checked deterministically:** proofs are replayed step-by-step inside `ProofEnv` (`src/kernel/tactics.py`), and counterexamples are re-verified at **50-digit `mpmath` precision** (`src/kernel/evaluator.py`).

---

## Quickstart (2 Minutes on Local CPU)

```bash
git clone https://github.com/vexcorez/CROP.git
cd CROP
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Launch the Web UI (Recommended)
```bash
# Starts the local CROP API server and opens the dark glassmorphic UI at http://127.0.0.1:8765:
crop ui
```

### Ask CROP Questions in Plain English
```bash
# Proves a theorem step-by-step:
crop ask "For any connected graph, is the average degree at most the largest eigenvalue?"

# Refutes a false conjecture with a 50-digit verified counterexample (K_4):
crop ask "Is the spectral radius at most the square root of the number of edges?"

# Generate new conjectures, audit discoveries, and export LaTeX:
crop conjecture --count 5
crop audit --export-latex
```

### Launch the Interactive Web UI
```bash
pip install streamlit
streamlit run app/dashboard.py
```

---

## Project Layout

- `src/dsl/` — 89-token prefix-tree language, AST canonicalizer, and SymPy/LaTeX converters
- `src/kernel/` — Polynomial-time spectral invariants, exact MILP/SAT solvers, 50-digit `mpmath` audit, and 22-tactic symbolic `ProofEnv`
- `src/model/` — 19.82M-parameter multi-task RoPE/SwiGLU Transformer (4 specialized heads)
- `src/narrator/` — English ↔ DSL `NarratorTransformer` and zero-hallucination `NarratorBrain` explainer
- `src/search/` — Cross-Entropy RL counterexample hunter, extremal optimizer, PUCT MCTS prover, and closed-loop self-play orchestrator
- `src/audit/` — Zero-ML isolated subprocess verifier, famous-graph matcher (`Petersen`, `Heawood`, `McGee`, `Clebsch`, `Shrikhande`, `Hoffman-Singleton`), and LaTeX dossier exporter
- `notebooks/` — Thin Google Colab L4 (`01_pretrain_l4.ipynb`) and A100 (`02_selfplay_a100.ipynb`) training wrappers
- `tests/` — Full unit & integration test suite (`pytest`)
