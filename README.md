<div align="center">

<img src="docs/assets/crop-logo.png" alt="CROP Logo" width="108" />

# CROP — Conjecture · Refute · Optimize · Prove

**A zero-hallucination neuro-symbolic engine for spectral graph theory and general math**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1f2328?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-1f2328?style=flat-square&logo=pytorch&logoColor=white)](src/model/transformer.py)
[![Verification](https://img.shields.io/badge/Verifier-SymPy%20%2B%2050dp%20mpmath-1f2328?style=flat-square)](src/kernel/evaluator.py)
[![Math Brain](https://img.shields.io/badge/Math%20Brain-19.82M%20Params-1f2328?style=flat-square)](configs/model_20m.yaml)
[![Discoveries](https://img.shields.io/badge/Verified%20Logs-291%20Entries-1f2328?style=flat-square)](data/discoveries/)

[Why I Built This](#why-i-built-this) · [Architecture](#architecture) · [Live Captures](#live-captures) · [Discovery Logs](#verified-discovery-logs) · [Quickstart](#quickstart) · [Training Notes](#training--dev-notes)

</div>

---

## Why I Built This

I got tired of watching language models write super confident math proofs that fall apart the second you check line 3. For a while I tried prompting bigger models, and they still hallucinated counterexamples or skipped domain edge cases.

So instead of asking one big LLM to do everything, **CROP** splits *creative intuition* from *mathematical truth*. The neural models (a 19.82M-param Transformer + lightweight router/narrator helpers) only **propose** proof tactics, graph candidates, and translations. Everything is forced through a deterministic symbolic + 50-digit `mpmath` kernel before it ever hits your screen. If a step fails monotonicity, or a counterexample doesn't survive 50 decimal places of precision, it gets thrown out.

> **Sanity-check rule:** Nothing neural is ever trusted as ground truth. Even the final audit runs in a separate subprocess ([`src/audit/_isolated_worker.py`](src/audit/_isolated_worker.py)) that explicitly blocks `import torch`.

---

## Architecture

<div align="center">
  <img src="docs/assets/crop-architecture-flowchart.jpg" alt="CROP Generator-Verifier Discovery Architecture" width="100%" />
</div>

The pipeline works like a strict **Generator–Verifier** loop with a front-door firewall:

1. **Front Gate (`ControllerRouter` + Faithfulness Check):** Separates casual conversation (`Language Brain`) from actual math. Graph-theory claims get translated into an 89-token prefix AST ([`src/dsl/tokenizer.py`](src/dsl/tokenizer.py)) and checked so the neural translator can't silently drop a `1.5x` multiplier or swap $\alpha(G)$ for $\chi(G)$.
2. **64-Graph Fast Screen:** Before spending search budget, every conjecture runs against a 64-graph canonical battery. Most obviously false bounds die in `< 0.1s` right here.
3. **PUCT MCTS Prover (`ProofEnv`):** Uses 22 verified graph-theory tactics (Handshaking, Rayleigh quotient, Perron-Frobenius, Wilf, Mantel, McClelland, Cauchy-Schwarz Zagreb, etc.) plus a growing `LemmaBank` to close symbolic proofs step-by-step.
4. **Cross-Entropy RL Counterexample Hunt:** When a claim survives MCTS without closing, CROP evolves simple connected graphs across node orders ($n = 4 \to 12+$) until it either finds a 50-digit verified violation or hits its budget and returns `Unbroken` with the sharpest near-equality witness.

### Component Breakdown

| Component | Path | Params | What It Actually Does |
| :--- | :--- | ---: | :--- |
| **Math Brain** (`CROPTransformer`) | [`src/model/`](src/model/transformer.py) | `19,823,255` | RoPE + SwiGLU Transformer guiding MCTS tactic priors, graph generation, and value estimates |
| **Narrator** (`NarratorTransformer`) | [`src/narrator/`](src/narrator/model.py) | `7,502,336` | English $\leftrightarrow$ 89-token prefix DSL translator behind a deterministic faithfulness gate |
| **Controller** (`ControllerNet`) | [`src/controller/`](src/controller/model.py) | `1,096,901` | Fast intent router (`CHAT`, `CONCEPT`, `GRAPH_MATH`, `GENERAL_MATH`, `HYBRID`) |
| **Chat Fallback** (`ChatBrainTransformer`) | [`src/chat/`](src/chat/model.py) | `7,625,728` | Offline CPU fallback for greetings and grounded concept lookups |
| **LoRA Adapter** (`Qwen2.5-0.5B`) | [`src/language/`](src/language/engine.py) | `8,798,208` *(trainable)* | Natural chat & concept explanations with an output sanitizer + identity guard |
| **Math Kernel** | [`src/kernel/`](src/kernel/) | `Deterministic` | Vectorized Tier-1 spectral math, SAT/MILP Tier-2 invariants, `ProofEnv`, and 2D plotting |

---

## Live Captures

<div align="center">
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/demo-hyperenergetic.png" alt="Live Disproof of Gutman Hyperenergetic Conjecture" width="100%" /><br />
      <sub><strong>Gutman's $E(G) \le 2n - 2$ disproved live at $n = 8$</strong><br />Every graph up to $n = 7$ passes, so CE-RL had to evolve an 8-vertex, 20-edge hyperenergetic graph from scratch (24.9s on CPU, verified to 50 digits).</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/demo-cubic-witness.jpg" alt="NP-Hard Cubic Domination Search and Witness" width="100%" /><br />
      <sub><strong>NP-hard cubic $\alpha(G) \le 2\gamma(G)$ search</strong><br />Evolved cubic graphs up to $n = 12$ without finding a violation, refused to bluff a proof, and pinned $K_{3,3}$ as the sharpest witness ($\text{margin} = -1$).</sub>
    </td>
  </tr>
</table>
</div>

Aside from graph theory, the deterministic kernel ([`src/kernel/general_math.py`](src/kernel/general_math.py)) also handles derivatives, shaded definite integrals, limits, Taylor series, ODEs, exact rational matrix operations, and interactive 2D function plots right inside chat (`plot sin(x) * exp(-x/5) from 0 to 12`).

---

## Verified Discovery Logs

Everything in [`data/discoveries/`](data/discoveries/) was produced during self-play runs and verified at 50-digit precision:

| Log | Count | Notes | File |
| :--- | ---: | :--- | :--- |
| **Disproved** | `110` | Canonical `graph6` + 50-digit violation margin | [`disproved.jsonl`](data/discoveries/disproved.jsonl) |
| **Proved** | `59` | Full tactic trace replayable in `ProofEnv` | [`proved.jsonl`](data/discoveries/proved.jsonl) |
| **Created & Proved** | `19` | Conjectures sampled and closed autonomously | [`created_and_proved.jsonl`](data/discoveries/created_and_proved.jsonl) |
| **Extremal Witnesses** | `80` | Tightest surviving graphs + spectral drivers | [`extremal.jsonl`](data/discoveries/extremal.jsonl) |
| **Open Candidates** | `23` | Domain-safe conjectures unbroken on screening batteries | [`open_created.jsonl`](data/discoveries/open_created.jsonl) |
| **Target Suite** | `50` | Benchmark + frontier conjectures (`T01`–`T20`, `R01`–`R18`, `F01`–`F12`) | [`targets.json`](data/open_conjectures/targets.json) |

---

## Quickstart

Requires Python 3.11+ (runs on CPU out of the box; GPU optional).

```bash
git clone https://github.com/vexcorez/CROP.git
cd CROP
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
# Optional: install transformers + peft + accelerate if using local Qwen2.5 LoRA weights
# pip install -e ".[language]"
```

Launch the local web UI (loads compatible weights from `checkpoints/` automatically if present):

```bash
crop ui
```

Or run queries straight from the terminal:

```bash
crop ask "For any connected graph, is the average degree at most the largest eigenvalue?"
crop ask "For any connected graph, is the graph energy at most 2n - 2?"
crop ask "plot sin(x), cos(x) from -pi to pi"
crop conjecture --count 5
crop audit --export-latex
```

If you're editing the React frontend (`app/web/`):

```bash
cd app/web
npm install
npm run build   # outputs compiled assets to app/static/
```

---

## Training & Dev Notes

You can train all brains end-to-end with wall-clock checkpointing via [`src/train/unified_trainer.py`](src/train/unified_trainer.py) (or use [`notebooks/03_unified_v2_gpu_train.ipynb`](notebooks/03_unified_v2_gpu_train.ipynb) on Colab):

```bash
python -m src.train.unified_trainer \
  --config configs/selfplay_multi_epoch.yaml \
  --model-config configs/model_20m.yaml \
  --checkpoint-dir checkpoints/v2_unified \
  --discoveries-dir data/discoveries \
  --controller-epochs 15 --chat-epochs 10 --selfplay-epochs 15 \
  --train-lora-language --lora-epochs 3 --lora-samples 1600 \
  --resume latest
```

**A few lessons learned the hard way while building this:**
- **Checkpoint clobbering (`latest.pt`):** Early on, `narrator_latest.pt` accidentally overwrote the 20M Math Brain's `latest.pt` on Drive because both shared `save_checkpoint(..., update_latest=True)`. Fixed in [`src/utils/telemetry.py`](src/utils/telemetry.py) by isolating non-math checkpoints and validating `(89, 384)` embedding shapes on load.
- **Colab T4 `bfloat16` fallback:** Training scripts were originally written for L4/A100 `bf16`. Guarded AMP autocast with `torch.cuda.is_bf16_supported()` so T4 High-RAM runs cleanly without crashing.
- **Tier-2 NP-hard guardrails:** Computing $\alpha(G)$, $\chi(G)$, or $\gamma(G)$ via `python-sat` / `scipy.optimize.milp` inside an RL population loop is a great way to freeze your machine. Tier-2 invariants in [`src/kernel/invariants_exact.py`](src/kernel/invariants_exact.py) enforce per-graph timeouts and only run on small graphs ($n \le 28$) or top-$K$ finalists.
- **Decimal multipliers in English:** Tokenizing `1.5 * d_avg` originally split `1.5` into `['1', '5']`. Fixed with exact `fractions.Fraction` parsing before AST construction.

### Tests & Linting

```bash
ruff check src tests app
pytest -v
```

---

## Repo Layout

```text
CROP/
├── app/                 # Local HTTP/SSE server + React/Vite UI (compiled into app/static/)
├── configs/             # Model specs, DSL vocab, self-play configs, identity.yaml
├── data/
│   ├── discoveries/     # 291 verified proof/counterexample/extremal JSONL records
│   └── open_conjectures/# 50 curated benchmark & frontier targets
├── docs/assets/         # Logo, architecture diagram, and live UI captures
├── notebooks/           # Colab L4 / A100 / unified v2 training wrappers
├── src/
│   ├── audit/           # Zero-ML subprocess verifier, named-graph matcher, LaTeX export
│   ├── chat/            # Concept encyclopedia, ChatBrain, identity & leak guards
│   ├── controller/      # Intent router & hybrid firewall
│   ├── data/            # Synthetic conjecture & proof generator
│   ├── dsl/             # 89-token prefix grammar, canonicalizer, SymPy/LaTeX emitters
│   ├── kernel/          # Fast/exact invariants, LemmaBank, ProofEnv, general math + plotting
│   ├── language/        # Qwen2.5 LoRA trainer + contradiction-guarded inference
│   ├── model/           # 19.82M RoPE/SwiGLU Transformer (4 specialized heads)
│   ├── narrator/        # English <-> DSL Seq2Seq middleman + faithfulness gate
│   ├── search/          # MCTS prover, CE-RL refuter, extremal optimizer, self-play loop
│   └── train/           # Pretraining & unified multi-brain trainer
└── tests/               # Pytest unit & integration suite
```

---

## Citation

Built by **Ali Abu Harrah** (2026) — high school student & independent researcher from Saudi Arabia.

```bibtex
@software{harrah2026crop,
  author       = {Abu Harrah, Ali},
  title        = {CROP: A Zero-Hallucination Neuro-Symbolic Engine for Spectral Graph Theory and Mathematics},
  year         = {2026},
  url          = {https://github.com/vexcorez/CROP}
}
```
