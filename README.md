<div align="center">

<img src="docs/assets/crop-logo.png" alt="CROP AI Emblem" width="112" />

# CROP — Conjecture · Refute · Optimize · Prove

**A Zero-Hallucination Neuro-Symbolic Discovery Engine for Spectral Graph Theory & Multi-Domain Mathematics**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1f2328?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-1f2328?style=flat-square&logo=pytorch&logoColor=white)](src/model/transformer.py)
[![Verification](https://img.shields.io/badge/Verification-SymPy%20%2B%2050--digit%20mpmath-1f2328?style=flat-square)](src/kernel/evaluator.py)
[![Math Brain](https://img.shields.io/badge/Math%20Brain-19.82M%20Params-1f2328?style=flat-square)](configs/model_20m.yaml)
[![Discoveries](https://img.shields.io/badge/Verified%20Records-291%20Logged-1f2328?style=flat-square)](data/discoveries/)
[![Ruff](https://img.shields.io/badge/Lint-Ruff%20Clean-1f2328?style=flat-square)](pyproject.toml)

[Overview](#overview) • [Live Showcase](#live-interface-showcase) • [Architecture](#multi-brain-architecture) • [Discovery Ledger](#verified-discovery-ledger) • [Quickstart](#quickstart) • [Training](#unified-training--self-play) • [Repository Layout](#repository-layout) • [Citation](#citation)

</div>

---

## Overview

Pure language models predict plausible mathematical text—which means they fabricate intermediate steps, miss subtle edge cases, and hallucinate counterexamples. **CROP** solves this by enforcing a strict firewall between **neural intuition** and **mathematical truth**.

Neural models in CROP guide creative search: parsing plain-English questions, proposing proof tactics inside **PUCT Monte Carlo Tree Search**, and shaping graph distributions inside **Cross-Entropy Reinforcement Learning**. Every mathematical claim, algebraic manipulation, counterexample graph, and numeric bound must independently pass deterministic verification inside an isolated symbolic + **50-digit arbitrary-precision** kernel before it ever reaches the user.

### Core Capabilities

- **Autonomous Graph Theory Discovery:** Generates valid graph-theoretic inequalities from an 89-token prefix grammar, proves true theorems symbolically inside a 22-tactic `ProofEnv` (+ self-growing verified `LemmaBank`), and disproves false conjectures with 50-digit `mpmath` counterexample witnesses.
- **Multi-Domain Deterministic Solver & Plotter:** Handles algebra systems, single-variable equation solving, symbolic derivatives, definite/indefinite integrals, limits, Taylor series, ODEs (`dsolve` + back-substitution check), exact rational matrix operations (eigenvalues, determinant, rank, trace, inverse), number theory, and real-analysis inequalities.
- **Interactive Inline AI Widgets:** Automatically renders live coordinate function plots with hover `(x, y)` crosshairs and shaded integral regions, eigenvalue spectrum bar charts, proof step timelines, and counterexample network visuals directly inside chat.
- **Modular Multi-Brain Firewall:** Isolates conversational fluency, domain routing, English-to-DSL translation, and theorem search into dedicated lightweight components protected by faithfulness and contradiction guards.
- **Zero-ML Isolated Verification Gate:** Replays and audits every logged discovery in a clean subprocess that explicitly blocks `torch` and neural weights from being imported.

---

## Live Interface Showcase

<div align="center">
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/demo-hyperenergetic.png" alt="Live Disproof of Gutman Hyperenergetic Conjecture" width="100%" /><br />
      <sub><strong>Live CE-RL Counterexample &amp; Eigenvalue Spectrum</strong><br />Disproves $E(G) \le 2n - 2$ (true for all $n \le 7$) by evolving an 8-vertex, 20-edge hyperenergetic graph in 24.9s, verified to 50 digits.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/demo-cubic-witness.jpg" alt="NP-Hard Cubic Domination Search and Witness" width="100%" /><br />
      <sub><strong>NP-Hard Frontier Search &amp; Sharpest Witness</strong><br />Explores $\alpha(G) \le 2\gamma(G)$ across evolved cubic graphs up to $n = 12$, refuses to guess, and surfaces $K_{3,3}$ as the sharpest witness.</sub>
    </td>
  </tr>
</table>
</div>

---

## Multi-Brain Architecture

CROP routes every incoming request deterministically first, dispatching conversational turns, concept lookups, multi-domain calculations, hybrid natural-language wrappers, and spectral graph discovery through verified boundaries:

```mermaid
flowchart TD
    U["User Prompt (Plain English / Math / Plot / Slash)"] --> R["Controller Router (Neural + Deterministic Guard)"]
    R -->|Casual Chat & Policy| L["Language Brain + Strict Identity & Output Guard"]
    R -->|Concept Inquiry| K["Grounded Math Encyclopedia"]
    R -->|Algebra / Calculus / Plot / ODE| G["Deterministic Math Kernel (SymPy + 50-dp mpmath)"]
    R -->|Graph Theory Conjecture| N["Narrator Middleman + Faithfulness Gate (89-Token Prefix DSL)"]
    R -->|Conversational + Math| H["Hybrid Firewall (Isolate Claim -> Verify Receipt -> Narrate)"]

    N --> S["64-Graph Canonical Screen -> PUCT MCTS Prover -> CE-RL Counterexample Search"]
    S --> A["Symbolic ProofEnv + 50-dp mpmath Audit Gate"]
    G --> W["Interactive Inline Widgets (Plots, Spectra, Proof Steps, Network Figures)"]
    A --> W
    K --> W
    H --> W
```

### Model & Verification Specifications

| Component | Module | Parameters | Precision & Role |
| :--- | :--- | ---: | :--- |
| **CROP Math Brain** (`CROPTransformer`) | [`src/model/`](src/model/transformer.py) | `19,823,255` | RoPE + SwiGLU Transformer with 4 heads (Value, Generator, Refuter Policy, Proof Tactic) |
| **Narrator Middleman** (`NarratorTransformer`) | [`src/narrator/`](src/narrator/model.py) | `7,502,336` | Seq2Seq English $\leftrightarrow$ DSL translator gated by deterministic faithfulness verification |
| **Chat & Concept Brain** (`ChatBrainTransformer`) | [`src/chat/`](src/chat/model.py) | `7,625,728` | Lightweight grounded conversational fallback |
| **Controller Router** (`ControllerNet`) | [`src/controller/`](src/controller/model.py) | `1,096,901` | Intent classifier dispatching across `CHAT`, `CONCEPT`, `GRAPH_MATH`, `GENERAL_MATH`, `HYBRID` |
| **LoRA Language Adapter** (`Qwen2.5-0.5B`) | [`src/language/`](src/language/engine.py) | `8,798,208` *(trainable)* | Fluent explanations and tutoring protected by Contradiction & Identity Guards |
| **Symbolic & Numeric Kernel** | [`src/kernel/`](src/kernel/) | `Deterministic` | Vectorized Tier-1 spectral invariants, SAT/MILP Tier-2 NP-hard invariants, 22-tactic `ProofEnv`, 50-digit `mpmath` |

---

## Verified Discovery Ledger

All discovery records stored under [`data/discoveries/`](data/discoveries/) are independently verified to 50 decimal digits and replayable via `crop audit`:

| Category | Verified Count | Verification Criterion | Storage |
| :--- | ---: | :--- | :--- |
| **Disproved Conjectures** | `110` | Counterexample graph audited at 50-dp `mpmath` precision | [`data/discoveries/disproved.jsonl`](data/discoveries/disproved.jsonl) |
| **Proved Theorems** | `59` | Closed symbolically step-by-step in `ProofEnv` | [`data/discoveries/proved.jsonl`](data/discoveries/proved.jsonl) |
| **Autonomously Created & Proved** | `19` | Novel conjectures sampled and proved without supervision | [`data/discoveries/created_and_proved.jsonl`](data/discoveries/created_and_proved.jsonl) |
| **Extremal Boundary Witnesses** | `80` | Sharpest surviving graphs + spectral saliency drivers | [`data/discoveries/extremal.jsonl`](data/discoveries/extremal.jsonl) |
| **Open Generated Conjectures** | `23` | Domain-safe candidates unbroken across screening batteries | [`data/discoveries/open_created.jsonl`](data/discoveries/open_created.jsonl) |
| **Benchmark & Frontier Targets** | `50` | Curated true, refutable, and frontier targets (`T01`–`T20`, `R01`–`R18`, `F01`–`F12`) | [`data/open_conjectures/targets.json`](data/open_conjectures/targets.json) |

Total logged mathematical discovery records: **`291`**.

---

## Quickstart

### 1. Environment Setup (Python 3.11+)

```bash
git clone https://github.com/vexcorez/CROP.git
cd CROP
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

*(Optional)* Install open-weights LoRA conversational dependencies (`transformers`, `peft`, `accelerate`) if running local Qwen2.5 LoRA adapters:

```bash
pip install -e ".[language]"
```

### 2. Launch the Web Interface

```bash
crop ui
```

Starts the local API server and opens the CROP Web UI in your browser (default `http://127.0.0.1:8765`). Any compatible checkpoints placed inside `checkpoints/` (`latest.pt`, `controller_weights.pt`, `chat_weights.pt`, `narrator_weights.pt`, `language_lora/`) load automatically on startup.

### 3. CLI Usage & Example Queries

```bash
# Prove a spectral graph theory theorem step-by-step:
crop ask "For any connected graph, is the average degree at most the largest eigenvalue?"

# Disprove a conjecture live and emit the canonical graph6 witness + 50-digit margin:
crop ask "For any connected graph, is the graph energy at most 2n - 2?"

# Plot functions or solve calculus/algebra deterministically:
crop ask "plot sin(x), cos(x) * exp(-x/5) from 0 to 12"
crop ask "integral of sin(x) from 0 to pi"

# Generate and screen novel graph conjectures:
crop conjecture --count 5

# Replay and audit all logged discoveries inside a zero-ML isolated subprocess + export LaTeX:
crop audit --export-latex
```

---

## Unified Training & Self-Play

CROP supports end-to-end training of all modular brains from a single orchestrator (`src/train/unified_trainer.py`) with `bfloat16`/`float16` mixed precision, wall-clock checkpoint resumption, and Drive/Colab integration:

```bash
python -m src.train.unified_trainer \
  --config configs/selfplay_multi_epoch.yaml \
  --model-config configs/model_20m.yaml \
  --checkpoint-dir checkpoints/v2_unified \
  --discoveries-dir data/discoveries \
  --controller-epochs 15 \
  --chat-epochs 10 \
  --selfplay-epochs 15 \
  --train-lora-language \
  --lora-epochs 3 \
  --lora-samples 1600 \
  --resume latest
```

Ready-to-run cloud training wrappers are available in [`notebooks/01_pretrain_l4.ipynb`](notebooks/01_pretrain_l4.ipynb), [`notebooks/02_selfplay_a100.ipynb`](notebooks/02_selfplay_a100.ipynb), and [`notebooks/03_unified_v2_gpu_train.ipynb`](notebooks/03_unified_v2_gpu_train.ipynb).

### Frontend Development

```bash
cd app/web
npm install
npm run build   # Outputs production static bundle into app/static/
```

---

## Repository Layout

```text
CROP/
├── app/                      # HTTP server, SSE streaming telemetry API, & React + Vite UI
│   ├── web/                  # Source React components (InlineWidgets, RichMathText, PromptBar)
│   └── static/               # Compiled production frontend assets served by `crop ui`
├── configs/                  # Model hyperparameters, DSL vocab, self-play schedules, & identity config
├── data/
│   ├── discoveries/          # Verified JSONL logs (proved, disproved, extremal, open conjectures)
│   └── open_conjectures/     # 50 curated benchmark & frontier targets
├── docs/assets/              # Brand logo and live UI verification captures
├── notebooks/                # Google Colab GPU pretraining & unified multi-epoch wrappers
├── src/
│   ├── audit/                # Zero-ML isolated verifier, named-graph matcher, & LaTeX dossier exporter
│   ├── chat/                 # Grounded concept encyclopedia, ChatBrain, & strict identity guard
│   ├── controller/           # Domain classification & hybrid firewall router
│   ├── data/                 # Parallel synthetic conjecture & proof factory
│   ├── dsl/                  # 89-token canonical prefix AST language, SymPy & LaTeX emitters
│   ├── kernel/               # Fast/Exact graph invariants, LemmaBank, ProofEnv, & general math kernel
│   ├── language/             # Open-weights LoRA trainer & Contradiction Guard inference engine
│   ├── model/                # 19.82M RoPE/SwiGLU multi-task Transformer
│   ├── narrator/             # English <-> DSL Seq2Seq Narrator & faithfulness gate
│   ├── search/               # PUCT MCTS prover, Cross-Entropy RL refuter, & extremal optimizer
│   └── train/                # Pretraining & unified multi-brain self-play orchestrator
└── tests/                    # Automated Pytest verification & integration test suite
```

---

## Soundness & Testing Gate

Every pull request and release must maintain strict lint cleanliness and 100% deterministic verification pass rates:

```bash
ruff check src tests app
pytest -v
```

- **Zero-ML Audit Guarantee:** [`src/audit/_isolated_worker.py`](src/audit/_isolated_worker.py) blocks `torch` imports at runtime and re-verifies every theorem and counterexample exclusively with exact SymPy deduction and 50-digit `mpmath` evaluation.

---

## Roadmap

- Expand symbolic `ProofEnv` lemma extraction for planar, claw-free, and regular graph families.
- Extend `LemmaBank` automatic conjecture-to-lemma promotion across multi-epoch self-play runs.
- Add multivariable surface / contour projections to the inline plotting widget suite.
- Support automated LaTeX research dossier exports directly from Chat sessions.

---

## Citation

If you build upon CROP or reference its verified discovery benchmarks, please cite:

```bibtex
@software{harrah2026crop,
  author       = {Abu Harrah, Ali},
  title        = {CROP: A Zero-Hallucination Neuro-Symbolic Discovery Engine for Spectral Graph Theory and Mathematics},
  year         = {2026},
  url          = {https://github.com/vexcorez/CROP}
}
```
