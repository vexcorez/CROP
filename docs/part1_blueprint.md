FieldSpecificationSystem NameCROP (Conjecture · Refute · Optimize · Prove)Part 1 ScopePhase 0 (Workspace & Agent Brain) · Phase 1 (Prefix-Tree DSL) · Phase 2 (Deterministic Math Kernel & SymPy Proof Engine)Execution EnvironmentLocal CPU inside Google Antigravity IDETarget Colab Compute Units0 units (cloud GPUs stay idle until all Part 1 local verification gates pass)Target DomainSpectral & Extremal Graph Theory (simple, finite, undirected, connected graphs $G$ on $n \ge 3$ vertices)Section 1: Phase 0 — Workspace Architecture & Environment Setup1.1 Exact Repository TreeInitialize this exact directory layout at the root of your workspace (crop-math-ai/) so Antigravity discovers AGENTS.md, loads modular Agent Skills from .agents/skills/, and keeps Colab notebooks thin wrappers over src/:Plaintextcrop-math-ai/
├── AGENTS.md
├── pyproject.toml
├── .gitignore
├── docs/
│   └── PART_1_MASTER_BLUEPRINT.md
├── .agents/
│   └── skills/
│       ├── colab-gpu-runner/
│       │   └── SKILL.md
│       └── math-verification-gate/
│           └── SKILL.md
├── configs/
│   ├── dsl_vocab.json
│   ├── model_20m.yaml
│   └── selfplay_loop.yaml
├── src/
│   ├── __init__.py
│   ├── dsl/
│   │   ├── __init__.py
│   │   ├── ast_nodes.py
│   │   ├── tokenizer.py
│   │   └── generator.py
│   ├── kernel/
│   │   ├── __init__.py
│   │   ├── invariants_fast.py
│   │   ├── invariants_exact.py
│   │   ├── predicates.py
│   │   ├── evaluator.py
│   │   └── tactics.py
│   ├── model/                      # Built in Part 2 (Phase 3)
│   │   └── __init__.py
│   ├── search/                     # Built in Part 2 (Phase 5)
│   │   └── __init__.py
│   └── audit/                      # Built in Part 2 (Phase 6)
│       └── __init__.py
├── notebooks/                      # Built in Part 2 (Phases 4–5)
├── data/
│   ├── open_conjectures/
│   │   └── targets.json
│   └── discoveries/
│       └── .gitkeep
└── tests/
    ├── test_dsl.py
    ├── test_kernel.py
    ├── test_evaluator.py
    └── test_tactics.py
1.2 Local & Colab Setup CommandsRun these once in Antigravity's integrated terminal, and verify the official Google Colab extension is installed and authenticated with your Google AI Pro account:Bashmkdir -p crop-math-ai && cd crop-math-ai
git init
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"
1.3 Drop-In File: pyproject.tomlIni, TOML[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "crop-math-ai"
version = "0.1.0"
description = "Neuro-symbolic Conjecture-Refute-Optimize-Prove engine for spectral and extremal graph theory."
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26.0",
    "scipy>=1.13.0",
    "networkx>=3.3",
    "sympy>=1.13.0",
    "mpmath>=1.3.0",
    "python-sat>=1.8.dev13",
    "pyyaml>=6.0.1",
    "torch>=2.4.0",
    "tqdm>=4.66.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-timeout>=2.3.1",
    "ruff>=0.5.0",
]
conjectures = [
    "txgraffiti>=0.4.0",
]

[tool.setuptools.packages.find]
where = ["."]
include = ["src*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"
Section 2: Antigravity Workspace Brain (AGENTS.md + Agent Skills)Create these three files verbatim before sending any build prompts to Antigravity's Agent Manager.2.1 Drop-In File: AGENTS.mdMarkdown# CROP Mathematical Discovery Engine — Workspace Rules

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
2.2 Drop-In File: .agents/skills/colab-gpu-runner/SKILL.mdMarkdown---
name: colab-gpu-runner
description: Prepares, validates, and executes PyTorch training and self-play notebooks on Google Colab Pro L4 or A100 GPUs while protecting compute units and Drive checkpoints. Use whenever running GPU workloads in notebooks/.
---

# Colab GPU Runner Protocol

1. **Zero-Cost CPU Dry Run:** Before connecting to a Colab GPU kernel, run the target entry point locally on CPU with `--dry-run --steps 2 --batch-size 4` to confirm clean imports, tensor shapes, and finite loss values.
2. **Thin Notebook Sync:** Verify the notebook in `notebooks/` mounts Google Drive (`/content/drive/MyDrive/crop_checkpoints/`), pulls the current `src/` commit, enables `bfloat16` mixed precision, and logs peak VRAM.
3. **Hard Wall-Clock Guardrail:** Pass `--max-wall-minutes` (typical default: 90 min on L4, 60 min on A100) so the loop saves a checkpoint cleanly and exits before idle compute burn occurs.
4. **Checkpoint & Discovery Verification:** Confirm latest `.pt` weights, `metrics.jsonl`, and any candidate hits in `data/discoveries/` are flushed to Drive before shutting down the runtime.
2.3 Drop-In File: .agents/skills/math-verification-gate/SKILL.mdMarkdown---
name: math-verification-gate
description: Independently verifies candidate counterexamples, newly created conjectures, extremal bounds, and symbolic proofs before writing to data/discoveries/. Use whenever any search or self-play run produces a mathematical hit.
---

# Mathematical Verification Gate

1. **Counterexample Audit:** Reconstruct the graph from its canonical `graph6` string, verify all hypothesis predicates (e.g., `connected`, `cubic`, `triangle_free`), recompute LHS and RHS at 50-digit `mpmath` precision (or exact rational/MILP for integer invariants), and require violation margin > 1e-9.
2. **Created-Conjecture Non-Triviality Filter:** Reject any candidate inequality that simplifies symbolically to a constant tautology (0 <= 0), contains a domain singularity, or fails on the 500-graph canonical screening battery (paths, cycles, stars, complete, complete bipartite, trees, cages, Petersen, Paley, and random connected graphs).
3. **Independent Proof Replay:** Replay every tactic sequence from initial goal to `QED` inside a clean Python subprocess importing ONLY `src/dsl/` and `src/kernel/tactics.py` (no neural model imports).
4. **Deduplication:** Store canonical AST hashes for conjectures and canonical `graph6` hashes for counterexamples so duplicates are never logged.
Section 3: Phase 1 — Mathematical DSL & Prefix-Tree SpecificationEvery conjecture, bound, and proof state is represented as a flat prefix-notation token sequence backed by a strict Abstract Syntax Tree (AST). Prefix notation eliminates parentheses, prevents syntax ambiguity, and keeps the vocabulary compact enough for a 20M-parameter Transformer.3.1 Drop-In File: configs/dsl_vocab.jsonSave this complete 96-token vocabulary into configs/dsl_vocab.json:JSON{
  "version": "1.0.0",
  "max_seq_len": 64,
  "max_expr_depth": 5,
  "tokens": {
    "PAD":           { "id": 0,  "category": "control",    "arity": 0, "latex": "" },
    "BOS":           { "id": 1,  "category": "control",    "arity": 0, "latex": "" },
    "EOS":           { "id": 2,  "category": "control",    "arity": 0, "latex": "" },
    "SEP":           { "id": 3,  "category": "control",    "arity": 0, "latex": "\\; | \\;" },
    "CONJECTURE":    { "id": 4,  "category": "mode",       "arity": 0, "latex": "" },
    "DISPROVE":      { "id": 5,  "category": "mode",       "arity": 0, "latex": "" },
    "EXTREMAL":      { "id": 6,  "category": "mode",       "arity": 0, "latex": "" },
    "PROVE":         { "id": 7,  "category": "mode",       "arity": 0, "latex": "" },

    "CLASS_CONN":    { "id": 8,  "category": "predicate",  "arity": 0, "latex": "\\text{connected}" },
    "CLASS_TREE":    { "id": 9,  "category": "predicate",  "arity": 0, "latex": "\\text{tree}" },
    "CLASS_BIP":     { "id": 10, "category": "predicate",  "arity": 0, "latex": "\\text{bipartite}" },
    "CLASS_REG":     { "id": 11, "category": "predicate",  "arity": 0, "latex": "\\text{regular}" },
    "CLASS_CUBIC":   { "id": 12, "category": "predicate",  "arity": 0, "latex": "\\text{cubic}" },
    "CLASS_TRIFREE": { "id": 13, "category": "predicate",  "arity": 0, "latex": "\\text{triangle-free}" },
    "CLASS_CLAWFREE":{ "id": 14, "category": "predicate",  "arity": 0, "latex": "\\text{claw-free}" },
    "CLASS_PLANAR":  { "id": 15, "category": "predicate",  "arity": 0, "latex": "\\text{planar}" },

    "LEQ":           { "id": 16, "category": "relation",   "arity": 2, "latex": "\\le" },
    "LT":            { "id": 17, "category": "relation",   "arity": 2, "latex": "<" },
    "EQ":            { "id": 18, "category": "relation",   "arity": 2, "latex": "=" },

    "ADD":           { "id": 19, "category": "binary_op",  "arity": 2, "commutative": true,  "latex": "+" },
    "SUB":           { "id": 20, "category": "binary_op",  "arity": 2, "commutative": false, "latex": "-" },
    "MUL":           { "id": 21, "category": "binary_op",  "arity": 2, "commutative": true,  "latex": "\\cdot" },
    "DIV":           { "id": 22, "category": "binary_op",  "arity": 2, "commutative": false, "latex": "/" },
    "MIN":           { "id": 23, "category": "binary_op",  "arity": 2, "commutative": true,  "latex": "\\min" },
    "MAX":           { "id": 24, "category": "binary_op",  "arity": 2, "commutative": true,  "latex": "\\max" },

    "SQRT":          { "id": 25, "category": "unary_op",   "arity": 1, "latex": "\\sqrt" },
    "POW2":          { "id": 26, "category": "unary_op",   "arity": 1, "latex": "^2" },
    "LOG":           { "id": 27, "category": "unary_op",   "arity": 1, "latex": "\\ln" },
    "ABS":           { "id": 28, "category": "unary_op",   "arity": 1, "latex": "|" },
    "NEG":           { "id": 29, "category": "unary_op",   "arity": 1, "latex": "-" },

    "N":             { "id": 30, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_3",  "latex": "n" },
    "M":             { "id": 31, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_2",  "latex": "m" },
    "D_MAX":         { "id": 32, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_2",  "latex": "\\Delta" },
    "D_MIN":         { "id": 33, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_1",  "latex": "\\delta" },
    "D_AVG":         { "id": 34, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_1", "latex": "\\bar{d}" },
    "LAM_1":         { "id": 35, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_1", "latex": "\\lambda_1" },
    "LAM_2":         { "id": 36, "category": "inv_tier1",  "arity": 0, "domain": "real",      "latex": "\\lambda_2" },
    "LAM_N":         { "id": 37, "category": "inv_tier1",  "arity": 0, "domain": "real_lt_0", "latex": "\\lambda_n" },
    "MU_2":          { "id": 38, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_0", "latex": "\\mu_2" },
    "MU_N":          { "id": 39, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_0", "latex": "\\mu_n" },
    "ENERGY":        { "id": 40, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_0", "latex": "E(G)" },
    "SPEC_GAP":      { "id": 41, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_0", "latex": "(\\lambda_1 - \\lambda_2)" },
    "DIAM":          { "id": 42, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_1",  "latex": "D(G)" },
    "RAD":           { "id": 43, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_1",  "latex": "r(G)" },
    "WIENER":        { "id": 44, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_3",  "latex": "W(G)" },
    "RANDIC":        { "id": 45, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_0", "latex": "R(G)" },
    "HARMONIC":      { "id": 46, "category": "inv_tier1",  "arity": 0, "domain": "real_gt_0", "latex": "H(G)" },
    "ZAGREB_1":      { "id": 47, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_6",  "latex": "M_1(G)" },
    "MATCHING":      { "id": 48, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_1",  "latex": "\\nu(G)" },
    "TRIANGLES":     { "id": 49, "category": "inv_tier1",  "arity": 0, "domain": "int_ge_0",  "latex": "T(G)" },

    "ALPHA":         { "id": 50, "category": "inv_tier2",  "arity": 0, "domain": "int_ge_1",  "latex": "\\alpha(G)" },
    "OMEGA":         { "id": 51, "category": "inv_tier2",  "arity": 0, "domain": "int_ge_2",  "latex": "\\omega(G)" },
    "CHI":           { "id": 52, "category": "inv_tier2",  "arity": 0, "domain": "int_ge_2",  "latex": "\\chi(G)" },
    "DOM":           { "id": 53, "category": "inv_tier2",  "arity": 0, "domain": "int_ge_1",  "latex": "\\gamma(G)" },
    "ZERO_FORCE":    { "id": 54, "category": "inv_tier2",  "arity": 0, "domain": "int_ge_1",  "latex": "Z(G)" },

    "C_0":           { "id": 55, "category": "constant",   "arity": 0, "value": "0",   "latex": "0" },
    "C_1":           { "id": 56, "category": "constant",   "arity": 0, "value": "1",   "latex": "1" },
    "C_2":           { "id": 57, "category": "constant",   "arity": 0, "value": "2",   "latex": "2" },
    "C_3":           { "id": 58, "category": "constant",   "arity": 0, "value": "3",   "latex": "3" },
    "C_4":           { "id": 59, "category": "constant",   "arity": 0, "value": "4",   "latex": "4" },
    "C_5":           { "id": 60, "category": "constant",   "arity": 0, "value": "5",   "latex": "5" },
    "C_6":           { "id": 61, "category": "constant",   "arity": 0, "value": "6",   "latex": "6" },
    "C_HALF":        { "id": 62, "category": "constant",   "arity": 0, "value": "1/2", "latex": "\\frac{1}{2}" },
    "C_THIRD":       { "id": 63, "category": "constant",   "arity": 0, "value": "1/3", "latex": "\\frac{1}{3}" },
    "C_QUARTER":     { "id": 64, "category": "constant",   "arity": 0, "value": "1/4", "latex": "\\frac{1}{4}" },
    "C_TWOTHIRDS":   { "id": 65, "category": "constant",   "arity": 0, "value": "2/3", "latex": "\\frac{2}{3}" },
    "C_THREEHALVES": { "id": 66, "category": "constant",   "arity": 0, "value": "3/2", "latex": "\\frac{3}{2}" },

    "TAC_HANDSHAKE":      { "id": 67, "category": "tactic", "arity": 0, "latex": "\\text{Handshaking}" },
    "TAC_RAYLEIGH_LOW":   { "id": 68, "category": "tactic", "arity": 0, "latex": "\\text{Rayleigh }(\\lambda_1 \\ge \\bar{d})" },
    "TAC_SPEC_DELTA_UP":  { "id": 69, "category": "tactic", "arity": 0, "latex": "\\text{Perron }(\\lambda_1 \\le \\Delta)" },
    "TAC_SPEC_EDGE_UP":   { "id": 70, "category": "tactic", "arity": 0, "latex": "\\text{Spectral Edge }(\\lambda_1 \\le \\sqrt{2m})" },
    "TAC_DEG_ORDER":      { "id": 71, "category": "tactic", "arity": 0, "latex": "\\text{Degree Order }(\\delta \\le \\bar{d} \\le \\Delta)" },
    "TAC_EDGE_COMPLETE":  { "id": 72, "category": "tactic", "arity": 0, "latex": "\\text{Simple Graph }(2m \\le n(n-1))" },
    "TAC_TREE_LOWER":     { "id": 73, "category": "tactic", "arity": 0, "latex": "\\text{Connected }(m \\ge n-1)" },
    "TAC_WILF_UP":        { "id": 74, "category": "tactic", "arity": 0, "latex": "\\text{Wilf }(\\chi \\le \\lambda_1 + 1)" },
    "TAC_CLIQUE_CHI":     { "id": 75, "category": "tactic", "arity": 0, "latex": "\\text{Clique-Chromatic }(\\omega \\le \\chi)" },
    "TAC_ALPHA_CHI":      { "id": 76, "category": "tactic", "arity": 0, "latex": "\\text{Indep-Chromatic }(\\alpha \\cdot \\chi \\ge n)" },
    "TAC_MATCH_ORDER":    { "id": 77, "category": "tactic", "arity": 0, "latex": "\\text{Matching }(2\\nu \\le n)" },
    "TAC_DIAM_RAD":       { "id": 78, "category": "tactic", "arity": 0, "latex": "\\text{Metric }(r \\le D \\le 2r)" },
    "TAC_MCCLELLAND":     { "id": 79, "category": "tactic", "arity": 0, "latex": "\\text{McClelland }(E \\le \\sqrt{2mn})" },
    "TAC_ZAGREB_CS":      { "id": 80, "category": "tactic", "arity": 0, "latex": "\\text{Cauchy-Schwarz }(M_1 \\ge 4m^2/n)" },
    "TAC_RANDIC_BOUND":   { "id": 81, "category": "tactic", "arity": 0, "latex": "\\text{Randic }(R \\le n/2)" },
    "TAC_MANTEL":         { "id": 82, "category": "tactic", "arity": 0, "latex": "\\text{Mantel }(m \\le n^2/4)" },
    "TAC_AM_GM":          { "id": 83, "category": "tactic", "arity": 0, "latex": "\\text{AM-GM}" },
    "TAC_SQUARE_POS":     { "id": 84, "category": "tactic", "arity": 0, "latex": "\\text{Square Both Sides}" },
    "TAC_DIFF_EXPAND":    { "id": 85, "category": "tactic", "arity": 0, "latex": "\\text{Expand }(\\text{RHS}-\\text{LHS})" },
    "TAC_TRANSITIVE_UB":  { "id": 86, "category": "tactic", "arity": 0, "latex": "\\text{Transitive Upper Bound}" },
    "TAC_TRANSITIVE_LB":  { "id": 87, "category": "tactic", "arity": 0, "latex": "\\text{Transitive Lower Bound}" },
    "TAC_CLOSE_DOMAIN":   { "id": 88, "category": "tactic", "arity": 0, "latex": "\\text{Domain Positivity QED}" }
  }
}
3.2 Canonical Sequence GrammarEvery task sequence follows this exact layout:Plaintext[BOS] <MODE_TOKEN> <CLASS_PREDICATE> [SEP] <RELATION> <LHS_PREFIX_AST> <RHS_PREFIX_AST> [EOS]
Worked Example: Wilf's theorem ($\chi(G) \le \lambda_1(G) + 1$ for connected graphs):PlaintextBOS CONJECTURE CLASS_CONN SEP LEQ CHI ADD LAM_1 C_1 EOS
Canonicalization Rules (mandatory in src/dsl/tokenizer.py):Commutative Child Sorting: For ADD, MUL, MIN, MAX, sort (left, right) lexicographically by their canonical prefix tuple so ADD LAM_1 C_1 and ADD C_1 LAM_1 hash identically.No Constant-Only Subtrees: Reject generated trees where both children of an operator are constants (collapse or skip during sampling).Strict Domain Guards: Reject DIV with constant C_0 denominator, reject SQRT/LOG applied directly to LAM_N or NEG, and require every generated inequality to contain at least one graph invariant on each side (or one side invariant, one non-zero constant) with distinct LHS != RHS.Section 4: Phase 2 — Deterministic Math Kernel Specifications4.1 Module 2.1: src/dsl/ast_nodes.py, tokenizer.py, & generator.pyRequired data structures and public APIs:Python@dataclass(frozen=True)
class ExprNode:
    token: str
    children: tuple["ExprNode", ...] = ()

@dataclass(frozen=True)
class ConjectureSpec:
    graph_class: str          # e.g. "CLASS_CONN", "CLASS_CUBIC"
    relation: str             # "LEQ", "LT", or "EQ"
    lhs: ExprNode
    rhs: ExprNode
Required functions in src/dsl/tokenizer.py:encode_conjecture(spec: ConjectureSpec, mode: str = "CONJECTURE") -> list[int]decode_conjecture(token_ids: Sequence[int]) -> ConjectureSpec (raises DSLParseError on malformed arity or trailing tokens)canonicalize(node: ExprNode) -> ExprNodeast_hash(spec: ConjectureSpec) -> str (SHA-256 hex digest of canonical serialized representation)to_sympy(node: ExprNode, symbols: dict[str, sympy.Symbol]) -> sympy.Exprto_latex(spec: ConjectureSpec) -> strRequired functions in src/dsl/generator.py:sample_random_inequality(rng: np.random.Generator, max_depth: int = 3, allow_tier2: bool = False, graph_class: str = "CLASS_CONN") -> ConjectureSpecuses_tier2(spec: ConjectureSpec) -> bool4.2 Module 2.2: src/kernel/invariants_fast.py (Tier-1 Vectorized Engine)Every Tier-1 invariant MUST return a finite float on any connected simple graph $G = (V, E)$ with $n \ge 3$.TokenMathematical DefinitionFast Computation MethodN, MOrder $\vert{}V\vert{}$, size $\vert{}E\vert{}$A.shape[0], int(A.sum() // 2)D_MAX, D_MIN, D_AVG$\Delta, \delta, \frac{2m}{n}$deg = A.sum(axis=1)LAM_1, LAM_2, LAM_NAdjacency eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n$scipy.linalg.eigvalsh(A) (ascending order: [-1], [-2], [0])MU_2, MU_NLaplacian eigenvalues $0 = \mu_1 \lt \mu_2 \le \dots \le \mu_n$L = diag(deg) - A; eigvalsh(L) ([1], [-1])ENERGY$E(G) = \sum_{i=1}^n \vert{}\lambda_i\vert{}$float(np.abs(adj_eigs).sum())SPEC_GAP$\lambda_1 - \lambda_2$float(adj_eigs[-1] - adj_eigs[-2])DIAM, RAD, WIENERMax eccentricity, min eccentricity, $\frac{1}{2}\sum_{u,v} d(u,v)$scipy.sparse.csgraph.shortest_path(A, unweighted=True)RANDIC$R(G) = \sum_{uv \in E} \frac{1}{\sqrt{d_u d_v}}$Vectorized upper-triangle edge index arrayHARMONIC$H(G) = \sum_{uv \in E} \frac{2}{d_u + d_v}$Vectorized upper-triangle edge index arrayZAGREB_1$M_1(G) = \sum_{v \in V} d_v^2$float(np.dot(deg, deg))MATCHINGMaximum matching cardinality $\nu(G)$len(nx.max_weight_matching(G, maxcardinality=True))TRIANGLESNumber of 3-cycles $T(G) = \frac{1}{6}\operatorname{tr}(A^3)$float(np.round(np.sum(adj_eigs ** 3) / 6.0))Caching Requirement: Implement an LRU cache (functools.lru_cache(maxsize=50000)) keyed by canonical nx.to_graph6_bytes(G, header=False) so repeated evaluations across conjectures take sub-microsecond lookup time.Exact Reference Test Vectors (MUST be asserted in tests/test_kernel.py):GraphNMLAM_1LAM_2LAM_NMU_2ENERGYDIAMRADRANDICHARMONICZAGREB_1MATCHINGTRIANGLES$K_5$5104.0-1.0-1.05.08.0112.52.580210$K_{3,3}$693.00.0-3.03.06.0223.03.05430Petersen10153.01.0-2.02.016.0225.05.09050$C_6$662.01.0-2.01.08.0333.03.024304.3 Module 2.3: src/kernel/invariants_exact.py (Tier-2 Exact Solvers)Every solver takes (G: nx.Graph, timeout_sec: float = 2.0) -> Optional[int] and returns None cleanly if the graph exceeds n > 28 or exceeds timeout_sec:ALPHA ($\alpha(G)$ — Independence Number): Solve exact 0-1 MILP via scipy.optimize.milp maximizing $\sum_v x_v$ subject to $x_u + x_v \le 1$ for all $uv \in E$.OMEGA ($\omega(G)$ — Clique Number): Solve exact maximum clique via nx.find_cliques(G) (Bron-Kerbosch) or complement MILP.CHI ($\chi(G)$ — Chromatic Number): Binary search $k \in [\omega(G), \Delta(G)+1]$ encoding $k$-coloring into CNF solved by pysat.solvers.Glucose4 (exact and fast up to $n \approx 30$).DOM ($\gamma(G)$ — Domination Number): Solve exact 0-1 MILP via scipy.optimize.milp minimizing $\sum_v x_v$ subject to $x_v + \sum_{u \in N(v)} x_u \ge 1$ for all $v \in V$.ZERO_FORCE ($Z(G)$ — Zero Forcing Number): Exact branch-and-bound / bitmask iterative deepening with deterministic propagation closure (at each step, any blue vertex with exactly 1 white neighbor forces that neighbor blue until fixed point), initialized with lower bound $\delta(G)$ and pruned whenever current subset size reaches best known upper bound.Exact Tier-2 Reference Test Vectors (MUST be asserted in tests/test_kernel.py):GraphALPHAOMEGACHIDOMZERO_FORCE$K_5$15514$K_{3,3}$32224Petersen42335$P_6$32221$C_6$322224.4 Module 2.4: src/kernel/predicates.py & evaluator.pysrc/kernel/predicates.py: Implements deterministic boolean checks for every CLASS_* token:CLASS_CONN: n >= 3 and nx.is_connected(G)CLASS_TREE: connected and m == n - 1CLASS_BIP: connected and nx.is_bipartite(G)CLASS_REG: connected and d_min == d_maxCLASS_CUBIC: connected and d_min == 3 and d_max == 3CLASS_TRIFREE: connected and triangles == 0CLASS_CLAWFREE: connected and no vertex $v$ has 3 mutually non-adjacent neighborsCLASS_PLANAR: connected and nx.check_planarity(G)[0]src/kernel/evaluator.py:Convention: For LEQ ($\text{LHS} \le \text{RHS}$) and LT ($\text{LHS} \lt \text{RHS}$), define violation margin as:$$\text{margin}(G) = \text{LHS}(G) - \text{RHS}(G)$$A strictly positive margin ($\text{margin} \gt 10^{-7}$ in fast mode; $\text{margin} \gt 10^{-9}$ in mpmath audit mode) means $G$ refutes the conjecture. A margin close to $0$ from below identifies an extremal (sharp) graph.For EQ ($\text{LHS} = \text{RHS}$): Define $\text{margin}(G) = \vert{}\text{LHS}(G) - \text{RHS}(G)\vert{}$.Domain Safety: If any sub-expression attempts division by $\vert{}x\vert{} \lt 10^{-12}$, sqrt(x) with $x \lt -10^{-12}$, or log(x) with $x \le 10^{-12}$, return EvalResult(valid=False, margin=float("nan"), is_counterexample=False).High-Precision Audit (audit_counterexample): Recomputes eigenvalues using mpmath.eigsy at mp.dps = 50 and Tier-2 invariants with exact solvers before returning AuditVerdict(verified: bool, margin_50dp: str, graph6: str).4.5 Module 2.5: src/kernel/tactics.py (Zero-Hallucination Symbolic Proof Engine)Wraps SymPy to provide a Gym-like ProofEnv for the [PROVE] agent.Proof State Representation:Every inequality goal LHS <= RHS is normalized to proving the target gap expression $D = \text{RHS} - \text{LHS} \ge 0$ under a verified set of graph-domain assumptions $\mathcal{A}$:Default CLASS_CONN domain assumptions: $n \ge 3$, $m \ge n - 1$, $2m \le n(n-1)$, $\delta \ge 1$, $\Delta \le n - 1$, $\delta \le \bar{d} \le \Delta$, $\bar{d} = 2m/n$, $\lambda_1 \gt 0$, $\alpha \ge 1$, $\omega \ge 2$, $\chi \ge 2$, $\nu \ge 1$, $r \ge 1$, $D \ge 1$.Additional class assumptions injected automatically when graph_class matches:CLASS_TREE: $m = n - 1$, $\chi = 2$, $T = 0$CLASS_BIP: $\chi = 2$, $T = 0$, $m \le n^2 / 4$CLASS_REG: $\delta = \bar{d} = \Delta = \lambda_1$CLASS_CUBIC: $\delta = \bar{d} = \Delta = \lambda_1 = 3$, $2m = 3n$CLASS_TRIFREE: $T = 0$, $m \le n^2 / 4$Verified Tactic Action Space (src/kernel/tactics.py):Each tactic transforms the current proof goal $D \ge 0$ into a strictly stronger sufficient subgoal $D' \ge 0$ (meaning if $D' \ge 0$ holds, then $D \ge D' \ge 0$ holds automatically—guaranteeing soundness at every single step):Tactic TokenExact Mathematical Substitution / RuleSoundness PreconditionTAC_HANDSHAKEReplace $\bar{d} \leftrightarrow \frac{2m}{n}$Always validTAC_RAYLEIGH_LOWSubstitute $\lambda_1 \ge \bar{d}$ (weakens positive $\lambda_1$ terms in $D$)Valid if $\frac{\partial D}{\partial \lambda_1} \ge 0$ on domainTAC_SPEC_DELTA_UPSubstitute $\lambda_1 \le \Delta$ (weakens negative $\lambda_1$ terms in $D$)Valid if $\frac{\partial D}{\partial \lambda_1} \le 0$ on domainTAC_SPEC_EDGE_UPSubstitute $\lambda_1 \le \sqrt{2m}$Valid if $\frac{\partial D}{\partial \lambda_1} \le 0$ on domainTAC_DEG_ORDERSubstitute $\Delta \ge \bar{d}$ or $\delta \le \bar{d}$ to eliminate $\delta$/$\Delta$Monotonicity check on $D$TAC_EDGE_COMPLETESubstitute $2m \le n(n-1)$Monotonicity check on $m$TAC_TREE_LOWERSubstitute $m \ge n - 1$Monotonicity check on $m$TAC_WILF_UPSubstitute $\chi \le \lambda_1 + 1$Valid if $\frac{\partial D}{\partial \chi} \le 0$TAC_CLIQUE_CHISubstitute $\omega \le \chi$Monotonicity checkTAC_ALPHA_CHISubstitute $\alpha \cdot \chi \ge n$ (or $\alpha \ge n/\chi$)Monotonicity checkTAC_MATCH_ORDERSubstitute $\nu \le n/2$Valid if $\frac{\partial D}{\partial \nu} \le 0$TAC_DIAM_RADSubstitute $r \le D \le 2r$Monotonicity checkTAC_MCCLELLANDSubstitute $E(G) \le \sqrt{2mn}$Valid if $\frac{\partial D}{\partial E} \le 0$TAC_ZAGREB_CSSubstitute $M_1(G) \ge 4m^2/n$Valid if $\frac{\partial D}{\partial M_1} \ge 0$TAC_RANDIC_BOUNDSubstitute $R(G) \le n/2$Valid if $\frac{\partial D}{\partial R} \le 0$TAC_MANTELSubstitute $m \le n^2 / 4$Only when CLASS_TRIFREE or CLASS_BIPTAC_SQUARE_POSTransform $A \le B$ into $B^2 - A^2 \ge 0$Only when SymPy confirms $A \ge 0, B \ge 0$TAC_DIFF_EXPANDsympy.expand + sympy.factor + common denominator reduction on $D$Always validTAC_CLOSE_DOMAINAttempts exact symbolic non-negativity closure (D.is_nonnegative is True, or numerator is a sum of manifestly nonnegative monomials over shifted variables $u = n - 3 \ge 0, v = m - (n-1) \ge 0$)Returns done=True ONLY on verified proofSection 5: Starter Target Dataset (data/open_conjectures/targets.json)This file seeds your engine with three distinct evaluation tiers:benchmark_true: Known theorems—your [DISPROVE] agent must find 0 counterexamples, and your [PROVE] agent should close them automatically.benchmark_refutable: Known false statements (including a medium-difficulty spectral target and Gutman's classic hyperenergetic boundary $E(G) \le 2n - 2$, which holds for all graphs on $n \le 7$ and first breaks at $n = 8$)—validates that your RL counterexample hunter actually works on non-trivial problems.frontier_targets: Real conjectures from automated conjecturing literature (such as TxGraffiti) and starter templates to extend via pip install txgraffiti. Always verify current publication status before claiming an open refutation.Drop-In File: data/open_conjectures/targets.jsonJSON{
  "version": "1.0.0",
  "conjectures": [
    {
      "id": "T01_rayleigh_handshake",
      "group": "benchmark_true",
      "description": "Spectral radius is at least average degree: lambda_1 >= 2m/n",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"]
    },
    {
      "id": "T02_wilf_delta",
      "group": "benchmark_true",
      "description": "Chromatic number bounded by max degree plus 1 via Wilf + Perron: chi <= Delta + 1",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "CHI", "ADD", "D_MAX", "C_1"]
    },
    {
      "id": "T03_clique_wilf",
      "group": "benchmark_true",
      "description": "Clique number bounded by spectral radius plus 1: omega <= lambda_1 + 1",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "OMEGA", "ADD", "LAM_1", "C_1"]
    },
    {
      "id": "T04_energy_2m",
      "group": "benchmark_true",
      "description": "Graph energy is bounded by 2m on connected graphs: E(G) <= 2m",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "ENERGY", "MUL", "C_2", "M"]
    },
    {
      "id": "T05_zagreb_lower",
      "group": "benchmark_true",
      "description": "First Zagreb index lower bound via Cauchy-Schwarz and connectivity: M_1 >= 4(n-1)^2 / n",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "DIV", "MUL", "C_4", "POW2", "SUB", "N", "C_1", "N", "ZAGREB_1"]
    },
    {
      "id": "R01_spec_sqrt_m",
      "group": "benchmark_refutable",
      "description": "False easy test: lambda_1 <= sqrt(m) (broken by K_4 where 3 > sqrt(6))",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "LAM_1", "SQRT", "M"]
    },
    {
      "id": "R02_spec_avg_plus_half",
      "group": "benchmark_refutable",
      "description": "False star test: lambda_1 <= d_avg + 1/2 (broken by K_{1,5})",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "LAM_1", "ADD", "D_AVG", "C_HALF"]
    },
    {
      "id": "R03_hyperenergetic_gutman",
      "group": "benchmark_refutable",
      "description": "Classic non-trivial refutation test: E(G) <= 2n - 2 (true for all n <= 7; first fails at n = 8)",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "ENERGY", "SUB", "MUL", "C_2", "N", "C_2"]
    },
    {
      "id": "F01_txgraffiti_cubic_zf_alpha",
      "group": "frontier_targets",
      "description": "TxGraffiti conjecture (Davila-Henning): Z(G) <= alpha(G) + 1 for connected cubic G != K_4 (verify latest literature status before claiming novelty)",
      "graph_class": "CLASS_CUBIC",
      "exclude_graph6": ["C~"],
      "prefix_tokens": ["LEQ", "ZERO_FORCE", "ADD", "ALPHA", "C_1"]
    },
    {
      "id": "F02_harmonic_randic_spectral",
      "group": "frontier_targets",
      "description": "Exploratory spectral-topological test: H(G) <= R(G) + 1/2 on connected graphs (screen for sharp bounds or counterexamples)",
      "graph_class": "CLASS_CONN",
      "prefix_tokens": ["LEQ", "HARMONIC", "ADD", "RANDIC", "C_HALF"]
    }
  ]
}
Section 6: Step-by-Step Antigravity Agent Manager Execution PlaybookExecute these five sequential prompts in Antigravity's Agent Manager. Wait for each step's pytest suite to pass before advancing.Step 0 Prompt — Scaffold Workspace & Brain FilesRead docs/PART_1_MASTER_BLUEPRINT.md. Create the full directory skeleton from Section 1.1, write pyproject.toml, AGENTS.md, .agents/skills/colab-gpu-runner/SKILL.md, .agents/skills/math-verification-gate/SKILL.md, configs/dsl_vocab.json, and data/open_conjectures/targets.json verbatim from the blueprint. Add a standard Python .gitignore excluding .venv/, __pycache__/, *.pt, and .pytest_cache/. Install the package in editable mode (pip install -e ".[dev]") and verify python -c "import torch, scipy, networkx, sympy, mpmath, pysat; print('ENV OK')".Step 1 Prompt — Implement the Prefix-Tree DSL (src/dsl/)Follow AGENTS.md and Section 3 & 4.1 of docs/PART_1_MASTER_BLUEPRINT.md.Implement src/dsl/ast_nodes.py, src/dsl/tokenizer.py, and src/dsl/generator.py backed strictly by configs/dsl_vocab.json.Enforce exact arity validation, commutative canonicalization (ADD, MUL, MIN, MAX), SHA-256 canonical hashing, SymPy conversion, LaTeX formatting, and safe random inequality sampling.Write tests/test_dsl.py testing round-trip encode/decode on every entry in data/open_conjectures/targets.json, canonical equivalence (ADD LAM_1 C_1 == ADD C_1 LAM_1), malformed-tree rejection, and 1,000 sampled random inequalities with zero syntax errors.Run pytest tests/test_dsl.py and confirm 100% pass.Step 2 Prompt — Implement Two-Tier Graph Invariants (src/kernel/invariants_*.py)Follow AGENTS.md and Sections 4.2 & 4.3 of docs/PART_1_MASTER_BLUEPRINT.md.Implement src/kernel/invariants_fast.py with all 20 Tier-1 invariants, vectorized NumPy/SciPy operations, and an LRU cache keyed by canonical graph6 bytes.Implement src/kernel/invariants_exact.py with all 5 Tier-2 exact solvers (ALPHA, OMEGA, CHI, DOM, ZERO_FORCE) using scipy.optimize.milp, pysat, and exact branch-and-bound with explicit timeout and n <= 28 guards.Implement src/kernel/predicates.py for all 8 CLASS_* predicates.Write tests/test_kernel.py verifying every exact numerical value in the Section 4.2 and 4.3 reference tables ($K_5$, $K_{3,3}$, Petersen, $C_6$, $P_6$) within 1e-9 for floats and exact equality for integers. Include a benchmark script measuring Tier-1 throughput on 1,000 random connected 20-vertex graphs.Run pytest tests/test_kernel.py and report the exact graphs/second throughput.Step 3 Prompt — Implement Fast Evaluator & 50-Digit Audit Gate (src/kernel/evaluator.py)Follow AGENTS.md and Section 4.4 of docs/PART_1_MASTER_BLUEPRINT.md.Implement src/kernel/evaluator.py with a compiled AST evaluator returning EvalResult(valid, margin, lhs_val, rhs_val, is_counterexample), explicit domain error guards (zero division, negative sqrt, non-positive log), a batch evaluation API, and audit_counterexample() using 50-digit mpmath.eigsy and exact Tier-2 verification.Build a deterministic 500-graph canonical screening battery helper (build_screening_battery()) spanning paths, cycles, stars, complete graphs, complete bipartite graphs, wheels, Petersen, random trees, and connected Erdős-Rényi graphs ($n \in [3, 24]$).Write tests/test_evaluator.py confirming that all benchmark_true targets in targets.json have 0 violations across the 500-graph battery, that R01_spec_sqrt_m is refuted on $K_4$ and passes audit_counterexample(), and that R02_spec_avg_plus_half is refuted on $K_{1,5}$.Run pytest tests/test_evaluator.py.Step 4 Prompt — Implement Zero-Hallucination SymPy Proof Engine (src/kernel/tactics.py)Follow AGENTS.md and Section 4.5 of docs/PART_1_MASTER_BLUEPRINT.md.Implement src/kernel/tactics.py with ProofEnv(conjecture_spec) exposing reset(), legal_actions(), and step(tactic_token) across all 22 verified tactic tokens in configs/dsl_vocab.json.Enforce strict monotonicity checks before applying inequality substitutions so no unsound step is ever permitted.Write tests/test_tactics.py demonstrating step-by-step formal closure (done=True) on all 5 benchmark_true targets (T01 through T05) from targets.json, AND verifying that ProofEnv refuses to close any of the benchmark_refutable targets (R01 through R03).Run the full test suite (pytest) and ruff check src tests.Section 7: Mandatory Part 1 Exit Gate (Before Moving to Part 2)Do not spend a single Google Colab Pro GPU compute unit until Antigravity reports green on all five checks:GateRequirementTarget ThresholdG1 — Test Suitepytest across all 4 test files (dsl, kernel, evaluator, tactics)100% passing, 0 skippedG2 — Tier-1 SpeedUncached Tier-1 evaluation on random connected 20-vertex graphsTypically 300–1,000+ graphs/sec/coreG3 — Soundness AuditT01–T05 formally proved by ProofEnv; R01–R03 rejected by ProofEnvExact matchG4 — Refutation AuditR01 ($K_4$) and R02 ($K_{1,5}$) verified at 50-digit mpmath precisionMargin strictly greater than 1e-9G5 — Clean Reporuff check src tests clean and committed to Git (git tag v0.1-kernel-verified)