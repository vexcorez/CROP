# CROP Controlled Ablation Benchmark

| Component | Baseline | Upgraded |
| :--- | :--- | :--- |
| Prover (`benchmark_true`, n=12) | MCTS-32 raw: **12/12** | MCTS-64 + LemmaBank + AM-GM/Nosal: **12/12** |
| Refuter (`benchmark_refutable`, n=10) | CE-RL only: **10/10** | Hybrid MCMC + CE-RL: **10/10** |
