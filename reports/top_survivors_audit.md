# CROP Top Survivors Deep Audit

Generated: 2026-12-15T20:00:53.002503+00:00
- **Total Audited**: 27 (2 explicit frontier targets + top 25 sharpest Tier-1 open survivors with `|best_margin| <= 0.15` and `complexity <= 7`)
- **Verdict Breakdown**: {'UNBROKEN': 20, 'PROVED_STAGE2': 5, 'REFUTED_MCMC': 1, 'REFUTED_ASYM': 1}

| # | ID | Class | Formula | Verdict | Novelty | Notes |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `AUDIT_EXPLICIT_DELTA_RAD_ENERGY` | `CLASS_CONN` | $\text{connected}:\; (\delta \cdot r(G)) \le E(G)$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 2 | `AUDIT_EXPLICIT_MU2_N_SUB_R_M` | `CLASS_BIP` | $\text{bipartite}:\; (\mu_2 \cdot (n - R(G))) \le m$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 3 | `disc_1797254140_0003` | `CLASS_BIP` | $\text{bipartite}:\; r(G) \le D(G)$ | **PROVED_STAGE2(2 steps)** | KNOWN (LIT_rad_le_diam) | TAC_DIAM_RAD -> TAC_CLOSE_DOMAIN |
| 4 | `disc_1797255029_0356` | `CLASS_TREE` | $\text{tree}:\; (\lambda_1 - \lambda_2) \le \lambda_1$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 5 | `disc_1797255029_0935` | `CLASS_PLANAR` | $\text{planar}:\; \mu_n \le n$ | **PROVED_STAGE2(2 steps)** | KNOWN (LIT_laplacian_n) | TAC_TRANSITIVE_UB -> TAC_CLOSE_DOMAIN |
| 6 | `disc_1797255029_1015` | `CLASS_CONN` | $\text{connected}:\; D(G) \le m$ | **UNBROKEN** | IMPLIED (LIT_diam_n_minus_1) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 7 | `disc_1797255029_1239` | `CLASS_BIP` | $\text{bipartite}:\; \mu_2 \le \nu(G)$ | **UNBROKEN** | IMPLIED (LIT_fiedler_delta) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 8 | `disc_1797255029_1658` | `CLASS_TREE` | $\text{tree}:\; r(G) \le \nu(G)$ | **UNBROKEN** | STRONGER (LIT_rad_le_diam) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 9 | `disc_1797255029_2725` | `CLASS_CONN` | $\text{connected}:\; r(G) \le \nu(G)$ | **UNBROKEN** | NOVEL_CANDIDATE (LIT_rad_le_diam) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 10 | `disc_1797255029_2849` | `CLASS_PLANAR` | $\text{planar}:\; \delta \le 3$ | **REFUTED_MCMC(n=6)** | STRONGER (LIT_planar_delta) | graph6=E^zW, margin_50dp=1.0 |
| 11 | `disc_1797255029_3149` | `CLASS_PLANAR` | $\text{planar}:\; r(G) \le D(G)$ | **PROVED_STAGE2(2 steps)** | KNOWN (LIT_rad_le_diam) | TAC_DIAM_RAD -> TAC_CLOSE_DOMAIN |
| 12 | `disc_1797255029_3652` | `CLASS_CUBIC` | $\text{cubic}:\; R(G) \le H(G)$ | **UNBROKEN** | NOVEL_CANDIDATE (LIT_randic_upper) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 13 | `disc_1797255029_3658` | `CLASS_CUBIC` | $\text{cubic}:\; \mu_2 \le (\lambda_1 - \lambda_2)$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 14 | `disc_1797255029_4813` | `CLASS_CONN` | $\text{connected}:\; \mu_n \le n$ | **PROVED_STAGE2(2 steps)** | KNOWN (LIT_laplacian_n) | TAC_TRANSITIVE_UB -> TAC_CLOSE_DOMAIN |
| 15 | `disc_1797255029_5559` | `CLASS_BIP` | $\text{bipartite}:\; \lambda_1 \le R(G)$ | **UNBROKEN** | STRONGER (LIT_stanley_bound) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 16 | `disc_1797255029_5802` | `CLASS_TRIFREE` | $\text{triangle-free}:\; \Delta \le m$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 17 | `disc_1797255029_5865` | `CLASS_BIP` | $\text{bipartite}:\; (\lambda_1 - \lambda_2) \le \lambda_1$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 18 | `disc_1797255029_6412` | `CLASS_CUBIC` | $\text{cubic}:\; r(G) \le D(G)$ | **PROVED_STAGE2(2 steps)** | KNOWN (LIT_rad_le_diam) | TAC_DIAM_RAD -> TAC_CLOSE_DOMAIN |
| 19 | `disc_1797261464_0003` | `CLASS_BIP` | $\text{bipartite}:\; D(G) \le m$ | **UNBROKEN** | IMPLIED (LIT_diam_n_minus_1) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 20 | `disc_1797261464_0111` | `CLASS_BIP` | $\text{bipartite}:\; r(G) \le \nu(G)$ | **UNBROKEN** | NOVEL_CANDIDATE (LIT_rad_le_diam) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 21 | `disc_1797261464_0242` | `CLASS_TREE` | $\text{tree}:\; \nu(G) \le D(G)$ | **REFUTED_ASYM(n=31)** | NOVEL_CANDIDATE (LIT_matching_half_n) | graph6=^qO`?_OA?O?_@??_?O?A??O??_?@???_??O??A???O???_??@????_???O???A????O????_???@???, margin_50dp=2.0 |
| 22 | `disc_1797261464_0338` | `CLASS_TREE` | $\text{tree}:\; D(G) \le m$ | **UNBROKEN** | IMPLIED (LIT_diam_n_minus_1) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 23 | `disc_1797261464_0390` | `CLASS_TRIFREE` | $\text{triangle-free}:\; D(G) \le m$ | **UNBROKEN** | IMPLIED (LIT_diam_n_minus_1) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 24 | `disc_1797261464_0473` | `CLASS_PLANAR` | $\text{planar}:\; (\lambda_1 - \lambda_2) \le n$ | **UNBROKEN** | `NOVEL_CANDIDATE` | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 25 | `disc_1797261464_0569` | `CLASS_PLANAR` | $\text{planar}:\; r(G) \le \nu(G)$ | **UNBROKEN** | STRONGER (LIT_rad_le_diam) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 26 | `disc_1797261464_0576` | `CLASS_TRIFREE` | $\text{triangle-free}:\; \mu_2 \le \nu(G)$ | **UNBROKEN** | IMPLIED (LIT_fiedler_delta) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
| 27 | `disc_1797261464_0648` | `CLASS_TRIFREE` | $\text{triangle-free}:\; r(G) \le \nu(G)$ | **UNBROKEN** | NOVEL_CANDIDATE (LIT_rad_le_diam) | Survived screen+asym+MCMC(n<=16); sharpest margin=0.000000 |
