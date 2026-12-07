# FDS: the fuzzy density silhouette

Code, raw results and figures for the manuscript *Minimax Silhouettes on α-Cuts: Validating Fuzzy Density-Based Clusterings Without Defuzzification* (R. Nasiboglu, E. Nasibov; submitted to IEEE Transactions on Fuzzy Systems).

FDS is an internal validity index for fuzzy density-based partitions (FJP, FN-DBSCAN, fuzzy DBSCAN variants, soft HDBSCAN). On every α-cut of the membership matrix, points whose largest membership is below α are removed from the graph, the remaining points are compared through the minimax (bottleneck) distance of a mutual-reachability graph, and the classical silhouette is computed; the level scores are integrated over α. FDS needs only a dissimilarity matrix, is bounded by the coverage of the partition, and does not depend on the order of the data.

## Using the index

```python
import numpy as np
from scipy.spatial.distance import cdist
from fuzzy_density_validity import fds, fds_crisp

D = cdist(X, X)        # n x n dissimilarity matrix (any dissimilarity)
U = ...                # n x k memberships, row sums <= 1 (1 - row sum = noise degree)
score = fds(D, U, m=X.shape[1], alpha0=0.5, grid=20)       # grid=None: exact integral
score, levels, W = fds(D, U, m=X.shape[1], grid=None, return_curve=True)   # level curve W^alpha
crisp = fds_crisp(D, U, m=X.shape[1], tau=0.5)             # crisp counterpart (Proposition 2)
```

For relational data, pass the dissimilarity matrix and an intrinsic-dimension estimate (e.g. `algorithms_and_indices.twonn_dimension(D)`) or a fixed value as `m`.

## Repository layout

| Path | Contents |
|---|---|
| `fuzzy_density_validity.py` | **FDS** (`fds`, `fds_crisp`, `fds_v1`, `silhouette_values`, `minimax_distance`, `minimax_distance_prim`), membership-weighted core distances, the companion index F-DBCV (`f_dbcv`), crisp DBCV, coverage, fuzzy silhouette |
| `algorithms_and_indices.py`, `algorithms_extra.py` | Candidate algorithms (FN-DBSCAN, FJP, Bedalli et al., Ienco–Bordogna, HDBSCAN soft, FCM) and compared indices (DCSI, VIASCKDE, Xie–Beni, PC, PE, Bedalli silhouette, fuzzy Rand index), Levenshtein distance, Nemenyi CD, ARFF reader |
| `data_sets.py` | Synthetic, high-dimensional, real and relational data sets |
| `data/benchmark/` | ARFF files from the `deric/clustering-benchmark` repository |
| `results/` | Raw per-candidate results (CSV) and the statistics summary `summary_fds.txt` |
| `figures/` | Figures 1–4 of the manuscript |

## Manuscript ↔ scripts

| Manuscript | Script | Output in `results/` |
|---|---|---|
| Sec. VII-A: crisp reduction of FDS (Prop. 2) | `exp_supplementary.py b` | `exp1_fds_crisp_reduction.csv` |
| Sec. VII-A: row-order invariance (Prop. 3c) | `exp2_ablation_row_order.py [workers] [orders]` | `exp2_ablation_row_order.csv` (`FDS_o0`, `FDS_o1`) |
| Q1–Q2: 43 data sets, 1,994 candidates (Tables I–II, Fig. 4) | `exp2_3_candidates.py 2`, then `exp2_3_ienco_bordogna.py 2` | `exp2_candidates.csv` |
| Q1–Q2: crisp counterpart, CDbw, coverage, corrected DCSI | `exp2_ablation_row_order.py` | `exp2_ablation_row_order.csv`; merged table `exp2_candidates_merged.csv` |
| Q3: noise study (Fig. 3) | `exp2_3_candidates.py 3`, then `exp2_3_ienco_bordogna.py 3` | `exp3_candidates.csv` |
| Q4: bridge study (Fig. 2); Example 1 (Fig. 1) | `exp_supplementary.py c`, `exp_supplementary.py d` | `exp4_bridge.csv`, `example1.txt` |
| Q5: crispness independent of structure (Table III) | `exp6_crispness.py [workers]` | `exp6_candidates.csv` |
| Sec. VII-G: grid size, α0, m | `exp_fds_sensitivity.py` | `fds_sensitivity_grid.csv`, `fds_sensitivity_alpha0.csv`, `fds_sensitivity_m.csv` |
| Sec. VII-G: running time | `exp_supplementary.py e` | `runtime.csv` |
| All statistics (Spearman ρ, Friedman–Nemenyi, Wilcoxon with Holm, partial correlations, selection, noise slopes) | `analysis_fds.py` | `summary_fds.txt`, `fds_nemenyi_FRI.csv`, `fds_nemenyi_ARI.csv`, `fds_exp3_noise.csv` |
| Figures 1–4 | `figures_fds.py` (after `analysis_fds.py`) | `figures/` |

Holm families: for one ground truth (FRI or ARI), all 13 comparisons of FDS with the other indices. The comparison with F-DBCV (companion paper) is reported unadjusted.

### Main columns of the result files

| Column | Meaning |
|---|---|
| `group`, `dataset`, `candidate` | Data-set group, data set, candidate partition (algorithm and parameters) |
| `FRI`, `ARI` | Fuzzy Rand index (with noise column) and ARI of the τ = 0.5 thresholded partition against the ground truth |
| `FDS` | FDS (α0 = 0.5, L = 20; exact integral in `exp4_bridge.csv` and `exp1_fds_crisp_reduction.csv`) |
| `FDS_crisp_t5` | Crisp counterpart of FDS on the τ = 0.5 thresholded labels |
| `FDS_v1` | Weighted baseline FDS-v1 (γ = 1) |
| `F_DBCV` | Companion index F-DBCV (α0 = 0.5, L = 20) |
| `DBCV_t3`, `DBCV_t5`, `DBCV_t7`, `DBCV_argmax` | DBCV (`hdbscan` 0.8.44) of the partition thresholded at τ = 0.3, 0.5, 0.7, or argmax |
| `neg_XB`, `neg_PE` | −Xie–Beni and −partition entropy (larger is better for every index) |
| `cov` | Coverage cov(U) |
| `FDS_o{i}`, `DBCV_t5_o{i}` | Values under random row order *i* |
| `level`, `ARI_structure` (crispness-free study) | Target PC of the fuzzified candidate; ARI of its crisp structure |
| `noise` in data-set names | Percentage of uniform noise points, e.g. `moons_noise10` |

## Reproducing

```bash
pip install -r requirements.txt
python analysis_fds.py     # all statistics from the stored CSVs (seconds)
python figures_fds.py      # figures
```

Re-running the experiments regenerates the CSVs; the main benchmark, the noise study and the crispness-free study take hours (`exp2_3_candidates.py`, `exp2_ablation_row_order.py` and `exp6_crispness.py` accept a number of worker processes). The scripts also compute the columns used by the companion F-DBCV paper; the FDS paper uses the columns listed above. Note that `exp2_ablation_row_order.py` rewrites `exp2_ablation_row_order.csv`; `exp2_candidates_merged.csv` joins it with `exp2_candidates.csv` (DCSI replaced by `DCSI_def`).

## License

The code is released under the MIT License (see `LICENSE`). The benchmark data files in `data/benchmark/` come from `deric/clustering-benchmark` and keep the terms of their original sources.
