"""FDS parameter sensitivity (Section VII-G): grid size L (error w.r.t. the exact integral), lower level alpha0,
and dimension m (ambient vs. TwoNN). Candidate pool: FN-DBSCAN, FJP-type single linkage, HDBSCAN soft, FCM on the
synthetic 2-D and high-dimensional sets. Running time: exp_supplementary.py e.
Usage: python exp_fds_sensitivity.py"""
import sys, os, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fuzzy_density_validity as F
import algorithms_and_indices as A
import data_sets as E
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

OUT = E.OUT
sets = [s for s in E.datasets_exp2() if s[0] in ("Synthetic 2-D", "High-dimensional")]
res = {"grid": [], "alpha0": [], "m": []}
for (g, nm, X, y, rel) in sets:
    D = cdist(X, X); d = X.shape[1]; m_hat = A.twonn_dimension(D)
    T = A.truth_matrix(y)
    cands = [c for c in A.fn_dbscan_grid(D) + A.fjp_grid(D) + A.hdbscan_soft_grid(X) + A.fcm_grid(X)
             if c[1].shape[1] >= 2 and len(set(F.defuzzify(c[1], 0.0)) - {-1}) >= 2]
    fri = np.array([A.fuzzy_rand(A.with_noise_column(U), T) for _, U in cands])
    if g == "Synthetic 2-D":
        for cn, U in cands:
            row = dict(dataset=nm, candidate=cn, exact=F.fds(D, U, d, grid=None))
            for L in [5, 10, 20, 40]:
                row[f"L{L}"] = F.fds(D, U, d, grid=L)
            res["grid"].append(row)
    for a0 in [0.5, 0.6, 0.7, 0.8]:
        v = [F.fds(D, U, d, alpha0=a0, grid=20) for _, U in cands]
        res["alpha0"].append(dict(dataset=nm, group=g, alpha0=a0, rho=spearmanr(v, fri)[0]))
    for lab, mm in [("ambient", d), ("TwoNN", m_hat)]:
        v = [F.fds(D, U, mm, grid=20) for _, U in cands]
        res["m"].append(dict(dataset=nm, group=g, m_type=lab, m=mm, rho=spearmanr(v, fri)[0]))
    print(nm, len(cands), "candidates done", flush=True)

for k, rows in res.items():
    with open(os.path.join(OUT, f"fds_sensitivity_{k}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
