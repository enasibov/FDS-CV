"""All statistics of the FDS manuscript from the stored CSVs in results/ (runs in seconds).
Holm families: for one ground truth (FRI or ARI), all comparisons of FDS with the other indices.
The comparison with F-DBCV (companion index) is reported unadjusted.
Output: results/summary_fds.txt, results/fds_nemenyi_FRI.csv, results/fds_nemenyi_ARI.csv, results/fds_exp3_noise.csv
Usage: python analysis_fds.py"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, friedmanchisquare
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from algorithms_extra import nemenyi_cd
RES = os.path.join(HERE, "results")
LOG = []
GROUPS = ["Synthetic 2-D", "High-dimensional", "DBCV benchmark", "Real", "Relational"]


def say(*a):
    s = " ".join(str(x) for x in a); LOG.append(s); print(s)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def rho(d, c, truth):
    ok = d[c].notna() & d[truth].notna()
    if ok.sum() < 5 or d.loc[ok, c].nunique() < 2 or d.loc[ok, truth].nunique() < 2:
        return np.nan
    return spearmanr(d.loc[ok, c], d.loc[ok, truth])[0]


def partial_rho(d, c, truth, z):
    ok = d[[c, truth, z]].notna().all(axis=1)
    g = d.loc[ok, [c, truth, z]].rank()
    if len(g) < 5 or g.nunique().min() < 2:
        return np.nan
    C = g.corr().values
    den = np.sqrt((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2))
    return (C[0, 1] - C[0, 2] * C[1, 2]) / den if den > 1e-12 else np.nan


def rho_frame(df, cols, truth, by=("dataset",), fn=rho, **kw):
    rows = []
    for key, d in df.groupby(list(by), sort=False):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        r.update({c: fn(d, c, truth, **kw) for c in cols})
        rows.append(r)
    return pd.DataFrame(rows)


def wil_table(R, pairs, title):
    res = []
    for a, b in pairs:
        ok = R[[a, b]].dropna()
        if len(ok) < 6 or (ok[a] - ok[b]).abs().sum() == 0:
            continue
        res.append((a, b, len(ok), np.median(ok[a] - ok[b]), np.mean(ok[a] - ok[b]), wilcoxon(ok[a], ok[b]).pvalue))
    T = pd.DataFrame(res, columns=["a", "b", "n", "median_diff", "mean_diff", "p"])
    T["p_Holm"] = holm(T.p)
    say(f"\n{title}\n" + T.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    return T


# ---------------------------------------------------------------- Q1-Q2: main benchmark
def build_exp2_table():
    """exp2_candidates.csv (main indices) + exp2_ablation_row_order.csv (DCSI_def, CDbw, cov, PCxDBCV_t5,
    FDS_crisp_t5) -> exp2_candidates_merged.csv"""
    b = pd.read_csv(os.path.join(RES, "exp2_candidates.csv"))
    e = pd.read_csv(os.path.join(RES, "exp2_ablation_row_order.csv"))[
        ["dataset", "candidate", "DCSI_def", "CDbw", "cov", "PCxDBCV_t5", "FDS_crisp_t5"]]
    m = b.merge(e, on=["dataset", "candidate"]).drop(columns=["DCSI"]).rename(columns={"DCSI_def": "DCSI"})
    m.to_csv(os.path.join(RES, "exp2_candidates_merged.csv"), index=False)
    return m


m = build_exp2_table()
IDX = ["FDS", "FDS_crisp_t5", "FDS_v1", "DBCV_t3", "DBCV_t5", "DBCV_t7", "DCSI", "VIASCKDE", "FS", "Bedalli_FS",
       "neg_XB", "PC", "neg_PE", "cov", "F_DBCV"]
NEM = ["FDS", "DBCV_t5", "DCSI", "VIASCKDE", "FS", "Bedalli_FS", "neg_XB", "PC", "neg_PE"]
FAM = ["FDS_crisp_t5", "FDS_v1", "DBCV_t3", "DBCV_t5", "DBCV_t7", "DCSI", "VIASCKDE", "FS", "Bedalli_FS", "neg_XB",
       "PC", "neg_PE", "CDbw"]
say(f"## Main benchmark: {m.dataset.nunique()} data sets, {len(m)} candidates")
m["family"] = m.candidate.str.split(" ").str[0]
for truth in ["FRI", "ARI"]:
    R = rho_frame(m, IDX + ["CDbw"], truth, by=("group", "dataset"))
    G = R.groupby("group")[IDX + ["CDbw"]].mean().reindex(GROUPS); G.loc["All"] = R[IDX + ["CDbw"]].mean()
    say(f"\nTable I: mean Spearman rho ({truth})\n" + G.T.round(3).to_string())
    full = R.dropna(subset=NEM)
    st = friedmanchisquare(*[full[c] for c in NEM])
    rk = full[NEM].rank(axis=1, ascending=False).mean().sort_values()
    cd = nemenyi_cd(len(NEM), len(full))
    say(f"Friedman ({len(full)} data sets, {len(NEM)} indices): chi2={st.statistic:.2f}, p={st.pvalue:.2g}; CD={cd:.3f}; "
        + ", ".join(f"{k}={v:.2f}" for k, v in rk.items()))
    say("Significantly worse than FDS: " + ", ".join(k for k, v in rk.items() if v - rk["FDS"] >= cd))
    rk.to_csv(os.path.join(RES, f"fds_nemenyi_{truth}.csv"), header=["mean_rank"])
    wil_table(R, [("FDS", c) for c in FAM], f"Table II: Wilcoxon + Holm (FDS family), {truth}")
    ok = R[["FDS", "F_DBCV"]].dropna()
    say(f"FDS vs F-DBCV (unadjusted): median diff {np.median(ok.FDS - ok.F_DBCV):.3f}, p={wilcoxon(ok.FDS, ok.F_DBCV).pvalue:.3g}")
    if truth == "FRI":
        Rc = rho_frame(m, ["FDS", "FDS_crisp_t5", "DBCV_t5"], "PC")
        say("Mean within-data-set correlation with PC: " + ", ".join(f"{c}={Rc[c].mean():.3f}" for c in Rc.columns[1:]))
    for z in ["PC", "cov"]:
        cols = ["FDS", "FDS_crisp_t5", "DBCV_t3", "DBCV_t5", "DBCV_t7"]
        P = rho_frame(m, cols, truth, fn=partial_rho, z=z)
        say(f"Partial rho given {z} ({truth}): " + ", ".join(f"{c}={P[c].mean():.3f}" for c in cols))
        wil_table(P, [("FDS", c) for c in cols[1:]], f"Partial rho given {z}: Wilcoxon + Holm, {truth}")
    fam = rho_frame(m, ["FDS", "FDS_crisp_t5", "DBCV_t5", "PC"], truth, by=("family", "dataset"))
    say(f"Mean rho by candidate generator ({truth}):\n" + fam.groupby("family")[["FDS", "FDS_crisp_t5", "DBCV_t5", "PC"]].mean().round(3).to_string())

say("\n## Selection: ARI of the top-scored candidate")
SEL = ["FDS", "FDS_crisp_t5", "FDS_v1", "DBCV_t5", "DBCV_t7", "DBCV_t3", "PC", "neg_PE", "F_DBCV", "Bedalli_FS"]
S = []
for v, d in m.groupby("dataset"):
    best = d.ARI.max(); r = dict(dataset=v)
    for c in SEL:
        dd = d.dropna(subset=[c]); r[c] = dd.loc[dd[c].idxmax(), "ARI"] if len(dd) else np.nan; r[c + "_regret"] = best - r[c]
    S.append(r)
S = pd.DataFrame(S)
for c in SEL:
    say(f"{c}: mean selected ARI {S[c].mean():.3f}, mean regret {S[c+'_regret'].mean():.3f}, "
        f"median regret {S[c+'_regret'].median():.3f}, ARI>0.9 in {(S[c] > 0.9).sum()} data sets")
res = []
for c in ["FDS_crisp_t5", "FDS_v1", "DBCV_t5", "DBCV_t7", "DBCV_t3", "PC", "neg_PE"]:
    ok = S[["FDS", c]].dropna(); dif = ok.FDS - ok[c]
    res.append((c, dif.mean(), wilcoxon(ok.FDS, ok[c]).pvalue if dif.abs().sum() > 0 else 1.0))
T = pd.DataFrame(res, columns=["b", "mean_diff_ARI", "p"]); T["p_Holm"] = holm(T.p)
say(T.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

# ---------------------------------------------------------------- sanity checks
c = pd.read_csv(os.path.join(RES, "exp1_fds_crisp_reduction.csv"))
say(f"\n## Sanity checks\nCrisp reduction: {len(c)} partitions on {c.dataset.nunique()} data sets, max |diff| {c.abs_diff.max():.2e}")
e = pd.read_csv(os.path.join(RES, "exp2_ablation_row_order.csv"))
say(f"Row order: FDS max |change| o0 {np.nanmax(np.abs(e.FDS - e.FDS_o0)):.2e}, o1 {np.nanmax(np.abs(e.FDS - e.FDS_o1)):.2e}; "
    f"DBCV_t5 (o0) median |change| {np.nanmedian(np.abs(e.DBCV_t5 - e.DBCV_t5_o0)):.3f}, max {np.nanmax(np.abs(e.DBCV_t5 - e.DBCV_t5_o0)):.3f}")

# ---------------------------------------------------------------- Q3: noise
say("\n## Noise study")
d3 = pd.read_csv(os.path.join(RES, "exp3_candidates.csv"))
d3["noise"] = d3.dataset.str.extract(r"_noise(\d+)_")[0].astype(float)
c3 = ["FDS", "FDS_v1", "DBCV_t3", "DBCV_t5", "DBCV_t7", "PC", "neg_PE", "FS", "Bedalli_FS", "VIASCKDE", "DCSI", "F_DBCV"]
R3 = rho_frame(d3, c3, "FRI", by=("noise", "dataset"))
G3 = R3.groupby("noise")[c3].mean()
G3.loc["slope_per_10pct"] = pd.Series({c: np.polyfit(R3.dropna(subset=[c]).noise / 10, R3.dropna(subset=[c])[c], 1)[0] for c in c3})
say(f"{d3.dataset.nunique()} data sets, {len(d3)} candidates\n" + G3.T.round(3).to_string())
G3.to_csv(os.path.join(RES, "fds_exp3_noise.csv"))
for g in sorted(R3.noise.unique()):
    P = rho_frame(d3[d3.noise == g], ["FDS", "DBCV_t5", "DBCV_t3", "DBCV_t7"], "FRI", fn=partial_rho, z="PC")
    say(f"noise {g:.0f}%: partial rho given PC " + ", ".join(f"{c}={P[c].mean():.3f}" for c in P.columns[1:]))

# ---------------------------------------------------------------- Q4: bridge
say("\n## Bridge study")
k = pd.read_csv(os.path.join(RES, "exp4_bridge.csv"))
say(k.groupby(["family", "t"])[["FDS", "FDS_v1", "F_DBCV", "DBCV_argmax"]].agg(["mean", "std"]).round(3).to_string())
for fam in ["shared", "noisy"]:
    piv = k[k.family == fam].pivot(index="seed", columns="t", values="FDS")
    mono = (piv.diff(axis=1).iloc[:, 1:] <= 1e-12).all(axis=1).sum(); dif = piv[0.51] - piv[1.0]
    say(f"{fam}: FDS monotone in {mono}/10 seeds; FDS(0.51)-FDS(1) from {dif.min():.3f} to {dif.max():.3f}")

# ---------------------------------------------------------------- Q5: crispness-free
say("\n## Crispness-free study")
d6 = pd.read_csv(os.path.join(RES, "exp6_candidates.csv"))
c6 = ["FDS", "FDS_crisp_t5", "DBCV_t5", "DBCV_argmax", "FS", "Bedalli_FS", "VIASCKDE", "PC", "neg_PE", "cov", "F_DBCV"]
for truth in ["ARI_structure", "FRI"]:
    for lev in sorted(d6.level.unique(), reverse=True):
        R = rho_frame(d6[d6.level == lev], c6, truth)
        say(f"level {lev}, {truth}: " + ", ".join(f"{c}={R[c].mean():.3f}" for c in c6))
    R = rho_frame(d6, c6, truth, by=("group", "dataset"))
    say(f"pooled, {truth}: " + ", ".join(f"{c}={R[c].mean():.3f}" for c in c6))
    wil_table(R, [("FDS", c) for c in c6[1:-1]], f"Crispness-free: Wilcoxon + Holm (FDS family), {truth}")
    Rf = rho_frame(d6[d6.level < 1.0], ["FDS", "FDS_crisp_t5"], truth, by=("level", "dataset")).dropna()
    say(f"fuzzy levels only: FDS {Rf.FDS.mean():.3f} vs crisp FDS {Rf.FDS_crisp_t5.mean():.3f}, "
        f"Wilcoxon over {len(Rf)} level-data-set pairs p={wilcoxon(Rf.FDS, Rf.FDS_crisp_t5).pvalue:.3g}")

# ---------------------------------------------------------------- sensitivity and time
say("\n## Sensitivity and running time")
g = pd.read_csv(os.path.join(RES, "fds_sensitivity_grid.csv"))
for L in [5, 10, 20, 40]:
    err = (g[f"L{L}"] - g.exact).abs(); say(f"L={L}: mean |error| {err.mean():.4f}, max {err.max():.4f} ({len(g)} candidates)")
a = pd.read_csv(os.path.join(RES, "fds_sensitivity_alpha0.csv"))
say("alpha0:\n" + a.groupby(["group", "alpha0"]).rho.mean().unstack().round(3).to_string())
mm = pd.read_csv(os.path.join(RES, "fds_sensitivity_m.csv"))
say("m:\n" + mm.groupby(["group", "m_type"]).rho.mean().unstack().round(3).to_string())
say("Running time (s):\n" + pd.read_csv(os.path.join(RES, "runtime.csv")).round(2).to_string(index=False))

with open(os.path.join(RES, "summary_fds.txt"), "w") as fh:
    fh.write("\n".join(LOG) + "\n")
