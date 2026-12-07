"""Figures 1-4 of the FDS manuscript (run analysis_fds.py first). Output: figures/
Usage: python figures_fds.py"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results"); OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
import fuzzy_density_validity as F
_argv = sys.argv; sys.argv = [_argv[0], "_"]          # import helpers without running any experiment part
from exp_supplementary import make_bridge, U_family
sys.argv = _argv
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, GRID = "#333333", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})

# Fig. 1: level curves W^alpha in Example 1
X, y, near = make_bridge(0); D = cdist(X, X)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
for t, c, ls in [(0.95, C[0], "-"), (0.55, C[1], "--")]:
    val, lv, vals = F.fds(D, U_family(y, near, t, True), 2, grid=None, return_curve=True)
    ax.step(np.r_[0.5, lv], np.r_[vals[0], vals], where="pre", color=c, ls=ls,
            label=f"bridge membership {t} (FDS = {val:.3f})")
ax.set_xlabel(r"cut level $\alpha$"); ax.set_ylabel(r"level score $W^\alpha$"); ax.set_xlim(0.5, 1.0)
ax.legend(loc="center", bbox_to_anchor=(0.62, 0.45), fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_level_curves.png"), dpi=300); plt.close(fig)

# Fig. 2: bridge study
k = pd.read_csv(os.path.join(RES, "exp4_bridge.csv"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, fam, title in [(axs[0], "shared", "shared bridge"), (axs[1], "noisy", "bridge with noise degree")]:
    g = k[k.family == fam].groupby("t")
    for col, lab, c, mk in [("FDS", "FDS", C[0], "o"), ("FDS_v1", "FDS-v1", C[1], "s"), ("DBCV_argmax", "DBCV (argmax)", C[2], "^")]:
        mu, sd = g[col].mean(), g[col].std()
        ax.plot(mu.index, mu.values, color=c, marker=mk, ms=5, label=lab)
        if col == "FDS":
            ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
    ref = k[k.family == "crisp_noise"].FDS.mean()
    ax.axhline(ref, color="#777777", ls=":", lw=1.2)
    ax.text(0.515, ref + 0.012, "FDS, bridge as crisp noise", fontsize=7, color=TXT)
    ax.set_title(title, fontsize=9, color=TXT); ax.set_xlabel("bridge membership $t$ in the nearer moon")
axs[0].set_ylabel("index value (mean over 10 seeds)"); axs[0].legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_bridge.png"), dpi=300); plt.close(fig)

# Fig. 3: noise
g3 = pd.read_csv(os.path.join(RES, "fds_exp3_noise.csv"), index_col=0).drop(index="slope_per_10pct")
fig, ax = plt.subplots(figsize=(5.2, 3.0))
for col, lab, c, mk in [("FDS", "FDS", C[0], "o"), ("FDS_v1", "FDS-v1", C[1], "s"), ("DBCV_t5", r"DBCV ($\tau$ = 0.5)", C[2], "^"), ("PC", "PC", C[3], "D")]:
    ax.plot(g3.index.astype(float), g3[col], color=c, marker=mk, ms=5, label=lab)
ax.set_xlabel("uniform noise (%)"); ax.set_ylabel(r"mean Spearman $\rho$ with FRI"); ax.legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_noise.png"), dpi=300); plt.close(fig)

# Fig. 4: Friedman average ranks and Nemenyi CD
names = {"FDS": "FDS", "PC": "PC", "neg_PE": "−PE", "DBCV_t5": "DBCV (τ = 0.5)", "Bedalli_FS": "Bedalli silhouette",
         "FS": "Fuzzy silhouette", "VIASCKDE": "VIASCKDE", "DCSI": "DCSI", "neg_XB": "−Xie–Beni"}
sys.path.insert(0, HERE); from algorithms_extra import nemenyi_cd
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
for ax, t in zip(axs, ["FRI", "ARI"]):
    r = pd.read_csv(os.path.join(RES, f"fds_nemenyi_{t}.csv"), index_col=0).mean_rank.sort_values(ascending=False)
    cd = nemenyi_cd(9, 36); base = r["FDS"]
    cols = [C[0] if i == "FDS" else ("#9c9c9c" if v - base >= cd else "#555555") for i, v in r.items()]
    ax.scatter(r.values, range(len(r)), color=cols, s=36, zorder=3)
    ax.set_yticks(range(len(r))); ax.set_yticklabels([names[i] for i in r.index])
    ax.axvspan(base, base + cd, color=C[0], alpha=0.10, lw=0)
    ax.set_title(f"ground truth: {t}", fontsize=9, color=TXT); ax.set_xlabel("average rank (lower is better)")
    ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_ranks.png"), dpi=300); plt.close(fig)
print("figures written to", OUT)
