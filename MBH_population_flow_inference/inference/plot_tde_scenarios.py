#!/usr/bin/env python
"""Combined violin plots of the finished TDE population-inference runs: (1) four scenarios x {ZTF, LSST}; (2) the LSST sigmaHV error-scaling test (full, /3, /10)."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
B = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; R = f"{B}/inference_runs"; OUT = f"{B}/plots/scenarios"; os.makedirs(OUT, exist_ok=True)
NAMES = ["A", "B", "scatter", "logM0", "delta", "theta"]; LAB = [r"$A$", r"$B$", r"scatter", r"$\log M_0$", r"$\delta$", r"$\theta$"]
from priors import PRIOR_BOX
COL = {"ZTF": "#1f77b4", "LSST": "#d95f02"}; SC = [("σHU", "HU"), ("σNU", "NU"), ("σHV", "HV"), ("σNV", "NV")]
def load(p): d = np.load(p, allow_pickle=True); return d["samples"], d["lam_true"]
def violin(ax, x, pos, col, w=0.38):
    vp = ax.violinplot(x, positions=[pos], widths=w * 2, showextrema=False)
    for b in vp["bodies"]: b.set_facecolor(col); b.set_edgecolor("0.15"); b.set_linewidth(0.5); b.set_alpha(0.85)
    for q, ls in ((16, ":"), (50, "--"), (84, ":")): ax.plot([pos - w, pos + w], [np.percentile(x, q)] * 2, color="0.1", lw=0.7, ls=ls)

# (1) scenarios
fig, axs = plt.subplots(1, 6, figsize=(17, 3.6)); truth = None
for j, nm in enumerate(NAMES):
    ax = axs[j]
    for i, (lab, s) in enumerate(SC):
        for k, sv in enumerate(("ZTF", "LSST")):
            f = f"{R}/tde_fid_mu_seed1_sigma{s}_legacy_a075/{sv}/posterior.npz"
            if not os.path.exists(f): continue
            S, truth = load(f); violin(ax, S[:, j], i + (-0.21 if sv == "ZTF" else 0.21), COL[sv], 0.2)
    lo, hi = PRIOR_BOX[nm]; ax.set_ylim(lo, hi); ax.axhline(truth[j], color="k", ls="--", lw=0.9); ax.set_xticks(range(4)); ax.set_xticklabels([x[0] for x in SC], fontsize=8); ax.set_ylabel(LAB[j]); ax.set_xlim(-0.6, 3.6)
fig.legend(handles=[plt.Line2D([], [], color=COL[k], lw=5, label=k) for k in COL] + [plt.Line2D([], [], color="k", ls="--", lw=0.9, label="injected (fiducial)")], loc="lower center", ncol=3, frameon=False)
fig.suptitle("TDE population inference, one mock per scenario (full Fisher errors, double covariance)", fontsize=10); fig.tight_layout(rect=(0, 0.07, 1, 0.95)); fig.savefig(f"{OUT}/tde_violins_all_scenarios.png", dpi=150); plt.close(fig)

# (2) error-scaling test (LSST, sigmaHV)
runs = [("full errors", f"{R}/tde_fid_mu_seed1_sigmaHV_legacy_a075/LSST/posterior.npz"), ("errors / 3", f"{R}/tde_errscale3_sigmaHV_LSST/posterior.npz"), ("errors / 10", f"{R}/tde_errscale10_sigmaHV_LSST/posterior.npz")]
fig, axs = plt.subplots(1, 6, figsize=(15, 3.4)); summ = {}
for j, nm in enumerate(NAMES):
    ax = axs[j]
    for i, (lab, f) in enumerate(runs):
        if not os.path.exists(f): continue
        S, truth = load(f); violin(ax, S[:, j], i, COL["LSST"], 0.35); summ.setdefault(nm, {})[lab] = dict(median=float(np.median(S[:, j])), lo16=float(np.percentile(S[:, j], 16)), hi84=float(np.percentile(S[:, j], 84)), truth_quantile=float((S[:, j] < truth[j]).mean()))
    lo, hi = PRIOR_BOX[nm]; ax.set_ylim(lo, hi); ax.axhline(truth[j], color="k", ls="--", lw=0.9); ax.set_xticks(range(3)); ax.set_xticklabels([r[0] for r in runs], fontsize=7, rotation=20); ax.set_ylabel(LAB[j]); ax.set_xlim(-0.6, 2.6)
fig.suptitle("LSST, σHV: posterior vs the size of the observation errors (same events; dashed = injected)", fontsize=10); fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{OUT}/tde_violins_error_scaling.png", dpi=150)
json.dump(summ, open(f"{OUT}/tde_error_scaling_summary.json", "w"), indent=1); print("saved", OUT)
