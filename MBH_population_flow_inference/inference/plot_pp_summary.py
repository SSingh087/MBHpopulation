#!/usr/bin/env python
"""plot_pp_summary.py -- publication figures for the population-inference calibration (P-P) tests.

  fig_pp_pull_summary : heat map, rows = tests, columns = hyper-parameters, colour/number = median pull (posterior median - truth)/posterior std over the universes;
                        a dot marks a KS p-value < 0.01 (truth-quantiles not uniform).  Blue = inferred too low, red = too high.
  fig_pp_curves       : small multiples of the P-P curves (one panel per test) with the 95 per cent band expected for a calibrated posterior.
Tests whose runs are not (yet) finished are skipped.  Output: <DATA>/plots/pp_summary/ and, when --paper is given, the paper figure directory."""
import sys, glob, os, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; OUT = f"{D}/plots/pp_summary"; os.makedirs(OUT, exist_ok=True)
import re
PAPER = "/home/2673888s/EMRI_TDE_flow_inference/paper/figs" if "--paper" in sys.argv else None
PAR = ["A", "B", "scatter", "logM0", "delta", "theta"]; PL = [r"$A$", r"$B$", r"$\sigma_\mathrm{scatter}$", r"$\log M_0$", r"$\delta$", r"$\theta$"]
# (group, label, prefix, tag)
TESTS = [
    ("EMRI", "EMRI, ~10 events", "emri", "ppe"),
    ("LSST", "LSST: baseline", "tde_LSST", "ppu"),
    ("LSST", "LSST: true covariance (oracle)", "tde_LSST", "lO"),
    ("LSST", "LSST: NEW nuisance-marginalised kernel (p_det inside)", "tde_LSST", "pmz"),
    ("ZTF", "ZTF: baseline (table kernel, observed nuisances)", "tde_ZTF", "ppz"),
    ("ZTF", "ZTF: selection function = 1", "tde_ZTF", "ppn"),
    ("ZTF", "ZTF: smooth taper at the box edge", "tde_ZTF", "ppt"),
    ("ZTF", "ZTF: covariance quoted at observed values", "tde_ZTF", "ladQ"),
    ("ZTF", "ZTF: true covariance (oracle)", "tde_ZTF", "ladO"),
    ("ZTF", "ZTF: table with true nuisances", "tde_ZTF", "ppn2"),
    ("ZTF", "ZTF: table with marginalised nuisances", "tde_ZTF", "ppm"),
    ("ZTF", "ZTF: NEW nuisance-marginalised kernel (p_det inside)", "tde_ZTF", "pmz"),
]
R = []
for g, lab, pre, tag in TESTS:
    fs = sorted(glob.glob(f"{D}/inference_runs/{pre}_{tag}_u*/posterior.npz"))
    if len(fs) < 30: print("skip", tag, len(fs)); continue
    Q, Z = [], []
    for f in fs:
        z = np.load(f, allow_pickle=True); S, t = z["samples"], z["lam_true"]; Q.append((S < t[None]).mean(0)); Z.append((np.median(S, 0) - t) / S.std(0))
    Q, Z = np.array(Q), np.array(Z); R.append(dict(group=g, label=lab, tag=tag, Q=Q, med=np.median(Z, 0), p=np.array([stats.kstest(Q[:, k], "uniform").pvalue for k in range(6)]), n=len(Q)))
print([r["tag"] for r in R])
# ---------------------------------------------------------------- heat map
nr = len(R); fig, ax = plt.subplots(figsize=(9.2, 0.62 * nr + 1.6)); M = np.array([r["med"] for r in R]); V = 4.0
im = ax.imshow(np.clip(M, -V, V), cmap="RdBu_r", vmin=-V, vmax=V, aspect="auto")
for i, r in enumerate(R):
    for k in range(6):
        txt = f"{M[i, k]:+.1f}" + ("  •" if r["p"][k] < 0.01 else ""); ax.text(k, i, txt, ha="center", va="center", fontsize=9, color="white" if abs(M[i, k]) > 2.4 else "black", fontweight="bold" if r["p"][k] < 0.01 else "normal")
ax.set_xticks(range(6)); ax.set_xticklabels(PL, fontsize=11); ax.xaxis.tick_top(); ax.set_yticks(range(nr)); ax.set_yticklabels([r["label"] for r in R], fontsize=9)
for i in range(1, nr):
    if R[i]["group"] != R[i - 1]["group"]: ax.axhline(i - .5, color="k", lw=1.6)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, nr), minor=True); ax.grid(which="minor", color="w", lw=1.5); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("median pull  (inferred − truth) / σ_post\n(colour clipped at ±4)", fontsize=8)
ax.set_title("Is the population inference calibrated?  Median pull over 51 prior-drawn universes\n(• = truth-quantiles not uniform, KS p < 0.01; ~0 = unbiased)", fontsize=10, pad=34)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_pp_pull_summary.png", dpi=170); fig.savefig(f"{OUT}/fig_pp_pull_summary.pdf")
# ---------------------------------------------------------------- P-P curves
nc = 4; nrw = int(np.ceil(nr / nc)); fig, axs = plt.subplots(nrw, nc, figsize=(3.4 * nc, 3.2 * nrw), sharex=True, sharey=True); axs = np.atleast_1d(axs).ravel(); u = np.linspace(0, 1, 200); cols = plt.cm.tab10(np.arange(6))
for a, r in zip(axs, R):
    n = r["n"]; a.fill_between(u, stats.binom.ppf(.025, n, u) / n, stats.binom.ppf(.975, n, u) / n, color="0.88"); a.plot([0, 1], [0, 1], "k:", lw=.8)
    for k in range(6): q = np.sort(r["Q"][:, k]); a.step(np.r_[0, q, 1], np.r_[0, np.arange(1, n + 1) / n, 1], where="post", color=cols[k], lw=1.3, label=PL[k])
    a.set_title(r["label"], fontsize=8); a.set_xlim(0, 1); a.set_ylim(0, 1)
for a in axs[nr:]: a.axis("off")
axs[0].legend(fontsize=7, loc="upper left", ncol=2)
for a in axs[::nc]: a.set_ylabel("fraction of universes", fontsize=8)
for a in axs[max(nr - nc, 0):nr]: a.set_xlabel("posterior quantile of the truth", fontsize=8)
fig.suptitle("P-P curves: on the diagonal / inside the grey band = calibrated; above or below = biased", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/fig_pp_curves.png", dpi=150); fig.savefig(f"{OUT}/fig_pp_curves.pdf")

# ---------------------------------------------------------------- one P-P figure per channel (EMRI / ZTF / LSST): every test of the channel, in the order they were made
for g in ("EMRI", "ZTF", "LSST"):
    Rg = [r for r in R if r["group"] == g]
    if not Rg: continue
    m = len(Rg); nc2 = min(m, 4); nr2 = int(np.ceil(m / nc2)); fig, axs = plt.subplots(nr2, nc2, figsize=(3.5 * nc2, 3.4 * nr2), sharex=True, sharey=True, squeeze=False); axs = axs.ravel()
    for a, r in zip(axs, Rg):
        n = r["n"]; a.fill_between(u, stats.binom.ppf(.025, n, u) / n, stats.binom.ppf(.975, n, u) / n, color="0.88"); a.plot([0, 1], [0, 1], "k:", lw=.8)
        for k in range(6): q = np.sort(r["Q"][:, k]); a.step(np.r_[0, q, 1], np.r_[0, np.arange(1, n + 1) / n, 1], where="post", color=cols[k], lw=1.4, label=PL[k] + (" •" if r["p"][k] < 0.01 else ""))
        a.set_title(r["label"] + f"  [{n} univ.]", fontsize=8, color="darkgreen" if "NEW" in r["label"] else "k"); a.set_xlim(0, 1); a.set_ylim(0, 1); a.legend(fontsize=6, loc="upper left", ncol=2, title="• = KS p<0.01", title_fontsize=6)
    for a in axs[m:]: a.axis("off")
    for a in axs[::nc2]: a.set_ylabel("fraction of universes", fontsize=8)
    for a in axs[-nc2:]: a.set_xlabel("posterior quantile of the truth", fontsize=8)
    fig.suptitle(f"{g}: P-P curves, before and after the changes (grey band = calibrated)", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/fig_pp_{g}.png", dpi=150); fig.savefig(f"{OUT}/fig_pp_{g}.pdf")
    if PAPER: os.system(f"cp {OUT}/fig_pp_{g}.pdf {PAPER}/")
if PAPER:
    os.makedirs(PAPER, exist_ok=True)
    for f in ("fig_pp_pull_summary.pdf", "fig_pp_curves.pdf"): os.system(f"cp {OUT}/{f} {PAPER}/{f}")
print("wrote", OUT)
# ---------------------------------------------------------------- LaTeX table (median pull; $^\bullet$ = KS p < 0.01)
rows = []
for r in R:
    cells = " & ".join(f"${r['med'][k]:+.1f}$" + (r"$^\bullet$" if r["p"][k] < 0.01 else "") for k in range(6)); lab = r["label"].replace("~", "$\\sim$"); rows.append(f"{lab} & {r['n']} & {cells} \\\\")
tex = "\\begin{tabular}{lrrrrrrr}\\hline\nTest & $N_\\mathrm{univ}$ & $A$ & $B$ & $\\sigma_\\mathrm{scatter}$ & $\\log M_0$ & $\\delta$ & $\\theta$ \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n"
open(f"{OUT}/tab_pp_summary.tex", "w").write(tex)
if PAPER: os.system(f"cp {OUT}/tab_pp_summary.tex {PAPER}/tab_pp_summary.tex")
