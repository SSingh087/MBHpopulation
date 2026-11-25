#!/usr/bin/env python
"""plot_score_test.py [--paper] -- figure of the score test: total score z per parameter for each likelihood variant and survey.
z = sum_i s_i / sqrt(sum_i s_i^2) over all events of all universes, s_i = d ln l_i / d Lambda at the true Lambda.  For an unbiased likelihood z ~ N(0,1);
the sign gives the direction in which the likelihood pulls the parameter away from the truth."""
import glob, sys, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; OUT = f"{D}/plots/score_test"; os.makedirs(OUT, exist_ok=True)
PL = [r"$A$", r"$B$", r"$\sigma_\mathrm{scatter}$", r"$\log M_0$", r"$\delta$", r"$\theta$"]
LAB = dict(table_obs="production: table at observed nuisances, averaged P(g)", oracle="covariance fixed at the true point (oracle)", table_true="table at true nuisances, averaged P(g)",
           exact_true="exact kernel p_det(g,nu) N(x; g, C(g,nu)) at the true nu", S16="nuisance-marginalised kernel, 16 draws/event", S32="nuisance-marginalised kernel, 32 draws/event", S64="nuisance-marginalised kernel, 64 draws/event")
def collect(sv, v):
    if v in ("table_obs", "oracle", "table_true", "exact_true"): fs = sorted(glob.glob(f"{D}/score_test/{sv}_u*.npz")); key = f"s_{v}"
    else: fs = sorted(glob.glob(f"{D}/score_test/pm/{v}_{sv}_u*.npz")); key = None
    out = []
    for f in fs:
        z = np.load(f); k = key or [x for x in z.files if x.startswith("s_")][0]
        if k in z.files: out.append((z[k], int(z["n"])))
    return out
rows = []
for sv, vs in (("ZTF", ("table_obs", "oracle", "table_true", "exact_true", "S16")), ("LSST", ("table_obs", "oracle", "table_true", "exact_true", "S16", "S32", "S64"))):
    for v in vs:
        Z = collect(sv, v)
        if len(Z) < 5: continue
        S = sum(z.sum(0) for z, _ in Z); F = sum((z ** 2).sum(0) for z, _ in Z)
        rows.append((sv, f"{sv}: {LAB[v]}", S / np.sqrt(F), len(Z), sum(n for _, n in Z)))
M = np.array([r[2] for r in rows]); nr = len(rows); V = 10
fig, ax = plt.subplots(figsize=(10.5, 0.55 * nr + 1.9)); im = ax.imshow(np.clip(M, -V, V), cmap="RdBu_r", vmin=-V, vmax=V, aspect="auto")
for i in range(nr):
    for k in range(6):
        ok = abs(M[i, k]) < 3; ax.text(k, i, f"{M[i, k]:+.1f}" + (" ✓" if ok else ""), ha="center", va="center", fontsize=9, color="white" if abs(M[i, k]) > 6 else "black", fontweight="normal" if ok else "bold")
ax.set_xticks(range(6)); ax.set_xticklabels(PL, fontsize=11); ax.xaxis.tick_top(); ax.set_yticks(range(nr)); ax.set_yticklabels([f"{r[1]}  [{r[3]} univ., {r[4]} ev.]" for r in rows], fontsize=8)
for i in range(1, nr):
    if rows[i][0] != rows[i - 1][0]: ax.axhline(i - .5, color="k", lw=1.8)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, nr), minor=True); ax.grid(which="minor", color="w", lw=1.5); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("total score z (clipped at ±10)", fontsize=8)
ax.set_title("Score test of the likelihood at the true Λ (no sampling)\n|z| < 3 (✓) = consistent with an unbiased likelihood; sign = direction of the bias", fontsize=10, pad=34)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_score_test.png", dpi=170); fig.savefig(f"{OUT}/fig_score_test.pdf")
if "--paper" in sys.argv: os.system(f"cp {OUT}/fig_score_test.pdf /home/2673888s/EMRI_TDE_flow_inference/paper/figs/")
for r in rows: print(f"{r[1]:70s}", " ".join(f"{x:+6.1f}" for x in r[2]), r[3], r[4])
