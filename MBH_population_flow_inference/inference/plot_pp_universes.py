#!/usr/bin/env python
"""plot_pp_universes.py TAG -- P-P / rank test over many mock universes (truth ~ prior): for each parameter the posterior quantile of the truth in every finished universe; uniform = calibrated.
Writes <DATA>/plots/<TAG>/pp.png, ranks.png and <DATA>/logs/<TAG>/pp_summary.json."""
import sys, glob, json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
tag = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else "tde_LSST"; D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; names = ["A", "B", "scatter", "logM0", "delta", "theta"]
Q, Zs, ids = [], [], []
for f in sorted(glob.glob(f"{D}/inference_runs/{pre}_{tag}_u*/posterior.npz")):
    z = np.load(f, allow_pickle=True); S, t = z["samples"], z["lam_true"]; Q.append((S < t[None]).mean(0)); Zs.append((np.median(S, 0) - t) / S.std(0)); ids.append(f.split("_u")[-1].split("/")[0])
Q, Zs = np.array(Q), np.array(Zs); n = len(Q); print(n, "universes finished")
os.makedirs(f"{D}/plots/{tag}", exist_ok=True); os.makedirs(f"{D}/logs/{tag}", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 5)); u = np.linspace(0, 1, 200)
ax[0].fill_between(u, stats.binom.ppf(.025, n, u) / n, stats.binom.ppf(.975, n, u) / n, color="0.88"); ax[0].plot([0, 1], [0, 1], "k:", lw=1)
summ = {"n_universes": n}
for k, nm in enumerate(names):
    q = np.sort(Q[:, k]); ax[0].step(q, np.arange(1, n + 1) / n, where="post", label=f"{nm} (KS p={stats.kstest(q, 'uniform').pvalue:.3f})")
    summ[nm] = dict(ks_p=float(stats.kstest(q, "uniform").pvalue), mean_quantile=float(q.mean()), median_pull=float(np.median(Zs[:, k])), mean_pull=float(Zs[:, k].mean()), pull_std=float(Zs[:, k].std()))
ax[0].set_xlabel("posterior quantile of truth"); ax[0].set_ylabel("fraction of universes"); ax[0].legend(fontsize=8); ax[0].set_title(f"P-P, {pre}, {n} universes (grey = 95% for calibrated)")
ax[1].boxplot(Zs, labels=names, showfliers=True); ax[1].axhline(0, c="k", ls=":"); ax[1].set_ylabel("(median - truth) / posterior std"); ax[1].set_title("pull: systematic offset if boxes miss 0")
plt.tight_layout(); plt.savefig(f"{D}/plots/{tag}/pp.png", dpi=130)
fig, ax = plt.subplots(1, 6, figsize=(18, 3))
for k, nm in enumerate(names): ax[k].hist(Q[:, k], bins=10, range=(0, 1)); ax[k].axhline(n / 10, c="k", ls=":"); ax[k].set_title(nm)
plt.tight_layout(); plt.savefig(f"{D}/plots/{tag}/ranks.png", dpi=110); json.dump(summ, open(f"{D}/logs/{tag}/pp_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
