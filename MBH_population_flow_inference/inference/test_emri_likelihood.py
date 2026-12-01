#!/usr/bin/env python
"""test_emri_likelihood.py -- sanity checks of the EMRI likelihood on one mock: n_eff of the importance table per event at the truth, alpha, Lambda_tot, timing, and 1-D slices of ln L through the truth for each hyper-parameter (the max should sit near the truth; flat for the uniform-occupation scenarios in logM0/delta/theta)."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emri_pop_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--mock", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n", type=int, default=21); a = ap.parse_args()
M = np.load(a.mock); like = EMRILikelihood(M["obs"], M["cov"], device=a.device); tr = M["lam_true"].astype(np.float64)
t = time.time(); ll0, al, lt, num = like.loglike(tr, diag=True); torch.cuda.synchronize() if a.device == "cuda" else None
R = dict(n_events=like.n, lnL_truth=ll0, alpha=al, Lambda_tot=lt, mu=lt * al, mock_mu=float(M["mu"]), sig_lgM_med=float(np.median(np.sqrt(M["cov"][:, 0, 0]))), sig_a_med=float(np.median(np.sqrt(M["cov"][:, 1, 1]))), sig_z_over_z_med=float(np.median(np.sqrt(M["cov"][:, 2, 2]) / M["truth"][:, 2])), sig_z_over_z_max=float(np.max(np.sqrt(M["cov"][:, 2, 2]) / M["truth"][:, 2])), num_min=float(num.min()))
t = time.time(); [like.loglike(tr) for _ in range(5)]; R["sec_per_eval"] = (time.time() - t) / 5; print(json.dumps({k: v for k, v in R.items() if k != "slices"}), flush=True)
fig, ax = plt.subplots(1, 6, figsize=(20, 3.2)); sl = {}
for j, k in enumerate(LAMBDA_NAMES):
    lo, hi = PRIOR_BOX[k]; g = np.linspace(lo, hi, a.n); ll = []
    for v in g:
        l = tr.copy(); l[j] = v; ll.append(like.loglike(l))
    ll = np.array(ll); sl[k] = dict(grid=g.tolist(), lnL=ll.tolist()); ax[j].plot(g, ll - ll.max()); ax[j].axvline(tr[j], color="r", ls="--"); ax[j].set_xlabel(k); ax[j].set_ylim(-30, 1)
    print(f"{k:8s} truth {tr[j]:.3f}  argmax {g[ll.argmax()]:.3f}  lnL range {ll.max() - ll.min():.1f}", flush=True)
R["slices"] = sl; ax[0].set_ylabel("ln L - max"); fig.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out + ".png", dpi=120); json.dump(R, open(a.out + ".json", "w"))
