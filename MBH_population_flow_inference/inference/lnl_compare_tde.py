"""Compare ln L at the true Lambda, the posterior median, and per-event contributions, plus 1-D slices, for one TDE mock."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
mock = sys.argv[1]; post = sys.argv[2] if len(sys.argv) > 2 else None
M = np.load(mock, allow_pickle=True); sv = str(M["survey"])
L = TDELikelihood(TDEPopulation(sv, "cuda", refine=2), M["obs"], M["cov"])
tr = M["lam_true"].astype(float); med = np.median(np.load(post, allow_pickle=True)["samples"], 0) if post else tr
lams = np.stack([tr, med]); ll = L.loglike_batch(lams)
print("n events", L.n); print("lnL(truth)=%.2f  lnL(post median)=%.2f  diff(med-truth)=%.2f" % (ll[0], ll[1], ll[1]-ll[0]))
names = ["A","B","scatter","logM0","delta","theta"]
for k, nm in enumerate(names):
    lo, hi = PRIOR_BOX[nm if nm != "delta" else "delta"]
    xs = np.linspace(lo, hi, 9) if nm != "delta" else np.exp(np.linspace(np.log(lo), np.log(hi), 9))
    ls = np.tile(tr, (9, 1)); ls[:, k] = xs; v = L.loglike_batch(ls)
    print(f"{nm:8s} truth {tr[k]:.3f}  slice lnL-lnL(truth):", " ".join(f"{x:.2f}:{y-ll[0]:+.1f}" for x, y in zip(xs, v)))
