"""Same mock, different likelihood settings: where does the ln L maximum sit?  Reports lnL(posterior median)-lnL(truth) and the B slice for
 (refine, floor, quoted covariance) variants.  python test_tde_lnl_variants.py mock.npz posterior.npz"""
import sys, os, numpy as np, gc, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
M = np.load(sys.argv[1], allow_pickle=True); sv = str(M["survey"]); P = np.load(sys.argv[2], allow_pickle=True)
tr = M["lam_true"].astype(float); med = np.median(P["samples"], 0); lams = np.stack([tr, med])
Bs = np.linspace(3.25, 5.85, 8); lb = np.tile(tr, (8, 1)); lb[:, 1] = Bs
for refine, floor, quote in [(2, .5, "C2"), (3, .5, "C2"), (3, .1, "C2"), (2, .5, "C1"), (2, .1, "C2")]:
    cov = M["cov"] if quote == "C2" else M["cov_true"]
    L = TDELikelihood(TDEPopulation(sv, "cuda", refine=refine), M["obs"], cov, min_sigma_cells=floor)
    ll = L.loglike_batch(lams); v = L.loglike_batch(lb)
    print(f"refine {refine} floor {floor} quoted {quote}: floored {L.n_floored}  lnL(med)-lnL(tr) {ll[1]-ll[0]:+.1f}   B-slice (lnL-lnL(tr)):", " ".join(f"{b:.2f}:{x-ll[0]:+.0f}" for b, x in zip(Bs, v)), flush=True)
    del L; gc.collect(); torch.cuda.empty_cache()
