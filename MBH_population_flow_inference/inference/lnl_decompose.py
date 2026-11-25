"""lnl_decompose.py -- per-event ln l_i and ln alpha at the true Lambda vs the posterior median (+16/84%): which events/terms prefer the biased point?  CPU.
  python lnl_decompose.py MOCK COVTAB POSTERIOR.npz OUT.npz"""
import sys, glob
from tde_pop_lib import *
mock, tabn, post, out = sys.argv[1:5]
M = np.load(mock, allow_pickle=True); sv = str(M["survey"]); P = np.load(post, allow_pickle=True)
Z = [np.load(f) for f in sorted(glob.glob(f"{DATA}/covtab/{tabn}_*.npz"))]; tab = tuple(np.concatenate([z[k] for z in Z]) for k in ("sm", "sz", "rho"))
pop = TDEPopulation(sv, "cpu"); L = TDELikelihood(pop, M["obs"], M["cov"], covtab=tab)
S = P["samples"]; pts = {"truth": M["lam_true"], "median": np.median(S, 0), "p16": np.percentile(S, 16, 0), "p84": np.percentile(S, 84, 0), "maxpost": S[len(S) // 2]}
res = {}
for k, lam in pts.items():
    w = pop.weights(lam); alpha = w.sum(); num = (L.K @ w.float()).double()
    li = (torch.log(num.clamp_min(1e-300)) - torch.log(alpha)).numpy(); res[k] = li; res["lnalpha_" + k] = np.log(alpha.item()); res["lam_" + k] = lam
    print(f"{k:8s} lam {np.round(lam,3)}  lnL {li.sum():.2f}  = sum ln num {torch.log(num.clamp_min(1e-300)).sum().item():.2f}  - N ln alpha {len(li)*np.log(alpha.item()):.2f}  (alpha {alpha.item():.4g})", flush=True)
d = res["median"] - res["truth"]; print("median-truth: total", d.sum(), " events preferring median", (d > 0).sum(), "of", len(d))
o = np.argsort(-np.abs(d))[:10]; print("top |d| events:", o, d[o]); print("obs of those:", M["obs"][o])
np.savez(out, d=d, obs=M["obs"], **{k: v for k, v in res.items()})
