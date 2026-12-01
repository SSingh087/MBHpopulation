"""noise_variant.py MODE OUT -- bisect the mock-vs-likelihood difference.  Builds a mock variant and reports lnL(truth) - lnL(biased point) with the table-kernel likelihood (truth should win by >>0 if mock matches the likelihood). CPU.
 sc          self-consistent mock (sources ~ p P at truth, noise = table C(x_true), no redraw)
 sc_trunc    same + redraw noise until obs inside lgM in [4,7], z>1e-3
 hm_exact    hetmean sources, noise N(x_true, exact C1 block), no redraw
 hm_table    hetmean sources, noise N(x_true, table C(x_true)), no redraw
 hm_table_tr hm_table + redraw into box
 hm_exact_tr hm_exact + redraw into box        (hetmean itself = hm_exact_tr with the mock's own noise draw)"""
import sys, glob
from tde_pop_lib import *
from scipy.interpolate import RegularGridInterpolator as RGI
mode, out = sys.argv[1:3]; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 11; import os; D0 = f"{DATA}/simulations/inference_mocks"; tabn = "tde_LSST_hetmean"
Mh = dict(np.load(f"{D0}/tde_LSST_hetmean.npz", allow_pickle=True)); n = len(Mh["obs"]); lam = Mh["lam_true"]
Z = [np.load(f) for f in sorted(glob.glob(f"{DATA}/covtab/{tabn}_*.npz"))]; sm, sz, rho = (np.concatenate([z[k] for z in Z]) for k in ("sm", "sz", "rho"))
pop = TDEPopulation("LSST", "cpu", refine=int(os.environ.get("REFINE", 2))); rng = np.random.default_rng(SEED)
dl = np.diff(np.unique(pop.lgM))[0]; lzs = np.diff(np.log(np.unique(pop.z)))[0]; zr = np.exp(lzs) - 1; mg = np.linspace(4, 7, sm.shape[1]); zgc = np.exp(np.linspace(np.log(1e-3), np.log(ZMAX["LSST"]), sm.shape[2]))
if mode.startswith("sc"):
    w = pop.weights(lam).numpy(); w /= w.sum(); cell = rng.choice(len(w), n, p=w); x = pop.lgM[cell] + (rng.random(n) - .5) * dl; z = pop.z[cell] * np.exp((rng.random(n) - .5) * lzs)
else: x, z = Mh["truth"][:, 0], Mh["truth"][:, 1]
def Ctab(i):
    f = lambda a: RGI((mg, np.log(zgc)), a[i], bounds_error=False, fill_value=None)([[x[i], np.log(z[i])]])[0]
    Sm = max(np.exp(f(np.log(sm))), .5 * dl); Sz = max(np.exp(f(np.log(sz))), .5 * zr * z[i]); R = float(np.clip(f(rho), -.99, .99)); return np.array([[Sm * Sm, R * Sm * Sz], [R * Sm * Sz, Sz * Sz]])
trunc = mode.endswith("trunc") or mode.endswith("_tr"); obs = np.empty((n, 2)); nre = 0
for i in range(n):
    C = Mh["cov_true"][i] if "exact" in mode else Ctab(i); L = np.linalg.cholesky(C + 1e-15 * np.eye(2))
    for _ in range(1000):
        o = np.array([x[i], z[i]]) + L @ rng.standard_normal(2)
        if not trunc or (4 <= o[0] <= 7 and o[1] > 1e-3): break
        nre += 1
    obs[i] = o
print(mode, "events", n, "redraws", nre, "obs outside box", ((obs[:, 0] < 4) | (obs[:, 0] > 7) | (obs[:, 1] <= 1e-3)).sum(), flush=True)
PD = os.environ.get("PDET")
pdet = None if not PD else np.concatenate([np.load(f)["pd_" + PD] for f in sorted(glob.glob(f"{DATA}/pdtab/tde_LSST_hetmean_*.npz"))])
L = TDELikelihood(pop, obs, Mh["cov"], covtab=(sm, sz, rho), pdet=pdet); P = np.load(f"{DATA}/inference_runs/tde_het_sigmaHV_LSST/posterior.npz", allow_pickle=True); bias = np.median(P["samples"], 0)
def lnl(l):
    w = pop.weights(l); a = w.sum(); return (torch.log((L.K @ w.float()).double().clamp_min(1e-300)) - torch.log(a)).sum().item()
t, b = lnl(lam), lnl(bias); print(f"RESULT {mode}: lnL(truth) {t:.2f}  lnL(biased pt) {b:.2f}  truth - biased = {t-b:+.2f}")
np.savez(out, obs=obs, mode=mode, t=t, b=b)
