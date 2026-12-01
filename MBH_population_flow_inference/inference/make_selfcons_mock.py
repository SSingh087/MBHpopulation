"""make_selfcons_mock.py -- mock drawn EXACTLY from the likelihood's own model: source cell ~ p(x|Lam_true)P(x), obs = x + N(0, C_i(x)) with C_i(x) from the same table/floors/clamp as TDELikelihood._init_het.  CPU.
  python make_selfcons_mock.py MOCK_TEMPLATE COVTAB OUT [seed]"""
import sys, glob
from tde_pop_lib import *
from scipy.interpolate import RegularGridInterpolator as RGI
tm, tabn, out = sys.argv[1:4]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
M = dict(np.load(tm, allow_pickle=True)); sv = str(M["survey"]); lam = M["lam_true"]; n = len(M["obs"])
Z = [np.load(f) for f in sorted(glob.glob(f"{DATA}/covtab/{tabn}_*.npz"))]; sm, sz, rho = (np.concatenate([z[k] for z in Z]) for k in ("sm", "sz", "rho"))
pop = TDEPopulation(sv, "cpu"); rng = np.random.default_rng(seed)
w = pop.weights(lam).numpy(); w = w / w.sum(); cell = rng.choice(len(w), n, p=w)
dl = np.diff(np.unique(pop.lgM))[0]; lzs = np.diff(np.log(np.unique(pop.z)))[0]
x = pop.lgM[cell] + (rng.random(n) - .5) * dl; z = pop.z[cell] * np.exp((rng.random(n) - .5) * lzs)
zr = np.exp(lzs) - 1; mg = np.linspace(4, 7, sm.shape[1]); zgc = np.exp(np.linspace(np.log(1e-3), np.log(ZMAX[sv]), sm.shape[2]))
obs = np.empty((n, 2)); cov = np.empty((n, 2, 2))
for i in range(n):
    f = lambda a: RGI((mg, np.log(zgc)), a[i], bounds_error=False, fill_value=None)([[x[i], np.log(z[i])]])[0]
    Sm = max(np.exp(f(np.log(sm))), .5 * dl); Sz = max(np.exp(f(np.log(sz))), .5 * zr * z[i]); R = float(np.clip(f(rho), -.99, .99))
    C = np.array([[Sm * Sm, R * Sm * Sz], [R * Sm * Sz, Sz * Sz]]); cov[i] = C; obs[i] = rng.multivariate_normal([x[i], z[i]], C)
M["obs"] = obs; M["cov"] = cov; M["x_true"] = np.stack([x, z], 1); np.savez(out, **M); print("wrote", out, n, "events; obs outside grid:", ((obs[:, 0] < 4) | (obs[:, 0] > 7) | (obs[:, 1] <= 0)).sum())
