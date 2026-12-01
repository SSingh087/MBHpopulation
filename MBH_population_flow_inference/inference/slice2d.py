"""slice2d.py MOCKSRC PDET OUT -- 2-D lnL maps over (B,logM0), (B,A), (A,logM0), other four parameters at truth.  MOCKSRC = hetmean | sc (obs from noise_var/sc.npz, hetmean sources' tables).  PDET = none|true|obs.  CPU."""
import sys, glob
from tde_pop_lib import *
src, pdm, out = sys.argv[1:4]; Mh = np.load(f"{DATA}/simulations/inference_mocks/tde_LSST_hetmean.npz", allow_pickle=True); lam = Mh["lam_true"]
obs = Mh["obs"] if src == "hetmean" else np.load(f"{DATA}/simulations/noise_var/sc.npz")["obs"]
Z = [np.load(f) for f in sorted(glob.glob(f"{DATA}/covtab/tde_LSST_hetmean_*.npz"))]; tab = tuple(np.concatenate([z[k] for z in Z]) for k in ("sm", "sz", "rho"))
pd = None if pdm == "none" else np.concatenate([np.load(f)["pd_" + pdm] for f in sorted(glob.glob(f"{DATA}/pdtab/tde_LSST_hetmean_*.npz"))])
pop = TDEPopulation("LSST", "cpu"); L = TDELikelihood(pop, obs, Mh["cov"], covtab=tab, pdet=pd)
lo = {k: PRIOR_BOX[k] for k in LAMBDA_NAMES}; idx = {k: i for i, k in enumerate(LAMBDA_NAMES)}; res = {}
for a, b in (("B", "logM0"), ("B", "A"), ("A", "logM0")):
    ga = np.linspace(*lo[a], 21); gb = np.linspace(*lo[b], 21); lams = []
    for u in ga:
        for v in gb: l = lam.copy().astype(float); l[idx[a]] = u; l[idx[b]] = v; lams.append(l)
    ll = L.loglike_batch(np.array(lams), block=4).reshape(21, 21); res[f"{a}_{b}"] = ll; res[f"g_{a}_{b}"] = np.stack([ga, gb]); print(a, b, "max at", ga[np.unravel_index(ll.argmax(), ll.shape)[0]], gb[np.unravel_index(ll.argmax(), ll.shape)[1]], flush=True)
np.savez(out, lam=lam, **res)
