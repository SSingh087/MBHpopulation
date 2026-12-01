"""how does the error-flow covariance depend on the TRUE source position x=(lgM,z)?  six events, context (extrinsics exact, nuisance at the observed values) fixed, x scanned over a grid.
Compares with the fixed kernel the likelihood uses now (the value at the observed position)."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_het_lgMz.npz", allow_pickle=True)
keys = list(M["ctx_keys"]); ctx = M["ctx"]; hat = M["hat7"]; obs = M["obs"]; C2 = M["cov"]; ef = ErrorFlow("LSST", "cpu"); zmax = ZMAX["LSST"]
mg = np.linspace(4, 7, 21); zg = np.exp(np.linspace(np.log(1e-3), np.log(zmax), 21)); G = np.stack(np.meshgrid(mg, zg, indexing="ij"), -1).reshape(-1, 2)
q = np.argsort(np.sqrt(C2[:, 1, 1]) / np.maximum(obs[:, 1], 1e-3)); ev = q[(np.linspace(0.05, 0.95, 6) * (len(q) - 1)).astype(int)]
lo = dict(eta=(1e-3, 1e-1), tvisc=(1., 30.), bb=(0., 2.), rph0=(1e-4, 1e4), lphoto=(0., 2.)); nuis = dict(eta=10 ** hat[:, 2], tvisc=10 ** hat[:, 3], bb=hat[:, 4], rph0=10 ** hat[:, 5], lphoto=hat[:, 6])
fig, ax = plt.subplots(2, 6, figsize=(24, 8)); t0 = time.time(); nsamp = 0
for c, i in enumerate(ev):
    n = len(G); d = dict(lgM=G[:, 0], z=G[:, 1])
    for k in keys:
        if k in nuis: d[k] = np.full(n, np.clip(nuis[k][i], *lo[k]))
        else: d[k] = np.full(n, ctx[i, keys.index(k)])
    C = ef.mean_cov(d, K=16); nsamp += 16 * n
    sl = np.sqrt(C[:, 1, 1]).reshape(21, 21); sz = np.sqrt(C[:, 0, 0]).reshape(21, 21)     # C is in (z, lgM, ...) order
    for r, (S, nm, s_obs) in enumerate([(sl, "sigma_lgM", np.sqrt(C2[i, 0, 0])), (sz, "sigma_z", np.sqrt(C2[i, 1, 1]))]):
        A = ax[r, c]; im = A.pcolormesh(zg, mg, np.log10(S), shading="auto", cmap="magma"); A.set_xscale("log"); A.plot(obs[i, 1], obs[i, 0], "c*", ms=14, mec="k"); plt.colorbar(im, ax=A, label=f"log10 {nm}")
        A.set(xlabel="source z", ylabel="source lgM", title=f"event {i}: {nm} (quoted at obs: {s_obs:.3g})")
print(f"{nsamp} flow samples in {time.time()-t0:.1f}s = {nsamp/(time.time()-t0):.0f} samples/s (CPU)")
plt.suptitle("error-flow sigma as a function of the TRUE position (star = observed position, where the current kernel takes its width)", y=1.0); plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/cov_maps.png", dpi=100, bbox_inches="tight")
