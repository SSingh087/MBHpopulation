"""diagnostic: event-specific Pdet(x|nuisances) vs the nuisance-averaged P(x) -- the quantity the old likelihood ignores.  CPU."""
import glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tde_pop_lib import *
O = f"{DATA}/plots/tde_bias"; Mh = np.load(f"{DATA}/simulations/inference_mocks/tde_LSST_hetmean.npz", allow_pickle=True); X = Mh["truth"]
T = [np.load(f) for f in sorted(glob.glob(f"{DATA}/pdtab/tde_LSST_hetmean_*.npz"))]; pt = np.concatenate([t["pd_true"] for t in T]); po = np.concatenate([t["pd_obs"] for t in T]); n = len(pt)
from scipy.interpolate import RegularGridInterpolator as RGI
g = np.load(f"{DATA}/simulations/sf/tde_grid_LSST.npz"); fP = RGI((g["lgc"], np.log(g["zc"])), g["Psoft"], bounds_error=False, fill_value=None)
mg = np.linspace(4, 7, 13); lz = np.linspace(np.log(1e-3), np.log(ZMAX["LSST"]), 61); Pg = np.clip(fP(np.stack(np.meshgrid(mg, lz, indexing="ij"), -1).reshape(-1, 2)).reshape(13, 61), 0, 1)
at = lambda tab: np.array([RGI((mg, lz), tab[i], bounds_error=False, fill_value=None)([[X[i, 0], np.log(X[i, 1])]])[0] for i in range(n)])
Pt, Po = at(pt), at(po); Pm = np.array([RGI((mg, lz), Pg, bounds_error=False, fill_value=None)([[X[i, 0], np.log(X[i, 1])]])[0] for i in range(n)])
fig, ax = plt.subplots(2, 3, figsize=(20, 11)); lg = np.log10
ax[0, 0].scatter(X[:, 1], Pt / np.maximum(Pm, 1e-4), s=3, alpha=.4); ax[0, 0].set_xscale("log"); ax[0, 0].set_yscale("log"); ax[0, 0].axhline(1, c="k"); ax[0, 0].set_xlabel("true z of the detected event"); ax[0, 0].set_ylabel("Pdet(x_true | own nuisances) / P(x_true)"); ax[0, 0].set_title("how much more detectable is each DETECTED event than the average source at its position?")
ax[0, 1].hist(lg(np.maximum(Pt / np.maximum(Pm, 1e-4), 1e-3)), 80); ax[0, 1].set_xlabel("log10 Pdet/P at the true source"); ax[0, 1].set_title(f"median ratio {np.median(Pt/np.maximum(Pm,1e-4)):.2f};  mean {np.mean(Pt/np.maximum(Pm,1e-4)):.2f}")
ax[0, 2].scatter(Pt, Po, s=3, alpha=.4); ax[0, 2].plot([0, 1], [0, 1], "k--"); ax[0, 2].set_xlabel("Pdet with TRUE nuisances"); ax[0, 2].set_ylabel("Pdet with OBSERVED nuisances (alpha,beta marginalised)"); ax[0, 2].set_title("real-data version vs mock-truth version")
rng = np.random.default_rng(0); ev = rng.choice(n, 6, replace=False); zz = np.exp(lz)
for k, i in enumerate(ev):
    a = ax[1, k // 2]; j = np.argmin(abs(mg - X[i, 0])); a.plot(zz, pt[i, j], c=f"C{k}", label=f"event {i}: Pdet(true nuis.), lgM={X[i,0]:.1f}"); a.plot(zz, po[i, j], c=f"C{k}", ls=":"); a.axvline(X[i, 1], c=f"C{k}", lw=.6)
for k in range(3): ax[1, k].plot(zz, Pg[np.argmin(abs(mg - 5.5))], "k", lw=2.5, label="P(x) nuisance-averaged (lgM=5.5)"); ax[1, k].set_xscale("log"); ax[1, k].set_xlabel("z"); ax[1, k].set_ylabel("detection probability"); ax[1, k].legend(fontsize=7); ax[1, k].set_title("event-specific detection curves vs the average one (dotted = observed nuisances; vertical = event's z)")
plt.tight_layout(); plt.savefig(f"{O}/pdet_vs_P.png", dpi=100); print("median ratio", np.median(Pt / np.maximum(Pm, 1e-4)), "n", n)
