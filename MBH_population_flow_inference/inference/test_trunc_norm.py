"""T1: is Z_i(x) (probability that the noise lands inside the box) computed correctly?  quadrature vs Monte Carlo, interpolation vs direct, and Z maps for six events."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_noisecat_lgMz.npz", allow_pickle=True)
box = (4.0, 7.0, 1e-3, ZMAX["LSST"]); rng = np.random.default_rng(0); n = 400; ev = rng.choice(len(M["obs"]), n, replace=False); cov = torch.tensor(M["cov"][ev], dtype=torch.float32)
# (a) quadrature vs Monte Carlo at random source positions
src = np.stack([rng.uniform(4, 7, n), np.exp(rng.uniform(np.log(1e-3), np.log(ZMAX["LSST"]), n))], 1); Zq = np.zeros(n); Zm = np.zeros(n)
for i in range(n):
    Zq[i] = trunc_norm(cov[i:i + 1], src[i:i + 1, 0], src[i:i + 1, 1], box)[0, 0, 0].item()
    x = src[i] + rng.multivariate_normal([0, 0], M["cov"][ev[i]], 200000); Zm[i] = ((x[:, 0] > 4) & (x[:, 0] < 7) & (x[:, 1] > 1e-3) & (x[:, 1] < ZMAX["LSST"])).mean()
print(f"(a) quadrature vs Monte Carlo: max |dZ| = {np.abs(Zq - Zm).max():.4f}, rms = {np.sqrt(np.mean((Zq - Zm) ** 2)):.4f}  (MC error ~ {np.sqrt(0.25 / 2e5):.4f})")
# (b) coarse-grid interpolation vs direct quadrature at random fine-grid cells
pop_lg = np.linspace(4, 7, 241)[:-1] + 3 / 480; pop_z = np.exp(np.linspace(np.log(1e-3), np.log(ZMAX["LSST"]), 321)[:-1] + 0.5 * np.log(ZMAX["LSST"] / 1e-3) / 320)
mg = np.linspace(4, 7, 31); zgc = np.exp(np.linspace(np.log(1e-3), np.log(ZMAX["LSST"]), 25)); Zc = trunc_norm(cov, mg, zgc, box)
Il = torch.tensor(interp_matrix(mg, pop_lg), dtype=torch.float32); Iz = torch.tensor(interp_matrix(np.log(zgc), np.log(pop_z)), dtype=torch.float32)
Zf = torch.einsum("fi,nij,gj->nfg", Il, Zc, Iz).numpy(); il = rng.integers(0, len(pop_lg), n); iz = rng.integers(0, len(pop_z), n)
Zi = Zf[np.arange(n), il, iz]; Zd = np.array([trunc_norm(cov[i:i + 1], pop_lg[il[i]:il[i] + 1], pop_z[iz[i]:iz[i] + 1], box)[0, 0, 0].item() for i in range(n)])
print(f"(b) interpolation vs direct: max |dZ| = {np.abs(Zi - Zd).max():.4f}, rms = {np.sqrt(np.mean((Zi - Zd) ** 2)):.4f}; Z range over the grid: {Zf.min():.3f} .. {Zf.max():.3f}; median {np.median(Zf):.3f}")
fig, ax = plt.subplots(2, 3, figsize=(15, 9)); a = ax[0, 0]; a.plot(Zm, Zq, ".", ms=4); a.plot([0, 1], [0, 1], "k", lw=.8); a.set(xlabel="Z from Monte Carlo (200k draws)", ylabel="Z from quadrature", title="(a) quadrature is correct if points sit on the line")
a = ax[0, 1]; a.plot(Zd, Zi, ".", ms=4); a.plot([0, 1], [0, 1], "k", lw=.8); a.set(xlabel="Z direct (exact position)", ylabel="Z interpolated from coarse grid", title="(b) interpolation error")
a = ax[0, 2]; a.hist(Zf.reshape(-1)[::37], 60); a.set(xlabel="Z over all (event, grid cell) pairs", ylabel="count", title="how strong is the correction?  (Z=1: noise never leaves the box)", yscale="log")
ee = np.argsort(M["cov"][ev][:, 0, 0])[[5, n // 2, n - 6]]; ee = list(ee) + list(np.argsort(M["cov"][ev][:, 1, 1] / np.maximum(M["obs"][ev][:, 1], 1e-3) ** 2)[[n // 2, n - 6]])
for k, i in enumerate(ee[:3]):
    A = ax[1, k]; im = A.pcolormesh(pop_z, pop_lg, Zf[i], vmin=0, vmax=1, cmap="viridis", shading="auto"); A.set_xscale("log"); A.plot(M["obs"][ev[i], 1], M["obs"][ev[i], 0], "r*", ms=12)
    A.set(xlabel="source z", ylabel="source lgM", title=f"Z map, event with sigma_lgM={np.sqrt(M['cov'][ev[i], 0, 0]):.2f}, sigma_z={np.sqrt(M['cov'][ev[i], 1, 1]):.2f}\n(red star = its observed value)"); plt.colorbar(im, ax=A, label="Z")
plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/trunc_T1_Z_checks.png", dpi=110)
