"""plot_det_density.py -- is the detected-event density of the mock process (flow sample x classifier p) the likelihood's model w = p_flow(x|Lambda) x P_table(x) x W?  Also overlays the true (lgM, z) of the no-redraw mocks.  Shape comparison (each normalised to unit total)."""
import glob, sys
from tde_pop_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Z = [np.load(f) for f in sorted(glob.glob(f"{DATA}/det_density/chunk_*.npz"))]; Hn, Hp, Hp2 = (sum(z[k] for z in Z) for k in ("Hn", "Hp", "Hp2")); Nt = sum(int(z["n_total"]) for z in Z); bl, bz = Z[0]["bl"], Z[0]["bz"]
pop = TDEPopulation("LSST", "cpu"); lam = lam_array(FIDUCIAL); dens = (torch.exp(pop.logp(lam)) * torch.tensor(pop.W, dtype=torch.float64)).numpy(); det = pop.weights(lam).numpy()
il = (np.digitize(pop.lgM, bl) - 1).clip(0, 29); iz = (np.digitize(np.log(pop.z), bz) - 1).clip(0, 39)
def binm(v): H = np.zeros((30, 40)); np.add.at(H, (il, iz), v); return H
Mn, Mp = binm(dens), binm(det)       # model: mass per bin, detected weight per bin
print(f"{len(Z)} chunks, {Nt:.3g} flow draws; in-range fraction sampled {Hn.sum()/Nt:.4f} vs model mass {dens.sum():.4f}; detected mean p {Hp.sum()/Hn.sum():.4f}; model alpha/mass {det.sum()/dens.sum():.4f}")
sh = lambda H: H / H.sum()
# per-bin shape ratio sample/model with Poisson-like error from sum p^2
m = Mp > 1e-3 * Mp.max(); r = sh(Hp)[m] / sh(Mp)[m]; err = np.sqrt(Hp2[m]) / Hp.sum() / sh(Mp)[m]
print(f"detected shape ratio (sample/model): median {np.median(r):.3f}, 10-90% {np.percentile(r,10):.3f}-{np.percentile(r,90):.3f}; rms pull {np.sqrt(np.mean(((r-1)/err)**2)):.2f}")
r2 = sh(Hn)[Mn > 1e-4 * Mn.max()] / sh(Mn)[Mn > 1e-4 * Mn.max()]; print(f"flow-sample vs flow-density mass shape ratio: median {np.median(r2):.3f}, 10-90% {np.percentile(r2,10):.3f}-{np.percentile(r2,90):.3f}")
T = np.concatenate([np.load(f, allow_pickle=True)["truth"] for f in sorted(glob.glob(f"{DATA}/simulations/inference_mocks/tde_LSST_nored_s?.npz"))]); print("mock true sources pooled:", len(T))
fig, ax = plt.subplots(2, 3, figsize=(17, 9)); xl = 0.5 * (bl[1:] + bl[:-1]); xz = 0.5 * (bz[1:] + bz[:-1])
for k, (nm, ax1) in enumerate((("lgM", 0), ("ln z", 1))):
    a = ax[0, k]; s = lambda H: H.sum(1 - ax1) / H.sum(); x = (xl, xz)[ax1]
    a.plot(x, s(Mp), "k-", label="model: p_flow x P_table"); a.plot(x, s(Hp), "r--", label="mock process: flow sample x classifier p")
    th = np.histogram(T[:, 0] if ax1 == 0 else np.log(T[:, 1]), bins=(bl, bz)[ax1])[0]; a.step((bl, bz)[ax1][:-1], th / th.sum(), where="post", c="C0", label="no-redraw mock true sources (3 seeds)"); a.set_xlabel(nm); a.legend(fontsize=7); a.set_title(f"detected-event marginal in {nm}")
    b = ax[1, k]; ratio = s(Hp) / np.maximum(s(Mp), 1e-30); b.plot(x, ratio, "r-", label="mock process / model"); b.plot(x, (th / th.sum()) / np.maximum(s(Mp), 1e-30), "C0.", label="mock true / model"); b.axhline(1, c="k", ls=":"); b.set_ylim(0.5, 1.5); b.set_xlabel(nm); b.legend(fontsize=7); b.set_title("ratio to model (flat at 1 = consistent)")
R = np.where(m, sh(Hp) / np.maximum(sh(Mp), 1e-30), np.nan); im = ax[0, 2].imshow(R.T, origin="lower", aspect="auto", extent=[4, 7, bz[0], bz[-1]], vmin=.7, vmax=1.3, cmap="RdBu_r"); ax[0, 2].set_xlabel("lgM"); ax[0, 2].set_ylabel("ln z"); ax[0, 2].set_title("2D shape ratio: mock process / model"); plt.colorbar(im, ax=ax[0, 2])
ax[1, 2].axis("off"); plt.tight_layout(); import os; os.makedirs(f"{DATA}/plots/det_density", exist_ok=True); plt.savefig(f"{DATA}/plots/det_density/det_density.png", dpi=120)
