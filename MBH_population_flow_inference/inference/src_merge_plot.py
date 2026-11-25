"""merge src_test chunks, compare with the grid integrals, plot"""
import glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tde_pop_lib import *
O = f"{DATA}/plots/tde_bias"; Sd = f"{DATA}/simulations/src_test"
Mh = np.load(f"{DATA}/simulations/inference_mocks/tde_LSST_hetmean.npz", allow_pickle=True); lam = Mh["lam_true"]; pop = TDEPopulation("LSST", "cpu"); ZM = ZMAX["LSST"]
bl = np.linspace(4, 7, 31); bz = np.linspace(np.log(1e-3), np.log(ZM), 41)
dens = (torch.exp(pop.logp(lam)).double() * torch.tensor(pop.W)).numpy(); P = pop.P
il = np.digitize(pop.lgM, bl) - 1; iz = np.digitize(np.log(pop.z), bz) - 1
def agg(v): Hh = np.zeros((30, 40)); np.add.at(Hh, (il.clip(0, 29), iz.clip(0, 39)), v); return Hh
En, Ep = agg(dens), agg(dens * P); F = [np.load(f) for f in sorted(glob.glob(f"{Sd}/flow_*.npz"))]; Sm = [np.load(f) for f in sorted(glob.glob(f"{Sd}/sim_*.npz"))]
N = sum(float(f["N"]) for f in F); Hn = sum(f["Hn"] for f in F) / N; Hp = sum(f["Hp"] for f in F) / N
print(f"flow draws {N:.3g}: in-range fraction sampled {np.mean([f['frac_in'] for f in F]):.4f}  vs grid mass {En.sum():.4f}")
print(f"   sampled out-of-range fractions: z<=1e-3 {np.mean([f['frac_z_lo'] for f in F]):.4f}  z>=zmax {np.mean([f['frac_z_hi'] for f in F]):.4f}  lgM<=4 {np.mean([f['frac_lg_lo'] for f in F]):.4f}  lgM>=7 {np.mean([f['frac_lg_hi'] for f in F]):.4f}")
print(f"   detected: sum <p> from mock process {Hp.sum():.5f}  vs grid alpha*mass sum(p P W) {Ep.sum():.5f}  ratio {Hp.sum()/Ep.sum():.4f}")
fig, ax = plt.subplots(2, 4, figsize=(24, 10)); X, Y = np.meshgrid(np.exp(bz), bl)
def rmap(a, num, den, t, N_eff, lo=.7, hi=1.3):
    r = np.where(den > 1e-6 * den.max(), num / np.maximum(den, 1e-300), np.nan); m = a.pcolormesh(X, Y, r, cmap="RdBu_r", vmin=lo, vmax=hi); a.set_xscale("log"); a.set_title(t); a.set_xlabel("z"); a.set_ylabel("lgM"); plt.colorbar(m, ax=a)
rmap(ax[0, 0], Hn, En, "flow SAMPLES / grid density integral (1 = sampler matches log_prob)", N); rmap(ax[0, 1], Hp, Ep, "mock-detection (sum p) / grid density x P (1 = selection consistent)", N)
for k, (a, num, den, t) in enumerate(((ax[0, 2], Hn, En, "z marginal: samples/grid"), (ax[0, 3], Hp, Ep, "z marginal: detected/grid"))): a.plot(np.exp(0.5 * (bz[1:] + bz[:-1])), num.sum(0) / np.maximum(den.sum(0), 1e-300), "o-", label="samples/grid"); a.axhline(1, c="k"); a.set_xscale("log"); a.set_ylim(.6, 1.4); a.set_title(t); a.set_xlabel("z")
if Sm:
    Hs = sum(s["Hn"] for s in Sm); Hs = Hs / Hs.sum(); Eg = En / En.sum(); print(f"simulator: {len(Sm)} universes, in-range fraction {np.mean([s['frac_in'] for s in Sm]):.4f} (flow in-range mass {En.sum():.4f})")
    rmap(ax[1, 0], Hs, Eg, "SIMULATOR (normalised) / flow density (normalised) -- flow fidelity", 0, .5, 1.5)
    ax[1, 1].plot(0.5 * (bl[1:] + bl[:-1]), Hs.sum(1) / Eg.sum(1), "o-"); ax[1, 1].axhline(1, c="k"); ax[1, 1].set_title("lgM marginal: simulator/flow"); ax[1, 1].set_xlabel("lgM"); ax[1, 1].set_ylim(.5, 1.5)
    ax[1, 2].plot(np.exp(0.5 * (bz[1:] + bz[:-1])), Hs.sum(0) / Eg.sum(0), "o-"); ax[1, 2].axhline(1, c="k"); ax[1, 2].set_xscale("log"); ax[1, 2].set_title("z marginal: simulator/flow"); ax[1, 2].set_xlabel("z"); ax[1, 2].set_ylim(.5, 1.5)
ax[1, 3].plot(0.5 * (bl[1:] + bl[:-1]), Hn.sum(1) / En.sum(1), "o-", label="samples/grid"); ax[1, 3].plot(0.5 * (bl[1:] + bl[:-1]), Hp.sum(1) / Ep.sum(1), "s-", label="detected/grid"); ax[1, 3].axhline(1, c="k"); ax[1, 3].legend(); ax[1, 3].set_title("lgM marginals"); ax[1, 3].set_ylim(.6, 1.4); ax[1, 3].set_xlabel("lgM")
plt.tight_layout(); plt.savefig(f"{O}/source_tests.png", dpi=100)
