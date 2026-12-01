"""Does the mock's t0 window (error-flow t0min..t0min+trange) vs the window of the likelihood's detection map P (full survey window) matter?
Same nuisance draws, same (lgM,z) grid, classifier P averaged over t0 ~ U(window).  Then the detected-population density p*P at the true Lambda under both."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/detectability/fisher")
from tde_pop_lib import *
from tde_classifier import TDEClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; sv = "LSST"; zmax = ZMAX[sv]; clf = TDEClassifier(sv); rng = np.random.default_rng(1)
nl, nz, Kd = 30, 40, 60; lg = np.linspace(4, 7, nl + 1); lgc = 0.5 * (lg[1:] + lg[:-1]); zl = np.linspace(np.log(1e-3), np.log(zmax), nz + 1); zc = np.exp(0.5 * (zl[1:] + zl[:-1]))
Gl, Gz = np.meshgrid(lgc, zc, indexing="ij"); n = Gl.size; rep = lambda v: np.repeat(v.reshape(-1), Kd)
base = dict(ra_rad=rng.uniform(0, 2 * np.pi, n * Kd), dec_rad=np.arcsin(rng.uniform(-1, 1, n * Kd)), eta=np.exp(rng.uniform(np.log(1e-3), np.log(0.1), n * Kd)), alpha=np.exp(rng.uniform(np.log(0.01), np.log(0.1), n * Kd)), beta=rng.uniform(1.001, 30, n * Kd),
            tvisc=np.exp(rng.uniform(0, np.log(30), n * Kd)), bb=rng.uniform(0, 2, n * Kd), rph0=np.exp(rng.uniform(np.log(1e-4), np.log(1e4), n * Kd)), lphoto=rng.uniform(0, 2, n * Kd)); u = rng.random(n * Kd)
ef = ErrorFlow(sv, "cpu"); wins = {"full survey window (likelihood's P map)": (61220., 64872.), "mock's t0 window (error-flow range)": (ef.t0min, ef.t0min + ef.trange)}; P = {}
for k, (a, b) in wins.items():
    ev = dict(base); ev.update(lgMBH=rep(Gl), z_gal=rep(Gz), t0_mjd_transient=a + (b - a) * u); P[k] = clf.prob(ev).reshape(nl, nz, Kd).mean(2); print(k, (a, b), "max P", P[k].max())
ks = list(P); Pa, Pb = P[ks[0]], P[ks[1]]
pop = TDEPopulation(sv, "cpu", refine=1); lam = lam_array(FIDUCIAL); lp = np.exp(pop.logp(lam).numpy()); Wm = pop.W
# detected density under each P (bilinear lookup of the small grid by nearest cell is enough here)
from scipy.interpolate import RegularGridInterpolator
f = lambda Pm: np.clip(RegularGridInterpolator((lgc, np.log(zc)), Pm, bounds_error=False, fill_value=None)(np.stack([pop.lgM, np.log(pop.z)], 1)), 0, 1)
da, db = lp * Wm * f(Pa), lp * Wm * f(Pb); print(f"alpha (detected fraction) full window {da.sum():.4f}  mock window {db.sum():.4f}  ratio {db.sum()/da.sum():.3f}")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); lgb = np.linspace(4, 7, 31); zb = np.linspace(1e-3, 0.8, 33)
for j, (nm, x, bins) in enumerate([("lgM", pop.lgM, lgb), ("z", pop.z, zb)]):
    ha, _ = np.histogram(x, bins, weights=da); hb, _ = np.histogram(x, bins, weights=db); ax[j].step(bins[:-1], ha / ha.sum(), where="post", label="P with full survey window (likelihood)", lw=2); ax[j].step(bins[:-1], hb / hb.sum(), where="post", label="P with mock's t0 window (data)", lw=2, ls="--"); ax[j].set(xlabel=nm, title=f"detected-population density in {nm} (normalised)"); ax[j].legend(fontsize=7)
im = ax[2].pcolormesh(zc, lgc, (Pb / np.maximum(Pa, 1e-9)), vmin=.5, vmax=1.5, cmap="coolwarm", shading="auto"); ax[2].set_xscale("log"); ax[2].set(xlabel="z", ylabel="lgM", title="P(mock window) / P(full window)"); plt.colorbar(im, ax=ax[2])
plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/t0_window_check.png", dpi=110)
