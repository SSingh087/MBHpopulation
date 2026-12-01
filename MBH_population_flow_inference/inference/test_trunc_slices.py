"""T2: ln L slices through the true Lambda with and without the truncation correction, on the z/lgM-redraw mock."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_noisecat_lgMz.npz", allow_pickle=True); tr = M["lam_true"].astype(float)
KEY = sys.argv[1] if len(sys.argv) > 1 else "cov"; SFX = "" if KEY == "cov" else "_" + KEY
names = ["A", "B", "scatter", "logM0", "delta", "theta"]; xs = {}; res = {}
for k, nm in enumerate(names):
    lo, hi = PRIOR_BOX[nm]; xs[nm] = np.exp(np.linspace(np.log(lo), np.log(hi), 11)) if nm == "delta" else np.linspace(lo, hi, 11)
for tag, box in [("without correction", None), ("with truncation correction", (4.0, 7.0, 1e-3, ZMAX["LSST"]))]:
    L = TDELikelihood(TDEPopulation("LSST", "cpu", refine=2), M["obs"], M[KEY], box=box); base = L.loglike_batch(tr[None])[0]; res[tag] = {}
    for k, nm in enumerate(names):
        ls = np.tile(tr, (11, 1)); ls[:, k] = xs[nm]; res[tag][nm] = L.loglike_batch(ls) - base; print(tag, nm, " ".join(f"{x:.3g}:{y:+.0f}" for x, y in zip(xs[nm], res[tag][nm])), flush=True)
    del L
fig, ax = plt.subplots(1, 6, figsize=(21, 3.8))
for k, nm in enumerate(names):
    for (tag, col) in [("without correction", "C3"), ("with truncation correction", "C2")]: ax[k].plot(xs[nm], res[tag][nm], "o-", color=col, label=tag, ms=4)
    ax[k].axvline(tr[k], c="k", ls="--"); ax[k].axhline(0, c="gray", lw=.6); ax[k].set_xlabel(nm); ax[k].set_ylim(-120, 120)
    if nm == "delta": ax[k].set_xscale("log")
ax[0].legend(fontsize=7); ax[0].set_ylabel("ln L - ln L(truth)"); plt.suptitle(f"T2 [{KEY} quoted]: does the maximum sit at the truth (dashed)?", y=1.02); plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/trunc_T2_slices{SFX}.png", dpi=110, bbox_inches="tight")
