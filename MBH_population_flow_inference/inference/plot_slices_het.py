import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; names = ["A", "B", "scatter", "logM0", "delta", "theta"]
fig, ax = plt.subplots(1, 6, figsize=(22, 4))
for k, nm in enumerate(names):
    a = np.load(f"{D}/slices/cov_t0_{nm}.npz"); b = np.load(f"{D}/slices/het_tde_LSST_hetmean_{nm}.npz")
    ax[k].plot(a["x"], a["d"], "o-", color="C3", ms=4, label="fixed kernel per event (old)"); ax[k].plot(b["x"], b["d"], "o-", color="C2", ms=4, lw=2, label="position-dependent kernel (new)")
    ax[k].axvline(a["truth"], c="k", ls="--"); ax[k].axhline(0, c="gray", lw=.6); ax[k].set_xlabel(nm); ax[k].set_ylim(-120, 120)
    if nm == "delta": ax[k].set_xscale("log")
ax[0].legend(fontsize=7); ax[0].set_ylabel("ln L - ln L(truth)")
plt.suptitle("LSST sigmaHV mock: ln L along each parameter (dashed = truth). New kernel peaks near the truth; the old one runs away.", y=1.03); plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/slices_het_vs_fixed.png", dpi=110, bbox_inches="tight")
fig, ax = plt.subplots(figsize=(6.2, 4.2)); a = np.load(f"{D}/slices/cov_t0_B.npz"); b = np.load(f"{D}/slices/het_tde_LSST_hetmean_B.npz")
ax.plot(a["x"], a["d"], "o-", color="C3", label="fixed kernel (old)"); ax.plot(b["x"], b["d"], "o-", color="C2", lw=2, label="position-dependent kernel (new)"); ax.axvline(4.55, c="k", ls="--"); ax.axhline(0, c="gray", lw=.6)
ax.set(xlabel="B", ylabel="ln L - ln L(true B)", title="B: the likelihood now peaks at the true value"); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/slices_het_B.png", dpi=120)
