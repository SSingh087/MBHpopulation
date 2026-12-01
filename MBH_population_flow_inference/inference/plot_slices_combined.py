import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; names = ["A", "B", "scatter", "logM0", "delta", "theta"]
cfg = [("cov", 0, "C2 quoted, no truncation corr.", "C3", "-"), ("cov", 1, "C2 quoted, truncation corr.", "C1", "-"), ("cov_true", 0, "C1 (true) quoted, no truncation corr.", "C0", "--"), ("cov_true", 1, "C1 (true) quoted, truncation corr.", "C2", "--")]
fig, ax = plt.subplots(1, 6, figsize=(22, 4))
for key, t, lab, col, ls in cfg:
    for k, nm in enumerate(names):
        try: z = np.load(f"{D}/slices/{key}_t{t}_{nm}.npz")
        except Exception: continue
        ax[k].plot(z["x"], z["d"], "o" + ls, color=col, label=lab if k == 0 else None, ms=3); ax[k].axvline(z["truth"], c="k", ls=":", lw=1)
for k, nm in enumerate(names):
    ax[k].axhline(0, c="gray", lw=.6); ax[k].set_xlabel(nm); ax[k].set_ylim(-120, 120)
    if nm == "delta": ax[k].set_xscale("log")
ax[0].legend(fontsize=6.5); ax[0].set_ylabel("ln L - ln L(truth)"); plt.suptitle("LSST sigmaHV mock: does the maximum sit at the truth (dotted)?  solid = quoted C2, dashed = oracle C1", y=1.03); plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/slices_combined.png", dpi=110, bbox_inches="tight")
