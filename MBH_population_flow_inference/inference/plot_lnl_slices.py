import re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; names = ["A", "B", "scatter", "logM0", "delta", "theta"]
runs = [("none", "no redraw (clipped C2)", "C3"), ("all", "redraw, all 7 params", "C0"), ("lgMz", "redraw, z & lgM only", "C1")]
fig, ax = plt.subplots(1, 6, figsize=(21, 3.6))
for v, lab, col in runs:
    txt = open(f"{D}/logs/lnl_redraw/{v}.out").read()
    for k, nm in enumerate(names):
        m = re.search(rf"^{nm}\s+truth ([\d.]+)\s+slice lnL-lnL\(truth\): (.*)$", txt, re.M); xy = np.array([[float(a) for a in s.split(":")] for s in m.group(2).split()])
        ax[k].plot(xy[:, 0], xy[:, 1], "o-", color=col, label=lab, ms=4); ax[k].axvline(float(m.group(1)), c="k", ls="--", lw=1)
for k, nm in enumerate(names):
    ax[k].axhline(0, c="gray", lw=.6); ax[k].set_xlabel(nm); ax[k].set_ylim(-110, 110)
    if nm == "delta": ax[k].set_xscale("log")
ax[0].set_ylabel("ln L - ln L(truth)"); ax[0].legend(fontsize=7)
plt.suptitle("LSST sigmaHV mocks: ln L slices through the true Lambda (dashed = truth; a consistent likelihood peaks at the dashed line)", y=1.02); plt.tight_layout()
plt.savefig(f"{D}/plots/tde_bias/lnL_slices_redraw.png", dpi=120, bbox_inches="tight")
