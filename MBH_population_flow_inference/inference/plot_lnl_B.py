import re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; txt = open(f"{D}/logs/lnl_redraw/lgMz.out").read()
m = re.search(r"^B\s+truth ([\d.]+)\s+slice lnL-lnL\(truth\): (.*)$", txt, re.M); xy = np.array([[float(a) for a in s.split(":")] for s in m.group(2).split()]); tr = float(m.group(1))
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(xy[:, 0], xy[:, 1], "o-", lw=2); ax.axvline(tr, c="k", ls="--"); ax.axhline(0, c="gray", lw=.6)
ax.annotate("true B", (tr, -70), ha="center"); ax.annotate("likelihood prefers\nlow B (by +100)", (3.35, 85), fontsize=9)
ax.set(xlabel="B", ylabel="ln L  -  ln L(true B)", title="LSST mock, other parameters at truth"); plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/lnL_B_simple.png", dpi=120)
