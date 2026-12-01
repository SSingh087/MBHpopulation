"""bar/dot summary of lnL(truth)-lnL(biased point) per mock variant x likelihood variant"""
import glob, re, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tde_pop_lib import DATA
R = {}
for f in glob.glob(f"{DATA}/simulations/noise_var/*.npz"):
    b = os.path.basename(f)[:-4]; z = np.load(f, allow_pickle=True); v = float(z["t"] - z["b"])
    m = re.match(r"(sc_trunc|sc|hm_table_tr|hm_table|hm_exact_tr|hm_exact)(?:_s(\d+)_(r\d|pd\w+))?$", b)
    if not m: continue
    mode, seed, tag = m.group(1), m.group(2), m.group(3); lik = "old P(x)" if (tag is None or tag.startswith("r")) else {"pdpdtrue": "Pdet(true nuis.)", "pdpdobs": "Pdet(obs. nuis.)"}[tag]
    if tag in ("r1", "r3"): continue
    R.setdefault((mode, lik), []).append(v)
modes = ["sc", "sc_trunc", "hm_table", "hm_exact", "hm_table_tr", "hm_exact_tr"]; liks = ["old P(x)", "Pdet(true nuis.)", "Pdet(obs. nuis.)"]; fig, ax = plt.subplots(figsize=(13, 6)); w = .26
for j, l in enumerate(liks):
    for i, m in enumerate(modes):
        v = R.get((m, l), []); ax.scatter(np.full(len(v), i + (j - 1) * w), v, c=f"C{j}", s=40, zorder=3, label=l if i == 0 else None)
        if v: ax.hlines(np.mean(v), i + (j - 1) * w - .1, i + (j - 1) * w + .1, colors=f"C{j}")
ax.axhline(0, c="k"); ax.set_xticks(range(len(modes))); ax.set_xticklabels(modes); ax.set_ylabel("lnL(truth) - lnL(biased point)   (positive = likelihood prefers truth)"); ax.legend(); ax.set_title("LSST sigmaHV: which likelihood prefers the truth on which mock (dots = noise seeds)")
plt.tight_layout(); plt.savefig(f"{DATA}/plots/tde_bias/nv_matrix.png", dpi=110)
for k in sorted(R): print(k, np.round(R[k], 2))
