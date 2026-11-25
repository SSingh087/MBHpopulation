import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference/simulations/inference_mocks/"; out = sys.argv[1]
S = [("data (truth Lambda, seed 1)", "tde_LSST_noisecat_lgMz.npz", "k"), ("model at true Lambda (seed 2)", "tde_LSST_pp_true.npz", "C0"), ("model at best-fit Lambda (B=3.3, theta=0.35...)", "tde_LSST_pp_best.npz", "C3")]
fig, ax = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw=dict(height_ratios=[3, 1.3]))
for j, (nm, idx, lab, bins) in enumerate([("observed lgM", 0, "lgM", np.linspace(4, 7, 31)), ("observed z", 1, "z", np.linspace(1e-3, 0.8, 33))]):
    H = {}
    for l, f, c in S:
        o = np.load(D + f, allow_pickle=True)["obs"][:, idx]; h, e = np.histogram(o, bins); H[l] = h / h.sum(); ax[0, j].step(e[:-1], h / h.sum(), where="post", color=c, lw=2, label=l)
    ax[0, j].set(title=nm + " (normalised histograms; events inside the box)"); ax[0, j].legend(fontsize=7)
    d = H[S[0][0]]
    for l, f, c in S[1:]: ax[1, j].step(e[:-1], H[l] - d, where="post", color=c, lw=1.5)
    ax[1, j].axhline(0, c="gray", lw=.6); ax[1, j].set(xlabel=lab, ylabel="model - data")
plt.tight_layout(); plt.savefig(out, dpi=115)
