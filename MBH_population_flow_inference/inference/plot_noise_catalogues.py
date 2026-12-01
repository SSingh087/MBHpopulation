"""2-D plots of how the mock noise depends on the redraw choice: (noise_lgM, noise_z) scatter, observed-vs-true, and C1 pull histograms.
python plot_noise_catalogues.py out.png label1=mock1.npz label2=mock2.npz ..."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1]; items = [s.split("=") for s in sys.argv[2:]]; n = len(items)
fig, ax = plt.subplots(3, n, figsize=(4.6 * n, 12))
for j, (lab, f) in enumerate(items):
    M = np.load(f, allow_pickle=True); h, m, C1 = M["hat7"], M["mu7"], M["C1_7"]; d = h - m; s = np.sqrt(np.einsum("nii->ni", C1))
    ax[0, j].scatter(d[:, 1] / s[:, 1], d[:, 0] / s[:, 0], s=2, alpha=.4); ax[0, j].set(xlim=(-5, 5), ylim=(-5, 5), xlabel="noise lgM / sigma_C1", ylabel="noise z / sigma_C1", title=f"{lab}  n={len(h)}")
    t = np.linspace(0, 2 * np.pi, 200); ax[0, j].plot(1.645 * np.cos(t), 1.645 * np.sin(t), "r", lw=1)
    ax[1, j].scatter(m[:, 1] + 6, h[:, 1] + 6, s=2, alpha=.4); ax[1, j].plot([4, 7], [4, 7], "k", lw=.8); ax[1, j].axhline(4, c="r", lw=.6); ax[1, j].axhline(7, c="r", lw=.6); ax[1, j].set(xlabel="true lgM", ylabel="observed lgM", ylim=(2, 9))
    b = np.linspace(-5, 5, 51)
    for k, nm in ((1, "lgM"), (0, "z")):
        w = d[:, k] / s[:, k]; ax[2, j].hist(w, b, histtype="step", lw=2, density=True, label=f"{nm}: std {w.std():.2f}")
    x = np.linspace(-5, 5, 200); ax[2, j].plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), "k:", label="N(0,1)"); ax[2, j].legend(fontsize=8); ax[2, j].set(xlabel="pull wrt C1")
    print(lab, "pull std lgM %.2f z %.2f" % ((d[:, 1] / s[:, 1]).std(), (d[:, 0] / s[:, 0]).std()))
plt.tight_layout(); plt.savefig(out, dpi=110)
