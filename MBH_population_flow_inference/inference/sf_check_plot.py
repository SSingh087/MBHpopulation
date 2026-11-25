"""merge sf_check chunks and plot the mock-applied detection prob vs the table P used in the likelihood"""
import sys, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sv, out = sys.argv[1:3]; Z = [np.load(f) for f in sorted(glob.glob(f"/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference/simulations/sf_check/{sv}_*.npz"))]
sp, sP, n = (sum(z[k] for z in Z) for k in ("sp", "sP", "n")); bl, bz = Z[0]["bl"], Z[0]["bz"]; pm = sp / np.maximum(n, 1); Pm = sP / np.maximum(n, 1); se = np.sqrt(np.maximum(pm * (1 - pm), 1e-12) / np.maximum(n, 1))
fig, ax = plt.subplots(1, 4, figsize=(22, 5)); ext = [np.exp(bz[0]), np.exp(bz[-1]), bl[0], bl[-1]]; X, Y = np.meshgrid(np.exp(bz), bl)
for a_, v, t in ((ax[0], pm, "mock-applied  <p>"), (ax[1], Pm, "table P (likelihood)")):
    m = a_.pcolormesh(X, Y, v, vmin=0, vmax=max(pm.max(), Pm.max()), cmap="viridis"); a_.set_xscale("log"); a_.set_title(t); plt.colorbar(m, ax=a_)
d = (pm - Pm); m = ax[2].pcolormesh(X, Y, d, cmap="RdBu_r", vmin=-.1, vmax=.1); ax[2].set_xscale("log"); ax[2].set_title("<p> - P_table (abs)"); plt.colorbar(m, ax=ax[2])
pull = d / np.maximum(se, 1e-4); m = ax[3].pcolormesh(X, Y, np.where(n > 0, pull, np.nan), cmap="RdBu_r", vmin=-5, vmax=5); ax[3].set_xscale("log"); ax[3].set_title("pull (binomial se)"); plt.colorbar(m, ax=ax[3])
for a_ in ax: a_.set_xlabel("z"); a_.set_ylabel("lgM")
fig.suptitle(f"{sv}: overall <p>/<P_table> = {sp.sum()/sP.sum():.3f}; detected-weighted ratio sum(p^2)... (cells with <p>>0.02: median ratio {np.median(pm[pm>.02]/Pm[pm>.02]):.3f})"); plt.tight_layout(); plt.savefig(out, dpi=110)
w = pm > .02; print(sv, "total ratio", sp.sum() / sP.sum(), " weighted-by-P ratio", (sp[w].sum() / sP[w].sum()), " rms pull (<p>>0.02)", np.sqrt(np.mean(pull[w] ** 2)))
