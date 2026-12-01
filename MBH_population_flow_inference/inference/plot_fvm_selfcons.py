"""plots: (1) Fisher vs MCMC summary + per-event (z,lgM) overlays; (2) self-consistent vs mismatched-mock posterior corner. CPU."""
import glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; O = f"{D}/plots/tde_bias"
R = [r for f in sorted(glob.glob(f"{D}/plots/tde_bias/fvm/fvm_LSST_*.npy")) for r in np.load(f, allow_pickle=True)]
NM = ["z", "lgM", "eta", "tvisc", "bb", "rph0", "lphoto"]; n = len(R); print(n, "events")
npts = np.array([r["npts"] for r in R]); tau = np.array([np.nanmax(r["tau"]) for r in R]); ratio = np.array([r["sF"] / r["sM"] for r in R]); conv = tau < 50
fig, ax = plt.subplots(1, 3, figsize=(20, 5.5))
for k, nm in enumerate(NM): ax[0].scatter(npts, ratio[:, k], s=26, marker="os^vDP*"[k], label=nm, alpha=.8)
ax[0].axhline(1, c="k"); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("detected points"); ax[0].set_ylabel("sigma_Fisher / sigma_MCMC"); ax[0].legend(ncol=2, fontsize=8); ax[0].set_title("Fisher / MCMC width (1 = Fisher correct; >1 = Fisher too wide)")
rf = np.array([r["C"][0, 1] / np.sqrt(r["C"][0, 0] * r["C"][1, 1]) for r in R]); rm = np.array([r["cm"][0, 1] / np.sqrt(r["cm"][0, 0] * r["cm"][1, 1]) for r in R])
sc = ax[1].scatter(rf, rm, c=np.log10(npts), cmap="viridis", s=50, edgecolor=np.where(conv, "k", "none")); plt.colorbar(sc, ax=ax[1], label="log10 npts"); ax[1].plot([-1, 1], [-1, 1], "k--"); ax[1].set_xlabel("rho(z,lgM) Fisher"); ax[1].set_ylabel("rho(z,lgM) MCMC"); ax[1].set_title("lgM-z correlation (black edge = converged chain, tau<50)")
ax[2].scatter(tau, ratio[:, 1], c=np.log10(npts), cmap="viridis", s=50); ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("max autocorrelation time (steps; run = 2500)"); ax[2].set_ylabel("sigma_lgM Fisher/MCMC"); ax[2].set_title("ratio vs chain convergence: large ratios sit at long tau (MCMC underconverged)")
plt.tight_layout(); plt.savefig(f"{O}/fvm_summary.png", dpi=110); plt.close()
m = min(n, 12); fig, axs = plt.subplots(3, 4, figsize=(20, 14)); axs = axs.ravel()
for i in range(m):
    r = R[i]; ch = r["chain"]; a = axs[i]; c0 = ch.mean(0)[:2]; a.scatter(ch[:, 1] + 6, ch[:, 0], s=2, alpha=.3, c="C0")
    C = r["C"][np.ix_([1, 0], [1, 0])]; w, V = np.linalg.eigh(C)
    for ns, ls in ((1, "-"), (2, "--")): a.add_patch(Ellipse((c0[1] + 6, c0[0]), 2 * ns * np.sqrt(w[1]), 2 * ns * np.sqrt(w[0]), angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), fill=False, ec="C3", ls=ls, lw=1.6))
    a.set_xlabel("lgM"); a.set_ylabel("z"); a.set_title(f"z={r['z']:.3f} lgM={r['lgM']:.2f} npts={r['npts']} tau={np.nanmax(r['tau']):.0f}\nblue MCMC, red Fisher 1/2 sigma", fontsize=9)
plt.tight_layout(); plt.savefig(f"{O}/fvm_events.png", dpi=100); plt.close()
NMS = ["A", "B", "scatter", "logM0", "delta", "theta"]; P = {k: np.load(f"{D}/inference_runs/{v}/posterior.npz") for k, v in (("self-consistent mock", "tde_selfcons_sigmaHV_LSST"), ("flow-noise mock (previous)", "tde_het_sigmaHV_LSST"))}
tr = list(P.values())[0]["lam_true"]; fig, axs = plt.subplots(6, 6, figsize=(17, 17)); col = {"self-consistent mock": "C0", "flow-noise mock (previous)": "C3"}
lo = [np.min([p["samples"][:, k].min() for p in P.values()]) for k in range(6)]; hi = [np.max([p["samples"][:, k].max() for p in P.values()]) for k in range(6)]
for i in range(6):
    for j in range(6):
        a = axs[i, j]
        if j > i: a.axis("off"); continue
        for nm, p in P.items():
            S = p["samples"]
            if i == j: a.hist(S[:, i], 40, range=(lo[i], hi[i]), density=True, histtype="step", color=col[nm], lw=1.8, label=nm)
            else: a.scatter(S[::6, j], S[::6, i], s=2, alpha=.25, c=col[nm])
        if i == j: a.axvline(tr[i], c="k")
        else: a.axvline(tr[j], c="k", lw=.8); a.axhline(tr[i], c="k", lw=.8); a.plot(tr[j], tr[i], "k*", ms=11)
        if i == 5: a.set_xlabel(NMS[j])
        if j == 0 and i > 0: a.set_ylabel(NMS[i])
axs[0, 0].legend(loc="upper left", bbox_to_anchor=(1.1, 1.0), fontsize=11); fig.suptitle("LSST sigmaHV posterior: blue = mock drawn from the likelihood's own noise model (recovers truth); red = mock with the flow's actual noise (biased).  Black = truth", y=.995)
plt.tight_layout(); plt.savefig(f"{O}/selfcons_vs_flownoise_corner.png", dpi=90)
