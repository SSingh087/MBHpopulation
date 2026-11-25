"""Plots for the LSST sigmaHV bias investigation -> plots/tde_bias/*.png"""
import numpy as np, re, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; O = f"{D}/plots/tde_bias"; os.makedirs(O, exist_ok=True)
M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_detcov_sigmaHV.npz", allow_pickle=True)
o, c2, c1, t = M["obs"], M["cov"], M["cov_true"], M["truth"]; r = o - t
def pull(C):
    return np.linalg.solve(np.linalg.cholesky(C), r[:, :, None])[:, :, 0]
w1, w2 = pull(c1), pull(c2)
# 1: pulls and covariance ratio
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); b = np.linspace(-6, 6, 61)
for k, nm in enumerate(["lgM", "z"]):
    ax[0].hist(np.clip(w1[:, k], -6, 6), b, histtype="step", lw=2, label=f"C1 {nm}"); ax[0].hist(np.clip(w2[:, k], -6, 6), b, histtype="step", lw=2, ls="--", label=f"C2 {nm}")
x = np.linspace(-6, 6, 200); ax[0].plot(x, len(r) * (b[1] - b[0]) * np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), "k:", label="N(0,1)"); ax[0].set(xlabel="pull = (obs - true) / quoted sigma (clipped at ±6)", ylabel="events"); ax[0].legend(fontsize=8); ax[0].set_yscale("log"); ax[0].set_ylim(1)
rat = np.log10(np.sqrt(c2[:, 0, 0] / c1[:, 0, 0])); sc = ax[1].scatter(o[:, 0], rat, s=3, c=o[:, 1], cmap="viridis", vmax=0.5); ax[1].axvline(4, c="r", lw=.8); ax[1].axvline(7, c="r", lw=.8)
ax[1].set(xlabel="observed lgM (red: training box)", ylabel="log10 sigma_lgM(C2) / sigma_lgM(C1)"); plt.colorbar(sc, ax=ax[1], label="observed z")
rz = np.log10(np.sqrt(c2[:, 1, 1] / c1[:, 1, 1])); ax[2].scatter(o[:, 1], rz, s=3, c=o[:, 0], cmap="plasma"); ax[2].axvline(1e-3, c="r", lw=.8); ax[2].set_xscale("symlog", linthresh=1e-3)
ax[2].set(xlabel="observed z", ylabel="log10 sigma_z(C2) / sigma_z(C1)"); plt.tight_layout(); plt.savefig(f"{O}/pulls_and_cov_ratio.png", dpi=130); plt.close()
# 2: posteriors
runs = {"full errors (sampled C)": f"{D}/inference_runs/tde_fid_mu_seed1_sigmaHV/LSST/posterior.npz", "deterministic C": f"{D}/inference_runs/tde_detcov_sigmaHV_LSST/posterior.npz", "homoscedastic C": f"{D}/inference_runs/tde_homo_sigmaHV_LSST/posterior.npz"}
fig, ax = plt.subplots(1, 6, figsize=(20, 3.6)); names = ["A", "B", "scatter", "logM0", "delta", "theta"]
for (lab, p), col in zip(runs.items(), ["C0", "C1", "C2"]):
    if not os.path.exists(p): p = p.replace("tde_fid_mu_seed1_sigmaHV/LSST", "tde_fid_mu_seed1_sigmaHV_legacy_a075/LSST") if "fid" in p else p
    if not os.path.exists(p): print("missing", p); continue
    P = np.load(p, allow_pickle=True); S = P["samples"]; tr = P["lam_true"]
    for k in range(6): ax[k].hist(S[:, k], 40, density=True, histtype="step", color=col, lw=2, label=lab)
for k in range(6): ax[k].axvline(tr[k], c="k", ls="--"); ax[k].set_xlabel(names[k]); ax[k].set_yticks([])
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{O}/posteriors_three_runs.png", dpi=130); plt.close()
# 3: ln L slices from the log
txt = open(f"{D}/logs/tde_lnl/j.out").read(); fig, ax = plt.subplots(1, 6, figsize=(20, 3.4))
for k, nm in enumerate(names):
    m = re.search(rf"^{nm}\s+truth ([\d.]+)\s+slice lnL-lnL\(truth\): (.*)$", txt, re.M)
    if not m: continue
    xy = np.array([[float(a) for a in s.split(":")] for s in m.group(2).split()]); ax[k].plot(xy[:, 0], xy[:, 1], "o-"); ax[k].axvline(float(m.group(1)), c="k", ls="--"); ax[k].axhline(0, c="gray", lw=.6); ax[k].set_xlabel(nm)
    if nm == "delta": ax[k].set_xscale("log")
ax[0].set_ylabel("ln L - ln L(truth)"); plt.suptitle("ln L slices on the deterministic-covariance mock (others at truth)", y=1.0); plt.tight_layout(); plt.savefig(f"{O}/lnL_slices.png", dpi=130); plt.close()
print("done")
