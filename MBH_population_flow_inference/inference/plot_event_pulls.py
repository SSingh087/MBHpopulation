"""Which events pull the likelihood to the wrong Lambda?  per-event d_i = ln L_i(best-fit) - ln L_i(true), plotted at each event's observed (lgM, z)."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_noisecat_lgMz.npz", allow_pickle=True)
lam_t = np.array([7.87, 4.55, 0.55, 9.46, 3.91, 0.80]); lam_b = np.array([7.87, 3.30, 0.38, 9.63, 2.52, 0.35])
SFX = "_trunc" if len(sys.argv) > 1 and sys.argv[1] == "trunc" else ""; TR = len(sys.argv) > 1 and sys.argv[1] == "trunc"; L = TDELikelihood(TDEPopulation("LSST", "cpu", refine=2), M["obs"], M["cov"], box=(4.0, 7.0, 1e-3, ZMAX["LSST"]) if TR else None)
with torch.no_grad():
    w = torch.exp(L.pop.logp_batch(np.stack([lam_t, lam_b]))) * L.pop.WP[None]; alpha = w.sum(1); num = (L.K @ w.float().T).double()
    li = (torch.log(num.clamp_min(1e-300)) - torch.log(alpha)[None]).cpu().numpy()
d = li[:, 1] - li[:, 0]; obs = M["obs"]; C2 = M["cov"]; C1 = M["cov_true"]; sz = np.sqrt(C2[:, 1, 1]) / np.maximum(obs[:, 1], 1e-3); n = len(d)
np.savez(f"{D}/plots/tde_bias/event_pulls{SFX}.npz", d=d, obs=obs, cov=C2)
print(f"total sum d_i = {d.sum():.1f} over {n} events; events with d>0: {(d>0).mean():.2f}; top 1% of events (by |d|) carry {np.sort(np.abs(d))[::-1][:n//100].sum()/np.abs(d).sum():.2f} of sum|d|")
inb = (obs[:, 0] > 4) & (obs[:, 0] < 7) & (obs[:, 1] > 1e-3)
fig, ax = plt.subplots(2, 2, figsize=(13, 10)); v = np.percentile(np.abs(d), 98)
sc = ax[0, 0].scatter(obs[:, 0], obs[:, 1], c=np.clip(d, -v, v), s=5, cmap="coolwarm", vmin=-v, vmax=v); ax[0, 0].set(xlabel="observed lgM", ylabel="observed z", title=("WITH truncation correction\n" if TR else "") + "each event: ln L gain at best-fit vs true Lambda\n(red = event prefers the WRONG best-fit Lambda, blue = prefers truth)", xlim=(4, 7), ylim=(0, 0.8)); plt.colorbar(sc, ax=ax[0, 0], label="d_i = lnL_i(best-fit) - lnL_i(true)")
for k, (a_, nm, bins) in enumerate([(ax[0, 1], "observed lgM", np.linspace(4, 7, 16)), (ax[1, 0], "observed z", np.linspace(1e-3, 0.8, 17))]):
    x = obs[:, 0] if k == 0 else obs[:, 1]; idx = np.digitize(x, bins); s = np.array([d[idx == i].sum() for i in range(1, len(bins))]); a_.bar(0.5 * (bins[1:] + bins[:-1]), s, width=np.diff(bins) * .9, color=np.where(s > 0, "C3", "C0")); a_.axhline(0, c="k", lw=.6)
    a_.set(xlabel=nm, ylabel="sum of d_i in bin", title=f"where the total pull comes from  (total = {d.sum():.0f})")
q = np.quantile(sz[inb], np.linspace(0, 1, 9)); idx = np.digitize(sz, q[1:-1]); s = [d[idx == i].sum() for i in range(8)]
ax[1, 1].bar(range(8), s, color=np.where(np.array(s) > 0, "C3", "C0")); ax[1, 1].axhline(0, c="k", lw=.6); ax[1, 1].set(xlabel="quoted sigma_z / z  (octiles, left = best measured, right = worst)", ylabel="sum of d_i", title="do the poorly measured events drive it?")
plt.tight_layout(); plt.savefig(f"{D}/plots/tde_bias/event_pulls{SFX}.png", dpi=110)
