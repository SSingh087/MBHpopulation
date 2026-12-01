import glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tde_pop_lib import DATA
O = f"{DATA}/plots/tde_bias"; rows = [("hetmean", "none"), ("hetmean", "true"), ("hetmean", "obs"), ("sc", "none"), ("sc", "true"), ("sc", "obs")]; pairs = [("B", "logM0"), ("B", "A"), ("A", "logM0")]
fig, ax = plt.subplots(6, 3, figsize=(16, 30))
for i, (s, p) in enumerate(rows):
    z = np.load(f"{DATA}/simulations/slice2d/{s}_{p}.npz")
    for j, (a, b) in enumerate(pairs):
        ll = z[f"{a}_{b}"]; ga, gb = z[f"g_{a}_{b}"]; ll = ll - ll.max(); m = ax[i, j].pcolormesh(gb, ga, np.maximum(ll, -60), cmap="viridis", vmin=-60, vmax=0); plt.colorbar(m, ax=ax[i, j]); ax[i, j].contour(gb, ga, ll, [-6, -2, -0.5], colors="w", linewidths=.8)
        tr = z["lam"]; names = ["A", "B", "scatter", "logM0", "delta", "theta"]; ax[i, j].plot(tr[names.index(b)], tr[names.index(a)], "r*", ms=16); k = np.unravel_index(ll.argmax(), ll.shape); ax[i, j].plot(gb[k[1]], ga[k[0]], "wx", ms=10, mew=2)
        ax[i, j].set_xlabel(b); ax[i, j].set_ylabel(a); ax[i, j].set_title(f"{'real mock (hetmean)' if s=='hetmean' else 'self-consistent sources (sc)'} | weight: {'P(x)' if p=='none' else 'Pdet('+p+' nuis.)'}\nred star = truth, white x = maximum (others at truth); 21x21 over the prior box", fontsize=9)
plt.tight_layout(); plt.savefig(f"{O}/slice2d.png", dpi=80)
