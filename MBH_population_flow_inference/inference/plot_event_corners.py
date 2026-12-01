#!/usr/bin/env python
"""plot_event_corners.py -- one corner page per detected event: the quoted event posterior under C1 (error flow at the TRUE parameters, generates the noise) and under C2 (error flow at the OBSERVED
parameters, quoted to the likelihood), both Gaussian around the observed values.  Panels: 1-D marginals + 50%/90% ellipses; diagonal titles quote median and 90% interval (5-95%) for C1 and C2; truth marked.
  TDE : python plot_event_corners.py --mock m.npz --kind tde  --out ev.pdf [--start 0 --stop 500]    (7-D: z, lgM, log eta, log tvisc, bb, log rph0, lphoto; needs hat7/mu7/C1_7/C2_7 in the mock)
  EMRI: python plot_event_corners.py --mock m.npz --kind emri --out ev.pdf                            (3-D: lgM, a, z)
"""
import argparse, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ap = argparse.ArgumentParser(); ap.add_argument("--mock", required=True); ap.add_argument("--kind", required=True, choices=["tde", "emri"]); ap.add_argument("--out", required=True); ap.add_argument("--start", type=int, default=0); ap.add_argument("--stop", type=int, default=None); ap.add_argument("--png", default=None, help="also save the first event as a png")
a = ap.parse_args(); M = np.load(a.mock, allow_pickle=True)
if a.kind == "tde": hat, tru, C1, C2 = M["hat7"], M["mu7"], M["C1_7"], M["C2_7"]; names = ["z", "lgM-6", "log eta", "log tvisc", "bb", "log rph0", "lphoto"]
else: hat, tru, C1, C2 = M["obs"], M["truth"], M["cov_true"], M["cov"]; names = ["lgM", "a", "z"]
D = len(names); stop = len(hat) if a.stop is None else min(a.stop, len(hat)); Z90 = 1.6449
th = np.linspace(0, 2 * np.pi, 100); circ = np.stack([np.cos(th), np.sin(th)])
def ell(C, i, j, r): w, V = np.linalg.eigh(C[np.ix_([i, j], [i, j])]); return (V @ (np.sqrt(np.maximum(w, 0))[:, None] * circ)) * r
R50, R90 = 1.1774, 2.1460   # 2-D Gaussian radii enclosing 50% / 90%
cols = ["C0", "C3"]
with PdfPages(a.out) as pdf:
    for n in range(a.start, stop):
        fig, ax = plt.subplots(D, D, figsize=(max(2.2 * D + 1, 9.5), 2.2 * D + 1)); sg = [np.sqrt(np.diag(C[n])) for C in (C1, C2)]
        for i in range(D):
            for j in range(D):
                A = ax[i, j]
                if j > i: A.axis("off"); continue
                for c, C, col in zip(range(2), (C1, C2), cols):
                    if i == j:
                        x = hat[n, i] + np.linspace(-4, 4, 200) * sg[c][i]; A.plot(x, np.exp(-0.5 * ((x - hat[n, i]) / sg[c][i]) ** 2) / sg[c][i], col); A.axvspan(hat[n, i] - Z90 * sg[c][i], hat[n, i] + Z90 * sg[c][i], color=col, alpha=.10)
                    else:
                        for r, ls in ((R50, "-"), (R90, "--")): e = ell(C[n], j, i, r); A.plot(hat[n, j] + e[0], hat[n, i] + e[1], col, ls=ls, lw=1)
                if i == j: A.axvline(tru[n, i], c="k", lw=1); A.set_yticks([])
                else: A.plot(hat[n, j], hat[n, i], "k+"); A.plot(tru[n, j], tru[n, i], "k*", ms=8)
                if i == D - 1: A.set_xlabel(names[j], fontsize=8)
                if j == 0 and i > 0: A.set_ylabel(names[i], fontsize=8)
                A.tick_params(labelsize=6); A.xaxis.set_major_locator(plt.MaxNLocator(3)); A.yaxis.set_major_locator(plt.MaxNLocator(3)); A.ticklabel_format(useOffset=True, style='plain'); A.xaxis.get_offset_text().set_fontsize(5); A.yaxis.get_offset_text().set_fontsize(5)
        txt = "\n".join(f"{names[k]:10s} obs {hat[n,k]:+.4g}  true {tru[n,k]:+.4g}   C1 90%: -/+{Z90*sg[0][k]:.3g}  C2 90%: -/+{Z90*sg[1][k]:.3g}" for k in range(D))
        fig.text(0.02, 0.985, f"event {n}   blue=C1 (noise, at truth)  red=C2 (quoted, at observed)   black star=truth, + = observed;  median=observed; shaded/dashed=90%, solid=50%\n" + txt, va="top", family="monospace", fontsize=5.5)
        fig.subplots_adjust(top=0.91 if D == 7 else 0.80, hspace=.08, wspace=.08); pdf.savefig(fig, dpi=70)
        if a.png and n == a.start: fig.savefig(a.png, dpi=90)
        plt.close(fig)
print("wrote", a.out, stop - a.start, "events")
