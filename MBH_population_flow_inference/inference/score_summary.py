#!/usr/bin/env python
"""score_summary.py -- summarise score_test.py outputs: per universe, one-step (Newton) estimate of (MLE - truth)/sigma = (F^-1 S)_k / sqrt((F^-1)_kk),
with S = sum_i s_i and F = sum_i s_i s_i^T (outer-product information); median over universes per variant, compared with the nested-sampling
pulls of the matching P-P runs on the SAME universes (validation of the method).  Writes logs/score_test/summary.json."""
import glob, json, os, re, numpy as np
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; NM = ["A", "B", "scatter", "logM0", "delta", "theta"]
VAR = ["table_obs", "oracle", "table_true", "exact_true"]; PP = dict(ZTF=dict(table_obs="tde_ZTF_ppz", oracle="tde_ZTF_ladO", table_true="tde_ZTF_ppn2"), LSST=dict(table_obs="tde_LSST_ppu", oracle="tde_LSST_lO"))
def newton(s):
    S = s.sum(0); F = s.T @ s; Fi = np.linalg.inv(F); return (Fi @ S) / np.sqrt(np.diag(Fi))
out = {}
for sv in ("ZTF", "LSST"):
    fs = sorted(glob.glob(f"{D}/score_test/{sv}_u*.npz")); us = [int(re.search(r"_u(\d+)", f).group(1)) for f in fs]; Z = [np.load(f) for f in fs]
    print(f"\n{sv}: {len(fs)} universes   (cells: median over universes of the score estimate  [nested-sampling pull on the same universes])")
    print(f"{'variant':12s}" + "".join(f"{n:>17s}" for n in NM)); out[sv] = {}
    for v in VAR:
        P = np.array([newton(z[f"s_{v}"]) for z in Z]); med = np.median(P, 0); row = f"{v:12s}"
        ns = None
        if v in PP[sv]:
            q = []
            for u in us:
                f = f"{D}/inference_runs/{PP[sv][v]}_u{u:02d}/posterior.npz"
                if os.path.exists(f): x = np.load(f); S_, t = x["samples"], x["lam_true"]; q.append((np.median(S_, 0) - t) / S_.std(0))
            ns = np.median(q, 0) if len(q) >= 5 else None
        for k in range(6): row += f"{med[k]:+9.2f}" + (f" [{ns[k]:+5.2f}]" if ns is not None else "        ")
        print(row); out[sv][v] = dict(median=med.tolist(), nested=None if ns is None else ns.tolist(), n=len(P))
    # where does exact_true still differ from zero? aggregate significance of the summed score
    for v in VAR:
        S = sum(z[f"s_{v}"].sum(0) for z in Z); Fk = sum((z[f"s_{v}"] ** 2).sum(0) for z in Z); out[sv][v]["z_total"] = (S / np.sqrt(Fk)).tolist()
    print("total score z (all events of all universes; |z|>3 = significant):"); [print(f"  {v:12s}" + "".join(f"{x:+9.1f}" for x in out[sv][v]["z_total"])) for v in VAR]
os.makedirs(f"{D}/logs/score_test", exist_ok=True); json.dump(out, open(f"{D}/logs/score_test/summary.json", "w"), indent=1)
