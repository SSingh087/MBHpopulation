"""one slice: ln L along ONE parameter (11 points), quoted covariance KEY, truncation correction on/off.  python slice_job.py KEY TRUNC(0|1) PARAM  -> <D>/slices/<KEY>_t<TRUNC>_<PARAM>.npz"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; KEY, TR, nm = sys.argv[1], int(sys.argv[2]), sys.argv[3]
M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_noisecat_lgMz.npz", allow_pickle=True); tr = M["lam_true"].astype(float); names = ["A", "B", "scatter", "logM0", "delta", "theta"]; k = names.index(nm)
lo, hi = PRIOR_BOX[nm]; xs = np.exp(np.linspace(np.log(lo), np.log(hi), 11)) if nm == "delta" else np.linspace(lo, hi, 11)
L = TDELikelihood(TDEPopulation("LSST", "cpu", refine=2), M["obs"], M[KEY], box=(4.0, 7.0, 1e-3, ZMAX["LSST"]) if TR else None); base = L.loglike_batch(tr[None])[0]
ls = np.tile(tr, (11, 1)); ls[:, k] = xs; v = L.loglike_batch(ls) - base; os.makedirs(f"{D}/slices", exist_ok=True)
np.savez(f"{D}/slices/{KEY}_t{TR}_{nm}.npz", x=xs, d=v, truth=tr[k]); print(KEY, TR, nm, " ".join(f"{a:.3g}:{b:+.0f}" for a, b in zip(xs, v)))
