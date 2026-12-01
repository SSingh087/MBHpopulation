"""ln L slice along one parameter with the position-dependent covariance kernel.  python slice_job_het.py MOCK PARAM"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; mock, nm = sys.argv[1], sys.argv[2]
M = np.load(f"{D}/simulations/inference_mocks/{mock}.npz", allow_pickle=True); tr = M["lam_true"].astype(float); names = ["A", "B", "scatter", "logM0", "delta", "theta"]; k = names.index(nm)
fs = sorted(glob.glob(f"{D}/covtab/{mock}_*.npz")); Z = [np.load(f) for f in fs]; sm, sz, rho = [np.concatenate([z[key] for z in Z]) for key in ("sm", "sz", "rho")]; assert len(sm) == len(M["obs"]), (len(sm), len(M["obs"]))
lo, hi = PRIOR_BOX[nm]; xs = np.exp(np.linspace(np.log(lo), np.log(hi), 11)) if nm == "delta" else np.linspace(lo, hi, 11)
L = TDELikelihood(TDEPopulation("LSST", "cpu", refine=2), M["obs"], None, covtab=(sm, sz, rho)); base = L.loglike_batch(tr[None])[0]
ls = np.tile(tr, (11, 1)); ls[:, k] = xs; v = L.loglike_batch(ls) - base; os.makedirs(f"{D}/slices", exist_ok=True); np.savez(f"{D}/slices/het_{mock}_{nm}.npz", x=xs, d=v, truth=tr[k]); print(nm, " ".join(f"{a:.3g}:{b:+.0f}" for a, b in zip(xs, v)))
