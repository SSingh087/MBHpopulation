"""unit test: with a covariance table that is CONSTANT in the source position, the position-dependent kernel must reproduce the fixed-kernel likelihood"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; M = np.load(f"{D}/simulations/inference_mocks/tde_LSST_hetmean.npz", allow_pickle=True)
c = M["cov"]; rr = c[:, 0, 1] / np.sqrt(c[:, 0, 0] * c[:, 1, 1]); print(f'fraction of events with |rho|>0.99: {(np.abs(rr)>0.99).mean():.3f}, >0.9: {(np.abs(rr)>0.9).mean():.3f}'); sg = np.sqrt(c[:, 0, 0]) * np.sqrt(c[:, 1, 1]); ok = np.where((np.sqrt(c[:, 0, 0]) > 0.15) & (np.sqrt(c[:, 1, 1]) > 0.1 * np.maximum(M["obs"][:, 1], 0.2)) & (np.abs(rr) < 0.9))[0][:300]
obs, cov = M["obs"][ok], c[ok]; rho = cov[:, 0, 1] / np.sqrt(cov[:, 0, 0] * cov[:, 1, 1])
tab = lambda v: np.tile(v[:, None, None], (1, 21, 21)); pop = TDEPopulation("LSST", "cpu", refine=2)
A = TDELikelihood(pop, obs, cov); B = TDELikelihood(pop, obs, None, covtab=(tab(np.sqrt(cov[:, 0, 0])), tab(np.sqrt(cov[:, 1, 1])), tab(rho)))
lams = np.stack([M["lam_true"], M["lam_true"] * np.array([1, .9, 1, 1, 1, 1])]).astype(float); a = A.loglike_batch(lams); b = B.loglike_batch(lams)
print("fixed kernel lnL:", a, " het-kernel lnL (constant table):", b, " difference:", b - a, " (relative %.2e)" % np.max(np.abs((b - a) / a)))
print("n_events", len(ok), " PASS" if np.max(np.abs((b - a) / a)) < 2e-3 else " FAIL")
