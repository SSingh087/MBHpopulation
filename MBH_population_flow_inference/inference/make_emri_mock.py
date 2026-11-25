#!/usr/bin/env python
"""make_emri_mock.py -- mock detected-EMRI catalogue at a given Lambda (default fiducial) for the EMRI population inference.
Sources ~ Poisson(Lambda_tot(Lambda)) drawn from the scenario flow p(x|Lambda), nuisance Y0~U(0.1,0.7), T~U(1,6) yr, e0,p0 from the (e_plunge) emulator, network SNR rho,
detection ~ Bernoulli(P_det(rho)) (ncx2, threshold 20).  Per detected event the Fisher covariance at SNR 100 is sampled from the EMRI error flow, scaled by (100/rho)^2, restricted to
(lnM, a, ln dist) -> (lgM, a, z), and the observed value = truth + N(0, C) (same C used as the quoted error, as in the TDE mock).
  EMRI_FLOW_ROOT=<scenario dir> python make_emri_mock.py --seed 1 --out mock.npz [--n_events N]
"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emri_pop_lib import *
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", required=True); ap.add_argument("--n_events", type=int, default=0, help=">0: keep exactly this many detected events")
ap.add_argument("--prior_seed", type=int, default=None); ap.add_argument("--err_model", default="emri_fisher_flow_lc"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--K", type=int, default=1)
a = ap.parse_args()
from priors import sample_prior
from sf_lib import EMRISF
lam = FIDUCIAL if a.prior_seed is None else sample_prior(np.random.default_rng(a.prior_seed)); rng = np.random.default_rng([555, a.seed]); torch.manual_seed(a.seed)
sf = EMRISF(device=a.device); dev = sf.dev; emu = LamTotEmulator(a.device); lt = float(np.exp(emu.lntot(lam_array(lam))[0].item()))
ls = LamScaler().forward(torch.tensor(lam_array(lam)[None])).to(dev)
nsrc = int(rng.poisson(lt)); x = sf.flow_samples(ls, max(nsrc, 1))[:nsrc]
x = x[(x[:, 2] > 1e-3) & (x[:, 2] < 8.0)]; n = len(x)
Y0 = torch.tensor(rng.uniform(0.1, 0.7, n), dtype=torch.float32, device=dev); T = torch.tensor(rng.uniform(1, 6, n), dtype=torch.float32, device=dev)
rho, e0 = sf.rho_of(x, Y0, T); pd = sf.pdet(rho); det = torch.rand(n, device=dev) < pd
# p0 from the emulator (same call as rho_of)
ep = sf.emu((torch.stack([x[:, 0], x[:, 1], Y0, x[:, 3], T], 1) - sf.xm) / sf.xs) * sf.ys + sf.ym; p0 = (10 ** ep[:, 1]).cpu().numpy()
idx = np.where(det.cpu().numpy())[0]; n_det = len(idx)
if a.n_events > 0:
    if a.n_events > n_det: raise SystemExit(f"only {n_det} detected sources, need {a.n_events}")
    idx = rng.choice(idx, a.n_events, replace=False)
m = len(idx); xn = x.cpu().numpy().astype(np.float64)[idx]; rho_n = rho.cpu().numpy().astype(np.float64)[idx]
ang = lambda: rng.uniform(0, 2 * np.pi, m); cth = lambda: np.arccos(rng.uniform(-1, 1, m))
ef = EMRIErrorFlow(a.err_model, "cpu")
ctx_ang = (cth(), ang(), cth(), ang(), ang(), ang(), ang())
C14 = ef.sample_cov100(xn[:, 0], xn[:, 1], p0[idx], e0.cpu().numpy()[idx], Y0.cpu().numpy()[idx], *ctx_ang, T.cpu().numpy()[idx]) * ((100.0 / rho_n) ** 2)[:, None, None]
# observables: lgM = lnM/ln10, a, z from ln dist:  J = d(lgM,a,z)/d(lnM, a, ln dist)
ZG = sf.zg.cpu().numpy().astype(np.float64); DL = sf.dlg.cpu().numpy().astype(np.float64); dlnDL_dz = np.interp(xn[:, 2], ZG[1:], np.gradient(np.log(DL[1:]), ZG[1:]))
sel = [0, 2, 6]; C3 = C14[:, sel][:, :, sel]; J = np.zeros((m, 3, 3)); J[:, 0, 0] = 1 / np.log(10); J[:, 1, 1] = 1.0; J[:, 2, 2] = 1.0 / dlnDL_dz
cov = np.einsum("nij,njk,nlk->nil", J, C3, J); truth = xn[:, [0, 1, 2]]
Lc = np.linalg.cholesky(cov + 1e-18 * np.eye(3)); obs = truth + np.einsum("nij,nj->ni", Lc, rng.standard_normal((m, 3)))
# observed (lgM, a, z) must lie inside the physical / error-flow training box: redraw the noise of any event that lands outside until it is inside
BOX = np.array([[4.0, 7.0], [0.0, 0.99], [1e-4, np.inf]]); n_redraw = 0
for it in range(1000):
    bad = np.where(((obs < BOX[:, 0]) | (obs > BOX[:, 1])).any(1))[0]
    if it == 0: n_redraw = len(bad)
    if len(bad) == 0: break
    obs[bad] = truth[bad] + np.einsum("nij,nj->ni", Lc[bad], rng.standard_normal((len(bad), 3)))
print(f"noise redrawn for {n_redraw}/{m} events", flush=True)
# DOUBLE COVARIANCE: the noise above uses C1 (error flow at the TRUE parameters); the covariance quoted to the likelihood is C2 = error flow at the OBSERVED (lgM_hat, a_hat); the other context stays at the truth
lgM_h = np.clip(obs[:, 0], 4.0, 7.0); a_h = np.clip(obs[:, 1], 0.0, 0.99)
ang2 = lambda: rng.uniform(0, 2 * np.pi, m)
C14b = ef.sample_cov100(lgM_h, a_h, p0[idx], e0.cpu().numpy()[idx], Y0.cpu().numpy()[idx], *ctx_ang, T.cpu().numpy()[idx]) * ((100.0 / rho_n) ** 2)[:, None, None]
cov_true = cov; cov = np.einsum("nij,njk,nlk->nil", J, C14b[:, sel][:, :, sel], J)
np.savez(a.out, obs=obs, cov=cov, truth=truth, lam_true=lam_array(lam), rho=rho_n, cov_true=cov_true, n_sources=n, n_detected_universe=n_det, mu=lt)
print(f"saved {a.out}: Lambda_tot {lt:.1f} sources {n}, detected {n_det}, kept {m}; median sigma lgM {np.median(np.sqrt(cov[:,0,0])):.3f}, a {np.median(np.sqrt(cov[:,1,1])):.3f}, z/z {np.median(np.sqrt(cov[:,2,2])/truth[:,2]):.3f}")
