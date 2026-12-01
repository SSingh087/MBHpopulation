#!/usr/bin/env python
"""fisher_vs_mcmc.py -- is the TDE Fisher covariance the actual posterior?  For events drawn exactly as in the bank, sample the TRUE posterior of the 7 free parameters
(same Gaussian magnitude errors, same Gaussian nuisance priors centred on the truth, noiseless data) with emcee and compare to the Fisher covariance C = (F + prior)^-1.
Outputs per event: Fisher sigma / MCMC std for all 7 parameters, rho(lgM,z) both ways, KL-ish diagnostics.   python fisher_vs_mcmc.py --survey LSST --chunk 3 --n_events 2 --steps 4000 --out DIR"""
import sys, os, time, argparse, tempfile
ap = argparse.ArgumentParser(); ap.add_argument("--survey", default="LSST"); ap.add_argument("--chunk", type=int, required=True); ap.add_argument("--n_events", type=int, default=2)
ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--walkers", type=int, default=40); ap.add_argument("--out", required=True); ap.add_argument("--mcmc_seed", type=int, default=0); ap.add_argument("--workers", type=int, default=1); A = ap.parse_args()
tmp = tempfile.mkdtemp(); sys.argv = ["tde_fisher_bank.py", "--survey", A.survey, "--chunk", str(A.chunk + 1000), "--n_events", "0", "--out_dir", tmp]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, emcee
import tde_fisher_bank as T
FREE = T.FREE; P = T.P
def u_of(theta):
    return np.array([theta[n] if k == "lin" else np.log10(theta[n]) for n, k, _ in FREE])
def theta_of(u, th0):
    t = dict(th0)
    for (n, k, _), v in zip(FREE, u): t[n] = v if k == "lin" else 10 ** v
    return t
res = []
for i in range(A.n_events):
    t0 = time.time(); d = T.draw(); th0 = T.build_theta(d); obs = T.observe(th0); npts = sum(len(v[0]) for v in obs.values())
    if npts < 5: print("skip", npts); continue
    F = T.fisher(th0, obs); C, cond = T.cov_from(F); u0 = u_of(th0); m0 = {b: T.model_mags(th0, b, tt) for b, (tt, e) in obs.items()}
    # Fisher is in the derivative coordinate (z lin, mbh6 -> log10, ...): C is already in u = (z, log10 mbh6=lgM-6, log10 eta, ...)
    prec = T.PRIOR_PREC
    def lnp(u):
        if u[0] <= 1e-4 or not (0 <= u[4] <= 2) or not (0 <= u[6] <= 2) or u[3] < 0 or u[3] > 3 or u[5] < -4.5 or u[5] > 4.5 or u[2] < -3.5 or u[2] > -0.5: return -np.inf   # generous bounds
        t = theta_of(u, th0); ll = 0.0
        try:
            for b, (tt, e) in obs.items(): ll -= 0.5 * np.sum(((T.model_mags(t, b, tt) - m0[b]) / e) ** 2)
        except Exception: return -np.inf
        if not np.isfinite(ll): return -np.inf
        return ll - 0.5 * np.sum(prec * (u - u0) ** 2)
    rng = np.random.default_rng([A.mcmc_seed, A.chunk, i]); L = np.linalg.cholesky(C + 1e-14 * np.eye(P))
    p0 = np.array([u0 + 0.3 * L @ rng.standard_normal(P) for _ in range(A.walkers)]); p0[:, 0] = np.abs(p0[:, 0]); p0[:, 4] = np.clip(p0[:, 4], 0.01, 1.99); p0[:, 6] = np.clip(p0[:, 6], 0.01, 1.99)
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(A.workers) if A.workers > 1 else None
    S = emcee.EnsembleSampler(A.walkers, P, lnp, pool=pool, moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]); S.run_mcmc(p0, A.steps, progress=False)
    if pool: pool.close()
    try: tau = S.get_autocorr_time(tol=0)
    except Exception: tau = np.full(P, np.nan)
    ch = S.get_chain(discard=A.steps // 2, flat=True); sd = ch.std(0); sF = np.sqrt(np.diag(C)); cm = np.cov(ch.T)
    rho_m = cm[0, 1] / (sd[0] * sd[1]); rho_f = C[0, 1] / (sF[0] * sF[1])
    print(f"[{i}] z={d['z']:.3f} lgM={d['lgM']:.2f} npts={npts} cond={cond:.1e} {time.time()-t0:.0f}s tau_max={np.nanmax(tau):.0f} acc={S.acceptance_fraction.mean():.2f}")
    print("   sigma_Fisher/sigma_MCMC:", np.round(sF / sd, 3), " rho(z,lgM) Fisher %.3f MCMC %.3f" % (rho_f, rho_m), flush=True)
    res.append(dict(z=d["z"], lgM=d["lgM"], npts=npts, cond=cond, sF=sF, sM=sd, C=C, cm=cm, tau=tau, acc=S.acceptance_fraction.mean(), mean_off=(ch.mean(0) - u0) / sF, chain=ch[::50]))
os.makedirs(A.out, exist_ok=True); np.save(f"{A.out}/fvm_{A.survey}_{A.chunk:03d}.npy", np.array(res, dtype=object), allow_pickle=True)
