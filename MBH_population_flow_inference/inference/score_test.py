#!/usr/bin/env python
"""score_test.py SURVEY MOCK OUT [--device cuda] -- cheap bias test of the TDE likelihood on one mock universe (no sampling).

For a correct likelihood the score s_i = d ln l_i / d Lambda, evaluated at the TRUE Lambda, has zero mean.  We compute s_i for every event
(central finite differences, 13 likelihood evaluations) for several likelihood variants and save them; score_summary.py turns them into a
one-step estimate of (MLE - truth) / sigma per parameter, comparable to the median pull of the P-P tests, and localises the bias by event.

Variants (all with the mock's observed (lgM, z) and the same population flow / grid):
  table_obs   : covariance table C(g, nu_obs)                        x nuisance-averaged detection map P(g)     [the production likelihood]
  oracle      : fixed covariance C(x_true, nu_true) per event         x P(g)
  table_true  : covariance table C(g, nu_true)                       x P(g)
  exact_true  : covariance table C(g, nu_true)                       x event detection probability p_det(g, nu_true)
                = the exact likelihood of the mock when the nuisances are known (detection and noise both depend on nu)."""
import argparse, os, sys, glob, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
from tde_classifier import TDEClassifier

ap = argparse.ArgumentParser(); ap.add_argument("survey"); ap.add_argument("mock"); ap.add_argument("out"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--variants", default="table_obs,oracle,table_true,exact_true"); ap.add_argument("--npd", default="25,121", help="lgM x z points of the p_det table"); ap.add_argument("--S", type=int, default=16, help="nuisance draws per event (marg)"); ap.add_argument("--Kf", type=int, default=4, help="error-flow samples averaged per covariance (marg)"); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args(); sv = a.survey; dev = a.device; t0 = time.time()
M = np.load(f"{DATA}/simulations/inference_mocks/{a.mock}.npz", allow_pickle=True); obs, cov, cov_true, lam_t = M["obs"], M["cov"], M["cov_true"], M["lam_true"].astype(float)
keys = list(M["ctx_keys"]); ctx = M["ctx"]; n = len(obs); zmax = ZMAX[sv]
pop = TDEPopulation(sv, dev)

def covtab_true():
    """21x21 covariance table at the TRUE nuisances (same construction as cov_table_chunk.py with TRUE_NU=1)."""
    ef = ErrorFlow(sv, dev); hat = M["mu7"]; mg = np.linspace(4, 7, 21); zg = np.exp(np.linspace(np.log(1e-3), np.log(zmax), 21)); G = np.stack(np.meshgrid(mg, zg, indexing="ij"), -1).reshape(-1, 2); ng = len(G)
    lo = dict(eta=(1e-3, 1e-1), tvisc=(1., 30.), bb=(0., 2.), rph0=(1e-4, 1e4), lphoto=(0., 2.)); nu = dict(eta=10 ** hat[:, 2], tvisc=10 ** hat[:, 3], bb=hat[:, 4], rph0=10 ** hat[:, 5], lphoto=hat[:, 6])
    out = []
    for s in range(0, n, 500):
        e = np.arange(s, min(s + 500, n)); d = dict(lgM=np.tile(G[:, 0], len(e)), z=np.tile(G[:, 1], len(e)))
        for k in keys: d[k] = np.repeat(np.clip(nu[k][e], *lo[k]) if k in nu else ctx[e, keys.index(k)], ng)
        out.append(ef.mean_cov(d, K=8).reshape(len(e), 21, 21, 7, 7))
    C = np.concatenate(out); sz = np.sqrt(C[..., 0, 0]); sm = np.sqrt(C[..., 1, 1]); return sm, sz, C[..., 0, 1] / (sz * sm)

def covtab_obs():
    Z = [np.load(f) for f in sorted(glob.glob(f"{DATA}/covtab/{a.mock}_*.npz"))]; return tuple(np.concatenate([z[k] for z in Z]) for k in ("sm", "sz", "rho"))

def pdet_true():
    """p_det(lgM, z | this event's TRUE nuisances) from the same classifier that made the mock detections."""
    clf = TDEClassifier(sv, dev); nl, nz = (int(v) for v in a.npd.split(",")); G = np.stack(np.meshgrid(np.linspace(4, 7, nl), np.exp(np.linspace(np.log(1e-3), np.log(zmax), nz)), indexing="ij"), -1).reshape(-1, 2); ng = len(G)
    ren = dict(ra="ra_rad", dec="dec_rad", t0="t0_mjd_transient"); out = []
    for s in range(0, n, 200):
        e = np.arange(s, min(s + 200, n)); ev = dict(lgMBH=np.tile(G[:, 0], len(e)), z_gal=np.tile(G[:, 1], len(e)))
        for k in keys: ev[ren.get(k, k)] = np.repeat(ctx[e, keys.index(k)], ng)
        out.append(clf.prob(ev).reshape(len(e), nl, nz))
    return np.concatenate(out)


def build_marg(mode, xonly=False, cg=(21, 31), Kf=None):
    """nuisance-marginalised kernel with detection INSIDE the integral (what real data allows; mode='true' uses the true nuisances in the same code path, S=1):
         K_i(g) = 1/S sum_s p_det(g, nu_s) N7((xhat_i, nuhat_i); (g, nu_s), C7(g, nu_s)) / q(nu_s),   nu_s ~ q = N(clip(nuhat_i), C2_nu,nu) in the box, alpha, beta ~ prior.
       The nuisance prior is uniform in the encoded coordinates (log eta, log tvisc, bb, log rph0, lphoto), so it is a constant.  N7 = N5(nuhat; nu, Cnn) * N2(xhat; g + shift, C_x|nu);
       all g-dependent pieces are computed on a coarse cg = 21 x 31 (lgM, ln z) grid and interpolated to the likelihood grid.  Per-event constants are dropped (Lambda-independent).
       Diagnostic options (variant suffixes, e.g. marg_true+x+g41.121+k32): x = use only xhat (N2(xhat; g, Cxx), drop nuhat), g = coarse grid size, k = error-flow samples."""
    Kf = Kf or a.Kf; ncl, ncz = cg
    ef = ErrorFlow(sv, dev); clf = TDEClassifier(sv, dev); S = 1 if mode == "true" else a.S; rng = np.random.default_rng([99, a.seed])
    mg = np.linspace(4, 7, ncl); zg = np.exp(np.linspace(np.log(1e-3), np.log(zmax), ncz)); Gm, Gz = (v.reshape(-1) for v in np.meshgrid(mg, zg, indexing="ij")); nc = len(Gm)
    Il = torch.tensor(interp_matrix(mg, np.unique(pop.lgM)), dtype=torch.float32, device=dev); Iz = torch.tensor(interp_matrix(np.log(zg), np.log(np.unique(pop.z))), dtype=torch.float32, device=dev)
    gl = torch.tensor(pop.lgM, dtype=torch.float32, device=dev); gz = torch.tensor(pop.z, dtype=torch.float32, device=dev); ng = len(gl)
    dl = float(np.diff(np.unique(pop.lgM))[0]); zr = float(np.exp(np.diff(np.log(np.unique(pop.z)))[0]) - 1)
    hat7 = M["hat7"]; nuhat = hat7[:, 2:7]; Cq = M["C2_7"][:, 2:7, 2:7] + 1e-9 * np.eye(5); mu7 = M["mu7"]
    BN = np.array([[-3, -1], [0, np.log10(30.)], [0, 2], [-4, 4], [0, 2]], float); ren = dict(ra="ra_rad", dec="dec_rad", t0="t0_mjd_transient")
    K = torch.empty((n, ng), dtype=torch.float32, device=dev); E = max(1, 8 * 651 // (ncl * ncz))
    for s0 in range(0, n, E):
        e = np.arange(s0, min(s0 + E, n)); ne = len(e)
        if mode == "true": nus = mu7[e, 2:7][:, None, :]; lnq = np.zeros((ne, 1)); ab = np.stack([ctx[e, keys.index("alpha")], ctx[e, keys.index("beta")]], -1)[:, None, :]
        else:
            cen = np.clip(nuhat[e], BN[:, 0], BN[:, 1]); L = np.linalg.cholesky(Cq[e]); nus = cen[:, None, :] + np.einsum("eij,esj->esi", L, rng.standard_normal((ne, S, 5)))
            for _ in range(200):
                bad = ((nus < BN[:, 0]) | (nus > BN[:, 1])).any(-1)
                if not bad.any(): break
                r = cen[:, None, :] + np.einsum("eij,esj->esi", L, rng.standard_normal((ne, S, 5))); nus[bad] = r[bad]
            nus = np.clip(nus, BN[:, 0], BN[:, 1]); dq = nus - cen[:, None, :]; Ci = np.linalg.inv(Cq[e])
            lnq = -0.5 * np.einsum("esi,eij,esj->es", dq, Ci, dq) - 0.5 * np.linalg.slogdet(2 * np.pi * Cq[e])[1][:, None]
            ab = np.stack([np.exp(rng.uniform(np.log(.01), np.log(.1), (ne, S))), rng.uniform(1.001, 30, (ne, S))], -1)
        # contexts: (event, sample, coarse cell)
        rep = lambda v: np.repeat(v.reshape(ne, S, 1), nc, 2).reshape(-1)
        d = dict(lgM=np.tile(Gm, ne * S), z=np.tile(Gz, ne * S)); ev = dict(lgMBH=d["lgM"], z_gal=d["z"])
        val = dict(eta=10 ** nus[..., 0], tvisc=10 ** nus[..., 1], bb=nus[..., 2], rph0=10 ** nus[..., 3], lphoto=nus[..., 4], alpha=ab[..., 0], beta=ab[..., 1])
        for k in keys:
            v = rep(val[k]) if k in val else rep(np.repeat(ctx[e, keys.index(k)][:, None], S, 1)); d[k] = v; ev[ren.get(k, k)] = v
        C = ef.mean_cov(d, K=Kf, chunk=50000).reshape(ne, S, nc, 7, 7); p = clf.prob(ev).reshape(ne, S, nc)
        Cxx, Cxn, Cnn = C[..., :2, :2], C[..., :2, 2:], C[..., 2:, 2:] + 1e-12 * np.eye(5); Cni = np.linalg.inv(Cnn); A_ = Cxn @ Cni
        dn = (nuhat[e][:, None, None, :] - nus[:, :, None, :]); shift = np.einsum("escij,escj->esci", A_, dn); Cc = Cxx - A_ @ np.swapaxes(Cxn, -1, -2)
        lnN5 = -0.5 * np.einsum("esci,escij,escj->esc", dn, Cni, dn) - 0.5 * np.linalg.slogdet(2 * np.pi * Cnn)[1]
        if xonly: shift = 0 * shift; Cc = Cxx; lnN5 = 0 * lnN5
        szc = np.sqrt(np.clip(Cc[..., 0, 0], 1e-30, None)); smc = np.sqrt(np.clip(Cc[..., 1, 1], 1e-30, None)); rhoc = np.clip(Cc[..., 0, 1] / (szc * smc), -.99, .99)
        F = np.stack([shift[..., 0], shift[..., 1], np.log(szc), np.log(smc), rhoc, lnN5, p], 0).reshape(7, ne, S, ncl, ncz)
        Ff = torch.einsum("fi,kesij,gj->kesfg", Il, torch.tensor(F, dtype=torch.float32, device=dev), Iz).reshape(7, ne, S, ng)
        shz, shm, lsz, lsm, rho, ln5, pp = Ff
        sz = torch.maximum(torch.exp(lsz), 0.5 * zr * gz[None, None]); sm = torch.exp(lsm).clamp_min(0.5 * dl); rho = rho.clamp(-.99, .99)
        zo = torch.tensor(hat7[e, 0], dtype=torch.float32, device=dev)[:, None, None]; mo = torch.tensor(hat7[e, 1], dtype=torch.float32, device=dev)[:, None, None]
        dz = (zo - gz[None, None] - shz) / sz; dm = (mo - (gl[None, None] - 6) - shm) / sm; q = (dz * dz - 2 * rho * dz * dm + dm * dm) / (1 - rho * rho)
        lt = torch.log(pp.clamp(1e-30, 1)) + ln5 - 0.5 * q - torch.log(2 * np.pi * sz * sm * torch.sqrt(1 - rho * rho)) - torch.tensor(lnq, dtype=torch.float32, device=dev)[:, :, None]
        lk = torch.logsumexp(lt, 1); K[e] = torch.exp(lk - lk.max(1, keepdim=True).values)
    class _L: pass
    L = _L(); L.K = K; L.pdet = True; L.Wg = torch.tensor(pop.W, dtype=torch.float64, device=dev); return L

def build_pmarg(S, cgC=(21, 21), pg=(41, 121), Kf=8):
    """x-only nuisance-marginalised kernel, nuisances from the PRIOR (the exact likelihood of xhat alone; nuhat is not used):
         K_i(g) = 1/S sum_s p_det(g, nu_s, ctx_i) N2(xhat_i; g, Cxx(g, nu_s, ctx_i)),   (nu_s, alpha_s, beta_s) ~ prior,
       Cxx on a cgC (lgM, ln z) grid with Kf error-flow samples (smooth in g), p_det on a finer pg grid (cheap, steep in z); both interpolated to the likelihood grid."""
    ef = ErrorFlow(sv, dev); clf = TDEClassifier(sv, dev); rng = np.random.default_rng([98, a.seed]); ren = dict(ra="ra_rad", dec="dec_rad", t0="t0_mjd_transient")
    gl = torch.tensor(pop.lgM, dtype=torch.float32, device=dev); gz = torch.tensor(pop.z, dtype=torch.float32, device=dev); ng = len(gl)
    dl = float(np.diff(np.unique(pop.lgM))[0]); zr = float(np.exp(np.diff(np.log(np.unique(pop.z)))[0]) - 1); ul, uz = np.unique(pop.lgM), np.log(np.unique(pop.z))
    def grid(nl, nz):
        mg = np.linspace(4, 7, nl); zg = np.exp(np.linspace(np.log(1e-3), np.log(zmax), nz)); G = [v.reshape(-1) for v in np.meshgrid(mg, zg, indexing="ij")]
        return G, torch.tensor(interp_matrix(mg, ul), dtype=torch.float32, device=dev), torch.tensor(interp_matrix(np.log(zg), uz), dtype=torch.float32, device=dev)
    (Cm, Cz), CIl, CIz = grid(*cgC); (Pm, Pz), PIl, PIz = grid(*pg); ncC, ncP = len(Cm), len(Pm)
    hat7 = M["hat7"]; K = torch.empty((n, ng), dtype=torch.float32, device=dev); E = max(1, int(4e7 // (S * ng)))
    for s0 in range(0, n, E):
        e = np.arange(s0, min(s0 + E, n)); ne = len(e)
        val = dict(eta=10 ** rng.uniform(-3, -1, (ne, S)), tvisc=10 ** rng.uniform(0, np.log10(30.), (ne, S)), bb=rng.uniform(0, 2, (ne, S)), rph0=10 ** rng.uniform(-4, 4, (ne, S)),
                   lphoto=rng.uniform(0, 2, (ne, S)), alpha=np.exp(rng.uniform(np.log(.01), np.log(.1), (ne, S))), beta=rng.uniform(1.001, 30, (ne, S)))
        def ctxs(Gm, Gz, nc):
            rep = lambda v: np.repeat(v.reshape(ne, S, 1), nc, 2).reshape(-1); d = dict(lgM=np.tile(Gm, ne * S), z=np.tile(Gz, ne * S))
            for k in keys: d[k] = rep(val[k]) if k in val else rep(np.repeat(ctx[e, keys.index(k)][:, None], S, 1))
            return d
        d = ctxs(Cm, Cz, ncC); C = ef.mean_cov(d, K=Kf, chunk=50000).reshape(ne, S, *cgC, 7, 7)
        szc, smc = np.sqrt(C[..., 0, 0]), np.sqrt(C[..., 1, 1]); FC = torch.tensor(np.stack([np.log(szc), np.log(smc), np.clip(C[..., 0, 1] / (szc * smc), -.99, .99)]), dtype=torch.float32, device=dev)
        lsz, lsm, rho = torch.einsum("fi,kesij,gj->kesfg", CIl, FC, CIz).reshape(3, ne, S, ng)
        d = ctxs(Pm, Pz, ncP); ev = {ren.get(k, k): v for k, v in d.items() if k not in ("lgM", "z")}; ev["lgMBH"] = d["lgM"]; ev["z_gal"] = d["z"]
        p = torch.tensor(clf.prob(ev).reshape(ne, S, *pg), dtype=torch.float32, device=dev); pp = torch.einsum("fi,esij,gj->esfg", PIl, p, PIz).reshape(ne, S, ng)
        sz = torch.maximum(torch.exp(lsz), 0.5 * zr * gz[None, None]); sm = torch.exp(lsm).clamp_min(0.5 * dl); rho = rho.clamp(-.99, .99)
        zo = torch.tensor(hat7[e, 0], dtype=torch.float32, device=dev)[:, None, None]; mo = torch.tensor(hat7[e, 1], dtype=torch.float32, device=dev)[:, None, None]
        dz = (zo - gz[None, None]) / sz; dm = (mo - (gl[None, None] - 6)) / sm; q = (dz * dz - 2 * rho * dz * dm + dm * dm) / (1 - rho * rho)
        lt = torch.log(pp.clamp(1e-30, 1)) - 0.5 * q - torch.log(2 * np.pi * sz * sm * torch.sqrt(1 - rho * rho))
        lk = torch.logsumexp(lt, 1); K[e] = torch.exp(lk - lk.max(1, keepdim=True).values)
    class _L: pass
    L = _L(); L.K = K; L.pdet = True; L.Wg = torch.tensor(pop.W, dtype=torch.float64, device=dev); return L

# Lambda points: truth and truth +- h_k (central differences; delta in log)
lo_b = np.array([PRIOR_BOX[k][0] for k in LAMBDA_NAMES]); hi_b = np.array([PRIOR_BOX[k][1] for k in LAMBDA_NAMES]); h = 0.01 * (hi_b - lo_b)
pts = [lam_t.copy()]; dx = np.zeros(6)
for k in range(6):
    up, dn = lam_t.copy(), lam_t.copy()
    if LAMBDA_NAMES[k] == "delta": up[k] *= 1.02; dn[k] /= 1.02; dx[k] = np.log(up[k]) - np.log(dn[k])   # derivative w.r.t. ln delta
    else: up[k] = min(up[k] + h[k], hi_b[k]); dn[k] = max(dn[k] - h[k], lo_b[k]); dx[k] = up[k] - dn[k]
    pts += [up, dn]
pts = np.array(pts)

@torch.no_grad()
def per_event_lnl(L):
    pw = torch.exp(pop.logp_batch(pts)); alpha = (pw * pop.WP[None]).sum(1)
    w = pw * (L.Wg[None] if getattr(L, "pdet", False) else pop.WP[None])
    return (torch.log((L.K @ w.float().T).double().clamp_min(1e-300)) - torch.log(alpha)[None]).cpu().numpy()   # (n, 13)

res = dict(lam_true=lam_t, n=n, dx=dx, obs=obs, truth=M["truth"], sig_lgM=np.sqrt(cov_true[:, 0, 0]), sig_z=np.sqrt(cov_true[:, 1, 1]))
tab_t = pd_t = None
for v in a.variants.split(","):
    if v == "table_obs": L = TDELikelihood(pop, obs, cov, covtab=covtab_obs())
    elif v == "oracle": L = TDELikelihood(pop, obs, cov_true)
    elif v.startswith("pmarg"):
        o = v.split("+")[1:]; gi = lambda c, dflt: tuple(int(t) for t in [x for x in o if x.startswith(c)][0][1:].split(".")) if any(x.startswith(c) for x in o) else dflt
        L = build_pmarg(gi("S", (16,))[0], cgC=gi("c", (21, 21)), pg=gi("p", (41, 121)), Kf=gi("k", (8,))[0])
    elif v.split("+")[0] in ("marg", "marg_true"):
        o = v.split("+")[1:]; g = [x for x in o if x.startswith("g")]; k = [x for x in o if x.startswith("k")]
        L = build_marg("true" if v.startswith("marg_true") else "obs", xonly="x" in o, cg=tuple(int(t) for t in g[0][1:].split(".")) if g else (21, 31), Kf=int(k[0][1:]) if k else None)
    elif v in ("table_true", "exact_true"):
        tab_t = tab_t if tab_t is not None else covtab_true()
        if v == "exact_true": pd_t = pd_t if pd_t is not None else pdet_true()
        L = TDELikelihood(pop, obs, cov, covtab=tab_t, pdet=pd_t if v == "exact_true" else None)
    l = per_event_lnl(L); res[f"s_{v}"] = (l[:, 1::2] - l[:, 2::2]) / dx[None]; res[f"lnl_{v}"] = l[:, 0]
    print(f"{v}: done ({time.time()-t0:.0f}s); summed score {res[f's_{v}'].sum(0).round(1)}", flush=True); del L; torch.cuda.empty_cache() if dev.startswith("cuda") else None
os.makedirs(os.path.dirname(a.out), exist_ok=True); np.savez(a.out, **res); print("saved", a.out, f"{time.time()-t0:.0f}s")
