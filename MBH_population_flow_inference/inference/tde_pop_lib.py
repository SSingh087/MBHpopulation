"""tde_pop_lib.py -- pieces of the TDE population-inference likelihood (stage 5).

Per-event likelihood (rate marginalised, i.e. shape only):
    l_i(Lambda) = [ int p(lgM,z|Lambda) P(lgM,z) N((lgM,z)_hat_i ; (lgM,z), C_i) dlgM dz ] / alpha(Lambda),   alpha = int p P
    ln L(Lambda) = sum_i ln l_i
p = flow density, P = classifier detection probability marginalised over the nuisance parameters (soft: P = mean p_clf), both on the fixed
(lgM, ln z) grid of the selection-function validation (simulations/sf/tde_grid_<survey>.npz, bilinearly interpolated onto a grid twice as fine).
The Gaussian kernels depend on the data only, so they are computed ONCE; one Lambda evaluation = one flow pass over the grid + one mat-vec.
C_i = the (lgM, z) block of the event's Fisher posterior covariance, from the error flow conditioned on the noisy estimate.
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in (f"{ROOT}/flow", f"{ROOT}/src", f"{ROOT}/detectability/fisher"): sys.path.insert(0, p)
DATA = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"
from priors import LAMBDA_NAMES, PRIOR_BOX, FIDUCIAL
from common import LamScaler
from diagnostics import load_flow
from flows import ConditionalFlow

ZMAX = {"ZTF": 0.5, "LSST": 4.0}
NP = 7; TRI = np.tril_indices(NP, -1)


def lam_array(lam):
    return np.array([lam[k] for k in LAMBDA_NAMES], dtype=np.float32)


def taper(lgM, z, zmax, wl=0.4, wz=0.1):
    """smooth edge fall-off inside the (lgM, ln z) box: 0 at the edge, 1 beyond wl dex (lgM in [4,7]) / wz of the ln z range; smoothstep. Diagnostic (TDE_TAPER=1 in the likelihood, --taper in the mock)."""
    ss = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
    u = (np.log(np.asarray(z, float)) - np.log(1e-3)) / (np.log(zmax) - np.log(1e-3)); lg = np.asarray(lgM, float)
    return ss((lg - 4) / wl) * ss((7 - lg) / wl) * ss(u / wz) * ss((1 - u) / wz)


class TDEPopulation:
    """flow density p(lgM,z|Lambda) and detection map P(lgM,z) on the fixed integration grid."""
    def __init__(self, survey, device="cpu", soft=True, refine=2):
        from scipy.interpolate import RegularGridInterpolator
        self.survey, self.dev = survey, torch.device(device); zmax = ZMAX[survey]
        self.flow, xt, _ = load_flow(f"{os.environ.get('EMRI_FLOW_ROOT', DATA)}/models/flow_tde_best/best.pt", self.dev); self.xt = xt
        self.LO, self.HI, self.STD, self.EPS = xt.lo.to(self.dev), xt.hi.to(self.dev), xt.std.to(self.dev), xt.EPS
        g = np.load(f"{DATA}/simulations/sf/tde_grid_{survey}.npz"); lgc, zc = g["lgc"], g["zc"]; nl, nz = refine * len(lgc), refine * len(zc)
        P = g["Psoft" if soft else "Pcut"]
        f = RegularGridInterpolator((lgc, np.log(zc)), P, bounds_error=False, fill_value=None)
        lgf = np.linspace(4, 7, nl + 1); zlf = np.linspace(np.log(1e-3), np.log(zmax), nz + 1)
        Gl, Gz = np.meshgrid(0.5 * (lgf[1:] + lgf[:-1]), np.exp(0.5 * (zlf[1:] + zlf[:-1])), indexing="ij")
        self.W = (np.diff(lgf)[:, None] * (Gz * np.diff(zlf)[None, :])).reshape(-1)
        self.lgM, self.z = Gl.reshape(-1), Gz.reshape(-1)
        self.P = np.clip(f(np.stack([Gl.reshape(-1), np.log(Gz.reshape(-1))], 1)), 0, 1)
        if os.environ.get("TDE_TAPER") == "1": self.P = self.P * taper(self.lgM, self.z, zmax)
        if os.environ.get("TDE_NOSEL") == "1": self.P = np.ones_like(self.P)   # diagnostic: selection function = 1 (pair with make_tde_mock.py --no_selection)
        self.pts = torch.tensor(np.stack([self.lgM, self.z], 1), dtype=torch.float32, device=self.dev)
        self.WP = torch.tensor(self.W * self.P, dtype=torch.float64, device=self.dev)
        self.scaler = LamScaler()

    @torch.no_grad()
    def logp(self, lam):
        """log p(lgM, z | Lambda) at the grid points (lam: array of the 6 hyper-parameters)"""
        ls = self.scaler.forward(torch.tensor(np.asarray(lam, np.float32)[None])).to(self.dev)
        x = self.pts; u = self.xt.forward(x); t = ((x - self.LO) / (self.HI - self.LO)).clamp(self.EPS, 1 - self.EPS)
        return (self.flow.log_prob(u, ls.expand(len(x), -1)) + (-torch.log(self.STD) - torch.log(t * (1 - t)) - torch.log(self.HI - self.LO)).sum(1)).double()

    @torch.no_grad()
    def logp_batch(self, lams):
        """log p on the grid for B hyper-parameter vectors at once -> (B, n_grid)"""
        lams = np.asarray(lams, np.float32).reshape(-1, 6); B, n = len(lams), len(self.pts)
        ls = self.scaler.forward(torch.tensor(lams)).to(self.dev).repeat_interleave(n, 0); x = self.pts.repeat(B, 1)
        u = self.xt.forward(x); t = ((x - self.LO) / (self.HI - self.LO)).clamp(self.EPS, 1 - self.EPS)
        return (self.flow.log_prob(u, ls) + (-torch.log(self.STD) - torch.log(t * (1 - t)) - torch.log(self.HI - self.LO)).sum(1)).double().reshape(B, n)

    @torch.no_grad()
    def weights(self, lam):
        """w_g = p(g|Lambda) P(g) W_g on the grid; alpha = sum_g w_g"""
        return torch.exp(self.logp(lam)) * self.WP


class ErrorFlow:
    """Fisher-error flow of one survey: event parameters -> sampled 7x7 posterior covariance (order z, lgM6, eta, tvisc, bb, rph0, lphoto)."""
    def __init__(self, survey, device="cpu", name="tde_fisher_flow_big"):
        self.dev = torch.device(device)
        ck = torch.load(f"{DATA}/models/detectability/{name}_{survey}/best.pt", map_location=self.dev, weights_only=False); c = ck["cfg"]
        self.flow = ConditionalFlow(c["d"], c["ctx_dim"], n_layers=c["n_layers"], hidden=c["hidden"], K=c["K"], tail=c["tail"], ctx_hidden=c["ctx_hidden"]).to(self.dev)
        self.flow.load_state_dict(ck["model"]); self.flow.eval()
        self.cm, self.cs, self.ym, self.ys = ck["ctx_mean"], ck["ctx_std"], ck["y_mean"], ck["y_std"]; self.t0min, self.trange = ck["t0min"], ck["trange"]

    @staticmethod
    def decode(y):
        sig = np.exp(y[:, :NP]); L = np.zeros((len(y), NP, NP)); L[:, TRI[0], TRI[1]] = y[:, NP:]
        for i in range(NP):
            off = np.linalg.norm(L[:, i, :i], axis=1); s = np.where(off > 0.999, 0.999 / np.maximum(off, 1e-12), 1.0); L[:, i, :i] *= s[:, None]
            L[:, i, i] = np.sqrt(1 - np.linalg.norm(L[:, i, :i], axis=1) ** 2)
        R = L @ L.transpose(0, 2, 1); return R * sig[:, :, None] * sig[:, None, :]

    def context(self, d):
        return np.stack([d["lgM"], d["z"], np.log10(d["eta"]), np.log10(d["tvisc"]), d["bb"], np.log10(d["rph0"]), d["lphoto"], np.log10(d["alpha"]), d["beta"],
                         np.sin(d["ra"]), np.cos(d["ra"]), d["dec"], (d["t0"] - self.t0min) / self.trange], 1)

    @torch.no_grad()
    def sample_cov(self, d, gen=None, chunk=20000):
        c = self.context(d); out = []
        for s in range(0, len(c), chunk):
            x = torch.tensor((c[s:s + chunk] - self.cm) / self.cs, dtype=torch.float32, device=self.dev)
            y = self.flow.sample(x).cpu().numpy().astype(np.float64) * self.ys + self.ym; out.append(self.decode(y))
        return np.concatenate(out)

    @torch.no_grad()
    def mean_cov(self, d, K=32, chunk=2000):
        """deterministic covariance: average the encoded targets (log sigma, Cholesky entries) over K samples of the error flow, then decode (removes the flow's conditional sampling scatter)"""
        c = self.context(d); out = []
        for s in range(0, len(c), chunk):
            x = torch.tensor((c[s:s + chunk] - self.cm) / self.cs, dtype=torch.float32, device=self.dev)
            y = torch.stack([self.flow.sample(x) for _ in range(K)], 0).mean(0).cpu().numpy().astype(np.float64) * self.ys + self.ym; out.append(self.decode(y))
        return np.concatenate(out)


def interp_matrix(xc, xf):
    """linear-interpolation matrix (len(xf), len(xc)) from the coarse axis xc to the fine axis xf"""
    A = np.zeros((len(xf), len(xc))); j = np.clip(np.searchsorted(xc, xf) - 1, 0, len(xc) - 2); t = np.clip((xf - xc[j]) / (xc[j + 1] - xc[j]), 0, 1)
    A[np.arange(len(xf)), j] = 1 - t; A[np.arange(len(xf)), j + 1] = t; return A


def trunc_norm(cov, mg, zg, box, nq=48):
    """Z_i(x) = P(noise lands inside the box | true source at x), noise ~ N(0, cov_i) in (lgM, z).  cov (n,2,2) torch (device), mg (nm,) and zg (nz,) source positions, box=(m_lo,m_hi,z_lo,z_hi).
    1-D Gauss-Legendre over the lgM noise (in units of sigma_lgM) times the conditional z normal CDF.  returns (n, nm, nz)"""
    from torch.special import ndtr
    dev = cov.device; dt = cov.dtype; m_lo, m_hi, z_lo, z_hi = box
    s1 = cov[:, 0, 0].sqrt(); s2 = cov[:, 1, 1].sqrt(); rho = (cov[:, 0, 1] / (s1 * s2)).clamp(-0.999, 0.999); sc = s2 * (1 - rho ** 2).sqrt()
    t, w = np.polynomial.legendre.leggauss(nq); t = torch.tensor(t, dtype=dt, device=dev); w = torch.tensor(w, dtype=dt, device=dev)
    m = torch.tensor(mg, dtype=dt, device=dev); z0 = torch.tensor(zg, dtype=dt, device=dev)
    a = ((m_lo - m)[None] / s1[:, None]).clamp(min=-8.0); b = ((m_hi - m)[None] / s1[:, None]).clamp(max=8.0); b = torch.maximum(b, a)       # (n, nm)
    u = 0.5 * (b + a)[..., None] + 0.5 * (b - a)[..., None] * t                                                                          # (n, nm, nq)
    phi = torch.exp(-0.5 * u ** 2) / np.sqrt(2 * np.pi)
    arg_c = z0[None, None, :, None] + (rho * s2)[:, None, None, None] * u[:, :, None, :]                                                # conditional mean of z  (n, nm, nz, nq)
    P = ndtr((z_hi - arg_c) / sc[:, None, None, None]) - ndtr((z_lo - arg_c) / sc[:, None, None, None])
    return (0.5 * (b - a)[:, :, None] * ((w * phi)[:, :, None, :] * P).sum(-1))


class TDELikelihood:
    """ln L(Lambda) for a catalogue obs (n,2)=(lgM_hat, z_hat), cov (n,2,2) in the same order.  Kernels precomputed once (float32 on the device)."""
    def __init__(self, pop, obs, cov, min_sigma_cells=0.5, box=None, covtab=None, pdet=None):
        self.pop = pop; dev = pop.dev; n = len(obs)
        dl = np.diff(np.unique(pop.lgM))[0]; zr = np.exp(np.diff(np.log(np.unique(pop.z)))[0]) - 1.0     # grid spacing in lgM and relative in z
        if covtab is not None:
            self._init_het(pop, obs, covtab, min_sigma_cells, pdet); return
        cov = cov.copy()
        # kernels thinner than min_sigma_cells grid cells (in ANY direction, including a near-degenerate correlated ridge) would alias on the grid: floor the eigenvalues of the
        # covariance in units of the local cell size (dl in lgM, zr*z in z)
        sc = np.stack([np.full(n, dl), zr * np.maximum(obs[:, 1], 1e-3)], 1); Cs = cov / (sc[:, :, None] * sc[:, None, :]); w, V = np.linalg.eigh(Cs)
        self.n_floored = int((w[:, 0] < min_sigma_cells ** 2).sum()); w = np.maximum(w, min_sigma_cells ** 2)
        cov = np.einsum("nij,nj,nkj->nik", V, w, V) * (sc[:, :, None] * sc[:, None, :])
        # kernels built on the device in chunks of events, stored once as float32 (n_events x n_grid; ~5.5 GB for 18,000 events on the 76,800-point grid)
        inv = np.linalg.inv(cov); det = np.linalg.det(cov); ng = len(pop.lgM)
        gl = torch.tensor(pop.lgM, dtype=torch.float32, device=dev); gz = torch.tensor(pop.z, dtype=torch.float32, device=dev); W = torch.tensor(pop.W, dtype=torch.float32, device=dev)
        t32 = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)[:, None]
        self.K = torch.empty((n, ng), dtype=torch.float32, device=dev); self.mass_in_grid = np.empty(n)
        if box is not None:
            mg = np.linspace(box[0], box[1], 31); zgc = np.exp(np.linspace(np.log(box[2]), np.log(box[3]), 25))
            Il = torch.tensor(interp_matrix(mg, np.unique(pop.lgM)), dtype=torch.float32, device=dev); Iz = torch.tensor(interp_matrix(np.log(zgc), np.log(np.unique(pop.z))), dtype=torch.float32, device=dev)
        for s in range(0, n, 500):
            e = slice(s, min(s + 500, n)); dx = gl[None] - t32(obs[e, 0]); dz = gz[None] - t32(obs[e, 1])
            q = t32(inv[e, 0, 0]) * dx * dx + 2 * t32(inv[e, 0, 1]) * dx * dz + t32(inv[e, 1, 1]) * dz * dz
            self.K[e] = torch.exp(-0.5 * q) / (2 * np.pi * t32(np.sqrt(det[e])))
            if box is not None:      # truncation-aware: divide by Z_i(x) = P(the observed value can land inside the box | source at x), interpolated from a coarse source grid
                Zc = trunc_norm(torch.tensor(cov[e], dtype=torch.float32, device=dev), mg, zgc, box).clamp_min(1e-3)
                Zf = torch.einsum("fi,nij,gj->nfg", Il, Zc, Iz).reshape(Zc.shape[0], -1); self.K[e] /= Zf.clamp_min(1e-3)
            self.mass_in_grid[e] = (self.K[e] @ W).cpu().numpy()          # fraction of each kernel inside the grid (diagnostic; <1 near the edges)
        self.n = n


    def _init_het(self, pop, obs, covtab, floor, pdet=None):
        """kernel K_i(g) = N(obs_i; g, C_i(g)): the covariance is evaluated at the SOURCE cell g (interpolated from the coarse table in log sigma / rho), as in the generating process"""
        dev = pop.dev; n = len(obs); sm, sz, rho = covtab; zmax = float(pop.z.max()) if False else ZMAX[pop.survey]
        dl = np.diff(np.unique(pop.lgM))[0]; zr = np.exp(np.diff(np.log(np.unique(pop.z)))[0]) - 1.0
        mg = np.linspace(4, 7, sm.shape[1]); zgc = np.exp(np.linspace(np.log(1e-3), np.log(zmax), sm.shape[2]))
        Il = torch.tensor(interp_matrix(mg, np.unique(pop.lgM)), dtype=torch.float32, device=dev); Iz = torch.tensor(interp_matrix(np.log(zgc), np.log(np.unique(pop.z))), dtype=torch.float32, device=dev)
        gl = torch.tensor(pop.lgM, dtype=torch.float32, device=dev); gz = torch.tensor(pop.z, dtype=torch.float32, device=dev); W = torch.tensor(pop.W, dtype=torch.float32, device=dev); ng = len(gl)
        t32 = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)[:, None]
        self.pdet = pdet is not None; self.Wg = torch.tensor(pop.W, dtype=torch.float64, device=dev)
        if pdet is not None:
            Ip = torch.tensor(interp_matrix(np.linspace(4, 7, pdet.shape[1]), np.unique(pop.lgM)), dtype=torch.float32, device=dev); Iq = torch.tensor(interp_matrix(np.log(np.exp(np.linspace(np.log(1e-3), np.log(ZMAX[pop.survey]), pdet.shape[2]))), np.log(np.unique(pop.z))), dtype=torch.float32, device=dev)
        self.K = torch.empty((n, ng), dtype=torch.float32, device=dev); self.mass_in_grid = np.empty(n); self.n_floored = 0; self.n = n
        evt = torch.tensor(taper(gl.cpu().numpy(), gz.cpu().numpy(), ZMAX[pop.survey]), dtype=torch.float32, device=dev) if os.environ.get("TDE_EVTAPER") == "1" else None   # diagnostic: taper each EVENT's kernel (its posterior over true lgM, z) at the box edge; population weights untouched
        for s in range(0, n, 250):
            e = slice(s, min(s + 250, n)); itp = lambda a: torch.einsum("fi,nij,gj->nfg", Il, t32_3(a[e]), Iz).reshape(len(a[e]), -1)
            t32_3 = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
            Sm = torch.exp(itp(np.log(sm))).clamp_min(floor * dl); Sz = torch.exp(itp(np.log(sz))).clamp_min(floor * zr * gz[None]); R = itp(rho).clamp(-0.99, 0.99)
            dx = (gl[None] - t32(obs[e, 0])) / Sm; dz = (gz[None] - t32(obs[e, 1])) / Sz
            q = (dx * dx - 2 * R * dx * dz + dz * dz) / (1 - R * R)
            self.K[e] = torch.exp(-0.5 * q) / (2 * np.pi * Sm * Sz * torch.sqrt(1 - R * R)); self.mass_in_grid[e] = (self.K[e] @ W).cpu().numpy()
            if pdet is not None:      # event-specific detection probability Pdet(x | this event's nuisances) replaces the nuisance-averaged P(x) in the numerator
                self.K[e] *= torch.einsum("fi,nij,gj->nfg", Ip, torch.tensor(pdet[e], dtype=torch.float32, device=dev), Iq).reshape(len(pdet[e]), -1).clamp(0, 1)

        if evt is not None: self.K *= evt[None]

    @torch.no_grad()
    def loglike_batch(self, lams, block=2):
        out = []
        for s in range(0, len(lams), block):
            pw = torch.exp(self.pop.logp_batch(lams[s:s + block])); w = pw * self.pop.WP[None]; alpha = w.sum(1)
            if getattr(self, "pdet", False): w = pw * self.Wg[None]          # P(x) already inside K as Pdet(x | event nuisances)
            num = (self.K @ w.float().T).double()                                   # (n_events, B)
            out.append((torch.log(num.clamp_min(1e-300)) - torch.log(alpha)[None]).sum(0))
        return torch.cat(out).cpu().numpy()

    @torch.no_grad()
    def loglike(self, lam):
        w = self.pop.weights(lam); alpha = w.sum()
        num = (self.K @ w.float()).double()
        return (torch.log(num.clamp_min(1e-300)) - torch.log(alpha)).sum().item(), alpha.item()


def pmarg_kernel(pop, M, S, seed, cgC=(21, 21), pg=(41, 121), Kf=8, dev=None):
    """x-only nuisance-marginalised kernel, nuisances from the PRIOR (the exact likelihood of xhat alone; nuhat is not used):
         K_i(g) = 1/S sum_s p_det(g, nu_s, ctx_i) N2(xhat_i; g, Cxx(g, nu_s, ctx_i)),   (nu_s, alpha_s, beta_s) ~ prior,
       Cxx on a cgC (lgM, ln z) grid with Kf error-flow samples (smooth in g), p_det on a finer pg grid (cheap, steep in z); both interpolated to the likelihood grid."""
    from tde_classifier import TDEClassifier
    ev_ = lambda k, d: tuple(int(t) for t in os.environ[k].replace(":", ",").split(",")) if os.environ.get(k) else d       # diagnostic overrides: PMARG_CG (Cxx grid), PMARG_PG (p_det grid), PMARG_KF (flow samples)
    cgC = ev_("PMARG_CG", cgC); pg = ev_("PMARG_PG", pg); Kf = ev_("PMARG_KF", (Kf,))[0]
    dev = dev or pop.dev; sv = pop.survey; zmax = ZMAX[sv]; keys = [str(k) for k in M["ctx_keys"]]; ctx = M["ctx"]; n = len(ctx)
    ef = ErrorFlow(sv, dev); clf = TDEClassifier(sv, dev); rng = np.random.default_rng([98, seed]); ren = dict(ra="ra_rad", dec="dec_rad", t0="t0_mjd_transient")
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
        d = ctxs(Cm, Cz, ncC); C = ef.mean_cov(d, K=Kf, chunk=int(os.environ.get("PMARG_CHUNK", 50000))).reshape(ne, S, *cgC, 7, 7)
        szc, smc = np.sqrt(C[..., 0, 0]), np.sqrt(C[..., 1, 1]); FC = torch.tensor(np.stack([np.log(szc), np.log(smc), np.clip(C[..., 0, 1] / (szc * smc), -.99, .99)]), dtype=torch.float32, device=dev)
        lsz, lsm, rho = torch.einsum("fi,kesij,gj->kesfg", CIl, FC, CIz).reshape(3, ne, S, ng)
        d = ctxs(Pm, Pz, ncP); ev = {ren.get(k, k): v for k, v in d.items() if k not in ("lgM", "z")}; ev["lgMBH"] = d["lgM"]; ev["z_gal"] = d["z"]
        pr = np.concatenate([clf.prob({k: v[i:i + 2000000] for k, v in ev.items()}) for i in range(0, len(ev['lgMBH']), 2000000)]); p = torch.tensor(pr.reshape(ne, S, *pg), dtype=torch.float32, device=dev); pp = torch.einsum("fi,esij,gj->esfg", PIl, p, PIz).reshape(ne, S, ng)
        sz = torch.maximum(torch.exp(lsz), 0.5 * zr * gz[None, None]); sm = torch.exp(lsm).clamp_min(0.5 * dl); rho = rho.clamp(-.99, .99)
        zo = torch.tensor(hat7[e, 0], dtype=torch.float32, device=dev)[:, None, None]; mo = torch.tensor(hat7[e, 1], dtype=torch.float32, device=dev)[:, None, None]
        dz = (zo - gz[None, None]) / sz; dm = (mo - (gl[None, None] - 6)) / sm; q = (dz * dz - 2 * rho * dz * dm + dm * dm) / (1 - rho * rho)
        lt = torch.log(pp.clamp(1e-30, 1)) - 0.5 * q - torch.log(2 * np.pi * sz * sm * torch.sqrt(1 - rho * rho))
        lk = torch.logsumexp(lt, 1); K[e] = torch.exp(lk - lk.max(1, keepdim=True).values)
    return K


class KernelLikelihood(TDELikelihood):
    """likelihood from a precomputed kernel matrix K (n_events, n_grid) that already contains the detection probability p_det(g, nu) (nuisance-marginalised kernel)"""
    def __init__(self, pop, K):
        self.pop = pop; self.K = K; self.n = len(K); self.pdet = True; self.Wg = torch.tensor(pop.W, dtype=torch.float64, device=pop.dev)
