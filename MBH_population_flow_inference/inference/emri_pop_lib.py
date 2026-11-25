"""emri_pop_lib.py -- EMRI population-inference likelihood (stage 5), extended (Poisson) form.

Observed per detected event: (lgM_hat, a_hat, z_hat) with a 3x3 covariance C_i (Fisher errors from the EMRI error flow, scaled to the event's network SNR; e_plunge is not
observed -> marginalised; its (e0) information is NOT used, i.e. conservative).
    ln L(Lambda) = sum_i ln[ Lambda_tot(Lambda) * num_i(Lambda) ] - Lambda_tot(Lambda) * alpha(Lambda),
    num_i = int p(x|Lambda) P_det(x) N((lgM,a,z)_hat_i ; (lgM,a,z), C_i) dx,   alpha = int p(x|Lambda) P_det(x) dx          (x = lgM, a, z, e_plunge)
Both integrals use the fixed-points importance table (simulations/sf/table_m19.npz: x_j ~ q, P_j = detection probability marginalised over nuisance draws):
    alpha = mean_j p(x_j|Lambda) P_j / q_j,    num_i = mean_j p(x_j|Lambda) P_j K_i(x_j) / q_j.
(P_j does not depend on the scenario; q is a valid proposal for any scenario flow as long as it covers the support -- check n_eff.)
Lambda_tot(Lambda): MLP emulator of ln Lambda_tot fitted to the per-universe totals of the scenario's consolidated training set (meta.npz).
"""
import os, sys, glob, json
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for p in (f"{ROOT}/flow", f"{ROOT}/src", f"{ROOT}/detectability", f"{ROOT}/detectability/fisher"): sys.path.insert(0, p)
DATA = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"
from priors import LAMBDA_NAMES, PRIOR_BOX, FIDUCIAL
from common import LamScaler
from flows import ConditionalFlow

NP = 14; TRI = np.tril_indices(NP, -1)
lam_array = lambda lam: np.array([lam[k] for k in LAMBDA_NAMES], dtype=np.float32)
FLOW_ROOT = lambda: os.environ.get("EMRI_FLOW_ROOT", DATA)


class LamTotEmulator:
    """ln Lambda_tot(Lambda): MLP on the scaled hyper-parameters, fitted to the scenario's 10,000 training universes (cached next to the flow)."""
    def __init__(self, device="cpu", force=False):
        self.dev = torch.device(device); self.sc = LamScaler(); path = f"{FLOW_ROOT()}/models/lamtot_emulator.pt"
        if force or not os.path.exists(path): self.fit(path)
        ck = torch.load(path, map_location=self.dev, weights_only=False); self.net = self._net(ck["hidden"]).to(self.dev); self.net.load_state_dict(ck["state"]); self.net.eval(); self.rms = ck["rms"]

    @staticmethod
    def _net(h): return nn.Sequential(nn.Linear(6, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    @torch.enable_grad()
    def fit(self, path, hidden=64, epochs=4000):
        m = np.load(f"{FLOW_ROOT()}/simulations/consolidated/meta.npz", allow_pickle=True); lam = torch.tensor(m["lam"], dtype=torch.float32); y = torch.tensor(np.log(m["Lambda_tot"]), dtype=torch.float32)
        x = self.sc.forward(lam); n = len(x); perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)); nv = n // 10; iv, it = perm[:nv], perm[nv:]
        net = self._net(hidden); opt = torch.optim.Adam(net.parameters(), 3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); ym, ys = y[it].mean(), y[it].std()
        for ep in range(epochs):
            loss = ((net(x[it]).squeeze(1) * ys + ym - y[it]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad(): rms = float(((net(x[iv]).squeeze(1) * ys + ym - y[iv]) ** 2).mean().sqrt())
        # fold the standardisation into the last layer so the emulator returns ln Lambda_tot directly
        with torch.no_grad(): net[-1].weight.mul_(ys); net[-1].bias.mul_(ys).add_(ym)
        torch.save(dict(state=net.state_dict(), hidden=hidden, rms=rms), path); print(f"Lambda_tot emulator fitted: validation rms in ln Lambda_tot {rms:.4f} (n={n})", flush=True)

    @torch.no_grad()
    def lntot(self, lams): return self.net(self.sc.forward(torch.tensor(np.asarray(lams, np.float32).reshape(-1, 6))).to(self.dev)).squeeze(1).double()


class EMRIErrorFlow:
    """EMRI Fisher-error flow: event parameters -> 14x14 covariance at network SNR 100 in natural coordinates (ln M, ln mu, a, ln p0, e0, Y0, ln dist, ...)."""
    def __init__(self, name="emri_fisher_flow_lc", device="cpu"):
        self.dev = torch.device(device); ck = torch.load(f"{DATA}/models/detectability/{name}/best.pt", map_location=self.dev, weights_only=False); c = ck["cfg"]
        self.flow = ConditionalFlow(c["d"], c["ctx_dim"], n_layers=c["n_layers"], hidden=c["hidden"], K=c["K"], tail=c["tail"], ctx_hidden=c["ctx_hidden"]).to(self.dev)
        self.flow.load_state_dict(ck["model"]); self.flow.eval(); self.cm, self.cs, self.ym, self.ys = [np.asarray(v) for v in ck["norm"]]

    @staticmethod
    def decode(y):
        sig = np.exp(y[:, :NP]); L = np.zeros((len(y), NP, NP)); L[:, TRI[0], TRI[1]] = y[:, NP:]
        for i in range(NP):
            off = np.linalg.norm(L[:, i, :i], axis=1); s = np.where(off > 0.999, 0.999 / np.maximum(off, 1e-12), 1.0); L[:, i, :i] *= s[:, None]; L[:, i, i] = np.sqrt(1 - np.linalg.norm(L[:, i, :i], axis=1) ** 2)
        return L @ L.transpose(0, 2, 1) * sig[:, :, None] * sig[:, None, :]

    @torch.no_grad()
    def sample_cov100(self, lgM, a, p0, e0, Y0, qS, phiS, qK, phiK, ph, th, pr, Tb):
        """context order of train_emri_fisher_flow.py; returns C (n,14,14) at SNR 100"""
        ctx = np.stack([lgM, np.full_like(lgM, 1.0), a, p0, e0, Y0, qS, np.sin(phiS), np.cos(phiS), qK, np.sin(phiK), np.cos(phiK), np.sin(ph), np.cos(ph), np.sin(th), np.cos(th), np.sin(pr), np.cos(pr), Tb], 1)
        x = torch.tensor((ctx - self.cm) / self.cs, dtype=torch.float32, device=self.dev); out = []
        for s in range(0, len(x), 20000): out.append(self.decode(self.flow.sample(x[s:s + 20000]).cpu().numpy().astype(np.float64) * self.ys + self.ym))
        return np.concatenate(out)


class EMRILikelihood:
    """Fisher errors of detected EMRIs are tiny (sigma_lgM, sigma_a ~ 1e-4, sigma_z/z ~ 1e-2 or less) compared with the scale on which the population density varies, so each event is
    treated as sitting at its measured (lgM, a, z): the Gaussian kernel is replaced by a delta function (checked in test_emri_likelihood.py through sigma / flow-scale ratios) and the only
    unobserved coordinate, e_plunge, is integrated numerically on a grid:   num_i = int de p(lgM_i, a_i, z_i, e | Lambda) P_det(lgM_i, a_i, z_i, e)   (P_det: nuisance-marginalised, Lambda independent, precomputed once).
    alpha(Lambda) from the fixed-points table as before."""
    def __init__(self, obs, cov, device="cuda", table=f"{DATA}/simulations/sf/table_m19.npz", n_e=64, K=64, min_p=1e-9):
        from sf_lib import EMRISF
        self.sf = EMRISF(device=device); self.dev = self.sf.dev; self.emu = LamTotEmulator(device); d = np.load(table); sf = self.sf
        keep = d["P_naive"] > min_p; self.x = torch.tensor(d["x"][keep], device=self.dev); self.q = torch.tensor(d["q"][keep], device=self.dev, dtype=torch.float64); self.P = torch.tensor(d["P_naive"][keep], device=self.dev, dtype=torch.float64)
        self.N = len(d["x"]); self.n = len(obs); self.scaler = LamScaler(); self.cov = cov; self.n_e = n_e
        eg = (np.arange(n_e) + 0.5) / n_e; o = np.asarray(obs, np.float64).copy()
        o[:, 0] = np.clip(o[:, 0], 4.0 + 1e-3, 7.0 - 1e-3); o[:, 1] = np.clip(o[:, 1], 1e-3, 1 - 1e-3); o[:, 2] = np.clip(o[:, 2], 1e-3, 8.0 - 1e-3)
        X = np.concatenate([np.repeat(o, n_e, 0), np.tile(eg, self.n)[:, None]], 1)                       # (n*n_e, 4) = lgM, a, z, e_plunge
        self.X = torch.tensor(X, dtype=torch.float32, device=self.dev); gen = torch.Generator(device=self.dev).manual_seed(0)
        self.Pe = sf.pdet_points(self.X, K, gen).double().reshape(self.n, n_e)                          # P_det(x_i, e_k)
        print(f"table: {len(self.x)}/{self.N} points with P>{min_p:g}; {self.n} events x {n_e} e-points", flush=True)

    @torch.no_grad()
    def _logp_events(self, lam):
        ls = self.scaler.forward(torch.tensor(np.asarray(lam, np.float32)[None])).to(self.dev)
        return self.sf.logp_x(self.X, ls).reshape(self.n, self.n_e)

    @torch.no_grad()
    def _alpha(self, lam):
        ls = self.scaler.forward(torch.tensor(np.asarray(lam, np.float32)[None])).to(self.dev)
        return (torch.exp(self.sf.logp_x(self.x, ls)) / self.q * self.P).sum() / self.N

    @torch.no_grad()
    def loglike(self, lam, diag=False):
        alpha = self._alpha(lam); num = (torch.exp(self._logp_events(lam)) * self.Pe).mean(1); lt = self.emu.lntot(lam)[0]
        ll = (lt + torch.log(num.clamp_min(1e-300))).sum() - torch.exp(lt) * alpha
        return (ll.item(), alpha.item(), torch.exp(lt).item(), num.cpu().numpy()) if diag else ll.item()

    def loglike_batch(self, lams): return np.array([self.loglike(l) for l in lams])
