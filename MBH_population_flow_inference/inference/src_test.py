"""src_test.py KIND ARG OUT -- tests of the SOURCE distribution (everything except the noise).  CPU.
 flow  SEED : N flow draws at Lambda_true (in-range or not): per-bin counts (all) and sum of classifier p (mock detection process, own nuisance) -- vs the grid integral of density (and density x P) on the same bins
 sim   SEED : simulator (source_sim) universe at Lambda_true: per-bin counts of in-range TDEs  -- vs the flow density (flow fidelity)
 like  0    : source-only log-likelihood  sum_i log p(x_i|L) - N log alpha(L)  (no noise at all) at truth vs the biased point, for the hetmean true sources and for sources drawn from the grid model"""
import sys
from tde_pop_lib import *
import source_sim as es
sys.path.insert(0, f"{ROOT}/detectability/fisher"); from tde_classifier import TDEClassifier
kind, arg, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
Mh = np.load(f"{DATA}/simulations/inference_mocks/tde_LSST_hetmean.npz", allow_pickle=True); lam = Mh["lam_true"]; ZM = ZMAX["LSST"]
pop = TDEPopulation("LSST", "cpu"); lamd = dict(zip(LAMBDA_NAMES, [float(v) for v in lam]))
bl = np.linspace(4, 7, 31); bz = np.linspace(np.log(1e-3), np.log(ZM), 41)
H = lambda x, z, w=None: np.histogram2d(x, np.log(np.clip(z, 1e-12, None)), bins=[bl, bz], weights=w)[0]
if kind == "flow":
    N = 500_000; torch.manual_seed(arg); rng = np.random.default_rng([91, arg]); ls = pop.scaler.forward(torch.tensor(lam_array(lamd)[None])).to(pop.dev)
    x = pop.xt.inverse(pop.flow.sample(ls.expand(N, -1))).cpu().numpy().astype(float); lgM, z = x[:, 0], x[:, 1]; g = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), N))
    ef = ErrorFlow("LSST", "cpu"); clf = TDEClassifier("LSST")
    d = dict(lgMBH=lgM, z_gal=np.clip(z, 1e-6, None), ra_rad=rng.uniform(0, 2 * np.pi, N), dec_rad=np.arcsin(rng.uniform(-1, 1, N)), t0_mjd_transient=rng.uniform(ef.t0min, ef.t0min + ef.trange, N), eta=g(1e-3, 1e-1), alpha=g(1e-2, 1e-1), beta=rng.uniform(1.001, 30, N), tvisc=g(1., 30.), bb=rng.uniform(0, 2, N), rph0=g(1e-4, 1e4), lphoto=rng.uniform(0, 2, N))
    ok = (z > 1e-3) & (z < ZM) & (lgM > 4) & (lgM < 7); p = np.where(ok, clf.prob(d), 0.0)
    np.savez(out, Hn=H(lgM[ok], z[ok]), Hp=H(lgM[ok], z[ok], p[ok]), N=N, frac_in=ok.mean(), frac_z_lo=(z <= 1e-3).mean(), frac_z_hi=(z >= ZM).mean(), frac_lg_lo=(lgM <= 4).mean(), frac_lg_hi=(lgM >= 7).mean())
elif kind == "sim":
    r = es.simulate_sources(lamd, seed=97_500_000 + arg, max_tde_store=10 ** 8); td = r["tde_events"]; lgM, z = np.asarray(td["lgMBH"], float), np.asarray(td["z"], float); ok = (z > 1e-3) & (z < ZM) & (lgM > 4) & (lgM < 7)
    np.savez(out, Hn=H(lgM[ok], z[ok]), N=len(z), n_in=ok.sum(), frac_in=ok.mean())
else:
    P = np.load(f"{DATA}/inference_runs/tde_het_sigmaHV_LSST/posterior.npz", allow_pickle=True); bias = np.median(P["samples"], 0); res = {}
    pw = pop.weights; w0 = {k: pop.weights(l) for k, l in (("truth", lam), ("bias", bias))}; al = {k: v.sum().item() for k, v in w0.items()}
    rng = np.random.default_rng(5); w = w0["truth"].numpy(); w = w / w.sum(); cell = rng.choice(len(w), len(Mh["truth"]), p=w)
    dl = np.diff(np.unique(pop.lgM))[0]; lzs = np.diff(np.log(np.unique(pop.z)))[0]
    S = {"hetmean_true_sources": Mh["truth"], "grid_model_sources": np.stack([pop.lgM[cell] + (rng.random(len(cell)) - .5) * dl, pop.z[cell] * np.exp((rng.random(len(cell)) - .5) * lzs)], 1)}
    for nm, X in S.items():
        old = pop.pts; pop.pts = torch.tensor(X, dtype=torch.float32); out_ = {}
        for k, l in (("truth", lam), ("bias", bias)): out_[k] = pop.logp(l).sum().item() - len(X) * np.log(al[k])
        pop.pts = old; print(f"RESULT like {nm}: source-only lnL truth {out_['truth']:.2f}  biased {out_['bias']:.2f}  truth-biased {out_['truth']-out_['bias']:+.2f}", flush=True); res[nm] = out_["truth"] - out_["bias"]
    np.savez(out, **res)
