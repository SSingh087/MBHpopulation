"""pdet_table_chunk.py MOCK S0 S1 -- event-specific detection probability Pdet(lgM, z | this event's nuisances) on a 13 x 61 source grid (lgM 4..7, ln z 1e-3..zmax) for events [S0,S1).  CPU.
 pd_true : the event's TRUE nuisances (ra, dec, t0, eta, alpha, beta, tvisc, bb, rph0, lphoto)
 pd_obs  : what real data would give: ra, dec, t0 exact; eta, tvisc, bb, rph0, lphoto at the OBSERVED (noisy, clipped) values; alpha, beta unobservable -> averaged over 8 prior draws"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tde_pop_lib import *
sys.path.insert(0, f"{ROOT}/detectability/fisher"); from tde_classifier import TDEClassifier
mock, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); M = np.load(f"{DATA}/simulations/inference_mocks/{mock}.npz", allow_pickle=True); keys = list(M["ctx_keys"]); ctx = M["ctx"]; hat = M["hat7"]; clf = TDEClassifier("LSST")
mg = np.linspace(4, 7, 13); zg = np.exp(np.linspace(np.log(1e-3), np.log(ZMAX["LSST"]), 61)); G = np.stack(np.meshgrid(mg, zg, indexing="ij"), -1).reshape(-1, 2); ng = len(G); e = np.arange(s0, min(s1, len(hat))); n = len(e); rng = np.random.default_rng([3, s0])
lo = dict(eta=(1e-3, 1e-1), tvisc=(1., 30.), bb=(0., 2.), rph0=(1e-4, 1e4), lphoto=(0., 2.)); nu = dict(eta=10 ** hat[:, 2], tvisc=10 ** hat[:, 3], bb=hat[:, 4], rph0=10 ** hat[:, 5], lphoto=hat[:, 6])
def prob(var, k_rep=1):
    out = np.zeros((n, ng))
    for r in range(k_rep):
        ev = dict(lgMBH=np.tile(G[:, 0], n), z_gal=np.tile(G[:, 1], n))
        for k in keys:
            if var == "obs" and k in nu: v = np.clip(nu[k][e], *lo[k])
            elif var == "obs" and k in ("alpha", "beta"): v = (np.exp(rng.uniform(np.log(.01), np.log(.1), n)) if k == "alpha" else rng.uniform(1.001, 30, n))
            else: v = ctx[e, keys.index(k)]
            ev["ra_rad" if k == "ra" else "dec_rad" if k == "dec" else "t0_mjd_transient" if k == "t0" else k] = np.repeat(v, ng)
        out += clf.prob(ev).reshape(n, ng)
    return (out / k_rep).reshape(n, 13, 61)
os.makedirs(f"{DATA}/pdtab", exist_ok=True); np.savez(f"{DATA}/pdtab/{mock}_{s0:05d}.npz", pd_true=prob("true"), pd_obs=prob("obs", 8), e=e); print("done", s0, s1)
