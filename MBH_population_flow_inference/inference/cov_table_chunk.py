"""error-flow covariance on a 21x21 source grid (lgM 4..7, z log 1e-3..zmax) for events [start, stop) of a mock; extrinsics exact, nuisance at the observed values (clipped).  deterministic: mean of K flow samples in encoded space."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tde_pop_lib import *
D = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; mock, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); K = 8
M = np.load(f"{D}/simulations/inference_mocks/{mock}.npz", allow_pickle=True); keys = list(M["ctx_keys"]); ctx = M["ctx"]; hat = M["hat7"]; sv = str(M["survey"]); ef = ErrorFlow(sv, os.environ.get("CT_DEVICE", "cpu")); zmax = ZMAX[sv]
mg = np.linspace(4, 7, 21); zg = np.exp(np.linspace(np.log(1e-3), np.log(zmax), 21)); G = np.stack(np.meshgrid(mg, zg, indexing="ij"), -1).reshape(-1, 2); ng = len(G); e = np.arange(s0, min(s1, len(hat))); n = len(e)
lo = dict(eta=(1e-3, 1e-1), tvisc=(1., 30.), bb=(0., 2.), rph0=(1e-4, 1e4), lphoto=(0., 2.)); TNU = os.environ.get("TRUE_NU") == "1"; hat = M["mu7"] if TNU else hat   # TRUE_NU=1 (diagnostic): nuisances at their TRUE values instead of the noisy observed ones; table saved under the prefix tnu_
nu = dict(eta=10 ** hat[:, 2], tvisc=10 ** hat[:, 3], bb=hat[:, 4], rph0=10 ** hat[:, 5], lphoto=hat[:, 6])
def build(nuv):
    d = dict(lgM=np.tile(G[:, 0], n), z=np.tile(G[:, 1], n))
    for k in keys: d[k] = np.repeat(np.clip(nuv[k][e], *lo[k]) if k in nuv else ctx[e, keys.index(k)], ng)
    return ef.mean_cov(d, K=K).reshape(n, 21, 21, 7, 7)
MARG = int(os.environ.get("MARG_NU", "0"))   # MARG_NU=m: marginalise the nuisances: m draws around the observed values from the nuisance block of the quoted covariance C2_7, covariance averaged over the draws (tables saved as mnu_*)
if MARG:
    rng = np.random.default_rng([4242, s0]); Cn = M["C2_7"][:, 2:7, 2:7]; Ln = np.linalg.cholesky(Cn + 1e-9 * np.eye(5)); C = 0
    for _ in range(MARG):
        v = hat[:, 2:7] + np.einsum("nij,nj->ni", Ln, rng.standard_normal((len(hat), 5))); C = C + build(dict(eta=10 ** v[:, 0], tvisc=10 ** v[:, 1], bb=v[:, 2], rph0=10 ** v[:, 3], lphoto=v[:, 4])) / MARG
else: C = build(nu)
sz = np.sqrt(C[..., 0, 0]); sm = np.sqrt(C[..., 1, 1]); rho = C[..., 0, 1] / (sz * sm)
os.makedirs(f"{D}/covtab", exist_ok=True); np.savez(f"{D}/covtab/{'mnu_' if MARG else ('tnu_' if TNU else '')}{mock}_{s0:05d}.npz", sm=sm, sz=sz, rho=rho, e=e); print("done", s0, s1)
