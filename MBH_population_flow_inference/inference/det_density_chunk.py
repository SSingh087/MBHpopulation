"""det_density_chunk.py SEED N OUT -- the mock's detection process at fiducial Lambda (flow sample -> in-range cut -> nuisance draws as make_tde_mock -> classifier p), binned in (lgM, ln z):
H_n = in-range count, H_p = sum p, H_p2 = sum p^2; n_total = all flow draws (incl. out of range).  Compared in plot_det_density.py with the likelihood's model (density x table P).  CPU."""
import sys
from tde_pop_lib import *
sys.path.insert(0, f"{ROOT}/detectability/fisher"); from tde_classifier import TDEClassifier
seed, N, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; sv = "LSST"; zmax = ZMAX[sv]
ef = ErrorFlow(sv, "cpu"); clf = TDEClassifier(sv); pop = TDEPopulation(sv, "cpu"); rng = np.random.default_rng([66, seed]); torch.manual_seed(seed)
ls = pop.scaler.forward(torch.tensor(lam_array(FIDUCIAL)[None])).to(pop.dev); x = pop.xt.inverse(pop.flow.sample(ls.expand(N, -1))).cpu().numpy().astype(float)
ok = (x[:, 1] > 1e-3) & (x[:, 1] < zmax) & (x[:, 0] > 4) & (x[:, 0] < 7); lgM, z = x[ok, 0], x[ok, 1]; n = len(z); lg = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), n))
d = dict(lgMBH=lgM, z_gal=z, ra_rad=rng.uniform(0, 2 * np.pi, n), dec_rad=np.arcsin(rng.uniform(-1, 1, n)), t0_mjd_transient=rng.uniform(ef.t0min, ef.t0min + ef.trange, n), eta=lg(1e-3, 1e-1), alpha=lg(1e-2, 1e-1),
         beta=rng.uniform(1.001, 30, n), tvisc=lg(1., 30.), bb=rng.uniform(0, 2, n), rph0=lg(1e-4, 1e4), lphoto=rng.uniform(0, 2, n))
p = clf.prob(d); bl = np.linspace(4, 7, 31); bz = np.linspace(np.log(1e-3), np.log(zmax), 41); il = (np.digitize(lgM, bl) - 1).clip(0, 29); iz = (np.digitize(np.log(z), bz) - 1).clip(0, 39)
def acc(v): H = np.zeros((30, 40)); np.add.at(H, (il, iz), v); return H
np.savez(out, Hn=acc(np.ones(n)), Hp=acc(p), Hp2=acc(p * p), n_total=N, bl=bl, bz=bz); print("seed", seed, "in-range", n, "of", N, "mean p", p.mean())
