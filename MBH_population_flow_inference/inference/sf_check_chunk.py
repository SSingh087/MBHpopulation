"""sf_check_chunk.py -- is the tabulated detection map P(lgM,z) (what the likelihood uses) what the mock actually applies?  Draw (lgM, ln z) uniform, nuisance + t0 exactly as make_tde_mock (t0 in the error-flow window), classifier prob p;
accumulate sum p and count per coarse bin, plus the interpolated table P at the same points.  CPU.   python sf_check_chunk.py SURVEY SEED N OUT"""
import sys
from tde_pop_lib import *
sys.path.insert(0, f"{ROOT}/detectability/fisher"); from tde_classifier import TDEClassifier
sv, seed, N, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ef = ErrorFlow(sv, "cpu"); clf = TDEClassifier(sv); pop = TDEPopulation(sv, "cpu"); rng = np.random.default_rng([55, seed]); zmax = ZMAX[sv]
lgM = rng.uniform(4, 7, N); lz = rng.uniform(np.log(1e-3), np.log(zmax), N); z = np.exp(lz); lg = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), N))
d = dict(lgMBH=lgM, z_gal=z, ra_rad=rng.uniform(0, 2 * np.pi, N), dec_rad=np.arcsin(rng.uniform(-1, 1, N)), t0_mjd_transient=rng.uniform(ef.t0min, ef.t0min + ef.trange, N), eta=lg(1e-3, 1e-1), alpha=lg(1e-2, 1e-1), beta=rng.uniform(1.001, 30, N),
         tvisc=lg(1., 30.), bb=rng.uniform(0, 2, N), rph0=lg(1e-4, 1e4), lphoto=rng.uniform(0, 2, N))
p = clf.prob(d)
from scipy.interpolate import RegularGridInterpolator
g = np.load(f"{DATA}/simulations/sf/tde_grid_{sv}.npz"); f = RegularGridInterpolator((g["lgc"], np.log(g["zc"])), g["Psoft"], bounds_error=False, fill_value=None); Pt = np.clip(f(np.stack([lgM, lz], 1)), 0, 1)
bl = np.linspace(4, 7, 31); bz = np.linspace(np.log(1e-3), np.log(zmax), 41); il = np.digitize(lgM, bl) - 1; iz = np.digitize(lz, bz) - 1
def acc(v): H = np.zeros((30, 40)); np.add.at(H, (il.clip(0, 29), iz.clip(0, 39)), v); return H
np.savez(out, sp=acc(p), sP=acc(Pt), n=acc(np.ones(N)), bl=bl, bz=bz, t0=np.array([ef.t0min, ef.t0min + ef.trange]), sp2=acc(p * p))
print(sv, seed, "mean p", p.mean(), "mean P_table", Pt.mean(), "ratio", p.mean() / Pt.mean())
