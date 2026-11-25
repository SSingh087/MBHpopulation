#!/usr/bin/env python
"""make_tde_nored_dag.py -- NO-REDRAW LSST mocks (noise kept as drawn, observed (lgM,z) may fall outside [4,7]) through the heteroscedastic table-kernel likelihood.
Per seed (independent realisation):  gen (mock, cov_mode mean, --no_redraw, fixed N) -> tab_<s0> (covariance table, 50 events per CPU job, parallel over events) -> nessai (GPU, --covtab).
  python make_tde_nored_dag.py --seeds 1 2 3 [--tag nored] ; then condor_submit_dag <DATA>/dag/<tag>/<tag>.dag"""
import argparse, os
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; PY = "/home/2673888s/.conda/envs/redback_few/bin/python"
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--tag", default="nored"); ap.add_argument("--n_events", type=int, default=6626)
ap.add_argument("--chunk", type=int, default=50); ap.add_argument("--nlive", type=int, default=1000); ap.add_argument("--priority", type=int, default=100); a = ap.parse_args()
ROOT = f"{DATA}/scenarios/sigmaHV_legacy_a075"; dd = f"{DATA}/dag/{a.tag}"; lg = f"{DATA}/logs/{a.tag}"; mk = f"{DATA}/simulations/inference_mocks"
for d in (dd, lg): os.makedirs(d, exist_ok=True)
def sub(name, args, cpus, mem, gpu=False):
    g = "request_gpus = 1\nrequire_gpus = Capability >= 7.0 && Capability < 9.0 && GlobalMemoryMb >= 10000\n" if gpu else ""
    open(f"{dd}/{name}.sub", "w").write(f"universe = vanilla\nexecutable = {PY}\narguments = {HERE}/{args}\nrequest_cpus = {cpus}\nrequest_memory = {mem}\n{g}priority = {a.priority}\ngetenv = True\n"
        f"environment = \"EMRI_FLOW_ROOT={ROOT} OMP_NUM_THREADS={cpus} MKL_NUM_THREADS={cpus}\"\noutput = {lg}/{name}.out\nerror = {lg}/{name}.err\nlog = {lg}/dag.log\nqueue 1\n")
dag = []
for s in a.seeds:
    nm = f"tde_LSST_{a.tag}_s{s}"; mock = f"{mk}/{nm}.npz"; run = f"{DATA}/inference_runs/{nm}"
    sub(f"gen_s{s}", f"make_tde_mock.py --survey LSST --seed {s} --n_events {a.n_events} --cov_mode mean --no_redraw --out {mock} --device cpu", 4, "16GB"); dag.append(f"JOB gen_s{s} {dd}/gen_s{s}.sub")
    tabs = []
    for s0 in range(0, a.n_events, a.chunk):
        n = f"tab_s{s}_{s0}"; sub(n, f"cov_table_chunk.py {nm} {s0} {s0 + a.chunk}", 2, "6GB"); dag += [f"JOB {n} {dd}/{n}.sub", f"PARENT gen_s{s} CHILD {n}", f"RETRY {n} 2"]; tabs.append(n)
    sub(f"nessai_s{s}", f"run_nessai_tde.py --mock {mock} --covtab {nm} --out {run} --nlive {a.nlive} --seed {s} --threads 2 --device cuda --no_resume", 2, "40GB", gpu=True)
    dag += [f"JOB nessai_s{s} {dd}/nessai_s{s}.sub", f"PARENT {' '.join(tabs)} CHILD nessai_s{s}", f"RETRY nessai_s{s} 2"]
open(f"{dd}/{a.tag}.dag", "w").write("\n".join(dag) + "\n"); print(f"wrote {dd}/{a.tag}.dag: {sum(l.startswith('JOB') for l in dag)} jobs")
