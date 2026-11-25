#!/usr/bin/env python
"""make_tde_pp_dag.py -- P-P test, LSST: N universes, truth Lambda ~ prior (make_tde_mock --prior_seed), no-redraw mocks (fixed n_events, shape-only likelihood), table-kernel nessai (GPU) each; final plot node.
Parallel over universes AND over events (covariance-table chunks).  python make_tde_pp_dag.py --n_univ 51 --tag ppu ; condor_submit_dag -maxidle 600 <DATA>/dag/<tag>/<tag>.dag"""
import argparse, os
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = "/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference"; PY = "/home/2673888s/.conda/envs/redback_few/bin/python"
ap = argparse.ArgumentParser(); ap.add_argument("--n_univ", type=int, default=51); ap.add_argument("--tag", default="ppu"); ap.add_argument("--n_events", type=int, default=6626); ap.add_argument("--chunk", type=int, default=100)
ap.add_argument("--nlive", type=int, default=1000); ap.add_argument("--priority", type=int, default=50); ap.add_argument("--first", type=int, default=1000); ap.add_argument("--survey", default="LSST"); ap.add_argument("--n_flow", type=int, default=1500000); ap.add_argument("--no_selection", action="store_true"); ap.add_argument("--taper", action="store_true"); ap.add_argument("--cognition", action="store_true", help="no wiay nessai: final node rsyncs mocks+covtab to cognition and sbatches the array"); a = ap.parse_args()
ROOT = f"{DATA}/scenarios/sigmaHV_legacy_a075"; dd = f"{DATA}/dag/{a.tag}"; lg = f"{DATA}/logs/{a.tag}"; mk = f"{DATA}/simulations/inference_mocks"
for d in (dd, lg): os.makedirs(d, exist_ok=True)
def sub(name, args, cpus, mem, gpu=False, py=True):
    g = "request_gpus = 1\nrequire_gpus = Capability >= 7.0 && Capability < 9.0 && GlobalMemoryMb >= 10000\n" if gpu else ""
    open(f"{dd}/{name}.sub", "w").write(f"universe = vanilla\nexecutable = {PY}\narguments = {HERE}/{args}\nrequest_cpus = {cpus}\nrequest_memory = {mem}\n{g}priority = {a.priority}\ngetenv = True\n"
        f"environment = \"EMRI_FLOW_ROOT={ROOT} OMP_NUM_THREADS={cpus} MKL_NUM_THREADS={cpus}\"\noutput = {lg}/{name}.out\nerror = {lg}/{name}.err\nlog = {lg}/dag.log\nqueue 1\n")
dag = []; nes = []
for i in range(a.n_univ):
    s = a.first + i; nm = f"tde_{a.survey}_{a.tag}_u{i:02d}"; mock = f"{mk}/{nm}.npz"; run = f"{DATA}/inference_runs/{nm}"
    sub(f"gen_u{i}", f"make_tde_mock.py --survey {a.survey} --seed {s} --prior_seed {s} --n_events {a.n_events} --n_flow {a.n_flow} --cov_mode mean --no_redraw {'--no_selection ' if a.no_selection else ''}{'--taper ' if a.taper else ''}--out {mock} --device cpu", 4, "24GB"); dag += [f"JOB gen_u{i} {dd}/gen_u{i}.sub", f"RETRY gen_u{i} 1"]
    tabs = []
    for s0 in range(0, a.n_events, a.chunk):
        n = f"tab_u{i}_{s0}"; sub(n, f"cov_table_chunk.py {nm} {s0} {s0 + a.chunk}", 2, "6GB"); dag += [f"JOB {n} {dd}/{n}.sub", f"PARENT gen_u{i} CHILD {n}", f"RETRY {n} 2"]; tabs.append(n)
    if a.cognition: nes += tabs; continue
    sub(f"nessai_u{i}", f"run_nessai_tde.py --mock {mock} --covtab {nm} --out {run} --nlive {a.nlive} --seed {s} --threads 2 --device cuda --no_resume", 2, "40GB", gpu=True)
    dag += [f"JOB nessai_u{i} {dd}/nessai_u{i}.sub", f"PARENT {' '.join(tabs)} CHILD nessai_u{i}", f"RETRY nessai_u{i} 2"]; nes.append(f"nessai_u{i}")
if a.cognition:
    open(f"{dd}/stage.sh", "w").write(f"#!/bin/bash\nbash {HERE}/../cluster/stage_tde_pp.sh {a.survey} {a.tag} {a.n_univ}\n"); os.chmod(f"{dd}/stage.sh", 0o755)
    open(f"{dd}/stage.sub", "w").write(f"universe = vanilla\nexecutable = {dd}/stage.sh\nrequest_cpus = 1\nrequest_memory = 4GB\npriority = {a.priority}\ngetenv = True\noutput = {lg}/stage.out\nerror = {lg}/stage.err\nlog = {lg}/dag.log\nqueue 1\n")
    dag += [f"JOB stage {dd}/stage.sub", f"PARENT {' '.join(nes)} CHILD stage"]
else:
    sub("plot", f"plot_pp_universes.py {a.tag}", 1, "4GB"); dag += [f"JOB plot {dd}/plot.sub", f"PARENT {' '.join(nes)} CHILD plot"]
open(f"{dd}/{a.tag}.dag", "w").write("\n".join(dag) + "\n"); print(f"wrote {dd}/{a.tag}.dag: {sum(l.startswith('JOB') for l in dag)} jobs")
