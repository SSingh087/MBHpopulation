#!/bin/bash
#SBATCH --job-name=tab_nessai
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/tab_nessai_%x_%A_%a.out
# generic: build the covariance table of universe u of $MOCKP on the GPU (TNU=1 true nuisances -> prefix tnu_; MNU=m marginalised nuisances -> prefix mnu_), then nessai with it (NOSEL=1: selection function = 1).  Output $OUTP, seed FIRST+u
U=$(printf %02d $SLURM_ARRAY_TASK_ID); W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
export TRUE_NU=${TNU:-0} MARG_NU=${MNU:-0} CT_DEVICE=cuda TDE_NOSEL=${NOSEL:-0}
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/cov_table_chunk.py ${MOCKP}u$U 0 100000 || exit 1
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/run_nessai_tde.py --mock $W/simulations/inference_mocks/${MOCKP}u$U.npz --covtab ${PFX}${MOCKP}u$U --out $W/inference_runs/${OUTP}u$U --nlive 1000 --seed $((FIRST + SLURM_ARRAY_TASK_ID)) --threads 4 --device cuda --no_resume
