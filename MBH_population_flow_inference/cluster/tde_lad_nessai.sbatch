#!/bin/bash
#SBATCH --job-name=lad_nessai
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/lad_nessai_%x_%A_%a.out
# ladder rung: universe u of mock prefix $MOCKP (tde_<SV>_<tag>_), output prefix $OUTP, $COVTAB=1 uses the covariance table, 0 uses the quoted per-event covariance; seed FIRST+u
U=$(printf %02d $SLURM_ARRAY_TASK_ID); W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
export TDE_EVTAPER=${EVTAPER:-0}
CT=""; [ "${COVTAB:-0}" = 1 ] && CT="--covtab ${MOCKP}u$U"
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/run_nessai_tde.py --mock $W/simulations/inference_mocks/${MOCKP}u$U.npz $CT --out $W/inference_runs/${OUTP}u$U --nlive 1000 --seed $((FIRST + SLURM_ARRAY_TASK_ID)) --threads 4 --device cuda --no_resume
