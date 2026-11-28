#!/bin/bash
#SBATCH --job-name=pmarg
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pmarg_%x_%A_%a.out
# P-P nessai with the nuisance-marginalised kernel (p_det inside, nuisances from the prior, S draws per event): universe u of mock prefix $MOCKP (tde_<SV>_<tag>_), output prefix $OUTP, draws $S, seed FIRST+u
U=$(printf %02d $SLURM_ARRAY_TASK_ID); W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/run_nessai_tde.py --mock $W/simulations/inference_mocks/${MOCKP}u$U.npz --pmarg $S --out $W/inference_runs/${OUTP}u$U --nlive 1000 --seed $((FIRST + SLURM_ARRAY_TASK_ID)) --threads 4 --device cuda --no_resume
