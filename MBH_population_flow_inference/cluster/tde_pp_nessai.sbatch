#!/bin/bash
#SBATCH --job-name=ppu_nessai
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=10-50%24
#SBATCH --output=logs/ppu_nessai_%a.out
# P-P test, LSST: nessai for universe u=$SLURM_ARRAY_TASK_ID (mock + covariance table already on ~/tde_data); seed as in make_tde_pp_dag.py (1000+u)
U=$(printf %02d $SLURM_ARRAY_TASK_ID); NM=tde_LSST_ppu_u$U; W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
bash $HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference/cluster/ctr_tde.sh python $CODE/inference/run_nessai_tde.py \
  --mock $W/simulations/inference_mocks/$NM.npz --covtab $NM --out $W/inference_runs/$NM --nlive 1000 --seed $((1000 + SLURM_ARRAY_TASK_ID)) --threads 4 --device cuda --no_resume
