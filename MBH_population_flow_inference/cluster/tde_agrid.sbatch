#!/bin/bash
#SBATCH --job-name=agrid
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/agrid_%A_%a.out
# A-profile (score_test.py --Agrid 41): per-event ln l on an A grid, other Lambda at truth, universe u of mock prefix tde_LSST_ppu_; output score_test/agrid_LSST_u<u>.npz
U=$(printf %02d $SLURM_ARRAY_TASK_ID); W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/score_test.py LSST ${MOCKP:-tde_LSST_ppu_}u$U $W/score_test/agrid_LSST_u$U.npz --device cuda --variants pmarg+S64,exact_true --Agrid 41 --seed $((10#$U))
