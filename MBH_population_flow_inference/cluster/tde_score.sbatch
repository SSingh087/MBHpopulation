#!/bin/bash
#SBATCH --job-name=score
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/score_%A_%a.out
# score test (inference/score_test.py) on universe u of $MOCKP (survey $SV); output score_test/${SV}_u<u>.npz
U=$(printf %02d $SLURM_ARRAY_TASK_ID); W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/score_test.py $SV ${MOCKP}u$U $W/score_test/${SUB:-}${SV}_u$U.npz --device cuda ${VARIANTS:+--variants ${VARIANTS//:/,}} --seed $((10#$U))
