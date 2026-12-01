#!/bin/bash
#SBATCH --job-name=emri_flowF
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/flowF_%A_%a.out
# FINAL EMRI Fisher-error flow on the FULL data (bank 1 + all 800 chunks of bank 2): 2 configs x 3 training seeds (same train/val/test split)
source ${EMRI_ROOT:-$HOME}/emri_run/env.sh; C="bash ${EMRI_ROOT:-$HOME}/emri_run/ctr.sh"
CFG=("4 256" "4 256" "4 256" "4 64" "4 64" "4 64"); SEED=(0 1 2 0 1 2)
set -- ${CFG[$SLURM_ARRAY_TASK_ID]}; L=$1; H=$2; S=${SEED[$SLURM_ARRAY_TASK_ID]}
export EMRI_FLOW_DATA=$HOME/emri_run/flow_final; mkdir -p $EMRI_FLOW_DATA
$C python $CODE/detectability/fisher/train_emri_fisher_flow.py --bank_dir $HOME/emri_run/bank1 $HOME/emri_run/emri_fisher_bank2 \
  --device cuda --fracs 1.0 --seeds $S --n_layers $L --hidden $H --bins 8 --ctx_hidden $H --out_name final_L${L}_H${H}_s${S}
