#!/bin/bash
#SBATCH --job-name=emripop
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/emripop_%x_%A_%a.out
# EMRI POPULATION flow sweep (train_flow.py --pop emri); config id = zero-padded array index (sweep_emri.json).
# usage: sbatch --array=0-5 --export=ALL,SCEN=<scenario dir>,SPEC=nuc:occ:alpha:legacy (colons, since --export splits on commas)
W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference; R=$W/scenarios/${SCEN:-sigmaHV_legacy_a075_NE1300}
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
SP=${SPEC:-hannah:varying:0.75:1}; export EMRI_SCENARIO_ROOT=$R EMRI_SCENARIO_SPEC=${SP//:/,}
C=$(printf %02d $SLURM_ARRAY_TASK_ID)
bash $CODE/cluster/ctr_tde.sh python $CODE/flow/train_flow.py --pop emri --config_json $R/dag/flow_sweep/sweep_emri.json --config_id $C --out_name sweep_emri/cfg_$C --no_diag --skip_done
