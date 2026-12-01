#!/bin/bash
#SBATCH --job-name=pp_nessai
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pp_nessai_%x_%A_%a.out
# generic P-P nessai task: universe u=$SLURM_ARRAY_TASK_ID of survey $SV, tag $TAG, seed FIRST+u (exported by stage_tde_pp.sh)
U=$(printf %02d $SLURM_ARRAY_TASK_ID); NM=tde_${SV}_${TAG}_u$U; W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
export TDE_NOSEL=${NOSEL:-0} TDE_TAPER=${TAPER:-0}
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/run_nessai_tde.py --mock $W/simulations/inference_mocks/$NM.npz --covtab $NM --out $W/inference_runs/$NM --nlive 1000 --seed $((FIRST + SLURM_ARRAY_TASK_ID)) --threads 4 --device cuda --no_resume
