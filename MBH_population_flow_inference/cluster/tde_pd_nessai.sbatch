#!/bin/bash
#SBATCH --job-name=pd_nessai
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=1-5
#SBATCH --output=logs/pd_nessai_%a.out
# no-redraw mocks (seed 1..3) with event-specific Pdet; task -> (seed, variant): 1 s1_true, 2 s2_obs, 3 s2_true, 4 s3_obs, 5 s3_true (s1_obs runs on wiay)
MAP=("" "1 true" "2 obs" "2 true" "3 obs" "3 true"); set -- ${MAP[$SLURM_ARRAY_TASK_ID]}; S=$1; V=$2
NM=tde_LSST_nored_s$S; W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference; CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference
bash $CODE/cluster/ctr_tde.sh python $CODE/inference/run_nessai_tde.py --mock $W/simulations/inference_mocks/$NM.npz --covtab $NM --pdet $V --out $W/inference_runs/${NM}_pd$V --nlive 1000 --seed $S --threads 4 --device cuda --no_resume
