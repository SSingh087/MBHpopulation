#!/bin/bash
#SBATCH --job-name=emri_pp
#SBATCH --partition=gpu-l40s,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-50%30
#SBATCH --output=logs/emri_pp_%a.out
# EMRI P-P test: universe u: truth Lambda ~ prior (prior_seed 3000+u), Poisson number of detected EMRIs (the EMRI likelihood includes the rate term), mock then nessai, one GPU task
U=$(printf %02d $SLURM_ARRAY_TASK_ID); NM=emri_ppe_u$U; S=$((3000 + SLURM_ARRAY_TASK_ID)); W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
CODE=$HOME/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference; C="bash $CODE/cluster/ctr_tde.sh"
$C python $CODE/inference/make_emri_mock.py --seed $S --prior_seed $S --out $W/simulations/inference_mocks/$NM.npz --device cuda || { echo "MOCK FAILED (no/too few events?)"; exit 0; }
$C python $CODE/inference/run_nessai_emri.py --mock $W/simulations/inference_mocks/$NM.npz --out $W/inference_runs/$NM --nlive 1000 --seed $S --threads 4 --device cuda --no_resume
