#!/bin/bash
# usage: stage_tde_pp.sh SURVEY TAG N_UNIV [FIRST_SEED]  (runs on wiay): rsync mocks + covariance tables to cognition, sbatch the nessai array there
SV=$1; TAG=$2; N=$3; FIRST=${4:-2000}; D=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference; H=2673888s@cognition.cose.gla.ac.uk; P=tde_${SV}_${TAG}_u
(for i in $(seq -f %02g 0 $((N-1))); do echo ${P}$i.npz; done) | rsync -a --files-from=- $D/simulations/inference_mocks/ $H:tde_data/simulations/inference_mocks/ || exit 1
(for i in $(seq -f %02g 0 $((N-1))); do ls $D/covtab/${P}${i}_*.npz | xargs -n1 basename; done) | rsync -a --files-from=- $D/covtab/ $H:tde_data/covtab/ || exit 1
rsync -a --exclude=__pycache__ $(dirname $0)/../ $H:emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference/ || exit 1
ssh $H "cd ~/emri_run/EMRI_TDE_flow_inference/MBHpopulation/MBH_population_flow_inference && sbatch --array=0-$((N-1))%30 --export=ALL,SV=$SV,TAG=$TAG,FIRST=$FIRST,NOSEL=${NOSEL:-0},TAPER=${TAPER:-0} cluster/tde_pp_nessai_gen.sbatch"
