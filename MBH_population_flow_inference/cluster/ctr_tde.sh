#!/bin/bash
# usage: bash ctr_tde.sh <command...>   like ctr.sh, but binds ~/tde_data onto the wiay DATA path that tde_pop_lib hard-codes, so the TDE code runs unchanged on cognition.
R=${EMRI_ROOT:-$HOME}/emri_run; E=${EMRI_ROOT:-$HOME}/envs/redback_few; W=/data/wiay/postgrads/shashwat/EMRI_TDE_flow_inference
exec apptainer exec --nv -B /users -B $HOME/tde_data:$W "$R/debian12.sif" bash -c '
export PYTHONPATH='"$R"'/poplar:'"$R"'/LISA_selection_function/lisa_snr_package POPLAR_PATH='"$R"'/poplar PATH='"$E"'/bin:$PATH CONDA_PREFIX='"$E"' EMRI_FLOW_ROOT='"$W"'/scenarios/sigmaHV_legacy_a075 MPLBACKEND=Agg
exec "$@"' _ "$@"
