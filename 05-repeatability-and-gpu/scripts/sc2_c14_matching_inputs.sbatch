#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
study=$SLURM_SUBMIT_DIR
project=${HOME}/frontier_lab
port=${HOME}/frontier_lab_sc2_port
cd "$project"
export PYTHONPATH="$study:$port:$project/scripts" PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$2" == port ]]; then
  export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
fi
exec "$project/.venv-spykingcircus2/bin/python" "$study/sc2_c14_matching_inputs.py" "$study" "$@"
