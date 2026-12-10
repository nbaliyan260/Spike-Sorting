#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
project=${HOME}/frontier_lab
study=$SLURM_SUBMIT_DIR
export PYTHONPATH="$project/scripts" CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
if [[ "$1" == port ]]; then
  export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
fi
cd "$project"
exec "$project/.venv-spykingcircus2/bin/python" "$study/sc2_c14_shape_trace.py" "$study" "$1"
