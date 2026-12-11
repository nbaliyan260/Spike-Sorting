#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
study=$SLURM_SUBMIT_DIR
project=${HOME}/frontier_lab
c46=${HOME}/frontier_lab_sc2_c46
export PYTHONPATH="$study:$c46:$project/scripts" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$c46/.cache" MPLCONFIGDIR="$c46/.mpl" NUMBA_CACHE_DIR="$c46/.numba"
exec "$project/.venv-spykingcircus2/bin/python" -u "$study/run_sc2_refinement_full.py" "$1" "$2" "$study"
