#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
study=$SLURM_SUBMIT_DIR
project=${HOME}/frontier_lab
cd "$project"
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$project/scripts"
exec "$project/.venv-spykingcircus2/bin/python" "$study/trace_sc2_c14_seed42.py" "$study" "$1" "$SLURM_ARRAY_TASK_ID"
