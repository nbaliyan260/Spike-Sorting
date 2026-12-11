#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
study=$SLURM_SUBMIT_DIR
project=/home/nazish.baliyan/frontier_lab
cd "$project"
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$project/scripts"
exec "$project/.venv-spykingcircus2/bin/python" "$study/sc2_c14_deterministic_repeats.py" "$study" "$1"
