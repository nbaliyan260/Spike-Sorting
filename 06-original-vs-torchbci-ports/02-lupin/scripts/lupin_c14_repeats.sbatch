#!/bin/bash
#SBATCH --job-name=lupin-c14-30
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l1-008
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=lupin-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_VISIBLE_DEVICES="" NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
project=/home/nazish.baliyan/frontier_lab
export PYTHONPATH="$project/scripts"
study="${1:-cpu-$SLURM_JOB_ID}"
mkdir -p "$study"
exec "$project/.venv-lupin/bin/python" lupin_c14_repeats.py "$study" "$project/benchmarks/c14/dataset.json"
