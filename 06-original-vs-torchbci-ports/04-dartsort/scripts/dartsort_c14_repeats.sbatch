#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l3-009
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR="/tmp/nazish-dartsort-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
study=$2
export PYTHONPATH="$PWD/scripts"
.venv-dartsort/bin/python "$study/dartsort_c14_repeats.py" "$1" "$study"
