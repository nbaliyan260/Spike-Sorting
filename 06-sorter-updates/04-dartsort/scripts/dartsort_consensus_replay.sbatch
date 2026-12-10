#!/bin/bash
#SBATCH --job-name=dart-consensus
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:45:00
#SBATCH --output=consensus-%j.log
set -euo pipefail
umask 077
ref=/home/nazish.baliyan/frontier_lab
export PYTHONPATH="$PWD:$ref/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="$PWD/cache/numba" MPLCONFIGDIR="$PWD/cache/mpl"
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
py="$ref/.venv-dartsort/bin/python"
"$py" -m unittest discover -s . -p 'test_dartsort*.py'
"$py" validate_dartsort_consensus.py "$ref" "$1" "$2" "$PWD/$1-$SLURM_JOB_ID" \
    --c46-root /l/users/nazish.baliyan/frontier_lab_sc2_c46
