#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l3-009
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
TMPDIR=$(mktemp -d "/tmp/dartsort-${SLURM_JOB_ID}-XXXXXXXX")
export TMPDIR
trap 'rm -rf -- "$TMPDIR"' EXIT
project="$TMPDIR/reference"
mkdir "$project"
tar -xf "$DARTSORT_REFERENCE_ARCHIVE" -C "$project"
ln -s "$SLURM_SUBMIT_DIR/data" "$project/data"
export PYTHONPATH="$project/scripts"
if [[ "$1" == trials ]]; then
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > measurements/gpu.csv
    cat measurements/gpu.csv
fi
"$project/.venv-dartsort/bin/python" "$SLURM_SUBMIT_DIR/dartsort_c14_repeats.py" "$1" "$SLURM_SUBMIT_DIR/measurements"
