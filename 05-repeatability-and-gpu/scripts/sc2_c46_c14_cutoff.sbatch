#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
project=${HOME}/frontier_lab
study=$SLURM_SUBMIT_DIR
c46=${HOME}/frontier_lab_sc2_c46
port=${HOME}/frontier_lab_sc2_port
export PYTHONPATH="$c46:$port:$project/scripts" CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export XDG_CACHE_HOME="$c46/.cache" MPLCONFIGDIR="$c46/.mpl" NUMBA_CACHE_DIR="$c46/.numba"
export TMPDIR="$study/tmp-$SLURM_JOB_ID" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
cd "$c46"
"$project/.venv-spykingcircus2/bin/python" "$study/sc2_c46_c14_cutoff.py" "$study" "$c46" "$1" "$study/c14_rule.json"
