#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=dart-%j.log
set -euo pipefail
dataset=${1:?c14 or c46}
window=${2:?first30s or full}
case "$dataset" in
  c14) data=/home/nazish.baliyan/frontier_lab ;;
  c46) data=/l/users/nazish.baliyan/frontier_lab_sc2_c46 ;;
  *) exit 2 ;;
esac
ref=/home/nazish.baliyan/frontier_lab
root="$PWD"
out="$root/${dataset}_${window}_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
export PYTHONPATH="/l/users/nazish.baliyan/frontier_lab_dartsort_port/v2/scripts:$ref/scripts"
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export XDG_CACHE_HOME="$root/cache" NUMBA_CACHE_DIR="$root/cache/numba" MPLCONFIGDIR="$root/cache/mpl"
export TMPDIR="/tmp/dart-port-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
python="$ref/.venv-dartsort/bin/python"
manifest="$data/benchmarks/$dataset/dataset.json"
for i in 1 2; do
  "$python" run_upstream_dartsort_paired.py "$manifest" "$window" "$out/run-$i"
done
"$python" "$ref/scripts/verify_dartsort_export.py" "$out"
