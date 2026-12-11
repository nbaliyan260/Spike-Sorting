#!/bin/bash
#SBATCH --job-name=dart-port-trace
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=5:00:00
#SBATCH --output=dart-trace-%j.log
set -euo pipefail
ref=/home/nazish.baliyan/frontier_lab
port=/l/users/nazish.baliyan/frontier_lab_dartsort_port/v2
export PYTHONPATH="$port:$port/scripts:$ref/scripts"
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="/tmp/dart-trace-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
export XDG_CACHE_HOME="$PWD/cache" NUMBA_CACHE_DIR="$PWD/cache/numba" MPLCONFIGDIR="$PWD/cache/mpl"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
out="$PWD/c14_full_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
mkdir "$out"
py="$ref/.venv-dartsort/bin/python"
manifest="$ref/benchmarks/c14/dataset.json"
hostname > "$out/node.txt"
nvidia-smi -L > "$out/gpu.txt"
for run in 1 2; do
    "$py" trace_dartsort_port_repeat.py "$manifest" full "$out/run-$run"
done
"$py" "$port/scripts/verify_dartsort_port_pair.py" "$out" "$manifest" "$ref/data/c14/c14_extracellular_spikes.npy"
