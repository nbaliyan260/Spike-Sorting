#!/bin/bash
#SBATCH --job-name=dart-clust-test
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=cluster-replay-%j.log
set -euo pipefail
ref=/home/nazish.baliyan/frontier_lab
port=/l/users/nazish.baliyan/frontier_lab_dartsort_port/v2
export PYTHONPATH="$port:$port/scripts:$ref/scripts" PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR="/tmp/dart-cluster-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
export XDG_CACHE_HOME="$PWD/cache" NUMBA_CACHE_DIR="$PWD/cache/numba" MPLCONFIGDIR="$PWD/cache/mpl"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
out="$PWD/clustering_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
mkdir "$out"
for run in 1 2; do
    "$ref/.venv-dartsort/bin/python" replay_dartsort_port_clustering.py "$ref/benchmarks/c14/dataset.json" "$port/c14_full_326893_0/run-1/sorter" "$out/run-$run"
done
