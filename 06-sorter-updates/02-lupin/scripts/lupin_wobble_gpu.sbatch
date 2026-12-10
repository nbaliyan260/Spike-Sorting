#!/bin/bash
#SBATCH --job-name=lupin-wobble-gpu
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=lupin-gpu-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
project=${LUPIN_DATA_PROJECT:-/home/nazish.baliyan/frontier_lab}
python=${LUPIN_GPU_PYTHON:-/l/users/nazish.baliyan/frontier_lab_tdc2_matched_20261208/venv/bin/python}
study="${1:-gpu-$SLURM_JOB_ID}"
mkdir -p "$study"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$study/gpu.csv"
exec "$python" lupin_c14_repeats.py "$study" "$project/benchmarks/c14/dataset.json" --cuda-wobble
