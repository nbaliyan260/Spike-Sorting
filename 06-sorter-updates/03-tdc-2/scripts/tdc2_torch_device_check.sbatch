#!/bin/bash
#SBATCH --job-name=tdc2-same-torch
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l1-011
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/device-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
venv/bin/python scripts/tdc2_torch_device_check.py "$HOME/frontier_lab/benchmarks/c14/dataset.json" "device-$SLURM_JOB_ID"
