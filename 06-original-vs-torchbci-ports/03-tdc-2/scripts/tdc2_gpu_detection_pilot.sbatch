#!/bin/bash
#SBATCH --job-name=tdc2-detect-gpu
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pilot-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TDC2_SORTER_SCRATCH="${TMPDIR:-/tmp}"
venv/bin/python scripts/tdc2_gpu_detection_pilot.py benchmarks/c14/dataset.json "pilot-$SLURM_JOB_ID"
