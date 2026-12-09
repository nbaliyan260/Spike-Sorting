#!/bin/bash
#SBATCH --job-name=torchbci-check
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the thesis project directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec .venv/bin/python scripts/hpc_gpu_check.py --root "$PWD"
