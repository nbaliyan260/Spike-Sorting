#!/bin/bash
#SBATCH --job-name=c14-hs2
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the thesis project directory}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONHASHSEED=42
exec .venv-herdingspikes/bin/python scripts/hpc_herdingspikes_c14.py "${1:?Specify first30s or full}"
