#!/bin/bash
#SBATCH --job-name=c14-circus-pair
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the thesis project directory}"
venv="$PWD/.venv-spyking-circus-v1"
export PATH="$venv/bin:$PATH"
export LD_LIBRARY_PATH="$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HYDRA_LAUNCHER=fork MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen
exec "$venv/bin/python" scripts/hpc_c14_circus_pair.py "${1:?Specify first30s or full}" --memory-chunk-seconds 30
