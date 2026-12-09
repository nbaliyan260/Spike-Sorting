#!/bin/bash
#SBATCH --job-name=sc-v1-reference
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the thesis project directory}"
venv="$PWD/.venv-spyking-circus-v1"
export PATH="$venv/bin:$PATH"
export LD_LIBRARY_PATH="$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HYDRA_LAUNCHER=fork MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen
exec "$venv/bin/python" scripts/hpc_spyking_circus_v1.py "${1:?Specify mearec0, c14-first30s, or c14-full}"
