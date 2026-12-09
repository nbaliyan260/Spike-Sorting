#!/bin/bash
#SBATCH --job-name=c14-spykingcircus2_serial
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-spykingcircus2_serial-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv-spykingcircus2/bin/python scripts/hpc_spykingcircus2_serial_c14.py "${1:-first30s}"
window="${1:-first30s}"
.venv-spykingcircus2/bin/python scripts/verify_c14_benchmark.py \
  "results/c14_${window}_spykingcircus2_serial_${SLURM_JOB_ID}/benchmark.json" \
  "reports/spykingcircus2_serial_c14_${window}_${SLURM_JOB_ID}_independent.json"
