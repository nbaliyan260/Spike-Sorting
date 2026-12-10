#!/bin/bash
#SBATCH --job-name=lupin-fixed-peaks
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l1-008
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=lupin-shared-peaks-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_VISIBLE_DEVICES="" NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="/l/users/nazish.baliyan/frontier_lab_lupin_cpu30_20261208:/home/nazish.baliyan/frontier_lab/scripts"
study="$SLURM_SUBMIT_DIR/shared-$SLURM_JOB_ID"
mkdir "$study"
for phase in A B compare; do
    echo "$(date -Iseconds) $phase"
    /home/nazish.baliyan/frontier_lab/.venv-lupin/bin/python lupin_c14_shared_peaks.py "$phase" "$study" > "$study/$phase.log" 2>&1
done
