#!/bin/bash
#SBATCH --job-name=lupin-clust-trace
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=lupin-clustering-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_VISIBLE_DEVICES="" NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${HOME}/frontier_lab_lupin_shared_peaks_362383:${HOME}/frontier_lab_lupin_cpu30_20261208:${HOME}/frontier_lab/scripts"
study="$SLURM_SUBMIT_DIR/trace-$SLURM_JOB_ID"
mkdir "$study"
for phase in archive original_A original_B seeded_A seeded_B compare; do
    echo "$(date -Iseconds) $phase"
    ${HOME}/frontier_lab/.venv-lupin/bin/python lupin_c14_clustering_trace.py "$phase" "$study" > "$study/$phase.log" 2>&1
done
