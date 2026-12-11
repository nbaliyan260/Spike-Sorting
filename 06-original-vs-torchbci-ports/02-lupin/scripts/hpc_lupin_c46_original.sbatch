#!/bin/bash
#SBATCH --job-name=c46-lupin-orig
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=lupin-%j.log
set -euo pipefail
base=/l/users/nazish.baliyan/frontier_lab_lupin_c46
manifest=/l/users/nazish.baliyan/frontier_lab_sc2_c46/benchmarks/c46/dataset.json
python=/home/nazish.baliyan/frontier_lab/.venv-lupin/bin/python
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export LUPIN_SORTER_SCRATCH
LUPIN_SORTER_SCRATCH=$(mktemp -d "/tmp/c46-lupin-${SLURM_JOB_ID}.XXXXXX")
cd "$base"
for window in first30s full; do
    "$python" scripts/hpc_lupin_c14.py "$window" --manifest "$manifest" --result-root "$base/results"
done
