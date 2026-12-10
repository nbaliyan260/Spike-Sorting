#!/bin/bash
#SBATCH --job-name=c46-sc2-orig
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=46G
#SBATCH --time=18:00:00
#SBATCH --array=1-2
#SBATCH --output=original-%A-%a.log
set -eu
base=/l/users/nazish.baliyan/frontier_lab_sc2_c46
ref=/home/nazish.baliyan/frontier_lab
export PYTHONPATH="$base:$ref/scripts"
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
out="/tmp/c46_sc2_original-$SLURM_ARRAY_JOB_ID/run-$SLURM_ARRAY_TASK_ID-attempt-${SLURM_RESTART_COUNT:-0}"
dest="$base/original-$SLURM_ARRAY_JOB_ID/run-$SLURM_ARRAY_TASK_ID-attempt-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$dest"
df -h /tmp
export TMPDIR="/tmp/sc2-temp-$SLURM_ARRAY_JOB_ID-$SLURM_ARRAY_TASK_ID"
mkdir -p "$TMPDIR"
"$ref/.venv-spykingcircus2/bin/python" hpc_sc2_original_c46.py "$base/benchmarks/c46/dataset.json" "$out"
rsync -rt --exclude=sorter/ --exclude=cache/ --exclude=run.json "$out/" "$dest/"
cp "$out/run.json" "$dest/run.json"
