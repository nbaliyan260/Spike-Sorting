#!/bin/bash
#SBATCH --job-name=sc2-stage-score
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=1-2
#SBATCH --output=stage-%A-%a.log
set -euo pipefail
study=$SLURM_SUBMIT_DIR
project=${HOME}/frontier_lab
cd "$project"
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$project/scripts"
conditions=(usual deterministic)
exec "$project/.venv-spykingcircus2/bin/python" "$study/sc2_c14_stage_accuracy.py" "$study" "${conditions[SLURM_ARRAY_TASK_ID-1]}"
