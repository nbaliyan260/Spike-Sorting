#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.log
set -euo pipefail
study=$SLURM_SUBMIT_DIR
project=${HOME}/frontier_lab
export PYTHONPATH="$study/final:$project/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ds=$1
if [[ "$ds" == c14 ]]; then
    archive=${HOME}/frontier_lab_sc2_port/full-raw-pair-325127
    dataset_root=$project
else
    dataset_root=${HOME}/frontier_lab_sc2_c46
    archive="$dataset_root/pair-full-326146-attempt-0"
fi
exec "$project/.venv-spykingcircus2/bin/python" "$study/final/finalize_sc2_refinement_runs.py" "$ds" --study "$study" --archive "$archive" --ground-truth "$dataset_root/data/$ds/${ds}_extracellular_spikes.npy"
