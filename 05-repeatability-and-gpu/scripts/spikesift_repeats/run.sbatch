#!/bin/bash
#SBATCH --job-name=spikesift-30-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=80G
#SBATCH --time=01:45:00
#SBATCH --output=spikesift-30-%j.out
set -euo pipefail
export STUDY="$SLURM_SUBMIT_DIR"
cd ${HOME}/frontier_lab
export PYTHONPATH="$STUDY:$PWD/scripts"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT="$STUDY/results-$SLURM_JOB_ID"
mkdir "$OUT"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/spikesift-30-XXXXXXXX")
export BINARY="$scratch/connected.bin"
trap 'rm -f "$BINARY"; rmdir "$scratch"' EXIT
.venv-spikesift/bin/python "$STUDY/run.py" "$BINARY" "$OUT"
chmod 444 "$BINARY"
srun --ntasks=6 --cpu-bind=cores --kill-on-bad-exit=1 bash -eu -c '
 for ((i=SLURM_PROCID+1; i<=30; i+=SLURM_NTASKS)); do
   .venv-spikesift/bin/python "$STUDY/run.py" "$BINARY" "$OUT" --run "$i"
 done'
