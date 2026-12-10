#!/bin/bash
#SBATCH --job-name=spikesift-30-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=spikesift-30-gpu-%j.out
set -euo pipefail
export STUDY="$SLURM_SUBMIT_DIR"
previous=${HOME}/frontier_lab_spikesift_bandpass_20261204
export LIBRARY="$previous/run-351256/filter.so"
cd ${HOME}/frontier_lab
export PYTHONPATH="$STUDY:$previous:$PWD/scripts"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT="$STUDY/results-$SLURM_JOB_ID"
mkdir "$OUT"
sha256sum -c "$previous/run-351256/build.sha256" > "$OUT/build_verification.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,compute_mode --format=csv > "$OUT/device.txt"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/spikesift-gpu-30-XXXXXXXX")
export BINARY="$scratch/connected.bin"
trap 'rm -f "$BINARY"; rmdir "$scratch"' EXIT
.venv-spikesift/bin/python "$STUDY/run.py" "$BINARY" "$OUT"
chmod 444 "$BINARY"
srun --ntasks=5 --gpu-bind=none --cpu-bind=cores --kill-on-bad-exit=1 bash -eu -c '
 for ((i=SLURM_PROCID+1; i<=30; i+=SLURM_NTASKS)); do
   .venv-spikesift/bin/python "$STUDY/run.py" "$BINARY" "$OUT" --run "$i" --gpu-library "$LIBRARY"
 done'
