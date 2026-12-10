#!/bin/bash
#SBATCH --job-name=spikesift-trace
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=spikesift-trace-%j.out
set -euo pipefail
cd ${HOME}/frontier_lab
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=${HOME}/frontier_lab_spikesift_profile_20261204
export PYTHONPATH="$PWD/scripts"
out="$study/spikesift_c14_profile_${SLURM_JOB_ID}"
mkdir "$out"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/spikesift-profile-XXXXXXXX")
trap 'rm -f "$scratch/connected.bin"; rmdir "$scratch"' EXIT
modes=(prepare plain timing timing trace)
if [[ "${1:-}" == detail ]]; then modes=(prepare detail detail); fi
for mode in "${modes[@]}"; do
  report="$out/$mode.json"
  if [[ -e "$report" ]]; then report="$out/${mode}_2.json"; fi
  .venv-spikesift/bin/python "${SPIKESIFT_PROFILER:-$study/profile_spikesift_c14.py}" "$mode" "$scratch/connected.bin" "$report"
done
