#!/bin/bash
#SBATCH --job-name=spikesift-bandpass
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=spikesift-bandpass-%j.out
set -euo pipefail
study="$SLURM_SUBMIT_DIR"
cd ${HOME}/frontier_lab
export PYTHONPATH="$study:$PWD/scripts"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$study/run-$SLURM_JOB_ID"
mkdir "$out"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/spikesift-bandpass-XXXXXXXX")
trap 'rm -f "$scratch/connected.bin"; rmdir "$scratch"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/device.txt"
/usr/local/cuda-12.2/bin/nvcc -ccbin /usr/bin/g++-12 -O3 -arch=sm_89 --fmad=false -shared -Xcompiler -fPIC "$study/filter.cu" -o "$out/filter.so"
sha256sum "$study/filter.cu" "$study/compare.py" "$out/filter.so" > "$out/build.sha256"
for phase in prepare pilot cpu gpu gpu cpu reftrace validate; do
  report="$out/$phase.json"
  if [[ -e "$report" ]]; then report="$out/${phase}_2.json"; fi
  .venv-spikesift/bin/python "$study/compare.py" "$phase" "$scratch/connected.bin" "$out/filter.so" "$report"
done
