#!/bin/bash
#SBATCH --job-name=tdc2-gpu-30
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#SBATCH --output=logs/repeat-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
out=${1:-"repeats-$SLURM_JOB_ID"}
mkdir -p "$out"
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TDC2_SORTER_SCRATCH="${TMPDIR:-/tmp}"
if [[ -f "$out/node" ]] && [[ $(cat "$out/node") != "$SLURMD_NODENAME" ]]; then exit 3; fi
echo "$SLURMD_NODENAME" > "$out/node"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$out/gpu-$SLURM_JOB_ID.csv"
echo "b82d09d5d2428a02823c3ba9ac07c59e495ea3d9a577cd84028562542a2d09b2  data/c14/c14_npx_raw.bin" | sha256sum -c -
for index in $(seq -w 1 30); do
    dest="$out/run-$index"
    if [[ -s "$dest/single.json" ]]; then continue; fi
    tmp=$(mktemp -d "$out/.run-$index-XXXXXXXX")
    venv/bin/python scripts/tdc2_gpu_detection_pilot.py benchmarks/c14/dataset.json "$tmp/result" --single gpu > "$tmp/worker.log" 2>&1
    mv "$tmp/worker.log" "$tmp/result/worker.log"
    mv "$tmp/result" "$dest"
    rmdir "$tmp"
    echo "Completed $index on $(date -Iseconds)"
done
