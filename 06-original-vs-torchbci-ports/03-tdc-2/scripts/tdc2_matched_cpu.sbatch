#!/bin/bash
#SBATCH --job-name=tdc2-cpu-30
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l1-021
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/cpu-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
out="cpu-$SLURM_JOB_ID"
mkdir "$out"
echo "$SLURMD_NODENAME" > "$out/node"
lscpu | awk -F ': *' '/^Model name:/ {print $2}' > "$out/cpu_model"
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" TDC2_SORTER_SCRATCH="${TMPDIR:-/tmp}"
cp "$HOME/frontier_lab/data/c14/c14_npx_raw.bin" data/c14/
echo 'b82d09d5d2428a02823c3ba9ac07c59e495ea3d9a577cd84028562542a2d09b2  data/c14/c14_npx_raw.bin' | sha256sum -c -
venv/bin/python -c 'import torch, spikeinterface, platform; assert torch.__version__ == "2.6.0+cu124" and spikeinterface.__version__ == "0.105.4" and not torch.cuda.is_available(); print(platform.python_version(), torch.__version__, spikeinterface.__version__)'
venv/bin/python -m pip freeze > "$out/environment.txt"
for index in $(seq -w 1 30); do
    dest="$out/run-$index"
    venv/bin/python scripts/tdc2_gpu_detection_pilot.py benchmarks/c14/dataset.json "$dest" --single cpu > "$out/run-$index.log" 2>&1
    echo "Completed $index at $(date -Iseconds)"
done
venv/bin/python scripts/tdc2_gpu_repeat_scores.py "$out" --device cpu
