#!/bin/bash
#SBATCH --job-name=tdc2-trace
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
dataset=${1:?}
window=${2:?}
shift 2
jobroot="$SLURM_SUBMIT_DIR"
envroot=/l/users/nabeel.jamshed/tdc2_c14_gpu_20261208
export PYTHONPATH="$jobroot:$jobroot/scripts:$envroot/scripts"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tdc2-trace-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
manifest="$jobroot/benchmarks/$dataset/dataset.json"
if [[ "$dataset:$window" == c14:first30s ]]; then
    mkdir -p "$scratch/benchmarks/c14" "$scratch/data/c14"
    cp "$manifest" "$scratch/benchmarks/c14/"
    ln -s "$envroot"/data/c14/{chanMap.mat,c14_extracellular_spikes.npy,c14_expt_meta.csv} "$scratch/data/c14/"
    head -c 691200000 "$envroot/data/c14/c14_npx_raw.bin" > "$scratch/data/c14/c14_npx_first30s.bin"
    manifest="$scratch/benchmarks/c14/dataset.json"
fi
out="$jobroot/results/$dataset-$window-$SLURM_JOB_ID"
mkdir -p "$out"
for mode in "$@"; do
    if [[ "$mode" == original-* ]]; then
        "$envroot/venv/bin/python" scripts/tdc2_controlled_reference.py "$manifest" "$out/$mode" --mode "$mode" --window "$window"
        continue
    fi
    for run in 1 2; do
        export TDC2_PORT_SCRATCH="$scratch/$mode-$run"
        "$envroot/venv/bin/python" scripts/trace_tdc2_port_stages.py "$mode" "$window" "$manifest" "$out/$mode-$run"
        rm -rf -- "$TDC2_PORT_SCRATCH"
    done
done
