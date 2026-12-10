#!/bin/bash
#SBATCH --job-name=tdc2-group
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/group-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source_root=/l/users/nabeel.jamshed/tdc2_port_trace_20261210_G6CBYV
envroot=/l/users/nabeel.jamshed/tdc2_c14_gpu_20261208
dataset=${1:?}
case "$dataset" in
    c14) run=c14-full-363810 ;;
    c46) run=c46-full-363811 ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$source_root/final_seeded:$source_root/scripts:$envroot/scripts"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
TDC2_PORT_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/tdc2-group-$SLURM_JOB_ID.XXXXXX")
export TDC2_PORT_SCRATCH
trap 'rm -rf -- "$TDC2_PORT_SCRATCH"' EXIT
"$envroot/venv/bin/python" scripts/tdc2_c14_group_trace.py "$PWD/benchmarks/$dataset/dataset.json" "$source_root/results/$run/final-port-1" "$PWD/results/$dataset-$SLURM_JOB_ID"
