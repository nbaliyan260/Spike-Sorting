#!/bin/bash
#SBATCH --job-name=tdc2-rivals
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rivals-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
prior=/l/users/nabeel.jamshed/tdc2_port_trace_20261210_G6CBYV
envroot=/l/users/nabeel.jamshed/tdc2_c14_gpu_20261208
export PYTHONPATH="$prior/final_seeded:$prior/scripts:$envroot/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
TDC2_PORT_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/tdc2-rival-$SLURM_JOB_ID.XXXXXX")
export TDC2_PORT_SCRATCH
trap 'rm -rf -- "$TDC2_PORT_SCRATCH"' EXIT
"$envroot/venv/bin/python" scripts/tdc2_rival_replay.py "$PWD/benchmarks/c14/dataset.json" "$prior/results/c14-full-363810/final-port-$1" "$PWD/results/run-$1"
