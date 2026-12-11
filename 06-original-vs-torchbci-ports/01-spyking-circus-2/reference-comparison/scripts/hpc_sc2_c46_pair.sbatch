#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=20:00:00
#SBATCH --output=sc2-%j.log
set -euo pipefail

window=${1:?Pass first30s or full}
root=/l/users/nazish.baliyan/frontier_lab_sc2_c46
port=/l/users/nazish.baliyan/frontier_lab_sc2_port
reference=/home/nazish.baliyan/frontier_lab
cd "$root"
out="pair-$window-$SLURM_JOB_ID-attempt-${SLURM_RESTART_COUNT:-0}"
export PYTHONPATH="$root:$port:$reference/scripts"
export XDG_CACHE_HOME="$root/.cache" MPLCONFIGDIR="$root/.mpl" NUMBA_CACHE_DIR="$root/.numba"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$root/tmp/$out"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
python="$reference/.venv-spykingcircus2/bin/python"
manifest="$root/benchmarks/c46/dataset.json"
"$python" -u hpc_sc2_port_pair.py "$window" "$out" --manifest "$manifest"
"$python" verify_sc2_port_pair.py "$out" "$out/verified_hpc.json" --dataset "$manifest" --ground-truth "$root/data/c46/c46_extracellular_spikes.npy"
