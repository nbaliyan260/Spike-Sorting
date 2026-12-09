#!/bin/bash
#SBATCH --job-name=lupin-port
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=lupin-%j.log
set -euo pipefail
dataset=${1:?}
window=${2:?}
root=${HOME}/frontier_lab_lupin_port
reference=${HOME}/frontier_lab
case "$dataset" in
    c14) data="$reference" ;;
    c46) data=${HOME}/frontier_lab_sc2_c46 ;;
    *) exit 2 ;;
esac
cd "$root"
out="results/${dataset}-${window}-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}"
manifest="$data/benchmarks/$dataset/dataset.json"
python="$reference/.venv-lupin/bin/python"
export PYTHONPATH="$root:$root/scripts:$reference/scripts"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export LUPIN_PORT_SCRATCH
LUPIN_PORT_SCRATCH=$(mktemp -d "/tmp/lupin-port-${SLURM_JOB_ID}.XXXXXX")
mkdir -p results
"$python" scripts/hpc_sc2_port_pair.py "$window" "$out" --manifest "$manifest" --sorter lupin
"$python" scripts/verify_sc2_port_pair.py "$out" "$out/verified_hpc.json" --dataset "$manifest" --ground-truth "$data/data/$dataset/${dataset}_extracellular_spikes.npy"
