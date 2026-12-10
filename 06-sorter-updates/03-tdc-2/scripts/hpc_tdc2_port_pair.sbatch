#!/bin/bash
#SBATCH --job-name=tdc2-port
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=tdc2-%j.log
set -euo pipefail
dataset=${1:?}
window=${2:?}
root=/l/users/nazish.baliyan/frontier_lab_tdc2_port
reference=/home/nazish.baliyan/frontier_lab
case "$dataset" in
    c14) data="$reference" ;;
    c46) data=/l/users/nazish.baliyan/frontier_lab_sc2_c46 ;;
    *) exit 2 ;;
esac
cd "$root"
out="results/${dataset}-${window}-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}"
manifest="$data/benchmarks/$dataset/dataset.json"
python="$reference/.venv-tridesclous2/bin/python"
export PYTHONPATH="$root:$root/scripts:$reference/scripts"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export TDC2_PORT_SCRATCH
TDC2_PORT_SCRATCH=$(mktemp -d "/tmp/tdc2-port-${SLURM_JOB_ID}.XXXXXX")
mkdir -p results
"$python" scripts/hpc_sc2_port_pair.py "$window" "$out" --manifest "$manifest" --sorter tdc2
"$python" scripts/verify_sc2_port_pair.py "$out" "$out/verified_hpc.json" --dataset "$manifest" --ground-truth "$data/data/$dataset/${dataset}_extracellular_spikes.npy"
