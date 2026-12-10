#!/bin/bash
#SBATCH --job-name=sc2-filter-c14
#SBATCH --partition=ws-ia
#SBATCH --nodelist=ws-l4-010
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=20:00:00
#SBATCH --output=filter-%j.log
set -euo pipefail
root=$SLURM_SUBMIT_DIR
lab=/home/nazish.baliyan/frontier_lab
port=/l/users/nazish.baliyan/frontier_lab_sc2_port
out="$root/full-$SLURM_JOB_ID-attempt-${SLURM_RESTART_COUNT:-0}"
export PYTHONPATH="$root:$lab/scripts"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$root/tmp/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
export XDG_CACHE_HOME="$root/.cache" NUMBA_CACHE_DIR="$root/.numba" MPLCONFIGDIR="$root/.mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
python="$lab/.venv-spykingcircus2/bin/python"
"$python" "$root/check_setup.py" "$root" "$port/full-raw-pair-325127" "$root/setup-$SLURM_JOB_ID.json"
"$python" -u "$root/hpc_sc2_port_pair.py" full "$out"
"$python" "$root/verify_sc2_port_pair.py" "$out" "$out/verified.json" --dataset "$lab/benchmarks/c14/dataset.json" --ground-truth "$lab/data/c14/c14_extracellular_spikes.npy"
