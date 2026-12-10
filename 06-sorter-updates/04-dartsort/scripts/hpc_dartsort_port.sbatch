#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=dart-%j.log
set -euo pipefail
dataset=${1:?c14 or c46}
window=${2:?first30s or full}
case "$dataset" in
  c14) data=/home/nazish.baliyan/frontier_lab ;;
  c46) data=/l/users/nazish.baliyan/frontier_lab_sc2_c46 ;;
  *) exit 2 ;;
esac
ref=/home/nazish.baliyan/frontier_lab
root="$PWD"
out="$root/${dataset}_${window}_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
export PYTHONPATH="$root:$root/scripts:$ref/scripts"
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export XDG_CACHE_HOME="$root/cache" NUMBA_CACHE_DIR="$root/cache/numba" MPLCONFIGDIR="$root/cache/mpl"
export TMPDIR="/tmp/dart-port-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
python="$ref/.venv-dartsort/bin/python"
manifest="$data/benchmarks/$dataset/dataset.json"
if [[ "$window" == fitted ]]; then
  parent=${3:?pass pilot output directory}
  exec "$python" scripts/replay_dartsort_fitted_stages.py "$manifest" "$parent/run-1" "$out"
fi
if [[ "$window" == replay ]]; then
  parent=${3:?pass pilot output directory}
  exec "$python" scripts/validate_dartsort_port_pilot.py "$manifest" "$parent/run-1" "$root/replay-${dataset}-$SLURM_JOB_ID.json"
fi
if [[ "$window" == full ]]; then
  pilot_job=${3:?pass verified pilot job ID}
  "$python" -c 'import glob,json,sys; paths=glob.glob(f"{sys.argv[1]}_first30s_{sys.argv[2]}_*/repeatability_proof.json"); assert any(json.load(open(p))["verified"] for p in paths)' "$dataset" "$pilot_job"
fi
if [[ "$window" == first30s ]]; then
  "$python" scripts/hpc_dartsort_port.py "$manifest" "$window" "$out/stage-validation" --audit
fi
for i in 1 2; do
  "$python" scripts/hpc_dartsort_port.py "$manifest" "$window" "$out/run-$i"
done
"$python" scripts/verify_dartsort_port_pair.py "$out" "$manifest" "$data/data/$dataset/${dataset}_extracellular_spikes.npy"
