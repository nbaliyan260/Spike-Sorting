#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=04:00:00
#SBATCH --output=control-%j.log
set -euo pipefail
ref=/home/nazish.baliyan/frontier_lab
out="$PWD/c14_upstream_control_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
mkdir "$out"
export PYTHONPATH="$ref/scripts" PYTHONUNBUFFERED=1 PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export NUMBA_CACHE_DIR="$PWD/cache/numba" XDG_CACHE_HOME="$PWD/cache" MPLCONFIGDIR="$PWD/cache/mpl"
export TMPDIR="/tmp/dart-control-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$TMPDIR"
py="$ref/.venv-dartsort/bin/python"
for run in 1 2; do
  "$py" "$ref/scripts/hpc_dartsort_c14.py" first30s --worker --seed 42 --output "$out/run-$run"
done
"$py" "$ref/scripts/verify_dartsort_export.py" "$out"
"$py" - "$out" <<'PY'
import json, sys
from pathlib import Path
from hpc_dartsort_c14 import c14_inputs
from hpc_c14_ks4_baseline import paired_accuracy
from evaluate_spike_sorting import load_run, repeatability
from verify_c14_benchmark import independent_best_cluster
root = Path(sys.argv[1])
_, window, _, gt = c14_inputs("first30s")
scores, units = [], []
for run in (1, 2):
    t, l, u = load_run(root / f"run-{run}", window["n_samples_per_channel"])
    primary = paired_accuracy(gt, u, 30)
    proof = independent_best_cluster(gt, t, l, 30)
    assert all(primary[key] == value for key, value in proof.items())
    scores.append(proof)
    units.append(u)
r = dict(dataset="C14", window="first30s", implementation="Unmodified upstream DARTsort 0.5.33",
         accuracy=scores, repeatability=repeatability(*units)["reproducibility_score"])
(root / "scores.json").write_text(json.dumps(r, indent=2) + "\n")
print(r)
PY
