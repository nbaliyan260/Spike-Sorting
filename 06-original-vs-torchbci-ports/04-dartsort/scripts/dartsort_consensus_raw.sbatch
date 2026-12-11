#!/bin/bash
#SBATCH --job-name=dart-pair-raw
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=raw-%j.log
set -euo pipefail
ref=/home/nazish.baliyan/frontier_lab
port=/l/users/nazish.baliyan/frontier_lab_dartsort_port/v2
export PYTHONPATH="$PWD:$port/scripts:$ref/scripts" PYTHONHASHSEED=42 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR="/tmp/dart-consensus-$SLURM_JOB_ID" MPLCONFIGDIR="$PWD/cache/mpl" NUMBA_CACHE_DIR="$PWD/cache/numba"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
py="$ref/.venv-dartsort/bin/python"
out="$PWD/raw-c14-$SLURM_JOB_ID"
"$py" hpc_dartsort_port.py "$ref/benchmarks/c14/dataset.json" first30s "$out" --consensus
"$py" - "$out" "$ref/data/c14/c14_extracellular_spikes.npy" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from validate_dartsort_consensus import load_native
from score_dartsort_port_checkpoints import best_group
out = Path(sys.argv[1])
truth = np.sort(np.load(sys.argv[2]).ravel().astype(np.int64))
truth = truth[truth < 900000]
assert len(truth) == 103
scores = {}
for part in ("primary", "guide", ""):
    result = load_native(out / "sorter" / part / "dartsort_sorting.npz")
    scores[part or "consensus"] = best_group(truth, result.times_samples, result.labels)
primary = load_native(out / "sorter/primary/dartsort_sorting.npz")
assert np.array_equal(result.labels_before_consensus, primary.labels)
assert np.array_equal(result.times_samples, primary.times_samples)
scores["seconds_from_raw"] = json.loads((out / "run.json").read_text())["seconds"]
(out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
PY
