#!/bin/bash
#SBATCH --job-name=original-tdc2
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=tdc2-%j.log
set -euo pipefail
reference=/home/nazish.baliyan/frontier_lab
cd /l/users/nazish.baliyan/frontier_lab_tdc2_original
p="$reference/.venv-tridesclous2/bin/python"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export TDC2_SORTER_SCRATCH
TDC2_SORTER_SCRATCH=$(mktemp -d "/tmp/tdc2-${SLURM_JOB_ID}.XXXXXX")
"$p" - <<'PY'
import hashlib, inspect, json
from pathlib import Path
from spikeinterface.sorters import Tridesclous2Sorter
source = Path(inspect.getfile(Tridesclous2Sorter))
expected = json.loads(Path("reports/tridesclous2_environment.json").read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected["source_sha256"]
PY
if [[ "$#" -eq 0 ]]; then set -- c14 c46; fi
for dataset in "$@"; do
    [[ "$dataset" = c14 || "$dataset" = c46 ]]
    data="$reference"
    if [[ "$dataset" = c46 ]]; then
        data=/l/users/nazish.baliyan/frontier_lab_sc2_c46
    fi
    for window in first30s full; do
        "$p" scripts/hpc_tridesclous2_c14.py "$window" --manifest "$data/benchmarks/$dataset/dataset.json"
        pair="results/${dataset}_${window}_tridesclous2_${SLURM_JOB_ID}"
        "$p" scripts/verify_tridesclous2_export.py "$pair"
        "$p" scripts/verify_c14_variant_repeatability.py "$pair" "$pair/repeatability_hpc.json"
    done
done
