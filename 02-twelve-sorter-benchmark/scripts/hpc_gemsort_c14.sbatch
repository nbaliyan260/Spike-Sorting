#!/bin/bash
#SBATCH --job-name=c14-gemsort
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-gemsort-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONHASHSEED=42 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib" MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=.venv-gemsort/bin/python
window="${1:?first30s or full}"
if [[ "$window" == full ]]; then
    "$p" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["window"]=="first30s" and d["status"]=="completed_and_independently_verified" and len(d["accuracy"])==2 and d["repeatability"]["verified"]' "reports/repeatability/c14_first30s_gemsort_${GEMSORT_PILOT:?}_summary.json"
fi
"$p" scripts/hpc_gemsort_c14.py "$window"
"$p" scripts/finalize_c14_variant.py "results/c14_${window}_gemsort_${SLURM_JOB_ID}"
if [[ "$window" == first30s ]]; then
    sbatch --parsable --time=24:00:00 --export="ALL,GEMSORT_PILOT=$SLURM_JOB_ID" scripts/hpc_gemsort_c14.sbatch full > "reports/gemsort-full-after-${SLURM_JOB_ID}.job"
fi
