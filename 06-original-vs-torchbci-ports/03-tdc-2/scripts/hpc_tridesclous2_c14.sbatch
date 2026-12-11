#!/bin/bash
#SBATCH --job-name=c14-tridesclous2
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-tridesclous2-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
p=.venv-tridesclous2/bin/python
window="${1:-first30s}"
if [[ "$window" = full ]]; then
  $p - <<'PY'
import json, os
from pathlib import Path
parent=os.environ['TRIDESCLOUS2_PARENT_SHORT_JOB']
summary=json.loads(Path(f'reports/repeatability/c14_first30s_tridesclous2_{parent}_summary.json').read_text())
assert summary['status']=='completed_and_independently_verified'
assert summary['repeatability']['verified'] and len(summary['accuracy'])==2
assert json.loads(Path(f'results/c14_first30s_tridesclous2_{parent}/export_verification.json').read_text())['verified']
print('Full C14 prerequisites verified:', parent, flush=True)
PY
fi
$p scripts/hpc_tridesclous2_c14.py "$window"
result="results/c14_${window}_tridesclous2_${SLURM_JOB_ID}"
$p scripts/verify_tridesclous2_export.py "$result"
$p scripts/finalize_c14_variant.py "$result"
if [[ "$window" = first30s && "${2:-}" = --submit-full ]]; then
  full_job=$(sbatch --parsable --time=24:00:00 --mem=64G \
    --export="ALL,TRIDESCLOUS2_PARENT_SHORT_JOB=${SLURM_JOB_ID}" scripts/hpc_tridesclous2_c14.sbatch full)
  printf '%s\n' "$full_job" > "reports/tridesclous2-full-after-${SLURM_JOB_ID}.job"
  echo "Full C14 pair submitted as $full_job"
fi
