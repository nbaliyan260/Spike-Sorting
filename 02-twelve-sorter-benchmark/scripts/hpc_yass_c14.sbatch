#!/bin/bash
#SBATCH --job-name=c14-yass
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-yass-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the YASS benchmark root}"
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/matplotlib"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 PYTHONFAULTHANDLER=1
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
module load cuda-11.6
p=.venv-yass/bin/python
window="${1:-first30s}"
if [[ "$window" = full ]]; then
  $p - <<'PY'
import json, os
from pathlib import Path
parent=os.environ['YASS_PARENT_SHORT_JOB']
summary=json.loads(Path(f'reports/repeatability/c14_first30s_yass_{parent}_summary.json').read_text())
assert summary['status']=='completed_and_independently_verified'
assert summary['repeatability']['verified'] and len(summary['accuracy'])==2
assert len(summary["accuracy"]) == 2
print('Full C14 prerequisites verified:', parent, flush=True)
PY
fi
time "$p" scripts/hpc_yass_c14.py "$window"
result="results/c14_${window}_yass_${SLURM_JOB_ID}"

$p scripts/finalize_c14_variant.py "$result"
if [[ "$window" = first30s && "${2:-}" = --submit-full ]]; then
  full_job=$(sbatch --parsable --time=24:00:00 \
    --export="ALL,YASS_PARENT_SHORT_JOB=${SLURM_JOB_ID}" scripts/hpc_yass_c14.sbatch full)
  printf '%s\n' "$full_job" > "reports/yass-full-after-${SLURM_JOB_ID}.job"
  echo "Full C14 pair submitted as $full_job"
fi
