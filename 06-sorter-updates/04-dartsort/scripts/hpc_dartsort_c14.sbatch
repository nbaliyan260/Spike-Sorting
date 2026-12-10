#!/bin/bash
#SBATCH --job-name=c14-dartsort
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-dartsort-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR=/tmp/nazish-dartsort-${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
window="${1:-first30s}"
if [[ "$window" = full ]]; then
  .venv-dartsort/bin/python - <<'PY'
import json, os
from pathlib import Path
parent = os.environ['DARTSORT_PARENT_SHORT_JOB']
p = Path(f'reports/repeatability/c14_first30s_dartsort_{parent}_summary.json')
d = json.loads(p.read_text())
assert d['status'] == 'completed_and_independently_verified'
assert d['repeatability']['verified']
assert len(d['accuracy']) == 2
assert Path(f'results/c14_first30s_dartsort_{parent}/export_verification.json').exists()
print('Full C14 prerequisite passed:', parent, flush=True)
PY
fi
.venv-dartsort/bin/python scripts/hpc_dartsort_c14.py "$window"
.venv-dartsort/bin/python scripts/verify_dartsort_export.py "results/c14_${window}_dartsort_${SLURM_JOB_ID}"
.venv-dartsort/bin/python scripts/finalize_c14_variant.py "results/c14_${window}_dartsort_${SLURM_JOB_ID}"
if [[ "$window" = first30s && "${2:-}" = --submit-full ]]; then
  # Continue only after both short runs and independent checks succeeded.
  full_job=$(sbatch --parsable --time=24:00:00 --mem=64G \
    --export="ALL,DARTSORT_PARENT_SHORT_JOB=${SLURM_JOB_ID}" \
    scripts/hpc_dartsort_c14.sbatch full)
  printf '%s\n' "$full_job" > "reports/dartsort-full-after-${SLURM_JOB_ID}.job"
  echo "Full C14 pair submitted as $full_job"
fi
