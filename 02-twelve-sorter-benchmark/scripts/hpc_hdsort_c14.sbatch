#!/bin/bash
#SBATCH --job-name=c14-hdsort
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-hdsort-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
export PATH="$HOME"/frontier_lab/scripts/hdsort_bin:$PATH
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 MPLBACKEND=Agg
export MCR_CACHE_ROOT=/tmp/benchmark-hdsort-mcr-${SLURM_JOB_ID}
export SINGULARITYENV_MCR_CACHE_ROOT="$MCR_CACHE_ROOT"
export SINGULARITY_CACHEDIR="$HOME"/frontier_lab/containers/cache
mkdir -p "$MCR_CACHE_ROOT"
window="${1:-first30s}"
if [[ "$window" = full ]]; then
  .venv-hdsort/bin/python - <<'PY'
import json,os
from pathlib import Path
parent=os.environ['HDSORT_PARENT_SHORT_JOB']
d=json.loads(Path(f'reports/repeatability/c14_first30s_hdsort_{parent}_summary.json').read_text())
assert d['status']=='completed_and_independently_verified' and d['repeatability']['verified']
assert len(d['accuracy'])==2
assert Path(f'results/c14_first30s_hdsort_{parent}/export_verification.json').exists()
print('Full C14 prerequisite passed:',parent,flush=True)
PY
fi
.venv-hdsort/bin/python scripts/hpc_hdsort_c14.py "$window"
.venv-hdsort/bin/python scripts/verify_hdsort_export.py "results/c14_${window}_hdsort_${SLURM_JOB_ID}"
.venv-hdsort/bin/python scripts/finalize_c14_variant.py "results/c14_${window}_hdsort_${SLURM_JOB_ID}"
if [[ "$window" = first30s && "${2:-}" = --submit-full ]]; then
  full_job=$(sbatch --parsable --time=24:00:00 --mem=64G \
    --export="ALL,HDSORT_PARENT_SHORT_JOB=${SLURM_JOB_ID}" scripts/hpc_hdsort_c14.sbatch full)
  printf '%s\n' "$full_job" > "reports/hdsort-full-after-${SLURM_JOB_ID}.job"
  echo "Full C14 pair submitted as $full_job"
fi
