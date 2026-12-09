#!/bin/bash
#SBATCH --job-name=c14-ironclust
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/c14-ironclust-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
export PATH="$HOME"/frontier_lab/scripts/ironclust_bin:$PATH
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=42
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 MPLBACKEND=Agg
export MCR_CACHE_ROOT=/tmp/benchmark-ironclust-mcr-${SLURM_JOB_ID}
export SINGULARITYENV_MCR_CACHE_ROOT="$MCR_CACHE_ROOT"
export SINGULARITY_CACHEDIR="$HOME"/frontier_lab/containers/cache
mkdir -p "$MCR_CACHE_ROOT"
window="${1:-first30s}"
if [[ "$window" = full ]]; then
  .venv-ironclust/bin/python - <<'PY'
import json,os
from pathlib import Path
parent=os.environ['IRONCLUST_PARENT_SHORT_JOB']
d=json.loads(Path(f'reports/repeatability/c14_first30s_ironclust_{parent}_summary.json').read_text())
assert d['status']=='completed_and_independently_verified' and d['repeatability']['verified']
assert len(d['accuracy'])==2
assert Path(f'results/c14_first30s_ironclust_{parent}/export_verification.json').exists()
print('Full C14 prerequisite passed:',parent,flush=True)
PY
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
.venv-ironclust/bin/python scripts/hpc_ironclust_c14.py "$window"
.venv-ironclust/bin/python scripts/verify_ironclust_export.py "results/c14_${window}_ironclust_${SLURM_JOB_ID}"
.venv-ironclust/bin/python scripts/finalize_c14_variant.py "results/c14_${window}_ironclust_${SLURM_JOB_ID}"
if [[ "$window" = first30s && "${2:-}" = --submit-full ]]; then
  full_job=$(sbatch --parsable --time=24:00:00 --mem=64G \
    --export="ALL,IRONCLUST_PARENT_SHORT_JOB=${SLURM_JOB_ID}" scripts/hpc_ironclust_c14.sbatch full)
  printf '%s\n' "$full_job" > "reports/ironclust-full-after-${SLURM_JOB_ID}.job"
  echo "Full C14 pair submitted as $full_job"
fi
