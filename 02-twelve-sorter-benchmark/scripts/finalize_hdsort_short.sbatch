#!/bin/bash
#SBATCH --job-name=hdsort-verify
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/hdsort-verify-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-hdsort/bin/python - <<'PY'
import json,hashlib
from pathlib import Path
p=Path('results/c14_first30s_hdsort_297733')
audit=json.loads((p/'hdf5_checksum_audit.json').read_text())
for a in audit:
 assert a['verified'] and a['recorded_open_handle_hash']==a['reproduced_open_handle_hash']
 policy_path=p/f"run-{a['run']}/export_policy.json"
 policy=json.loads(policy_path.read_text())
 src=policy_path.parent/policy['source']
 assert hashlib.sha256(src.read_bytes()).hexdigest()==a['stable_closed_file_hash']
 backup=policy_path.with_name('export_policy_before_checksum_repair.json')
 if not backup.exists(): backup.write_text(policy_path.read_text())
 policy['source_sha256']=a['stable_closed_file_hash']
 policy['checksum_repair']='Recorded after closing SI r+ HDF5 handle; exact before/during/after hash cycle reproduced in hdf5_checksum_audit.json; event data unchanged.'
 policy_path.write_text(json.dumps(policy,indent=2)+'\n')
PY
.venv-hdsort/bin/python scripts/verify_hdsort_export.py results/c14_first30s_hdsort_297733
.venv-hdsort/bin/python scripts/finalize_c14_variant.py results/c14_first30s_hdsort_297733
if [[ ! -f reports/hdsort-full-after-297733.job ]]; then
  full_job=$(sbatch --parsable --time=24:00:00 --mem=64G --export=ALL,HDSORT_PARENT_SHORT_JOB=297733 scripts/hpc_hdsort_c14.sbatch full)
  printf '%s\n' "$full_job" > reports/hdsort-full-after-297733.job
  echo "Full pair submitted: $full_job"
fi
