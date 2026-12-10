#!/bin/bash
#SBATCH --job-name=dartsort-install
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/dartsort-install-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
test "$(git -C repos/dartsort rev-parse HEAD)" = e16ac402a0c5bbb4ca63ecbfc368905da7a1eafd
test -z "$(git -C repos/dartsort status --porcelain --untracked-files=no)"
# The system Python 3.12 lacks ensurepip; bootstrap virtualenv using the
# existing Python 3.10 without modifying the established benchmark env.
if ! .venv-dartsort/bin/python -m pip --version >/dev/null 2>&1; then
  .venv/bin/python -m venv .venv-dartsort-bootstrap
  .venv-dartsort-bootstrap/bin/python -m pip install virtualenv
  .venv-dartsort-bootstrap/bin/python -m virtualenv --python=/usr/bin/python3.12 .venv-dartsort
fi
p=.venv-dartsort/bin/python
$p -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
$p -m pip install ./repos/dartsort 'spikeinterface==0.105.4' 'numpy==2.2.6'
$p -m pip check
$p -m pip freeze > reports/dartsort-environment-${SLURM_JOB_ID}.txt
$p - <<'PY'
import dataclasses, hashlib, inspect, json, os, platform, subprocess
from pathlib import Path
from importlib.metadata import version
import torch, dartsort
assert torch.cuda.is_available(), 'CUDA unavailable'
assert version('dartsort') == '0.5.33'
assert version('spikeinterface') == '0.105.4'
x=torch.arange(100, device='cuda'); assert x.sum().item()==4950
p=Path(inspect.getfile(dartsort))
r={'status':'environment_ready','job_id':os.environ['SLURM_JOB_ID'], 'python':platform.python_version(),
   'versions':{x:version(x) for x in ('dartsort','spikeinterface','torch','numpy','scipy','numba','scikit-learn','dredge-ephys')},
   'commit':subprocess.check_output(['git','-C','repos/dartsort','rev-parse','HEAD'],text=True).strip(),
   'gpu':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
   'source_file':str(p),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
   'default_parameters':dataclasses.asdict(dartsort.DARTsortUserConfig())}
Path('reports/dartsort_environment.json').write_text(json.dumps(r,indent=2,default=str)+'\n')
print(json.dumps(r,default=str))
PY
