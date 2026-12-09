#!/bin/bash
#SBATCH --job-name=spikesift-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/spikesift-install-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
if [[ ! -x .venv-spikesift/bin/python ]]; then .venv/bin/python -m venv .venv-spikesift; fi
p=.venv-spikesift/bin/python
$p -m pip install numpy==2.2.6 scipy==1.15.3 cython==3.0.12 setuptools==75.8.0 wheel==0.45.1 tqdm==4.67.1
$p -m pip install --no-build-isolation ./repos/spikesift
$p -m pip check
$p -m pip freeze > reports/spikesift-environment-${SLURM_JOB_ID}.txt
$p - <<'PY'
import json,inspect,subprocess
from pathlib import Path
from importlib.metadata import version
from spikesift import Recording,perform_spike_sorting
r=dict(status='environment_ready',versions={k:version(k) for k in ('spikesift','numpy','scipy','Cython','tqdm')},source_commit=subprocess.check_output(['git','-C','repos/spikesift','rev-parse','HEAD'],text=True).strip(),signature=str(inspect.signature(perform_spike_sorting)))
Path('reports/spikesift_environment.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
PY
$p -m unittest discover -s repos/spikesift/tests -v
