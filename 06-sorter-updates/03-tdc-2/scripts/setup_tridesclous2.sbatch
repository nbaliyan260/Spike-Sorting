#!/bin/bash
#SBATCH --job-name=tridesclous2-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tridesclous2-install-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
.venv-lupin/bin/python -m pip freeze > reports/tridesclous2-reference-requirements.txt
if [[ ! -x .venv-tridesclous2/bin/python ]]; then .venv/bin/python -m venv .venv-tridesclous2; fi
p=.venv-tridesclous2/bin/python
$p -m pip install -r reports/tridesclous2-reference-requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
$p -m pip check
$p -m pip freeze > reports/tridesclous2-environment-${SLURM_JOB_ID}.txt
$p - <<'PY'
import inspect,json,hashlib
from pathlib import Path
import spikeinterface.sorters as ss
from importlib.metadata import version
assert version('spikeinterface')=='0.105.4'
assert version('torch')=='2.6.0+cpu'
assert 'tridesclous2' in ss.installed_sorters()
p=Path(inspect.getfile(ss.Tridesclous2Sorter))
report={'status':'environment_ready','sorter_version':ss.Tridesclous2Sorter.get_sorter_version(),'versions':{x:version(x) for x in ('spikeinterface','torch','numpy','scipy','numba','scikit-learn','zarr')},'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_file':str(p),'default_parameters':ss.get_default_sorter_params('tridesclous2')}
Path('reports/tridesclous2_environment.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
PY
