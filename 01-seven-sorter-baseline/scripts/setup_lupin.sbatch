#!/bin/bash
#SBATCH --job-name=lupin-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/lupin-install-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
.venv-spykingcircus2/bin/python -m pip freeze > reports/lupin-reference-requirements.txt
if [[ ! -x .venv-lupin/bin/python ]]; then .venv/bin/python -m venv .venv-lupin; fi
p=.venv-lupin/bin/python
$p -m pip install -r reports/lupin-reference-requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
$p -m pip check
$p -m pip freeze > reports/lupin-environment-${SLURM_JOB_ID}.txt
$p - <<'PY'
import inspect,json,hashlib
from pathlib import Path
import spikeinterface.sorters as ss
from importlib.metadata import version
assert version('spikeinterface')=='0.105.4'
assert version('torch')=='2.6.0+cpu'
assert 'lupin' in ss.installed_sorters()
p=Path(inspect.getfile(ss.LupinSorter))
report={'status':'environment_ready','sorter_version':ss.LupinSorter.get_sorter_version(),'versions':{x:version(x) for x in ('spikeinterface','torch','numpy','scipy','numba','scikit-learn','zarr')},'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_file':str(p),'default_parameters':ss.get_default_sorter_params('lupin')}
Path('reports/lupin_environment.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
PY
