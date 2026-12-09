#!/bin/bash
#SBATCH --job-name=hs2-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the thesis project directory}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
venv="$PWD/.venv-herdingspikes"
if [[ ! -x "$venv/bin/python" ]]; then
    .venv/bin/python -m venv "$venv"
fi
"$venv/bin/python" -m pip install --upgrade pip setuptools wheel
"$venv/bin/python" -m pip install 'numpy==2.2.6' 'scipy==1.13.1' cython 'spikeinterface==0.105.4'
mkdir -p references/herdingspikes
"$venv/bin/python" -m pip download --no-deps --no-binary=:all: --no-build-isolation \
    --dest references/herdingspikes 'herdingspikes==0.4.6'
"$venv/bin/python" -m pip install --no-build-isolation references/herdingspikes/herdingspikes-0.4.6.tar.gz
"$venv/bin/python" -m pip check
"$venv/bin/python" -m pip freeze > "reports/herdingspikes-environment-${SLURM_JOB_ID}.txt"
"$venv/bin/python" - <<'PY'
import json
from importlib.metadata import version
import herdingspikes
import spikeinterface.sorters as ss
print(json.dumps({"herdingspikes": version("herdingspikes"),
                  "spikeinterface": version("spikeinterface"),
                  "installed_sorters": ss.installed_sorters(),
                  "lightning_detection_import": bool(herdingspikes.HSDetectionLightning)}, indent=2))
assert "herdingspikes" in ss.installed_sorters()
PY
