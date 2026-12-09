#!/bin/bash
#SBATCH --job-name=gemsort-setup
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gemsort-setup-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export UV_PYTHON_BIN_DIR="$PWD/.cache/bin"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1
python3 -m pip install --no-cache-dir --target "$PWD/.bootstrap" 'uv==0.8.24'
uv="$PWD/.bootstrap/bin/uv"
"$uv" python install 3.9.23
"$uv" venv --python 3.9.23 .venv-gemsort
"$uv" pip install --python .venv-gemsort/bin/python 'numpy==1.23.5' 'scipy==1.10.1' 'pandas==1.5.3' 'matplotlib==3.7.5'
"$uv" pip freeze --python .venv-gemsort/bin/python > reports/gemsort-environment.txt
