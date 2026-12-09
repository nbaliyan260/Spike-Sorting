#!/bin/bash
#SBATCH --job-name=yass-install
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/yass-install-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
module load cuda-11.6
export CC=/usr/bin/gcc-9 CXX=/usr/bin/g++-9
export PATH="$PWD/.venv-yass/bin:$PATH"
export PYTHONNOUSERSITE=1 MAX_JOBS=4 OMP_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST='8.6+PTX'
if [[ ! -x .venv-yass/bin/python ]]; then .venv/bin/python -m venv .venv-yass; fi
p="$PWD/.venv-yass/bin/python"
$p -m pip install 'pip<25' 'setuptools<70' wheel 'Cython<3' 'numpy==1.23.5'
$p -m pip install 'torch==1.13.1+cu116' --extra-index-url https://download.pytorch.org/whl/cu116
$p -m pip install --no-build-isolation 'pyyaml==5.4.1'
$p -m pip install 'scipy==1.10.1' 'scikit-learn==1.2.2' 'matplotlib<3.8' 'statsmodels<0.15' 'pandas<2.1'
build=$(mktemp -d "${TMPDIR:-/tmp}/yass-build-XXXXXXXX")
git -C repos/yass archive b18d13a69946c1fee28fbc1f67215d3a89d892af | tar -x -C "$build"
"$PWD/.venv-yass/bin/cython" -3 "$build/src/diptest/_diptest.pyx" -o "$build/src/diptest/_diptest.c"
sed -i 's/from collections import Mapping, MutableSequence/from collections.abc import Mapping, MutableSequence/' "$build/src/yass/config/config.py"
sed -i 's/from collections import Iterable/from collections.abc import Iterable/' "$build/src/yass/batch/reader.py"
$p scripts/yass_tensor_layout.py "$build/src/yass"
$p -m pip install --no-build-isolation "$build"
(cd "$build"/src/gpu_bspline_interp && $p -m pip install --no-build-isolation .)
(cd "$build"/src/gpu_rowshift && $p -m pip install --no-build-isolation .)
$p -m pip check
$p -m pip freeze > reports/yass-environment-${SLURM_JOB_ID}.txt
$p - <<'PY'
import torch, cudaSpline, rowshift, yass, json
from pathlib import Path
import yass.pipeline
assert torch.cuda.is_available()
x=torch.ones(32,device='cuda'); assert float(x.sum())==32
torch.cuda.synchronize()
Path('reports/yass_environment.json').write_text(json.dumps({'status':'imports_and_gpu_passed','torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)},indent=2))
PY
