#!/bin/bash
#SBATCH --job-name=klusta-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/klusta-install-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -x .venv-klusta/bin/python ]]; then .venv/bin/python -m venv .venv-klusta; fi
p=.venv-klusta/bin/python
$p -m pip install 'pip<25' 'setuptools<70' wheel 'Cython==0.29.37' 'numpy==1.23.5' 'scipy==1.10.1' 'h5py==3.8.0' 'click==8.1.8' six tqdm joblib nose
$p -m pip install --no-build-isolation ./repos/upstream/klustakwik2 ./repos/upstream/klusta-3.0.16
$p -m pip check
$p -m pip freeze > reports/klusta-environment-${SLURM_JOB_ID}.txt
$p -c 'import klusta, klustakwik2; from klusta.launch import klusta; print("IMPORT_CHECK_PASSED", klusta.__version__, klustakwik2.__version__)'
