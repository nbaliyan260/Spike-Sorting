#!/bin/bash
#SBATCH --job-name=tridesclous-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/tridesclous-install-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -x .venv-tridesclous/bin/python ]]; then .venv/bin/python -m venv .venv-tridesclous; fi
p=.venv-tridesclous/bin/python
$p -m pip install 'tridesclous==1.7.0' 'spikeinterface==0.105.4' 'numpy==2.2.6' h5py
$p -m pip check
$p -m pip freeze > reports/tridesclous-environment-${SLURM_JOB_ID}.txt
$p -c 'import tridesclous, spikeinterface.sorters as ss; print(ss.get_default_sorter_params("tridesclous"))'
