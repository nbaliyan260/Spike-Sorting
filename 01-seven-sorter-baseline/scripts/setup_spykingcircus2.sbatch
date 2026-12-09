#!/bin/bash
#SBATCH --job-name=spykingcircus2-install
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/spykingcircus2-install-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -x .venv-spykingcircus2/bin/python ]]; then .venv/bin/python -m venv .venv-spykingcircus2; fi
p=.venv-spykingcircus2/bin/python
$p -m pip install 'spikeinterface[spykingcircus2]==0.105.4' 'numpy==2.2.6' h5py
$p -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
$p -m pip check
$p -m pip freeze > reports/spykingcircus2-environment-${SLURM_JOB_ID}.txt
$p -c 'import torch, spikeinterface.sorters as ss; print(ss.get_default_sorter_params("spykingcircus2"))'
