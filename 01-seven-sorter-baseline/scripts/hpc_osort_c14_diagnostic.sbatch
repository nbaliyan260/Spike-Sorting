#!/bin/bash -l
#SBATCH --job-name=osort-c14-check
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/osort-c14-check-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
module load matlab2020b
matlab -batch "addpath('scripts');hpc_osort_c14_diagnostic(0)"
