#!/bin/bash -l
#SBATCH --job-name=osort-preflight
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/osort-preflight-%j.out
set -euo pipefail
cd /home/nazish.baliyan/frontier_lab
module load matlab2020b
matlab -batch "addpath('scripts');osort_matlab_preflight"
