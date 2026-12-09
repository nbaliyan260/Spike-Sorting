#!/bin/bash -l
#SBATCH --job-name=kiasort-preflight
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/kiasort-preflight-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
module load matlab2020b
hostname
command -v matlab
matlab -batch "addpath('scripts'); kiasort_matlab_preflight"
