#!/bin/bash
#SBATCH --job-name=c14-consensus-retest
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
lab="$HOME"/frontier_lab
python="$lab/.venv-dartsort/bin/python"
method=implementation/consensus_recovery
pair="$PWD/results/full_c14_$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p results
mkdir "$pair"
echo "Full C14 consensus only, archived upstream jobs 295687, 289589, 289506"
hostname
date -Is
"$python" -B "$method/test_recovery.py"
for variant in original stable_anchor; do
    pair="$PWD/results/retest_${variant}_$SLURM_JOB_ID"
    mkdir "$pair"
    for i in 1 2; do
        dart="$lab/results/c14_full_dartsort_295687/run-$i"
        circus="$lab/results/c14-full_spyking_circus_v1_289589_run-$i"
        ks4="$lab/results/c14_full_ks4_289506/run-$i"
        inputs=("$dart" "$circus" "$ks4")
        if [[ "$variant" == stable_anchor ]]; then inputs=("$circus" "$dart" "$ks4"); fi
        for dir in "${inputs[@]}"; do
            sha256sum "$dir/spike_times.npy" "$dir/spike_clusters.npy"
        done > "$pair/run-$i-inputs.sha256"
        "$python" -B "$method/recover.py" "${inputs[@]}" "$pair/run-$i" --fs 30000
    done
    "$python" -B "$method/evaluate.py" "$pair"
done
date -Is
echo "Both variants scored successfully."
