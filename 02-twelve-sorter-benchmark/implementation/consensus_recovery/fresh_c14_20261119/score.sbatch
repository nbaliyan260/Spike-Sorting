#!/bin/bash
#SBATCH --job-name=c14-fresh-consensus
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
lab="$HOME"/frontier_lab
py="$lab/.venv-dartsort/bin/python"
method="$PWD/../implementation/consensus_recovery"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$py" -B "$method/test_recovery.py"
dart="$lab/results/c14_full_dartsort_$1"
ks4="$lab/results/c14_full_ks4_$2"
circus="$lab/results/c14_full_circus_pair_$3"
for folder in "$dart" "$ks4" "$circus"; do
    "$py" -B "$lab/scripts/verify_c14_benchmark.py" "$folder/benchmark.json" "$PWD/proofs/$(basename "$folder")_accuracy.json"
done
for variant in original stable_anchor; do
    pair="$PWD/results/$variant"
    for i in 1 2; do
        d="$dart/run-$i"
        c="$lab/results/c14-full_spyking_circus_v1_${3}_run-$i"
        k="$ks4/run-$i"
        inputs=("$d" "$c" "$k")
        if [[ "$variant" == stable_anchor ]]; then inputs=("$c" "$d" "$k"); fi
        mkdir -p "$pair"
        for dir in "${inputs[@]}"; do
            sha256sum "$dir/spike_times.npy" "$dir/spike_clusters.npy"
        done > "$pair/run-$i-inputs.sha256"
        "$py" -B "$method/recover.py" "${inputs[@]}" "$pair/run-$i" --fs 30000
    done
    "$py" -B "$method/evaluate.py" "$pair"
done
date -Is
echo "Fresh upstream runs and both consensus versions completed successfully."
