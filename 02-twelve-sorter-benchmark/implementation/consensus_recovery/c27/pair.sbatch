#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
lab="$HOME"/frontier_lab
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
case "$1" in
  dartsort)
    export TMPDIR="/tmp/benchmark-dartsort-${SLURM_JOB_ID}"
    mkdir -p "$TMPDIR"
    export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
    pair="$PWD/results/dartsort_$SLURM_JOB_ID"
    mkdir "$pair"
    for i in 1 2; do
        "$lab/.venv-dartsort/bin/python" scripts/hpc_dartsort_c27.py full --worker --seed 42 --output "$pair/run-$i"
    done
    "$lab/.venv-dartsort/bin/python" scripts/verify_dartsort_export.py "$pair"
    ;;
  ks4)
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    "$lab/.venv/bin/python" scripts/hpc_c27_ks4_baseline.py full
    ;;
  circus)
    venv="$lab/.venv-spyking-circus-v1"
    export PATH="$venv/bin:$PATH" LD_LIBRARY_PATH="$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HYDRA_LAUNCHER=fork QT_QPA_PLATFORM=offscreen
    for i in 1 2; do
        "$venv/bin/python" scripts/hpc_spyking_circus_v1.py c27-full --run-label "run-$i" --memory-chunk-seconds 30
    done
    ;;
  score)
    method="$PWD/implementation/consensus_recovery"
    py="$lab/.venv-dartsort/bin/python"
    for variant in original stable_anchor; do
        pair="$PWD/results/consensus_${variant}_$SLURM_JOB_ID"
        for i in 1 2; do
            dart="$PWD/results/dartsort_$2/run-$i"
            circus="$PWD/results/c27-full_spyking_circus_v1_$4_run-$i"
            ks4="$PWD/results/c27_full_ks4_$3/run-$i"
            inputs=("$dart" "$circus" "$ks4")
            if [[ "$variant" == stable_anchor ]]; then inputs=("$circus" "$dart" "$ks4"); fi
            "$py" "$method/recover.py" "${inputs[@]}" "$pair/run-$i" --fs 30000
        done
        "$py" "$method/evaluate.py" "$pair"
    done
    ;;
  *) exit 2 ;;
esac
