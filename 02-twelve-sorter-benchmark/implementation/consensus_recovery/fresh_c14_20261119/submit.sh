#!/bin/bash
set -euo pipefail
cd "$HOME"/frontier_lab_consensus_recovery/fresh_c14_20261119
exec 9>.submit.lock
flock -n 9
experiment="$PWD"
lab="$HOME"/frontier_lab
mkdir -p jobs logs proofs results
submit() {
    stage="$1"
    shift
    if [[ ! -s "$experiment/jobs/$stage" ]]; then
        sbatch --parsable "$@" > "$experiment/jobs/$stage"
    fi
    cat "$experiment/jobs/$stage"
}
cd "$lab"
dart=$(submit dartsort --job-name=c14-fresh-dartsort --time=24:00:00 --mem=64G --export=ALL,DARTSORT_PARENT_SHORT_JOB=295617 scripts/hpc_dartsort_c14.sbatch full)
ks=$(submit ks4 --job-name=c14-fresh-ks4 --mem=64G --time=04:00:00 scripts/hpc_c14_ks4_baseline.sbatch full)
circus=$(submit circus --job-name=c14-fresh-circus --time=04:00:00 scripts/hpc_c14_circus_pair.sbatch full)
cd "$experiment"
score=$(submit score --dependency="afterok:$dart:$ks:$circus" --kill-on-invalid-dep=yes score.sbatch "$dart" "$ks" "$circus")
printf 'dartsort=%s\nks4=%s\ncircus=%s\nscore=%s\n' "$dart" "$ks" "$circus" "$score"
