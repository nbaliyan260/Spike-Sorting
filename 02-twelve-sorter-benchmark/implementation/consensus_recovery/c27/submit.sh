#!/bin/bash
set -euo pipefail
cd "$HOME"/frontier_lab_consensus_recovery/c27
exec 9>.submit.lock
flock -n 9
py="$HOME"/frontier_lab/.venv-dartsort/bin/python
"$py" -B prepare.py --verify-raw
mkdir -p jobs
submit() {
    stage="$1"
    shift
    if [[ ! -s "jobs/$stage" ]]; then
        sbatch --parsable --job-name="c27-$stage" "$@" > "jobs/$stage"
    fi
    cat "jobs/$stage"
}
gpu=--gres=gpu:nvidia-rtx-5000-ada-generation:1
dart=$(submit dartsort "$gpu" pair.sbatch dartsort)
ks=$(submit ks4 "$gpu" pair.sbatch ks4)
circus=$(submit circus pair.sbatch circus)
submit score --dependency="afterok:$dart:$ks:$circus" --kill-on-invalid-dep=yes pair.sbatch score "$dart" "$ks" "$circus"
