#!/bin/bash
#SBATCH --job-name=dart-trace-read
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=collect-%j.log
set -euo pipefail
py=/home/nazish.baliyan/frontier_lab/.venv-dartsort/bin/python
baseline=/l/users/nazish.baliyan/frontier_lab_dartsort_port/v2/c14_full_326893_0
fit="$PWD/c14_full_${1:?paired GPU job}_0"
replay="$PWD/clustering_${2:?clustering job}_0"
export OPENBLAS_NUM_THREADS=1
status=0
if "$py" summarize_dartsort_port_trace.py fits "$fit" --baseline "$baseline" > "$fit/verified-fits.tmp"; then
    mv "$fit/verified-fits.tmp" "$fit/verified-fits.json"
else
    status=1
fi
if "$py" summarize_dartsort_port_trace.py replay "$replay" > "$replay/verified-replay.tmp"; then
    mv "$replay/verified-replay.tmp" "$replay/verified-replay.json"
else
    status=1
fi
exit "$status"
