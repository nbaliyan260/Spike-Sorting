#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --job-name=c27-download
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
py="$HOME"/frontier_lab/.venv-dartsort/bin/python
if [[ ! -f data/c27_npx_raw.bin ]]; then
    "$py" -B - <<'PY' || status=$?
import os
import sys
import hashlib
from pathlib import Path
from urllib.request import urlopen
data = Path("data")
url = "https://drive.usercontent.google.com/download?id=1SvMqlgKoGkjBhA5U-p9-OlaNzF-hHez6&export=download&confirm=t"
with urlopen(url, timeout=90) as response:
    if "html" in response.headers.get("Content-Type", "").lower():
        notice = response.read(8000).lower()
        if b"quota exceeded" in notice or b"too many users" in notice:
            print("Source quota still active.", flush=True)
            sys.exit(75)
        raise RuntimeError("Unexpected download notice")
    dest = data / ("download-" + os.environ["SLURM_JOB_ID"] + ".partial")
    digest = hashlib.md5()
    total = 0
    with dest.open("xb") as f:
        for block in iter(lambda: response.read(8 << 20), b""):
            total += len(block)
            if total > 18663187968:
                raise ValueError("Response exceeds expected size")
            digest.update(block)
            f.write(block)
    if total != 18663187968 or digest.hexdigest() != "3e4e46080e4fc73ac17bb0d643d836a2":
        raise ValueError("Size or DataLad checksum mismatch")
    dest.rename(data / "c27_npx_raw.bin")
PY
    if [[ "${status:-0}" = 75 && "${1:-1}" -lt 3 ]]; then
        sbatch --parsable --begin=now+25hours acquire.sbatch "$((${1:-1} + 1))" > "jobs/retry-after-$SLURM_JOB_ID"
        exit 75
    fi
    if [[ "${status:-0}" != 0 ]]; then exit "$status"; fi
fi
bash submit.sh
