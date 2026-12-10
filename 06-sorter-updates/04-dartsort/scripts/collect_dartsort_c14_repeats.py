"""Collect the submitted DARTsort study and add its verified result to the shared file."""
import csv
from datetime import datetime, timezone
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import shlex
import time

ROOT = Path(__file__).resolve().parents[1]
DEST = Path(sys.argv[1]).resolve() if __name__ == "__main__" and len(sys.argv) == 2 else ROOT / "reports/dartsort_c14_original30_360967"
META = json.loads((DEST / "submission.json").read_text())
REMOTE = META["remote_folder"]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "MBZUAI-Lab"]
# Each remote CSV is published by atomic rename. Only fetch the small measurement files.
READ = """
import json, subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])
queue = subprocess.check_output(["squeue","-h","-u",sys.argv[2],"-o","%i %T %R"], text=True)
files = {}
for name in ["per_run.csv", "pairs.csv", "summary.json"]:
    if (root / name).exists():
        files[name] = (root / name).read_text()
print(json.dumps(dict(queue=[row for row in queue.splitlines() if row.split()[0] in sys.argv[3:]], files=files)))
"""


def save(name, content):
    path = DEST / name
    if path.exists() and path.read_text() == content:
        return
    tmp = path.with_name("." + name + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def verify(files):
    rows = list(csv.DictReader(files["per_run.csv"].splitlines()))
    pairs = list(csv.DictReader(files["pairs.csv"].splitlines()))
    summary = json.loads(files["summary.json"])
    assert [int(r["run"]) for r in rows] == list(range(1, 31))
    assert [(int(p["run_a"]), int(p["run_b"])) for p in pairs] == list(combinations(range(1, 31), 2))
    for row in rows:
        matched, extra, missed = (int(row[k]) for k in ("matched", "extra", "missed"))
        assert matched + missed == 5428 and float(row["runtime_seconds"]) > 0
        assert math.isclose(100 * matched / (matched + extra + missed), float(row["accuracy_percent"]))
    accuracy = [float(r["accuracy_percent"]) for r in rows]
    assert math.isclose(summary["mean_accuracy_percent"], statistics.mean(accuracy))
    assert math.isclose(summary["sd_accuracy_pp"], statistics.stdev(accuracy))
    assert math.isclose(summary["mean_runtime_seconds"], statistics.mean(float(r["runtime_seconds"]) for r in rows))
    assert math.isclose(summary["mean_repeatability"], statistics.mean(float(p["repeatability"]) for p in pairs))
    assert summary["exact_pairs"] == sum(p["exact"] == "True" for p in pairs)
    return summary


def collect():
    cmd = SSH + [shlex.join(["python3", "-", REMOTE, META["account"], str(META["trial_job"]), str(META["pair_job"])])]
    snapshot = json.loads(subprocess.check_output(cmd, input=READ, text=True, timeout=50))
    files = snapshot["files"]
    summary = verify(files) if "summary.json" in files else None
    for name, content in files.items():
        save(name, content)
    status = dict(checked_utc=datetime.now(timezone.utc).isoformat(), queue=snapshot["queue"],
                  completed_trials=len(files.get("per_run.csv", "").splitlines()[1:]),
                  completed_pairs=len(files.get("pairs.csv", "").splitlines()[1:]))
    save("status.json", json.dumps(status, indent=2) + "\n")
    if summary:
        folder = DEST.relative_to(ROOT).as_posix()
        tag = f"**Original DARTsort full-C14 study {META['trial_job']} completed.**"
        context = ROOT / "PROJECT_CONTEXT.md"
        if tag not in context.read_text():
            with context.open("a") as out:
                out.write(f"\n{tag} Verified all 30 runs and all 435 pairs on collection. "
                          f"Mean accuracy was {summary['mean_accuracy_percent']:.2f}% "
                          f"(SD {summary['sd_accuracy_pp']:.2f} percentage points). "
                          f"Mean runtime was {summary['mean_runtime_seconds']:.2f} seconds, "
                          f"mean repeatability was {summary['mean_repeatability']:.4f}, "
                          f"and {summary['exact_pairs']}/435 pairs matched exactly. "
                          f"[Per-run data]({folder}/per_run.csv) · [All pairs]({folder}/pairs.csv) · "
                          f"[Summary]({folder}/summary.json).\n")
        return True
    if any("DependencyNeverSatisfied" in record for record in snapshot["queue"]) or not snapshot["queue"]:
        raise RuntimeError(f"Study needs inspection. {status}")
    return False


if __name__ == "__main__":
    while True:
        try:
            if collect():
                break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(datetime.now(timezone.utc), exc, flush=True)
        time.sleep(180)
