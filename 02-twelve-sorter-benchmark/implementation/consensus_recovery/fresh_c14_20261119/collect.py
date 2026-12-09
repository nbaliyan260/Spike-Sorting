"""Collect the fresh C14 results when the dependent scoring job finishes."""
import json
import os
import shlex
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

out = Path(__file__).resolve().parent
remote = shlex.quote(os.environ["CONSENSUS_REMOTE_DIR"])
jobs = {"DARTsort": 309145, "Kilosort4": 309146, "SpyKING CIRCUS": 309147, "consensus": 309148}
ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", os.environ["BENCHMARK_SSH_HOST"]]


def save(name, data):
    temp = out / (name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(out / name)


def fetch(command):
    return subprocess.check_output(ssh + [command], text=True, timeout=60)


while True:
    try:
        queue = fetch("squeue -h --me -o '%i|%T|%R'")
        states = {int(fields[0]): fields[1:] for line in queue.splitlines()
                  if (fields := line.split("|"))[0].isdigit()}
        status = {"checked_utc": datetime.now(timezone.utc).isoformat(), "jobs": jobs,
                  "active": {name: states[j] for name, j in jobs.items() if j in states}}
        save("status.json", status)
        if jobs["consensus"] not in states:
            ready = fetch(f"cd {remote} && if test -s results/stable_anchor/scores.json && test -s results/original/scores.json; then echo ready; fi")
            if ready.strip() != "ready":
                save("status.json", {**status, "outcome": "Scoring left queue without both results. Inspect Slurm logs."})
                break
            result = {}
            for variant in ("original", "stable_anchor"):
                scores = json.loads(fetch(f"cat {remote}/results/{variant}/scores.json"))
                assert scores["ground_truth_spikes"] == 5428 and len(scores["runs"]) == 2
                save(variant + "_scores.json", scores)
                result[variant] = {"accuracy": [row["ensemble"]["accuracy"] for row in scores["runs"]],
                                   "repeatability": scores["repeatability"]["weighted"]}
            save("status.json", {**status, "outcome": "completed", "results": result})
            break
    except (subprocess.SubprocessError, OSError) as exc:
        print(str(exc), flush=True)
    time.sleep(60)
