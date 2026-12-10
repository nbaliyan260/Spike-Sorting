"""Repeat the original 295687 worker and compare every pair of full-C14 trials."""
import argparse
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time

from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_dartsort_c14 import ROOT, c14_inputs
from verify_c14_benchmark import independent_best_cluster

REFERENCE = ROOT / "results/c14_full_dartsort_295687"
WORKER = ROOT / "scripts/hpc_dartsort_c14.py"
EXACT_FILES = ("spike_times.npy", "spike_clusters.npy", "unit_id_mapping.json")


def read(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run_trials(study, frames, truth):
    archive = read(REFERENCE / "benchmark.json")
    if sha256(WORKER) != archive["runner_sha256"]:
        raise ValueError("The original DARTsort worker changed")
    node = os.environ["SLURMD_NODENAME"]
    if node != "compute-node-02" or os.environ["SLURM_CPUS_PER_TASK"] != "4":
        raise ValueError("Expected the reference node and four CPU workers")
    reference_params = read(REFERENCE / "run-1/parameters.json")
    reference_params["tmpdir_parent"] = os.environ["TMPDIR"]
    records = []
    for index in range(1, 31):
        name = f"run-{index:02d}"
        dest = study / name
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=study, prefix=".trial-") as stage:
                work = Path(stage) / name
                command = [sys.executable, str(WORKER), "full", "--worker", "--seed", "42",
                           "--output", str(work)]
                with (study / f"{name}.log").open("a") as log:
                    start = time.monotonic()
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                    elapsed = time.monotonic() - start
                if read(work / "parameters.json") != reference_params or read(work / "input_mapping.json") != read(REFERENCE / "run-1/input_mapping.json"):
                    raise ValueError("Scientific parameters or input channel map differ from 295687")
                times, labels, units = load_run(work, frames)
                score = paired_accuracy(truth, units, 30)
                oracle = independent_best_cluster(truth, times, labels, 30)
                if any(score[key] != value for key, value in oracle.items()):
                    raise ValueError("Independent accuracy check disagrees")
                row = dict(run=index, accuracy_percent=100 * score["accuracy"], runtime_seconds=elapsed,
                           matched=score["tp"], extra=score["fp"], missed=score["fn"])
                save_report(work / "trial.json", dict(row=row, node=node, gpu=read(work / "export_policy.json")["gpu"],
                            hashes={file: sha256(work / file) for file in EXACT_FILES}))
                work.rename(dest)
        trial = read(dest / "trial.json")
        if trial["row"]["run"] != index or trial["node"] != node:
            raise ValueError(f"Unexpected record in {dest}")
        records.append(trial["row"])
        write_table(study / "per_run.csv", records)
        print(records[-1], flush=True)


def compare_trials(study, frames):
    old_score = agreement(load_run(REFERENCE / "run-1", frames), load_run(REFERENCE / "run-2", frames))
    if abs(old_score["repeatability"] - 0.49930505026216054) > 1e-6:
        raise ValueError("Pair scorer disagrees with the published reference pair")
    runs, hashes, rows = [], [], []
    for index in range(1, 31):
        path = study / f"run-{index:02d}"
        trial = read(path / "trial.json")
        key = [sha256(path / file) for file in EXACT_FILES]
        if key != [trial["hashes"][file] for file in EXACT_FILES] or trial["row"]["run"] != index:
            raise ValueError(f"Invalid saved trial {index}")
        runs.append(load_run(path, frames))
        hashes.append(key)
        rows.append(trial["row"])
    pairs = []
    for a, b in combinations(range(len(runs)), 2):
        times_match = hashes[a][0] == hashes[b][0]
        labels_match = hashes[a][1] == hashes[b][1]
        pairs.append(dict(run_a=a+1, run_b=b+1, exact=times_match and labels_match,
                          exact_spike_times=times_match, exact_labels=labels_match,
                          exact_including_unit_mapping=hashes[a] == hashes[b],
                          **agreement(runs[a], runs[b])))
        if b == 29:
            write_table(study / "pairs.csv", pairs)
    assert len(pairs) == 435
    accuracy = [r["accuracy_percent"] for r in rows]
    save_report(study / "summary.json", dict(reference_job=295687, sorter="original DARTsort 0.5.33",
                node="compute-node-02", seed=42, trials=len(rows), comparisons=len(pairs),
                mean_accuracy_percent=statistics.mean(accuracy), sd_accuracy_pp=statistics.stdev(accuracy),
                mean_runtime_seconds=statistics.mean(r["runtime_seconds"] for r in rows),
                mean_repeatability=statistics.mean(p["repeatability"] for p in pairs),
                exact_pairs=sum(p["exact"] for p in pairs),
                exact_definition="Identical exported spike times and group labels in the same order",
                exact_pairs_including_unit_mapping=sum(p["exact_including_unit_mapping"] for p in pairs),
                reference_repeatability=old_score["repeatability"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["trials", "pairs"])
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    _, window, raw, truth = c14_inputs("full")
    if len(truth) != 5428 or sha256(raw) != read(REFERENCE / "benchmark.json")["raw_sha256"]:
        raise ValueError("Expected the same full C14 input as job 295687")
    args.study.mkdir(parents=True, exist_ok=True)
    if args.stage == "trials":
        run_trials(args.study, window["n_samples_per_channel"], truth)
    else:
        compare_trials(args.study, window["n_samples_per_channel"])
