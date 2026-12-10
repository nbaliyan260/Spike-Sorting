"""Time fresh deterministic CPU SC2 runs and compare their full C14 outputs."""
import argparse
import csv
from importlib.metadata import version
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
import hpc_spykingcircus2_seeded_parallel_c14 as pilot
from verify_c14_benchmark import independent_best_cluster


def read_json(path):
    return json.loads(path.read_text())


def settings(path):
    params = read_json(path)
    params["cache_preprocessing"].pop("folder")
    return params


def trial(study, index):
    target = study / f"run-{index:02d}"
    if target.exists():
        record = read_json(target / "trial.json")
        if record["run"] != index or any(sha256(target / name) != digest for name, digest in record["output_hashes"].items()):
            raise ValueError(f"Existing trial failed verification in {target}")
        return
    spec, window, raw, truth = pilot.c14_inputs("full")
    digest = sha256(raw)
    if digest != window["sha256"]:
        raise ValueError("Full-C14 input changed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ["SLURM_CPUS_PER_TASK"] != "4":
        raise ValueError("Expected CPU-only, four-worker setting")
    versions = {k:version(k) for k in pilot.VERSIONS}
    if versions != pilot.VERSIONS:
        raise ValueError("Package version mismatch")
    with tempfile.TemporaryDirectory(prefix=f"sc2-repeat-{index:02d}-") as tmp, tempfile.TemporaryDirectory(dir=study, prefix="publish-") as staging:
        output = Path(tmp) / "sort"
        command = [sys.executable, str(Path(pilot.__file__).resolve()), "full", "--worker", "--seed", "42", "--output", str(output)]
        started = time.perf_counter()
        subprocess.run(command, check=True)
        elapsed = time.perf_counter()-started
        control = read_json(output / "repeatability_control.json")
        if control["seed"] != 42 or settings(output / "parameters.json") != settings(study / "pilot_parameters.json"):
            raise ValueError("Noise calibration or sorter settings differ from pilot")
        times, labels, units = load_run(output, window["n_samples_per_channel"])
        tolerance = round(spec["sampling_frequency_hz"] * .001)
        score = paired_accuracy(truth, units, tolerance)
        check = independent_best_cluster(truth, times, labels, tolerance)
        if any(score[k] != v for k,v in check.items()):
            raise ValueError("Independent accuracy calculation disagrees")
        bundle = Path(staging) / "verified"
        bundle.mkdir()
        names = ("spike_times.npy", "spike_clusters.npy", "unit_id_mapping.json", "input_mapping.json", "parameters.json", "repeatability_control.json")
        for name in names:
            shutil.move(output / name, bundle / name)
        hashes = {name:sha256(bundle/name) for name in names}
        save_report(bundle / "trial.json", dict(run=index, job=os.environ["SLURM_JOB_ID"], node=socket.gethostname(),
                    dataset="full C14", compute="CPU", workers=4, seed=42, deterministic_peaks_detection=True,
                    versions=versions, raw_sha256=digest, accuracy=score, sort_seconds=elapsed, output_hashes=hashes))
        bundle.rename(target)


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(study):
    records, arrays, group_maps, rows = [], [], [], []
    pilot_settings = settings(study / "pilot_parameters.json")
    if pilot_settings["seed"] != 42 or pilot_settings["deterministic_peaks_detection"] is not True:
        raise ValueError("Unexpected pilot settings")
    config, window, _, truth = pilot.c14_inputs("full")
    for i in range(1,31):
        path = study / f"run-{i:02d}"
        r = read_json(path/"trial.json")
        if (r["run"] != i or r["raw_sha256"] != window["sha256"] or settings(path/"parameters.json") != pilot_settings
                or any(sha256(path/name) != digest for name,digest in r["output_hashes"].items())):
            raise ValueError(f"Trial {i} failed integrity checks")
        times=np.load(path/"spike_times.npy")
        labels=np.load(path/"spike_clusters.npy")
        score=r["accuracy"]
        verify=independent_best_cluster(truth,times,labels,round(config["sampling_frequency_hz"]*.001))
        if any(score[k]!=v for k,v in verify.items()):
            raise ValueError(f"Trial {i} accuracy failed recheck")
        arrays.append((times,labels))
        group_maps.append(read_json(path/"unit_id_mapping.json"))
        records.append(r)
        rows.append(dict(run=i,accuracy_percent=score["accuracy"]*100,runtime_seconds=r["sort_seconds"],
                         runtime_minutes=r["sort_seconds"]/60,matched=score["tp"],extra=score["fp"],missed=score["fn"],
                         total_sorted_spikes=score["total_sorted_spikes"],units=score["total_sorted_units"]))
    if len({r["node"] for r in records})!=1 or len({r["output_hashes"]["input_mapping.json"] for r in records})!=1:
        raise ValueError("Machine or input mapping changed between runs")
    pairs=[]
    for i,j in combinations(range(30),2):
        same_times=np.array_equal(arrays[i][0],arrays[j][0])
        same_labels=np.array_equal(arrays[i][1],arrays[j][1])
        same_map=group_maps[i]==group_maps[j]
        pairs.append(dict(run_a=i+1,run_b=j+1,exact_spike_times=same_times,exact_labels=same_labels,
                          exact_unit_id_mapping=same_map,exact=same_times and same_labels and same_map))
    values=[r["accuracy_percent"] for r in rows]
    minutes=[r["runtime_minutes"] for r in rows]
    summary=dict(node=records[0]["node"], n_runs=len(rows), n_pairs=len(pairs), exact_pairs=sum(p["exact"] for p in pairs),
                 mean_accuracy_percent=statistics.mean(values),sd_accuracy_percentage_points=statistics.stdev(values),
                 min_accuracy_percent=min(values),max_accuracy_percent=max(values),mean_runtime_minutes=statistics.mean(minutes),
                 median_runtime_minutes=statistics.median(minutes),min_runtime_minutes=min(minutes),max_runtime_minutes=max(minutes),
                 runtime_scope="Fresh reference worker wall time including imports, preprocessing, sorting and final spike export. Excludes queue, checksum, accuracy scoring and archival.",
                 exact_definition="Numerically identical spike times in samples, group labels in saved order, and mapping to original group IDs.",
                 runs=rows,trial_records=records)
    write_rows(study/"runs.csv", rows)
    write_rows(study/"pairs.csv", pairs)
    save_report(study/"summary.json", summary)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("action",choices=("trial","summarize"))
    args=parser.parse_args()
    if args.action=="trial":
        trial(args.study.resolve(),int(os.environ["SLURM_ARRAY_TASK_ID"]))
    else:
        summarize(args.study.resolve())
