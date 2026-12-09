#!/usr/bin/env python3
"""Run two independent original SpyKING CIRCUS processes on the same C14 input."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

from evaluate_spike_sorting import load_run, repeatability, sha256
from hpc_c14_ks4_baseline import save_report

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("first30s", "full"))
    parser.add_argument("--memory-chunk-seconds", type=float)
    args = parser.parse_args()
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    protocol = json.loads((ROOT / "benchmarks/ks4/confirmed_protocol.json").read_text())
    window = spec["windows"][args.window]
    raw = ROOT / window["raw_file"]
    if not raw.is_file() or raw.stat().st_size != window["expected_bytes"]:
        raise ValueError("C14 recording does not match the requested window")
    job = os.environ["SLURM_JOB_ID"]
    dataset = "c14-" + args.window
    out = ROOT / "results" / f"c14_{args.window}_circus_pair_{job}"
    out.mkdir(parents=True, exist_ok=False)
    report_file = out / "benchmark.json"
    report = {
        "algorithm": "Original SpyKING CIRCUS 1.1.0", "dataset": "C14", "window": args.window,
        "duration_seconds": window["n_samples_per_channel"] / spec["sampling_frequency_hz"],
        "scope": window["purpose"], "accuracy_scope": "One paired neuron, best recovered cluster",
        "job_id": job, "node": socket.gethostname(), "mpi_ranks": int(os.environ["SLURM_CPUS_PER_TASK"]),
        "seed_policy": "Upstream fixed stage and MPI-rank seeds, same rank count for both processes",
        "runner_sha256": sha256(__file__), "status": "running", "runs": [],
        "requested_memory_chunk_seconds": args.memory_chunk_seconds,
    }
    save_report(report_file, report)
    loaded = []
    try:
        for i in (1, 2):
            command = [sys.executable, str(ROOT / "scripts/hpc_spyking_circus_v1.py"),
                       dataset, "--run-label", f"run-{i}"]
            if args.memory_chunk_seconds is not None:
                command += ["--memory-chunk-seconds", str(args.memory_chunk_seconds)]
            proc = subprocess.run(command, cwd=ROOT, check=False)
            run_path = ROOT / "results" / f"{dataset}_spyking_circus_v1_{job}_run-{i}"
            item = {"command": command, "exit_code": proc.returncode, "result_dir": str(run_path)}
            report["runs"].append(item)
            save_report(report_file, report)
            if proc.returncode:
                raise RuntimeError(f"Circus reference run {i} failed")
            child = json.loads((run_path / "benchmark.json").read_text())
            if child["status"] != "completed" or not child["raw_unchanged"]:
                raise ValueError("Circus output failed validation")
            item.update(paired_accuracy=child["accuracy"], process_seconds=child["process_seconds"],
                        memory_configuration=child.get("memory_configuration"),
                        raw_sha256=child["raw_sha256"],
                        spike_times_sha256=sha256(run_path / "spike_times.npy"),
                        spike_clusters_sha256=sha256(run_path / "spike_clusters.npy"))
            loaded.append(load_run(run_path, window["n_samples_per_channel"]))
            save_report(report_file, report)
        if report["runs"][0]["raw_sha256"] != report["runs"][1]["raw_sha256"]:
            raise ValueError("Repeats used different recording bytes")
        a, b = loaded
        settings = protocol["unchanged_working_settings"]
        identical = np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        if identical and len(a[0]):
            agreement = {"defined": True, "reproducibility_score": 1.0,
                         "R_units": 1.0, "R_F1": 1.0, "R_spikes": 1.0,
                         "tolerance_samples": settings["repeatability_tolerance_samples"],
                         "good_unit_f1_strictly_greater_than": settings["unit_match_f1_threshold_strict"]}
        else:
            agreement = repeatability(a[2], b[2], settings["repeatability_tolerance_samples"],
                                      settings["unit_match_f1_threshold_strict"])
        report["repeatability"] = {**agreement, "exact_spike_times": bool(np.array_equal(a[0], b[0])),
                                  "exact_labels": bool(np.array_equal(a[1], b[1]))}
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_report(report_file, report)
        raise
    save_report(report_file, report)
    print(f"C14 Circus pair: {report_file}", flush=True)


if __name__ == "__main__":
    main()
