#!/usr/bin/env python3
"""Run two independent TorchBCI Kilosort4 processes on a verified C14 window."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from evaluate_spike_sorting import count_matches, load_integer_array, load_run, metrics, repeatability, sha256


ROOT = Path(__file__).resolve().parents[1]


def paired_accuracy(gt, units, tolerance):
    """Match the one labelled neuron; other clusters are outside the metric."""
    if len(gt) == 0:
        raise ValueError("The selected window has no ground-truth spikes")
    best = {"matched_unit": None, **metrics(0, 0, len(gt))}
    gt = np.sort(gt)
    for label, times in sorted(units.items()):
        tp = count_matches(gt, np.sort(times), tolerance)
        score = metrics(tp, len(times) - tp, len(gt) - tp)
        if score["accuracy"] > best["accuracy"]:
            best = {"matched_unit": label, **score}
    return {
        **best,
        "ground_truth_spikes": len(gt),
        "total_sorted_spikes": sum(map(len, units.values())),
        "total_sorted_units": len(units),
    }


def save_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("first30s", "full"))
    args = parser.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    protocol = json.loads((ROOT / "benchmarks/ks4/confirmed_protocol.json").read_text())
    settings = protocol["unchanged_working_settings"]
    window = spec["windows"][args.window]
    repo = ROOT / "repos/lab/torchbci"
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], text=True)
    package = find_spec("torchbci")
    if revision != settings["commit"] or changed or not package or not Path(package.origin).resolve().is_relative_to(repo):
        raise SystemExit("Expected the clean, pinned TorchBCI checkout and its editable install")

    raw, probe, gt_path, meta = (ROOT / name for name in
                                (window["raw_file"], spec["probe_file"], spec["ground_truth_file"], spec["metadata_file"]))
    if raw.stat().st_size != window["expected_bytes"]:
        raise SystemExit(f"Recording size does not match the {args.window} manifest")
    if window["start_sample"] != 0:
        raise ValueError("This runner expects a raw file starting at sample zero")
    for source in (probe, gt_path, meta):
        if sha256(source) != spec["metadata_sha256"][source.name]:
            raise SystemExit(f"Source metadata checksum mismatch: {source}")
    digest = sha256(raw)
    if window.get("sha256") and digest != window["sha256"]:
        raise SystemExit("Recording checksum mismatch")
    n = window["n_samples_per_channel"]
    gt = load_integer_array(gt_path, spec["full_samples_per_channel"])
    gt = gt[gt < n]
    if len(gt) != window["ground_truth_count"]:
        raise SystemExit("Ground-truth count does not match the selected window")

    import torch

    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != protocol["gpu"]["model"] or gpu.total_memory < 30 * 1024**3:
        raise SystemExit(f"Unexpected GPU: {gpu.name}, {gpu.total_memory} bytes")
    fs = spec["sampling_frequency_hz"]
    dtype = np.dtype(spec["data_dtype"])
    if dtype != np.dtype("int16"):
        raise SystemExit("The native int16 reader does not match the C14 byte order")
    tolerance = round(fs * protocol["accuracy"]["tolerance_ms"] / 1000)
    out = ROOT / "results" / f"c14_{args.window}_ks4_{job}"
    out.mkdir(parents=True, exist_ok=False)
    report_file = out / "benchmark.json"
    report = {
        "dataset": spec["dataset"], "window": args.window, "scope": window["purpose"],
        "duration_seconds": n / fs, "n_samples_per_channel": n, "n_raw_channels": spec["n_channels"],
        "sampling_frequency_hz": fs, "ground_truth_clock": spec["ground_truth_clock"],
        "ground_truth_count": len(gt), "accuracy_tolerance_ms": protocol["accuracy"]["tolerance_ms"],
        "accuracy_tolerance_samples": tolerance,
        "accuracy_scope": "TP/(TP+FP+FN) for best cluster against the one paired neuron; other units unlabelled",
        "raw_sha256": digest, "metadata_sha256": spec["metadata_sha256"],
        "job_id": job, "node": socket.gethostname(), "gpu": gpu.name, "gpu_memory_bytes": gpu.total_memory,
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "python_version": sys.version.split()[0], "allocated_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "torchbci_commit": revision, "status": "running", "runs": [],
        "timing_scope": "Separate CLI process wall time, including imports, loading, sorting and Phy saving; excludes scoring and curator export. Two diagnostic times, not a repeated timing study.",
    }
    save_report(report_file, report)
    loaded = []
    for i in range(1, 3):
        result = out / f"run-{i}"
        command = [sys.executable, "-m", "torchbci.kilosort4", "run", "--filename", str(raw),
                   "--probe-path", str(probe), "--results-dir", str(result),
                   "--n-chan-bin", str(spec["n_channels"]), "--fs", str(fs), "--data-dtype", dtype.name,
                   "--device", "cuda", "--seed", str(settings["seed"]), "--determinism-mode", settings["determinism_mode"],
                   "--optimize-memory", "--no-curator-export"]
        start = time.perf_counter()
        proc = subprocess.run(command, cwd=ROOT, check=False)
        item = {"command": command, "exit_code": proc.returncode, "process_seconds": time.perf_counter() - start}
        report["runs"].append(item)
        if proc.returncode:
            report["status"] = "sorting_failed"
            save_report(report_file, report)
            raise SystemExit(proc.returncode)
        st, labels, units = load_run(result, n)
        item["paired_accuracy"] = paired_accuracy(gt, units, tolerance)
        item["spike_times_sha256"] = sha256(result / "spike_times.npy")
        item["spike_clusters_sha256"] = sha256(result / "spike_clusters.npy")
        loaded.append((st, labels, units))
        save_report(report_file, report)

    (a_st, a_labels, a_units), (b_st, b_labels, b_units) = loaded
    times_equal, labels_equal = np.array_equal(a_st, b_st), np.array_equal(a_labels, b_labels)
    tol, threshold = settings["repeatability_tolerance_samples"], settings["unit_match_f1_threshold_strict"]
    if a_st.size and times_equal and labels_equal and threshold < 1:
        # Equal nonempty arrays produce perfect matches for every unit and spike.
        agreement = {"defined": True, "reproducibility_score": 1.0, "R_units": 1.0, "R_F1": 1.0,
                     "R_spikes": 1.0, "tolerance_samples": tol, "good_unit_f1_strictly_greater_than": threshold}
    else:
        agreement = repeatability(a_units, b_units, tol, threshold)
    report["repeatability"] = {**agreement, "exact_spike_times": bool(times_equal), "exact_labels": bool(labels_equal)}
    report["status"] = "completed"
    save_report(report_file, report)
    print(f"C14 {args.window} result: {report_file}", flush=True)


if __name__ == "__main__":
    main()
