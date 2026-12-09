#!/usr/bin/env python3
"""Benchmark original IronClust on a validated C14 window."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import sys
import time

import numpy as np
from scipy.io import loadmat

from evaluate_spike_sorting import load_integer_array, load_run, repeatability, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {"spikeinterface": "0.105.4", "numpy": "2.2.6", "scipy": "1.15.3"}


def c14_inputs(window_name):
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    window = spec["windows"][window_name]
    raw = ROOT / window["raw_file"]
    if window["start_sample"] != 0 or raw.stat().st_size != window["expected_bytes"]:
        raise ValueError("Recording does not match the declared C14 window")
    for name in ("probe_file", "ground_truth_file", "metadata_file"):
        path = ROOT / spec[name]
        if sha256(path) != spec["metadata_sha256"][path.name]:
            raise ValueError(f"C14 source metadata changed: {path}")
    gt = load_integer_array(ROOT / spec["ground_truth_file"], spec["full_samples_per_channel"])
    gt = gt[gt < window["n_samples_per_channel"]]
    if len(gt) != window["ground_truth_count"]:
        raise ValueError("Ground-truth count does not match the selected window")
    return spec, window, raw, gt


def worker(args):
    import spikeinterface.sorters as ss
    from hpc_herdingspikes_c14 import make_recording
    spec, window, raw, _ = c14_inputs(args.window)
    recording, mapping = make_recording(spec, window, raw)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    params = ss.get_default_sorter_params("ironclust")
    params.update(n_jobs=int(os.environ["SLURM_CPUS_PER_TASK"]), chunk_duration="1s", max_threads_per_worker=1)
    save_report(out / "input_mapping.json", mapping)
    save_report(out / "parameters.json", params)
    # The host wrapper writes MDA/probe files, then launches the unmodified
    # compiled p_ironclust through our Singularity executable shim.
    ss.run_sorter("ironclust", recording, folder=out / "sorter", verbose=True, **params)
    from spikeinterface.extractors.mdaextractors import readmda
    from spikeinterface.core import NumpySorting
    source = out / "sorter/sorter_output/tmp/firings.mda"
    firings = readmda(str(source))
    if firings.ndim != 2 or firings.shape[0] != 3 or not np.isfinite(firings).all():
        raise ValueError("Invalid IronClust firings MDA")
    if np.any(firings != np.rint(firings)):
        raise ValueError("Noninteger IronClust events")
    # irc2 save_firings_mda_ writes MATLAB array indices unchanged. Convert
    # their one-based sample clock to C14's zero-based ground-truth clock.
    assigned = firings[2] > 0
    samples = firings[1, assigned].astype(np.int64) - 1
    original_labels = firings[2, assigned].astype(np.int64)
    if np.any(firings[0] < 1) or np.any(firings[0] > spec["connected_channels"]):
        raise ValueError("IronClust peak channels outside connected-channel map")
    sorting = NumpySorting.from_samples_and_labels(samples_list=samples, labels_list=original_labels,
                                                  sampling_frequency=spec["sampling_frequency_hz"])
    save_report(out / "export_policy.json", {
        "source":"sorter/sorter_output/tmp/firings.mda", "source_sha256":sha256(source),
        "sample_index_offset":-1, "exclude_labels_le":0,
        "excluded_spikes":int(np.sum(~assigned)), "drop_duplicates":False,
        "reason":"Upstream irc2 save_firings_mda_ writes MATLAB viTime_spk array indices without subtraction.",
    })
    if sorting.get_num_segments() != 1 or sorting.get_sampling_frequency() != spec["sampling_frequency_hz"]:
        raise ValueError("Sorter output has an unexpected segment count or sampling rate")
    trains, labels, id_map = [], [], {}
    for normalized_id, original_id in enumerate(sorting.get_unit_ids()):
        st = np.asarray(sorting.get_unit_spike_train(original_id))
        if (st.ndim != 1 or not np.isfinite(st).all() or np.any(st != np.rint(st))
                or np.any(st < 0) or np.any(st >= window["n_samples_per_channel"])):
            raise ValueError(f"Invalid spike sample indices for unit {original_id}")
        if st.size:
            trains.append(st.astype(np.int64))
            labels.append(np.full(len(st), normalized_id, dtype=np.int64))
            id_map[str(normalized_id)] = str(original_id)
    if not trains:
        raise ValueError("Sorter produced no spikes; do not treat this as a successful baseline")
    times, clusters = np.concatenate(trains), np.concatenate(labels)
    order = np.argsort(times, kind="stable")
    np.save(out / "spike_times.npy", times[order])
    np.save(out / "spike_clusters.npy", clusters[order])
    save_report(out / "unit_id_mapping.json", id_map)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("first30s", "full"))
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    installed = {name: version(name) for name in VERSIONS}
    if installed != VERSIONS:
        raise SystemExit(f"Expected pinned reference versions {VERSIONS}, got {installed}")
    if args.worker:
        if args.output is None:
            parser.error("--worker requires --output")
        worker(args)
        return
    if args.runs not in (1, 2):
        parser.error("Use one initial run or two independent repeatability runs")
    spec, window, raw, gt = c14_inputs(args.window)
    protocol = json.loads((ROOT / "benchmarks/ks4/confirmed_protocol.json").read_text())
    digest = sha256(raw)
    if window.get("sha256") and digest != window["sha256"]:
        raise ValueError("C14 recording checksum mismatch")
    job = os.environ["SLURM_JOB_ID"]
    out = ROOT / "results" / f"c14_{args.window}_ironclust_{job}"
    out.mkdir(parents=True, exist_ok=False)
    report_file = out / "benchmark.json"
    tolerance_ms = protocol["accuracy"]["tolerance_ms"]
    tolerance = round(spec["sampling_frequency_hz"] * tolerance_ms / 1000)
    report = {
        "algorithm": "IronClust", "implementation": "original compiled IronClust in pinned Singularity image via SpikeInterface; all 374 connected channels; upstream default filtering and drift handling",
        "sorter_version": __import__("spikeinterface.sorters", fromlist=["IronClustSorter"]).IronClustSorter.get_sorter_version(),
        "versions": installed, "source_url": "https://github.com/flatironinstitute/ironclust",
        "dataset": "C14", "window": args.window, "scope": window["purpose"],
        "duration_seconds": window["n_samples_per_channel"] / spec["sampling_frequency_hz"],
        "sampling_frequency_hz": spec["sampling_frequency_hz"], "raw_sha256": digest,
        "metadata_sha256": spec["metadata_sha256"], "n_raw_channels": spec["n_channels"],
        "n_connected_channels": spec["connected_channels"], "ground_truth_count": len(gt),
        "ground_truth_clock": spec["ground_truth_clock"], "accuracy_tolerance_ms": tolerance_ms,
        "accuracy_tolerance_samples": tolerance,
        "accuracy_scope": "Best cluster against C14's one labelled neuron; other clusters are unlabelled",
        "seed": args.seed, "seed_scope": "Python/NumPy globals only; compiled IronClust exposes no seed parameter through this wrapper. MATLAB internal RNG is not externally set; repeatability is measured empirically.",
        "job_id": job, "node": socket.gethostname(), "compute": "RTX 5000 Ada allocated; upstream fGpu=True requested; actual GPU use must be checked in sorter logs", "python": platform.python_version(),
        "allocated_cpus": os.environ["SLURM_CPUS_PER_TASK"],
        "timing_scope": "Independent worker process wall time including imports, input/probe setup, upstream sorting and saving; excludes scoring and raw checksumming. Diagnostic, not a repeated timing study.",
        "runner_sha256": sha256(__file__), "evaluator_sha256": sha256(ROOT / "scripts/evaluate_spike_sorting.py"),
        "status": "running", "runs": [],
    }
    save_report(report_file, report)
    environment = json.loads((ROOT / "reports/ironclust_environment.json").read_text())
    image = ROOT / environment["image"]["sif"]
    if sha256(image) != environment["image_sha256"]:
        raise RuntimeError("Pinned IronClust container checksum changed")
    report["container"] = {"digest": environment["image"]["digest"], "sif_sha256":environment["image_sha256"]}
    report["sample_index_conversion"] = "MATLAB one-based firings samples minus1 to zero-based C14 samples"
    save_report(report_file, report)
    loaded = []
    try:
        for i in range(1, args.runs + 1):
            run_dir = out / f"run-{i}"
            command = [sys.executable, str(Path(__file__).resolve()), args.window,
                       "--worker", "--seed", str(args.seed), "--output", str(run_dir)]
            started = time.perf_counter()
            proc = subprocess.run(command, cwd=ROOT, check=False)
            item = {"command": command, "exit_code": proc.returncode,
                    "process_seconds": time.perf_counter() - started}
            report["runs"].append(item)
            save_report(report_file, report)
            if proc.returncode:
                raise RuntimeError(f"IronClust worker {i} failed with exit code {proc.returncode}")
            times, labels, units = load_run(run_dir, window["n_samples_per_channel"])
            item.update(paired_accuracy=paired_accuracy(gt, units, tolerance),
                        spike_times_sha256=sha256(run_dir / "spike_times.npy"),
                        spike_clusters_sha256=sha256(run_dir / "spike_clusters.npy"),
                        parameters=json.loads((run_dir / "parameters.json").read_text()))
            loaded.append((times, labels, units))
            save_report(report_file, report)
        if len(loaded) == 2:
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
        report["raw_unchanged"] = sha256(raw) == digest
        if not report["raw_unchanged"]:
            raise RuntimeError("Source recording checksum changed")
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_report(report_file, report)
        raise
    save_report(report_file, report)
    print(f"IronClust C14 result: {report_file}", flush=True)


if __name__ == "__main__":
    main()
