#!/usr/bin/env python3
"""Benchmark original SpikeSift on a validated C14 window."""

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
VERSIONS = {"spikesift": "0.1.1", "numpy": "2.2.6", "scipy": "1.15.3"}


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
    from spikesift import Recording, perform_spike_sorting
    spec, window, raw, _ = c14_inputs(args.window)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    mat = loadmat(ROOT / spec["probe_file"])
    connected = mat["connected"].ravel().astype(bool)
    ids = mat["chanMap0ind"].ravel().astype(np.int64)[connected]
    positions = np.column_stack((mat["xcoords"].ravel(),mat["ycoords"].ravel()))[connected]
    assert len(ids)==374 and len(set(ids))==374 and positions.shape==(374,2)
    assert np.all((ids>=0)&(ids<384)) and np.isfinite(positions).all()
    mapping = {"raw_channel_ids":ids.tolist(),"positions_um":positions.tolist(),
               "shank_ids":mat["shankInd"].ravel()[connected].tolist()}
    save_report(out / "input_mapping.json", mapping)
    params = dict(min_segment_length=10, detection_sensitivity=10, min_spikes_per_cluster=5,
                  merging_threshold=0.4, max_drift=30, detection_polarity=-1, verbose=True)
    save_report(out / "parameters.json", params)
    n=window["n_samples_per_channel"]
    source=np.memmap(raw,dtype=spec["data_dtype"],mode="r",shape=(n,384))
    binary=out/"connected_raw.bin"
    with binary.open("wb") as f:
        for start in range(0,n,30000):
            np.ascontiguousarray(source[start:start+30000,ids]).tofile(f)
    repacked=np.memmap(binary,dtype="int16",mode="r",shape=(n,374))
    # Verify every sample, not only a prefix, before sorting.
    for start in range(0,n,30000):
        assert np.array_equal(repacked[start:start+30000],source[start:start+30000,ids])
    save_report(out/"input_verification.json",dict(verified=True,all_samples_verified=True,
                connected_binary_sha256=sha256(binary),n_samples=n,n_channels=374))
    del repacked,source
    recording=Recording(binary_file=str(binary),data_type="int16",probe_geometry=positions,
                        sampling_frequency=spec["sampling_frequency_hz"],num_samples=n)
    result=perform_spike_sorting(recording,**params)
    # Preserve all segment clusters, including clusters omitted by upstream's public output.
    archive={}
    for i,seg in enumerate(result.sorted_segments):
        for j,train in enumerate(seg.spike_clusters): archive[f"segment_{i}_unit_{j}"]=train
        archive[f"amplitudes_{i}"]=seg.amplitude_vectors
    for i,assignment in enumerate(result.assignment_chain): archive[f"assignment_{i}"]=assignment
    np.savez_compressed(out/"upstream_segments.npz",**archive)
    public=result.all_spikes()
    save_report(out/"upstream_structure.json",dict(
        boundaries=[[int(a),int(b)] for a,b in result.segment_boundaries()],segment_cluster_counts=[len(s) for s in result.sorted_segments],
        public_unit_ids=sorted(int(x) for x in public),
        output_policy="Unmodified upstream all_spikes(): only clusters matched across every segment; transient/fragmented clusters excluded by upstream, retained in segment archive",
        clock="zero-based global recording sample indices; no conversion or deduplication"))
    trains,labels,id_map=[],[],{}
    for normalized_id,original_id in enumerate(sorted(public)):
        st=np.asarray(public[original_id])
        assert st.ndim==1 and np.isfinite(st).all() and np.all(st==np.rint(st))
        assert np.all((st>=0)&(st<n))
        if st.size:
            trains.append(st.astype(np.int64));labels.append(np.full(len(st),normalized_id,dtype=np.int64))
            id_map[str(normalized_id)]=str(original_id)
    if not trains: raise ValueError("No valid public clusters; retain diagnostics, do not report successful baseline")
    times,clusters=np.concatenate(trains),np.concatenate(labels)
    order=np.argsort(times,kind="stable")
    np.save(out/"spike_times.npy",times[order]);np.save(out/"spike_clusters.npy",clusters[order])
    save_report(out/"unit_id_mapping.json",id_map)
    binary.unlink() # Repacked copy only; source recording is never modified.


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
    out = ROOT / "results" / f"c14_{args.window}_spikesift_{job}"
    out.mkdir(parents=True, exist_ok=False)
    report_file = out / "benchmark.json"
    tolerance_ms = protocol["accuracy"]["tolerance_ms"]
    tolerance = round(spec["sampling_frequency_hz"] * tolerance_ms / 1000)
    report = {
        "algorithm": "SpikeSift", "implementation": "original SpikeSift 0.1.1; all 374 connected channels; upstream default all-segment persistent-cluster output policy",
        "sorter_version": version("spikesift"),
        "versions": installed, "source_url": "https://github.com/vasilisgeorgiadis/spikesift",
        "dataset": "C14", "window": args.window, "scope": window["purpose"],
        "duration_seconds": window["n_samples_per_channel"] / spec["sampling_frequency_hz"],
        "sampling_frequency_hz": spec["sampling_frequency_hz"], "raw_sha256": digest,
        "metadata_sha256": spec["metadata_sha256"], "n_raw_channels": spec["n_channels"],
        "n_connected_channels": spec["connected_channels"], "ground_truth_count": len(gt),
        "ground_truth_clock": spec["ground_truth_clock"], "accuracy_tolerance_ms": tolerance_ms,
        "accuracy_tolerance_samples": tolerance,
        "accuracy_scope": "Best cluster against C14's one labelled neuron; other clusters are unlabelled",
        "seed": args.seed, "seed_scope": "Python and NumPy globals seeded identically in independent workers; no upstream code modification",
        "job_id": job, "node": socket.gethostname(), "compute": "CPU", "python": platform.python_version(),
        "allocated_cpus": os.environ["SLURM_CPUS_PER_TASK"],
        "timing_scope": "Independent worker process wall time including imports, input/probe setup, lossless connected-channel repacking and verification, upstream sorting and saving; excludes scoring and raw checksumming. Diagnostic, not a repeated timing study.",
        "runner_sha256": sha256(__file__), "evaluator_sha256": sha256(ROOT / "scripts/evaluate_spike_sorting.py"),
        "status": "running", "runs": [],
    }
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
                raise RuntimeError(f"SpikeSift worker {i} failed with exit code {proc.returncode}")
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
    print(f"SpikeSift C14 result: {report_file}", flush=True)


if __name__ == "__main__":
    main()
