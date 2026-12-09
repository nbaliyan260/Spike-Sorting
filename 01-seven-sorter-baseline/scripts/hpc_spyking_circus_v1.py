#!/usr/bin/env python3
"""Run the unmodified SpyKING CIRCUS 1.1.0 CPU reference on a benchmark input."""

import argparse
import configparser
from importlib.metadata import version
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import h5py
import numpy as np
from scipy.io import loadmat

from evaluate_spike_sorting import accuracy, load_integer_array, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report


ROOT = Path(__file__).resolve().parents[1]


def memory_configuration(seconds, fs, connected_channels, workers, host_memory_bytes):
    """Set upstream memory_usage to yield a bounded single-host chunk size.

    Circus 1.1.0 sizes buffers from physical host RAM, ignoring Slurm's limit.
    Its supported memory_usage parameter controls those buffers without a
    source patch. Four bytes/sample matches shared.mpi.detect_memory.
    """
    if not math.isfinite(seconds) or seconds <= 0 or min(fs, connected_channels, workers, host_memory_bytes) <= 0:
        raise ValueError("Positive finite chunk duration and resource values required")
    frames = round(seconds * fs)
    if frames < 1:
        raise ValueError("Memory chunk must contain at least one sample")
    per_rank_host_bytes = host_memory_bytes // workers
    fraction = (frames * 4 * connected_channels + 1) / per_rank_host_bytes
    if not 0 < fraction <= 1:
        raise ValueError("Requested memory chunk exceeds physical host capacity")
    predicted = int(fraction * per_rank_host_bytes) // (4 * connected_channels)
    if predicted != frames:
        raise ValueError("Upstream integer arithmetic would change the requested chunk size")
    return {"memory_usage": fraction, "default_memory_usage": 0.1,
            "maximum_clustering_chunk_seconds": frames / fs,
            "maximum_clustering_chunk_samples": frames,
            "host_physical_memory_bytes": host_memory_bytes, "local_mpi_ranks": workers,
            "reason": "Bound upstream buffers within the Slurm allocation after full-C14 default chunking exceeded 64 GiB",
            "scope": "Memory configuration override; chunk boundaries can affect sampling and outputs. Scientific thresholds remain unchanged."}


def input_spec(dataset):
    if dataset == "mearec0":
        spec = json.loads((ROOT / "benchmarks/mearec0/dataset.json").read_text())
        probe = json.loads((ROOT / "benchmarks/mearec0/probe_kilosort.json").read_text())
        raw, fs, n, channels = (ROOT / spec["raw_file"], spec["sampling_frequency_hz"],
                               spec["n_samples_per_channel"], spec["n_channels"])
        layout = zip(probe["chanMap"], probe["xc"], probe["yc"], probe["kcoords"])
        gt = {key: load_integer_array(path, n) for key, path in spec["ground_truth_files_by_unit"].items()}
        expected_sha = "18e74b14c77f77f2046931ccd9a083cbe1ce6c960f5c72f9f87c8bd63fd4abd5"
    else:
        spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
        window = spec["windows"][dataset.removeprefix("c14-")]
        raw, fs, n, channels = (ROOT / window["raw_file"], spec["sampling_frequency_hz"],
                               window["n_samples_per_channel"], spec["n_channels"])
        for field in ("probe_file", "ground_truth_file", "metadata_file"):
            path = ROOT / spec[field]
            if sha256(path) != spec["metadata_sha256"][path.name]:
                raise ValueError(f"C14 metadata checksum mismatch: {path}")
        mat = loadmat(ROOT / spec["probe_file"])
        layout = (row[:4] for row in zip(*(mat[k].ravel() for k in
                  ("chanMap0ind", "xcoords", "ycoords", "shankInd", "connected"))) if row[4])
        spikes = load_integer_array(ROOT / spec["ground_truth_file"], spec["full_samples_per_channel"])
        gt = {"paired": spikes[spikes < n]}
        expected_sha = window.get("sha256")
    if raw.stat().st_size != 2 * n * channels:
        raise ValueError("The binary does not match the declared sample/channel counts")
    digest = sha256(raw)
    if expected_sha and digest != expected_sha:
        raise ValueError("Unexpected recording checksum")
    groups = {}
    for channel, x, y, shank in layout:
        group = groups.setdefault(int(shank), {"channels": [], "geometry": {}})
        group["channels"].append(int(channel))
        group["geometry"][int(channel)] = (float(x), float(y))
    return raw, digest, fs, n, channels, groups, gt


def read_sorted_units(result_file, sample_count):
    with h5py.File(result_file, "r") as handle:
        units = {}
        for key, times in handle["spiketimes"].items():
            if not re.fullmatch(r"temp_\d+", key):
                raise ValueError(f"Unexpected template key {key}")
            st = np.asarray(times).ravel()
            if st.dtype.kind not in "iu" or np.any(st < 0) or np.any(st >= sample_count):
                raise ValueError(f"Invalid spike sample index in {key}")
            if st.size:
                units[int(key.split("_")[1])] = st.astype(np.int64)
    return units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mearec0", "c14-first30s", "c14-full"))
    parser.add_argument("--run-label", choices=("run-1", "run-2"))
    parser.add_argument("--memory-chunk-seconds", type=float,
                        help="Bound upstream automatic chunks through its supported memory_usage setting")
    args = parser.parse_args()
    release = version("spyking-circus")
    if release != "1.1.0":
        raise SystemExit(f"Expected original SpyKING CIRCUS 1.1.0, found {release}")
    protocol = json.loads((ROOT / "benchmarks/ks4/confirmed_protocol.json").read_text())
    raw, digest, fs, n, channels, groups, gt = input_spec(args.dataset)
    workers = int(os.environ["SLURM_CPUS_PER_TASK"])
    job = os.environ["SLURM_JOB_ID"]
    out = ROOT / "results" / f"{args.dataset}_spyking_circus_v1_{job}"
    if args.run_label:
        out = out.with_name(out.name + "_" + args.run_label)
    out.mkdir(parents=True, exist_ok=False)
    # Isolate outputs and use the upstream option that keeps source binaries untouched.
    link = out / "recording.bin"
    link.symlink_to(raw)
    probe = out / "probe.prb"
    probe.write_text(f"total_nb_channels = {channels}\nradius = 100\nchannel_groups = {groups!r}\n")
    params = configparser.ConfigParser(inline_comment_prefixes=("#",), interpolation=None)
    params.read_string(files("circus").joinpath("config.params").read_text())
    params["data"].update(file_format="raw_binary", mapping=str(probe), sampling_rate=str(fs),
                          nb_channels=str(channels), data_dtype="<i2", data_offset="0", dtype_offset="0",
                          overwrite="False", parallel_hdf5="False", output_dir="")
    memory_settings = None
    if args.memory_chunk_seconds is not None:
        from psutil import virtual_memory
        connected_channels = sum(len(group["channels"]) for group in groups.values())
        memory_settings = memory_configuration(args.memory_chunk_seconds, fs, connected_channels,
                                               workers, int(virtual_memory().total))
        params["data"]["memory_usage"] = repr(memory_settings["memory_usage"])
    with (out / "recording.params").open("w") as file:
        params.write(file)
    executable = Path(sys.executable).parent / "spyking-circus"
    command = [str(executable), str(link), "-c", str(workers)]
    tolerance = round(fs * protocol["accuracy"]["tolerance_ms"] / 1000)
    report_path = out / "benchmark.json"
    report = {
        "algorithm": "Original SpyKING CIRCUS (v1)", "version": release,
        "source_url": "https://github.com/spyking-circus/spyking-circus",
        "reference_wheel_sha256": "dc841d81d91a1fa53635d8bdb2ef84bff5f6cc35e0dd4cad16ec19b92101b2e7",
        "dataset": args.dataset, "duration_seconds": n / fs, "sampling_frequency_hz": fs,
        "raw_sha256": digest, "params_sha256": sha256(out / "recording.params"), "probe_sha256": sha256(probe),
        "job_id": job, "node": socket.gethostname(), "compute": f"CPU, {workers} MPI ranks", "command": command,
        "run_label": args.run_label, "runner_sha256": sha256(__file__),
        "memory_configuration": memory_settings,
        "seed_policy": "Unmodified upstream fixed stage seeds and MPI-rank seeds; no external seed override. Keep MPI rank count fixed across repeats.",
        "accuracy_tolerance_ms": protocol["accuracy"]["tolerance_ms"], "accuracy_tolerance_samples": tolerance,
        "timing_scope": "Single CPU reference CLI process including preprocessing, sorting and HDF5 saving. Diagnostic only; no comparison with the GPU timings is implied.",
        "status": "running",
    }
    save_report(report_path, report)
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=out, check=False)
    report.update(process_seconds=time.perf_counter() - started, exit_code=completed.returncode)
    result = out / "recording/recording.result-merged.hdf5"
    if completed.returncode or not result.is_file():
        # The upstream CLI can exit zero on some errors; require its final artifact.
        report["status"] = "sorting_failed"
        save_report(report_path, report)
        raise SystemExit("SpyKING CIRCUS did not produce its final merged result")
    units = read_sorted_units(result, n)
    times = np.concatenate(list(units.values())) if units else np.empty(0, dtype=np.int64)
    labels = np.repeat(list(units), [len(st) for st in units.values()]).astype(np.int64) if units else times.copy()
    order = np.argsort(times, kind="stable")
    np.save(out / "spike_times.npy", times[order])
    np.save(out / "spike_clusters.npy", labels[order])
    report["accuracy"] = accuracy(gt, units, tolerance) if args.dataset == "mearec0" else paired_accuracy(gt["paired"], units, tolerance)
    report["accuracy_scope"] = "Simulation: all GT units and sorted spikes" if args.dataset == "mearec0" else "C14: best cluster against its one labelled neuron"
    report["result_sha256"] = sha256(result)
    report["raw_unchanged"] = sha256(raw) == digest
    report["status"] = "completed" if report["raw_unchanged"] else "raw_checksum_changed"
    save_report(report_path, report)
    if not report["raw_unchanged"]:
        raise SystemExit("The source checksum changed")
    print(f"SpyKING CIRCUS reference result: {report_path}", flush=True)


if __name__ == "__main__":
    main()
