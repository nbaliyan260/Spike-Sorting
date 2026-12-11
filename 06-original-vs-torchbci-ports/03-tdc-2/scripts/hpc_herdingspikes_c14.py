#!/usr/bin/env python3
"""Benchmark unmodified HerdingSpikes2 Lightning on a validated C14 window."""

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
VERSIONS = {"herdingspikes": "0.4.6", "spikeinterface": "0.105.4"}


def c14_inputs(window_name):
    return paired_inputs(window_name, ROOT / "benchmarks/c14/dataset.json", ROOT)


def paired_inputs(window_name, manifest, root):
    """Validate the manifest, native sample clock, recording window and supporting files."""
    spec = json.loads(Path(manifest).read_text())
    window = spec["windows"][window_name]
    raw = root / window["raw_file"]
    if window["start_sample"] != 0 or raw.stat().st_size != window["expected_bytes"]:
        raise ValueError("Recording does not match the declared recording window")
    for name in ("probe_file", "ground_truth_file", "metadata_file"):
        path = root / spec[name]
        if sha256(path) != spec["metadata_sha256"][path.name]:
            raise ValueError(f"Dataset source metadata changed: {path}")
    gt = load_integer_array(root / spec["ground_truth_file"], spec["full_samples_per_channel"])
    gt = gt[gt < window["n_samples_per_channel"]]
    if len(gt) != window["ground_truth_count"]:
        raise ValueError("Ground-truth count does not match the selected window")
    return spec, window, raw, gt


def make_recording(spec, window, raw, *, root=ROOT):
    from spikeinterface.core import BinaryRecordingExtractor
    from probeinterface import Probe

    mat = loadmat(root / spec["probe_file"])
    channel_ids = np.asarray(mat["chanMap0ind"]).ravel().astype(np.int64)
    connected = np.asarray(mat["connected"]).ravel().astype(bool)
    positions = np.column_stack([mat["xcoords"].ravel(), mat["ycoords"].ravel()])
    shanks = np.asarray(mat["shankInd"]).ravel()
    if (len(channel_ids) != spec["n_channels"] or len(np.unique(channel_ids)) != len(channel_ids)
            or np.any(channel_ids < 0) or np.any(channel_ids >= spec["n_channels"])
            or len(connected) != len(channel_ids) or positions.shape != (len(channel_ids), 2)
            or not np.isfinite(positions).all() or len(shanks) != len(channel_ids)
            or int(connected.sum()) != spec["connected_channels"]):
        raise ValueError("Unexpected channel mapping or coordinates")
    ids = channel_ids[connected]
    recording = BinaryRecordingExtractor(
        file_paths=[str(raw)], sampling_frequency=spec["sampling_frequency_hz"],
        dtype=spec["data_dtype"], num_channels=spec["n_channels"],
    ).select_channels(ids.tolist())
    probe = Probe(ndim=2, si_units="um")
    probe.set_contacts(positions=positions[connected], shapes="circle", shape_params={"radius": 5})
    probe.set_shank_ids(shanks[connected].astype(str))
    probe.set_device_channel_indices(np.arange(len(ids)))
    recording.set_probe(probe)
    # HS2 0.4.6 reads the legacy property directly; SI 0.105.4 stores the
    # authoritative coordinates in the probe. Mirror identical coordinates
    # for that upstream API, without changing signals or channel order.
    recording.set_property("location", positions[connected])
    if recording.get_num_frames() != window["n_samples_per_channel"]:
        raise ValueError("Reader returned the wrong recording duration")
    if not np.array_equal(recording.get_channel_ids(), ids):
        raise ValueError("Probe attachment changed raw channel IDs")
    if not np.array_equal(recording.get_channel_locations(), positions[connected]):
        raise ValueError("Probe coordinates no longer follow the selected channel order")
    legacy_positions = np.asarray([recording.get_channel_property(ch, "location") for ch in ids])
    if not np.array_equal(legacy_positions, positions[connected]):
        raise ValueError("HerdingSpikes legacy channel positions differ from the probe")
    raw_array = np.memmap(raw, dtype=spec["data_dtype"], mode="r",
                          shape=(window["n_samples_per_channel"], spec["n_channels"]))
    if not np.array_equal(recording.get_traces(start_frame=0, end_frame=32), raw_array[:32, ids]):
        raise ValueError("SpikeInterface traces differ from the declared binary layout")
    return recording, {"raw_channel_ids": ids.tolist(), "positions_um": positions[connected].tolist(),
                       "shank_ids": shanks[connected].tolist(),
                       "note": "Contact radius is a display placeholder; sorting uses the original centre coordinates. Identical coordinates are also stored in the legacy location property required by HS2 0.4.6."}


def worker(args):
    import herdingspikes as hs
    import spikeinterface.sorters as ss
    from spikeinterface.extractors.extractor_classes import HerdingspikesSortingExtractor

    spec, window, raw, _ = c14_inputs(args.window)
    recording, mapping = make_recording(spec, window, raw)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    params = ss.get_default_sorter_params("herdingspikes")
    # Respect the Slurm allocation instead of upstream's all-core default.
    params["clustering_n_jobs"] = int(os.environ["SLURM_CPUS_PER_TASK"])
    sorter_dir = out / "sorter"
    sorter_dir.mkdir()
    params["out_file"] = str(sorter_dir / "HS2_detected")
    save_report(out / "input_mapping.json", mapping)
    save_report(out / "parameters.json", params)
    # Call the same upstream stages as SI's HS2 wrapper. SI's default wrapper
    # serialization drops the legacy location property required by HS2 0.4.6;
    # passing the validated live recording preserves it without patching either
    # upstream package or changing the algorithm.
    detection = hs.HSDetectionLightning(recording, params)
    detection.DetectFromRaw()
    clustering = hs.HSClustering(detection)
    clustering.ShapePCA()
    clustering.CombinedClustering(
        alpha=params["clustering_alpha"], cluster_subset=params["clustering_subset"],
        bandwidth=params["clustering_bandwidth"], bin_seeding=params["clustering_bin_seeding"],
        min_bin_freq=params["clustering_min_bin_freq"], n_jobs=params["clustering_n_jobs"],
    )
    sorted_file = sorter_dir / "HS2_sorted.hdf5"
    clustering.SaveHDF5(str(sorted_file), sampling=recording.get_sampling_frequency())
    sorting = HerdingspikesSortingExtractor(file_path=sorted_file)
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
    out = ROOT / "results" / f"c14_{args.window}_herdingspikes_{job}"
    out.mkdir(parents=True, exist_ok=False)
    report_file = out / "benchmark.json"
    tolerance_ms = protocol["accuracy"]["tolerance_ms"]
    tolerance = round(spec["sampling_frequency_hz"] * tolerance_ms / 1000)
    report = {
        "algorithm": "HerdingSpikes2 Lightning", "implementation": "unmodified upstream reference stages through the C14 adapter; SpikeInterface reader, defaults and output extractor",
        "versions": installed, "source_url": "https://github.com/mhhennig/HS2",
        "dataset": "C14", "window": args.window, "scope": window["purpose"],
        "duration_seconds": window["n_samples_per_channel"] / spec["sampling_frequency_hz"],
        "sampling_frequency_hz": spec["sampling_frequency_hz"], "raw_sha256": digest,
        "metadata_sha256": spec["metadata_sha256"], "n_raw_channels": spec["n_channels"],
        "n_connected_channels": spec["connected_channels"], "ground_truth_count": len(gt),
        "ground_truth_clock": spec["ground_truth_clock"], "accuracy_tolerance_ms": tolerance_ms,
        "accuracy_tolerance_samples": tolerance,
        "accuracy_scope": "Best cluster against C14's one labelled neuron; other clusters are unlabelled",
        "seed": args.seed, "seed_scope": "Python and NumPy globals reset in each independent worker; no claim that every upstream RNG is controlled",
        "job_id": job, "node": socket.gethostname(), "compute": "CPU", "python": platform.python_version(),
        "allocated_cpus": os.environ["SLURM_CPUS_PER_TASK"],
        "timing_scope": "Independent worker process wall time including imports, input/probe setup, upstream sorting and saving; excludes scoring and raw checksumming. Diagnostic, not a repeated timing study.",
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
                raise RuntimeError(f"HerdingSpikes worker {i} failed with exit code {proc.returncode}")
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
    print(f"HerdingSpikes C14 result: {report_file}", flush=True)


if __name__ == "__main__":
    main()
