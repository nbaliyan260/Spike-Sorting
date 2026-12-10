"""Run full C14 TDC 2 and time both detectors on the same cached recording."""
import argparse
from hashlib import sha256 as hash_bytes
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_tridesclous2_c14 import inputs, worker


def sorted_event_keys(peaks, channels):
    if not np.all(peaks["segment_index"] == 0):
        raise ValueError("Expected a single recording segment")
    keys = np.sort(peaks["sample_index"].astype(np.int64) * channels + peaks["channel_index"])
    if np.any(np.diff(keys) == 0):
        raise ValueError("Duplicate sample/channel in the detector output")
    return keys


def main():
    import spikeinterface.sortingcomponents.peak_detection as detection
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--single", choices=("cpu", "gpu"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run_args = SimpleNamespace(manifest=args.manifest.resolve(), window="full", seed=42,
                               output=args.output / "hybrid")
    spec, window, raw, gt = inputs(run_args)
    if args.single:
        run_args.output = args.output / "sort"
        calls = []
        original = detection.detect_peaks

        def detect(recording, *, method, method_kwargs, job_kwargs):
            if method != "locally_exclusive" or calls:
                raise ValueError("Unexpected original detector call")
            if args.single == "gpu":
                method = "locally_exclusive_torch"
                method_kwargs = dict(method_kwargs, device="cuda:0")
                job_kwargs = dict(job_kwargs, n_jobs=1)
            peaks = original(recording, method=method, method_kwargs=method_kwargs, job_kwargs=job_kwargs)
            calls.append(len(peaks))
            return peaks

        detection.detect_peaks = detect
        start = time.perf_counter()
        worker(run_args)
        seconds = time.perf_counter() - start
        if len(calls) != 1:
            raise RuntimeError("Expected one full detector call")
        _, _, units = load_run(run_args.output, window["n_samples_per_channel"])
        save_report(args.output / "single.json", dict(seconds=seconds, candidates=calls[0],
                    accuracy=paired_accuracy(gt, units, 30)))
        return
    if sha256(raw) != window["sha256"]:
        raise ValueError("Raw C14 checksum mismatch")
    if version("spikeinterface") != "0.105.4" or not torch.cuda.is_available():
        raise RuntimeError("Expected pinned SpikeInterface and an allocated CUDA device")
    report = dict(raw_sha256=window["sha256"], dataset="full C14", job=os.environ["SLURM_JOB_ID"],
                  node=socket.gethostname(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                  spikeinterface=version("spikeinterface"), motion_correction=False, trials=[],
                  timing_scope="Wall time for detection including dispatch, input reads, GPU transfers and returning peaks. Shared cached input; warm-up and comparison excluded.")
    dest = args.output / "pilot.json"
    save_report(dest, report)
    original = detection.detect_peaks

    def compare(recording, *, method, method_kwargs, job_kwargs):
        if method != "locally_exclusive" or report["trials"]:
            raise ValueError("Unexpected TDC 2 detection stage")
        if recording.get_num_frames() != window["n_samples_per_channel"]:
            raise ValueError("Detector did not receive the full recording")
        channels = recording.get_num_channels()
        if channels != spec["connected_channels"]:
            raise ValueError("Detector received an unexpected channel count")
        report["noise_sha256"] = hash_bytes(np.asarray(method_kwargs["noise_levels"]).tobytes()).hexdigest()
        def run(device, source):
            params = dict(method_kwargs)
            jobs = dict(job_kwargs, progress_bar=False)
            name = method
            if device == "gpu":
                name = "locally_exclusive_torch"
                params["device"] = "cuda:0"
                jobs["n_jobs"] = 1
                torch.cuda.synchronize()
            start = time.perf_counter()
            events = original(source, method=name, method_kwargs=params, job_kwargs=jobs)
            if device == "gpu":
                torch.cuda.synchronize()
            return events, time.perf_counter() - start
        short = recording.frame_slice(0, int(recording.get_sampling_frequency()))
        for device in ("cpu", "gpu"):
            run(device, short)
        keys = {}
        times = {"cpu": [], "gpu": []}
        for device in ("cpu", "gpu", "gpu", "cpu"):
            events, elapsed = run(device, recording)
            if device == "gpu":
                gpu_events = events
            current = sorted_event_keys(events, channels)
            if device in keys and not np.array_equal(current, keys[device]):
                raise ValueError(f"Detector outputs changed on identical input: {device}")
            keys[device] = current
            times[device].append(elapsed)
            report["trials"].append(dict(device=device, seconds=elapsed, candidates=len(events)))
            save_report(dest, report)
            print(device, len(events), elapsed, flush=True)
        matched = len(np.intersect1d(keys["cpu"], keys["gpu"], assume_unique=True))
        cpu, gpu = map(statistics.mean, (times["cpu"], times["gpu"]))
        report.update(cpu_seconds=cpu, gpu_seconds=gpu, speed_ratio=cpu/gpu,
                      cpu_workers=job_kwargs["n_jobs"], gpu_workers=1, channels=channels,
                      frames=recording.get_num_frames(), matched=matched, cpu_only=len(keys["cpu"])-matched,
                      gpu_only=len(keys["gpu"])-matched, equal=bool(np.array_equal(keys["cpu"], keys["gpu"])))
        for name, values in keys.items():
            np.save(args.output / (name + "_sample_channel_keys.npy"), values)
        save_report(dest, report)
        return gpu_events

    detection.detect_peaks = compare
    try:
        worker(run_args)
    finally:
        detection.detect_peaks = original
    if len(report["trials"]) != 4:
        raise RuntimeError("Detector stage was not benchmarked")
    _, _, units = load_run(run_args.output, window["n_samples_per_channel"])
    report.update(hybrid_accuracy=paired_accuracy(gt, units, 30), status="detector_verified")
    save_report(dest, report)
    clean = {}
    outputs = {}
    for device in ("cpu", "gpu"):
        folder = args.output / ("full-" + device)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(run_args.manifest),
                        str(folder), "--single", device], check=True)
        clean[device] = json.loads((folder / "single.json").read_text())
        outputs[device] = load_run(folder / "sort", window["n_samples_per_channel"])
    cpu_times, cpu_labels, _ = outputs["cpu"]
    gpu_times, gpu_labels, _ = outputs["gpu"]
    from evaluate_spike_sorting import count_matches
    matched = count_matches(np.sort(cpu_times), np.sort(gpu_times), 0)
    report.update(full_runs=clean, full_speed_ratio=clean["cpu"]["seconds"]/clean["gpu"]["seconds"],
                  final_spikes_cpu=len(cpu_times), final_spikes_gpu=len(gpu_times),
                  final_exact_sample_matches=matched,
                  final_pooled_times_equal=bool(np.array_equal(cpu_times, gpu_times)),
                  final_times_and_labels_equal=bool(np.array_equal(cpu_times, gpu_times)
                                                    and np.array_equal(cpu_labels, gpu_labels)),
                  status="complete")
    save_report(dest, report)


if __name__ == "__main__":
    main()
