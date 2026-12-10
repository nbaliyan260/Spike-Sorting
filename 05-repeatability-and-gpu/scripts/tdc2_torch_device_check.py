"""Isolate CPU versus CUDA using the same TDC 2 Torch detector and frozen input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import spikeinterface
import torch

from hpc_tridesclous2_c14 import inputs, worker
from tdc2_gpu_detection_pilot import sorted_event_keys
from evaluate_spike_sorting import sha256


class DetectorMeasured(BaseException):
    """Stop the diagnostic once detection results have been collected."""


def main(manifest, output):
    import spikeinterface.sortingcomponents.peak_detection as detection

    output.mkdir(exist_ok=False)
    args = SimpleNamespace(manifest=manifest.resolve(), output=output / "input", window="full", seed=42)
    spec, window, raw, _ = inputs(args)
    if sha256(raw) != window["sha256"] or not torch.cuda.is_available():
        raise RuntimeError("Full C14 or CUDA unavailable")
    original = detection.detect_peaks
    report = {"recording_sha256": window["sha256"], "node": socket.gethostname(), "torch": torch.__version__,
              "spikeinterface": spikeinterface.__version__, "gpu": torch.cuda.get_device_name(0),
              "method": "locally_exclusive_torch", "detector_workers": 1, "trials": []}

    def intercept(recording, *, method, method_kwargs, job_kwargs):
        if method != "locally_exclusive" or recording.get_num_frames() != window["n_samples_per_channel"]:
            raise ValueError("Unexpected detector or recording")
        channels = recording.get_num_channels()
        assert channels == spec["connected_channels"]
        report["channels"] = channels
        report["noise_sha256"] = hashlib.sha256(np.asarray(method_kwargs["noise_levels"]).tobytes()).hexdigest()

        def detect(source, device):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            peaks = original(source, method=report["method"], method_kwargs=dict(method_kwargs, device=device),
                             job_kwargs=dict(job_kwargs, n_jobs=1, progress_bar=False))
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            return peaks, time.perf_counter() - start

        sample = recording.frame_slice(0, int(recording.get_sampling_frequency()))
        for device in ("cpu", "cuda:0"):
            detect(sample, device)
        by_device = {}
        for device in ("cpu", "cuda:0", "cuda:0", "cpu"):
            peaks, elapsed = detect(recording, device)
            keys = sorted_event_keys(peaks, channels)
            amplitudes = peaks["amplitude"][np.lexsort((peaks["channel_index"], peaks["sample_index"]))]
            if device in by_device:
                last_keys, last_amplitudes = by_device[device]
                if not (np.array_equal(keys, last_keys) and np.array_equal(amplitudes, last_amplitudes)):
                    raise ValueError(f"Detector changed on identical input for {device}")
            by_device[device] = keys, amplitudes
            report["trials"].append(dict(device=device, seconds=elapsed, candidates=len(keys)))
            print(json.dumps(report["trials"][-1]), flush=True)
        cpu, gpu = by_device["cpu"], by_device["cuda:0"]
        common, i, j = np.intersect1d(cpu[0], gpu[0], assume_unique=True, return_indices=True)
        report.update(common=len(common), cpu_only=len(cpu[0])-len(common), gpu_only=len(gpu[0])-len(common),
                      same_sample_and_channel=bool(np.array_equal(cpu[0], gpu[0])),
                      same_amplitude_on_common=bool(np.array_equal(cpu[1][i], gpu[1][j])),
                      mean_seconds={d: statistics.mean(t["seconds"] for t in report["trials"] if t["device"] == d)
                                    for d in by_device})
        (output/"detector.json").write_text(json.dumps(report, indent=2) + "\n")
        raise DetectorMeasured()

    with tempfile.TemporaryDirectory(prefix="tdc2-device-", dir=os.environ.get("TMPDIR", "/tmp")) as scratch:
        with patch.dict(os.environ, TDC2_SORTER_SCRATCH=scratch), patch.object(detection, "detect_peaks", intercept):
            try:
                worker(args)
            except DetectorMeasured:
                return
    raise RuntimeError("The sorter never called the detector")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    main(options.manifest, options.output)
