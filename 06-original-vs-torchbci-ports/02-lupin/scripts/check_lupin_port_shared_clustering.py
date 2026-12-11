"""Check TorchBCI clustering against the saved upstream trial on identical C14 inputs."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from spikeinterface.preprocessing import bandpass_filter, common_reference
from spikeinterface.sorters.internal import lupin
from torchbci.lupin import clustering
from torchbci.spykingcircus2.recording import BandpassRecording, WhitenedRecording

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_lupin_c14 import worker
from hpc_herdingspikes_c14 import make_recording, paired_inputs


class CheckedClustering(BaseException):
    """Stop upstream once its prepared recording has served as the shared input."""


def compare_preprocessing(manifest, prepared):
    root = manifest.resolve().parents[2]
    spec, window, path, _ = paired_inputs("full", manifest, root)
    raw, _ = make_recording(spec, window, path, root=root)
    native_filter = common_reference(bandpass_filter(raw, freq_min=150., freq_max=7000., ftype="bessel",
                                                       filter_order=2, dtype="float32"))
    # Both full-port runs filtered one second at a time using one Torch CPU thread.
    torch.set_num_threads(1)
    port_filter = BandpassRecording(raw)
    port_prepared = WhitenedRecording(raw, seed=42)
    chunk = int(raw.sampling_frequency)
    count = raw.get_num_frames() // chunk
    measurements = []
    for block in (0, count // 2, count - 1):
        bounds = dict(start_frame=block * chunk, end_frame=(block + 1) * chunk)
        row = dict(**bounds)
        for name, ref, port in (("filtered_and_referenced", native_filter, port_filter),
                                ("whitened", prepared, port_prepared)):
            original = ref.get_traces(**bounds)
            revised = port.get_traces(**bounds)
            diff = np.abs(original.astype(np.float64) - revised)
            row[name] = dict(values=diff.size, different=int(np.count_nonzero(diff)),
                             max_absolute_difference=float(diff.max()), mean_absolute_difference=float(diff.mean()))
        measurements.append(row)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "detection_run", "clustering_run", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    source = args.detection_run / "native_peaks.npy"
    peaks = np.load(source)
    assert len(peaks) == 726451 and sha256(source) == "bcfb9a21a0054f4eafaeab8d92e06a9b48d7f3a27b98092a3e72cacd048e53df"
    expected = np.load(args.clustering_run / "final_clustering.npy")
    expected_order = np.load(args.clustering_run / "order.npy")
    noise = np.load(args.detection_run / "noise.npy")
    expected_signal = json.loads((args.detection_run / "trace.json").read_text())["preprocessed_sha256"]
    cache = lupin.cache_preprocessing
    select = clustering.select_peaks
    audit = {}

    def capture_order(candidates, **kwargs):
        chosen, indices = select(candidates, **kwargs, return_indices=True)
        assert np.array_equal(indices, expected_order)
        audit["selection_order_matches"] = True
        return chosen

    def check(*cache_args, **kwargs):
        recording, info = cache(*cache_args, **kwargs)
        binary, = Path(info["folder"]).glob("*.raw")
        assert sha256(binary) == expected_signal
        with patch.object(clustering, "select_peaks", capture_order):
            _, labels, ids = clustering.cluster_peaks(recording, peaks, noise, 42, kwargs["job_kwargs"],
                                                       selection_seed=42)
        aligned = np.empty_like(labels)
        aligned[expected_order] = labels
        audit.update(job=os.environ["SLURM_JOB_ID"], source_detection_sha256=sha256(source),
                     prepared_signal_sha256=expected_signal, port_source_sha256=sha256(clustering.__file__),
                     detections=len(peaks), groups=len(ids), assigned=int((labels >= 0).sum()),
                     unassigned=int((labels < 0).sum()), label_mismatches=int(np.count_nonzero(aligned != expected)))
        audit["full_C14_preprocessing_windows"] = compare_preprocessing(args.manifest, recording)
        save_report(args.output, audit)
        raise CheckedClustering

    with tempfile.TemporaryDirectory(prefix="lupin-shared-input-") as scratch:
        config = SimpleNamespace(window="full", seed=42, manifest=args.manifest, output=Path(scratch) / "original")
        with patch.dict(os.environ, {"LUPIN_SORTER_SCRATCH":scratch}), patch.object(lupin, "cache_preprocessing", check):
            try:
                worker(config)
            except CheckedClustering:
                return
        raise RuntimeError("Upstream did not supply the expected recording")


if __name__ == "__main__":
    main()
