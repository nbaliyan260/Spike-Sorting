"""Run upstream CPU Lupin with the same four sampling/order controls as the revised port."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
from spikeinterface import sorters
from spikeinterface.sorters.internal import lupin
from spikeinterface.sortingcomponents import peak_detection, peak_selection, tools

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_herdingspikes_c14 import make_recording, paired_inputs
from verify_c14_benchmark import independent_best_cluster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--window", choices=["first30s", "full"], default="full")
    args = parser.parse_args()
    if version("spikeinterface") != "0.105.4":
        raise ValueError("These controls apply to the tested SpikeInterface release 0.105.4")
    root = args.manifest.resolve().parents[2]
    spec, window, path, truth = paired_inputs(args.window, args.manifest, root)
    assert sha256(path) == window["sha256"]
    raw, _ = make_recording(spec, window, path, root=root)
    args.output.mkdir(parents=True, exist_ok=False)
    seed = 42
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    np.random.seed(seed)
    params = sorters.get_default_sorter_params("lupin")
    params.update(seed=seed, cache_preprocessing_mode="folder", save_array=False,
                  job_kwargs=dict(n_jobs=4, chunk_duration="1s", max_threads_per_worker=1, mp_context="fork"))
    learn, detect = tools.get_prototype_and_waveforms_from_recording, peak_detection.detect_peaks
    select, average = peak_selection.select_peaks, lupin.estimate_templates_with_accumulator
    controls = {}

    def learn_serial(*args, **kwargs):
        kwargs["job_kwargs"] = dict(kwargs["job_kwargs"], n_jobs=1)
        model, waveforms, examples = learn(*args, **kwargs)
        controls["training_examples"] = len(examples)
        return model, waveforms, examples

    def detect_seeded(*args, **kwargs):
        assert kwargs["method"] == "matched_filtering"
        kwargs["method_kwargs"] = dict(kwargs["method_kwargs"], random_chunk_kwargs=dict(num_chunks_per_segment=5, seed=seed))
        peaks = detect(*args, **kwargs)
        controls["detected"] = len(peaks)
        return peaks

    def select_seeded(*args, **kwargs):
        if kwargs.get("method") == "uniform" and kwargs.get("seed") is None:
            kwargs["seed"] = seed
            controls["selected_for_clustering"] = min(len(args[0]), kwargs["n_peaks"])
        return select(*args, **kwargs)

    def average_serial(*args, **kwargs):
        controls["template_workers"] = 1
        return average(*args, **dict(kwargs, n_jobs=1))

    with tempfile.TemporaryDirectory(prefix="lupin-native-") as scratch, ExitStack() as changes:
        for module, name, function in ((tools, "get_prototype_and_waveforms_from_recording", learn_serial),
                                       (peak_detection, "detect_peaks", detect_seeded),
                                       (peak_selection, "select_peaks", select_seeded),
                                       (lupin, "estimate_templates_with_accumulator", average_serial)):
            changes.enter_context(patch.object(module, name, function))
        started = time.monotonic()
        sorting = sorters.run_sorter("lupin", raw, folder=Path(scratch) / "sorter", verbose=True, **params)
        seconds = time.monotonic() - started
        vector = sorting.to_spike_vector()
        ids = np.asarray(sorting.unit_ids)
        assert len(vector) and (vector["segment_index"] == 0).all()
        times = vector["sample_index"]
        labels = ids[vector["unit_index"]]
        order = np.lexsort((labels, times))
        times, labels = times[order], labels[order]
        np.save(args.output / "spike_times.npy", times)
        np.save(args.output / "spike_clusters.npy", labels)
    assert set(controls) == {"training_examples", "detected", "selected_for_clustering", "template_workers"}
    score = independent_best_cluster(truth, times, labels, round(raw.sampling_frequency * .001))
    save_report(args.output / "verified.json", dict(dataset=spec["dataset"], window=args.window,
                job=os.environ["SLURM_JOB_ID"], node=os.environ["SLURMD_NODENAME"], input_sha256=window["sha256"],
                seed=seed, controls=controls, units=len(ids), spikes=len(times), score=score, seconds=seconds,
                runner_sha256=sha256(__file__), unit_ids=ids.tolist(),
                output_sha256={name:sha256(args.output / name) for name in ("spike_times.npy", "spike_clusters.npy")}))


if __name__ == "__main__":
    main()
