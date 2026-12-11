"""Run the pinned original TDC 2 on CPU with explicit sampling controls."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from spikeinterface import sorters
from spikeinterface.sorters.internal import tridesclous2 as upstream
from spikeinterface.sortingcomponents import peak_detection, peak_selection, matching
from spikeinterface.sortingcomponents.clustering import main as clustering

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import save_report
from hpc_herdingspikes_c14 import make_recording, paired_inputs
from verify_c14_benchmark import independent_best_cluster
from trace_tdc2_port_stages import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["original-fixed-whitening", "original-all-controls", "original-seeded-fine"], required=True)
    parser.add_argument("--window", choices=["first30s", "full"], required=True)
    args = parser.parse_args()
    if version("spikeinterface") != "0.105.4":
        raise ValueError("Expected SpikeInterface 0.105.4")
    spec, window, path, truth = paired_inputs(args.window, args.manifest, args.manifest.parent.parent.parent)
    if sha256(path) != window["sha256"]:
        raise ValueError("Incorrect raw data checksum")
    raw, _ = make_recording(spec, window, path, root=args.manifest.parent.parent.parent)
    args.output.mkdir(parents=True, exist_ok=False)
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    params = sorters.get_default_sorter_params("tridesclous2")
    params.update(seed=seed, cache_preprocessing_mode="folder", save_array=False,
                  job_kwargs=dict(n_jobs=4, chunk_duration="1s", max_threads_per_worker=1, mp_context="fork"))
    whiten, select, average = upstream.whiten, peak_selection.select_peaks, upstream.estimate_templates_with_accumulator
    controls = {}
    stages = {}
    detect = peak_detection.detect_peaks
    group = clustering.find_clusters_from_peaks
    fit = matching.find_spikes_from_templates

    def fixed_whiten(recording, **kwargs):
        controls["whitening_seed"] = seed
        model = whiten(recording, **dict(kwargs, seed=seed))
        stages["whitening_matrix"] = fingerprint(np.asarray(model._kwargs["W"], dtype="float32"))
        return model

    def traced_detection(recording, **kwargs):
        stages["noise"] = fingerprint(kwargs["method_kwargs"]["noise_levels"])
        peaks = detect(recording, **kwargs)
        stages["candidates"] = fingerprint(peaks)
        return peaks

    def traced_groups(recording, peaks, **kwargs):
        stages["selected_peaks"] = fingerprint(peaks)
        ids, labels, extra = group(recording, peaks, **kwargs)
        stages["cluster_labels"] = fingerprint(labels)
        stages["cluster_ids"] = fingerprint(ids)
        return ids, labels, extra

    def traced_matching(recording, bank, **kwargs):
        stages["template_ids"] = fingerprint(bank.unit_ids)
        stages["template_shapes"] = fingerprint(bank.templates_array)
        events = fit(recording, bank, **kwargs)
        stages["matched_events"] = fingerprint(events)
        return events

    def fixed_select(peaks, **kwargs):
        controls["selection_seed"] = seed
        return select(peaks, **dict(kwargs, seed=seed))

    def serial_average(*args, **kwargs):
        controls["template_workers"] = 1
        return average(*args, **dict(kwargs, n_jobs=1))

    with TemporaryDirectory(prefix="tdc2-reference-") as scratch, ExitStack() as stack:
        stack.enter_context(patch.object(upstream, "whiten", fixed_whiten))
        if args.mode in ("original-all-controls", "original-seeded-fine"):
            stack.enter_context(patch.object(peak_selection, "select_peaks", fixed_select))
            stack.enter_context(patch.object(upstream, "estimate_templates_with_accumulator", serial_average))
            stack.enter_context(patch.object(peak_detection, "detect_peaks", traced_detection))
            stack.enter_context(patch.object(clustering, "find_clusters_from_peaks", traced_groups))
            stack.enter_context(patch.object(matching, "find_spikes_from_templates", traced_matching))
        if args.mode == "original-seeded-fine":
            from functools import partial
            from spikeinterface.sortingcomponents.matching import tdc_peeler
            constructor = partial(tdc_peeler.MatchedFilteringPeakDetector,
                                  random_chunk_kwargs=dict(num_chunks_per_segment=5, seed=seed))
            stack.enter_context(patch.object(tdc_peeler, "MatchedFilteringPeakDetector", constructor))
            controls["fine_detector_seed"] = seed
        started = monotonic()
        sorting = sorters.run_sorter("tridesclous2", raw, folder=Path(scratch) / "sorter", **params)
        seconds = monotonic() - started
        if "whitening_seed" not in controls:
            raise RuntimeError("Requested whitening control was not reached")
        vector, ids = sorting.to_spike_vector(), np.asarray(sorting.unit_ids)
        assert len(vector) and np.all(vector["segment_index"] == 0)
        times, labels = vector["sample_index"], ids[vector["unit_index"]]
        order = np.lexsort((labels, times))
        times, labels = times[order], labels[order]
        stages["final_times"] = fingerprint(times)
        stages["final_labels"] = fingerprint(labels)
        np.savez(args.output / "native.npz", spikes=vector, unit_ids=ids)
        np.save(args.output / "spike_times.npy", times)
        np.save(args.output / "spike_clusters.npy", labels)
    score = independent_best_cluster(truth, times, labels, round(raw.sampling_frequency * .001))
    save_report(args.output / "verified.json", dict(dataset=spec["dataset"], window=args.window,
                score=score, seconds=seconds, job=os.environ["SLURM_JOB_ID"], mode=args.mode,
                input_sha256=window["sha256"], controls=controls, stages=stages, torch=torch.__version__,
                source_sha256=sha256(upstream.__file__), runner_sha256=sha256(__file__)))


if __name__ == "__main__":
    main()
