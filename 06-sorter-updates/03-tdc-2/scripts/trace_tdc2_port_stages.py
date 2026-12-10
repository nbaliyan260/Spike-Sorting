"""Run one independent TDC 2 CPU trial and fingerprint the stages in execution order."""
import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_herdingspikes_c14 import paired_inputs
from hpc_sc2_port_pair import run_worker


def fingerprint(values):
    array = np.asarray(values)
    if array.dtype.names:
        return {name: fingerprint(array[name]) for name in array.dtype.names}
    digest = hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()
    return {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": digest}


def run(args):
    import torchbci.tridesclous2 as port
    import torchbci.tridesclous2.sorter as sorter
    from torchbci.spykingcircus2.whitening import LocalWhitening

    manifest = args.manifest.resolve()
    spec, window, raw, truth = paired_inputs(args.window, manifest, manifest.parents[2])
    if sha256(raw) != window["sha256"]:
        raise ValueError("Raw recording differs from the benchmark manifest")
    stages = {}
    assignments = {}
    original_fit = LocalWhitening.fit
    prepare = sorter.prepare_recording
    cluster = sorter.cluster_peaks
    templates = sorter.make_templates
    match = sorter.match_recording
    detect = sorter.detect_candidates

    def fit(cls, read_filtered, *pargs, **kwargs):
        slices = []
        def capture(start, end):
            slices.append([int(start), int(end)])
            return read_filtered(start, end)
        matrix = original_fit(capture, *pargs, **kwargs)
        stages["whitening_windows"] = slices
        stages["whitening_matrix"] = fingerprint(matrix.weights.numpy())
        return matrix

    def preprocess(recording, folder, seed, *pargs, **kwargs):
        chosen = seed if args.mode in ("baseline", "controlled-port", "fixed-fine-detector", "final-port") else 42
        result = prepare(recording, folder, chosen, *pargs, **kwargs)
        stages["prepared_signal_sha256"] = sha256(folder / "prepared.bin")
        return result

    def detect_peaks(prepared, noise, *pargs, **kwargs):
        stages["noise"] = fingerprint(noise)
        peaks = detect(prepared, noise, *pargs, **kwargs)
        stages["candidates"] = fingerprint(peaks)
        return peaks

    def group(*pargs, **kwargs):
        if args.mode in ("fixed-whitening-and-selection", "fixed-sampling-and-templates"):
            kwargs["selection_seed"] = 42
        peaks, labels, ids = cluster(*pargs, **kwargs)
        stages["selected_peaks"] = fingerprint(peaks)
        stages["cluster_labels"] = fingerprint(labels)
        stages["cluster_ids"] = fingerprint(ids)
        keep = labels >= 0
        assignments["after_clustering"] = (peaks["sample_index"][keep], labels[keep])
        return peaks, labels, ids

    def build(*pargs, **kwargs):
        bank = templates(*pargs, **kwargs)
        stages["template_ids"] = fingerprint(bank.unit_ids)
        stages["template_shapes"] = fingerprint(bank.templates_array)
        return bank

    def fit_spikes(recording, bank, *pargs, **kwargs):
        # These historical controls isolate the earlier three changes. The
        # fixed-fine-detector diagnostic supplies its seed at construction.
        if args.mode in ("controlled-port", "fixed-fine-detector") and "fine_detection_seed" in kwargs:
            kwargs["fine_detection_seed"] = None
        events, checked = match(recording, bank, *pargs, **kwargs)
        stages["matched_events"] = fingerprint(events)
        assignments["before_merging"] = (events["sample_index"], bank.unit_ids[events["cluster_index"]])
        return events, checked

    def average_in_order(*pargs, **kwargs):
        # Floating-point addition can change with the order workers finish.
        return accumulate(*pargs, **dict(kwargs, n_jobs=1))

    from torchbci.lupin import clustering
    accumulate = clustering.estimate_templates_with_accumulator
    with ExitStack() as stack:
        if args.mode in ("controlled-port", "fixed-fine-detector", "final-port"):
            stack.enter_context(patch.object(port, "run_tridesclous2",
                partial(port.run_tridesclous2, deterministic_sampling=True)))
        if args.mode == "fixed-fine-detector":
            from spikeinterface.sortingcomponents.matching import tdc_peeler
            make_detector = tdc_peeler.MatchedFilteringPeakDetector

            def seeded_fine_detector(*pargs, **kwargs):
                kwargs["random_chunk_kwargs"] = dict(num_chunks_per_segment=5, seed=42)
                detector = make_detector(*pargs, **kwargs)
                stages["fine_detector_medians"] = fingerprint(detector.medians)
                stages["fine_detector_thresholds"] = fingerprint(detector.abs_thresholds)
                return detector

            stack.enter_context(patch.object(tdc_peeler, "MatchedFilteringPeakDetector", seeded_fine_detector))
        if args.mode == "fixed-sampling-and-templates":
            stack.enter_context(patch.object(clustering, "estimate_templates_with_accumulator", average_in_order))
        stack.enter_context(patch.object(LocalWhitening, "fit", classmethod(fit)))
        for name, fn in [("prepare_recording", preprocess), ("detect_candidates", detect_peaks),
                         ("cluster_peaks", group), ("make_templates", build), ("match_recording", fit_spikes)]:
            stack.enter_context(patch.object(sorter, name, fn))
        run_worker(args.window, args.output, manifest, "tdc2")

    times, labels = [np.load(args.output / name) for name in ("spike_times.npy", "spike_clusters.npy")]
    stages["final_times"] = fingerprint(times)
    stages["final_labels"] = fingerprint(labels)
    assignments["after_merging"] = (times, labels)
    scores = {}
    for stage, (times, labels) in assignments.items():
        order = np.argsort(labels, kind="stable")
        ids, starts = np.unique(labels[order], return_index=True)
        groups = dict(zip(map(int, ids), np.split(times[order], starts[1:]))) if ids.size else {}
        scores[stage] = paired_accuracy(truth, groups, round(spec["sampling_frequency_hz"] * .001))
    save_report(args.output / "trace.json", dict(mode=args.mode, recording=spec["dataset"], window=args.window,
                input_sha256=window["sha256"], seed=42, stages=stages, scores=scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "fixed-whitening", "fixed-whitening-and-selection", "fixed-sampling-and-templates", "controlled-port", "fixed-fine-detector", "final-port"])
    parser.add_argument("window", choices=["first30s", "full"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
