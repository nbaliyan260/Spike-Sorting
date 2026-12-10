"""Time the pinned CPU sorter and trace spike-time matches on full C14."""
import argparse
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
import json
import linecache
import os
from pathlib import Path
import random
import socket
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat

from hpc_spikesift_c14 import ROOT, VERSIONS, c14_inputs, sha256

BASE = ROOT / "results/c14_full_spikesift_296783/run-1"


def prepare(binary, raw, spec, samples, ids):
    source = np.memmap(raw, dtype=spec["data_dtype"], mode="r", shape=(samples, 384))
    with binary.open("xb") as output:
        for start in range(0, samples, 30000):
            np.ascontiguousarray(source[start:start + 30000, ids]).tofile(output)
    expected = json.loads((BASE / "input_verification.json").read_text())
    if sha256(binary) != expected["connected_binary_sha256"]:
        raise ValueError("Connected-channel input differs from the verified original run")


def timed(stack, owner, name, category, seconds, calls):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        start = perf_counter()
        result = original(*args, **kwargs)
        seconds[category] += perf_counter() - start
        calls[category] += 1
        return result

    stack.enter_context(patch.object(owner, name, call))


def install_timers(stack, core, api, seconds, calls):
    groups = {
        "initial_channel_scoring": ["compute_amplitude_scores"],
        "peak_search": ["detect_spike_peaks"],
        "waveform_and_feature_extraction": ["extract_waveforms", "extract_spike_features"],
        "within_segment_clustering": ["perform_hierarchical_clustering", "perform_final_clustering", "compute_inter_channel_differences"],
        "waveform_subtraction": ["compute_average_spike_amplitude", "subtract_average_waveform"],
        "post_subtraction_statistics": ["update_spike_statistics"],
    }
    for category, names in groups.items():
        for name in names:
            timed(stack, core, name, category, seconds, calls)
    for name in ["initialize_buffer", "load_next_batch", "determine_segment_duration", "extract_segment"]:
        timed(stack, core.CyclicBufferContext, name, "input_filtering_and_segmentation", seconds, calls)
    timed(stack, api, "find_optimal_assignment", "link_segments", seconds, calls)


def install_trace(stack, core, samples):
    # Each mask counts a sample time once even when several channels/passes propose it.
    masks = {key: np.zeros(samples, dtype=bool) for key in [
        "threshold_peaks", "hierarchical_cluster", "unthresholded_refinement_peaks",
        "after_template_projection", "final_cluster_before_acceptance"]}
    offset = 0
    extract = core.CyclicBufferContext.extract_segment

    def segment(ctx, **kwargs):
        nonlocal offset
        offset = ctx.recording.recording_offset + ctx.current_ms * ctx.samples_per_ms
        return extract(ctx, **kwargs)

    stack.enter_context(patch.object(core.CyclicBufferContext, "extract_segment", segment))
    detect = core.detect_spike_peaks
    site_stage = {}

    def peaks(**kwargs):
        caller = sys._getframe(1)
        line = caller.f_lineno
        if line not in site_stage:
            lines = linecache.getlines(caller.f_code.co_filename)
            expression = "".join(lines[line - 1:line + 7]).replace(" ", "")
            if "mad_threshold=0.0" in expression:
                site_stage[line] = "unthresholded_refinement_peaks"
            elif "mad_threshold=mad_thresholds[target_channel]" in expression:
                site_stage[line] = "threshold_peaks"
            else:
                raise RuntimeError("Unrecognized upstream peak-search call")
        values = detect(**kwargs)
        masks[site_stage[line]][offset + values] = True
        return values

    stack.enter_context(patch.object(core, "detect_spike_peaks", peaks))
    hierarchy = core.perform_hierarchical_clustering
    final = core.perform_final_clustering

    def first(*args, **kwargs):
        result = hierarchy(*args, **kwargs)
        masks["hierarchical_cluster"][offset + result[0]] = True
        return result

    def last(*args, **kwargs):
        masks["after_template_projection"][offset + kwargs["spike_positions"]] = True
        result = final(*args, **kwargs)
        masks["final_cluster_before_acceptance"][offset + result[0]] = True
        return result

    stack.enter_context(patch.object(core, "perform_hierarchical_clustering", first))
    stack.enter_context(patch.object(core, "perform_final_clustering", last))
    return masks


def matches(times, truth):
    idx = count = 0
    for t in truth:
        idx = max(idx, int(times.searchsorted(t - 30)))
        if idx < len(times) and times[idx] <= t + 30:
            count += 1
            idx += 1
    return count


def run(args):
    import spikesift._core as core
    import spikesift.core as api
    from spikesift import Recording, perform_spike_sorting

    if {k: version(k) for k in VERSIONS} != VERSIONS:
        raise ValueError("Unexpected package versions")
    spec, window, raw, truth = c14_inputs("full")
    size = window["n_samples_per_channel"]
    mat = loadmat(ROOT / spec["probe_file"])
    mask = mat["connected"].ravel().astype(bool)
    ids = mat["chanMap0ind"].ravel()[mask]
    positions = np.column_stack([mat[k].ravel() for k in ["xcoords", "ycoords"]])[mask]
    if args.mode == "prepare":
        return prepare(args.binary, raw, spec, size, ids)
    random.seed(42)
    np.random.seed(42)
    rec = Recording(binary_file=str(args.binary), data_type="int16",
                    probe_geometry=positions, sampling_frequency=30000, num_samples=size)
    params = json.loads((BASE / "parameters.json").read_text())
    params["verbose"] = False
    seconds, calls = Counter(), Counter()
    with ExitStack() as stack:
        if args.mode == "timing":
            install_timers(stack, core, api, seconds, calls)
        if args.mode == "detail":
            for name in ["apply_bandpass_filter", "transpose_and_compute_minima", "compute_drift_heuristic"]:
                timed(stack, core, name, name, seconds, calls)
            timed(stack, api.Recording, "read", "recording_read", seconds, calls)
        if args.mode == "trace":
            masks = install_trace(stack, core, size)
        start = perf_counter()
        sorted_recording = perform_spike_sorting(rec, **params)
        public = sorted_recording.all_spikes()
        wall = perf_counter() - start

    mapping = json.loads((BASE / "unit_id_mapping.json").read_text())
    times, labels = (np.load(BASE / name) for name in ["spike_times.npy", "spike_clusters.npy"])
    assert set(public) == {int(x) for x in mapping.values()}
    for label, unit in mapping.items():
        assert np.array_equal(np.sort(public[int(unit)]), times[labels == int(label)])
    info = dict(job=os.environ["SLURM_JOB_ID"], node=socket.gethostname(), mode=args.mode,
                window="full C14", version=version("spikesift"), seconds_sort_and_public_export=wall,
                exact_saved_baseline=True, known_spikes=len(truth))
    if args.mode in ("timing", "detail"):
        seconds["remaining_sorter_and_timer_overhead"] = wall - sum(seconds.values())
        info.update(stage_seconds=dict(seconds), calls=dict(calls))
    if args.mode == "trace":
        stages = {k: np.flatnonzero(v) for k, v in masks.items()}
        stages["all_within_segment_groups"] = np.unique(np.concatenate([
            t for segment in sorted_recording.sorted_segments for t in segment.spike_clusters]))
        stages["all_exported_groups"] = np.unique(times)
        stages["best_exported_group"] = np.sort(public[24])  # Baseline best unit.
        info["timing_coincidences"] = {}
        for name, train in stages.items():
            controls = [matches(train, np.sort((truth + shift) % size)) for shift in
                        [-30000, -15000, -3000, 3000, 15000, 30000]]
            info["timing_coincidences"][name] = dict(unique_times=len(train),
                known_times_matched=matches(train, truth), shifted_controls=controls)
        info["control_shifts_samples"] = [-30000, -15000, -3000, 3000, 15000, 30000]
    args.report.write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "plain", "timing", "trace", "detail"])
    parser.add_argument("binary", type=Path)
    parser.add_argument("report", type=Path)
    run(parser.parse_args())
