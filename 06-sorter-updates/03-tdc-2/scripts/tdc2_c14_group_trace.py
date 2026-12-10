"""Capture candidate ancestry and waveform snippets for the validated TDC 2 output."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from spikeinterface.sortingcomponents.clustering import iterative_isosplit as iso
import torchbci.tridesclous2 as port
import torchbci.tridesclous2.sorter as sorter

from evaluate_spike_sorting import sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_herdingspikes_c14 import paired_inputs
from hpc_sc2_port_pair import run_worker


def extract_windows(recording, times, channels):
    def read(t):
        x = recording.get_traces(start_frame=int(t)-30, end_frame=int(t)+75)
        if channels is not None:
            x = x[:, channels]
        return x - np.median(x[:8], axis=0)
    return np.stack([read(t) for t in times])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    spec, win, path, truth = paired_inputs("full", args.manifest, args.manifest.parents[2])
    assert sha256(path) == win["sha256"]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    arrays = {}
    ctx = {}
    split = iso.split_clusters
    merge = iso.merge_peak_labels_from_templates
    cluster = sorter.cluster_peaks
    match = sorter.match_recording

    def trace_split(original_labels, recording, features, *a, **kw):
        arrays["candidate_times"] = features["peaks"]["sample_index"].copy()
        arrays["channels"] = features["peaks"]["channel_index"].copy()
        arrays["initial_labels"] = np.asarray(original_labels).copy()
        labels, counts = split(original_labels, recording, features, *a, **kw)
        arrays["split_labels"] = labels.copy()
        return labels, counts

    def trace_merge(peaks, labels, *a, **kw):
        assert np.array_equal(arrays["candidate_times"], peaks["sample_index"])
        arrays["before_internal_merge"] = labels.copy()
        values = merge(peaks, labels, *a, **kw)
        arrays["after_internal_merge"] = values[0].copy()
        return values

    def trace_clusters(rec, *a, **kw):
        peaks, labels, ids = cluster(rec, *a, **kw)
        assert np.array_equal(peaks["sample_index"], arrays["candidate_times"])
        arrays["cluster_labels"] = labels.copy()
        return peaks, labels, ids

    def trace_matching(rec, bank, *a, **kw):
        events, checked = match(rec, bank, *a, **kw)
        arrays["matched_times"] = events["sample_index"].copy()
        arrays["matched_labels"] = bank.unit_ids[events["cluster_index"]].copy()
        ctx["recording"] = rec
        return events, checked

    with ExitStack() as stack:
        for obj, name, fn in ((port, "run_tridesclous2", partial(port.run_tridesclous2, deterministic_sampling=True)),
                              (iso, "split_clusters", trace_split), (iso, "merge_peak_labels_from_templates", trace_merge),
                              (sorter, "cluster_peaks", trace_clusters), (sorter, "match_recording", trace_matching)):
            stack.enter_context(patch.object(obj, name, fn))
        run_worker("full", out / "export", args.manifest, "tdc2")

    for name in ("spike_times.npy", "spike_clusters.npy"):
        if sha256(out / "export" / name) != sha256(args.reference / name):
            raise ValueError("Replay differs from the validated final port: " + name)
    times, labels = [np.load(out / "export" / n) for n in ("spike_times.npy", "spike_clusters.npy")]
    cut = win["n_samples_per_channel"] // 2
    first = times < cut
    order = np.argsort(labels[first], kind="stable")
    ids, starts = np.unique(labels[first][order], return_index=True)
    trains = dict(zip(map(int, ids), np.split(times[first][order], starts[1:])))
    target = paired_accuracy(truth[truth < cut], trains, 30)["matched_unit"]
    times = times[labels == target]
    rec = ctx["recording"]
    assert times.min() >= 30 and times.max() + 75 <= rec.get_num_frames()
    train_times = times[times < cut]
    pilot = train_times[np.linspace(0, len(train_times)-1, min(400, len(train_times)), dtype=int)]
    typical = np.median(extract_windows(rec, pilot, None), axis=0)
    channels = np.argsort(-np.ptp(typical, axis=0), kind="stable")[:12]
    np.savez_compressed(out / "lineage.npz", **arrays)
    np.savez_compressed(out / "waveforms.npz", times=times, channels=channels, waveforms=extract_windows(rec, times, channels))
    save_report(out / "capture.json", dict(dataset=spec["dataset"], job=os.environ["SLURM_JOB_ID"],
                frames=rec.get_num_frames(), cut=cut, target=target, events=len(times),
                input_sha256=win["sha256"], baseline_times_sha256=sha256(args.reference / "spike_times.npy"),
                baseline_labels_sha256=sha256(args.reference / "spike_clusters.npy"), matches_frozen_export=True))


if __name__ == "__main__":
    main()
