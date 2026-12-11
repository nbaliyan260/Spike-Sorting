"""Rescore three retained full-C14 port checkpoints against the same known neuron."""
import argparse
import json
from pathlib import Path

import h5py
from numba import njit
import numpy as np

from evaluate_spike_sorting import count_matches

count = njit(count_matches)


def best_group(truth, times, labels):
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
    scores = []
    for rows in groups:
        unit = int(labels[rows[0]])
        if unit < 0:
            continue
        matches = int(count(truth, np.sort(times[rows]), 30))
        extra = len(rows) - matches
        missed = len(truth) - matches
        scores.append(dict(native_group=unit, matched=matches, extra=extra, missed=missed,
                           accuracy=matches / (len(truth) + extra)))
    return max(scores, key=lambda score: score["accuracy"])


def compare(pair, truth):
    benchmark = json.loads((pair / "benchmark.json").read_text())
    assert len(truth) == 5428
    report = {}
    for run in (1, 2):
        directory = pair / f"run-{run}" / "sorter"
        with h5py.File(directory / "matching1.h5") as h, np.load(directory / "matching1_models/template_data.npz") as tm, np.load(directory / "dartsort_sorting.npz") as final:
            times = h["times_samples"][:]
            templates = tm["unit_ids"][h["template_inds"][:]]
            classifier = h["labels"][:]
            valid = classifier >= 0
            assert np.array_equal(classifier[valid], h["gmm_candidates"][:, 0][valid])
            result = dict(templates=len(tm["unit_ids"]), template_match=best_group(truth, times, templates),
                          classifier=best_group(truth, times, classifier),
                          final=best_group(truth, final["times_samples"], final["labels"]))
            published = benchmark["accuracy"][run - 1]
            for key, refkey in (("matched", "tp"), ("extra", "fp"), ("missed", "fn")):
                assert result["final"][key] == published[refkey]
            assert np.array_equal(h["channels"][:], final["channels"])
            selected = final["labels"] == result["final"]["native_group"]
            origins, sizes = np.unique(classifier[selected], return_counts=True)
            result["final_group_classifier_membership"] = sorted(
                (dict(classifier_group=int(group), spikes=int(size))
                 for group, size in zip(origins, sizes)), key=lambda row: -row["spikes"]
            )
            result["final_group_spikes_with_shifted_time"] = int(
                np.count_nonzero(times[selected] != final["times_samples"][selected])
            )
            report[run] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("truth", type=Path)
    args = parser.parse_args()
    gt = np.sort(np.load(args.truth).ravel().astype(np.int64))
    print(json.dumps(compare(args.pair, gt), indent=2))
