"""Verify exports and score TDC 2 trial pairs against one another and the known neuron."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run
from hpc_c14_ks4_baseline import save_report
from verify_c14_benchmark import independent_best_cluster


def read_trial(directory, spec, window_name, truth):
    original = (directory / "verified.json").exists()
    evidence = json.loads((directory / ("verified.json" if original else "trace.json")).read_text())
    window = spec["windows"][window_name]
    if (evidence["dataset" if original else "recording"] != spec["dataset"]
            or evidence["input_sha256"] != window["sha256"] or evidence["window"] != window_name):
        raise ValueError(f"Different recording in {directory}")
    output = load_run(directory, window["n_samples_per_channel"])
    times, labels, _ = output
    with np.load(directory / "native.npz") as native:
        vector, ids = native["spikes"], native["unit_ids"]
    raw_times, raw_labels = vector["sample_index"], ids[vector["unit_index"]]
    order = np.lexsort((raw_labels, raw_times))
    assert np.array_equal(raw_times[order], times) and np.array_equal(raw_labels[order], labels)
    expected = evidence["score"] if original else evidence["scores"]["after_merging"]
    score = independent_best_cluster(truth, times, labels, round(spec["sampling_frequency_hz"] * .001))
    assert all(expected[k] == v for k, v in score.items())
    run = evidence if original else json.loads((directory / "run.json").read_text())
    details = dict(directory=str(directory), score=score, units=len(ids), spikes=len(times),
                   seconds=run["seconds" if original else "seconds_sort_and_export"])
    if not original:
        details.update(stage_counts=run["stage_counts"], stage_scores=evidence["scores"])
    return output, vector, ids, evidence.get("stages", {}), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "truth", "left", "right", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--window", required=True, choices=["first30s", "full"])
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    window = spec["windows"][args.window]
    truth = np.sort(np.load(args.truth).ravel().astype(np.int64))
    truth = truth[truth < window["n_samples_per_channel"]]
    assert len(truth) == window["ground_truth_count"]
    a, b = [read_trial(p, spec, args.window, truth) for p in (args.left, args.right)]
    stages = {k: v == b[3][k] for k, v in a[3].items() if k in b[3]}
    same = dict(times=np.array_equal(a[0][0], b[0][0]), labels=np.array_equal(a[0][1], b[0][1]),
                native_vector=np.array_equal(a[1], b[1]), unit_ids=np.array_equal(a[2], b[2]))
    result = dict(dataset=spec["dataset"], window=args.window, left=a[4], right=b[4],
                  stage_equal=stages, first_difference=next((k for k,v in stages.items() if not v), None),
                  identical=same, agreement=agreement(a[0], b[0]))
    save_report(args.output, result)


if __name__ == "__main__":
    main()
