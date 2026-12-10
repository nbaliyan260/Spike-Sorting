"""Compare verified full-C46 final outputs and independently score the paired neuron."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_spike_sorting import count_matches, load_integer_array, sha256
from verify_c14_benchmark import independent_best_cluster
from verify_dartsort_export import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("port", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "benchmarks/c46/dataset.json").read_text())
    truth = root / "Data Sets/c46/c46_extracellular_spikes.npy"
    assert sha256(truth) == manifest["metadata_sha256"][truth.name]
    frames = manifest["full_samples_per_channel"]
    gt = load_integer_array(truth, frames)
    assert len(gt) == manifest["windows"]["full"]["ground_truth_count"]
    times = {}
    accuracy = {}
    mapping = None
    for name, folder in [("original", args.original), ("port", args.port)]:
        proof = json.loads((folder / "export_verification.json").read_text())
        verify(folder)
        assert json.loads((folder / "export_verification.json").read_text()) == proof
        times[name], accuracy[name] = [], []
        for index in (1, 2):
            run = folder / f"run-{index}"
            current = json.loads((run / "input_mapping.json").read_text())
            if mapping is None:
                mapping = current
            assert current == mapping
            t = load_integer_array(run / "spike_times.npy", frames)
            labels = load_integer_array(run / "spike_clusters.npy")
            assert np.all(t[1:] >= t[:-1]) and len(t) == len(labels)
            accuracy[name].append(independent_best_cluster(gt, t, labels, 30))
            times[name].append(t)
    comparisons = []
    for i, a in enumerate(times["original"], 1):
        for j, b in enumerate(times["port"], 1):
            matched = count_matches(a, b, 1)
            comparisons.append(dict(original_run=i, port_run=j, matched=matched,
                                    original_spikes=len(a), port_spikes=len(b),
                                    pooled_spike_time_f1=2 * matched / (len(a) + len(b))))
    report = dict(dataset="full C46", original=str(args.original), port=str(args.port),
                  accuracy_tolerance_samples=30, overlap_tolerance_samples=1,
                  overlap_method="One-to-one pooled spike-time F1 ignoring cluster IDs",
                  accuracy=accuracy, comparisons=comparisons)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
