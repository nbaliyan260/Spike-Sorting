"""Score the original full C46 runs and compare their spike times with both port runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_spike_sorting import count_matches, sha256
from verify_c14_benchmark import independent_best_cluster


def read_run(folder, original):
    with np.load(folder / "native.npz", allow_pickle=False) as data:
        v, ids = data["spikes"], data["unit_ids"]
    assert np.all(v["segment_index"] == 0)
    idx = v["unit_index"]
    assert np.all((idx >= 0) & (idx < len(ids)))
    t, u = v["sample_index"], ids[idx]
    if original:
        assert np.array_equal(np.load(folder / "spike_clusters.npy"), idx)
    else:
        order = np.lexsort((u, t))
        t, u = t[order], u[order]
        assert np.array_equal(np.load(folder / "spike_clusters.npy"), u)
    assert np.array_equal(t, np.load(folder / "spike_times.npy"))
    assert np.all(np.diff(t) >= 0)
    return t, u


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "port", "report"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "benchmarks/c46/dataset.json").read_text())
    truth = root / "Data Sets/c46/c46_extracellular_spikes.npy"
    assert sha256(truth) == spec["metadata_sha256"][truth.name]
    gt = np.sort(np.load(truth).reshape(-1).astype(np.int64))
    window = spec["windows"]["full"]
    assert len(gt) == window["ground_truth_count"]
    port_report = json.loads((args.port / "report.json").read_text())
    assert port_report["input_sha256"] == window["sha256"]
    scores, times = {}, {}
    for kind, base in [("original", args.original), ("port", args.port)]:
        scores[kind], times[kind] = [], []
        for run in (1, 2):
            folder = base / f"run-{run}"
            if kind == "original":
                assert json.loads((folder / "run.json").read_text())["raw_sha256"] == window["sha256"]
            else:
                assert sha256(folder / "native.npz") == port_report["runs"][run-1]["native.npz_sha256"]
            t, labels = read_run(folder, kind == "original")
            assert 0 <= t[0] <= t[-1] < window["n_samples_per_channel"]
            score = independent_best_cluster(gt, t, labels, 30)
            if kind == "port":
                assert all(port_report["runs"][run-1]["accuracy"][k] == val for k, val in score.items())
            scores[kind].append(score)
            times[kind].append(t)
    pairs = []
    for i, a in enumerate(times["original"], 1):
        for j, b in enumerate(times["port"], 1):
            common = count_matches(a, b, 1)
            pairs.append(dict(original_run=i, port_run=j, original_spikes=len(a), port_spikes=len(b),
                              matched_spikes=common, pooled_spike_time_f1=2*common/(len(a)+len(b))))
    report = dict(dataset="full C46", sorter="SpyKING CIRCUS 2", original=str(args.original),
                  port=str(args.port), accuracy_tolerance_samples=30, pooled_f1_tolerance_samples=1,
                  accuracy=scores, comparisons=pairs)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
