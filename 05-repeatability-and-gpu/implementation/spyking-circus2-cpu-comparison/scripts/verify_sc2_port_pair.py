"""Recheck port scores from the two native spike vectors and pinned ground truth."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_spike_sorting import repeatability, sha256
from verify_c14_benchmark import independent_best_cluster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--previous-pilot", type=Path)
    args = parser.parse_args()
    source = json.loads((args.pair / "report.json").read_text())
    spec = json.loads(args.dataset.read_text())
    assert source.get("dataset", "C14") == spec["dataset"]
    window = spec["windows"][source["window"]]
    assert source["status"] == "completed" and len(source["runs"]) == 2
    assert source["input_sha256"] == window["sha256"]
    assert sha256(args.ground_truth) == spec["metadata_sha256"][args.ground_truth.name]
    gt = np.load(args.ground_truth, allow_pickle=False).reshape(-1).astype(np.int64)
    gt = np.sort(gt[gt < window["n_samples_per_channel"]])
    assert len(gt) == window["ground_truth_count"]
    units, native_arrays, records = [], [], []
    for i, run in enumerate(source["runs"], 1):
        folder = args.pair / f"run-{i}"
        for name in ("native.npz", "spike_times.npy", "spike_clusters.npy"):
            assert sha256(folder / name) == run[name + "_sha256"]
        with np.load(folder / "native.npz") as data:
            v, ids = data["spikes"], data["unit_ids"]
        assert np.all(v["segment_index"] == 0) and len(ids) == len(np.unique(ids))
        assert np.all((v["unit_index"] >= 0) & (v["unit_index"] < len(ids)))
        t, u = v["sample_index"], ids[v["unit_index"]]
        order = np.lexsort((u, t))
        t, u = t[order], u[order]
        assert len(t) and t[0] >= 0 and t[-1] < window["n_samples_per_channel"]
        assert np.array_equal(t, np.load(folder / "spike_times.npy"))
        assert np.array_equal(u, np.load(folder / "spike_clusters.npy"))
        score = independent_best_cluster(gt, t, u, round(spec["sampling_frequency_hz"]*.001))
        assert all(run["accuracy"][k] == value for k, value in score.items())
        item = dict(run=i, units=len(ids), spikes=len(t), score=score)
        if args.previous_pilot:
            with np.load(args.previous_pilot) as prior:
                item["exactly_matches_stage_pilot"] = all(np.array_equal(x, prior[k]) for x, k in
                                                          ((t, "samples"), (u, "labels"), (ids, "unit_ids")))
        records.append(item)
        units.append({int(k):t[u == k] for k in np.unique(u)})
        native_arrays.append((t, u))
    identical = all(np.array_equal(a, b) for a, b in zip(*native_arrays))
    agreement = 1.0 if identical else repeatability(*units, tolerance=1, threshold=.95)["reproducibility_score"]
    assert identical == source["exact_spike_times_and_ids"]
    assert np.isclose(agreement, source["repeatability"]["reproducibility_score"], atol=1e-7, rtol=0)
    result = dict(dataset=spec["dataset"], job=source["job"], window=source["window"], verified=True, runs=records,
                  exact_spike_times_and_ids=identical, repeatability=agreement, accuracy_tolerance_samples=round(spec["sampling_frequency_hz"]*.001),
                  repeatability_tolerance_samples=1)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
