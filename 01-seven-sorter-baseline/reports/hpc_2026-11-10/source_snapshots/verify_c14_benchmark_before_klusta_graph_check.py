#!/usr/bin/env python3
"""Independently verify saved C14 paired-neuron scores using sparse matching."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def independent_best_cluster(gt, times, labels, tolerance):
    best = {"matched_unit": None, "tp": 0, "fp": 0, "fn": len(gt), "accuracy": 0.0}
    for unit in np.unique(labels):
        spikes = np.sort(times[labels == unit])
        low = np.searchsorted(spikes, gt - tolerance, side="left")
        high = np.searchsorted(spikes, gt + tolerance, side="right")
        eligible = np.flatnonzero(high > low)
        rows = np.repeat(eligible, (high - low)[eligible])
        columns = (np.concatenate([np.arange(low[i], high[i]) for i in eligible])
                   if len(eligible) else np.empty(0, dtype=int))
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)),
                           shape=(len(gt), len(spikes)))
        matched = maximum_bipartite_matching(graph, perm_type="column")
        tp = int(np.sum(matched >= 0))
        accuracy = tp / (len(gt) + len(spikes) - tp)
        if accuracy > best["accuracy"]:
            best = {"matched_unit": int(unit), "tp": tp, "fp": len(spikes) - tp,
                    "fn": len(gt) - tp, "accuracy": accuracy}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-in-progress", action="store_true",
                        help="Verify only finished runs in an explicitly unfinished benchmark")
    args = parser.parse_args()
    report_path = args.benchmark.resolve()
    report = json.loads(report_path.read_text())
    if report["status"] != "completed" and not args.allow_in_progress:
        raise ValueError("Benchmark is unfinished")
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    window_name = report.get("window")
    if window_name is None:
        dataset = report.get("dataset", "")
        if not dataset.startswith("c14-"):
            raise ValueError("This verifier is only for C14")
        window_name = dataset.removeprefix("c14-")
    window = spec["windows"][window_name]
    # HPC keeps inputs at the manifest path; the local review copy is in Data Sets.
    gt_path = ROOT / spec["ground_truth_file"]
    if not gt_path.is_file():
        gt_path = ROOT / "Data Sets/c14" / Path(spec["ground_truth_file"]).name
    if digest(gt_path) != spec["metadata_sha256"][gt_path.name]:
        raise ValueError("Ground truth checksum changed")
    gt = np.load(gt_path, allow_pickle=False).reshape(-1).astype(np.int64)
    gt = gt[gt < window["n_samples_per_channel"]]
    if len(gt) != window["ground_truth_count"]:
        raise ValueError("Unexpected reference event count")
    tolerance = round(spec["sampling_frequency_hz"] * 0.001)
    checked, arrays = [], []
    runs = report.get("runs", [report])
    for i, item in enumerate(runs, 1):
        expected = item.get("paired_accuracy", item.get("accuracy"))
        if expected is None:
            if args.allow_in_progress:
                continue
            raise ValueError("Run has no completed accuracy score")
        if "result_dir" in item:
            folder = report_path.parent.parent / Path(item["result_dir"]).name
            child = json.loads((folder / "benchmark.json").read_text())
        elif "runs" in report:
            folder, child = report_path.parent / f"run-{i}", report
        else:
            folder, child = report_path.parent, report
        raw_hash = item.get("raw_sha256", child.get("raw_sha256"))
        if raw_hash != window["sha256"]:
            raise ValueError("Run did not use the pinned raw recording")
        if child.get("accuracy_tolerance_samples") != tolerance:
            raise ValueError("Run used a different scoring tolerance")
        times = np.load(folder / "spike_times.npy", allow_pickle=False).reshape(-1)
        labels = np.load(folder / "spike_clusters.npy", allow_pickle=False).reshape(-1)
        if (times.dtype.kind not in "iu" or labels.dtype.kind not in "iu" or len(times) != len(labels)
                or not len(times) or np.any(times < 0) or np.any(times >= window["n_samples_per_channel"])):
            raise ValueError("Invalid spike sample or label arrays")
        for name, key in (("spike_times.npy", "spike_times_sha256"),
                          ("spike_clusters.npy", "spike_clusters_sha256")):
            if key in item and digest(folder / name) != item[key]:
                raise ValueError(f"Artifact checksum mismatch: {folder / name}")
        best = independent_best_cluster(gt, times, labels, tolerance)
        for key in ("tp", "fp", "fn", "accuracy"):
            if best[key] != expected[key]:
                raise ValueError(f"Independent matching disagrees on {key}")
        checked.append({"run": i, "result_dir": str(folder), "independent_score": best,
                        "sorted_spikes": len(times), "sorted_units": len(np.unique(labels)),
                        "sample_range": [int(times.min()), int(times.max())],
                        "spikes_per_time_decile": np.histogram(
                            times, bins=np.linspace(0, window["n_samples_per_channel"], 11))[0].tolist()})
        arrays.append((times, labels))
    if not checked:
        raise ValueError("No finished runs to verify")
    result = {"all_checked_runs_passed": True, "benchmark_status": report["status"],
              "benchmark_file": str(report_path), "benchmark_sha256": digest(report_path),
              "verifier_sha256": digest(__file__), "dataset": "C14", "window": window_name,
              "raw_sha256": window["sha256"], "ground_truth_spikes": len(gt),
              "accuracy_tolerance_samples": tolerance,
              "method": "Sparse maximum bipartite event matching for every recovered cluster; independent of the benchmark's two-pointer implementation",
              "runs": checked}
    if len(arrays) == 2:
        result["exact_spike_times"] = bool(np.array_equal(arrays[0][0], arrays[1][0]))
        result["exact_labels"] = bool(np.array_equal(arrays[0][1], arrays[1][1]))
        if result["exact_spike_times"] and result["exact_labels"]:
            if report.get("repeatability", {}).get("reproducibility_score") != 1.0:
                raise ValueError("Identical nonempty outputs must have repeatability 1.0")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"verified": str(args.output), "scores": [r["independent_score"]["accuracy"] for r in checked]}, indent=2))


if __name__ == "__main__":
    main()
