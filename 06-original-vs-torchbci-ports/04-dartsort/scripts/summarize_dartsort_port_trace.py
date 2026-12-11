"""Summarize fresh port fits against the original two scores and compare replay checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def same_file(left, right):
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()
    return digest(left) == digest(right)


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return {"index": i, "stage_a": a["stage"], "stage_b": b["stage"],
                    "different_fields": sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}
    if len(left) != len(right):
        return {"index": min(len(left), len(right)), "different_lengths": [len(left), len(right)]}
    return None


def summarize_fits(pair, baseline):
    benchmark = read(pair / "benchmark.json")
    original = read(baseline / "benchmark.json")
    assert benchmark["runs"][0]["raw_sha256"] == original["runs"][0]["raw_sha256"]
    assert benchmark["source"] == original["source"]
    assert read(pair / "repeatability_proof.json")["verified"]
    a, b = pair / "run-1", pair / "run-2"
    scores = [100 * row["accuracy"] for row in benchmark["accuracy"]]
    old = [100 * row["accuracy"] for row in original["accuracy"]]
    return dict(job=benchmark["job"], scores=benchmark["accuracy"], old_accuracy_percent=old,
                mean_difference_percentage_points=float(np.mean(scores) - np.mean(old)),
                seconds=[r["seconds"] for r in benchmark["runs"]],
                repeatability=benchmark["repeatability"]["reproducibility_score"],
                exact_exported_times=same_file(a/"spike_times.npy", b/"spike_times.npy"),
                exact_exported_labels=same_file(a/"spike_clusters.npy", b/"spike_clusters.npy"),
                exact_unit_id_mapping=read(a/"unit_id_mapping.json") == read(b/"unit_id_mapping.json"),
                first_different_stage=first_difference(read(pair/"run-1-trace/stages.json"),
                                                       read(pair/"run-2-trace/stages.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("fits", "replay"))
    parser.add_argument("pair", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.kind == "fits":
        result = summarize_fits(args.pair, args.baseline)
    else:
        a, b = args.pair/"run-1", args.pair/"run-2"
        result = {name: first_difference(read(a/name), read(b/name))
                  for name in ("numerics.json", "stages.json")}
        l, r = np.load(a/"cleaned_labels.npy"), np.load(b/"cleaned_labels.npy")
        result["identical_initial_clustering_labels"] = np.array_equal(l, r)
    print(json.dumps(result, indent=2))
