"""Verify original and port outputs on one window and score all four cross-version pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from evaluate_spike_sorting import count_matches, load_run, sha256
from verify_c14_benchmark import independent_best_cluster


match_count = njit(count_matches)


def agreement(left, right):
    lt, _, lu = left
    rt, _, ru = right
    matrix = np.empty((len(lu), len(ru)), dtype=np.float32)
    for i, a in enumerate(lu.values()):
        for j, b in enumerate(ru.values()):
            matrix[i, j] = 2 * match_count(a, b, 1) / (len(a) + len(b))
    rows, cols = linear_sum_assignment(1. - matrix)
    assigned = matrix[rows, cols]
    recovery = float(np.count_nonzero(assigned > .95) / ((len(lu) + len(ru)) / 2))
    paired = float(assigned.mean())
    pooled = 2 * match_count(np.sort(lt), np.sort(rt), 1) / (len(lt) + len(rt))
    return dict(pooled_f1=pooled, paired_f1=paired, recovery=recovery,
                repeatability=.4 * recovery + .4 * paired + .2 * pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "port", "manifest", "truth", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    base = json.loads((args.original / "benchmark.json").read_text())
    port = json.loads((args.port / "report.json").read_text())
    verified = json.loads((args.port / "verified_hpc.json").read_text())
    spec = json.loads(args.manifest.read_text())
    assert verified["verified"] and base["status"] == port["status"] == "completed"
    assert base["dataset"] == port["dataset"] == spec["dataset"]
    assert base["window"] == port["window"] == verified["window"]
    window = spec["windows"][port["window"]]
    assert base["raw_sha256"] == port["input_sha256"] == window["sha256"]
    assert sha256(args.truth) == spec["metadata_sha256"][args.truth.name]
    frames = window["n_samples_per_channel"]
    truth = np.load(args.truth, allow_pickle=False).ravel().astype(np.int64)
    truth = np.sort(truth[truth < frames])
    assert len(truth) == window["ground_truth_count"]
    pairs = {}
    result = dict(dataset=spec["dataset"], window=port["window"], timing_tolerance_samples=1,
                  accuracy_tolerance_samples=round(spec["sampling_frequency_hz"] * .001))
    for kind, folder, report in (("original", args.original, base), ("port", args.port, port)):
        outputs, accuracies = [], []
        for index, info in enumerate(report["runs"], 1):
            run = folder / f"run-{index}"
            for name in ("spike_times", "spike_clusters"):
                key = name + ("_sha256" if kind == "original" else ".npy_sha256")
                assert sha256(run / (name + ".npy")) == info[key]
            t, labels, units = load_run(run, frames)
            if kind == "port":
                with np.load(run / "native.npz", allow_pickle=False) as data:
                    v, ids = data["spikes"], data["unit_ids"]
                raw_t, raw_u = v["sample_index"], ids[v["unit_index"]]
                order = np.lexsort((raw_u, raw_t))
                assert np.array_equal(raw_t[order], t) and np.array_equal(raw_u[order], labels)
            score = independent_best_cluster(truth, t, labels, result["accuracy_tolerance_samples"])
            expected = info["accuracy" if kind == "port" else "paired_accuracy"]
            assert all(expected[k] == v for k, v in score.items())
            accuracies.append(score)
            outputs.append((t, labels, units))
        assert len(outputs) == 2
        within = agreement(*outputs)
        assert np.isclose(within["repeatability"], report["repeatability"]["reproducibility_score"], atol=1e-7, rtol=0)
        result[kind] = dict(job=report.get("job") or report["job_id"], accuracy=accuracies, agreement=within)
        pairs[kind] = outputs
    result["original_vs_port"] = [dict(original_run=i, port_run=j, **agreement(a, b))
                                  for i, a in enumerate(pairs["original"], 1)
                                  for j, b in enumerate(pairs["port"], 1)]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["dataset"], result["window"], result["port"]["accuracy"], flush=True)


if __name__ == "__main__":
    main()
