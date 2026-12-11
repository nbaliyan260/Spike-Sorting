"""Compare both native NPZ files to the public spike arrays and independently verify the scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluate_spike_sorting import sha256, load_integer_array, load_run, repeatability
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from verify_dartsort_export import verify as verify_export
from verify_c14_benchmark import independent_best_cluster
from verify_c14_variant_repeatability import verify as verify_repeatability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("truth", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    if sha256(args.truth) != spec["metadata_sha256"][args.truth.name]:
        raise ValueError("Wrong ground truth")
    runs = [json.loads((args.pair / f"run-{i}/run.json").read_text()) for i in (1, 2)]
    first, second = runs
    assert first["source"] == second["source"] and first["dataset"] == second["dataset"] == spec["dataset"]
    assert first["window"] == second["window"] and first["job"] == second["job"]
    window = spec["windows"][first["window"]]
    assert first["raw_sha256"] == second["raw_sha256"] == window["sha256"]
    verify_export(args.pair)
    gt = load_integer_array(args.truth, spec["full_samples_per_channel"])
    gt = gt[gt < window["n_samples_per_channel"]]
    assert len(gt) == window["ground_truth_count"]
    tol = round(spec["sampling_frequency_hz"] * .001)
    outputs, scores = [], []
    for i in (1, 2):
        folder = args.pair / f"run-{i}"
        times, labels, units = load_run(folder, window["n_samples_per_channel"])
        primary = paired_accuracy(gt, units, tol)
        independent = independent_best_cluster(gt, times, labels, tol)
        assert all(primary[k] == v for k, v in independent.items())
        scores.append(independent)
        outputs.append(units)
    agreement = repeatability(*outputs, tolerance=1, threshold=.95)
    report = dict(algorithm="TorchBCI DARTsort", dataset=spec["dataset"], window=first["window"],
                  source=first["source"], job=first["job"], status="completed", runs=runs,
                  accuracy=scores, repeatability=agreement)
    save_report(args.pair / "benchmark.json", report)
    verify_repeatability(args.pair, args.pair / "repeatability_proof.json")
    print(json.dumps(dict(dataset=spec["dataset"], window=first["window"], accuracy=scores,
                          repeatability=agreement["reproducibility_score"])), flush=True)


if __name__ == "__main__":
    main()
