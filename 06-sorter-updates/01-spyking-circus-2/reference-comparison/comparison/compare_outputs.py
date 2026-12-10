"""Recompute the CPU comparison from the ten archived full-recording runs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REVIEW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVIEW / "scripts"))

from compare_lupin_port import agreement
from compare_sc2_c46_outputs import read_run
from evaluate_spike_sorting import load_run, sha256
from verify_c14_benchmark import independent_best_cluster


ARCHIVES = {
    "c14": {
        "original": "c14_full_spykingcircus2_292575",
        "port": "c14_full_sc2_port_325127",
        "controlled_original": "c14_full_spykingcircus2_seeded_parallel_293029",
    },
    "c46": {
        "original": "c46_full_spykingcircus2_original_330391",
        "port": "c46_full_sc2_port_326146",
    },
}


def read_json(path):
    return json.loads(path.read_text())


def check(condition, description):
    if not condition:
        raise ValueError(description)


def check_hash(path, expected):
    check(sha256(path) == expected, f"Checksum mismatch for {path}")


def recording_comparison(workspace, dataset):
    spec = read_json(REVIEW / "benchmarks" / dataset / "dataset.json")
    window = spec["windows"]["full"]
    truth_path = workspace / "Data Sets" / dataset / f"{dataset}_extracellular_spikes.npy"
    check_hash(truth_path, spec["metadata_sha256"][truth_path.name])
    gt = np.sort(np.load(truth_path, allow_pickle=False).reshape(-1))
    check(len(gt) == window["ground_truth_count"], "Ground truth count mismatch")
    conditions, outputs = {}, {}
    for kind, job in ARCHIVES[dataset].items():
        base = workspace / "results" / job
        port = kind == "port"
        report = None
        if port:
            report = read_json(base / "report.json")
            check_hash(REVIEW / "drivers" / dataset / "hpc_sc2_port_pair.py", report["runner_sha256"])
            for filename, digest in report["source_sha256"].items():
                check_hash(REVIEW / "port/torchbci/spykingcircus2" / filename, digest)
            raw_hash = report["input_sha256"]
        elif dataset == "c14":
            report = read_json(base / "benchmark.json")
            driver = "hpc_spykingcircus2_c14.py" if kind == "original" else "hpc_spykingcircus2_seeded_parallel_c14.py"
            check_hash(REVIEW / "scripts" / driver, report["runner_sha256"])
            raw_hash = report["raw_sha256"]
        if report:
            check(report["status"] == "completed" and raw_hash == window["sha256"], f"Invalid report for {job}")
            check_hash(REVIEW / "scripts/evaluate_spike_sorting.py", report["evaluator_sha256"])

        runs, pair = [], []
        for index in (1, 2):
            folder = base / f"run-{index}"
            info = report["runs"][index - 1] if report else read_json(folder / "run.json")
            if report:
                for name in ("spike_times", "spike_clusters"):
                    key = name + (".npy_sha256" if port else "_sha256")
                    check_hash(folder / (name + ".npy"), info[key])
            else:
                check(info["raw_sha256"] == window["sha256"], f"Wrong recording at {folder}")
            if port:
                check_hash(folder / "native.npz", info["native.npz_sha256"])
            t, labels, units = load_run(folder, window["n_samples_per_channel"])
            if dataset == "c46" or port:
                # Validate the exports against the native spike table and resolve native unit IDs.
                t, labels = read_run(folder, original=not port)
                units = {int(k): np.sort(t[labels == k]) for k in np.unique(labels)}
            score = independent_best_cluster(gt, t, labels, round(spec["sampling_frequency_hz"] * .001))
            if report:
                expected = info["accuracy" if port else "paired_accuracy"]
                check(all(expected[k] == value for k, value in score.items()), f"Accuracy mismatch at {folder}")
            pair.append((t, labels, units))
            runs.append(dict(run=index, spikes=len(t), units=len(units), **score))
        outputs[kind] = pair
        within = agreement(*pair)
        if report:
            check(np.isclose(within["repeatability"], report["repeatability"]["reproducibility_score"],
                             atol=1e-7, rtol=0), f"Repeatability mismatch for {job}")
        conditions[kind] = dict(archive=job, runs=runs, within_version=within,
                                exact_times_and_labels=all(np.array_equal(x, y) for x, y in zip(pair[0][:2], pair[1][:2])))

    for kind in ARCHIVES[dataset]:
        if kind == "port":
            continue
        cross = []
        for i, original in enumerate(outputs[kind], 1):
            for j, port_run in enumerate(outputs["port"], 1):
                cross.append(dict(original_run=i, port_run=j, **agreement(original, port_run)))
        conditions[kind]["against_port"] = cross
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Lab archive with results/ and Data Sets/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {d: recording_comparison(args.workspace, d) for d in ARCHIVES}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
