"""Compare saved full outputs of a controlled upstream run and two independently fitted ports."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_lupin_port import agreement
from evaluate_spike_sorting import load_run, sha256
from hpc_c14_ks4_baseline import save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "original", "port", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    baseline = json.loads((args.original / "verified.json").read_text())
    port = json.loads((args.port / "report.json").read_text())
    verified = json.loads((args.port / "verified_hpc.json").read_text())
    window = spec["windows"]["full"]
    assert baseline["window"] == port["window"] == "full"
    assert spec["dataset"] == baseline["dataset"] == port["dataset"] == verified["dataset"]
    assert baseline["input_sha256"] == port["input_sha256"] == window["sha256"]
    assert verified["verified"] and port["status"] == "completed" and baseline["seed"] == port["seed"] == 42
    assert all(sha256(args.original / name) == checksum for name, checksum in baseline["output_sha256"].items())
    reference = load_run(args.original, window["n_samples_per_channel"])
    checks = []
    assert len(port["runs"]) == 2
    for i, run in enumerate(port["runs"], 1):
        folder = args.port / f"run-{i}"
        assert all(sha256(folder / name) == run[name + "_sha256"] for name in ("spike_times.npy", "spike_clusters.npy", "native.npz"))
        output = load_run(folder, window["n_samples_per_channel"])
        times_equal = np.array_equal(reference[0], output[0])
        labels_equal = np.array_equal(reference[1], output[1])
        # Independently fitted sorters can assign different numbers to the same unit.
        with np.load(folder / "native.npz") as native:
            ids_equal = np.array_equal(baseline["unit_ids"], native["unit_ids"])
        checks.append(dict(port_run=i, same_spike_times=times_equal, same_exported_labels=labels_equal,
                           same_unit_ids=ids_equal, **agreement(reference, output)))
    with np.load(args.port / "run-1/native.npz") as first, np.load(args.port / "run-2/native.npz") as second:
        same_units = np.array_equal(first["unit_ids"], second["unit_ids"])
        same_vector = np.array_equal(first["spikes"], second["spikes"])
    save_report(args.output, dict(dataset=spec["dataset"], seed=42, original_job=baseline["job"],
                port_job=port["job"], original_accuracy=baseline["score"], port_runs=verified["runs"],
                exact_between_port_runs=verified["exact_spike_times_and_ids"],
                same_native_unit_ids_between_port_runs=same_units, same_native_vector_between_port_runs=same_vector,
                port_repeatability=verified["repeatability"], original_to_port=checks))


if __name__ == "__main__":
    main()
