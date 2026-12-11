"""Score fixed input fits before/after the TorchBCI consensus step, using native outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from dartsort.util.data_util import DARTsortSorting
from torchbci.dartsort.consensus import refine_pair
from score_dartsort_port_checkpoints import best_group


def load_native(path):
    return DARTsortSorting.load(path, load_persistent_feature_names=[])


def score_one(primary, guide, truth, output=None):
    start = time.perf_counter()
    result = refine_pair(primary, guide)
    elapsed = time.perf_counter() - start
    assert np.array_equal(primary.labels, result.labels_before_consensus)
    assert np.array_equal(primary.labels >= 0, result.labels >= 0)
    assert np.array_equal(primary.times_samples, result.times_samples)
    assert np.array_equal(primary.channels, result.channels)
    if output is not None:
        result.save(output)
        saved = load_native(output)
        for name in ("times_samples", "channels", "labels", "labels_before_consensus"):
            assert np.array_equal(getattr(saved, name), getattr(result, name))
        sorting = saved.to_numpy_sorting(drop_doubles=False)
        vector = sorting.to_spike_vector()
        expected = np.flatnonzero(result.labels >= 0)
        observed = np.lexsort((sorting.unit_ids[vector["unit_index"]], vector["sample_index"]))
        expected = expected[np.lexsort((result.labels[expected], result.times_samples[expected]))]
        assert np.array_equal(vector["sample_index"][observed], result.times_samples[expected])
        assert np.array_equal(sorting.unit_ids[vector["unit_index"]][observed], result.labels[expected])
    return dict(before=best_group(truth, primary.times_samples, primary.labels),
                after=best_group(truth, result.times_samples, result.labels),
                changed=int(np.count_nonzero(result.labels != primary.labels)),
                assigned=int(np.count_nonzero(result.labels >= 0)),
                labels_sha256=hashlib.sha256(np.ascontiguousarray(result.labels)).hexdigest(),
                seconds_for_consensus=elapsed, verified_native_export=output is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="HPC project with benchmarks and ground truth")
    parser.add_argument("mode", choices=("port", "original30", "pair"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", choices=("c14", "c46"), default="c14")
    parser.add_argument("--window", choices=("first30s", "full"), default="full")
    parser.add_argument("--c46-root", type=Path, help="Separate C46 dataset installation, if needed")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.mode == "port":
        cases = [(ds, window, args.source / f"{ds}_{window}_{job}_0", "run-1", "run-2")
                 for ds, window, job in (("c14", "full", 326893), ("c46", "full", 326894),
                                         ("c14", "first30s", 326889), ("c46", "first30s", 326890))]
    elif args.mode == "pair":
        cases = [(args.dataset, args.window, args.source, "run-1", "run-2")]
    else:
        cases = [("c14", "full", args.source, f"run-{i:02d}", f"run-{i+1:02d}") for i in range(1,31,2)]
    for ds, window, parent, first, second in cases:
        root = args.c46_root if ds == "c46" and args.c46_root else args.root
        spec = json.loads((root / "benchmarks" / ds / "dataset.json").read_text())
        truth_path = root / spec["ground_truth_file"]
        assert hashlib.sha256(truth_path.read_bytes()).hexdigest() == spec["metadata_sha256"][truth_path.name]
        gt = np.sort(np.load(truth_path).ravel().astype(np.int64))
        gt = gt[gt < spec["windows"][window]["n_samples_per_channel"]]
        assert len(gt) == spec["windows"][window]["ground_truth_count"]
        files = [parent / run / "sorter" / "dartsort_sorting.npz" for run in (first, second)]
        fits = [load_native(f) for f in files]
        prefix = f"{ds}_{window}_{first}_{second}"
        scores = []
        for i in range(2):
            export = args.output / f"{prefix}_primary{i+1}.npz" if args.mode != "original30" else None
            scores.append(score_one(fits[i], fits[1-i], gt, export))
        if args.mode == "original30":
            reference = [json.loads((parent / r / "trial.json").read_text())["row"] for r in (first, second)]
            for actual, ref in zip(scores, reference):
                assert all(actual["before"][k] == ref[k] for k in ("matched", "extra", "missed"))
        elif (parent / "benchmark.json").exists():
            expected = json.loads((parent / "benchmark.json").read_text())["accuracy"]
            for actual, ref in zip(scores, expected):
                assert all(actual["before"][k] == ref[r] for k, r in
                           (("matched","tp"), ("extra","fp"), ("missed","fn")))
        report = dict(dataset=ds, window=window, mode=args.mode, fits=[str(f) for f in files], scores=scores)
        (args.output / f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(prefix, [(round(100*r["before"]["accuracy"], 2), round(100*r["after"]["accuracy"], 2))
                       for r in scores], flush=True)


if __name__ == "__main__":
    main()
