"""Score two full-C14 ensemble outputs against the existing project protocol."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from recover import Sorting, agreement

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_spike_sorting import count_matches, sha256
from verify_c14_benchmark import independent_best_cluster


def repeatability(a, b):
    _, f1 = agreement(a, b, 1)
    f1 = f1.astype(np.float32)
    rows, cols = linear_sum_assignment(1.0 - f1)
    assigned = f1[rows, cols]
    units = float(np.sum(assigned > 0.95) / ((len(a.ids) + len(b.ids)) / 2))
    mean_f1 = float(np.mean(assigned))
    spikes = 2 * count_matches(a.times, b.times, 1) / (len(a.times) + len(b.times))
    return {"R_units": units, "R_F1": mean_f1, "R_spikes": spikes,
            "weighted": 0.4 * units + 0.4 * mean_f1 + 0.2 * spikes}


def score(pair):
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    gt_path = ROOT / "Data Sets/c14" / Path(spec["ground_truth_file"]).name
    if sha256(gt_path) != spec["metadata_sha256"][gt_path.name]:
        raise ValueError("C14 reference checksum mismatch")
    reference = np.sort(np.load(gt_path).astype(np.int64))
    dirs = [pair / f"run-{i}" for i in (1, 2)]
    outputs = [Sorting.read(d) for d in dirs]
    results = []
    anchors = []
    for folder, sorting in zip(dirs, outputs):
        if sorting.times[-1] >= spec["full_samples_per_channel"]:
            raise ValueError("Spike beyond end of recording")
        metadata = json.loads((folder/"recovery.json").read_text())
        anchor_path = ROOT / metadata["inputs"][0]
        anchor = Sorting.read(anchor_path)
        anchors.append(anchor)
        def best(s):
            row = independent_best_cluster(reference, s.times, s.ids[s.labels], 30)
            train = s.trains[np.searchsorted(s.ids, row["matched_unit"])]
            assert row["tp"] == count_matches(reference, train, 30)
            return row
        results.append(dict(ensemble=best(sorting), anchor=best(anchor),
                            spike_times_sha256=sha256(folder/"spike_times.npy"),
                            spike_clusters_sha256=sha256(folder/"spike_clusters.npy")))
    document = dict(dataset="full C14", ground_truth_spikes=len(reference), scoring_window_samples=30,
                    runs=results, repeatability=repeatability(*outputs),
                    anchor_repeatability=repeatability(*anchors), method_sha256=sha256(HERE/"recover.py"))
    (pair/"scores.json").write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    score(parser.parse_args().pair)
