"""Compare the predeclared ISO-SPLIT change with the frozen port on one recording."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_tdc2_group_trace import ROOT
from compare_sc2_c14_competition import by_window
from evaluate_spike_sorting import load_integer_array, load_run, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from verify_c14_benchmark import independent_best_cluster


def score(folder, truth, frames):
    times, labels, units = load_run(folder, frames)
    score = paired_accuracy(truth, units, 30)
    check = independent_best_cluster(truth, times, labels, 30)
    assert all(check[k] == score[k] for k in check)
    cut = frames // 2
    first = paired_accuracy(truth[truth < cut], {u:t[t < cut] for u,t in units.items()}, 30)
    return dict(full=score, first_half_selected_unit=first["matched_unit"],
                first_half_selected_scores=by_window(units[first["matched_unit"]], truth, cut),
                times_sha256=sha256(folder / "spike_times.npy"), labels_sha256=sha256(folder / "spike_clusters.npy"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dataset", choices=["c14", "c46"])
    args = parser.parse_args()
    ds = args.dataset
    spec = json.loads((ROOT / "benchmarks" / ds / "dataset.json").read_text())
    gtfile = ROOT / "Data Sets" / ds / Path(spec["ground_truth_file"]).name
    assert sha256(gtfile) == spec["metadata_sha256"][gtfile.name]
    frames = spec["full_samples_per_channel"]
    truth = np.sort(load_integer_array(gtfile, frames))
    previous = {"c14":"c14-full-363810", "c46":"c46-full-363811"}[ds]
    baseline = ROOT / "reports/tdc2_port_trace_20261210/runs" / previous / "final-port-1"
    save_report(args.folder / "scores.json", dict(recording=ds, setting="isocut_threshold",
        reference_value=2.0, test_value=1.0, baseline=score(baseline, truth, frames),
        variant=score(args.folder, truth, frames)))
