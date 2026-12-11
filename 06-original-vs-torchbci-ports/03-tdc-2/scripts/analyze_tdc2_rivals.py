"""Verify the frozen TDC 2 rival rule, its effect on accuracy, and exact repeatability."""
import json
from pathlib import Path

import numpy as np

from compare_sc2_c14_competition import by_window, matched_indices
from evaluate_spike_sorting import load_integer_array, sha256
from hpc_c14_ks4_baseline import save_report
from verify_c14_benchmark import independent_best_cluster


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/tdc2_rival_shapes_20261210"


def analyze(run, truth, cut, seeds):
    folder = OUT / f"run-{run}"
    baseline = ROOT / "reports/tdc2_port_trace_20261210/runs/c14-full-363810" / f"final-port-{run}"
    meta = json.loads((folder / "complete.json").read_text())
    assert sha256(folder / "fits.npz") == meta["fits_sha256"]
    for name in ("spike_times.npy", "spike_clusters.npy"):
        assert sha256(baseline / name) == meta["baseline"][name]
        assert sha256(folder / name) == meta["refined"][name]
    times, labels = [np.load(baseline / n) for n in ("spike_times.npy", "spike_clusters.npy")]
    updated, groups = [np.load(folder / n) for n in ("spike_times.npy", "spike_clusters.npy")]
    target = meta["target"]
    group_idx = np.flatnonzero(labels == target)
    train = times[group_idx]
    unsupported = np.searchsorted(seeds, train+30, side="right") == np.searchsorted(seeds, train-30)
    genuine = np.zeros(len(train), dtype=bool)
    genuine[matched_indices(train, truth, 30)[0]] = True
    genuine = genuine[unsupported]
    assert len(genuine) == 2769 and np.sum(~genuine) == 1314
    with np.load(folder / "fits.npz") as fit:
        assert np.array_equal(fit["times"], train[unsupported])
        own, rival, winners = fit["target_gain"], fit["rival_gain"], fit["best_rival"]
        strictly_better = rival > own
        positive_better = strictly_better & (rival > 0)
        strong = (rival > 0) & (rival > 1.2 * np.maximum(own, 0))
        assert np.array_equal(strong, fit["flag"]) and np.all(np.isfinite(fit["gains"]))
        cases = dict(all=np.ones_like(strong), any_lower_error=strictly_better,
                     positive_lower_error=positive_better, strong_rival=strong)
        counts = {key:dict(extra=int((mask & ~genuine).sum()), known=int((mask & genuine).sum()))
                  for key, mask in cases.items()}
        rival_counts = []
        for u in np.unique(winners[positive_better]):
            pick = winners == u
            rival_counts.append(dict(unit=int(u), extra_better=int((positive_better & pick & ~genuine).sum()),
                known_better=int((positive_better & pick & genuine).sum()),
                extra_strong=int((strong & pick & ~genuine).sum()), known_strong=int((strong & pick & genuine).sum())))
        rival_counts.sort(key=lambda r:(-r["extra_better"],r["unit"]))
        nearest_count = len(fit["units"]) - 1
    simple_keep = np.ones(len(train), dtype=bool)
    simple_keep[np.flatnonzero(unsupported)[positive_better]] = False
    simple_scores = by_window(train[simple_keep], truth, cut)
    simple_all = np.ones(len(times), dtype=bool)
    simple_all[group_idx[~simple_keep]] = False
    for name, array in [("spike_times.npy",times),("spike_clusters.npy",labels)]:
        np.save(folder / ("any_positive_"+name), array[simple_all])
    simple_verified = independent_best_cluster(truth, times[simple_all], labels[simple_all], 30)
    assert simple_verified["matched_unit"] == target and simple_verified["accuracy"] == simple_scores["full"]["accuracy"]
    keep = np.ones(len(times), dtype=bool)
    keep[group_idx[unsupported][strong]] = False
    assert np.array_equal(updated, times[keep]) and np.array_equal(groups, labels[keep])
    scores = by_window(updated[groups == target], truth, cut)
    verified = independent_best_cluster(truth, updated, groups, 30)
    assert verified["matched_unit"] == target and all(verified[k] == scores["full"][k] for k in ("accuracy","tp","fp","fn"))
    return dict(job=meta["job"], baseline=by_window(train,truth,cut), refined=scores, independent_score=verified,
                eligible=counts, competitors=nearest_count, competing_units=rival_counts,
                any_positive_rival_sensitivity=simple_scores,
                remaining_events=len(updated), remaining_groups=len(np.unique(groups)), hashes=meta["refined"])


def main():
    source = ROOT / "reports/tdc2_group_accuracy_20261210/runs/c14-363989"
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    gt = ROOT / "Data Sets/c14/c14_extracellular_spikes.npy"
    assert sha256(gt) == spec["metadata_sha256"][gt.name]
    truth = np.sort(load_integer_array(gt, spec["full_samples_per_channel"]))
    cut = spec["full_samples_per_channel"] // 2
    with np.load(source / "lineage.npz") as data:
        seeds = np.sort(data["candidate_times"][data["cluster_labels"] == 802])
    runs = [analyze(i,truth,cut,seeds) for i in (1,2)]
    pair = {}
    for name in ("spike_times.npy","spike_clusters.npy"):
        a,b = [np.load(OUT / f"run-{i}" / name) for i in (1,2)]
        pair[name] = bool(np.array_equal(a,b) and runs[0]["hashes"][name] == runs[1]["hashes"][name])
    with np.load(OUT / "run-1/fits.npz") as a, np.load(OUT / "run-2/fits.npz") as b:
        identical = {k:bool(np.array_equal(a[k],b[k])) for k in a.files}
    save_report(OUT / "summary.json",dict(runs=runs,exact_repeat=pair,any_positive_rival_exact_repeat={n:sha256(OUT / "run-1" / ("any_positive_"+n)) == sha256(OUT / "run-2" / ("any_positive_"+n)) for n in pair},repeat_fit_arrays=identical))


if __name__ == "__main__":
    main()
