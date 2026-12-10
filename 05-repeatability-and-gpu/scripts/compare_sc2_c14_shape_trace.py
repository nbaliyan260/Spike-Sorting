"""Combine the two C14 shape traces and independently verify scores for group 157."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_spike_sorting import count_matches, load_integer_array, sha256
from hpc_c14_ks4_baseline import save_report


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "reports/sc2_c14_matching_inputs_358264"
PATHS = ("reference", "port")
SELECTIONS = ("reference", "port", "stable")


def read(path):
    return json.loads(path.read_text())


def distance(reference, other):
    x, y = reference.astype(np.float64), other.astype(np.float64)
    difference = x - y
    return dict(relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(x)),
                max_abs=float(np.abs(difference).max()), identical=bool(np.array_equal(reference, other)))


def compare(study):
    fits, raw, clusters, jobs = {}, {}, {}, {}
    for path in PATHS:
        folder = study / path
        meta = read(folder / "trace.json")
        jobs[path] = read(folder / "complete.json")["job"]
        assert jobs[path] == meta["job"] and meta["native_relative_error"] < 1e-5
        assert sha256(folder / "group_waveforms.npy") == meta["waveforms_sha256"]
        raw[path] = np.load(folder / "group_waveforms.npy", mmap_mode="r")
        with np.load(PRIOR / path / "clusters.npz") as c:
            clusters[path] = c["times"] * 374 + c["channels"]
        for selection in SELECTIONS:
            with np.load(folder / f"{selection}_fit.npz") as f:
                fits[path, selection] = dict(f)

    a, b = (fits[path,path] for path in PATHS)
    assert np.array_equal(a["group_times"], b["group_times"]) and len(a["group_times"]) == 9834
    assert np.array_equal(a["local_channels"], b["local_channels"])
    assert a["final_mask"].sum() == 9 and np.array_equal(a["final_mask"],b["final_mask"])
    mask = a["final_mask"]
    for (path, selection), fit in fits.items():
        assert np.array_equal(fit["group_times"],a["group_times"]) and np.array_equal(fit["final_mask"],mask)
        assert np.unique(fit["training_keys"]).size == 5000
    picks = {}
    for sel in SELECTIONS:
        left, right = (fits[p,sel] for p in PATHS)
        same = np.array_equal(left["training_keys"],right["training_keys"])
        picks[sel] = dict(same_ordered_examples=bool(same),
                         shared_examples=len(np.intersect1d(left["training_keys"],right["training_keys"])),
                         kept_after_center_check={p:int(fits[p,sel]["kept"].sum()) for p in PATHS})
        if same:
            picks[sel]["same_center_check"]=bool(np.array_equal(left["kept"],right["kept"]))
            picks[sel]["training_waveforms"]=distance(left["training_waveforms"],right["training_waveforms"])
            picks[sel]["shape_distance"]=distance(left["shape"][:,mask],right["shape"][:,mask])

    train_a, train_b = a["training_keys"],b["training_keys"]
    common_keys, ai, bi = np.intersect1d(train_a, train_b, return_indices=True)
    central = int(np.flatnonzero(a["local_channels"]==157)[0])
    shift_a = np.abs(raw["reference"][:,:,central]).argmax(axis=1)
    shift_b = np.abs(raw["port"][:,:,central]).argmax(axis=1)
    cluster_a, cluster_b = (clusters[p] for p in PATHS)
    assert len(cluster_a)==len(cluster_b) and len(np.unique(cluster_a))==len(cluster_a)
    assert len(np.unique(cluster_b))==len(cluster_b)
    draw = np.sort(np.random.default_rng(42).choice(len(cluster_a),len(train_a),replace=False))
    for vector, native in [(cluster_a,train_a),(cluster_b,train_b)]:
        assert np.array_equal(np.sort(vector[draw]),np.sort(native))
    observed = dict(group_events=len(shift_a), same_group_times=True, same_group_channels=True,
                    strongest_sample_changed=int(np.count_nonzero(shift_a!=shift_b)),
                    raw_group_waveforms=distance(raw["reference"],raw["port"]),
                    candidates_per_path=len(cluster_a), shared_candidates=len(np.intersect1d(cluster_a,cluster_b)),
                    original_only_candidate_keys=np.setdiff1d(cluster_a,cluster_b).tolist(),
                    port_only_candidate_keys=np.setdiff1d(cluster_b,cluster_a).tolist(),
                    calibration_events=len(train_a),shared_calibration_events=len(common_keys),
                    changed_row_time=int(np.count_nonzero(cluster_a[draw]//374 != cluster_b[draw]//374)),
                    changed_row_channel_at_same_time=int(np.sum((cluster_a[draw]//374 == cluster_b[draw]//374)
                                                          & (cluster_a[draw]!=cluster_b[draw]))),
                    verified_same_random_row_numbers=True,
                    shared_calibration_waveforms=distance(a["training_waveforms"][ai],b["training_waveforms"][bi]))
    shapes = dict(native_archives=distance(a["archive_shape"],b["archive_shape"]),
                  port_with_original_examples_vs_original_archive=distance(
                      a["archive_shape"],fits["port","reference"]["shape"][:,mask]),
                  port_with_stable_examples_vs_original_archive=distance(
                      a["archive_shape"],fits["port","stable"]["shape"][:,mask]),
                  original_with_port_examples_vs_port_archive=distance(
                      b["archive_shape"],fits["reference","port"]["shape"][:,mask]),
                  native_reconstruction={p:distance(fits[p,p]["archive_shape"],fits[p,p]["shape"][:,mask])
                                         for p in PATHS})

    spec = read(ROOT/"benchmarks/c14/dataset.json")
    truth_file = ROOT/"Data Sets/c14"/Path(spec["ground_truth_file"]).name
    assert sha256(truth_file)==spec["metadata_sha256"][truth_file.name]
    truth = np.sort(load_integer_array(truth_file,spec["full_samples_per_channel"]))
    scores = {}
    prior_scores = read(PRIOR/"comparison.json")["reference_matcher_signal_by_bank"]
    for path, choices in [("reference",["port"]),("port",["reference","stable"])]:
        scores[path] = {"native":prior_scores[f"{path}_signal_{path}_bank"]}
        for selection in choices:
            meta = read(study/path/f"{selection}_score.json")
            source = study/path/f"{selection}_group_times.npy"
            assert sha256(source)==meta["group_train_sha256"] and meta["changed_only_group"]==157
            times = np.load(source)
            tp = count_matches(truth,times,30)
            fp, fn = len(times)-tp, len(truth)-tp
            tracked = dict(tp=tp,fp=fp,fn=fn,accuracy=tp/(tp+fp+fn))
            if meta["best"]["matched_unit"] == 157:
                assert all(meta["best"][k]==v for k,v in tracked.items())
            scores[path][selection] = dict(tracked_group=tracked,best=meta["best"],events=meta["total_events"])
    save_report(study/"comparison.json",dict(jobs=jobs, observations=observed,
                shared_selection_controls=picks, shapes_on_nine_archived_channels=shapes,
                full_C14_scores_before_merging=scores, premerge_accuracy_tolerance_samples=30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    compare(parser.parse_args().study.resolve())
