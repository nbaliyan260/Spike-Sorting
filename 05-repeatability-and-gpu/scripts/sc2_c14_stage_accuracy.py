"""Capture and score the known C14 neuron's group at three original SC2 stages."""
import argparse
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
from types import SimpleNamespace

import numpy as np

from evaluate_spike_sorting import count_matches, load_run, metrics, sha256
from hpc_c14_ks4_baseline import paired_accuracy, save_report
from hpc_spykingcircus2_c14 import VERSIONS, c14_inputs, worker
from trace_sc2_c14_seed42 import observe
from verify_c14_benchmark import independent_best_cluster


def capture_stages(folder):
    """Observe native unit IDs before the sorter renumbers its final export."""
    def save(name, times, ids, segments):
        if np.any(segments != 0) or times.shape != ids.shape:
            raise ValueError(f"Unexpected event layout at {name}")
        np.savez(folder / name, times=times, ids=ids)

    def clustered(args, kwargs, result):
        peaks = args[1]
        save("clustering", peaks["sample_index"], result[1], peaks["segment_index"])

    def matched(args, kwargs, spikes):
        unit_ids = np.asarray(args[1].unit_ids)
        indices = spikes["cluster_index"]
        if len(indices) and (indices.min() < 0 or indices.max() >= len(unit_ids)):
            raise ValueError("Template index outside template bank")
        save("matching", spikes["sample_index"], unit_ids[indices], spikes["segment_index"])

    def merged(args, kwargs, result):
        groups = args[1] if len(args) > 1 else kwargs["merge_unit_groups"]
        if not groups:
            return
        # The auto-merge caller requests the new IDs from the installed version.
        # Retain the raw ledger even if the API returns only an analyzer.
        new_ids = result[1] if isinstance(result, tuple) else kwargs.get("new_unit_ids")
        analyzer = result[0] if isinstance(result, tuple) else result
        entry = dict(parents=[[int(u) for u in g] for g in groups],
                     children=None if new_ids is None else [int(u) for u in new_ids],
                     before=[int(u) for u in args[0].unit_ids],
                     after=[int(u) for u in analyzer.unit_ids])
        with (folder / "merges.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")

    (folder / "merges.jsonl").touch()
    observe(import_module("spikeinterface.sortingcomponents.clustering"), "find_clusters_from_peaks", clustered)
    observe(import_module("spikeinterface.sortingcomponents.matching"), "find_spikes_from_templates", matched)
    observe(import_module("spikeinterface.core").SortingAnalyzer, "merge_units", merged)


def run(study, condition):
    versions = {k: version(k) for k in VERSIONS}
    if versions != VERSIONS or os.environ["SLURM_CPUS_PER_TASK"] != "4" or os.environ["CUDA_VISIBLE_DEVICES"] != "":
        raise ValueError("Expected the pilot's CPU-only environment and four workers")
    spec, window, raw, truth = c14_inputs("full")
    if sha256(raw) != window["sha256"]:
        raise ValueError("Full C14 recording checksum mismatch")
    folder = study / condition
    folder.mkdir()
    capture_stages(folder)
    if condition == "deterministic":
        from hpc_spykingcircus2_seeded_parallel_c14 import worker as sort
    else:
        from seed_circus2_matched_filter import install
        install(42)
        sort = worker
    with tempfile.TemporaryDirectory(prefix="sc2-stage-accuracy-") as scratch:
        out = Path(scratch) / "sort"
        sort(SimpleNamespace(window="full", seed=42, output=out))
        times, ids, _ = load_run(out, window["n_samples_per_channel"])
        id_map = json.loads((out / "unit_id_mapping.json").read_text())
        native = np.empty(ids.size, dtype=np.int64)
        for label in np.unique(ids):
            native[ids == label] = int(id_map[str(label)])
        np.savez(folder / "final", times=times, ids=native)
        params = json.loads((out / "parameters.json").read_text())
        if params["seed"] != 42 or params["deterministic_peaks_detection"] != (condition == "deterministic"):
            raise ValueError("Unexpected detection settings")
        for name in ("parameters.json", "unit_id_mapping.json", "input_mapping.json"):
            shutil.copyfile(out / name, folder / name)
        save_report(folder / "provenance.json", dict(
            condition=condition, node=socket.gethostname(), versions=versions, job=os.environ["SLURM_JOB_ID"],
            raw_sha256=window["sha256"], ground_truth_sha256=spec["metadata_sha256"][Path(spec["ground_truth_file"]).name],
            seed=42, calibration_seed=42, workers=4, n_samples=window["n_samples_per_channel"],
            export_hashes={n:sha256(out / n) for n in ("spike_times.npy", "spike_clusters.npy")},
        ))
    score_stages(folder, truth, window["n_samples_per_channel"])


def read_groups(folder, stage, n_samples):
    with np.load(folder / f"{stage}.npz", allow_pickle=False) as saved:
        times, ids = saved["times"], saved["ids"]
    if (len(ids) != len(times) or times.ndim != 1 or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or times.dtype.kind not in "iu" or times.min() < 0 or times.max() >= n_samples):
        raise ValueError(f"Invalid {stage} spike arrays")
    # Clustering also emits unassigned peaks. They do not belong to a unit.
    if stage != "clustering" and np.any(ids < 0):
        raise ValueError(f"Unexpected negative unit ID at {stage}")
    keep = ids >= 0
    groups = {int(u):np.sort(times[ids == u]) for u in np.unique(ids[keep])}
    return groups, times[keep], ids[keep]


def lineage(folder, final_id):
    ancestors = {final_id}
    entries = [json.loads(line) for line in (folder / "merges.jsonl").read_text().splitlines()]
    for entry in reversed(entries):
        children, parents = entry["children"], entry["parents"]
        if children is None or len(children) != len(parents):
            raise ValueError("Merge ledger does not identify the output of every merge")
        before = ancestors.copy()
        for child, group in zip(children, parents):
            if child in before:
                ancestors.discard(child)
        for child, group in zip(children, parents):
            if child in before:
                ancestors.update(group)
    return sorted(ancestors)


def extra_times(truth, train, tolerance):
    """Keep unmatched sorter events under the benchmark's one-to-one time rule."""
    matched = np.zeros(train.size, dtype=bool)
    i = j = 0
    while i < len(truth) and j < len(train):
        delta = int(truth[i]) - int(train[j])
        if abs(delta) <= tolerance:
            matched[j] = True
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return train[~matched]


def score_stages(folder, truth, n_samples):
    tolerance = 30  # samples at 30 kHz, the study's 1 ms rule
    truth = np.sort(truth)
    if len(truth) != 5428:
        raise ValueError("Expected 5,428 known full-C14 spikes")
    groups, scores = {}, {}
    for stage in ("clustering", "matching", "final"):
        groups[stage], times, ids = read_groups(folder, stage, n_samples)
        score = paired_accuracy(truth, groups[stage], tolerance)
        check = independent_best_cluster(truth, times, ids, tolerance)
        if any(score[k] != v for k,v in check.items()):
            raise ValueError(f"Ground-truth checks disagree at {stage}")
        scores[stage] = score

    target = scores["final"]["matched_unit"]
    parents = lineage(folder, target)
    def train_score(train):
        tp = count_matches(truth, train, tolerance)
        return metrics(tp, len(train)-tp, len(truth)-tp)

    origin = {}
    ancestor_trains = {}
    for stage in ("clustering", "matching"):
        # Empty templates can exist at matching. Their contribution is zero.
        trains = {u:groups[stage].get(u, np.empty(0,dtype=np.int64)) for u in parents}
        combined = np.sort(np.concatenate(list(trains.values())))
        origin[stage] = dict(individual={str(u):train_score(t) for u,t in trains.items()},
                             combined=train_score(combined))
        ancestor_trains[stage] = combined

    final = groups["final"][target]
    matched = ancestor_trains["matching"]
    if count_matches(final, matched, 0) != len(final):
        raise ValueError("Matched-to-final event lineage could not be verified at exact sample times")
    final_extra = extra_times(truth, final, tolerance)
    if len(final_extra) != scores["final"]["fp"]:
        raise ValueError("Final unmatched spike list disagrees with the verified score")
    for stage, train in ancestor_trains.items():
        earlier_extra = extra_times(truth, train, tolerance)
        if len(earlier_extra) != origin[stage]["combined"]["fp"]:
            raise ValueError(f"Unmatched spike list disagrees at {stage}")
        origin[stage]["final_extras_also_extra_at_same_sample"] = count_matches(final_extra, earlier_extra, 0)
        origin[stage]["final_extras_also_extra_within_1ms"] = count_matches(final_extra, earlier_extra, tolerance)
    score = dict(stage_best_groups=scores, final_unit=target, premerge_parent_ids=parents,
                 final_unit_lineage=origin, events_removed_in_final_cleanup=len(matched)-len(final),
                 ground_truth_count=len(truth), tolerance_samples=tolerance,
                 checkpoint_hashes={s:sha256(folder / (s+".npz")) for s in groups})
    save_report(folder / "stage_scores.json", score)
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("condition", choices=("usual", "deterministic"))
    args = parser.parse_args()
    run(args.study.resolve(), args.condition)
