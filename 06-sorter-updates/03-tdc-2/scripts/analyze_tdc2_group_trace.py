"""Trace the labelled neuron's group and test a fixed two-way waveform split."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

from compare_sc2_c14_competition import by_window, evaluate, matched_indices
from evaluate_spike_sorting import load_integer_array, sha256
from hpc_c14_ks4_baseline import save_report

ROOT = Path(__file__).resolve().parents[1]


def extra_times(times, truth):
    keep = np.ones(len(times), dtype=bool)
    keep[matched_indices(times, truth, 30)[0]] = False
    return times[keep]


def analyze(folder, dataset):
    capture = json.loads((folder / "capture.json").read_text())
    spec = json.loads((ROOT / "benchmarks" / dataset / "dataset.json").read_text())
    gt_file = ROOT / "Data Sets" / dataset / Path(spec["ground_truth_file"]).name
    assert sha256(gt_file) == spec["metadata_sha256"][gt_file.name]
    truth = np.sort(load_integer_array(gt_file, capture["frames"]))
    target = capture["target"]
    cut = capture["cut"]
    with np.load(folder / "lineage.npz") as data:
        events = data["candidate_times"]
        mask = data["cluster_labels"] == target
        cluster = np.sort(events[mask])
        stage = {}
        for key in ("initial_labels", "split_labels", "before_internal_merge", "after_internal_merge"):
            labels = data[key]
            parents = {}
            for unit in np.unique(labels[mask]):
                members = labels == unit
                parents[int(unit)] = dict(in_target=int(np.sum(members & mask)),
                                          total=int(members.sum()),
                                          score=evaluate(np.sort(events[members]), truth))
            stage[key] = parents
        matched = np.sort(data["matched_times"][data["matched_labels"] == target])
    with np.load(folder / "waveforms.npz") as wave:
        times = wave["times"].reshape(-1)
        x = wave["waveforms"].reshape(len(times), -1)
        channels = wave["channels"].tolist()
    assert capture["matches_frozen_export"] and len(times) == capture["events"]
    run_id = {"c14":"c14-full-363810", "c46":"c46-full-363811"}[dataset]
    frozen = ROOT / "reports/tdc2_port_trace_20261210/runs" / run_id / "final-port-1"
    assert sha256(frozen / "spike_times.npy") == capture["baseline_times_sha256"]
    assert sha256(frozen / "spike_clusters.npy") == capture["baseline_labels_sha256"]
    frozen_times = np.load(frozen / "spike_times.npy")
    frozen_units = np.load(frozen / "spike_clusters.npy")
    assert np.array_equal(times, frozen_times[frozen_units == target])
    same_after_cleanup = np.array_equal(times, matched)
    train = times < cut
    pca = PCA(n_components=6, svd_solver="full")
    with threadpool_limits(limits=1):
        pca.fit(x[train])
        features = pca.transform(x)
        model = KMeans(n_clusters=2, n_init=20, random_state=42, algorithm="lloyd").fit(features[train])
        labels = model.predict(features)
    supported = np.searchsorted(cluster, times + 30, side="right") > np.searchsorted(cluster, times - 30)
    calibration = train & supported
    with threadpool_limits(limits=1):
        support_model = LedoitWolf().fit(features[calibration])
        distances = support_model.mahalanobis(features)
    cutoff = float(np.quantile(distances[calibration], 0.95))
    plausible = supported | (distances <= cutoff)
    masks = dict(unsplit=np.ones(len(times), dtype=bool), child0=labels == 0, child1=labels == 1)
    # Make the only choice with first-half ground truth, before calculating second-half scores.
    training = {name:evaluate(times[train & keep], truth[truth < cut])["accuracy"] for name,keep in masks.items()}
    chosen = max(training, key=training.get)
    scores = {name:by_window(times[keep], truth, cut) for name, keep in masks.items()}
    before, after = extra_times(cluster, truth), extra_times(times, truth)
    near = np.searchsorted(truth, after + 30, side="right") > np.searchsorted(truth, after - 30)
    near_cluster = np.searchsorted(cluster, after + 30, side="right") > np.searchsorted(cluster, after - 30)
    return dict(dataset=dataset, job=capture["job"], group=target, cut_frame=cut,
                clustering=evaluate(cluster, truth), ancestry=stage,
                pre_final_merge=evaluate(matched, truth), final_group_times_identical=bool(same_after_cleanup),
                final_extras_outside_all_known_windows=int(np.sum(~near)),
                extra_time_overlap=dict(clustering=len(before), final=len(after),
                                        no_cluster_event_within_1ms=int(np.sum(~near_cluster)),
                                        exact=len(matched_indices(before, after, 0)[0]),
                                        within_1ms=len(matched_indices(before, after, 30)[0])),
                matching_support_test=dict(training_events=int(calibration.sum()), cutoff=cutoff,
                    unsupported=int(np.sum(~supported)), rejected=int(np.sum(~plausible)),
                    supported_only_scores=by_window(times[supported], truth, cut),
                    scores=by_window(times[plausible], truth, cut)),
                waveform_test=dict(channels=channels, selected_on_first_half=chosen, scores=scores,
                                   fractions_of_variance=pca.explained_variance_ratio_.tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dataset", choices=["c14", "c46"])
    args = parser.parse_args()
    save_report(args.folder / "analysis.json", analyze(args.folder, args.dataset))
