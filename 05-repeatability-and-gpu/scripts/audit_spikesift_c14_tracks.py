"""Trace all saved SpikeSift cluster assignments and score each track on full C14."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/c14_full_spikesift_296783"
SPEC = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())


def load_metadata(name):
    path = ROOT / "Data Sets/c14" / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SPEC["metadata_sha256"][name]
    return path


def score(train, truth):
    # Earliest compatible one-to-one match on two ordered spike-time lists.
    matches = 0
    cursor = 0
    for t in truth:
        if cursor == len(train):
            break
        if train[cursor] < t - 30:
            cursor = int(train.searchsorted(t - 30))
        if cursor < len(train) and train[cursor] <= t + 30:
            matches += 1
            cursor += 1
    extra = len(train) - matches
    missed = len(truth) - matches
    return dict(matched=matches, extra=extra, missed=missed,
                accuracy_percent=100 * matches / (matches + extra + missed))


def audit(folder, truth, channel_ids, positions):
    structure = json.loads((folder / "upstream_structure.json").read_text())
    mapping = json.loads((folder / "input_mapping.json").read_text())
    assert np.array_equal(mapping["raw_channel_ids"], channel_ids)
    assert np.array_equal(mapping["positions_um"], positions)
    assert json.loads((folder / "input_verification.json").read_text())["all_samples_verified"]
    counts = structure["segment_cluster_counts"]
    bounds = structure["boundaries"]
    saved_times = np.load(folder / "spike_times.npy")
    saved_labels = np.load(folder / "spike_clusters.npy")
    public_map = json.loads((folder / "unit_id_mapping.json").read_text())
    public = {int(original): int(exported) for exported, original in public_map.items()}
    segment_best = []
    tracks = []
    active = {}
    with np.load(folder / "upstream_segments.npz") as archive:
        for seg, count in enumerate(counts):
            if seg:
                links = archive[f"assignment_{seg - 1}"]
                assert len(links) == counts[seg - 1]
                valid = links[links >= 0]
                assert len(np.unique(valid)) == len(valid) and np.all(valid < count)
                active = {int(dest): active[src] for src, dest in enumerate(links) if dest >= 0}
            lo, hi = bounds[seg]
            local_truth = truth[(truth >= lo) & (truth < hi)]
            local_scores = []
            for unit in range(count):
                if unit not in active:
                    active[unit] = len(tracks)
                    tracks.append((seg, unit, []))
                times = archive[f"segment_{seg}_unit_{unit}"]
                assert np.all((times >= bounds[seg][0]) & (times < bounds[seg][1]))
                tracks[active[unit]][2].append(times)
                if len(local_truth):
                    local_scores.append(score(np.sort(times), local_truth))
            if local_scores:
                segment_best.append(max(local_scores, key=lambda r: r["accuracy_percent"]))
    included, excluded = [], []
    for start, unit, parts in tracks:
        train = np.sort(np.concatenate(parts).astype(np.int64))
        kept = start == 0 and len(parts) == len(counts)
        row = dict(first_segment_zero_based=start, starting_unit=unit, segments=len(parts),
                   **score(train, truth))
        if kept:
            assert np.array_equal(train, saved_times[saved_labels == public[unit]])
            included.append(row)
        else:
            excluded.append(row)
    assert len(included) == len(public) == len(np.unique(saved_labels))
    # Ground-truth-assisted choice in each segment is a diagnostic, never a sorter result.
    local_pct = [row["accuracy_percent"] for row in segment_best]
    local = dict(segments_with_reference=len(local_pct),
                 median_best_accuracy_percent=float(np.median(local_pct)),
                 maximum_best_accuracy_percent=max(local_pct),
                 segments_at_least_50_percent=sum(x >= 50 for x in local_pct))
    return dict(segment_diagnostic=local, segments=len(counts), exported_tracks=len(included), excluded_tracks=len(excluded),
                best_exported=max(included, key=lambda r: r["accuracy_percent"]),
                best_excluded=max(excluded, key=lambda r: r["accuracy_percent"]))


if __name__ == "__main__":
    truth = np.sort(np.load(load_metadata("c14_extracellular_spikes.npy")).astype(np.int64).ravel())
    assert len(truth) == SPEC["ground_truth_count_full"]
    geom = loadmat(load_metadata("chanMap.mat"))
    mask = geom["connected"].ravel().astype(bool)
    ids = geom["chanMap0ind"].ravel()[mask]
    coords = np.column_stack([geom[k].ravel() for k in ["xcoords", "ycoords"]])[mask]
    report = {f"run_{n}": audit(RESULT / f"run-{n}", truth, ids, coords) for n in (1, 2)}
    print(json.dumps(dict(job=296783, tolerance_samples=30,
                          interpretation="Each track scored separately against all 5428 reference spikes. Excluded tracks are diagnostic only.", **report), indent=2))
