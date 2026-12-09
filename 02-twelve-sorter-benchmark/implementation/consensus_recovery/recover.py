"""Recover corroborated events in an anchor sorting. Inputs use the same sample clock."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from numba import njit
import numpy as np


@dataclass
class Sorting:
    times: np.ndarray
    labels: np.ndarray  # dense indices into ids and trains
    ids: np.ndarray
    trains: list

    @classmethod
    def read(cls, directory):
        times, labels = [np.load(directory / f"{key}.npy", allow_pickle=False)
                         for key in ("spike_times", "spike_clusters")]
        for array in (times, labels):
            if (array.dtype.kind not in "iu" or np.any(array < 0)
                    or (array.ndim != 1 and not (array.ndim == 2 and 1 in array.shape))):
                raise ValueError(f"Expected a nonnegative integer vector in {directory}")
        times, labels = times.ravel().astype(np.int64), labels.ravel()
        if len(times) != len(labels) or not len(times):
            raise ValueError(f"Expected nonempty aligned arrays in {directory}")
        order = np.argsort(times, kind="stable")
        times = times[order]
        ids, dense, counts = np.unique(labels[order], return_inverse=True, return_counts=True)
        grouped = times[np.argsort(dense, kind="stable")]
        return cls(times, dense, ids, np.split(grouped, np.cumsum(counts)[:-1]))


@njit
def coincidence_counts(left_times, left_ids, right_times, right_ids, n_left, n_right, window):
    """Count greedy one-to-one matches independently for every pair of units."""
    counts = np.zeros((n_left, n_right), dtype=np.int64)
    last_right = np.full((n_left, n_right), -1, dtype=np.int64)
    last_left = np.full((n_left, n_right), -1, dtype=np.int64)
    start = 0
    for i, sample in enumerate(left_times):
        while start < len(right_times) and right_times[start] < sample - window:
            start += 1
        j = start
        a = left_ids[i]
        while j < len(right_times) and right_times[j] <= sample + window:
            b = right_ids[j]
            if j > last_right[a, b] and i != last_left[a, b]:
                counts[a, b] += 1
                last_left[a, b] = i
                last_right[a, b] = j
            j += 1
    return counts


def agreement(left, right, window):
    counts = coincidence_counts(left.times, left.labels, right.times, right.labels,
                                len(left.ids), len(right.ids), window)
    sizes = np.bincount(left.labels)[:, None] + np.bincount(right.labels)[None, :]
    return counts, 2 * counts / sizes


def mutual_units(anchor, peer, window):
    counts, f1 = agreement(anchor, peer, window)
    preferred = f1.argmax(axis=1)
    reverse = f1.argmax(axis=0)
    return {i: int(j) for i, j in enumerate(preferred)
            if reverse[j] == i and f1[i, j] >= 0.5 and counts[i, j] >= 20}


def recover_events(anchor, a, b, window, guard):
    # A zero-lag or jittered agreement contributes at most one event per peer.
    i = j = 0
    candidates = []
    while i < len(a) and j < len(b):
        delta = a[i] - b[j]
        if delta < -window:
            i += 1
        elif delta > window:
            j += 1
        else:
            candidates.append((a[i] + b[j]) // 2)
            i += 1
            j += 1
    new = []
    for sample in candidates:
        index = np.searchsorted(anchor, sample)
        if ((index and sample - anchor[index-1] <= guard)
                or (index < len(anchor) and anchor[index] - sample <= guard)
                or (new and sample - new[-1] <= guard)):
            continue
        new.append(sample)
    return np.sort(np.concatenate((anchor, np.asarray(new, dtype=np.int64))))


def run(anchor_path, peer_a, peer_b, out, fs):
    if len({p.resolve() for p in (anchor_path, peer_a, peer_b)}) != 3:
        raise ValueError("Choose three distinct sorting directories")
    if fs <= 0:
        raise ValueError("Expected a positive sampling frequency")
    window = round(fs * 0.0004)
    guard = round(fs * 0.001)
    anchor, a, b = [Sorting.read(path) for path in (anchor_path, peer_a, peer_b)]
    matches_a, matches_b = [mutual_units(anchor, peer, window) for peer in (a, b)]
    output, labels, audit = [], [], []
    for i, spikes in enumerate(anchor.trains):
        adjusted = spikes
        if i in matches_a and i in matches_b:
            x, y = matches_a[i], matches_b[i]
            adjusted = recover_events(spikes, a.trains[x], b.trains[y], window, guard)
            audit.append(dict(anchor=int(anchor.ids[i]), peer_a=int(a.ids[x]),
                              peer_b=int(b.ids[y]), added=len(adjusted)-len(spikes)))
        output.append(adjusted)
        labels.append(np.full(len(adjusted), anchor.ids[i], dtype=np.int64))
    times, units = np.concatenate(output), np.concatenate(labels)
    order = np.argsort(times, kind="stable")
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "spike_times.npy", times[order])
    np.save(out / "spike_clusters.npy", units[order])
    (out / "recovery.json").write_text(json.dumps(dict(inputs=list(map(str,(anchor_path,peer_a,peer_b))),
        sampling_hz=fs, window_samples=window, guard_samples=guard, min_f1=0.5, min_matches=20,
        anchor_units=len(anchor.ids), units_with_two_peers=audit), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("anchor", "peer_a", "peer_b", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--fs", type=float, required=True)
    args = parser.parse_args()
    run(args.anchor, args.peer_a, args.peer_b, args.out, args.fs)
