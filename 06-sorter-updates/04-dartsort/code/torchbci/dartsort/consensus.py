"""Use a second fit of the same recording to review uncertain unit assignments."""
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix


@njit
def _coincident_rows(times, channels, rows, other_times, other_channels, other_rows, radius):
    """Pair nearby events once, on the same channel, resolving ties in input order."""
    partner = np.full(len(times), -1, dtype=np.int64)
    i = j = 0
    while i < len(rows) and j < len(other_rows):
        a, b = rows[i], other_rows[j]
        dt = times[a] - other_times[b]
        if channels[a] < other_channels[b] or (channels[a] == other_channels[b] and dt < -radius):
            i += 1
        elif channels[a] > other_channels[b] or dt > radius:
            j += 1
        else:
            if i + 1 < len(rows):
                ahead = rows[i + 1]
                if channels[ahead] == channels[a] and abs(times[ahead] - other_times[b]) < abs(dt):
                    i += 1
                    continue
            if j + 1 < len(other_rows):
                ahead = other_rows[j + 1]
                if other_channels[ahead] == other_channels[b] and abs(times[a] - other_times[ahead]) < abs(dt):
                    j += 1
                    continue
            partner[a] = b
            i += 1
            j += 1
    return partner


def _assigned_rows(times, channels, labels):
    rows = np.flatnonzero(labels >= 0)
    return rows[np.lexsort((times[rows], channels[rows]))]


def _apply_moves(times, labels, rows, destinations, radius):
    """Keep a move only if it creates no duplicate in its destination unit."""
    result = labels.copy()
    if not len(rows):
        return result
    old = np.lexsort((times, labels))
    old_labels = labels[old]
    order = np.lexsort((times[rows], destinations))
    rows, destinations = rows[order], destinations[order]
    for group in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(destinations)) + 1):
        unit = destinations[group[0]]
        start, end = np.searchsorted(old_labels, [unit, unit + 1])
        existing = times[old[start:end]]
        incoming = rows[group]
        proposed = times[incoming]
        right = np.searchsorted(existing, proposed)
        before = existing[(right - 1).clip(0, len(existing) - 1)]
        after = existing[right.clip(0, len(existing) - 1)]
        keep = np.minimum(abs(proposed - before), abs(proposed - after)) > radius
        conflict = np.diff(proposed) <= radius
        keep[:-1] &= ~conflict
        keep[1:] &= ~conflict
        result[incoming[keep]] = unit
    return result


def _fit_arrays(sorting):
    labels = sorting.labels
    candidates = sorting.gmm_candidates
    assigned = labels >= 0
    if not np.array_equal(candidates[assigned, 0], labels[assigned]):
        raise ValueError("Expected the native final labels of a single DARTsort fit")
    confidence = sorting.gmm_responsibilities[:, 0]
    if not np.isfinite(confidence[assigned]).all():
        raise ValueError("Non-finite DARTsort assignment probabilities")
    return sorting.times_samples, sorting.channels, labels, np.clip(confidence, 0, 1)


def refine_pair(primary, guide):
    """Review two independently fitted native sortings of the very same recording.

    Keep primary event times, channels and native IDs. The saved GMM features
    describe the primary waveform model. labels_before_consensus records its
    original judgment for comparison with the final labels.
    """
    fs = primary.sampling_frequency
    if fs != guide.sampling_frequency or not np.array_equal(primary.geom, guide.geom):
        raise ValueError("The two fits must use the same sampling clock and probe geometry")
    t, ch, labels, prob = _fit_arrays(primary)
    gt, gch, glabels, gprob = _fit_arrays(guide)
    a = _assigned_rows(t, ch, labels)
    b = _assigned_rows(gt, gch, glabels)
    partner = _coincident_rows(t, ch, a, gt, gch, b, round(fs / 6000))
    left = np.flatnonzero(partner >= 0)
    right = partner[left]
    updated = labels.copy()
    if len(left):
        units, sizes = np.unique(labels[a], return_counts=True)
        guide_units, guide_sizes = np.unique(glabels[b], return_counts=True)
        ai = np.searchsorted(units, labels[left])
        bi = np.searchsorted(guide_units, glabels[right])
        overlap = coo_matrix((np.ones(len(left), dtype=np.int64), (ai, bi)),
                             shape=(len(units), len(guide_units))).tocsr()
        best_guide = np.asarray(overlap.argmax(axis=1)).ravel()
        best_primary = np.asarray(overlap.argmax(axis=0)).ravel()
        ids = np.arange(len(guide_units))
        support = np.asarray(overlap[best_primary, ids]).ravel()
        paired = ((best_guide[best_primary] == ids) & (support >= 50)
                  & (2 * support >= guide_sizes) & (2 * support >= sizes[best_primary]))
        target = units[best_primary[bi]]
        p, q = prob[left], gprob[right]
        # Fourfold advantage in assignment odds; equality keeps the primary label.
        move = paired[bi] & (target != labels[left]) & (q * (1 - p) > 4 * p * (1 - q))
        updated = _apply_moves(t, labels, left[move], target[move], int(np.ceil(fs * .00025)))
    return primary.ephemeral_replace(labels=updated, labels_before_consensus=labels.copy())
