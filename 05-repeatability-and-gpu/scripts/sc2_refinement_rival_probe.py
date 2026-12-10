"""Compare fits of competing full-C14 templates after subtracting nearby fitted events."""
from pathlib import Path
import argparse
import numpy as np


def compare(signal, fits, bank, target_id):
    times, units, amps = (fits[k] for k in ('sample_index', 'cluster_index', 'amplitude'))
    unit_ids, masks = bank['ids'], bank['mask']
    target = int(np.flatnonzero(unit_ids == target_id).item())
    before = int(bank['nbefore'])
    width = bank['values'].shape[1]
    dense = np.zeros((len(unit_ids), width, masks.shape[1]), dtype='float32')
    for i, channels in enumerate(masks):
        dense[i][:, channels] = bank['values'][i, :, :channels.sum()]
    norms = np.linalg.norm(dense.reshape(len(dense), -1), axis=1)
    normalized = dense / norms[:, None, None]
    shift = 2
    affinity = np.full(len(unit_ids), -np.inf)
    for lag in range(-shift, shift+1):
        left, right = max(0, lag), min(width, width+lag)
        cosine = np.einsum('tc,ktc->k', normalized[target, left:right], normalized[:, left-lag:right-lag])
        affinity = np.maximum(affinity, cosine)
    affinity[target] = -np.inf
    rivals = np.argsort(-affinity, kind='stable')[:5]
    rivals = rivals[affinity[rivals] > .35]
    if not len(rivals):
        raise ValueError("No similar shapes")
    selected = np.r_[target, rivals]
    channels = np.flatnonzero(masks[selected].any(axis=0))
    shapes = np.ascontiguousarray(dense[:, :, channels])
    comparisons = np.ascontiguousarray(normalized[selected][:, :, channels]).reshape(len(selected), -1)
    rows = np.flatnonzero(units == target)
    rows = rows[(times[rows] >= before+shift) & (times[rows]+width-before+shift <= len(signal))]
    result = np.empty((len(rows), len(selected)), dtype='float32')
    for k, row in enumerate(rows):
        start, end = times[row]-before-shift, times[row]-before+width+shift
        snippet = np.ascontiguousarray(signal[start:end][:, channels])
        lo, hi = times.searchsorted([start + before-width+1, end + before])
        for other in range(lo, hi):
            if row == other:
                continue
            pos = times[other]-before-start
            l, r = max(0, pos), min(len(snippet), pos+width)
            snippet[l:r] -= amps[other] * shapes[units[other], l-pos:r-pos]
        # For each candidate, choose its best nonnegative least-squares scale
        # and time shift on the identical patch. Squared projection is the
        # reduction in residual energy for a unit-norm, zero-padded template.
        patches = np.stack([snippet[j:j+width].reshape(-1) for j in range(2*shift+1)])
        result[k] = np.maximum(0, patches @ comparisons.T).max(axis=0)
    return dict(times=times[rows], amplitudes=amps[rows], ids=unit_ids[selected],
                template_cosines=affinity[rivals], fit_projections=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corrected', 'bank', 'matches', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('unit', type=int)
    args = parser.parse_args()
    with np.load(args.bank) as bank:
        signal = np.memmap(args.corrected, mode='r', dtype='<f4').reshape(-1, bank['mask'].shape[1])
        result = compare(signal, np.load(args.matches), bank, args.unit)
    np.savez_compressed(args.output, **result)
