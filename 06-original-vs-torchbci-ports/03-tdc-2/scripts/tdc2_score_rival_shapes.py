"""Compare fitted TDC 2 spike shapes on the same residual voltage window."""
import numpy as np


def score_alternatives(rec, bank, events, seeds, target, final_times):
    ids = np.asarray(bank.unit_ids)
    target_idx = np.flatnonzero(ids == target).item()
    mask = bank.sparsity.mask
    local = np.flatnonzero(np.any(mask & mask[target_idx], axis=1))
    if len(local) < 2:
        raise ValueError("No competing template overlaps the target")
    channels = np.flatnonzero(mask[local].any(axis=0))
    dense = bank.get_dense_templates()[:, :, channels].astype(np.float64)
    kernels = np.ascontiguousarray(dense[local].reshape(len(local), -1))
    norm = np.einsum("ij,ij->i", kernels, kernels)
    assert np.all(norm > 0)
    row = np.flatnonzero(local == target_idx).item()
    order = np.argsort(events["sample_index"], kind="stable")
    events = events[order]
    ts = events["sample_index"]
    ix = np.flatnonzero(events["cluster_index"] == target_idx)
    if not np.array_equal(ts[ix], final_times):
        raise ValueError("The target changed in final cleanup")
    supported = np.searchsorted(seeds, final_times + 30, side="right") > np.searchsorted(seeds, final_times - 30)
    ix = ix[~supported]
    before, after, shift = int(bank.nbefore), int(bank.nafter), 2
    duration = before + after
    gains = np.empty((len(ix), len(local)), dtype=np.float64)
    shifts = np.empty(gains.shape, dtype=np.int8)
    # Each row uses the same physical electrodes and the same padded window
    # for all competitors. Prediction outside a template's active mask is zero.
    for start in range(0, len(ix), 64):
        group = ix[start:start + 64]
        residuals = []
        for i in group:
            t = int(ts[i])
            left, right = t - before - shift, t + after + shift
            if left < 0 or right > rec.get_num_frames():
                raise ValueError("Target event too close to a recording edge")
            signal = rec.get_traces(start_frame=left, end_frame=right)[:, channels].astype(np.float64)
            first = np.searchsorted(ts, left - after, side="right")
            last = np.searchsorted(ts, right + before, side="left")
            for j in range(first, last):
                if j == i:
                    continue
                pred_start = int(ts[j]) - before
                a, b = max(left, pred_start), min(right, pred_start + duration)
                if a < b:
                    template = dense[events["cluster_index"][j], a-pred_start:b-pred_start]
                    signal[a-left:b-left] -= float(events["amplitude"][j]) * template
            residuals.append(signal)
        signals = np.stack(residuals)
        best = np.full((len(group), len(local)), -np.inf)
        offsets = np.zeros(best.shape, dtype=np.int8)
        for lag in sorted(range(-shift, shift+1), key=abs):
            traces = np.ascontiguousarray(signals[:, shift+lag:shift+lag+duration]).reshape(len(group), -1)
            dot = traces @ kernels.T
            amplitude = np.clip(dot / norm, 0.7, 1.4)
            gain = 2 * amplitude * dot - amplitude**2 * norm
            take = gain > best
            best[take] = gain[take]
            offsets[take] = lag
        gains[start:start+len(group)] = best
        shifts[start:start+len(group)] = offsets
    rivals = np.flatnonzero(local != target_idx)
    winner = rivals[np.argmax(gains[:, rivals], axis=1)]
    ii = np.arange(len(ix))
    target_gain = gains[:, row]
    rival_gain = gains[ii, winner]
    flag = (rival_gain > 0) & (rival_gain > 1.2 * np.maximum(target_gain, 0.0))
    return dict(times=ts[ix], group_positions=np.flatnonzero(~supported), units=ids[local], channels=channels, best_rival=ids[local[winner]],
                gains=gains, shifts=shifts, target_gain=target_gain, rival_gain=rival_gain, flag=flag)
