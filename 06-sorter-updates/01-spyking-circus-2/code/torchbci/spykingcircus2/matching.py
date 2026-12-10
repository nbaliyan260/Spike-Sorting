"""CPU orthogonal template matching for the pinned SC2 configuration."""
import numpy as np
import torch
from scipy.linalg import get_blas_funcs, get_lapack_funcs, solve_triangular
from scipy.ndimage import maximum_filter1d
from scipy.signal import oaconvolve

from ..block.block import Block


SPIKE_DTYPE = np.dtype([(k, "f8" if k == "amplitude" else "i8") for k in
                        ("sample_index", "channel_index", "cluster_index", "amplitude", "segment_index")])


def matching_templates(recording, detector_peaks, clusters, noise_levels):
    """Make the sparse median-waveform bank using the SI 0.105.4 calibration kernels."""
    from spikeinterface.sortingcomponents.clustering.tools import get_templates_from_peaks_and_svd, remove_small_cluster
    from spikeinterface.sortingcomponents.tools import clean_templates

    peaks = detector_peaks[clusters.selected_indices]
    labels = clusters.peak_labels.copy()
    if not np.any(labels >= 0):
        raise ValueError("Template matching needs at least one assigned cluster")
    dense, mask, spread = get_templates_from_peaks_and_svd(
        recording, peaks, labels, .5, 1.5, clusters.svd_model, clusters.peaks_svd, clusters.sparse_mask,
        operator="median", return_max_std_per_channel=True)
    bank = clean_templates(dense.to_sparse(mask), noise_levels=noise_levels, max_std_per_channel=spread,
                           min_snr=5, max_jitter_ms=.2, sparsify_threshold=1, mean_sd_ratio_threshold=3,
                           remove_empty=True, verbose=False)
    labels[~np.isin(labels, bank.unit_ids)] = -1
    _, keep = remove_small_cluster(recording, peaks, labels, min_firing_rate=.1,
                                   subsampling_factor=len(detector_peaks) / len(peaks))
    return bank.select_units(keep)


class OrthogonalMatchingPursuit(Block):
    """CPU SC2 pursuit. Output cluster indices refer to positions in unit_ids.

    SI supplies rank-five template compression and the shifted template overlaps.
    The block scores and selects events, jointly refits nearby amplitudes, and
    stitches the cropped results from successive recording chunks.
    """
    def __init__(self, recording, templates):
        from spikeinterface.sortingcomponents.matching.circus import CircusOMPPeeler

        super().__init__()
        if recording.get_num_segments() != 1 or not np.array_equal(templates.channel_ids, recording.channel_ids):
            raise ValueError("Expected one segment with the template bank's channel order")
        self.unit_ids = np.asarray(templates.unit_ids).copy()
        self.width = templates.num_samples
        self.before = templates.nbefore
        self.channels = recording.get_num_channels()
        if len(self.unit_ids):
            calibration = CircusOMPPeeler(recording, templates, engine="numpy", shared_memory=False)
            self.spatial = calibration.spatial
            self.temporal = calibration.temporal
            self.singular = calibration.singular
            self.norms = calibration.norms
            self.overlaps = calibration.overlaps
            self.neighbours = calibration.unit_overlaps_indices
            self.lookup = calibration.unit_overlaps_tables

    def _pursue(self, scores):
        residual = scores.copy()
        amplitudes = np.zeros_like(scores)
        units, frames = [], []
        factor = np.zeros((len(scores), len(scores)), dtype=np.float32)
        potrs = get_lapack_funcs("potrs", dtype=np.float32)
        nrm2 = get_blas_funcs("nrm2", dtype=np.float32)
        epsilon = np.finfo(np.float32).eps
        width = self.width
        previous, remaining = 0, 5
        while remaining:
            products, indices = torch.from_numpy(residual).max(dim=0)
            values, best = products.numpy(), indices.numpy()
            maxima = maximum_filter1d(values, size=2 * width, mode="constant", cval=0)
            candidates = np.flatnonzero((values / self.norms[best] > .25) & (np.abs(values - maxima) < 1e-9))
            if not len(candidates):
                break
            for frame in candidates:
                unit = best[frame]
                n = len(frames)
                if n == len(factor):
                    factor = np.pad(factor, ((0, n), (0, n)))
                delta = np.asarray(frames, dtype=int) - frame
                near = np.flatnonzero(np.abs(delta) < 2 * width)
                if near.size:
                    prior_units = np.asarray(units)
                    shared = near[(np.abs(delta[near]) < width) & np.isin(prior_units[near], self.neighbours[unit])]
                    factor[n, shared] = self.overlaps[unit][self.lookup[unit][prior_units[shared]], width - 1 + delta[shared]]
                    # A column-major factor selects the same triangular BLAS operation as
                    # the reference. Tiny changes here can alter later pursuit decisions.
                    local_factor = np.asfortranarray(factor[np.ix_(near, near)])
                    row = solve_triangular(local_factor, factor[n, near], lower=True, check_finite=False)
                    factor[n, near] = row
                    diagonal = 1 - nrm2(row) ** 2
                    if diagonal <= epsilon:
                        break
                    factor[n, n] = np.sqrt(diagonal)
                else:
                    factor[n, n] = 1
                units.append(unit)
                frames.append(frame)
                near = np.append(near, n)
                us, ts = np.asarray(units)[near], np.asarray(frames)[near]
                fitted, info = potrs(factor[np.ix_(near, near)], scores[us, ts], lower=True)
                if info:
                    raise RuntimeError(f"OMP amplitude solve failed with LAPACK code {info}")
                fitted /= self.norms[us]
                changes = fitted - amplitudes[us, ts]
                amplitudes[us, ts] = fitted
                for index in np.flatnonzero(np.abs(changes) > epsilon):
                    u, t = us[index], ts[index]
                    origin = t - width + 1
                    lo, hi = max(0, origin), min(scores.shape[1], t + width)
                    update = (changes[index] * self.norms[u]) * self.overlaps[u][:, lo-origin:hi-origin]
                    residual[self.neighbours[u], lo:hi] -= update
            valid = (amplitudes > .6) & (amplitudes < np.inf)
            count = np.count_nonzero(valid)
            remaining = 5 if count > previous else remaining - 1
            previous = count
        us, ts = np.where((amplitudes > .6) & (amplitudes < np.inf))
        events = np.zeros(len(us), dtype=SPIKE_DTYPE)
        events["sample_index"], events["cluster_index"], events["amplitude"] = ts + self.before, us, amplitudes[us, ts]
        return events[np.argsort(events["sample_index"])]

    def forward(self, traces):
        """Match one float32 chunk including its left and right context."""
        traces = np.asarray(traces, dtype=np.float32)
        if traces.ndim != 2 or traces.shape[1] != self.channels:
            raise ValueError("Expected samples by recording channels")
        if not len(self.unit_ids) or len(traces) < self.width:
            return np.empty(0, dtype=SPIKE_DTYPE)
        projection = (self.spatial @ traces.T[None]) * self.singular
        scores = oaconvolve(projection, self.temporal, axes=2, mode="valid").sum(axis=0)
        return self._pursue(scores)

    def match_recording(self, recording, chunk_frames):
        if chunk_frames < 1 or recording.get_num_segments() != 1:
            raise ValueError("Expected a positive chunk size and one segment")
        total = recording.get_num_frames()
        margin = 2 * self.width
        chunks = []
        for start in range(0, total, chunk_frames):
            end = min(total, start + chunk_frames)
            left, right = max(0, start - margin), min(total, end + margin)
            traces = recording.get_traces(start_frame=left, end_frame=right)
            traces = np.pad(traces, ((left-start+margin, end+margin-right), (0, 0)))
            events = self.forward(traces)
            time = events["sample_index"]
            keep = events[(time >= margin) & (time < margin + end - start)]
            keep["sample_index"] += start - margin
            chunks.append(keep)
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=SPIKE_DTYPE)
