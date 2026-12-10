"""Single-segment SC2 peak selection and iterative HDBSCAN clustering."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from ..block.block import Block


@dataclass
class ClusterResult:
    selected_indices: np.ndarray  # indices into the incoming detector vector
    unit_ids: np.ndarray
    peak_labels: np.ndarray       # aligned with selected_indices; -1 means unassigned
    time_shifts: np.ndarray
    svd_model: object
    peaks_svd: np.ndarray
    sparse_mask: np.ndarray


class IterativeHDBSCAN(Block):
    """CPU clustering block for the SC2 reference settings on C14.

    The block owns peak selection, local feature alignment, recursive subdivision
    and label bookkeeping. SpikeInterface supplies waveform features, template
    reconstruction, cleanup and merge primitives. sklearn and hdbscan supply the
    numerical solvers.
    """

    def __init__(self, seed=42):
        super().__init__()
        self.seed = seed

    def select_indices(self, peaks, num_channels):
        # SI permutes even when every peak is selected. Its stable time sort
        # retains the resulting order between peaks at exactly the same frame.
        count = min(len(peaks), max(100000, 5000 * num_channels))
        draw = np.random.default_rng(self.seed).choice(len(peaks), count, replace=False)
        return draw[np.lexsort((peaks["sample_index"][draw], peaks["segment_index"][draw]))]

    def _split(self, channels, features, sparse_mask, positions):
        from hdbscan import HDBSCAN
        from sklearn.decomposition import TruncatedSVD
        from threadpoolctl import threadpool_limits

        labels = np.asarray(channels, dtype=np.int64).copy()
        if not labels.size:
            return labels
        positions = torch.as_tensor(positions, dtype=torch.float64)
        neighbours = torch.cdist(positions, positions) <= 75.
        sparse = torch.as_tensor(sparse_mask)
        # Every descendant of a channel starts with the same sparse layout.
        # Align the 100-um waveform support to the 75-um splitting neighbourhood.
        slots = [torch.where(neighbours[c, sparse[c]])[0] for c in range(len(positions))]
        values = torch.as_tensor(features)
        pending = deque((np.flatnonzero(labels == c), int(c), 1) for c in np.unique(labels))
        next_label = int(labels.max()) + 1
        with threadpool_limits(limits=1):
            while pending:
                rows, channel, depth = pending.popleft()
                if len(rows) < 40:
                    continue
                aligned = values[rows].index_select(2, slots[channel]).reshape(len(rows), -1).numpy()
                if aligned.shape[1] > 3:
                    aligned = TruncatedSVD(n_components=3, random_state=self.seed).fit_transform(aligned)
                local = HDBSCAN(min_cluster_size=20, allow_single_cluster=True,
                                core_dist_n_jobs=1).fit_predict(aligned)
                children = np.unique(local[local >= 0])
                if len(children) < 2:
                    continue
                labels[rows] = np.where(local < 0, -1, local + next_label)
                next_label += int(children[-1]) + 1
                if depth < 3:
                    pending.extend((rows[local == child], channel, depth + 1) for child in children)
        return labels

    def forward(self, recording, peaks, noise_levels=None, job_kwargs=None):
        from spikeinterface.core import get_noise_levels
        from spikeinterface.sortingcomponents.waveforms.peak_svd import extract_peaks_svd
        from spikeinterface.sortingcomponents.clustering.tools import get_templates_from_peaks_and_svd
        from spikeinterface.sortingcomponents.clustering.merging_tools import merge_peak_labels_from_templates
        from spikeinterface.sortingcomponents.tools import clean_templates

        channels = recording.get_num_channels()
        if recording.get_num_segments() != 1 or np.any(peaks["segment_index"] != 0):
            raise ValueError("Expected a single recording segment")
        if (np.any(peaks["channel_index"] < 0) or np.any(peaks["channel_index"] >= channels)
                or np.any(peaks["sample_index"] < 0) or np.any(peaks["sample_index"] >= recording.get_num_frames())):
            raise ValueError("Peak frame or channel lies outside the recording")
        selected = self.select_indices(peaks, channels)
        events = peaks[selected]
        if not len(events):
            return ClusterResult(selected, np.empty(0, dtype=int), np.empty(0, dtype=int),
                                 np.empty(0, dtype=np.int32), None, np.empty((0, 5, 0), dtype=np.float32),
                                 np.zeros((channels, channels), dtype=bool))
        if noise_levels is None:
            noise_levels = get_noise_levels(recording, return_in_uV=False, random_slices_kwargs={"seed": self.seed},
                                            **(job_kwargs or {}))
        features, mask, model = extract_peaks_svd(recording, events, ms_before=.5, ms_after=1.5,
                                                  radius_um=100., seed=self.seed, job_kwargs=job_kwargs)
        labels = self._split(events["channel_index"], features, mask, recording.get_channel_locations())
        templates, support, spread = get_templates_from_peaks_and_svd(
            recording, events, labels, .5, 1.5, model, features, mask, operator="median",
            return_max_std_per_channel=True)
        clean = clean_templates(templates.to_sparse(support), noise_levels=noise_levels,
                                max_std_per_channel=spread, sparsify_threshold=1., min_snr=5.,
                                max_jitter_ms=.2, mean_sd_ratio_threshold=3, remove_empty=True, verbose=False)
        labels[~np.isin(labels, clean.unit_ids)] = -1
        ids = clean.unit_ids
        shifts = np.zeros(len(events), dtype=np.int32)
        if len(ids):
            labels, _, _, ids, shifts = merge_peak_labels_from_templates(
                events, labels, ids, clean.to_dense().templates_array, clean.sparsity.mask,
                similarity_thresh=.8, num_shifts=3, use_lags=True)
        return ClusterResult(selected, ids, labels, shifts, model, features, mask)
