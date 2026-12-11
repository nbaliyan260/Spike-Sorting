"""Final SC2 cleaning for a single segment, using the pinned C14 merge criteria."""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..block.block import Block


@dataclass
class CleaningResult:
    sorting: object
    # Each entry records one accepted group before it is assigned a new unit ID.
    merge_history: list


class GreedyMerging(Block):
    """TorchBCI candidate selection and recursive merging, with SI statistical kernels.

    The inputs are the motion-corrected recording, the OMP template bank in its
    original unit order, and the uncensored OMP spike vector. The output retains
    the sorter's unit IDs, including the new IDs assigned to merged units.
    """

    @staticmethod
    def candidate_mask(counts, contamination, locations, similarity, distance_um, diff_threshold):
        counts = torch.as_tensor(counts)
        contamination = torch.as_tensor(contamination)
        # The reference excludes values strictly above 0.2. A missing estimate
        # (NaN) is left for the later cross-contamination significance test.
        eligible = (counts >= 100) & ~(contamination > .2)
        positions = torch.as_tensor(locations, dtype=torch.float64)[:, :2]
        distances = torch.cdist(positions, positions, compute_mode="donot_use_mm_for_euclid_dist")
        similar = (1 - torch.as_tensor(similarity)) < diff_threshold
        return torch.triu(eligible[:, None] & eligible[None, :] & (distances <= distance_um) & similar,
                          diagonal=1).numpy()

    @staticmethod
    def _groups(analyzer, distance_um, threshold):
        from spikeinterface.curation.auto_merge import compute_cross_contaminations, check_improve_contaminations_score
        from spikeinterface.metrics.quality.misc_metrics import compute_refrac_period_violations

        sorting = analyzer.sorting
        contamination, _ = compute_refrac_period_violations(analyzer, refractory_period_ms=1., censored_period_ms=.3)
        levels = np.array([contamination[u] for u in sorting.unit_ids])
        mask = GreedyMerging.candidate_mask(
            sorting.count_num_spikes_per_unit(outputs="array"), levels,
            analyzer.get_extension("unit_locations").get_data(), analyzer.get_extension("template_similarity").get_data(),
            distance_um, threshold)
        if not mask.any():
            return []
        _, p = compute_cross_contaminations(analyzer, mask, .1, (.3, 1.), levels)
        mask, _ = check_improve_contaminations_score(analyzer, mask & (p > .2), levels, 1.5, 1., .3)
        count, labels = connected_components(csr_matrix(mask), directed=False)
        sizes = np.bincount(labels, minlength=count)
        return [list(sorting.unit_ids[labels == k]) for k in np.flatnonzero(sizes > 1)]

    def forward(self, recording, templates, spikes, *, noise_levels=None, max_motion_um=0., job_kwargs=None,
                max_lag_ms=.1, threshold_stop=.5, main_channel_ids=None):
        from spikeinterface.core import NumpySorting
        from spikeinterface.core.base import minimum_spike_dtype
        from spikeinterface.sortingcomponents.tools import create_sorting_analyzer_with_existing_templates

        if recording.get_num_segments() != 1 or recording.sampling_frequency != templates.sampling_frequency:
            raise ValueError("Expected one segment with the template sampling frequency")
        if not np.array_equal(templates.channel_ids, recording.channel_ids):
            raise ValueError("Template and recording channel orders differ")
        if not np.isfinite(max_motion_um) or max_motion_um < 0:
            raise ValueError("Expected a finite, non-negative maximum motion magnitude")
        frame, unit = spikes["sample_index"], spikes["cluster_index"]
        if (np.any(spikes["segment_index"] != 0) or np.any(frame < 0) or np.any(frame >= recording.get_num_frames())
                or np.any(frame[1:] < frame[:-1]) or np.any(unit < 0) or np.any(unit >= len(templates.unit_ids))):
            raise ValueError("Invalid or unsorted matching events")
        vector = np.zeros(len(spikes), dtype=minimum_spike_dtype)
        vector["sample_index"], vector["unit_index"] = frame, unit
        sorting = NumpySorting(vector, recording.sampling_frequency, templates.unit_ids)
        if main_channel_ids is not None:
            sorting.set_property("main_channel_id", main_channel_ids)
        history = []
        if not len(spikes):
            return CleaningResult(sorting, history)
        jobs = job_kwargs or {}
        analyzer = create_sorting_analyzer_with_existing_templates(
            sorting, recording, templates, amplitude_scalings=spikes["amplitude"], noise_levels=noise_levels)
        analyzer.compute("unit_locations", method="center_of_mass", **jobs)
        analyzer.compute("template_similarity", method="l1", support="union", max_lag_ms=max_lag_ms)
        distance = max(50., 2 * max_motion_um)
        for threshold in np.arange(.05, threshold_stop, .05):
            while True:
                groups = self._groups(analyzer, distance, threshold)
                if not groups:
                    break
                supported = analyzer.are_units_mergeable(groups, merging_mode="soft", sparsity_overlap=.5)
                groups = [group for group in groups if supported[tuple(group)]]
                if not groups:
                    break
                analyzer, new_ids = analyzer.merge_units(
                    groups, merging_mode="soft", sparsity_overlap=.5, censor_ms=3.,
                    new_id_strategy="append", return_new_unit_ids=True, **jobs)
                for group, new_id in zip(groups, new_ids):
                    history.append((float(threshold), list(group), new_id))
        return CleaningResult(analyzer.sorting, history)
