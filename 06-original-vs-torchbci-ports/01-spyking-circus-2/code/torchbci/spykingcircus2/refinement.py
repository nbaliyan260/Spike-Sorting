"""Optional post-merge cleanup of weak fits in groups with short-interval contamination."""
import numpy as np


def eligible_for_refinement(times, sampling_frequency):
    """Compare adjacent intervals per millisecond at 0–1.5 ms and 2–10 ms."""
    if times.size < 200:
        return False
    intervals = np.diff(times)
    short = np.count_nonzero(intervals <= .0015 * sampling_frequency)
    reference = np.count_nonzero((intervals > .002 * sampling_frequency) &
                                 (intervals <= .010 * sampling_frequency))
    return short >= 20 and short / 1.5 >= .30 * reference / 8


def majority_supported_removals(unit_indices, candidate_rows, n_units):
    """Permit cleanup only when a strict majority of that unit's events survive."""
    sizes = np.bincount(unit_indices, minlength=n_units)
    flagged = np.bincount(unit_indices[candidate_rows], minlength=n_units)
    supported = (flagged > 0) & (2 * flagged < sizes)
    return supported[unit_indices[candidate_rows]]


def weak_fit_rows(vector, final_ids, matches, template_ids, sampling_frequency):
    """Return rejected final row indices and fitted amplitudes in the same order.

    Only unmerged units whose event identities survive cleaning are eligible.
    A merged unit can contain several shapes with different amplitude scales.
    """
    if not np.isfinite(sampling_frequency) or sampling_frequency <= 0:
        raise ValueError("Expected a positive finite sampling rate")
    times = vector["sample_index"]
    fitted_times = matches["sample_index"]
    if np.any(np.diff(times) < 0) or np.any(np.diff(fitted_times) < 0):
        raise ValueError("Final and matched events must be in chronological order")
    if np.any(vector['segment_index'] != 0) or np.any(matches['segment_index'] != 0):
        raise ValueError("Expected single-segment events")
    if not np.isfinite(matches['amplitude']).all():
        raise ValueError("Expected finite fitted amplitudes")
    rejected = np.zeros(times.size, dtype=bool)
    rejected_amplitudes = np.zeros(times.size, dtype=matches['amplitude'].dtype)
    template_positions = {u: i for i, u in enumerate(template_ids)}
    eligible_units = []
    for index, uid in enumerate(final_ids):
        if uid not in template_positions:
            continue
        rows = np.flatnonzero(vector['unit_index'] == index)
        current = times[rows]
        if not eligible_for_refinement(current, sampling_frequency):
            continue
        fit = np.flatnonzero(matches['cluster_index'] == template_positions[uid])
        if not np.array_equal(current, fitted_times[fit]):
            # Censoring or another cleaning stage changed the time identities.
            continue
        eligible_units.append(uid)
        weak = matches['amplitude'][fit] <= 1.
        rejected[rows[weak]] = True
        rejected_amplitudes[rows[weak]] = matches['amplitude'][fit[weak]]
    rows = np.flatnonzero(rejected)
    supported = majority_supported_removals(vector['unit_index'], rows, len(final_ids))
    rejected[rows[~supported]] = False
    return rejected, rejected_amplitudes[rejected], np.asarray(eligible_units, dtype=final_ids.dtype)


def refine_weak_fits(sorting, matches, templates, audit_path):
    from spikeinterface.core import NumpySorting

    vector = sorting.to_spike_vector()
    rejected, amplitudes, eligible = weak_fit_rows(
        vector, sorting.unit_ids, matches, templates.unit_ids, sorting.sampling_frequency)
    np.savez_compressed(audit_path, rejected_rows=np.flatnonzero(rejected),
                        rejected_events=vector[rejected], fitted_amplitudes=amplitudes,
                        unit_ids=sorting.unit_ids, eligible_units=eligible)
    if not np.any(rejected):
        return sorting, 0
    refined = NumpySorting(vector[~rejected], sorting.sampling_frequency, sorting.unit_ids)
    sorting.copy_metadata(refined)
    return refined, int(rejected.sum())
