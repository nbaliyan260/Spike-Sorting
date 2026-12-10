"""Lupin peak grouping and template construction for SpikeInterface 0.105.4."""
from copy import deepcopy

import numpy as np
from spikeinterface.core import NumpySorting, Templates, estimate_templates_with_accumulator, ms_to_samples
from spikeinterface.sortingcomponents.clustering.main import clustering_methods, find_clusters_from_peaks
from spikeinterface.sortingcomponents.peak_selection import select_peaks
from spikeinterface.sortingcomponents.tools import clean_templates, compute_sparsity_from_peaks_and_label


def cluster_peaks(recording, candidates, noise, seed, jobs, *, ms_before=.3, ms_after=1.3,
                  n_pca_features=4, sparsify_threshold=1., min_snr=4., apply_time_shifts=True,
                  selection_seed=None):
    """Use Lupin's local SVD and iterative ISO-SPLIT reference kernels."""
    params = deepcopy(clustering_methods["iterative-isosplit"]._default_params)
    fs = recording.sampling_frequency
    limit = max(5000 * recording.get_num_channels(), 20000)
    peaks = select_peaks(candidates, method="uniform", n_peaks=limit, seed=selection_seed).copy()
    if not len(peaks):
        raise ValueError("No candidate spikes available for clustering")
    params["peaks_svd"].update(ms_before=ms_before, ms_after=ms_after, radius_um=120., n_components=5)
    params["split"].update(split_radius_um=60., recursive_depth=3)
    params["split"]["method_kwargs"]["n_pca_features"] = n_pca_features
    params["clean_templates"].update(sparsify_threshold=sparsify_threshold, min_snr=min_snr, max_jitter_ms=.2)
    params["merge_from_templates"].update(use_lags=True, num_shifts=int(fs * .0005))
    params["clean_low_firing"].update(min_firing_rate=.1, subsampling_factor=len(candidates) / len(peaks))
    params.update(noise_levels=noise, seed=seed)
    ids, labels, extra = find_clusters_from_peaks(recording, peaks, method="iterative-isosplit",
                                                  method_kwargs=params, extra_outputs=True, job_kwargs=jobs)
    if apply_time_shifts and extra["time_shifts"] is not None:
        peaks["sample_index"] += extra["time_shifts"]
    return peaks, labels, ids


def make_templates(recording, peaks, labels, ids, noise, jobs, *, sparsify_threshold=1., min_snr=4.):
    """Estimate and sparsify the template bank used by augmented matching pursuit."""
    fs = recording.sampling_frequency
    keep = labels >= 0
    kept = peaks[keep]
    sorting = NumpySorting.from_samples_and_labels(kept["sample_index"], labels[keep], fs, unit_ids=ids)
    vector = sorting.to_spike_vector()
    sparsity, _ = compute_sparsity_from_peaks_and_label(kept, vector["unit_index"], ids, recording, 100.)
    before, after = ms_to_samples(1., fs), ms_to_samples(2.5, fs)
    values = estimate_templates_with_accumulator(recording, vector, ids, before, after, return_in_uV=False,
                                               sparsity_mask=sparsity.mask, **jobs)
    bank = Templates(templates_array=values, sampling_frequency=fs, nbefore=before, channel_ids=recording.channel_ids,
                     unit_ids=ids, sparsity_mask=sparsity.mask, probe=recording.get_probe(), is_in_uV=False)
    return clean_templates(bank, sparsify_threshold=sparsify_threshold, noise_levels=noise, min_snr=min_snr,
                           max_jitter_ms=.2, remove_empty=True)
