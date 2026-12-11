"""Compose the TDC 2 row of Figure 1B for single-segment, CPU recordings."""
from pathlib import Path
import torch
from spikeinterface.core import NumpySorting, get_noise_levels
from ..lupin.clustering import cluster_peaks, make_templates
from ..lupin.sorter import prepare_recording
from ..spykingcircus2.cleaning import GreedyMerging
from ..spykingcircus2.sorter import SorterResult
from .detection import detect_candidates
from .matching import match_recording


def run_tridesclous2(recording, work_dir, *, seed=42, n_jobs=4, mp_context=None,
                     motion_correction=False, check_reference=False, deterministic_sampling=False):
    """Run TDC 2, optionally fixing calibration samples, peak order and template accumulation."""
    if recording.get_num_segments() != 1 or n_jobs < 1:
        raise ValueError("Expected one segment and a positive worker count")
    if deterministic_sampling and seed is None:
        raise ValueError("A seed is required for deterministic sampling")
    if mp_context == "fork" and torch.get_num_threads() != 1:
        raise ValueError("Set torch CPU threads to one before forking")
    folder = Path(work_dir).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    jobs = dict(n_jobs=n_jobs, chunk_duration="1s", max_threads_per_worker=1, progress_bar=False)
    if mp_context is not None:
        jobs["mp_context"] = mp_context
    # Original TDC 2 does not forward the sorter seed to local whitening.
    sampling_seed = seed if deterministic_sampling else None
    prepared = prepare_recording(recording, folder, sampling_seed, motion_correction, jobs, freq_max=6000.)
    noise = get_noise_levels(prepared, return_in_uV=False, force_recompute=True,
                             random_slices_kwargs={"seed": seed}, **jobs)
    peaks = detect_candidates(prepared, noise, jobs, check_reference)
    selected, labels, ids = cluster_peaks(prepared, peaks, noise, seed, jobs, ms_before=.5, ms_after=1.5,
                                          n_pca_features=6, sparsify_threshold=1.5, min_snr=3.5,
                                          apply_time_shifts=False, selection_seed=sampling_seed)
    template_jobs = dict(jobs, n_jobs=1) if deterministic_sampling else jobs
    bank = make_templates(prepared, selected, labels, ids, noise, template_jobs, sparsify_threshold=1.5, min_snr=3.5)
    spikes, checked = match_recording(prepared, bank, noise, jobs, check_reference,
                                      fine_detection_seed=sampling_seed)
    clean = GreedyMerging()(prepared, bank, spikes, noise_levels=noise, max_lag_ms=.5,
                            threshold_stop=.4, job_kwargs=jobs)
    return SorterResult(NumpySorting.from_sorting(clean.sorting),
                        dict(detected=len(peaks), selected=len(selected), clusters=len(ids),
                             templates=len(bank.unit_ids), matched=len(spikes), merge_groups=len(clean.merge_history),
                             reference_detections=len(peaks) if check_reference else None,
                             reference_chunk_matches=checked, motion_correction=motion_correction))
