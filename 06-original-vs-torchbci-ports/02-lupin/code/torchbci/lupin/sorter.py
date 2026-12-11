"""Single-segment Lupin pipeline following Figure 1B, with the reference default motion setting."""
from pathlib import Path

import numpy as np
import torch
from spikeinterface.core import BinaryRecordingExtractor, NumpySorting, get_noise_levels
from spikeinterface.sortingcomponents.tools import get_prototype_and_waveforms_from_recording

from ..spykingcircus2.cleaning import GreedyMerging
from ..spykingcircus2.detection import MatchedFilterDetection
from ..spykingcircus2.recording import WhitenedRecording
from ..spykingcircus2.sorter import SorterResult
from .clustering import cluster_peaks, make_templates
from .matching import match_recording


def prepare_recording(raw, folder, seed, motion_correction, jobs, *, freq_max=7000.):
    recording = WhitenedRecording(raw, seed=seed, freq_max=freq_max)
    if motion_correction:
        from spikeinterface.preprocessing import bandpass_filter, common_reference, correct_motion
        from spikeinterface.sortingcomponents.motion import InterpolateMotionRecording

        motion_input = bandpass_filter(raw, freq_min=300., freq_max=6000., ftype="bessel", dtype="float32")
        if raw.get_num_channels() >= 32:
            motion_input = common_reference(motion_input)
        _, info = correct_motion(motion_input, folder=folder / "motion", preset="dredge_fast",
                                 output_motion_info=True, **jobs)
        recording = InterpolateMotionRecording(recording, info["motion"], border_mode="force_extrapolate",
                                              spatial_interpolation_method="kriging", sigma_um=20., p=2)
    fs = raw.sampling_frequency
    frames = raw.get_num_frames()
    path = folder / "prepared.bin"
    with path.open("xb") as out:
        for start in range(0, frames, int(fs)):
            recording.get_traces(start_frame=start, end_frame=min(start + int(fs), frames)).tofile(out)
    cached = BinaryRecordingExtractor(file_paths=[path], dtype="float32", sampling_frequency=fs,
                                      num_channels=raw.get_num_channels(), channel_ids=raw.channel_ids)
    raw.copy_metadata(cached)
    cached.annotate(is_filtered=True)
    return cached


def detect_candidates(recording, noise, seed, jobs, *, deterministic_sampling=True):
    # Prototype fitting stops early. With multiple workers the examples depend
    # on which chunks finish before that stop, even with a seeded chunk order.
    training_jobs = dict(jobs, n_jobs=1) if deterministic_sampling and seed is not None else jobs
    prototype, _, _ = get_prototype_and_waveforms_from_recording(
        recording, n_peaks=10000, ms_before=1., ms_after=2.5, seed=seed, noise_levels=noise, job_kwargs=training_jobs)
    fs = recording.sampling_frequency
    detector = MatchedFilterDetection(prototype, recording.get_channel_locations(), fs, ms_before=1.,
                                      reference_tie_order=True)
    detector.enable_runtime_measure(False)

    def read(start, end):
        return recording.get_traces(start_frame=start, end_frame=end)

    frames = recording.get_num_frames()
    detector.calibrate(read, frames, seed=seed if deterministic_sampling else None)
    dtype = [("sample_index", "i8"), ("channel_index", "i8"), ("amplitude", "f8"),
             ("segment_index", "i8"), ("z", "f4")]
    parts = []
    for times, channels, depths, amps in detector.detect_chunks(read, frames, int(fs)):
        part = np.zeros(len(times), dtype=dtype)
        part["sample_index"], part["channel_index"] = times.numpy(), channels.numpy()
        part["amplitude"], part["z"] = amps.numpy(), depths.numpy()
        parts.append(part)
    return np.concatenate(parts)


def run_lupin(recording, work_dir, *, seed=42, n_jobs=4, mp_context=None, motion_correction=False,
              check_reference=False, deterministic_sampling=True):
    """Return final native unit IDs and spike times. Inputs use the original sample clock."""
    if recording.get_num_segments() != 1 or n_jobs < 1:
        raise ValueError("Expected one recording segment and a positive worker count")
    if mp_context == "fork" and torch.get_num_threads() != 1:
        raise ValueError("Set torch CPU threads to one before forking")
    folder = Path(work_dir).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    jobs = dict(n_jobs=n_jobs, chunk_duration="1s", max_threads_per_worker=1, progress_bar=False)
    if mp_context is not None:
        jobs["mp_context"] = mp_context
    prepared = prepare_recording(recording, folder, seed, motion_correction, jobs)
    noise = get_noise_levels(prepared, return_in_uV=False, force_recompute=True,
                             random_slices_kwargs={"seed": seed}, **jobs)
    peaks = detect_candidates(prepared, noise, seed, jobs, deterministic_sampling=deterministic_sampling)
    selection_seed = seed if deterministic_sampling else None
    selected, labels, units = cluster_peaks(prepared, peaks, noise, seed, jobs, selection_seed=selection_seed)
    # The reference averages float32 waveforms in per-worker sums. Use a fixed
    # addition order for this step when the caller asks for seeded sampling.
    template_jobs = dict(jobs, n_jobs=1) if selection_seed is not None else jobs
    bank = make_templates(prepared, selected, labels, units, noise, template_jobs)
    spikes, checked = match_recording(prepared, bank, jobs, check_reference)
    clean = GreedyMerging()(prepared, bank, spikes, noise_levels=noise, max_lag_ms=.5, threshold_stop=.4,
                            main_channel_ids=bank.get_main_channels(peak_sign="neg", outputs="id"), job_kwargs=jobs)
    sorting = NumpySorting.from_sorting(clean.sorting, with_metadata=True)
    if "is_merged" in sorting.get_property_keys():
        sorting.delete_property("is_merged")
    return SorterResult(sorting, dict(detected=len(peaks), selected=len(selected), clusters=len(units),
                        templates=len(bank.unit_ids), matched=len(spikes), merge_groups=len(clean.merge_history),
                        motion_correction=motion_correction, reference_chunk_matches=checked))
