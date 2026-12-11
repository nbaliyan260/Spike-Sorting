"""Compose the modular CPU SC2 port for one raw, single-segment C14 recording."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cleaning import GreedyMerging
from .clustering import IterativeHDBSCAN
from .detection import MatchedFilterDetection
from .matching import OrthogonalMatchingPursuit, matching_templates
from .motion import MotionCorrection


@dataclass
class SorterResult:
    sorting: object
    stage_counts: dict
    unfiltered_sorting: object = None


def run_spykingcircus2(recording, work_dir, *, seed=42, n_jobs=4, mp_context=None,
                       refine_contaminated_units=False):
    """Run all stages from raw traces in a new directory, using one-second chunks.

    The output sorting uses frames in the input recording and native unit IDs.
    The scratch directory retains the fitted motion field and corrected signal.
    For controlled C14 on Linux, use four fork workers and one thread per worker.
    Set refine_contaminated_units=True to screen weak template fits in unmerged
    groups with frequent short intervals. The work directory then contains
    weak_fit_audit.npz with each excluded assignment and its fitted amplitude.
    A group is screened only when a majority of its assignments survive.
    The result also exposes the complete pre-screening unfiltered_sorting.
    """
    from spikeinterface.core import BinaryRecordingExtractor, get_noise_levels
    from .recording import WhitenedRecording

    if recording.get_num_segments() != 1 or n_jobs < 1:
        raise ValueError("Expected one recording segment and a positive worker count")
    if mp_context == "fork" and torch.get_num_threads() != 1:
        raise ValueError("Set PyTorch CPU threads to one before starting fork workers")
    folder = Path(work_dir).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    jobs = dict(n_jobs=n_jobs, chunk_duration="1s", max_threads_per_worker=1, progress_bar=False)
    if mp_context is not None:
        jobs["mp_context"] = mp_context
    fs = recording.sampling_frequency
    chunk_frames = int(fs)
    frames = recording.get_num_frames()
    motion = MotionCorrection.fit_from_raw(recording, seed=seed, motion_folder=folder / "motion", **jobs)
    motion.enable_runtime_measure(False)
    whitened = WhitenedRecording(recording, seed=seed)
    corrected_path = folder / "corrected.bin"
    with corrected_path.open("xb") as stream:
        for start in range(0, frames, chunk_frames):
            traces = whitened.get_traces(start_frame=start, end_frame=min(start + chunk_frames, frames))
            motion(torch.from_numpy(traces), start).numpy().tofile(stream)
    corrected = BinaryRecordingExtractor(file_paths=[corrected_path], dtype="float32", sampling_frequency=fs,
                                         num_channels=recording.get_num_channels(), channel_ids=recording.channel_ids)
    recording.copy_metadata(corrected)
    noise = get_noise_levels(corrected, return_in_uV=False, force_recompute=True,
                             random_slices_kwargs={"seed": seed}, **jobs)
    detector = MatchedFilterDetection.fit(corrected, noise_levels=noise, seed=seed, calibration_seed=seed,
                                          reference_tie_order=True, job_kwargs=jobs)
    detector.enable_runtime_measure(False)
    peak_dtype = [("sample_index", "i8"), ("channel_index", "i8"), ("amplitude", "f8"),
                  ("segment_index", "i8"), ("z", "f4")]

    def read(start, end):
        return corrected.get_traces(start_frame=start, end_frame=end)

    chunks = []
    for times, channels, depths, amplitudes in detector.detect_chunks(read, frames, chunk_frames):
        part = np.zeros(len(times), dtype=peak_dtype)
        part["sample_index"], part["channel_index"] = times.numpy(), channels.numpy()
        part["amplitude"], part["z"] = amplitudes.numpy(), depths.numpy()
        chunks.append(part)
    peaks = np.concatenate(chunks)
    clusters = IterativeHDBSCAN(seed=seed)(corrected, peaks, noise_levels=noise, job_kwargs=jobs)
    bank = matching_templates(corrected, peaks, clusters, noise)
    matcher = OrthogonalMatchingPursuit(corrected, bank)
    matcher.enable_runtime_measure(False)
    matches = matcher.match_recording(corrected, chunk_frames)
    cleaned = GreedyMerging()(corrected, bank, matches, noise_levels=noise,
                              max_motion_um=float(motion.displacement_um.abs().max()), job_kwargs=jobs)
    counts = dict(detected=len(peaks), selected=len(clusters.selected_indices), clusters=len(clusters.unit_ids),
                  assigned=int((clusters.peak_labels >= 0).sum()), templates=len(bank.unit_ids),
                  matched=len(matches), merge_groups=len(cleaned.merge_history))
    sorting = cleaned.sorting
    if refine_contaminated_units:
        from .refinement import refine_weak_fits

        sorting, counts["weak_fits_removed"] = refine_weak_fits(
            sorting, matches, bank, folder / "weak_fit_audit.npz")
    return SorterResult(sorting, counts, cleaned.sorting if refine_contaminated_units else None)
