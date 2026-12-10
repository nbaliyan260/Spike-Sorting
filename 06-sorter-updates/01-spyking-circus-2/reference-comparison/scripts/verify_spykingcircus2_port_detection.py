"""Prepare the seeded C14 reference and compare the ported SC2 detector event by event."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface as si
import torch
from spikeinterface.core import BinaryRecordingExtractor, get_noise_levels
from spikeinterface.preprocessing import bandpass_filter, common_reference, whiten
from spikeinterface.preprocessing.motion import load_motion_info
from spikeinterface.sortingcomponents.motion import interpolate_motion
from spikeinterface.sortingcomponents.peak_detection import detect_peaks
from spikeinterface.sortingcomponents.tools import get_prototype_and_waveforms_from_peaks

from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import ROOT, c14_inputs, make_recording
from torchbci.spykingcircus2 import MotionCorrection
from torchbci.spykingcircus2.recording import WhitenedRecording

JOBS = dict(n_jobs=4, chunk_duration="1s", max_threads_per_worker=1, mp_context="fork", progress_bar=False)
PARAMS = dict(peak_sign="neg", detect_threshold=5, radius_um=50., exclude_sweep_ms=1.5)
ARCHIVE = ROOT / "results/c14_first30s_spykingcircus2_seeded_parallel_293022/run-1"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def recording(folder, name, raw):
    rec = BinaryRecordingExtractor(file_paths=[folder / f"{name}.bin"], dtype="float32",
                                   sampling_frequency=raw.sampling_frequency, num_channels=raw.get_num_channels(),
                                   channel_ids=raw.channel_ids)
    raw.copy_metadata(rec)
    return rec


def prepare(folder, raw, field_dir, window):
    folder.mkdir(exist_ok=False)
    fs = int(raw.sampling_frequency)
    location = raw.get_channel_locations()
    reference_white = whiten(common_reference(bandpass_filter(raw, dtype="float32", freq_min=150,
                            freq_max=7000, ftype="bessel", filter_order=2)), mode="local", seed=42, dtype="float32")
    get_noise_levels(reference_white, return_in_uV=False, random_slices_kwargs={"seed": 42}, **JOBS)
    archived_field = load_motion_info(ARCHIVE / "sorter/sorter_output/motion")["motion"]
    reference = interpolate_motion(reference_white, archived_field, border_mode="force_extrapolate",
                                   spatial_interpolation_method="kriging", sigma_um=20., p=2)
    noise = get_noise_levels(reference, return_in_uV=False, random_slices_kwargs={"seed": 42}, **JOBS)
    port_white = WhitenedRecording(raw)
    field = load_motion_info(field_dir)["motion"]
    port_motion = MotionCorrection(location, field.displacement[0], field.spatial_bins_um,
                                   field.temporal_bin_edges_s[0], fs, field.temporal_bins_s[0])
    port_motion.enable_runtime_measure(False)
    with (folder / "reference.bin").open("xb") as ref, (folder / "port.bin").open("xb") as port:
        for start in range(0, raw.get_num_frames(), fs):
            end = min(start + fs, raw.get_num_frames())
            reference.get_traces(start_frame=start, end_frame=end).tofile(ref)
            chunk = port_white.get_traces(start_frame=start, end_frame=end)
            port_motion(torch.from_numpy(chunk), start).numpy().tofile(port)
    rec = recording(folder, "reference", raw)
    coarse = detect_peaks(rec, method="locally_exclusive", method_kwargs=dict(PARAMS, noise_levels=noise),
                          job_kwargs=JOBS)
    prototype, _, _ = get_prototype_and_waveforms_from_peaks(rec, coarse, n_peaks=10000, ms_before=0.5,
                                                              ms_after=1.5, seed=42, job_kwargs=JOBS)
    np.save(folder / "reference_prototype.npy", prototype)
    peaks = detect_peaks(rec, method="matched_filtering", method_kwargs=dict(
        PARAMS, ms_before=0.5, prototype=prototype, random_chunk_kwargs=dict(num_chunks_per_segment=5, seed=42)
    ), job_kwargs=JOBS)
    np.save(folder / "reference_peaks.npy", peaks)
    events = dict(reference=dict(coarse_count=len(coarse), coarse_sha256=digest(coarse),
                                 prototype_sha256=digest(prototype), count=len(peaks), sha256=digest(peaks)))
    archived = [json.loads(line) for line in (ARCHIVE / "stage_audit.jsonl").read_text().splitlines()]
    expected = next(x["result"] for x in archived if x["kwargs"].get("method") == "matched_filtering")
    info = dict(recording_sha256=window["sha256"], frames=raw.get_num_frames(), channels=raw.get_num_channels(),
                field=str(field_dir), seed=42, reference_job=293022, archived_detector=expected,
                reference_reproduces_archive=events["reference"]["sha256"] == expected["sha256"], inputs=events)
    (folder / "inputs.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def compare(folder, raw, report, window):
    from torchbci.spykingcircus2 import MatchedFilterDetection
    info = json.loads((folder / "inputs.json").read_text())
    assert info["recording_sha256"] == window["sha256"]
    reference = np.load(folder / "reference_peaks.npy")
    assert digest(reference) == info["inputs"]["reference"]["sha256"]
    ref_rec = recording(folder, "reference", raw)
    port_rec = recording(folder, "port", raw)
    ref_proto = np.load(folder / "reference_prototype.npy")
    # The port trains its own prototype on its corrected signal using the public fit entry point.
    summary = {}
    key = ["sample_index", "channel_index", "z", "segment_index"]
    def sort(peaks):
        return peaks[np.lexsort(tuple(peaks[k] for k in reversed(key)))]
    ref = sort(reference)
    for name, rec, waveform in [("same_stage_input", ref_rec, ref_proto), ("torchbci_signal_path", port_rec, None)]:
        def read(start, end):
            return rec.get_traces(start_frame=start, end_frame=end)
        if waveform is None:
            block = MatchedFilterDetection.fit(rec, seed=42, calibration_seed=42, job_kwargs=JOBS)
        else:
            block = MatchedFilterDetection(waveform, rec.get_channel_locations(), rec.sampling_frequency)
            block.calibrate(read, rec.get_num_frames(), seed=42)
        block.enable_runtime_measure(False)
        parts = []
        for frame, channel, depth, amplitude in block.detect_chunks(read, rec.get_num_frames(),
                                                                   int(rec.sampling_frequency)):
            part = np.zeros(len(frame), dtype=reference.dtype)
            for field, vector in zip(["sample_index", "channel_index", "z", "amplitude"],
                                     [frame, channel, depth, amplitude]):
                part[field] = vector.numpy()
            parts.append(part)
        prediction = sort(np.concatenate(parts))
        np.save(report.with_suffix(f".{name}.npy"), prediction)
        times_chans_match = np.array_equal(ref[key[:2]], prediction[key[:2]])
        keys_match = np.array_equal(ref[key], prediction[key])
        amplitudes_ok = times_chans_match and np.allclose(ref["amplitude"], prediction["amplitude"],
                                                          atol=1e-4, rtol=1e-5)
        ref_events = np.column_stack([ref[k] for k in key]).astype(np.int64)
        port_events = np.column_stack([prediction[k] for k in key]).astype(np.int64)
        ref_counts, port_counts = (Counter(map(tuple, values)) for values in (ref_events, port_events))
        matched = sum((ref_counts & port_counts).values())
        summary[name] = dict(peaks=len(prediction), reference_only=len(ref)-matched,
                             port_only=len(prediction)-matched, same_frames_channels=times_chans_match,
                             same_depth_indices_and_segments=keys_match,
                             max_amplitude_error=float(np.max(abs(ref["amplitude"]-prediction["amplitude"])))
                             if times_chans_match else None, amplitudes_pass=bool(amplitudes_ok))
        print(name, summary[name], flush=True)
    # Older preparation folders may contain a diagnostic prototype fitted to noise before motion.
    # The public fit above always recalibrates on the corrected recordings.
    info["inputs"].pop("port", None)
    result = dict(port_prototype_calibration="independent on the corrected TorchBCI recording, seed 42", stage="matched_filter_detection", job=os.environ.get("SLURM_JOB_ID"),
                  spikeinterface=si.__version__, torch=str(torch.__version__), reference_peaks=len(reference),
                  preprocessing_and_calibration=info, amplitude_atol=1e-4, amplitude_rtol=1e-5,
                  checks=summary, passed=info["reference_reproduces_archive"] and all(s["same_depth_indices_and_segments"] and s["amplitudes_pass"]
                                             for s in summary.values()))
    report.write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "compare"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--field", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    assert si.__version__ == "0.105.4"
    if args.action == "prepare" and args.field is None:
        parser.error("prepare requires --field")
    if args.action == "compare" and args.report is None:
        parser.error("compare requires --report")
    spec, window, path, _ = c14_inputs("first30s")
    assert sha256(path) == window["sha256"]
    raw, _ = make_recording(spec, window, path)
    if args.action == "prepare":
        prepare(args.folder, raw, args.field, window)
    else:
        compare(args.folder, raw, args.report, window)


if __name__ == "__main__":
    main()
