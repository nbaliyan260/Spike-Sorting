"""Check fresh DREDGE estimation and PyTorch correction against the original C14 pilot."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import spikeinterface
import torch
from spikeinterface.preprocessing import bandpass_filter, common_reference, whiten
from spikeinterface.preprocessing.motion import load_motion_info
from spikeinterface.sorters import get_default_sorter_params
from spikeinterface.sortingcomponents.motion import interpolate_motion

from evaluate_spike_sorting import sha256
from hpc_herdingspikes_c14 import ROOT, c14_inputs, make_recording
from torchbci.spykingcircus2 import MotionCorrection
from torchbci.spykingcircus2.recording import WhitenedRecording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--torch-fit", action="store_true", help="Diagnostic with TorchBCI whitening for DREDGE")
    workers = parser.add_mutually_exclusive_group()
    workers.add_argument("--reference-workers", dest="reference_workers", action="store_true",
                         help="Use archived Linux process settings (default)")
    workers.add_argument("--spawn-workers", dest="reference_workers", action="store_false",
                         help="Diagnostic with fresh worker interpreters")
    parser.set_defaults(reference_workers=True)
    args = parser.parse_args()
    assert spikeinterface.__version__ == "0.105.4"
    spec, window, raw, _ = c14_inputs("first30s")
    assert sha256(raw) == window["sha256"]
    rec, _ = make_recording(spec, window, raw)
    fs, total = spec["sampling_frequency_hz"], rec.get_num_frames()
    params = get_default_sorter_params("spykingcircus2")
    filtered = common_reference(bandpass_filter(rec, dtype="float32", **params["filtering"]))
    ref_white = whiten(filtered, dtype="float32", seed=42, **params["whitening"])
    archive = ROOT / "results/c14_first30s_spykingcircus2_292568/run-1/sorter/sorter_output/motion"
    info = load_motion_info(archive)
    reference = info["motion"]
    expected_rec = interpolate_motion(ref_white, reference, border_mode="force_extrapolate",
                                      spatial_interpolation_method="kriging", sigma_um=20.0, p=2)
    jobs = dict(info["parameters"]["job_kwargs"], progress_bar=False, mp_context="spawn")
    if args.reference_workers:
        if torch.get_num_threads() != 1:
            raise ValueError("Set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 before starting reference workers")
        jobs["mp_context"] = "fork"
    ported_white = WhitenedRecording(rec, seed=42)
    fit_folder = args.report.with_suffix(".fit")
    if args.torch_fit:
        motion = MotionCorrection.fit(ported_white, seed=42, motion_folder=fit_folder, **jobs)
        fit_description = "TorchBCI bandpass, CMR and whitening for DREDGE calibration"
    else:
        motion = MotionCorrection.fit_from_raw(rec, seed=42, motion_folder=fit_folder, **jobs)
        fit_description = "TorchBCI bandpass and CMR; SI CPU whitening for DREDGE calibration only"
    fresh = load_motion_info(fit_folder)
    fields = ["sample_index", "channel_index"]
    same_events = np.array_equal(fresh["peaks"][fields], info["peaks"][fields])
    print("Detected peaks", len(fresh["peaks"]), "reference", len(info["peaks"]), "same events", same_events, flush=True)
    replay = MotionCorrection.fit(ref_white, seed=42, **jobs)
    replay.enable_runtime_measure(False)
    motion.enable_runtime_measure(False)
    np.testing.assert_array_equal(motion.time_edges_s.numpy(), reference.temporal_bin_edges_s[0])
    np.testing.assert_array_equal(motion.depths_um.numpy(), reference.spatial_bins_um)
    displacement = reference.displacement[0]
    motion_error = float(np.max(np.abs(motion.displacement_um.numpy() - displacement)))
    atol, rtol, motion_atol = 1e-4, 1e-5, 1e-4
    bad = replay_bad = count = 0
    worst = 0.
    for start in range(0, total, fs):
        end = min(total, start + fs)
        expected = expected_rec.get_traces(start_frame=start, end_frame=end)
        input_chunk = torch.from_numpy(ported_white.get_traces(start_frame=start, end_frame=end))
        actual = motion(input_chunk, start).numpy()
        replay_bad += int((~np.isclose(replay(input_chunk, start).numpy(), expected, atol=atol, rtol=rtol)).sum())
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        worst = max(worst, float(np.max(np.abs(actual - expected))))
        bad += int((~np.isclose(actual, expected, atol=atol, rtol=rtol)).sum())
        count += actual.size
    result = dict(stage="motion_correction", reference="C14 pilot 292568 run-1 saved DREDGE field",
                  fit_input=fit_description,
                  signal_path="TorchBCI bandpass, CMR, local whitening and motion interpolation",
                  recording="C14 first 30 s", job=os.environ.get("SLURM_JOB_ID"), sha256=window["sha256"],
                  spikeinterface=spikeinterface.__version__, torch=str(torch.__version__),
                  seed=42, workers=jobs["n_jobs"], mp_context=jobs["mp_context"], time_bins=displacement.shape[0], depth_bins=displacement.shape[1],
                  reference_peak_abs_displacement_um=float(np.abs(displacement).max()),
                  max_displacement_error_um=motion_error, displacement_atol_um=motion_atol,
                  samples=total, channels=rec.get_num_channels(), sample_atol=atol, sample_rtol=rtol,
                  estimated_peak_count=len(fresh["peaks"]), reference_peak_count=len(info["peaks"]),
                  same_peak_frames_and_channels=same_events, reference_preprocessing_fresh_fit_outside_tolerance=replay_bad,
                  reference_preprocessing_max_displacement_error_um=float(np.max(np.abs(replay.displacement_um.numpy() - displacement))),
                  values_compared=count, values_outside_tolerance=bad, max_sample_error=worst,
                  passed=bool(same_events and bad == 0 and replay_bad == 0 and motion_error <= motion_atol))
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
