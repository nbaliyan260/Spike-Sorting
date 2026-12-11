"""Fit DREDge from fresh localized spikes using DARTsort's sampling policy."""
from dartsort.util.main_util import motion_needs_peaks
from dartsort.util.motion import MotionInfo, detect_for_motion
from dartsort.util.registration_util import dredge_estimate_motion


def estimate_motion(recording, detected, directory, cfg):
    sampling = cfg.peeler_sampling_cfg
    computation = cfg.motion_computation_cfg
    observations = detected
    if motion_needs_peaks(cfg, recording, detected):
        observations = detect_for_motion(output_dir=directory, recording=recording,
                                         previous_sorting=detected, motion_cfg=cfg.motion_estimation_cfg,
                                         computation_cfg=computation, sampling_cfg=sampling, waveform_cfg=cfg.waveform_cfg)
    estimate = dredge_estimate_motion(
        recording=recording, sorting=observations, motion_cfg=cfg.motion_estimation_cfg,
        device=computation.actual_device(), localizations_dataset_name="point_source_localizations",
        amplitudes_dataset_name="denoised_ptp_amplitudes")
    motion = MotionInfo.from_motion_est(geom=recording.get_channel_locations(), dredge_motion_est=estimate)
    motion.save(directory, "motion.pkl", False)
    return motion
