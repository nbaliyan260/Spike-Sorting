"""Modular TorchBCI implementation of the DARTsort 0.5.33 raw-recording benchmark."""
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from dartsort.config import DARTsortUserConfig
from dartsort.util.internal_config import to_internal_config
from dartsort.util.main_util import _matching_step_cfgs, ds_all_to_workdir, ds_dump_config
from dartsort.util.torch_util import cleanup_and_log_gpu_usage

from .clustering import clean, cluster
from .detection import detect, SubtractionDetector
from .matching import match, TemplateMatcher
from .motion import estimate_motion
from .preprocessing import preprocess


def run_dartsort(recording, output_dir, *, seed=42, workers=4, device="cuda:0", tmpdir=None,
                 detector_class=SubtractionDetector, matcher_class=TemplateMatcher, clean_stage=clean,
                 consensus=False):
    """Sort one recording, optionally checking group assignments against a second fit."""
    options = dict(seed=seed, workers=workers, device=device, tmpdir=tmpdir,
                   detector_class=detector_class, matcher_class=matcher_class, clean_stage=clean_stage)
    if not consensus:
        return _run_single_fit(recording, output_dir, **options)
    from .consensus import refine_pair

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    primary = _run_single_fit(recording, directory / "primary", **options)
    guide = _run_single_fit(recording, directory / "guide", **options)
    result = refine_pair(primary, guide)
    temporary = directory / ".consensus-partial.npz"
    result.save(temporary)
    temporary.replace(directory / "dartsort_sorting.npz")
    return result


def _run_single_fit(recording, output_dir, *, seed, workers, device, tmpdir,
                    detector_class, matcher_class, clean_stage):
    if version("dartsort") != "0.5.33" or version("spikeinterface") != "0.105.4":
        raise ValueError("Use DARTsort 0.5.33 and SpikeInterface 0.105.4")
    user = DARTsortUserConfig(already_preprocessed="no", preprocessing="ibllikecmr", seed=seed,
                              device=device, n_jobs_cpu=workers, n_jobs_gpu=1, n_jobs_small=workers,
                              n_jobs_small_gpu=1, motion_n_jobs_gpu=1, tmpdir_parent=tmpdir,
                              work_in_tmpdir=False, copy_recording_to_tmpdir="if_preprocessing")
    cfg = to_internal_config(user)
    if (recording.get_num_segments() != 1 or cfg.matching_iterations != 1 or cfg.detection_type != "subtract"
            or not cfg.motion_estimation_cfg.do_motion_estimation):
        raise ValueError("Expected the single-segment, subtraction and one matching-pass benchmark")
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    ds_dump_config(cfg, directory)
    processed = preprocess(recording)
    stages = {}
    def checkpoint(name, sorting):
        stages[name] = len(sorting)
        (directory / "stage_counts.json").write_text(json.dumps(stages, indent=2) + "\n")

    with TemporaryDirectory(dir=tmpdir, prefix="torchbci-dart-") as temporary:
        signal, _ = ds_all_to_workdir(internal_cfg=cfg, output_dir=directory,
                                      work_dir=Path(temporary), recording=processed)
        found = detect(signal, directory, cfg, detector_class)
        checkpoint("subtraction", found)
        motion = estimate_motion(signal, found, directory, cfg)
        steps = [cfg.pre_refinement_cfg, cfg.initial_refinement_cfg, *cfg.post_refinement_cfgs, cfg.clean_cfg]
        units = cluster(signal, found, motion, cfg, cfg.clustering_cfg, cfg.clustering_features_cfg, steps, clean_stage)
        checkpoint("initial_clustering", units)
        initialization, features, refinements, match_features, sampling = _matching_step_cfgs(True, cfg)
        units = units.unload()
        cleanup_and_log_gpu_usage(cfg.computation_cfg, "Before template fitting")
        matched = match(signal, directory, units, motion, cfg, match_features, sampling, matcher_class)
        checkpoint("matching", matched)
        final = cluster(signal, matched, motion, cfg, initialization, features, refinements, clean_stage)
        checkpoint("final_refinement", final)
        final.save(directory / "dartsort_sorting.npz")
    return final
